import os,sys,json,math,shutil,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
FIT=r'''
import sys,json,math,shutil,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from plyfile import PlyData,PlyElement
cfg=json.load(open(sys.argv[1])); root=Path(cfg['_root']); sys.path.insert(0,cfg['_repo']); torch.set_num_threads(1)
from gaussian_renderer import render
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix
from utils.general_utils import build_rotation
pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False); C0=.28209479177387814; bg=torch.zeros(3,device='cuda')
z=np.load(root/'initial.npz'); tensor=lambda a:torch.tensor(a,dtype=torch.float32,device='cuda'); xyz=tensor(z['xyz']); rgb0=tensor(z['rgb']); logs0=tensor(np.log(z['scales'])); rot=tensor(z['quaternions']); count=len(xyz); opacity0=torch.logit(tensor(z['opacity'])[:,None])
color=torch.nn.Parameter(torch.zeros_like(rgb0)); alpha=torch.nn.Parameter(torch.zeros(count,1,device='cuda')); scale=torch.nn.Parameter(torch.zeros_like(logs0)); tangent_offset=torch.nn.Parameter(torch.zeros(count,2,device='cuda')); tangent_frame=build_rotation(rot)[:,:,:2].detach(); tangent_extent=torch.exp(logs0[:,:2]).detach()*.5; params=[color,alpha,scale,tangent_offset]; opt=torch.optim.Adam(params,lr=cfg.get('learning_rate',.025)); ones=torch.ones_like(xyz)
graph=np.load(root/'material_neighbors.npz'); neighbors=torch.tensor(graph['indices'],dtype=torch.long,device='cuda'); edge_weights=tensor(graph['weights']); graph_mass=edge_weights.sum().clamp_min(1)
def neighbor_penalty(values):
    difference=values[:,None,:]-values[neighbors]
    return (difference.square().mean(2)*edge_weights).sum()/graph_mass
def state():
    rgb=(rgb0+torch.tanh(color)*cfg.get('max_rgb_change',.08)).clamp(0,1)
    return SimpleNamespace(get_xyz=xyz+torch.bmm(tangent_frame,(torch.tanh(tangent_offset)*tangent_extent).unsqueeze(-1)).squeeze(-1),get_features=((rgb-.5)/C0)[:,None],get_opacity=torch.sigmoid(opacity0+alpha.clamp(-4,4)),get_scaling=torch.exp(logs0+torch.tanh(scale)*cfg.get('max_log_scale_change',.8)),get_rotation=rot,active_sh_degree=0)
cameras={}; targets={}; splits={}; definitions=json.load(open(root/'synthetic_normalized.json'))
for c in definitions:
    R=np.array(c['rotation']); eye=np.array(c['position']); W=np.eye(4); W[:3,:3]=R.T; W[:3,3]=-R.T@eye; fov=2*math.atan(c['width']/(2*c['fx'])); vm=tensor(W).T.contiguous(); pm=getProjectionMatrix(.01,100.,fov,fov).T.cuda(); cameras[c['img_name']]=MiniCam(c['width'],c['height'],fov,fov,.01,100.,vm,vm@pm)
    t=np.load(root/'teachers'/(c['img_name']+'.npz')); targets[c['img_name']]=(tensor(t['rgb'].transpose(2,0,1)),tensor(t['alpha'].transpose(2,0,1))); splits[c['img_name']]=c['split']
train=[n for n in cameras if splits[n]=='train']; val=[n for n in cameras if splits[n]=='validation']
def rendered(pc,cam): return render(cam,pc,pipe,bg)['render'],render(cam,pc,pipe,bg,override_color=ones)['render'][:1]
def losses(rgb,a,t,mask):
    denom=(mask.sum()*3).clamp_min(1); rgb_loss=((rgb-t).square().sum()+(rgb-a-t+mask).square().sum())/(2*denom); silhouette=(a-mask).square().sum()/mask.sum().clamp_min(1); return rgb_loss,silhouette
def highpass(rgb,t,mask):
    residual=rgb-t; hp=residual-F.avg_pool2d(residual[None],5,1,2)[0]; interior=(F.avg_pool2d(mask[None],5,1,2)[0]>.99).float(); return (hp.square()*interior).sum()/(interior.sum()*3).clamp_min(1)
def flatgrain(rgb,a,t,mask):
    mx=F.max_pool2d(t[None],5,1,2)[0]; mn=-F.max_pool2d(-t[None],5,1,2)[0]; flat=((mx-mn).amax(0,keepdim=True)<.06)&(F.avg_pool2d(mask[None],5,1,2)[0]>.999)
    def hp(e): return e-F.avg_pool2d(e[None],5,1,2)[0]
    return ((hp(rgb-t).square()+hp(rgb-a-t+mask).square())*flat).sum()/(flat.sum()*6).clamp_min(1)
def save(rgb,a,path):
    path.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(((rgb+1-a).detach().clamp(0,1).cpu().permute(1,2,0).numpy()*255).round().astype('uint8')).save(path)
def evaluate(folder=None,include_train=True):
    out={}; pc=state()
    with torch.no_grad():
        for name,cam in cameras.items():
            if not include_train and name in train: continue
            rgb,a=rendered(pc,cam); t,mask=targets[name]; l,s=losses(rgb,a,t,mask); union=((a>.5)|(mask>.5)).sum().clamp_min(1); iou=(((a>.5)&(mask>.5)).sum()/union).item(); rec={'rgb_mse':float(l),'silhouette_mse':float(s),'silhouette_iou':iou,'highpass_residual_mse':float(highpass(rgb,t,mask)),'flat_region_grain_mse':float(flatgrain(rgb,a,t,mask)),'split':splits[name]}
            if folder: p=root/folder/(name+'.png'); save(rgb,a,p); rec['render']=str(p)
            out[name]=rec
    return out
def summary(metrics,names): return {k:float(np.mean([metrics[n][k] for n in names])) for k in ['rgb_mse','silhouette_mse','silhouette_iou','highpass_residual_mse','flat_region_grain_mse']}
def score(metrics,names):
    s=summary(metrics,names); return s['rgb_mse']+.15*s['silhouette_mse']+.3*s['highpass_residual_mse']+cfg.get('grain_weight',20)*s['flat_region_grain_mse']
before=evaluate('before'); history=[]; bestscore=score(before,val); best=[p.detach().clone() for p in params]; beststep=0; steps=cfg.get('iterations',240); checkpoint=max(len(train),20)
for step in range(steps):
    name=train[step%len(train)]; t,mask=targets[name]; opt.zero_grad(set_to_none=True); rgb,a=rendered(state(),cameras[name]); l,s=losses(rgb,a,t,mask); hp=highpass(rgb,t,mask)
    regularize=.001*color.square().mean()+.0001*scale.square().mean()+.00001*alpha.square().mean()+.001*tangent_offset.square().mean()+.02*neighbor_penalty(color)+.001*neighbor_penalty(alpha); loss=l+.15*s+.3*hp+cfg.get('grain_weight',20)*flatgrain(rgb,a,t,mask)+regularize
    if not torch.isfinite(loss): raise ValueError('Nonfinite optimization loss')
    loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.); opt.step()
    with torch.no_grad():
        for p in params: p.clamp_(-4,4)
    if (step+1)%checkpoint==0 or step+1==steps:
        metrics=evaluate(include_train=False); sc=score(metrics,val); history.append({'step':step+1,'train_view':name,'train_loss':float(loss),'validation':summary(metrics,val)})
        if np.isfinite(sc) and sc<bestscore: bestscore=sc; best=[p.detach().clone() for p in params]; beststep=step+1
        print('step',step+1,'loss',float(loss),'heldout',sc,flush=True)
candidate=evaluate('candidate'); candidate_summary={'train':summary(candidate,train),'validation':summary(candidate,val)}
with torch.no_grad():
    for p,b in zip(params,best): p.copy_(b)
selected=evaluate(); bval=summary(before,val); sval=summary(selected,val)
accepted=bool(beststep>0 and score(selected,train)<=score(before,train)+1e-8 and all(sval[k]<=bval[k]*tol+1e-6 for k,tol in [('silhouette_mse',1.05),('rgb_mse',1.02),('highpass_residual_mse',1.05),('flat_region_grain_mse',1.05)]))
if not accepted:
    with torch.no_grad():
        for p in params: p.zero_()
final=evaluate('after')
def write(v,p):
    p.parent.mkdir(parents=True,exist_ok=True); PlyData([PlyElement.describe(v,'vertex')],text=False,byte_order='<').write(str(p))
def model(rows,name,cameras_path):
    out=root/name; path=out/'point_cloud/iteration_1/point_cloud.ply'; write(rows,path); shutil.copyfile(cameras_path,out/'cameras.json'); rest=len([k for k in rows.dtype.names if k.startswith('f_rest_')]); degree=round(math.sqrt(rest/3+1)-1)
    (out/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(out))); return str(out),str(path)
keys=['x','y','z','nx','ny','nz']+['f_dc_'+str(i) for i in range(3)]+['opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]; rows=np.zeros(count,dtype=[(k,'<f4') for k in keys]); pc=state()
with torch.no_grad():
    position=pc.get_xyz.detach().cpu().numpy()*float(z['extent'])+z['center']; dc=pc.get_features[:,0].cpu().numpy(); logs=np.log(pc.get_scaling.cpu().numpy())+math.log(float(z['extent'])); op=torch.logit(pc.get_opacity).cpu().numpy()[:,0]
for j,k in enumerate(['x','y','z']): rows[k]=position[:,j]
for j in range(3): rows['f_dc_'+str(j)]=dc[:,j]; rows['scale_'+str(j)]=logs[:,j]
for j in range(4): rows['rot_'+str(j)]=z['quaternions'][:,j]
rows['opacity']=op; asset,ply=model(rows,'asset',root/'synthetic_cameras.json'); np.savez_compressed(root/'learned_parameters.npz',rgb_delta=color.detach().cpu().numpy(),opacity_delta=alpha.detach().cpu().numpy(),log_scale_delta=scale.detach().cpu().numpy(),tangent_offset=tangent_offset.detach().cpu().numpy())
report={'accepted':accepted,'selected_step':beststep if accepted else 0,'requested_iterations':steps,'samples':count,'before':{'train':summary(before,train),'validation':summary(before,val)},'candidate':candidate_summary,'final':{'train':summary(final,train),'validation':summary(final,val)},'per_view_before':before,'per_view_final':final,'history':history,'geometry_constraint':'Centers move within half their initial tangent scales; tangent orientations remain fixed, with bounded RGB/opacity/scales. Tangential displacement is only a local surface approximation.','validation_note':'Disjoint synthetic cameras with actual mesh targets. No validation initialization or gradients; checkpoint selection and rollback only. Does not establish real-scene perceptual quality.','preview_columns':['mesh_teacher','initial_gaussian','final_gaussian'],'mesh':json.load(open(root/'mesh_report.json'))}
result={'asset_model':asset,'point_cloud':ply,'accepted':accepted,'teachers':str(root/'teachers'),'synthetic_cameras':str(root/'synthetic_cameras.json'),'learned_parameters':str(root/'learned_parameters.npz')}
T=np.array(cfg.get('world_transform',np.eye(4)),float).reshape(4,4); placed=rows.copy(); factor=float(np.linalg.norm(T[:3,:3],axis=0).mean()); R=T[:3,:3]/factor
if 'world_transform' in cfg:
    pos=position@T[:3,:3].T+T[:3,3]
    for j,k in enumerate(['x','y','z']): placed[k]=pos[:,j]
    for j in range(3): placed['scale_'+str(j)]+=math.log(factor)
    K=np.array([[R[0,0]-R[1,1]-R[2,2],R[0,1]+R[1,0],R[0,2]+R[2,0],R[2,1]-R[1,2]],[R[0,1]+R[1,0],R[1,1]-R[0,0]-R[2,2],R[1,2]+R[2,1],R[0,2]-R[2,0]],[R[0,2]+R[2,0],R[1,2]+R[2,1],R[2,2]-R[0,0]-R[1,1],R[1,0]-R[0,1]],[R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1],np.trace(R)]])/3
    _,vectors=np.linalg.eigh(K); r=vectors[:,-1][[3,0,1,2]]; q=z['quaternions']; out=np.empty_like(q); out[:,0]=r[0]*q[:,0]-q[:,1:]@r[1:]; out[:,1:]=r[0]*q[:,1:]+q[:,0:1]*r[1:]+np.cross(r[1:],q[:,1:])
    for j in range(4): placed['rot_'+str(j)]=out[:,j]
    cams=json.load(open(root/'synthetic_cameras.json'))
    for cam in cams: cam['position']=(np.array(cam['position'])@T[:3,:3].T+T[:3,3]).tolist(); cam['rotation']=(R@np.array(cam['rotation'])).tolist()
    json.dump(cams,open(root/'placed_cameras.json','w')); ma,pp=model(placed,'placed_asset',root/'placed_cameras.json'); result.update(placed_asset_model=ma,placed_point_cloud=pp)
if cfg.get('base_model'):
    bpath=Path(cfg['base_model'])
    if bpath.is_dir():
        paths=list(bpath.glob('point_cloud/iteration_*/point_cloud.ply'))
        if not paths: raise ValueError('No base Gaussian PLY')
        bpath=max(paths,key=lambda p:int(p.parent.name.rsplit('_',1)[1]))
    base=PlyData.read(str(bpath))['vertex'].data.copy()
    if any(k not in base.dtype.names for k in keys): raise ValueError('Base must have standard Gaussian fields')
    pad=np.zeros(count,dtype=base.dtype)
    for k in placed.dtype.names: pad[k]=placed[k]
    ma,pp=model(np.concatenate([base,pad]),'composed',cfg['cameras']); reloaded=PlyData.read(pp)['vertex'].data; exact=bool(reloaded[:len(base)].tobytes()==base.tobytes()); camera_exact=(Path(ma)/'cameras.json').read_bytes()==Path(cfg['cameras']).read_bytes()
    if not exact or not camera_exact: raise ValueError('Composition preservation assertion failed')
    report['composition']={'base_rows':len(base),'asset_rows':count,'base_records_exact':exact,'registered_camera_bytes_exact':camera_exact,'registered_camera_sha256':hashlib.sha256(Path(cfg['cameras']).read_bytes()).hexdigest()}; result.update(model=ma,composed_point_cloud=pp)
previews=[]
for names in [train,val]:
    chosen=names[::max(1,len(names)//3)][:3]; res=definitions[0]['width']; sheet=Image.new('RGB',(res*3,res*len(chosen)),(255,255,255))
    for j,n in enumerate(chosen):
        for k,folder in enumerate(['teachers','before','after']): sheet.paste(Image.open(root/folder/(n+'.png')),(k*res,j*res))
    p=root/('validation_comparison.png' if names==val else 'train_comparison.png'); sheet.save(p); previews.append(str(p))
result.update(previews=previews,renders=[final[n]['render'] for n in cameras],report=str(root/'report.json'),metrics=report); json.dump(report,open(root/'report.json','w'),indent=2); json.dump(result,open(root/'result.json','w'),indent=2)
'''
def run(arguments,ctx):
    a=dict(arguments)
    if a.get('base_model') and not a.get('cameras'): raise ValueError('cameras required for exact base composition')
    if not Path(a['mesh']).is_file(): raise ValueError('mesh file does not exist')
    if a.get('cameras') and not Path(a['cameras']).is_file(): raise ValueError('cameras file does not exist')
    if a.get('world_transform') is not None:
        flat=a['world_transform']
        if len(flat)==4 and all(isinstance(x,list) for x in flat): flat=[v for row in flat for v in row]
        if len(flat)!=16 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in flat): raise ValueError('world_transform must be 4x4 finite numeric matrix')
        m=[flat[i:i+4] for i in range(0,16,4)]; scale=math.sqrt(sum(m[i][0]**2 for i in range(3)))
        if scale<=0 or any(abs(m[3][j]-[0,0,0,1][j])>1e-6 for j in range(4)): raise ValueError('Invalid similarity matrix')
        R=[[m[i][j]/scale for j in range(3)] for i in range(3)]
        if any(abs(sum(R[k][i]*R[k][j] for k in range(3))-(1 if i==j else 0))>1e-5 for i in range(3) for j in range(3)): raise ValueError('Nonuniform scale/shear not supported')
        det=R[0][0]*(R[1][1]*R[2][2]-R[1][2]*R[2][1])-R[0][1]*(R[1][0]*R[2][2]-R[1][2]*R[2][0])+R[0][2]*(R[1][0]*R[2][1]-R[1][1]*R[2][0])
        if det<0: raise ValueError('Reflections not supported')
    repo=a.get('gaussian_repo') or ctx.resources.get('gaussian_repo')
    if not repo: raise ValueError('gaussian_repo required')
    if 'gpu' not in a:
        try:
            free=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True); a['gpu']=max(enumerate(int(x) for x in free.split()),key=lambda p:p[1])[0]
        except Exception: pass
    teacher_keys=['mesh','samples','resolution','train_views','validation_views','supersampling','seed','up_axis','ambient','diffuse','light_direction','initial_tangent_scale','thickness_ratio','gpu']
    teacher=ctx.call('rasterize_colored_mesh_teachers',{k:a[k] for k in teacher_keys if k in a})
    if teacher.get('status')!='success': raise RuntimeError('Mesh teacher generation failed: '+str(teacher.get('error','unknown error')))
    source=Path(teacher['directory']); root=ctx.path('mesh_distillation'); root.mkdir(exist_ok=True)
    for name in ['initial.npz','synthetic_normalized.json','synthetic_cameras.json','mesh_report.json']: shutil.copyfile(source/name,root/name)
    shutil.copytree(source/'teachers',root/'teachers',dirs_exist_ok=True)
    # Build a compact local graph on the input surface. Fixed source color and
    # normal similarity stop residual smoothing across material boundaries.
    init=np.load(root/'initial.npz'); xyz=np.asarray(init['xyz'],np.float32); rgb=np.asarray(init['rgb'],np.float32); scale=np.asarray(init['scales'],np.float32)
    quat=np.asarray(init['quaternions'],np.float32); normals=Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix()[:,:,2]
    distance,near=cKDTree(xyz).query(xyz,k=9,workers=4); near=near[:,1:];distance=distance[:,1:]
    weights=np.empty(distance.shape,np.float32)
    for start in range(0,len(xyz),20000):
        sl=slice(start,min(len(xyz),start+20000)); ids=near[sl]; delta=xyz[ids]-xyz[sl,None,:]
        n=normals[sl];alignment=np.abs(np.einsum('ni,nki->nk',n,normals[ids]));normal_gap=np.abs(np.einsum('ni,nki->nk',n,delta))
        color_gap=np.sum((rgb[ids]-rgb[sl,None,:])**2,axis=2)
        local=np.maximum(scale[sl,:2].mean(axis=1),1e-6)[:,None]
        weights[sl]=(np.exp(-color_gap/(2*.08**2))*np.exp(-.5*(distance[sl]/(3*local))**2)*((alignment>.75)&(normal_gap<local*.6))).astype(np.float32)
    np.savez(root/'material_neighbors.npz',indices=near.astype(np.int32),weights=weights)
    a['_root']=str(root); a['_repo']=str(repo); config=root/'config.json'; config.write_text(json.dumps(a)); worker=root/'fit.py'; worker.write_text(FIT); python=ctx.resources['gaussian_python']; env=os.environ.copy()
    if 'gpu' in a: env['CUDA_VISIBLE_DEVICES']=str(a['gpu'])
    log=root/'fit.log'
    with log.open('w') as f: p=subprocess.run([python,str(worker),str(config)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=7200)
    if p.returncode: raise RuntimeError('Gaussian distillation failed; '+str(log)+'\n'+log.read_text()[-6000:])
    return json.loads((root/'result.json').read_text())

# The reference refinement workers are snapshotted with this candidate.
_REFERENCE_WORKERS = {"candidate.py":"\"\"\"Experimental two-stage reference-aware Gaussian appearance pipeline.\n\nThe reference must be an RGBA isolated object. This candidate consumes the\nGaussian and synthetic-camera artifacts of mesh distillation. It does not edit\nthe inputs and does not claim unseen geometry is reconstructed from one view.\n\"\"\"\nimport argparse, json, os, subprocess, sys\nfrom pathlib import Path\n\np=argparse.ArgumentParser()\np.add_argument('--asset',required=True);p.add_argument('--reference',required=True)\np.add_argument('--distillation',required=True);p.add_argument('--out',required=True)\np.add_argument('--image-python',default=sys.executable);p.add_argument('--gaussian-python',required=True);p.add_argument('--gaussian-repo',required=True)\np.add_argument('--starts',type=int,default=4);p.add_argument('--steps',type=int,default=350);p.add_argument('--size',type=int,default=512)\na=p.parse_args(); scripts=Path(__file__).resolve().parent; out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);os.environ['GAUSSIAN_SPLATTING_REPO']=a.gaussian_repo\ndef run(python,script,args):\n    cmd=[python,str(scripts/script),*map(str,args)]\n    print('Running',script,flush=True);subprocess.run(cmd,check=True,env=os.environ.copy())\ncoarse=out/'coarse';pose=out/'pose';global_fit=out/'global';refined=out/'refined';d=Path(a.distillation).resolve()\nrun(a.image_python,'coarse_align.py',['--reference',a.reference,'--teachers',d/'teachers','--out',coarse])\nrun(a.gaussian_python,'align_reference.py',['--asset',a.asset,'--reference',a.reference,'--distillation',d,'--coarse',coarse/'alignment.json','--out',pose,'--starts',a.starts])\ncommon=['--reference',a.reference,'--distillation',d,'--pose',pose/'pose_candidates.json','--steps',a.steps,'--size',a.size]\nrun(a.gaussian_python,'fit_reference.py',['--asset',a.asset,*common,'--mode','global','--out',global_fit])\nrun(a.gaussian_python,'fit_reference.py',['--asset',global_fit/'asset',*common,'--mode','smooth','--guard-weight','5','--smooth-weight','1.5','--align-flow','--out',refined])\nresult={'asset':str(refined/'asset'),'comparison':str(refined),'pose':str(pose/'pose_candidates.json'),\n        'note':'Experimental. Inspection of input-view alignment and other views is required; unseen material is not supervised.'}\n(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)\n","coarse_align.py":"\"\"\"Rank synthetic mesh views against an RGBA object reference; no ground-truth pose assumed.\"\"\"\nimport argparse,json\nfrom pathlib import Path\nimport cv2\nimport numpy as np\nfrom PIL import Image,ImageDraw\nfrom scipy.optimize import minimize\n\nap=argparse.ArgumentParser();ap.add_argument('--reference',required=True);ap.add_argument('--teachers',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()\nout=Path(args.out);out.mkdir(parents=True,exist_ok=True);size=192\nrgba=np.asarray(Image.open(args.reference).convert('RGBA')).astype(np.float32)/255\ndef normalize(rgb,alpha):\n    m=alpha>.1; yy,xx=np.where(m)\n    if len(xx)<10:raise ValueError('Insufficient visible reference or rendered foreground')\n    x0,x1,y0,y1=xx.min(),xx.max()+1,yy.min(),yy.max()+1\n    extent=max(x1-x0,y1-y0); factor=(size*.72)/extent\n    nh,nw=max(1,int(round((y1-y0)*factor))),max(1,int(round((x1-x0)*factor)))\n    a=cv2.resize(alpha[y0:y1,x0:x1],(nw,nh),interpolation=cv2.INTER_AREA)\n    c=cv2.resize(rgb[y0:y1,x0:x1],(nw,nh),interpolation=cv2.INTER_AREA)\n    canvas=np.zeros((size,size,3),np.float32);mask=np.zeros((size,size),np.float32);top=(size-nh)//2;left=(size-nw)//2\n    canvas[top:top+nh,left:left+nw]=c; mask[top:top+nh,left:left+nw]=a\n    return canvas,mask,{'bbox':[int(x0),int(y0),int(x1),int(y1)],'scale':float(factor),'left':int(left),'top':int(top)}\nref,refa,refmap=normalize(rgba[:,:,:3]*rgba[:,:,3,None],rgba[:,:,3]); Image.fromarray(np.uint8(np.clip(ref+1-refa[:,:,None],0,1)*255)).save(out/'reference_normalized.png')\ncandidates=[]\nfor path in sorted(Path(args.teachers).glob('*.npz')):\n    z=np.load(path);rgb,alpha,mapping=normalize(z['rgb'],z['alpha'][:,:,0]); ref_fg=refa>.5\n    def warp(p):\n        dx,dy,angle,logscale=p\n        mat=cv2.getRotationMatrix2D((size/2,size/2),angle,float(np.exp(logscale)));mat[:,2]+=[dx,dy]\n        return cv2.warpAffine(rgb,mat,(size,size)),cv2.warpAffine(alpha,mat,(size,size)),mat\n    def objective(p):\n        r,a,_=warp(p); fg=(a>.45)|ref_fg; weight=(a*refa); overlap=max(float(weight.sum()),1.)\n        shape=np.mean((a-refa)**2); color=((r-ref)**2*weight[:,:,None]).sum()/(overlap*3)\n        return float(1.5*shape+color+.00002*(p[0]**2+p[1]**2)+.001*p[3]**2)\n    opt=minimize(objective,[0,0,0,0],method='Powell',bounds=[(-20,20),(-20,20),(-24,24),(-.3,.3)],options={'maxiter':24,'xtol':.15,'ftol':1e-4})\n    r,a,mat=warp(opt.x); candidates.append({'id':path.stem,'loss':float(opt.fun),'params':opt.x.tolist(),'teacher_map':mapping,'affine':mat.tolist(),'render':r,'alpha':a})\ncandidates.sort(key=lambda x:x['loss']);chosen=candidates[:6];sheet=Image.new('RGB',(size*2,size*len(chosen)),'white');dr=ImageDraw.Draw(sheet)\nrefimg=Image.fromarray(np.uint8(np.clip(ref+1-refa[:,:,None],0,1)*255))\nfor i,item in enumerate(chosen):\n    sheet.paste(refimg,(0,size*i));arr=np.uint8(np.clip(item['render']+1-item['alpha'][:,:,None],0,1)*255);sheet.paste(Image.fromarray(arr),(size,size*i));dr.text((size+2,size*i+2),f\"{item['id']} loss={item['loss']:.4f}\",fill='black')\nsheet.save(out/'ranked_alignment.png')\nfor x in candidates:x.pop('render');x.pop('alpha')\n(out/'alignment.json').write_text(json.dumps({'reference':args.reference,'reference_map':refmap,'candidates':candidates},indent=2))\nprint('best',[(i['id'],round(i['loss'],5),[round(v,2) for v in i['params']]) for i in chosen],flush=True)\n","align_reference.py":"\"\"\"Optimize a reference-camera hypothesis against a single RGBA input.\n\nThe source model is read-only. This is experimental pose registration, not a\nclaim that hidden surfaces or lighting can be inferred from one image.\n\"\"\"\nimport argparse,json,math,os,sys\nfrom pathlib import Path\nfrom types import SimpleNamespace\nimport numpy as np\nfrom PIL import Image,ImageDraw\nfrom plyfile import PlyData\nimport torch\nimport torch.nn.functional as F\n\np=argparse.ArgumentParser();p.add_argument('--asset',required=True);p.add_argument('--reference',required=True)\np.add_argument('--distillation',required=True);p.add_argument('--coarse',required=True);p.add_argument('--out',required=True)\np.add_argument('--starts',type=int,default=4);p.add_argument('--steps',type=int,default=240);p.add_argument('--size',type=int,default=256)\na=p.parse_args();root=Path(a.out);root.mkdir(parents=True,exist_ok=True)\nrepo=os.environ.get('GAUSSIAN_SPLATTING_REPO');\nif not repo:raise ValueError('GAUSSIAN_SPLATTING_REPO must point to the Gaussian renderer repository')\nsys.path.insert(0,repo)\nfrom gaussian_renderer import render\nfrom scene.cameras import MiniCam\nfrom utils.graphics_utils import getProjectionMatrix\nfrom utils.general_utils import build_rotation\ntorch.set_num_threads(2);device='cuda';C0=.28209479177387814\ndef tensor(x):return torch.as_tensor(np.asarray(x).copy(),dtype=torch.float32,device=device)\nref=Image.open(a.reference).convert('RGBA'); alpha=ref.getchannel('A');bbox=alpha.point(lambda x:255 if x>25 else 0).getbbox()\nif bbox is None:raise ValueError('Reference has no alpha foreground; provide an RGBA cutout')\npatch=ref.crop(bbox);scale=(a.size*.72)/max(patch.size);patch=patch.resize((round(patch.width*scale),round(patch.height*scale)),Image.Resampling.LANCZOS)\ncanvas=Image.new('RGBA',(a.size,a.size),(0,0,0,0));canvas.alpha_composite(patch,((a.size-patch.width)//2,(a.size-patch.height)//2))\nim=np.asarray(canvas).astype('float32')/255;target_a=tensor(im[:,:,3])[None];target_rgb=tensor(im[:,:,:3].transpose(2,0,1))*target_a\nImage.fromarray(np.uint8(np.clip(im[:,:,:3]*im[:,:,3,None]+1-im[:,:,3,None],0,1)*255)).save(root/'target.png')\nv=PlyData.read(str(Path(a.asset)/'point_cloud/iteration_1/point_cloud.ply'))['vertex'].data\nz=np.load(Path(a.distillation)/'initial.npz');center=np.asarray(z['center']);extent=float(z['extent'])\nxyz=tensor((np.stack([v[k] for k in 'xyz'],1)-center)/extent)\nrgb0=tensor(np.stack([v[f'f_dc_{j}'] for j in range(3)],1))*C0+.5\nop=tensor(1/(1+np.exp(-v['opacity'])))[:,None]\nsc=tensor(np.exp(np.stack([v[f'scale_{j}'] for j in range(3)],1))/extent)\nrot=tensor(np.stack([v[f'rot_{j}'] for j in range(4)],1));rot=F.normalize(rot,dim=1)\ndefs={c['img_name']:c for c in json.load(open(Path(a.distillation)/'synthetic_normalized.json'))};best=json.load(open(a.coarse))['candidates'][:a.starts]\npipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False);background=torch.zeros(3,device=device);ones=torch.ones_like(xyz)\ndef quatmul(q,r):\n    qv=q[1:];rv=r[:,1:];return torch.cat([q[0]*r[:,:1]-(rv*qv).sum(1,keepdim=True),q[0]*rv+r[:,:1]*qv+torch.cross(qv.expand_as(rv),rv,dim=1)],1)\ndef metric(image,opacity):\n    loss=0\n    for s,weight in [(64,.6),(128,.4),(a.size,.3)]:\n        aa=F.interpolate(opacity[None],size=(s,s),mode='area')[0];ta=F.interpolate(target_a[None],size=(s,s),mode='area')[0]\n        ri=F.interpolate(image[None],size=(s,s),mode='area')[0];tr=F.interpolate(target_rgb[None],size=(s,s),mode='area')[0]\n        shape=(aa-ta).square().mean(); inter=(aa*ta).detach();color=((ri-tr).square()*inter).sum()/(inter.sum()*3+1e-5)\n        loss=loss+weight*(shape*3+.5*color)\n    return loss\nrecords=[]\nfor cand in best:\n    c=defs[cand['id']];eye=np.array(c['position']);R=np.array(c['rotation']);W=np.eye(4);W[:3,:3]=R.T;W[:3,3]=-R.T@eye\n    fov=2*math.atan(c['width']/(2*c['fx']));vm=tensor(W).T.contiguous();pm=getProjectionMatrix(.01,100.,fov,fov).T.to(device);cam=MiniCam(a.size,a.size,fov,fov,.01,100.,vm,vm@pm)\n    quat=torch.nn.Parameter(tensor([1.,0.,0.,0.]));trans=torch.nn.Parameter(torch.zeros(3,device=device));opt=torch.optim.Adam([quat,trans],lr=.006)\n    best_loss=float('inf');best_state=None;history=[]\n    for step in range(a.steps):\n        q=F.normalize(quat,dim=0);mat=build_rotation(q[None])[0];\n        pc=SimpleNamespace(get_xyz=xyz@mat.T+trans,get_rotation=quatmul(q,rot),get_scaling=sc,get_opacity=op,get_features=((rgb0-.5)/C0)[:,None],active_sh_degree=0)\n        out=render(cam,pc,pipe,background)['render'];alpha_r=render(cam,pc,pipe,background,override_color=ones)['render'][:1]\n        loss=metric(out,alpha_r)+.005*trans.square().sum();opt.zero_grad(set_to_none=True);loss.backward();opt.step()\n        with torch.no_grad():\n            trans.clamp_(-.6,.6)\n            score=float(loss)\n            if math.isfinite(score) and score<best_loss:best_loss=score;best_state=(quat.detach().clone(),trans.detach().clone(),step)\n        if step%60==0:history.append([step,score])\n    quat.data.copy_(best_state[0]);trans.data.copy_(best_state[1]);q=F.normalize(quat,dim=0);mat=build_rotation(q[None])[0]\n    pc=SimpleNamespace(get_xyz=xyz@mat.T+trans,get_rotation=quatmul(q,rot),get_scaling=sc,get_opacity=op,get_features=((rgb0-.5)/C0)[:,None],active_sh_degree=0)\n    with torch.no_grad():\n        img=render(cam,pc,pipe,background)['render'];aa=render(cam,pc,pipe,background,override_color=ones)['render'][:1]\n    render_rgb=(img+1-aa).clamp(0,1).cpu().permute(1,2,0).numpy();Image.fromarray(np.uint8(render_rgb*255)).save(root/f\"aligned_{cand['id']}.png\")\n    G=mat.detach().cpu().numpy();t=trans.detach().cpu().numpy();neweye=G.T@(eye-t);newrot=G.T@R\n    rec={'id':cand['id'],'loss':best_loss,'best_step':int(best_state[2]),'quat':q.detach().cpu().numpy().tolist(),'translation':t.tolist(),\n         'normalized_eye':neweye.tolist(),'asset_eye':(neweye*extent+center).tolist(),'rotation':newrot.tolist(),\n         'fov':fov,'fx':float((a.size/2)/math.tan(fov/2)),'fy':float((a.size/2)/math.tan(fov/2)),\n         'size':a.size,'history':history,'preview':str(root/f\"aligned_{cand['id']}.png\")}\n    records.append(rec);print(json.dumps({'id':rec['id'],'loss':best_loss,'step':rec['best_step']}),flush=True)\nrecords.sort(key=lambda r:r['loss']);(root/'pose_candidates.json').write_text(json.dumps({'reference':a.reference,'reference_bbox':bbox,'reference_canvas_size':a.size,'foreground_fraction':.72,'candidates':records},indent=2))\nsheet=Image.new('RGB',(a.size*2,a.size*len(records)),'white');target=Image.open(root/'target.png')\nfor i,r in enumerate(records):\n    sheet.paste(target,(0,i*a.size));sheet.paste(Image.open(r['preview']),(a.size,i*a.size));ImageDraw.Draw(sheet).text((a.size+3,i*a.size+3),f\"{r['id']} {r['loss']:.4f}\",fill='black')\nsheet.save(root/'pose_comparison.png')\n","fit_reference.py":"\"\"\"Experimental reference-supervised Gaussian color fitting; geometry remains fixed.\"\"\"\nimport argparse, json, math, os, shutil, sys\nfrom pathlib import Path\nfrom types import SimpleNamespace\nimport numpy as np\nfrom PIL import Image\nfrom plyfile import PlyData, PlyElement\nimport torch\nimport torch.nn.functional as F\n\np=argparse.ArgumentParser()\nfor name in ('asset','reference','distillation','pose','out'): p.add_argument('--'+name,required=True)\np.add_argument('--steps',type=int,default=350);p.add_argument('--size',type=int,default=256)\np.add_argument('--regularization',type=float,default=.02)\np.add_argument('--mode',choices=['per_gaussian','global','smooth'],default='per_gaussian')\np.add_argument('--guard-weight',type=float,default=1.0);p.add_argument('--smooth-weight',type=float,default=.5)\np.add_argument('--align-flow',action='store_true')\na=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)\nrepo=os.environ.get('GAUSSIAN_SPLATTING_REPO')\nif not repo:raise ValueError('GAUSSIAN_SPLATTING_REPO must point to the Gaussian renderer repository')\nsys.path.insert(0,repo)\nfrom gaussian_renderer import render\nfrom scene.cameras import MiniCam\nfrom utils.graphics_utils import getProjectionMatrix\ntorch.set_num_threads(2);device='cuda';C0=.28209479177387814\ndef t(x):return torch.as_tensor(np.asarray(x).copy(),device=device,dtype=torch.float32)\nv=PlyData.read(str(Path(a.asset)/'point_cloud/iteration_1/point_cloud.ply'))['vertex'].data.copy()\nz=np.load(Path(a.distillation)/'initial.npz');center=z['center'];extent=float(z['extent'])\nxyz=t((np.stack([v[k] for k in 'xyz'],1)-center)/extent)\ncolor=t(np.stack([v[f'f_dc_{j}'] for j in range(3)],1)*C0+.5)\nopacity=t(1/(1+np.exp(-v['opacity'])))[:,None]\nsc=t(np.exp(np.stack([v[f'scale_{j}'] for j in range(3)],1))/extent)\nrotation=F.normalize(t(np.stack([v[f'rot_{j}'] for j in range(4)],1)),dim=1)\nref=Image.open(a.reference).convert('RGBA'); alpha=ref.getchannel('A');bbox=alpha.point(lambda x:255 if x>25 else 0).getbbox()\nif not bbox:raise ValueError('Reference requires an alpha mask')\npatch=ref.crop(bbox);s=a.size*.72/max(patch.size);patch=patch.resize((round(patch.width*s),round(patch.height*s)),Image.Resampling.LANCZOS)\ncanvas=Image.new('RGBA',(a.size,a.size));canvas.alpha_composite(patch,((a.size-patch.width)//2,(a.size-patch.height)//2))\ntarget=np.asarray(canvas).astype('float32')/255;rgb=t(target[:,:,:3].transpose(2,0,1));mask=t(target[:,:,3])[None]\nmask=1-F.max_pool2d((1-mask)[None],kernel_size=9,stride=1,padding=4)[0]\nrec=json.load(open(a.pose))['candidates'][0]\ndef camera(eye,R,fov):\n    W=np.eye(4);W[:3,:3]=np.asarray(R).T;W[:3,3]=-np.asarray(R).T@np.asarray(eye)\n    vm=t(W).T.contiguous();pm=getProjectionMatrix(.01,100.,fov,fov).T.to(device)\n    return MiniCam(a.size,a.size,fov,fov,.01,100.,vm,vm@pm)\ncam=camera(rec['normalized_eye'],rec['rotation'],rec['fov'])\npipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False);bg=torch.ones(3,device=device)\ndef draw(cam,col):\n    pc=SimpleNamespace(get_xyz=xyz,get_rotation=rotation,get_scaling=sc,get_opacity=opacity,get_features=((col-.5)/C0)[:,None],active_sh_degree=0)\n    return render(cam,pc,pipe,bg)['render']\ndef save(img,path):Image.fromarray((img.clamp(0,1).detach().cpu().permute(1,2,0).numpy()*255).astype('uint8')).save(path)\nwith torch.no_grad():before=draw(cam,color);save(before,out/'anchor_before.png')\nImage.fromarray(np.uint8(np.clip(target[:,:,:3]*target[:,:,3,None]+1-target[:,:,3,None],0,1)*255)).save(out/'reference.png')\nif a.align_flow:\n    import cv2\n    src=(before.detach().cpu().permute(1,2,0).numpy()*255).clip(0,255).astype('uint8')\n    dst=np.uint8(np.clip(target[:,:,:3]*target[:,:,3,None]+1-target[:,:,3,None],0,1)*255)\n    src=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY);dst=cv2.cvtColor(dst,cv2.COLOR_RGB2GRAY)\n    flow=cv2.calcOpticalFlowFarneback(src,dst,None,.5,4,31,5,7,1.5,0)\n    xx,yy=np.meshgrid(np.arange(a.size,dtype='float32'),np.arange(a.size,dtype='float32'))\n    mapped=cv2.remap(target,xx+flow[:,:,0],yy+flow[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)\n    rgb=t(mapped[:,:,:3].transpose(2,0,1));mask=t(mapped[:,:,3])[None]\n    mask=1-F.max_pool2d((1-mask)[None],kernel_size=9,stride=1,padding=4)[0]\n    Image.fromarray(np.uint8(np.clip(mapped[:,:,:3]*mapped[:,:,3,None]+1-mapped[:,:,3,None],0,1)*255)).save(out/'flow_warped_reference.png')\ndelta=torch.nn.Parameter(torch.zeros((3,2),device=device) if a.mode=='global' else torch.zeros_like(color));optim=torch.optim.Adam([delta],lr=.015);history=[]\nif a.mode=='smooth':\n    ns=np.load(Path(a.distillation)/'material_neighbors.npz'); neighbors=torch.as_tensor(ns['indices'],device=device,dtype=torch.long); weights=t(ns['weights'])\n    defs=json.load(open(Path(a.distillation)/'synthetic_normalized.json'))\n    guards=[]\n    with torch.no_grad():\n        for i in range(0,len(defs),5):\n            c=defs[i];fov=2*math.atan(c['width']/(2*c['fx']));gc=camera(c['position'],c['rotation'],fov);guards.append((gc,draw(gc,color).detach()))\ndef corrected():\n    if a.mode!='global':return (color+.35*torch.tanh(delta)).clamp(0,1)\n    return (color*(1+.5*torch.tanh(delta[:,0]))+.3*torch.tanh(delta[:,1])).clamp(0,1)\nfor step in range(a.steps):\n    adjusted=corrected();image=draw(cam,adjusted)\n    data=((image-rgb).square()*mask).sum()/(mask.sum()*3+1e-8)\n    reg=(adjusted-color).square().mean();loss=data+a.regularization*reg\n    if a.mode=='smooth':\n        gc,base=guards[step%len(guards)];guard=(draw(gc,adjusted)-base).square().mean()\n        subset=torch.randint(len(color),(20000,),device=device);d=adjusted-color\n        smooth=((d[subset,None,:]-d[neighbors[subset]]).square().mean(dim=2)*weights[subset]).mean()\n        loss=loss+a.guard_weight*guard+a.smooth_weight*smooth\n    optim.zero_grad(set_to_none=True);loss.backward();optim.step()\n    if step%50==0 or step==a.steps-1:\n        history.append({'step':step,'loss':float(loss.detach()),'reference_mse':float(data.detach()),'color_delta':float(reg.detach())})\n        print(json.dumps(history[-1]),flush=True)\nwith torch.no_grad():\n    new=corrected();after=draw(cam,new);save(after,out/'anchor_after.png')\n    for j in range(3):v[f'f_dc_{j}']=((new[:,j].cpu().numpy()-.5)/C0)\n    dest=out/'asset/point_cloud/iteration_1';dest.mkdir(parents=True,exist_ok=True);PlyData([PlyElement.describe(v,'vertex')]).write(str(dest/'point_cloud.ply'))\n    for filename in ('cameras.json','cfg_args'):\n        source=Path(a.asset)/filename\n        if source.is_file():shutil.copy2(source,out/'asset'/filename)\n    cams=json.load(open(Path(a.distillation)/'synthetic_normalized.json'))\n    for i in sorted(set(min(j,len(cams)-1) for j in (0,10,20,30))):\n        c=cams[i];fov=2*math.atan(c['width']/(2*c['fx']));other=camera(c['position'],c['rotation'],fov)\n        save(draw(other,color),out/f'view_{i:02d}_before.png');save(draw(other,new),out/f'view_{i:02d}_after.png')\n(out/'report.json').write_text(json.dumps({'history':history,'reference':a.reference,'pose':rec,'caveat':'One input view cannot supervise hidden surfaces.'},indent=2))\n"}
_base_distillation_run = run

def run(arguments, ctx):
    import json, os, subprocess, sys
    from pathlib import Path
    args = dict(arguments)
    reference = args.pop('reference_image', None)
    resolution = args.pop('appearance_resolution', 512)
    steps = args.pop('appearance_steps', 350)
    if reference and (args.get('base_model') or args.get('world_transform')):
        raise ValueError('Refine the unplaced asset first, then apply placement and composition.')
    baseline = _base_distillation_run(args, ctx)
    if not reference:
        return baseline
    root = ctx.path('reference_appearance')
    root.mkdir(parents=True, exist_ok=True)
    worker_dir = root / 'workers'
    worker_dir.mkdir(exist_ok=True)
    for name, code in _REFERENCE_WORKERS.items():
        (worker_dir / name).write_text(code)
    argv = [sys.executable, str(worker_dir / 'candidate.py'),
            '--image-python', sys.executable,
            '--gaussian-python', ctx.resources['gaussian_python'],
            '--gaussian-repo', ctx.resources['gaussian_repo'],
            '--asset', baseline['asset_model'], '--reference', str(reference),
            '--distillation', str(Path(baseline['teachers']).parent),
            '--out', str(root / 'result'), '--size', str(resolution),
            '--steps', str(steps)]
    env = os.environ.copy()
    if 'gpu' in args:
        env['CUDA_VISIBLE_DEVICES'] = str(args['gpu'])
    log = root / 'pipeline.log'
    with log.open('w') as f:
        proc = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=7200)
    if proc.returncode:
        raise RuntimeError('Reference appearance failed; log='+str(log)+'\n'+log.read_text()[-4000:])
    output = json.loads((root / 'result' / 'result.json').read_text())
    model = Path(output['asset'])
    comparison = Path(output['comparison'])
    view_pairs = sorted(comparison.glob('view_*_before.png'))
    view_previews = []
    if view_pairs:
        first = view_pairs[-1]
        view_previews = [str(first), str(first.with_name(first.name.replace('_before', '_after')))]
    result = dict(baseline)
    result.update(asset_model=str(model), point_cloud=str(model/'point_cloud/iteration_1/point_cloud.ply'),
                  reference_source_asset=baseline['asset_model'], reference_pose=output['pose'],
                  reference_previews=[str(comparison / n) for n in
                       ('reference.png','anchor_before.png','anchor_after.png')] + view_previews,
                  reference_report=str(comparison / 'report.json'), reference_log=str(log),
                  reference_limitation='Single-view supervision does not reveal hidden surfaces; inspect alignment and other views.')
    return result
