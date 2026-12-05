import json, os, sys, subprocess, math
from pathlib import Path

WORKER = r'''
import json, sys, math, shutil, hashlib
from pathlib import Path
from types import SimpleNamespace
cfg=json.load(open(sys.argv[1])); root=Path(cfg['_root'])
# Append only: retain native NumPy/Torch and rasterizer packages, reuse missing compatible CPU dependencies.
if cfg.get('_support_site'): sys.path.append(cfg['_support_site'])
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion, binary_dilation, map_coordinates
from PIL import Image
from plyfile import PlyData, PlyElement
import torch
sys.path.insert(0,cfg['_repo'])
from gaussian_renderer import render
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix
torch.set_num_threads(1)
pipe=SimpleNamespace(convert_SHs_python=True,compute_cov3D_python=False,debug=False,antialiasing=False)
black=torch.zeros(3,device='cuda'); background=black+int(cfg.get('background')=='white')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()
def xyz(v): return np.stack([v[k] for k in ['x','y','z']],1)
def fields(v,p): return sorted([k for k in v.dtype.names if k.startswith(p)],key=lambda k:int(k.rsplit('_',1)[1]))
def tensor(v): return torch.as_tensor(np.ascontiguousarray(v),dtype=torch.float32,device='cuda')
def pack(v):
    dc=np.stack([v['f_dc_'+str(j)] for j in range(3)],1)[:,None,:]; rest=fields(v,'f_rest_'); d=round(math.sqrt(len(rest)/3+1)-1); K=(d+1)**2
    sh=np.stack([v[k] for k in rest],1).reshape(len(v),3,K-1).transpose(0,2,1) if rest else np.empty((len(v),0,3))
    return SimpleNamespace(get_xyz=tensor(xyz(v)),get_features=tensor(np.concatenate([dc,sh],1)),get_opacity=torch.sigmoid(tensor(v['opacity'][:,None])),get_scaling=torch.exp(tensor(np.stack([v[k] for k in fields(v,'scale_')],1))),get_rotation=torch.nn.functional.normalize(tensor(np.stack([v[k] for k in fields(v,'rot_')],1)),dim=1),active_sh_degree=d,max_sh_degree=d)
def subset(pc,start): return SimpleNamespace(**{k:(v[start:] if isinstance(v,torch.Tensor) else v) for k,v in vars(pc).items()})
def native(pc,cam,bg=black,colors=None):
    with torch.no_grad(): out=render(cam,pc,pipe,bg,override_color=colors)
    ar=out['render'].cpu().numpy().transpose(1,2,0)
    if not np.isfinite(ar).all(): raise ValueError('Nonfinite native render')
    return ar,out

def image(pc,cam,bg=black,colors=None): return native(pc,cam,bg,colors)[0]
def save(ar,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    if ar.ndim==2: ar=np.repeat(ar[:,:,None],3,2)
    Image.fromarray(np.round(np.clip(ar,0,1)*255).astype('uint8')).save(p)
def loadmask(p,w,h):
    im=Image.open(p).convert('L')
    if abs(im.width/im.height-w/h)>.01: raise ValueError('Mask aspect ratio differs from registered camera')
    return np.array(im.resize((w,h),Image.Resampling.NEAREST))>127

def cameras():
    raw=json.load(open(cfg['cameras']))
    if not isinstance(raw,list): raise ValueError('Expected registered cameras.json list')
    lookup={c['img_name']:c for c in raw}; out={}
    if len(lookup)!=len(raw): raise ValueError('Duplicate registered view names')
    for n in cfg['train_views']+cfg['validation_views']:
        if n not in lookup: raise ValueError('Unregistered view '+n)
        c=lookup[n]; w0,h0=c['width'],c['height']; ratio=min(1,cfg.get('resolution',512)/max(w0,h0)); w,h=round(w0*ratio),round(h0*ratio)
        R=np.asarray(c['rotation'],float); C=np.asarray(c['position'],float)
        if R.shape!=(3,3) or C.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<0: raise ValueError('Invalid registered camera pose')
        if min(w,h,c['fx'],c['fy'])<=0: raise ValueError('Invalid camera intrinsics')
        W=np.eye(4); W[:3,:3]=R.T; W[:3,3]=-R.T@C; fx=2*math.atan(w0/(2*c['fx'])); fy=2*math.atan(h0/(2*c['fy']))
        vm=tensor(W).T.contiguous(); pm=getProjectionMatrix(.01,100,fx,fy).T.cuda(); pm[2,0]=2*float(c.get('cx',w0/2))/w0-1; pm[2,1]=2*float(c.get('cy',h0/2))/h0-1
        out[n]=(MiniCam(w,h,fy,fx,.01,100,vm,vm@pm),dict(R=R,C=C,fx=c['fx']*w/w0,fy=c['fy']*h/h0,cx=c.get('cx',w0/2)*w/w0,cy=c.get('cy',h0/2)*h/h0,w=w,h=h))
    return out

def project(p,c):
    q=(p-c['C'])@c['R']; z=q[:,2]; good=z>.01
    uv=np.stack([q[:,0]/np.where(good,z,1)*c['fx']+c['cx']-.5,q[:,1]/np.where(good,z,1)*c['fy']+c['cy']-.5],1)
    return uv,good

def rowmask(value,count):
    if value is None: return np.zeros(count,bool)
    v=np.load(value['path'],allow_pickle=False) if isinstance(value,dict) else np.asarray(value)
    if v.dtype==bool:
        if v.shape!=(count,): raise ValueError('Boolean row mask must have asset-local length')
        return v.copy()
    if v.ndim!=1 or (v.size and v.dtype.kind not in 'iu'): raise ValueError('Row selection must be integer indices or boolean NPY')
    v=v.astype('int64')
    if v.size and (v.min()<0 or v.max()>=count): raise ValueError('Asset-local row selection out of range')
    out=np.zeros(count,bool); out[v]=True; return out

initial=Path(cfg['_initial']); pv=PlyData.read(str(initial)); records=pv['vertex'].data.copy(); nb=cfg['_range'][0]; na=cfg['_range'][1]-nb
if len(records)!=nb+na or nb<1 or na<2: raise ValueError('Nonempty base and at least two asset rows required')
pc=pack(records); isolated=subset(pc,nb); p0=xyz(records)[nb:].astype(float); span=float(np.linalg.norm(np.ptp(p0,axis=0)))
if not np.isfinite(span) or span<1e-8: raise ValueError('Degenerate inserted extent')
direction=np.array(cfg['direction'],float); direction/=np.linalg.norm(direction); maxdist=cfg['max_distance']; radius=cfg.get('field_radius',.15*span)
base_colors=torch.zeros_like(pc.get_xyz); base_colors[:nb]=1; white=torch.ones_like(isolated.get_xyz)
cams=cameras(); baselines={}; manifests={}; scores=np.zeros(na)
eligible=np.ones(na,bool) if isinstance(cfg['movable'],str) else rowmask(cfg['movable'],na); pinned=rowmask(cfg.get('protected_rows'),na)
threshold=cfg.get('opaque_threshold',.99); erosion=cfg.get('interior_erosion',1)
def opaque(alpha):
    m=alpha>threshold
    return binary_erosion(m,iterations=erosion) if erosion else m
for i,(name,(cam,c)) in enumerate(cams.items()):
    alpha_rgb,raw_alpha=native(isolated,cam,colors=white); alpha=alpha_rgb[:,:,0]; invdep=raw_alpha['depth'].cpu().numpy().squeeze()
    if invdep.shape!=alpha.shape or not np.isfinite(invdep).all(): raise ValueError('Native inverse-depth diagnostic missing or malformed')
    dep=np.divide(alpha,invdep,out=np.zeros_like(alpha),where=invdep>1e-8); base=image(pc,cam,colors=base_colors)[:,:,0]; rgb=image(pc,cam,background)
    sil=alpha>.5; interior=opaque(alpha)
    if name in cfg.get('masks',{}): interior &= loadmask(cfg['masks'][name],c['w'],c['h'])
    if interior.sum()<cfg.get('min_interior_pixels',32): raise ValueError('Insufficient isolated opaque interior in '+name)
    excess=np.maximum(0,base-(1-alpha)); dil=cfg.get('spill_dilation',3); footprint=alpha>.01; outside=~(binary_dilation(footprint,iterations=dil) if dil else footprint)
    moving=opaque(alpha); moving_leak=float(excess[moving].mean()) if moving.any() else 1
    baselines[name]=dict(alpha=alpha,base=base,excess=excess,rgb=rgb,sil=sil,interior=interior,outside=outside,moving_leak=moving_leak)
    stem='%03d'%i; beforepath=root/'before'/stem
    for label,ar in [('rgb',rgb),('isolated_alpha',alpha),('base_contribution',base),('excess',excess),('interior',interior)]: save(ar,beforepath/(label+'.png'))
    np.savez_compressed(beforepath/'diagnostic.npz',isolated_alpha=alpha,base_contribution=base,excess=excess,interior=interior,isolated_expected_depth=dep)
    manifests[name]=dict(before_rgb=str(beforepath/'rgb.png'),before_alpha=str(beforepath/'isolated_alpha.png'),before_base=str(beforepath/'base_contribution.png'),before_excess=str(beforepath/'excess.png'),interior=str(beforepath/'interior.png'),before_raw=str(beforepath/'diagnostic.npz'),stem=stem)
    if name in cfg['train_views']:
        uv,good=project(p0,c); good &= (uv[:,0]>=0)&(uv[:,0]<c['w'])&(uv[:,1]>=0)&(uv[:,1]<c['h'])
        expected=map_coordinates(dep,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0); z=((p0-c['C'])@c['R'])[:,2]
        scale=isolated.get_scaling.max(1).values.cpu().numpy(); visible=(expected>0)&(np.abs(z-expected)<np.maximum(.003*span,3*scale))
        sampled=map_coordinates(excess*interior,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0); scores=np.maximum(scores,np.where(good&visible,sampled,0))
        if name in cfg.get('protected_masks',{}):
            pm=loadmask(cfg['protected_masks'][name],c['w'],c['h']); pinned |= good & (map_coordinates(pm.astype(float),[uv[:,1],uv[:,0]],order=0,mode='constant',cval=0)>.5)
eligible &= ~pinned
# Generic local neighbor graph is an audit, not semantic topology.
tree=cKDTree(p0); distances,neighbors=tree.query(p0,k=min(7,na)); nd=distances[:,1:]; ni=neighbors[:,1:]; edgegood=nd>span*1e-6

def geometry(d):
    delta=np.abs(d[:,None]-d[ni]); strain=np.divide(delta,nd,out=np.zeros_like(delta),where=edgegood)
    return dict(moved_rows=int((d>0).sum()),max_distance=float(d.max(initial=0)),mean_distance=float(d.mean()),neighbor_strain_max=float(strain.max(initial=0)),neighbor_strain_p99=float(np.quantile(strain[edgegood],.99)) if edgegood.any() else 0,neighbor_strain_mean=float(strain[edgegood].mean()) if edgegood.any() else 0,pinned_max_distance=float(d[~eligible].max(initial=0)))

def setmove(d):
    pos=(p0+d[:,None]*direction).astype(xyz(records).dtype); pc.get_xyz[nb:]=tensor(pos); isolated.get_xyz=pc.get_xyz[nb:]; return pos

def evaluate(d,names,write=False,label='candidate'):
    pos=setmove(d); gm=geometry(d); results={}
    for name in names:
        cam,c=cams[name]; b=baselines[name]; alpha=image(isolated,cam,colors=white)[:,:,0]; base=image(pc,cam,colors=base_colors)[:,:,0]; excess=np.maximum(0,base-(1-alpha)); rgb=image(pc,cam,background); interior=b['interior']; sil=alpha>.5
        # Fixed-transmittance metric cannot be improved by introducing opacity holes.
        fixed_excess=np.maximum(0,base-(1-b['alpha'])); moving=opaque(alpha); moving_leak=float(excess[moving].mean()) if moving.any() else 1
        uv0,g0=project(p0,c); uv1,g1=project(pos,c); viewed=g0 & (uv0[:,0]>=0)&(uv0[:,0]<c['w'])&(uv0[:,1]>=0)&(uv0[:,1]<c['h']) & (d>0)
        drift=np.linalg.norm(uv1-uv0,axis=1); driftmax=float(drift[viewed].max(initial=0))
        if np.any(viewed&~g1): driftmax=1e12
        outside=b['outside']; diff=np.abs(rgb-b['rgb']); nout=int(outside.sum())
        rec=dict(leakage_mean=float(fixed_excess[interior].mean()),base_mean=float(base[interior].mean()),leakage_p95=float(np.quantile(fixed_excess[interior],.95)),leakage_max=float(fixed_excess[interior].max()),interior_pixels=int(interior.sum()),silhouette_iou=float((sil&b['sil']).sum()/max(1,(sil|b['sil']).sum())),hole_fraction=float(((alpha<threshold)&interior).sum()/interior.sum()),outside_alpha_spill_fraction=float(np.maximum(0,alpha-b['alpha'])[outside].sum()/max(1,b['sil'].sum())),projected_drift_max=driftmax,outside_mae=float(diff[outside].mean()) if nout else 0,outside_max=float(diff[outside].max()) if nout else 0,current_interior_leakage_mean=moving_leak)
        rec['preservation_pass']=bool(rec['silhouette_iou']>=cfg.get('min_silhouette_iou',.97) and rec['hole_fraction']<=cfg.get('max_hole_fraction',.01) and rec['outside_alpha_spill_fraction']<=cfg.get('max_spill_fraction',.002) and driftmax<=cfg.get('max_projected_drift',3) and rec['outside_mae']<=cfg.get('outside_mae_limit',.002) and rec['outside_max']<=cfg.get('outside_max_limit',.05) and moving_leak<=b['moving_leak']+cfg.get('per_view_leakage_tolerance',.002))
        if write:
            folder=root/label/manifests[name]['stem']
            for key,ar in [('rgb',rgb),('isolated_alpha',alpha),('base_contribution',base),('excess',excess)]: save(ar,folder/(key+'.png'))
            np.savez_compressed(folder/'diagnostic.npz',isolated_alpha=alpha,base_contribution=base,excess=excess,fixed_excess=fixed_excess,reference_interior=interior)
            yy,xx=np.where(b['alpha']>.01); pad=12; x0=max(0,int(xx.min())-pad); x1=min(c['w'],int(xx.max())+pad+1); y0=max(0,int(yy.min())-pad); y1=min(c['h'],int(yy.max())+pad+1)
            panels=[b['rgb'],rgb,np.repeat(b['base'][:,:,None],3,2),np.repeat(base[:,:,None],3,2)]; save(np.concatenate([a[y0:y1,x0:x1] for a in panels],1),folder/'audit_crop.png')
            im=Image.open(folder/'audit_crop.png'); im.resize((im.width*2,im.height*2),Image.Resampling.NEAREST).save(folder/'audit_crop_2x.png')
            rec.update(render=str(folder/'rgb.png'),alpha=str(folder/'isolated_alpha.png'),base_contribution=str(folder/'base_contribution.png'),excess=str(folder/'excess.png'),raw=str(folder/'diagnostic.npz'),audit_crop=str(folder/'audit_crop_2x.png'),crop_bounds=[x0,y0,x1,y1])
        results[name]=rec
    return dict(geometry=gm,views=results,mean_leakage=float(np.mean([v['leakage_mean'] for v in results.values()])),preservation_pass=bool(gm['neighbor_strain_max']<=cfg.get('max_neighbor_strain',.5) and gm['pinned_max_distance']==0 and all(v['preservation_pass'] for v in results.values())))

names=list(cams); zero=np.zeros(na); before=evaluate(zero,names); fit=cfg['train_views']; val=cfg['validation_views']; centers=[]
candidate_indices=np.where(eligible & (scores>cfg.get('leakage_threshold',.02)))[0]
while len(candidate_indices) and len(centers)<cfg.get('field_centers',4):
    idx=int(candidate_indices[np.argmax(scores[candidate_indices])]); centers.append(p0[idx]); candidate_indices=candidate_indices[np.linalg.norm(p0[candidate_indices]-p0[idx],axis=1)>radius*.5]
if centers:
    dist=np.linalg.norm(p0[:,None,:]-np.asarray(centers)[None,:,:],axis=2)/radius; t=np.maximum(0,1-dist); basis=t**4*(1+4*dist); support=eligible & (basis.max(1)>0); fixed=~support
    if fixed.any():
        near=cKDTree(p0[fixed]).query(p0,k=1)[0]; u=np.clip(near/(radius*.25),0,1); taper=u*u*(3-2*u)
    else: taper=np.ones(na)
    basis*=taper[:,None]*eligible[:,None]
else: basis=np.zeros((na,0))
selected=zero; bestfit=float(np.mean([before['views'][n]['leakage_mean'] for n in fit])); history=[]; selected_id=None
if cfg.get('mode','occlusion_clearance')=='occlusion_clearance' and maxdist>0 and basis.shape[1]:
    # Smooth bounded union plus single compact fields; fit-only nonnegative scalar search.
    local_fields=[('joint',1-np.prod(1-np.clip(basis,0,1),axis=1))]+[('local_%d'%i,basis[:,i]) for i in range(basis.shape[1])]
    for label,field in local_fields:
        for amp in cfg.get('amplitudes',[.25,.5,1]):
            d=maxdist*amp*np.clip(field,0,1); gm=geometry(d)
            if gm['neighbor_strain_max']>cfg.get('max_neighbor_strain',.5):
                history.append(dict(id=label,amplitude=amp,geometry=gm,skipped='neighbor strain gate')); continue
            measured=evaluate(d,fit); score=measured['mean_leakage']+cfg.get('movement_penalty',.001)*float(np.mean((d/maxdist)**2))+cfg.get('silhouette_penalty',.05)*float(np.mean([1-v['silhouette_iou'] for v in measured['views'].values()]))+cfg.get('strain_penalty',.002)*gm['neighbor_strain_mean']
            history.append(dict(id=label,amplitude=amp,score=score,metrics=measured))
            if measured['preservation_pass'] and score<bestfit: selected=d.copy(); bestfit=score; selected_id=dict(field=label,amplitude=amp)
candidate=evaluate(selected,names,True,'candidate'); reasons=[]
for split,viewnames in [('fit',fit),('held_out',val)]:
    old=float(np.mean([before['views'][n]['leakage_mean'] for n in viewnames])); new=float(np.mean([candidate['views'][n]['leakage_mean'] for n in viewnames])); need=max(cfg.get('min_absolute_improvement',.001),old*cfg.get('min_relative_improvement',.05))
    if old-new<need: reasons.append(split+' leakage improvement below threshold')
    if any(candidate['views'][n]['leakage_mean']>before['views'][n]['leakage_mean']+cfg.get('per_view_leakage_tolerance',.002) for n in viewnames): reasons.append(split+' per-view leakage regression')
if not candidate['preservation_pass']: reasons.append('preservation gate failed')
if selected_id is None: reasons.append('no admissible fit-improving local field')
if cfg.get('mode')=='diagnose': reasons.append('diagnosis only')
accepted=not reasons; actual=selected if accepted else zero; final=evaluate(actual,names,True,'after')
output=root/'model'; outply=output/'point_cloud/iteration_1/point_cloud.ply'; outply.parent.mkdir(parents=True,exist_ok=True)
if accepted:
    pos=setmove(actual); updated=records.copy()
    for j,k in enumerate(['x','y','z']): updated[k][nb:]=pos[:,j]
    PlyData([PlyElement.describe(updated,'vertex')],text=False,byte_order=pv.byte_order).write(str(outply))
else: shutil.copy2(initial,outply)
written=PlyData.read(str(outply))['vertex'].data; base_exact=written[:nb].tobytes()==records[:nb].tobytes(); attrs=[k for k in records.dtype.names if k not in ['x','y','z']]
asset_attrs_exact=all(written[k][nb:].tobytes()==records[k][nb:].tobytes() for k in attrs); inactive=(actual==0); inactive_exact=written[nb:][inactive].tobytes()==records[nb:][inactive].tobytes()
if not (base_exact and asset_attrs_exact and inactive_exact): raise RuntimeError('Frozen row/attribute preservation assertion failed')
shutil.copy2(cfg['cameras'],output/'cameras.json')
for name in ['cfg_args','exposure.json']:
    src=initial.parents[2]/name
    if src.exists(): shutil.copy2(src,output/name)
camera_exact=sha(cfg['cameras'])==sha(output/'cameras.json'); rollback_exact=sha(initial)==sha(outply) if not accepted else None
np.savez_compressed(root/'displacement.npz',asset_local_indices=np.arange(na),composed_indices=np.arange(nb,nb+na),direction=direction,actual_displacement=xyz(written)[nb:]-p0,attempted_displacement=selected[:,None]*direction,actual_distance=actual,attempted_distance=selected,fit_row_leakage_score=scores,movable=eligible,protected=pinned,field_centers=np.asarray(centers).reshape(-1,3),field_radius=radius,field_basis=basis)
report=dict(mode=cfg.get('mode','occlusion_clearance'),accepted=accepted,rollback_reasons=reasons,selected_fit_candidate=selected_id,baseline=before,candidate=candidate,final=final,search_history=history,composition_report=cfg['_composition_report'],preservation=dict(base_rows_byte_exact=base_exact,inserted_non_xyz_attributes_byte_exact=asset_attrs_exact,inactive_inserted_rows_byte_exact=inactive_exact,camera_bytes_exact=camera_exact,rollback_file_byte_exact=rollback_exact),diagnostic='Native black-background override: base white, asset black. excess=max(0,base_contribution-(1-isolated_alpha)). Fixed-interior metric uses baseline isolated alpha so new opacity holes cannot lower its transmittance allowance. Optical contribution is not proof of a geometric collision.',validation_note='Fit views alone seed fields and select one candidate. Held-out views evaluated once for pass/fail only. Baseline opaque interiors and unmasked silhouette/preservation gates are fixed; no validation gradients or retuning.',audit_columns=['original full-scene RGB','candidate/final full-scene RGB','original base-white contribution','candidate/final base-white contribution'],limitations=['Explicit world direction and movable region are caller evidence, not inferred contact geometry.','Compact spatial kernels, expected inverse-depth visibility and kNN strain do not reconstruct topology or guarantee attachment. Pin reviewed anchors and inspect crops.','Opaque interiors required; transmissive assets or tiny interiors are unsuitable.','Bounded discrete search can fail on difficult ordering; rollback is intentional.'])
(root/'report.json').write_text(json.dumps(report,indent=2)); result=dict(model=str(output),point_cloud=str(outply),report=str(root/'report.json'),displacement=str(root/'displacement.npz'),accepted=accepted,metrics=report,views=manifests,renders=[final['views'][n]['render'] for n in names],audit_crops=[final['views'][n]['audit_crop'] for n in names],candidate_audit_crops=[candidate['views'][n]['audit_crop'] for n in names])
(root/'result.json').write_text(json.dumps(result,indent=2))
'''

def run(arguments,ctx):
    a=dict(arguments); train=a['train_views']; val=a['validation_views']
    if not train or not val or len(set(train))!=len(train) or len(set(val))!=len(val) or set(train)&set(val): raise ValueError('Fit and held-out registered views must be nonempty, unique and disjoint')
    d=a['direction']
    if len(d)!=3 or any(not math.isfinite(v) for v in d) or sum(v*v for v in d)<1e-20: raise ValueError('Explicit finite nonzero world direction required')
    if not math.isfinite(a['max_distance']) or a['max_distance']<0: raise ValueError('Invalid maximum world displacement')
    if not set(a.get('protected_masks',{}))<=set(train): raise ValueError('Protected masks must be fit-view only; held-out images may not drive the field')
    if not set(a.get('masks',{}))<=set(train+val): raise ValueError('Evaluation mask has unrequested view key')
    root=ctx.path('occlusion_clearance'); root.mkdir(exist_ok=True)
    composition=ctx.call('compose_gaussian_asset',{k:a[k] for k in ['asset_model','base_model','cameras','world_transform','asset_index_range'] if k in a})
    a.update(_initial=composition['point_cloud'],_range=composition['output_asset_range'],_composition_report=composition['report'],_root=str(root))
    repo=a.get('gaussian_repo') or ctx.resources.get('gaussian_repo')
    if not repo: raise ValueError('gaussian_repo required')
    a['_repo']=str(repo)
    try:
        import scipy
        a['_support_site']=str(Path(scipy.__file__).parent.parent)
    except ImportError: pass
    python=ctx.resources['gaussian_python']; worker=ctx.path('occlusion_clearance_worker.py'); worker.write_text(WORKER); config=root/'config.json'; config.write_text(json.dumps(a)); env=os.environ.copy()
    if 'gpu' in a: env['CUDA_VISIBLE_DEVICES']=str(a['gpu'])
    else:
        try:
            mem=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True); env['CUDA_VISIBLE_DEVICES']=str(max(enumerate(int(v) for v in mem.split()),key=lambda x:x[1])[0])
        except Exception: pass
    log=root/'worker.log'
    with open(log,'w') as f: proc=subprocess.run([python,str(worker),str(config)],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=7200)
    if proc.returncode: raise RuntimeError('Native clearance worker failed: '+str(log)+'\n'+log.read_text()[-7000:])
    return json.loads((root/'result.json').read_text())
