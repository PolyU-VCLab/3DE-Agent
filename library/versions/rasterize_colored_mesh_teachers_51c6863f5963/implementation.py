import os,sys,json,subprocess
from pathlib import Path
WORKER=r'''
import sys,json,math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
cfg=json.load(open(sys.argv[1])); root=Path(cfg['_root']); torch.set_num_threads(4)
rng=np.random.default_rng(cfg.get('seed',0)); source=Path(cfg['mesh']); notes=[]
if source.suffix.lower()=='.npz':
    z=np.load(source,allow_pickle=False); v=np.asarray(z['vertices'],np.float32); f=np.asarray(z['faces'],np.int32)
    if 'rgb' in z:
        c=z['rgb']; c=c.astype(np.float32)/(255 if c.dtype==np.uint8 else 1)
    elif 'pbr_attrs' in z and 'pbr_layout' in z:
        layout=json.loads(str(z['pbr_layout'])); a,b=layout['base_color']; c=z['pbr_attrs'][:,a:b].astype(np.float32)
    else: raise ValueError('NPZ requires rgb or pbr_attrs/pbr_layout base_color')
    notes.append('Opaque diffuse base-color teachers; metallic/roughness/alpha are not synthesized.')
else:
    import trimesh
    m=trimesh.load(str(source),force='mesh',process=False); v=np.asarray(m.vertices,np.float32); f=np.asarray(m.faces,np.int32)
    if m.visual.kind=='texture':
        notes.append('Texture/PBR visual sampled to vertices; tessellate upstream for fine texture detail.'); c=np.asarray(m.visual.to_color().vertex_colors[:,:3],np.float32)/255
    elif m.visual.kind=='vertex': c=np.asarray(m.visual.vertex_colors[:,:3],np.float32)/255
    elif m.visual.kind=='face':
        c=np.asarray(m.visual.face_colors[:,:3],np.float32)/255; v=v[f].reshape(-1,3); f=np.arange(len(v),dtype=np.int32).reshape(-1,3); c=np.repeat(c,3,axis=0)
    else: raise ValueError('Mesh has no explicit colors')
if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not len(f) or c.shape!=(len(v),3): raise ValueError('Expected nonempty triangular colored mesh')
if not np.isfinite(v).all() or not np.isfinite(c).all() or f.min()<0 or f.max()>=len(v): raise ValueError('Invalid vertices/colors/indices')
lo=v.min(0); hi=v.max(0); center=(lo+hi)*.5; extent=float((hi-lo).max())
if extent<1e-10: raise ValueError('Degenerate mesh')
v=(v-center)/extent; c=np.clip(c,0,1); V=torch.from_numpy(v).cuda(); T=torch.from_numpy(f).cuda(); C=torch.from_numpy(c).cuda()
# Unsigned area-weighted normal second moments tolerate inconsistent triangle winding.
nv=len(v); moments=torch.zeros(nv,6,device='cuda'); area=np.empty(len(f),np.float64); radial_sum=0.; radial_count=0
for start in range(0,len(f),400000):
    tt=T[start:start+400000].long(); p=V[tt]; cross=torch.cross(p[:,1]-p[:,0],p[:,2]-p[:,0],dim=1); length=cross.norm(dim=1); n=cross/length[:,None].clamp_min(1e-20); area[start:start+len(tt)]=(length*.5).cpu().numpy()
    xx=torch.stack([n[:,0]*n[:,0],n[:,1]*n[:,1],n[:,2]*n[:,2],n[:,0]*n[:,1],n[:,0]*n[:,2],n[:,1]*n[:,2]],1)*length[:,None]
    for j in range(3): moments.index_add_(0,tt[:,j],xx)
    dots=(F.normalize(p[::50].mean(1),dim=1)*n[::50]).sum(1); radial_sum+=dots.sum().item(); radial_count+=len(dots)
N=torch.empty_like(V); coherences=[]
for start in range(0,nv,200000):
    q=moments[start:start+200000]; a=torch.zeros(len(q),3,3,device='cuda'); a[:,0,0]=q[:,0]; a[:,1,1]=q[:,1]; a[:,2,2]=q[:,2]; a[:,0,1]=a[:,1,0]=q[:,3]; a[:,0,2]=a[:,2,0]=q[:,4]; a[:,1,2]=a[:,2,1]=q[:,5]
    vals,vecs=torch.linalg.eigh(a); N[start:start+len(q)]=vecs[:,:,2]; coherences.append((vals[:,2]/vals.sum(1).clamp_min(1e-20)).sum().item())
del moments
normals=N.cpu().numpy(); total=float(area.sum())
if total<=0 or not np.isfinite(total): raise ValueError('No finite positive-area surface')
count=cfg.get('samples',180000); cdf=np.cumsum(area); ix=np.searchsorted(cdf,(np.arange(count)+rng.random(count))*total/count).clip(0,len(f)-1); tri=f[ix]
uv=qmc.Sobol(2,scramble=True,seed=cfg.get('seed',0)).random_base2(int(math.ceil(math.log2(count))))[:count]; sq=np.sqrt(uv[:,0]); w=np.stack([1-sq,sq*(1-uv[:,1]),sq*uv[:,1]],1).astype(np.float32)
p=(v[tri]*w[:,:,None]).sum(1); col=(c[tri]*w[:,:,None]).sum(1); fn=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]]); fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-20)
n=normals[tri]; n*=np.where((n*fn[:,None]).sum(2,keepdims=True)<0,-1,1); n=(n*w[:,:,None]).sum(1); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-20)
helper=np.zeros_like(n); helper[:,2]=1; helper[np.abs(n[:,2])>.9]=[0,1,0]; tangent=np.cross(helper,n); tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-20)
quat=Rotation.from_matrix(np.stack([tangent,np.cross(n,tangent),n],2)).as_quat()[:,[3,0,1,2]].astype(np.float32)
s=math.sqrt(total/count)*cfg.get('initial_tangent_scale',.8); sc=np.tile([s,s,s*cfg.get('thickness_ratio',.15)],(count,1)).astype(np.float32)
up=np.eye(3)[['x','y','z'].index(cfg.get('up_axis','z'))]; ref=np.eye(3)[(np.argmax(up)+1)%3]; side=np.cross(up,ref)
light=np.array(cfg.get('light_direction',up*.85+ref*.3+side*.4),np.float32)
if light.shape!=(3,) or not np.isfinite(light).all() or np.linalg.norm(light)<1e-8: raise ValueError('light_direction must be nonzero finite 3-vector')
light/=np.linalg.norm(light); L=torch.tensor(light,device='cuda'); P=torch.tensor(p,dtype=torch.float32,device='cuda'); SN=torch.tensor(n,dtype=torch.float32,device='cuda')
signs=torch.where((P*SN).sum(1)<0,-1.,1.); confidence=torch.zeros(count,device='cuda')
fov=math.radians(42); res=cfg.get('resolution',256); ss=cfg.get('supersampling',2); size=res*ss; train=cfg.get('train_views',24); valid=cfg.get('validation_views',6); nt=train+valid
valid_indices=set(np.floor((np.arange(valid)+.5)*nt/valid).astype(int).tolist()); context=dr.RasterizeCudaContext(); cameras=[]
def save(t,path): Image.fromarray((t.detach().clamp(0,1).cpu().numpy()*255).round().astype(np.uint8)).save(path)
for i in range(nt):
    h=1-2*(i+.5)/nt; az=i*math.pi*(3-math.sqrt(5)); direction=up*h+(ref*math.cos(az)+side*math.sin(az))*math.sqrt(1-h*h); forward=-direction; right=np.cross(forward,up); right/=np.linalg.norm(right); down=np.cross(forward,right)
    R=np.stack([right,down,forward],1); rt=torch.tensor(R,dtype=torch.float32,device='cuda'); oriented=V@rt
    distance=float(torch.maximum(oriented[:,0].abs()/(.88*math.tan(fov/2))-oriented[:,2],oriented[:,1].abs()/(.88*math.tan(fov/2))-oriented[:,2]).max())+.02
    eye=direction*distance; E=torch.tensor(eye,dtype=torch.float32,device='cuda'); proj=torch.zeros(4,4,device='cuda'); proj[0,0]=proj[1,1]=1/math.tan(fov/2); proj[2,2]=(100+.01)/(100-.01); proj[2,3]=-2*.01*100/(100-.01); proj[3,2]=1
    camera=(V-E)@rt; clip=torch.cat([camera,torch.ones_like(camera[:,:1])],1)@proj.T
    # nvdiffrast uses float32 triangle IDs; rasterize bounded face blocks and
    # retain the closest fragment using camera-space depth and an integer ID.
    best_depth=torch.full((size,size),float('inf'),device='cuda'); ids=torch.zeros((size,size),dtype=torch.long,device='cuda'); best_bary=torch.zeros((size,size,2),device='cuda'); hit=torch.zeros((size,size),dtype=torch.bool,device='cuda')
    for start_face in range(0,len(f),4000000):
        rr,_=dr.rasterize(context,clip[None].contiguous(),T[start_face:start_face+4000000].contiguous(),[size,size]); rr=rr[0]; valid=rr[:,:,3]>0
        current_ids=(rr[:,:,3].long()-1+start_face).clamp_min(0); current_bary=torch.cat([rr[:,:,:2],1-rr[:,:,:2].sum(-1,keepdim=True)],-1)
        camera_depth=(camera[T[current_ids].long(),2]*current_bary).sum(-1); front=valid&(camera_depth<best_depth)
        best_depth=torch.where(front,camera_depth,best_depth); ids=torch.where(front,current_ids,ids); best_bary=torch.where(front[:,:,None],rr[:,:,:2],best_bary); hit|=valid
    t=T[ids].long(); bary=torch.cat([best_bary,1-best_bary.sum(-1,keepdim=True)],-1)
    xyz=(V[t]*bary[:,:,:,None]).sum(2); albedo=(C[t]*bary[:,:,:,None]).sum(2); depth=(camera[t,2]*bary).sum(2,keepdim=True)*hit[:,:,None]
    pn=N[t]; ps=V[t]; face=F.normalize(torch.cross(ps[:,:,1]-ps[:,:,0],ps[:,:,2]-ps[:,:,0],dim=-1),dim=-1); pn*=torch.where((pn*face[:,:,None]).sum(-1,keepdim=True)<0,-1.,1.)
    normal=F.normalize((pn*bary[:,:,:,None]).sum(2),dim=-1); normal*=torch.where((normal*(E-xyz)).sum(-1,keepdim=True)<0,-1.,1.)
    shade=cfg.get('ambient',.75)+cfg.get('diffuse',.25)*(normal*L).sum(-1,keepdim=True).clamp_min(0); image=(albedo*shade).clamp(0,1)*hit[:,:,None]; mask=hit.float()[:,:,None]; name='%03d'%i; split='validation' if i in valid_indices else 'train'
    if split=='train':
        cp=(P-E)@rt; grid=(cp[:,:2]/cp[:,2:3])*proj[0,0]; g=grid.reshape(1,1,-1,2); d=F.grid_sample(depth.permute(2,0,1)[None],g,align_corners=False)[0,0,0]; m=F.grid_sample(mask.permute(2,0,1)[None],g,align_corners=False)[0,0,0]
        cosine=(SN*F.normalize(E-P,dim=1)).sum(1); visible=(m>.999)&((d-cp[:,2]).abs()<max(s*.4,.0015))&(cp[:,2]>.01)&(grid.abs().max(1).values<1); select=visible&(cosine.abs()>confidence); signs[select]=torch.where(cosine[select]<0,-1.,1.); confidence[select]=cosine[select].abs()
    def ds(a): return F.avg_pool2d(a.permute(2,0,1)[None],ss)[0].permute(1,2,0)
    rgb=ds(image); alpha=ds(mask); dep=ds(depth*mask); np.savez(root/'teachers'/(name+'.npz'),rgb=rgb.cpu().numpy().astype(np.float32),alpha=alpha.cpu().numpy().astype(np.float32),depth=dep.cpu().numpy().astype(np.float32)); save(rgb+1-alpha,root/'teachers'/(name+'.png'))
    fx=res/(2*math.tan(fov/2)); cameras.append({'id':i,'img_name':name,'width':res,'height':res,'fx':fx,'fy':fx,'rotation':R.tolist(),'position':eye.tolist(),'split':split}); print('teacher',i,split,flush=True)
shade=cfg.get('ambient',.75)+cfg.get('diffuse',.25)*(SN*signs[:,None]*L).sum(1).clamp_min(0); init_color=np.clip(col*shade.cpu().numpy()[:,None],0,1); seen=(confidence>0).cpu().numpy(); initial_alpha=np.where(seen,.95,.3).astype(np.float32)
np.savez(root/'initial.npz',xyz=p.astype(np.float32),rgb=init_color.astype(np.float32),scales=sc,quaternions=quat,opacity=initial_alpha,center=center,extent=extent)
json.dump(cameras,open(root/'synthetic_normalized.json','w'))
for cam in cameras: cam['position']=(np.array(cam['position'])*extent+center).tolist()
json.dump(cameras,open(root/'synthetic_cameras.json','w'))
report={'vertices':len(v),'faces':len(f),'surface_area_normalized':total,'normal_method':'unsigned normal second moments; per-triangle alignment; training depth-verified visible orientation','normal_line_coherence_mean':float(sum(coherences)/nv),'sampled_face_radial_signed_mean':radial_sum/max(1,radial_count),'training_visible_sample_fraction':float(seen.mean()),'unseen_samples':'Low opacity; radial normal sign fallback. No held-out initialization.','notes':notes,'lighting':{'ambient':cfg.get('ambient',.75),'diffuse':cfg.get('diffuse',.25),'direction':light.tolist()}}
json.dump(report,open(root/'mesh_report.json','w'),indent=2)
json.dump({'directory':str(root),'initialization':str(root/'initial.npz'),'cameras':str(root/'synthetic_cameras.json'),'normalized_cameras':str(root/'synthetic_normalized.json'),'teachers':str(root/'teachers'),'report':str(root/'mesh_report.json'),'metrics':report,'previews':[str(root/'teachers'/('%03d.png'%i)) for i in sorted(valid_indices)[:3]]},open(root/'result.json','w'))
'''
def run(arguments,ctx):
    a=dict(arguments)
    if not Path(a['mesh']).is_file(): raise ValueError('mesh file does not exist')
    root=ctx.path('mesh_teachers'); root.mkdir(exist_ok=True); (root/'teachers').mkdir(exist_ok=True); a['_root']=str(root); config=root/'config.json'; config.write_text(json.dumps(a)); worker=root/'worker.py'; worker.write_text(WORKER)
    python=ctx.resources['trellis_python']; env=os.environ.copy()
    if 'gpu' in a: env['CUDA_VISIBLE_DEVICES']=str(a['gpu'])
    else:
        try:
            free=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True); env['CUDA_VISIBLE_DEVICES']=str(max(enumerate(int(x) for x in free.split()),key=lambda p:p[1])[0])
        except Exception: pass
    log=root/'teacher.log'
    with log.open('w') as f: p=subprocess.run([python,str(worker),str(config)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=7200)
    if p.returncode: raise RuntimeError('Mesh rasterization failed; '+str(log)+'\n'+log.read_text()[-6000:])
    return json.loads((root/'result.json').read_text())
