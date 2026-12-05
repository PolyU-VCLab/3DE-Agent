import json, os, subprocess, sys
from pathlib import Path

WORKER=r'''
import json, sys, hashlib, shutil, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from plyfile import PlyData,PlyElement
cfg=json.load(open(sys.argv[1])); root=Path(cfg['_root']); meta=json.load(open(cfg['analysis'])); data=np.load(meta['npz'],allow_pickle=False)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def write(v,p):
 p.parent.mkdir(parents=True,exist_ok=True); PlyData([PlyElement.describe(v,'vertex')],text=False,byte_order='<').write(str(p))
def quant(x): return np.quantile(x,[0,.1,.5,.9,1]).tolist() if len(x) else []
if meta.get('format')!='supported_surface_v1': raise ValueError('Unsupported support artifact version')
if sha(meta['source_ply'])!=meta['source_sha256'] or sha(meta['cameras'])!=meta['cameras_sha256']: raise ValueError('Source model/cameras changed since analysis; re-analyze')
step=float(data['spacing']); thickness=float(cfg['thickness']); grain=float(cfg['granularity']); color=np.asarray(cfg['color'],float); coverage=float(cfg['coverage'])
if color.shape!=(3,) or not np.isfinite(color).all() or np.any((color<0)|(color>1)): raise ValueError('color must be finite RGB in [0,1]')
if not 0<thickness<=step*1.5 or not np.isfinite(thickness): raise ValueError('Thickness must be positive and <= 1.5 support spacing; re-analyze at a suitable resolution for thicker material')
if not np.isfinite(grain) or grain<=0 or not np.isfinite(coverage) or not 0<=coverage<=1: raise ValueError('Invalid granularity or coverage')
X=data['positions'].astype(float); N=data['normals'].astype(float); U=data['tangent_u'].astype(float); V=data['tangent_v'].astype(float); edge=data['edge_distance'].astype(float); contact=data['contact_distance'].astype(float); confidence=data['confidence'].astype(float); occlusion=data['occlusion'].astype(float); exposure=data['exposure'].astype(float); source=data['source_rgb'].astype(float)
valid=(confidence>=cfg.get('min_confidence',.22))&(~data['blocked'])&np.isfinite(X).all(1)
if not valid.any(): raise ValueError('No reliable unblocked surface samples')
# Integer hash value noise is coherent in world coordinates across all cameras.
def hashval(keys,salt):
 k=np.asarray(keys,dtype=np.int64); h=(k[:,0]*73856093)^(k[:,1]*19349663)^(k[:,2]*83492791)^int(cfg.get('seed',19)+salt*97531); h=(h^(h>>13))*1274126177; h=h^(h>>16)
 return (h&0x7fffffff)/2147483647.
def noise(points,length,salt):
 q=points/length; k=np.floor(q).astype(np.int64); f=q-k; f=f*f*(3-2*f); out=np.zeros(len(q))
 for a in range(2):
  for b in range(2):
   for c in range(2):
    idx=np.array([a,b,c]); w=np.prod(np.where(idx[None],f,1-f),axis=1); out+=w*hashval(k+idx,salt)
 return out*2-1
fine=noise(X,max(grain,step*.3),1); medium=noise(X,max(grain*4,step*2),2); broad=noise(X,max(grain*14,step*6),3); detail=.45*fine+.35*medium+.2*broad; patch=np.clip((coverage-(.5+.5*noise(X,max(grain*7,step*4),4)))*5+.5,0,1)
if coverage==1: patch[:]=1
if coverage==0: patch[:]=0
# Source hue is not copied; local luminance preserves support texture and existing shade.
dist,idx=cKDTree(X).query(X,k=min(32,len(X)),workers=2); delta=X[idx]-X[:,None,:]; same=abs(np.sum(delta*N[:,None,:],axis=-1))<step*.8; luma=np.clip(source@np.array([.2126,.7152,.0722]),.02,1); ref=np.nanpercentile(np.where(same,luma[idx],np.nan),75,axis=1); inherited=np.clip(luma/np.maximum(ref,.04),.25,1.12)
contact_radius=step*cfg.get('contact_radius_relative',3); contact_field=np.exp(-contact/max(contact_radius,1e-9)); shade=(1-cfg.get('contact_darkening',.55)*contact_field)*(1-cfg.get('occlusion_strength',.25)*occlusion)*(1-cfg.get('retain_shading',.25)*(1-inherited)); shade*=1+cfg.get('detail_amplitude',.08)*detail; rgb=np.clip(color[None]*shade[:,None],0,1)
# No global vertical offset. Height approaches zero at contacts and observed support edges.
clearance=np.clip((contact-step*.2)/(step*.8+thickness*2),0,1); edge_factor=np.clip(edge/(step*1.4),.12,1); h=thickness*(.85+.15*detail)*(.12+.88*clearance)*edge_factor; center=X+N*(h*.5)[:,None]; sigma=np.minimum(step*.62,edge/2.6); sigma=np.minimum(sigma,np.maximum(contact/2.8,step*.14)); sigma=np.clip(sigma,step*.14,step*.65); normal_sigma=np.maximum(h/3,step*.012); alpha=cfg.get('opacity',.85)*patch*np.clip(confidence/.5,.3,1)*(.2+.8*clearance)*(1-cfg.get('exposure_strength',.8)*(1-exposure))
obstacles=data['obstacle_positions'].astype(float); collision=np.zeros(len(X),bool)
if len(obstacles):
 od,oi=cKDTree(obstacles).query(center,k=min(12,len(obstacles)),workers=2)
 if od.ndim==1: od=od[:,None]; oi=oi[:,None]
 D=obstacles[oi]-center[:,None,:]; along=np.sum(D*N[:,None,:],axis=-1); rad=np.linalg.norm(D-along[...,None]*N[:,None,:],axis=-1); collision=np.any((rad<sigma[:,None]*1.7)&(abs(along)<normal_sigma[:,None]*2)&(od<step*2),axis=1)
valid &= (alpha>.025)&(~collision)&(contact>step*.25)
if not valid.any() and coverage!=0: raise ValueError('Coverage/exposure leaves no depositable samples; no empty material written')
base=PlyData.read(meta['source_ply'])['vertex'].data; asset=np.zeros(valid.sum(),dtype=base.dtype); pos=center[valid]
for j,k in enumerate(['x','y','z']): asset[k]=pos[:,j]
C0=.28209479177387814
for j in range(3): asset['f_dc_'+str(j)]=(rgb[valid,j]-.5)/C0
asset['scale_0']=np.log(sigma[valid]); asset['scale_1']=np.log(sigma[valid]); asset['scale_2']=np.log(normal_sigma[valid]); asset['opacity']=np.log(np.clip(alpha[valid],.001,.999)/(1-np.clip(alpha[valid],.001,.999)))
if valid.any():
 quats=Rotation.from_matrix(np.stack([U[valid],V[valid],N[valid]],axis=-1)).as_quat()[:,[3,0,1,2]]
 for j in range(4): asset['rot_'+str(j)]=quats[:,j]
model=root/'model'; amodel=root/'asset'; composed=np.concatenate([base,asset]); out=model/'point_cloud/iteration_1/point_cloud.ply'; ap=amodel/'point_cloud/iteration_1/point_cloud.ply'; write(composed,out); write(asset,ap)
source_model=Path(meta['source_model']); source_model=source_model if source_model.is_dir() else Path(meta['source_ply']).parents[2]
for dest in [model,amodel]:
 shutil.copy2(meta['cameras'],dest/'cameras.json')
 for name in ['cfg_args','exposure.json']:
  p=source_model/name
  if p.is_file(): shutil.copy2(p,dest/name)
 if not (dest/'cfg_args').exists():
  nrest=len([k for k in base.dtype.names if k.startswith('f_rest_')]); degree=round(math.sqrt(nrest/3+1)-1); (dest/'cfg_args').write_text("Namespace(sh_degree=%d,white_background=False,train_test_exp=False,data_device='cuda',source_path='',model_path=%r,images='images',resolution=-1,eval=False)"%(degree,str(dest)))
written=PlyData.read(str(out))['vertex'].data; frozen=written[:len(base)].tobytes()==base.tobytes(); camera_exact=sha(model/'cameras.json')==meta['cameras_sha256']; assert frozen and camera_exact
indices=np.where(valid)[0]; np.savez_compressed(root/'deposition.npz',support_indices=indices,color=rgb[valid].astype('f4'),thickness=h[valid].astype('f4'),opacity=alpha[valid].astype('f4'),contact_field=contact_field[valid].astype('f4'),support_offset=(h[valid]*.5).astype('f4'))
report={'base_rows_exact':frozen,'base_geometry_and_appearance_exact':frozen,'all_registered_cameras_bytes_exact':camera_exact,'registered_camera_count':len(json.load(open(meta['cameras']))),'base_points':len(base),'coating_points':len(asset),'asset_index_range':[len(base),len(composed)],'supported_fraction_deposited':float(valid.mean()),'contact_samples_deposited':int(((contact<step*3)&valid).sum()),'blocked_samples_rejected':int(data['blocked'].sum()),'collision_samples_rejected':int(collision.sum()),'thickness_quantiles':quant(h[valid]),'opacity_quantiles':quant(alpha[valid]),'tangent_sigma_quantiles':quant(sigma[valid]),'source_analysis':cfg['analysis'],'material_parameters':{k:v for k,v in cfg.items() if k not in ['_root','python']},'no_op':coverage==0,'limitations':['Base scene is not relit; contact shading is a local geometric approximation.','Sparse or unseen depth support remains sparse; inspect held-out views for holes.','Gaussian footprints have decaying tails, not hard mesh edges.']}
json.dump(report,open(root/'report.json','w'),indent=2); json.dump({'model':str(model),'point_cloud':str(out),'asset_model':str(amodel),'asset_ply':str(ap),'cameras':str(model/'cameras.json'),'diagnostics':report,'report':str(root/'report.json'),'deposition':str(root/'deposition.npz')},open(root/'result.json','w'),indent=2)
'''

def run(arguments,ctx):
 a=dict(arguments); pre=a.get('preview_views',[]); val=a.get('validation_views',[]); meta=json.loads(Path(a['analysis']).read_text())
 if len(set(pre))!=len(pre) or len(set(val))!=len(val) or set(pre)&set(val) or set(val)&set(meta.get('views',[])): raise ValueError('Held-out cameras must be distinct from analysis and preview cameras')
 root=ctx.path('surface_coating'); root.mkdir(exist_ok=True); a['_root']=str(root); config=root/'config.json'; config.write_text(json.dumps(a)); worker=ctx.path('surface_coating_worker.py'); worker.write_text(WORKER); python=sys.executable; env=os.environ.copy(); env.update({'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2'}); log=root/'coating.log'
 with log.open('w') as f: p=subprocess.run([python,str(worker),str(config)],stdout=f,stderr=subprocess.STDOUT,timeout=1800,env=env)
 if p.returncode: raise RuntimeError('Coating failed: '+str(log)+'\n'+log.read_text()[-6000:])
 result=json.loads((root/'result.json').read_text())
 for label,views in [('preview',pre),('held_out',val)]:
  if views: result[label]=ctx.call('render_gaussian',{'model':result['model'],'cameras':result['cameras'],'views':views,'resolution':a.get('resolution',600)})
 return result
