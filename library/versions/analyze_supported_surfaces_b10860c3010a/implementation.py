import json, os, subprocess, sys
from pathlib import Path

WORKER=r'''
import json, sys, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw
from plyfile import PlyData
cfg=json.load(open(sys.argv[1])); root=Path(cfg['_root']); rng=np.random.default_rng(cfg.get('seed',17))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def plypath(p):
 p=Path(p)
 if p.is_file(): return p
 fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not fs: raise ValueError('No Gaussian PLY found')
 return max(fs,key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
def unit(a): return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def aggregate(keys,arrays,weights):
 uniq,inv=np.unique(keys,axis=0,return_inverse=True); total=np.bincount(inv,weights=weights); result=[]
 for a in arrays:
  if a.ndim==1: result.append(np.bincount(inv,weights=a*weights)/np.maximum(total,1e-12))
  else: result.append(np.column_stack([np.bincount(inv,weights=a[:,j]*weights)/np.maximum(total,1e-12) for j in range(a.shape[1])]))
 return uniq,inv,total,result
raw=json.load(open(cfg['cameras']))
if not isinstance(raw,list): raise ValueError('Expected Gaussian cameras.json list')
lookup={c['img_name']:c for c in raw}
if len(set(cfg['views']))!=len(cfg['views']) or len(cfg['views'])<2: raise ValueError('Need distinct registered views')
for name in cfg['views']:
 if name not in lookup: raise ValueError('Unregistered view '+name)
centers=np.asarray([c['position'] for c in raw],float); origin=np.median(centers,axis=0); scale=float(np.median(np.linalg.norm(centers-origin,axis=1)))
if not np.isfinite(scale) or scale<1e-7: raise ValueError('Insufficient registered camera baseline')
step=float(cfg.get('spacing',scale*cfg.get('spacing_fraction',.008)))
if not np.isfinite(step) or step<=0: raise ValueError('Invalid spacing')
prior=np.asarray(cfg.get('world_up',-np.mean([np.asarray(c['rotation'])[:,1] for c in raw],axis=0)),float)
if not np.isfinite(prior).all() or np.linalg.norm(prior)<1e-6: raise ValueError('Ambiguous up; supply world_up')
prior=unit(prior); cloud=[]; normals=[]; vids=[]; colors=[]; selection=[]; footprints=[]; framecache={}; stride=cfg.get('pixel_stride',2)
for vi,name in enumerate(cfg['views']):
 c=lookup[name]; f=cfg['frames'][name]; d=np.load(f['depth'],allow_pickle=False).squeeze().astype(float)
 if d.ndim!=2: raise ValueError('Depth must be HxW camera-z .npy')
 h,w=d.shape; R=np.asarray(c['rotation'],float); C=np.asarray(c['position'],float)
 if not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0: raise ValueError('Invalid C2W camera')
 if abs(w/h-c['width']/c['height'])>.01: raise ValueError('Depth aspect ratio differs from camera')
 fx=c['fx']*w/c['width']; fy=c['fy']*h/c['height']; cx=c.get('cx',c['width']/2)*w/c['width']; cy=c.get('cy',c['height']/2)*h/c['height']
 yy,xx=np.mgrid[:h,:w]; world=np.stack([(xx-cx)*d/fx,(yy-cy)*d/fy,d],-1)@R.T+C
 dx=world[1:-1,2:]-world[1:-1,:-2]; dy=world[2:,1:-1]-world[:-2,1:-1]; cross=np.cross(dx,dy); nn=unit(cross); nn*=np.where((nn@prior)<0,-1,1)[...,None]; foot=d[1:-1,1:-1]/min(fx,fy)
 edge=np.maximum(np.linalg.norm(dx,axis=-1),np.linalg.norm(dy,axis=-1)); valid=np.isfinite(world[1:-1,1:-1]).all(-1)&(d[1:-1,1:-1]>0)&(d[1:-1,1:-1]<scale*cfg.get('max_depth_scale',2.5))&(edge<np.maximum(foot*7,step*2.5))&(np.linalg.norm(cross,axis=-1)>1e-12)
 sample=np.zeros_like(valid); sample[::stride,::stride]=True; valid &= sample; y,x=np.where(valid); y+=1; x+=1
 rgb=np.array(Image.open(f['rgb']).convert('RGB').resize((w,h)),float)/255 if f.get('rgb') else np.full((h,w,3),.5)
 mask=np.array(Image.open(f['mask']).convert('L').resize((w,h),Image.Resampling.NEAREST))>127 if f.get('mask') else np.ones((h,w),bool)
 cloud.append(world[y,x]); normals.append(nn[y-1,x-1]); vids.append(np.full(len(x),vi)); colors.append(rgb[y,x]); selection.append(mask[y,x]); footprints.append(foot[y-1,x-1]); framecache[name]=(w,h,rgb)
P=np.concatenate(cloud); N=np.concatenate(normals); V=np.concatenate(vids); RGB=np.concatenate(colors); M=np.concatenate(selection); F=np.concatenate(footprints)
if len(P)<100: raise ValueError('Not enough valid registered depth evidence')
up=prior.copy(); up_note='explicit world_up'
if 'world_up' not in cfg:
 ns=N[(N@prior)>.65]
 if len(ns)<100: raise ValueError('No dominant upward surface; supply world_up')
 ns=ns[rng.choice(len(ns),min(10000,len(ns)),replace=False)]; candidates=ns[rng.choice(len(ns),min(100,len(ns)),replace=False)]; best=max(candidates,key=lambda n:int(np.sum(ns@n>.985)))
 for _ in range(3): best=unit(ns[(ns@best)>.985].mean(0))
 up=best; up_note='camera-up prior refined by dominant depth-normal consensus'
a=np.eye(3)[np.argmin(abs(up))]; u=unit(np.cross(up,a)); v=np.cross(up,u); basis=np.column_stack([u,v,up]); local=P@basis; slope_cos=np.cos(np.deg2rad(cfg.get('max_slope_degrees',40))); chosen=M&(N@up>slope_cos)
if cfg.get('bounds') is not None:
 b=np.asarray(cfg['bounds'],float)
 if b.shape!=(2,3) or not np.isfinite(b).all() or np.any(b[1]<=b[0]): raise ValueError('Invalid bounds')
 chosen &= ((P>=b[0])&(P<=b[1])).all(1)
ids=np.where(chosen)[0]
if len(ids)<100: raise ValueError('No upward surface evidence in region')
ply=plypath(cfg['model']); g=PlyData.read(str(ply))['vertex'].data; required=['x','y','z','opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
if any(k not in g.dtype.names for k in required): raise ValueError('Expected standard Gaussian PLY')
gp=np.column_stack([g[k] for k in ['x','y','z']]); gs=np.exp(np.column_stack([g['scale_'+str(i)] for i in range(3)])); op=1/(1+np.exp(-np.clip(g['opacity'],-30,30))); compact=np.isfinite(gp).all(1)&np.isfinite(gs).all(1)&(gs.max(1)<step*cfg.get('compactness_relative',4))&(gs.min(1)>1e-8)&(op>.08); ci=np.where(compact)[0]
if len(ci)<20: raise ValueError('No compact Gaussian support at requested spacing')
dd,jj=cKDTree(gp[ci]).query(P[ids],k=8,workers=2); gi=ci[jj]; q=unit(np.stack([g['rot_'+str(j)][gi] for j in range(4)],-1)); rot=Rotation.from_quat(q[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*gi.shape,3,3)
delta=P[ids,None,:]-gp[gi]; ell=np.einsum('nkji,nkj->nki',rot,delta)/np.maximum(gs[gi],step*.06); maha=np.linalg.norm(ell,axis=-1); close=np.linalg.norm(delta,axis=-1)<np.maximum(step*2.5,F[ids,None]*3); small=gs[gi].argmin(-1); gn=np.take_along_axis(rot,small[...,None,None],axis=-1)[...,0]; flat=gs[gi].min(-1)/np.maximum(gs[gi].max(-1),1e-12); align=abs(np.sum(gn*N[ids,None,:],axis=-1))
# Low alpha is normal in dense reconstructions: normalize its reliability, not its material brightness.
evidence=np.exp(-.5*(maha/2)**2)*close*np.sqrt(np.minimum(1,op[gi]/.15))*np.where(flat<.55,.35+.65*align,.65); covconf=evidence.max(1); ids=ids[covconf>.12]; covconf=covconf[covconf>.12]
if len(ids)<50: raise ValueError('Depth not anchored by compact Gaussian covariance')
keys=np.floor(local[ids]/np.array([step,step,step*2])).astype(np.int64); weights=covconf*np.maximum(N[ids]@up,.1); k,inv,total,arr=aggregate(keys,[local[ids],N[ids],RGB[ids],covconf],weights); L,SN,SC,CC=arr; SN=unit(SN); count=np.bincount(inv); uv=(k[:,:2]+.5)*step; sln=SN@basis; slopes=-sln[:,:2]/np.maximum(sln[:,2,None],.1); L[:,2]+=np.sum((uv-L[:,:2])*slopes,axis=1); L[:,:2]=uv
pairs=np.unique(np.stack([inv,V[ids]],1),axis=0); views=np.bincount(pairs[:,0],minlength=len(k)); supp=(count>=2)&(views>=cfg.get('min_views',1)); L=L[supp]; SN=SN[supp]; SC=SC[supp]; CC=CC[supp]; views=views[supp]; count=count[supp]; X=L@basis.T
if len(X)<30: raise ValueError('Insufficient supported cells')
# Bounded local robust planes cannot interpolate across levels or support discontinuities.
d,ii=cKDTree(X).query(X,k=min(20,len(X)),workers=2); nb=L[ii]-L[:,None,:]; slope=-(SN@basis)[:,:2]/np.maximum((SN@basis)[:,2,None],.1); pred=np.sum(nb[:,:,:2]*slope[:,None,:],axis=-1); residual=abs(nb[:,:,2]-pred); w=np.exp(-.5*(d/(step*1.8))**2)*(d<step*3)*(residual<step*.8); A=np.concatenate([nb[:,:,:2],np.ones((*nb.shape[:2],1))],-1); ATA=np.einsum('nki,nk,nkj->nij',A,w,A)+np.diag([step*step*.03,step*step*.03,.001])[None]; ATb=np.einsum('nki,nk,nk->ni',A,w,nb[:,:,2]); coef=np.linalg.solve(ATA,ATb); goodfit=(w.sum(1)>4)&(np.linalg.norm(coef[:,:2],axis=1)<np.tan(np.deg2rad(cfg.get('max_slope_degrees',40)))); L[goodfit,2]+=np.clip(coef[goodfit,2],-step*.35,step*.35); SN[goodfit]=unit(np.column_stack([-coef[goodfit,:2],np.ones(goodfit.sum())])@basis.T); X=L@basis.T
error=np.sqrt(np.sum(w*(nb[:,:,2]-np.einsum('nki,ni->nk',A,coef))**2,1)/np.maximum(w.sum(1),1)); conf=CC*np.minimum(1,count/4)*(.7+.3*np.minimum(1,views/2))*np.exp(-.5*(error/(step*.6))**2); keep=conf>=cfg.get('min_confidence',.22); X=X[keep]; SN=SN[keep]; SC=SC[keep]; views=views[keep]; conf=conf[keep]
if len(X)<30: raise ValueError('No reliable support after local confidence checks')
if len(X)>cfg.get('max_samples',200000): raise ValueError('Too many samples: increase spacing/constrain bounds; random thinning would make holes')
# Discover broad planar patches from observations, never from a memorized level or footprint.
planeid=np.full(len(X),-1); planes=[]; remaining=np.ones(len(X),bool)
for pi in range(5):
 pool=np.where(remaining)[0]
 if len(pool)<250: break
 sub=pool[rng.choice(len(pool),min(5000,len(pool)),replace=False)]; seeds=pool[rng.choice(len(pool),min(100,len(pool)),replace=False)]; best=None; bestscore=0
 for seed in seeds:
  nn=SN[seed]; off=X[seed]@nn; score=((abs(X[sub]@nn-off)<step*.65)&(SN[sub]@nn>.94)).sum()
  if score>bestscore: bestscore=score; best=(nn,off)
 if bestscore<max(80,len(sub)*.035): break
 nn,off=best; inside=remaining&(abs(X@nn-off)<step*.65)&(SN@nn>.94)
 for it in range(3):
  pts=X[inside]; center=pts.mean(0); cov=(pts-center).T@(pts-center)/len(pts); ev,evec=np.linalg.eigh(cov); nn=evec[:,0]
  if nn@up<0: nn=-nn
  off=center@nn; inside=remaining&(abs(X@nn-off)<step*.65)&(SN@nn>.94)
 if inside.sum()<250 or np.sqrt(ev[1])<step*6: break
 X[inside]+=((off-X[inside]@nn)/max(nn@up,.2))[:,None]*up; SN[inside]=nn; planeid[inside]=pi; remaining[inside]=False; planes.append((nn,off))
L=X@basis; mergekey=np.column_stack([np.floor(L[:,:2]/step).astype(int),np.where(planeid>=0,planeid+1,-np.floor(L[:,2]/(2*step)).astype(int)-100000)]); _,_,_,ar=aggregate(mergekey,[X,SN,SC,conf,views],np.maximum(conf,.01)); X,SN,SC,conf,vv=ar; SN=unit(SN); views=np.rint(vv).astype(int); L=X@basis
extra=[]; extraN=[]; extraC=[]; extraF=[]; extraV=[]
for nn,off in planes:
 si=np.where((abs(X@nn-off)<step*.1)&(SN@nn>.99))[0]
 if len(si)<100: continue
 ij=np.floor(L[si,:2]/step).astype(int); occ={tuple(k):int(i) for k,i in zip(ij,si)}; candidates=set()
 for key in occ:
  for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
   q=(key[0]+dx,key[1]+dy)
   if q not in occ: candidates.add(q)
 for key in sorted(candidates):
  adj=[occ[(key[0]+dx,key[1]+dy)] for dx in [-1,0,1] for dy in [-1,0,1] if (dx or dy) and (key[0]+dx,key[1]+dy) in occ]
  if len(adj)<6: continue
  uv=(np.asarray(key)+.5)*step; ph=(off-np.dot(uv,np.array([nn@u,nn@v])))/max(nn@up,.2); extra.append(uv[0]*u+uv[1]*v+ph*up); extraN.append(nn); extraC.append(np.mean(SC[adj],0)); extraF.append(np.mean(conf[adj])*.8); extraV.append(np.min(views[adj]))
if extra:
 X=np.concatenate([X,extra]); SN=np.concatenate([SN,extraN]); SC=np.concatenate([SC,extraC]); conf=np.concatenate([conf,extraF]); views=np.concatenate([views,extraV]); L=X@basis
if len(X)>cfg.get('max_samples',200000): raise ValueError('Interpolation exceeds max_samples; increase spacing')
d,ii=cKDTree(X).query(X,k=min(32,len(X)),workers=2); delta=X[ii]-X[:,None,:]; dz=np.sum(delta*SN[:,None,:],axis=-1); lateral=delta-dz[...,None]*SN[:,None,:]; sector=np.floor((np.arctan2(lateral@v,lateral@u)+np.pi)*8/(2*np.pi)).astype(int)%8; occupied=np.zeros((len(X),8),bool)
for s in range(8): occupied[:,s]=np.any((sector==s)&(d>step*.3)&(d<step*2.6)&(abs(dz)<step*.65),axis=1)
edge=occupied.sum(1)<6; edge_distance=cKDTree(X[edge]).query(X,workers=2)[0]+step*.4 if edge.any() else np.full(len(X),step*4)
# Obstacles require a coherent steep local patch, not just noisy depth derivatives.
ob=(N@up)<min(.55,slope_cos); OP=P[ob]; ON=N[ob]
if len(OP):
 _,oi=np.unique(np.floor(OP/(step*.65)).astype(np.int64),axis=0,return_index=True); OP=OP[oi]; ON=ON[oi]
 if len(OP)>24:
  dd,jj=cKDTree(OP).query(OP,k=24,workers=2); pp=OP[jj]; ww=(dd<step*4)*np.exp(-.5*(dd/(step*2))**2); mean=np.sum(pp*ww[...,None],1)/np.maximum(ww.sum(1)[:,None],1e-9); centered=pp-mean[:,None,:]; cov=np.einsum('nki,nk,nkj->nij',centered,ww,centered)/np.maximum(ww.sum(1)[:,None,None],1e-9); ev,vec=np.linalg.eigh(cov); normal=vec[:,:,0]; coherent=(abs(normal@up)<.65)&(ev[:,0]<ev[:,1]*.6)&((dd<step*4).sum(1)>=6); OP=OP[coherent]; ON=normal[coherent]
contact=np.full(len(X),step*24); ao=np.zeros(len(X)); blocked=np.zeros(len(X),bool)
if len(OP):
 ot=cKDTree(OP)
 for start in range(0,len(X),10000):
  sl=slice(start,min(start+10000,len(X))); dist,j=ot.query(X[sl],k=min(64,len(OP)),workers=2)
  if dist.ndim==1: dist=dist[:,None]; j=j[:,None]
  D=OP[j]-X[sl,None,:]; height=np.sum(D*SN[sl,None,:],axis=-1); lateral=D-height[...,None]*SN[sl,None,:]; rad=np.linalg.norm(lateral,axis=-1); valid=(height>step*1.5)&(height<step*12)&(dist<step*16); contact[sl]=np.min(np.where(valid,rad,step*24),axis=1); blocked[sl]=np.any(valid&(rad<step*.5)&(height<step*4),axis=1); angle=np.floor((np.arctan2(lateral@v,lateral@u)+np.pi)*8/(2*np.pi)).astype(int)%8; weight=np.where(valid,np.exp(-rad/(step*6))*np.clip(height/np.maximum(rad,step*.4),0,1),0); ao[sl]=np.mean(np.column_stack([np.max(np.where(angle==s,weight,0),axis=1) for s in range(8)]),axis=1)
column_step=step*2; ck=np.floor(local[:,:2]/column_step).astype(np.int64); uk,iv=np.unique(ck,axis=0,return_inverse=True); top=np.full(len(uk),-np.inf); np.maximum.at(top,iv,local[:,2]); cd,cj=cKDTree((uk+.5)*column_step).query(L[:,:2],workers=2); overhead=top[cj]-L[:,2]; exposure=np.where((cd<column_step*.8)&(overhead>step*8),.18,1.); conf*=np.where(blocked,.15,1.); T1=unit(np.cross(SN,np.broadcast_to(v,SN.shape))); T2=np.cross(SN,T1)
np.savez_compressed(root/'surfaces.npz',positions=X.astype('f4'),normals=SN.astype('f4'),tangent_u=T1.astype('f4'),tangent_v=T2.astype('f4'),source_rgb=SC.astype('f4'),confidence=conf.astype('f4'),view_count=views.astype('i2'),edge_distance=edge_distance.astype('f4'),contact_distance=contact.astype('f4'),occlusion=ao.astype('f4'),exposure=exposure.astype('f4'),blocked=blocked,obstacle_positions=OP.astype('f4'),obstacle_normals=ON.astype('f4'),world_up=up,world_basis=basis,spacing=step,scene_scale=scale)
overlays=[]
for name in cfg['views']:
 c=lookup[name]; ww,hh,rgb=framecache[name]; dep=np.load(cfg['frames'][name]['depth'],allow_pickle=False).squeeze(); cam=(X-np.asarray(c['position']))@np.asarray(c['rotation']); z=cam[:,2]; px=np.rint(c['fx']*ww/c['width']*cam[:,0]/np.maximum(z,1e-9)+c.get('cx',c['width']/2)*ww/c['width']).astype(int); py=np.rint(c['fy']*hh/c['height']*cam[:,1]/np.maximum(z,1e-9)+c.get('cy',c['height']/2)*hh/c['height']).astype(int); valid=(z>0)&(px>=0)&(py>=0)&(px<ww)&(py<hh); jj=np.where(valid)[0]; jj=jj[abs(dep[py[jj],px[jj]]-z[jj])<step*3]; image=Image.fromarray((rgb*255).astype('uint8')); draw=ImageDraw.Draw(image)
 for j in jj[::max(1,len(jj)//18000)]:
  color=(240,60,30) if contact[j]<step*3 else ((240,190,30) if edge[j] else (30,int(80+160*conf[j]),210)); draw.ellipse((px[j]-1,py[j]-1,px[j]+1,py[j]+1),fill=color)
 path=root/('support_%03d.png'%cfg['views'].index(name)); image.save(path); overlays.append(str(path))
meta={'format':'supported_surface_v1','source_model':cfg['model'],'source_ply':str(ply),'source_sha256':sha(ply),'cameras':cfg['cameras'],'cameras_sha256':sha(cfg['cameras']),'npz':str(root/'surfaces.npz'),'spacing':step,'scene_scale':scale,'world_up':up.tolist(),'up_estimation':up_note,'views':cfg['views'],'counts':{'surface_samples':len(X),'obstacle_samples':len(OP),'contact_samples':int((contact<step*3).sum()),'blocked_samples':int(blocked.sum()),'edge_samples':int(edge.sum()),'overhead_samples':int((exposure<1).sum()),'planar_patches':len(planes),'bounded_hole_samples':len(extra)},'confidence_quantiles':np.quantile(conf,[0,.1,.5,.9,1]).tolist(),'limitations':['Depth-visible support only; unseen surfaces are not extrapolated.','Occlusion is a bounded geometric proxy, not full illumination or volumetric simulation.','Depths must be registered camera-z in original scene units.'],'overlay_legend':{'red':'near coherent obstacle','yellow':'support boundary','cyan':'support confidence'},'overlays':overlays}
json.dump(meta,open(root/'surfaces.json','w'),indent=2); json.dump({'analysis':str(root/'surfaces.json'),'samples':str(root/'surfaces.npz'),'images':overlays,'diagnostics':meta},open(root/'result.json','w'),indent=2)
'''

def run(arguments,ctx):
 a=dict(arguments); root=ctx.path('supported_surfaces'); root.mkdir(exist_ok=True); a['_root']=str(root); frames=dict(a.get('frames',{})); missing=[v for v in a['views'] if v not in frames]
 if missing:
  r=ctx.call('render_gaussian',{'model':a['model'],'cameras':a['cameras'],'views':missing,'resolution':a.get('resolution',600)})
  for name in missing:
   stem=Path(name).stem; dp=Path(r['depth'])/(stem+'.npy'); rp=Path(r['rgb'])/(stem+'.png')
   if not dp.exists(): raise ValueError('Renderer did not supply registered camera-z depth '+str(dp))
   frames[name]={'depth':str(dp),'rgb':str(rp)}
 a['frames']=frames; config=root/'config.json'; config.write_text(json.dumps(a)); worker=ctx.path('supported_surfaces_worker.py'); worker.write_text(WORKER); python=sys.executable; log=root/'analysis.log'; env=os.environ.copy(); env.update({'OPENBLAS_NUM_THREADS':'2','OMP_NUM_THREADS':'2'})
 with log.open('w') as f: p=subprocess.run([python,str(worker),str(config)],stdout=f,stderr=subprocess.STDOUT,timeout=1800,env=env)
 if p.returncode: raise RuntimeError('Surface analysis failed: '+str(log)+'\n'+log.read_text()[-6000:])
 return json.loads((root/'result.json').read_text())
