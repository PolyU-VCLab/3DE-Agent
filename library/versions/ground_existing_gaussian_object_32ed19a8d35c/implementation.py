import json, os, sys, subprocess
from pathlib import Path

WORKER=r'''
import json, sys, shutil, hashlib, math
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_dilation
from PIL import Image, ImageDraw
A=json.load(open(sys.argv[1])); root=Path(A['_root']); stage=sys.argv[2]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def plypath(p):
 p=Path(p)
 if p.is_file(): return p
 fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not fs: raise ValueError('No Gaussian PLY found')
 return max(fs,key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
def readply(p):
 types={'char':'i1','uchar':'u1','short':'i2','ushort':'u2','int':'i4','uint':'u4','float':'f4','double':'f8','float32':'f4','float64':'f8'}
 with open(p,'rb') as f:
  if f.readline().strip()!=b'ply': raise ValueError('Expected PLY')
  props=[]; first=None; current=None; count=None; endian=None
  while True:
   line=f.readline()
   if not line: raise ValueError('Truncated PLY header')
   t=line.decode('ascii').split()
   if t and t[0]=='format': endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(t[1])
   if t and t[0]=='element':
    current=t[1]
    if first is None: first=current
    if current=='vertex': count=int(t[2])
   if t and t[0]=='property' and current=='vertex':
    if t[1] not in types: raise ValueError('Only binary scalar vertex properties supported')
    props.append((t[2],types[t[1]]))
   if t and t[0]=='end_header': offset=f.tell(); break
 if endian is None or first!='vertex' or count is None: raise ValueError('Binary PLY with vertex first required for byte-exact patching')
 dtype=np.dtype([(k,endian+t) for k,t in props]); return np.memmap(p,dtype=dtype,mode='r',offset=offset,shape=(count,)),dtype,offset
cams=json.load(open(A['cameras'])); lookup={c['img_name']:c for c in cams}
if not isinstance(cams,list) or len(lookup)!=len(cams): raise ValueError('Expected unique registered cameras')
for c in cams:
 R=np.asarray(c['rotation'],float)
 if not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0: raise ValueError('Invalid C2W camera rotation')
def project(p,name,w,h):
 c=lookup[name]; q=(p-np.asarray(c['position']))@np.asarray(c['rotation']); z=q[:,2]
 uv=(q[:,:2]/np.maximum(z[:,None],1e-12)*[c['fx'],c['fy']]+[c.get('cx',c['width']/2),c.get('cy',c['height']/2)])*[w/c['width'],h/c['height']]
 return uv,z
def frame(name,path):
 if name not in lookup: raise ValueError('Unregistered view '+name)
 m=np.asarray(Image.open(path).convert('L'))>127; h,w=m.shape; c=lookup[name]
 if abs(w/h-c['width']/c['height'])>.01: raise ValueError('Mask/camera aspect mismatch')
 return m
def dep(name,path,shape):
 d=np.asarray(np.load(path,allow_pickle=False)).squeeze()
 if d.ndim!=2 or abs(d.shape[1]/d.shape[0]-shape[1]/shape[0])>.01: raise ValueError('Expected registered camera-z depth')
 if d.shape!=shape: d=np.asarray(Image.fromarray(d.astype('f4')).resize((shape[1],shape[0]),Image.Resampling.NEAREST))
 return d
def ids(value,N):
 out=np.zeros(N,bool)
 if value is None: return out
 if isinstance(value,str):
  value=np.load(value,allow_pickle=False)
  if isinstance(value,np.lib.npyio.NpzFile):
   if 'indices' not in value: raise ValueError('Index NPZ must contain indices')
   value=value['indices']
 a=np.asarray(value)
 if a.dtype==bool:
  if a.shape!=(N,): raise ValueError('Boolean mask must match CURRENT model row count')
  return a.copy()
 if a.ndim!=1 or (len(a) and (not np.issubdtype(a.dtype,np.integer) or a.min()<0 or a.max()>=N)): raise ValueError('Invalid current-model indices')
 out[a.astype('int64')]=True; return out
def bounds(p,b):
 b=np.asarray(b,float)
 if b.shape!=(2,3) or not np.isfinite(b).all() or (b[1]<=b[0]).any(): raise ValueError('Invalid world bounds')
 return ((p>=b[0])&(p<=b[1])).all(1)
def wquant(x,w,q):
 order=np.argsort(x); cw=np.cumsum(w[order]); return float(np.interp(q*cw[-1],cw,x[order]))
def model(p,dest):
 dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
 src=Path(A['model'])
 if src.is_dir():
  for f in src.iterdir():
   if f.is_file() and f.suffix!='.ply': shutil.copy2(f,dest/f.name)
 pp=dest/'point_cloud/iteration_1/point_cloud.ply'; pp.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,pp); shutil.copy2(A['cameras'],dest/'cameras.json')
 if not (dest/'cfg_args').exists():
  (dest/'cfg_args').write_text("Namespace(sh_degree=3, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%str(dest))
 return pp

def maskselect(P,axes,masks,depths,dilation,dt):
 # Votes count actual depth-near covariance samples; silhouette completion is kept separate.
 votes=np.zeros(len(P),int); hull=np.ones(len(P),bool); exclusions=np.zeros(len(P),bool)
 for name,path in masks.items():
  m=frame(name,path); m=binary_dilation(m,iterations=dilation) if dilation else m; h,w=m.shape
  if name not in depths: raise ValueError('Every object mask requires registered camera-z depth')
  d=dep(name,depths[name],m.shape); anyhit=np.zeros(len(P),bool); inmask=np.zeros(len(P),bool); contrad=np.zeros(len(P),bool)
  for start in range(0,len(P),100000):
   stop=min(start+100000,len(P)); ps=P[start:stop]; aa=axes[start:stop]; hit=np.zeros(len(ps),bool); inside=np.zeros(len(ps),bool); seen_out=np.zeros(len(ps),bool)
   for off in [np.zeros_like(ps)]+[sign*aa[:,:,j] for j in range(3) for sign in [-1,1]]:
    uv,z=project(ps+off,name,w,h); uv=np.rint(np.clip(uv,-1e8,1e8)).astype(int); ok=(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h); ii=np.where(ok)[0]; ms=np.zeros(len(ps),bool); dd=np.zeros(len(ps)); ms[ii]=m[uv[ii,1],uv[ii,0]]; dd[ii]=d[uv[ii,1],uv[ii,0]]
    visible=ok&np.isfinite(dd)&(dd>0)&(z<=dd+dt); hit|=ms&visible&(abs(z-dd)<=dt); inside|=ms
    seen_out|=visible&~ms
   anyhit[start:stop]=hit; inmask[start:stop]=inside; contrad[start:stop]=seen_out&~inside
  votes+=anyhit; hull &= inmask&~contrad
 return votes,hull

if stage=='diagnostics':
 result=json.load(open(root/'result.json')); rr=json.load(open(root/'renders.json')); z=np.load(root/'provenance.npz'); reports={}; crops=[]
 endpoints=[z['base_before'],z['base_after'],z['support_contact']]
 for i,name in enumerate(A.get('preview_views',[])+A['held_out_views']):
  images={k:Image.open(Path(v['rgb'])/(Path(name).stem+'.png')).convert('RGB') for k,v in rr.items()}; w,h=images['before'].size
  before=np.asarray(images['membership_before'],float).max(2)/255; after=np.asarray(images['membership_after'],float).max(2)/255; union=(before>.01)|(after>.01)
  report={'held_out':name in A['held_out_views'],'visible_selected_pixels_before':int((before>.01).sum()),'visible_selected_pixels_after':int((after>.01).sum())}
  if name in A.get('held_out_masks',{}):
   m=np.asarray(Image.open(A['held_out_masks'][name]).convert('L').resize((w,h),Image.Resampling.NEAREST))>127; pred=before>.1
   report['independent_selection_iou_before']=float((pred&m).sum()/max(1,(pred|m).sum()))
  uv,zz=project(np.array(endpoints),name,w,h); visible=(zz>0)&np.isfinite(uv).all(1)
  report['projected_base_to_plane_gap_before_px']=float(np.linalg.norm(uv[0]-uv[2])) if visible[[0,2]].all() else None
  report['projected_base_to_plane_gap_after_px']=float(np.linalg.norm(uv[1]-uv[2])) if visible[[1,2]].all() else None
  # Lines are projected finite-covariance contact estimates, not generated target silhouettes.
  ann=images['after'].copy(); draw=ImageDraw.Draw(ann)
  for j,color in [(0,'red'),(1,'cyan'),(2,'yellow')]:
   if visible[j] and abs(uv[j]).max()<1e6:
    x,y=uv[j]; draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
  if visible.all() and abs(uv).max()<1e6: draw.line([tuple(uv[0]),tuple(uv[2])],fill='red',width=2)
  yy,xx=np.where(union); box=(max(0,int(xx.min())-24),max(0,int(yy.min())-24),min(w,int(xx.max())+25),min(h,int(yy.max())+25)) if len(xx) else (0,0,w,h)
  panels=[images['before'],images['after'],images['membership_before'],images['membership_after'],ann]; panels=[im.crop(box) for im in panels]; cw,ch=panels[0].size; montage=Image.new('RGB',(cw*len(panels),ch+24),'white'); dr=ImageDraw.Draw(montage)
  for j,(im,label) in enumerate(zip(panels,['Before','After','Selection before','Selection after','Contact proxy'])):
   montage.paste(im,(j*cw,24)); dr.text((j*cw+3,5),label,fill='black')
  path=root/('contact_%03d.png'%i); montage.save(path); crops.append(str(path)); report['crop']=str(path); reports[name]=report
 result.update(renders=rr,view_diagnostics=reports,images=crops); json.dump(result,open(root/'result.json','w'),indent=2); sys.exit(0)

src=plypath(A['model']); v,dtype,off=readply(src); N=len(v); need=['x','y','z','opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]+['f_dc_'+str(i) for i in range(3)]
if any(k not in dtype.names for k in need): raise ValueError('Not a standard Gaussian model')
P=np.column_stack([v[k] for k in ['x','y','z']]).astype(float); S=np.exp(np.column_stack([v['scale_'+str(j)] for j in range(3)]).astype(float)); Q=np.column_stack([v['rot_'+str(j)] for j in [1,2,3,0]]).astype(float); op=1/(1+np.exp(-np.clip(v['opacity'].astype(float),-80,80)))
if not np.isfinite(P).all() or not np.isfinite(S).all() or (S<=0).any() or not np.isfinite(Q).all() or (np.linalg.norm(Q,axis=1)<1e-12).any() or not np.isfinite(op).all(): raise ValueError('Invalid Gaussian parameters')
R=Rotation.from_quat(Q).as_matrix(); axes=R*S[:,None,:]; sigma=A.get('covariance_sigma',2); up=np.asarray(A['world_up'],float)
if not np.isfinite(up).all() or np.linalg.norm(up)<1e-9: raise ValueError('Invalid world_up')
up/=np.linalg.norm(up); tol=A['contact_tolerance']; s=A['support']; p_tol=s['plane_tolerance']; dt=A.get('depth_tolerance',p_tol*3); excluded=ids(A.get('exclude_indices'),N)
for name,path in A.get('exclude_masks',{}).items():
 m=frame(name,path); h,w=m.shape; uv,zz=project(P,name,w,h); ij=np.rint(np.clip(uv,-1e8,1e8)).astype(int); ok=(zz>0)&(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h); ii=np.where(ok)[0]; excluded[ii]|=m[ij[ii,1],ij[ii,0]]
selected=ids(A.get('object_indices'),N); votes=np.zeros(N,int); completion=np.zeros(N,bool)
if A.get('object_masks'):
 if 'object_bounds' not in A or not A.get('object_depths'): raise ValueError('Mask selection needs tight object_bounds and camera-z object_depths')
 masks=A['object_masks']; minimum=A.get('min_votes',2)
 if len(masks)<2 or minimum>len(masks): raise ValueError('Need multiple views and feasible min_votes')
 scope=np.where(bounds(P,A['object_bounds']))[0]; vv,hh=maskselect(P[scope],axes[scope]*sigma,masks,A['object_depths'],A.get('mask_dilation',2),dt); votes[scope]=vv
 selected[scope]|=vv>=minimum
 if A.get('silhouette_completion',True): completion[scope]=hh; selected|=completion
selected &= ~excluded
if 'object_bounds' in A: selected &= bounds(P,A['object_bounds'])
obj=np.where(selected)[0]
if len(obj)<30 or len(obj)>N*.5: raise ValueError('Selection must be a bounded existing object (30 rows to half the scene)')
# Support cannot be a naked infinite plane: require bounded observed anchors.
anchor=np.ones(N,bool); specified=False
if 'indices' in s: anchor&=ids(s['indices'],N); specified=True
if 'bounds' in s: anchor&=bounds(P,s['bounds']); specified=True
anchor &= ~selected & (S.max(1)<=s['max_splat_scale']) & (op>=A.get('min_opacity',.05))
cloud=[]
if specified: cloud.append(P[anchor])
if s.get('masks'):
 if not s.get('depths'): raise ValueError('Support masks need registered camera-z depths')
 for name,path in s['masks'].items():
  m=frame(name,path); d=dep(name,s['depths'][name],m.shape); yy,xx=np.where(m&np.isfinite(d)&(d>0)); zz=d[yy,xx]; c=lookup[name]; h,w=m.shape; q=np.column_stack([(xx*c['width']/w-c.get('cx',c['width']/2))*zz/c['fx'],(yy*c['height']/h-c.get('cy',c['height']/2))*zz/c['fy'],zz]); pts=q@np.asarray(c['rotation']).T+np.asarray(c['position'])
  if 'bounds' in s: pts=pts[bounds(pts,s['bounds'])]
  # Depth anchors must be near compact Gaussian geometry, not arbitrary depth pixels.
  ci=np.where(anchor)[0]; ds,_=cKDTree(P[ci]).query(pts) if len(ci) else (np.full(len(pts),np.inf),None); cloud.append(pts[ds<=p_tol*3])
if s.get('samples'):
 z=np.load(s['samples'],allow_pickle=False)
 if isinstance(z,np.lib.npyio.NpzFile):
  pts=np.asarray(z['positions'],float); good=np.ones(len(pts),bool)
  if 'confidence' in z: good &= z['confidence']>=.3
  if 'blocked' in z: good &= ~z['blocked']
  pts=pts[good]
 else: pts=np.asarray(z,float)
 if pts.ndim!=2 or pts.shape[1]!=3: raise ValueError('Support samples must be Nx3 positions')
 if 'bounds' in s: pts=pts[bounds(pts,s['bounds'])]
 ci=np.where(anchor)[0]; ds,_=cKDTree(P[ci]).query(pts) if len(ci) else (np.full(len(pts),np.inf),None); cloud.append(pts[ds<=p_tol*3])
if not cloud: raise ValueError('Provide bounded observed support indices/bounds, depth masks or surface samples')
pts=np.concatenate(cloud); pts=pts[np.isfinite(pts).all(1)]
if len(pts)<30: raise ValueError('Fewer than 30 supported compact anchors')
fit=pts if len(pts)<=20000 else pts[np.random.default_rng(7).choice(len(pts),20000,False)]; cosine=math.cos(math.radians(s.get('max_slope_degrees',20)))
if 'plane' in s:
 n=np.asarray(s['plane']['normal'],float); norm=np.linalg.norm(n)
 if not np.isfinite(n).all() or norm<1e-9: raise ValueError('Invalid support plane')
 n/=norm; d=float(s['plane']['offset'])/norm
 if n@up<0: n=-n; d=-d
else:
 rng=np.random.default_rng(41); best=None; count=0
 for _ in range(240):
  a=fit[rng.choice(len(fit),3,False)]; nn=np.cross(a[1]-a[0],a[2]-a[0]); nn/=max(np.linalg.norm(nn),1e-12)
  if nn@up<0: nn=-nn
  if nn@up<cosine: continue
  dd=nn@a[0]; good=abs(fit@nn-dd)<=p_tol
  if good.sum()>count: best=good; count=int(good.sum())
 if best is None or count<30: raise ValueError('No local support plane consensus')
 a=fit[best]; center=np.median(a,axis=0); _,_,vh=np.linalg.svd(a-center,full_matrices=False); n=vh[-1]
 if n@up<0: n=-n
 d=float(np.median(a@n))
if n@up<cosine or not np.isfinite(d): raise ValueError('Support slope incompatible with world_up')
res=abs(pts@n-d); consensus=float((res<=p_tol).mean())
if consensus<.75: raise ValueError('Plane explains less than 75% of support anchors; select a local single-level patch')
pts=pts[res<=p_tol]; u=np.eye(3)[np.argmin(abs(n))]; u-=n*(u@n); u/=np.linalg.norm(u); B=np.column_stack([u,np.cross(n,u)])
reliable=selected&(S.max(1)<=A['object_max_scale'])&(op>=A.get('min_opacity',.05)); baseids=np.where(reliable)[0]
if len(baseids)<30: raise ValueError('Object has fewer than 30 reliable compact base anchors')
sn=np.linalg.norm(np.einsum('i,nij->nj',n,axes[baseids]),axis=1); lower=P[baseids]@n-d-sigma*sn; weights=op[baseids]*np.maximum(np.prod(S[baseids],axis=1),1e-30)**(2/3); q=A.get('base_quantile',.005); gap=wquant(lower,weights,q)
travel=-gap/(n@up); delta=travel*up if A['position_policy']=='settle_on_remaining_support' else np.zeros(3)
if abs(travel)>A['max_translation'] and A['position_policy']=='settle_on_remaining_support': raise ValueError('Measured settle translation exceeds max_translation')
# Finite-covariance base band gives a contact footprint, not the canopy/body silhouette.
band=lower<=gap+max(tol*3,p_tol*2); footids=baseids[band]
if len(footids)<8: raise ValueError('Insufficient base/contact evidence')
foot=P[footids]+delta; uv=foot@B
for j in range(3): uv=np.concatenate([uv,(foot+sigma*axes[footids,:,j])@B,(foot-sigma*axes[footids,:,j])@B])
hull=ConvexHull(uv); polygon=uv[hull.vertices]; radius=s['coverage_radius']; step=radius/2; lo=polygon.min(0); hi=polygon.max(0); shape=np.ceil((hi-lo)/step).astype(int)+1
if np.prod(shape)>100000: raise ValueError('Contact footprint grid too large for coverage_radius')
xx,yy=np.meshgrid(np.linspace(lo[0],hi[0],shape[0]),np.linspace(lo[1],hi[1],shape[1])); grid=np.column_stack([xx.ravel(),yy.ravel()]); grid=grid[(grid@hull.equations[:,:2].T+hull.equations[:,2]<=1e-9).all(1)]; grid=np.concatenate([grid,polygon]); distances,_=cKDTree(pts@B).query(grid); coverage=float((distances<=radius).mean())
if coverage<.98 and A['position_policy']=='settle_on_remaining_support': raise ValueError('Contact footprint lacks measured support (coverage %.4f); repair/review first, do not extrapolate plane'%coverage)
# Collision proxy at endpoint plus bounded swept samples against non-support finite ellipsoids.
height=P@n-d; obstacle=(~selected)&(op>=A.get('min_opacity',.05))&(S.max(1)<=max(A['object_max_scale'],s['max_splat_scale']))
normalradius=sigma*np.linalg.norm(np.einsum('i,nij->nj',n,axes),axis=1)
obstacle &= height-normalradius>max(p_tol*2,tol*2)
objlo=np.minimum(P[obj].min(0), (P[obj]+delta).min(0))-2*A['object_max_scale']; objhi=np.maximum(P[obj].max(0),(P[obj]+delta).max(0))+2*A['object_max_scale']; obstacle &= ((P>=objlo)&(P<=objhi)).all(1); oi=np.where(obstacle)[0]
check=baseids if len(baseids)<=10000 else baseids[np.linspace(0,len(baseids)-1,10000).astype(int)]; collision=[]
if len(oi):
 tree=cKDTree(P[oi]); times=np.linspace(0,1,min(33,max(2,int(np.linalg.norm(delta)/max(tol*4,A['object_max_scale']))+1)))
 for t in times:
  moved=P[check]+t*delta; dist,jj=tree.query(moved,k=min(8,len(oi))); jj=np.asarray(jj).reshape(len(check),-1); other=oi[jj]; diff=moved[:,None,:]-P[other]; local=np.einsum('nkji,nkj->nki',R[other],diff); expanded=sigma*S[other]+np.minimum(S[check].min(1),A['object_max_scale'])[:,None,None]; hit=(np.sum((local/expanded)**2,axis=-1)<1).any(1); collision.append(float(op[check][hit].sum()/op[check].sum()))
else: collision=[0.]
if max(collision)>A.get('max_collision_fraction',.01) and A['position_policy']=='settle_on_remaining_support': raise ValueError('Swept/endpoint collision proxy exceeds threshold: '+str(max(collision)))
basecenter=np.average(P[footids],axis=0,weights=op[footids]); basecenter-=n*(basecenter@n-d-gap); contact=basecenter-up*gap/(n@up); baseafter=basecenter+delta
out=root/'model'; pp=model(src,out); outmap=np.memmap(pp,dtype=dtype,mode='r+',offset=off,shape=(N,))
for j,k in enumerate(['x','y','z']): outmap[k][obj]=P[obj,j]+delta[j]
outmap.flush(); del outmap
written,_,_=readply(pp); exact=True; attrs=True
for start in range(0,N,100000):
 stop=min(N,start+100000); sel=selected[start:stop]; a=np.asarray(v[start:stop]); b=np.asarray(written[start:stop]); exact &= a[~sel].tobytes()==b[~sel].tobytes()
 for k in dtype.names:
  if k not in ['x','y','z']: attrs &= a[k].tobytes()==b[k].tobytes()
if not exact or not attrs or sha(A['cameras'])!=sha(out/'cameras.json'): raise RuntimeError('Byte preservation check failed')
after_lower=np.column_stack([written[k][baseids] for k in ['x','y','z']])@n-d-sigma*sn; after_gap=wquant(after_lower,weights,q); penetration=float(weights[after_lower<-tol].sum()/weights.sum()); supported=abs(after_gap)<=tol and coverage>=.98 and penetration<=max(.02,q*2)
if A['position_policy']=='settle_on_remaining_support' and not supported: raise ValueError('Written object failed contact or penetration validation')
np.savez_compressed(root/'provenance.npz',indices=obj,source_row_count=N,excluded_indices=np.where(excluded)[0],mask_votes=votes,completion_indices=np.where(completion&selected)[0],translation=delta,normal=n,offset=d,footprint_uv=polygon,footprint_basis=B,base_before=basecenter,base_after=baseafter,support_contact=contact)
# Full-scene membership preserves opacity and occlusion, with selected splats white and others black.
for label,source in [('before',src),('after',pp)]:
 path=model(source,root/('membership_'+label)); mv=np.memmap(path,dtype=dtype,mode='r+',offset=off,shape=(N,))
 for k in dtype.names:
  if k.startswith('f_dc_'): mv[k]=(selected.astype(float)-.5)/.28209479177387814
  elif k.startswith('f_rest_'): mv[k]=0
 mv.flush(); del mv
metrics={'position_policy':A['position_policy'],'supported_contact_proxy':bool(supported),'source_rows':N,'selected_rows':len(obj),'translation_world':delta.tolist(),'translation_distance':float(np.linalg.norm(delta)),'base_gap_before':gap,'base_gap_after':after_gap,'penetrating_weight_fraction':penetration,'support_normal':n.tolist(),'support_offset':d,'support_plane_consensus':consensus,'support_anchor_count':len(pts),'footprint_coverage_fraction':coverage,'footprint_max_anchor_distance':float(distances.max()),'swept_collision_fractions':collision,'unselected_serialized_rows_byte_exact':bool(exact),'all_non_xyz_fields_byte_exact':bool(attrs),'camera_bytes_exact':True,'input_sha256':sha(src),'output_sha256':sha(pp),'limitations':['Finite sigma/weighted-quantile contact and ellipsoid collision are geometric proxies, not mesh physics.','Mask visual hull completion can miss occluded parts or include aligned background; review held-out membership.','Coverage checks demand nearby observed anchors; no floor reconstruction, new shadows, scaling or rotation.','Only translation: SH/covariance remain unchanged. Ground before style targets; never reuse floating-object targets.','Held-out views do not enter selection/support fitting/placement; independent selection IoU available only if held_out_masks supplied.']}
json.dump(metrics,open(root/'report.json','w'),indent=2); json.dump({'model':str(out),'point_cloud':str(pp),'cameras':str(out/'cameras.json'),'provenance':str(root/'provenance.npz'),'report':str(root/'report.json'),'metrics':metrics},open(root/'result.json','w'),indent=2)
'''

def run(arguments,ctx):
 a=dict(arguments); held=a['held_out_views']; preview=a.get('preview_views',[]); selection=set(a.get('object_masks',{}))|set(a.get('exclude_masks',{}))|set(a['support'].get('masks',{})); evidence=set(selection)
 if a.get('selection'):
  if a.get('object_indices') is not None: raise ValueError('Provide selection or object_indices, not both')
  import numpy as np,hashlib
  z=np.load(a['selection'],allow_pickle=False);meta=json.loads(str(z['metadata']))
  model=Path(a['model']);files=list(model.glob('point_cloud/iteration_*/point_cloud.ply')) if model.is_dir() else [model]
  if not files: raise ValueError('No source Gaussian PLY')
  source=max(files,key=lambda p:int(p.parent.name.split('_')[-1])) if model.is_dir() else files[0]
  def digest(p):
   h=hashlib.sha256()
   with open(p,'rb') as f:
    for block in iter(lambda:f.read(8388608),b''):h.update(block)
   return h.hexdigest()
  if meta['source_sha256']!=digest(source) or meta['camera_sha256']!=digest(a['cameras']): raise ValueError('Selection belongs to another source model or cameras')
  evidence.update(meta['selection_views']);a['object_indices']=a['selection']
 # Surface analysis records its evidence views. Reject overlap rather than relabel fitted views held-out.
 samples=a['support'].get('samples')
 if samples and Path(samples).suffix=='.npz':
  meta=Path(samples).with_suffix('.json')
  if meta.is_file():
   doc=json.loads(meta.read_text()); evidence.update(doc.get('views',[]))
 if len(set(held+preview))!=len(held+preview) or set(held)&evidence: raise ValueError('Held-out views must be unique and disjoint from every selection/support evidence view')
 if not set(a.get('held_out_masks',{})).issubset(held): raise ValueError('held_out_masks keys must be in held_out_views')
 if 'object_indices' not in a and not a.get('object_masks'): raise ValueError('Provide current-model object_indices or multiple registered object_masks')
 root=Path(ctx.path('grounding')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); cfg=root/'config.json'; cfg.write_text(json.dumps(a)); worker=Path(ctx.path('grounding_worker.py')); worker.write_text(WORKER); env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 def execute(stage):
  log=root/(stage+'.log')
  with log.open('w') as f: p=subprocess.run([sys.executable,str(worker),str(cfg),stage],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=1200)
  if p.returncode: raise RuntimeError('Grounding '+stage+' failed; '+str(log)+'\n'+log.read_text()[-6000:])
 execute('prepare'); result=json.loads((root/'result.json').read_text()); renders={}
 for label,model in [('before',a['model']),('after',result['model']),('membership_before',str(root/'membership_before')),('membership_after',str(root/'membership_after'))]:
  if label=='before' and Path(model).is_file():
   # Preparation made a whole source membership model; materialize a renderable unchanged source with its metadata.
   dest=root/'source_model'; import shutil
   shutil.copytree(root/'membership_before',dest,dirs_exist_ok=True); shutil.copy2(model,dest/'point_cloud/iteration_1/point_cloud.ply'); model=str(dest)
  renders[label]=ctx.call('render_gaussian',{'model':model,'cameras':a['cameras'],'views':preview+held,'resolution':a.get('resolution',600)})
 (root/'renders.json').write_text(json.dumps(renders)); execute('diagnostics'); return json.loads((root/'result.json').read_text())
