import os, sys, json, subprocess, math
from pathlib import Path
WORKER = r'''
import sys,json,hashlib,shutil,math
from pathlib import Path
A=json.loads(Path(sys.argv[1]).read_text()); root=Path(A['_root'])
for p in A['_dependencies']: sys.path.append(p)
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def locate(p):
 p=Path(p)
 if p.is_file(): return p
 fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not fs: raise ValueError('No Gaussian PLY')
 return max(fs,key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
def read(p):
 types={'char':'i1','uchar':'u1','short':'i2','ushort':'u2','int':'i4','uint':'u4','float':'f4','double':'f8','int8':'i1','uint8':'u1','int16':'i2','uint16':'u2','int32':'i4','uint32':'u4','float32':'f4','float64':'f8'}
 head=[]; props=[]; current=None; first=None; count=None; endian=None
 with open(p,'rb') as f:
  line=f.readline(); head.append(line)
  if line.strip()!=b'ply': raise ValueError('Expected binary scalar PLY')
  for _ in range(10000):
   line=f.readline(); head.append(line)
   if not line: raise ValueError('Truncated PLY header')
   t=line.decode('ascii').split()
   if not t: continue
   if t[0]=='format': endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(t[1])
   if t[0]=='element':
    current=t[1]
    if first is None: first=current
    if current=='vertex':
     if count is not None: raise ValueError('Duplicate vertex element')
     count=int(t[2])
    elif int(t[2]): raise ValueError('Only vertex payload supported')
   if t[0]=='property' and current=='vertex':
    if len(t)!=3 or t[1] not in types: raise ValueError('Scalar vertex properties required')
    props.append((t[2],types[t[1]]))
   if t[0]=='end_header': offset=f.tell(); break
  else: raise ValueError('Invalid PLY header')
 if not endian or first!='vertex' or count is None or count<1: raise ValueError('Binary vertex-first PLY required')
 dt=np.dtype([(k,endian+t) for k,t in props])
 if Path(p).stat().st_size!=offset+count*dt.itemsize: raise ValueError('Unexpected PLY payload length')
 return np.memmap(p,dtype=dt,mode='r',offset=offset,shape=(count,)),head,offset
src=locate(A['model']); v,head,offset=read(src); N=len(v); srcsha=sha(src); camsha=sha(A['cameras']); sel=A['reviewed_selection']
if srcsha!=sel['source_sha256'] or sha(sel['path'])!=sel['sha256']: raise ValueError('Reviewed source or selection SHA mismatch')
z=np.load(sel['path'],allow_pickle=False)
if isinstance(z,np.lib.npyio.NpzFile):
 if 'indices' not in z: raise ValueError('Selection NPZ requires indices')
 if 'source_sha256' in z and str(z['source_sha256'].item())!=srcsha: raise ValueError('Embedded source SHA mismatch')
 ids=np.asarray(z['indices']); z.close()
else: ids=np.asarray(z)
if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or (ids<0).any() or (ids>=N).any() or len(np.unique(ids))!=len(ids): raise ValueError('Unique nonempty valid integer source rows required')
ids=np.sort(ids.astype(np.int64)); s=v[ids].copy(); keys=v.dtype.names
required=['x','y','z','opacity']+['f_dc_'+str(i) for i in range(3)]+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
if any(k not in keys or v.dtype[k].kind!='f' for k in required): raise ValueError('Native floating Gaussian fields required')
for k in keys:
 if s[k].dtype.kind=='f' and not np.isfinite(s[k]).all(): raise ValueError('Nonfinite selected field '+k)
rest=[k for k in keys if k.startswith('f_rest_')]; K=1+len(rest)//3; degree=round(math.sqrt(K)-1)
if degree not in range(4) or K!=(degree+1)**2 or set(rest)!=set('f_rest_'+str(i) for i in range(3*(K-1))): raise ValueError('Native SH degree 0..3 required')
normalkeys=['nx','ny','nz']; hasnorm=all(k in keys for k in normalkeys)
if any(k in keys for k in normalkeys) and (not hasnorm or any(v.dtype[k].kind!='f' for k in normalkeys)): raise ValueError('Complete floating normal fields required')
D=A['stretch']; B=A['bounds']; b=np.asarray(D['anchor'],float); u=np.asarray(D['axis'],float); interval=np.asarray(D['pin_interval'],float); sigma=float(B['support_sigma']); stretch=np.asarray(B['stretch_bounds'],float); tol=float(B.get('transport_relative_tolerance',1e-5))
if b.shape!=(3,) or u.shape!=(3,) or interval.shape!=(2,) or stretch.shape!=(2,) or not np.isfinite(np.r_[b,u,interval,stretch,sigma,tol]).all(): raise ValueError('Finite axis, anchor, interval and budgets required')
if abs(np.linalg.norm(u)-1)>1e-8: raise ValueError('Axis must be unit length; no silent normalization')
pin,end=interval; width=end-pin
if width<=0 or not 1<=sigma<=5 or not 0<stretch[0]<=1<=stretch[1] or not 0<tol<=.001: raise ValueError('Invalid transition or support budgets')
limits=['max_field_displacement','max_native_displacement','max_linearization_error','max_pin_intrusion_increase','max_seam_center_jump']
if any(not math.isfinite(B[k]) or B[k]<0 for k in limits) or not math.isfinite(B['seam_radius']) or B['seam_radius']<=0: raise ValueError('Finite nonnegative bounds and positive seam radius required')
def unit_field(h):
 t=np.clip((h-pin)/width,0,1)
 return width*(t**3-.5*t**4)+np.maximum(h-end,0),3*t*t-2*t*t*t
if ('strain' in D)==('length_control' in D): raise ValueError('Choose exactly strain or length_control')
if 'strain' in D: gain=float(D['strain'])
else:
 L=D['length_control']; ref=float(L['coordinate']); ext=float(L['extension'])
 if not np.isfinite([ref,ext]).all() or ext<0 or ref<=pin: raise ValueError('Reference coordinate must be above pin and extension nonnegative')
 gain=ext/float(unit_field(np.array(ref))[0])
if not math.isfinite(gain) or gain<0: raise ValueError('Finite nonnegative axial strain required')
def field(h):
 g,e=unit_field(h); return gain*g,gain*e
cams=json.loads(Path(A['cameras']).read_text())
if not isinstance(cams,list): raise ValueError('Registered camera list required')
names=A['review_views']+A['audit_views']; lookup={c['img_name']:c for c in cams}
if len(lookup)!=len(cams) or len(set(names))!=len(names) or set(A['audit_views'])&set(A['evidence_views']): raise ValueError('Unique review/audit cameras required; audit must be disjoint from all disclosed evidence')
for name in set(names+A['evidence_views']):
 if name not in lookup: raise ValueError('Unregistered view '+name)
 c=lookup[name]; R=np.asarray(c['rotation'],float); pos=np.asarray(c['position'],float)
 if R.shape!=(3,3) or pos.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(pos).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or abs(np.linalg.det(R)-1)>1e-5 or not np.isfinite([c['width'],c['height'],c['fx'],c['fy']]).all() or min(c['width'],c['height'],c['fx'],c['fy'])<=0: raise ValueError('Invalid registered C2W camera')
for name in names:
 if name not in A['regions']: raise ValueError('Every rendered view needs detail and attachment boxes')
 for label in ['detail_box','attachment_box']:
  box=A['regions'][name][label]
  if len(box)!=4 or not np.isfinite(box).all() or not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1: raise ValueError('Ordered normalized region required')
x=np.column_stack([s[k] for k in ['x','y','z']]).astype(float); h=(x-b)@u; delta,strain=field(h); pinned=h<=pin; active=(~pinned)&(gain!=0); frozen=~active
sc=np.exp(np.column_stack([s['scale_'+str(j)] for j in range(3)]).astype(float)); quat=np.column_stack([s['rot_'+str(j)] for j in [1,2,3,0]]).astype(float)
if not np.isfinite(sc).all() or (sc<=0).any() or (np.linalg.norm(quat,axis=1)<1e-15).any(): raise ValueError('Invalid native covariance')
R=Rotation.from_quat(quat).as_matrix(); M=R*sc[:,None,:]; C=M@M.transpose(0,2,1); r=sigma*np.sqrt(np.maximum(np.einsum('i,nij,j->n',u,C,u),0)); lower=h-r; upper=h+r
glo,elo=field(lower); ghi,ehi=field(upper)
# g is convex for extension. Taylor residual is convex and nonnegative, so its maximum on the entire axial projection occurs at an endpoint.
remainder=np.maximum(np.maximum(glo-delta+strain*r,ghi-delta-strain*r),0)
J=np.eye(3)[None]+strain[:,None,None]*np.outer(u,u)[None]; y=x+delta[:,None]*u
posed=s.copy(); normalerr=0.; covrel=np.zeros(len(ids)); centererr=np.zeros(len(ids)); factorerr=np.zeros(len(ids)); after_lower=lower.copy(); py=x.copy()
for start in range(0,len(ids),4096):
 ii=np.arange(start,min(len(ids),start+4096)); aa=ii[active[ii]]
 if not len(aa): continue
 target=J[aa]@C[aa]@J[aa].transpose(0,2,1); ev,Q=np.linalg.eigh(target)
 if (ev<=0).any(): raise ValueError('Nonpositive transported covariance')
 Q[np.linalg.det(Q)<0,:,0]*=-1; q=Rotation.from_matrix(Q).as_quat()[:,[3,0,1,2]]
 for j,k in enumerate(['x','y','z']): posed[k][aa]=y[aa,j]
 for j in range(3): posed['scale_'+str(j)][aa]=.5*np.log(ev[:,j])
 for j in range(4): posed['rot_'+str(j)][aa]=q[:,j]
 if hasnorm:
  nn=np.column_stack([s[k][aa] for k in normalkeys]).astype(float)
  # Sherman-Morrison inverse transpose of SPD axial Jacobian.
  nn-=((nn@u)*strain[aa]/(1+strain[aa]))[:,None]*u
  length=np.linalg.norm(nn,axis=1); good=length>0; nn[good]/=length[good,None]
  for j,k in enumerate(normalkeys): posed[k][aa]=nn[:,j]
  packed=np.column_stack([posed[k][aa] for k in normalkeys]).astype(float); normalerr=max(normalerr,float(np.max(np.linalg.norm(packed-nn,axis=1))))
 psc=np.exp(np.column_stack([posed['scale_'+str(j)][aa] for j in range(3)]).astype(float)); pq=Rotation.from_quat(np.column_stack([posed['rot_'+str(j)][aa] for j in [1,2,3,0]])).as_matrix(); pm=pq*psc[:,None,:]; observed=pm@pm.transpose(0,2,1); residual=observed-target
 covrel[aa]=np.linalg.norm(residual,axis=(1,2))/np.maximum(np.linalg.norm(target,axis=(1,2)),1e-300)
 py[aa]=np.column_stack([posed[k][aa] for k in ['x','y','z']]).astype(float); centererr[aa]=np.linalg.norm(py[aa]-y[aa],axis=1)
 # There exists an orthogonal coupling of covariance factors whose operator error is bounded by sqrt(||C_serial-C_target||_2).
 factorerr[aa]=sigma*np.sqrt(np.linalg.norm(residual,ord=2,axis=(1,2)))
 after_lower[aa]=(py[aa]-b)@u-sigma*np.sqrt(np.maximum(np.einsum('i,nij,j->n',u,observed,u),0))
# Ideal affine displacement is rank-one with exact finite-ellipsoid maximum delta+strain*r. Serialization adds center and covariance-factor bounds.
native_bound=delta+strain*r+centererr+factorerr
pin_intrusion=np.maximum(0,np.minimum(lower,pin)-after_lower)
probe=np.unique(np.r_[h[np.linspace(0,len(h)-1,min(257,len(h)),dtype=int)],pin,end,(pin+end)/2]); eps=width*1e-5
fd=(field(probe+eps)[0]-field(probe-eps)[0])/(2*eps); derivative_error=float(np.max(np.abs(fd-field(probe)[1])))
# Diagnostic seam sampling: nearest unselected CENTER, not a complete overlapping-support certificate.
outside=np.ones(N,bool); outside[ids]=False; outsideids=np.flatnonzero(outside); neardist=np.full(len(ids),-1.); nearest=np.full(len(ids),-1,np.int64); seam=np.zeros(len(ids),bool)
if len(outsideids):
 ox=np.column_stack([v[k][outsideids] for k in ['x','y','z']]).astype(float)
 if not np.isfinite(ox).all(): raise ValueError('Nonfinite outside positions prevent boundary audit')
 dist,ni=cKDTree(ox).query(x,k=1,distance_upper_bound=B['seam_radius'],workers=1); seam=np.isfinite(dist); neardist[seam]=dist[seam]; nearest[seam]=outsideids[ni[seam]]
seamjump=np.zeros(len(ids)); seamjump[seam]=np.linalg.norm(py[seam]-x[seam],axis=1)
failed=[]
def gate(name,value,limit):
 if not math.isfinite(value) or value>limit: failed.append(name+': '+str(value)+' > '+str(limit))
gate('finite field displacement',float(ghi.max()),B['max_field_displacement']); gate('serialized native support displacement',float(native_bound.max()),B['max_native_displacement']); gate('complete finite-support nonlinear remainder',float(remainder.max()),B['max_linearization_error']); gate('finite pin intrusion increase',float(pin_intrusion.max()),B['max_pin_intrusion_increase']); gate('nearest outside-center displacement jump',float(seamjump.max()),B['max_seam_center_jump']); gate('covariance serialization',float(covrel.max()),tol); gate('normal serialization',normalerr,tol); gate('analytic derivative',derivative_error,1e-7*max(1,gain))
if float((1+ehi).max())>stretch[1] or stretch[0]>1: failed.append('Complete finite-support strain bounds failed')
allowed=set(['x','y','z']+['scale_'+str(j) for j in range(3)]+['rot_'+str(j) for j in range(4)]+(normalkeys if hasnorm else []))
for k in keys:
 if posed[k].dtype.kind=='f' and not np.isfinite(posed[k]).all(): raise ValueError('Nonfinite transported field '+k)
 if k not in allowed and posed[k].tobytes()!=s[k].tobytes(): raise ValueError('Unauthorized field changed '+k)
if posed[frozen].tobytes()!=s[frozen].tobytes(): raise ValueError('Frozen record changed')
if Path(A['model']).is_dir(): source_dir=Path(A['model'])
elif src.parent.name.startswith('iteration_') and src.parent.parent.name=='point_cloud': source_dir=src.parent.parent.parent
else: source_dir=src.parent
# Copy native root metadata verbatim. Missing renderer config gets only generic defaults.
def metadata(dest):
 dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
 for p in source_dir.iterdir():
  if p.is_file() and p.resolve()!=src.resolve() and p.name!='point_cloud.ply': shutil.copy2(p,dest/p.name)
 shutil.copy2(A['cameras'],dest/'cameras.json')
 if not (dest/'cfg_args').exists(): (dest/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dest)))
def full(dest,rows):
 dest=Path(dest); metadata(dest); out=dest/'point_cloud/iteration_1/point_cloud.ply'; out.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,out)
 mm=np.memmap(out,dtype=v.dtype,mode='r+',offset=offset,shape=(N,)); mm[ids]=rows; mm.flush(); del mm
 return str(out)
def isolated(dest,rows):
 dest=Path(dest); metadata(dest); out=dest/'point_cloud/iteration_1/point_cloud.ply'; out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('wb') as f:
  for line in head: f.write(('element vertex %d\n'%len(rows)).encode() if line.startswith(b'element vertex ') else line)
  f.write(rows.tobytes())
 return str(dest)
if sha(src)!=srcsha or sha(A['cameras'])!=camsha or sha(sel['path'])!=sel['sha256']: raise ValueError('Input mutated during operation')
rollback_model=A['model']
if Path(A['model']).is_file(): rollback_model=str(root/'source_model'); full(rollback_model,s)
accepted=not failed; candidate_model=None; candidate_ply=None
preservation={'outside_records_byte_exact':True,'pinned_records_byte_exact':True,'frozen_records_byte_exact':True,'dc_opacity_sh_byte_exact':True,'unknown_attributes_byte_exact':True,'header_byte_exact':True,'camera_bytes_exact':True,'metadata_byte_exact':True,'zero_strain_file_byte_exact':None}
if accepted:
 candidate_model=str(root/'candidate'); candidate_ply=full(candidate_model,posed); vv,hh,oo=read(candidate_ply)
 preservation['header_byte_exact']=head==hh and offset==oo
 for start in range(0,N,65536):
  stop=min(N,start+65536); mask=np.zeros(stop-start,bool); lo=np.searchsorted(ids,start); hi=np.searchsorted(ids,stop); mask[ids[lo:hi]-start]=True
  preservation['outside_records_byte_exact'] &= v[start:stop][~mask].tobytes()==vv[start:stop][~mask].tobytes()
 for k in keys:
  if k not in allowed:
   ok=v[k].tobytes()==vv[k].tobytes()
   preservation['unknown_attributes_byte_exact'] &= ok
   if k in rest+['opacity','f_dc_0','f_dc_1','f_dc_2']: preservation['dc_opacity_sh_byte_exact'] &= ok
 preservation['pinned_records_byte_exact']=vv[ids[pinned]].tobytes()==s[pinned].tobytes(); preservation['frozen_records_byte_exact']=vv[ids[frozen]].tobytes()==s[frozen].tobytes(); preservation['camera_bytes_exact']=sha(Path(candidate_model)/'cameras.json')==camsha
 for p in source_dir.iterdir():
  if p.is_file() and p.resolve()!=src.resolve() and p.name not in ['cameras.json','point_cloud.ply']: preservation['metadata_byte_exact'] &= sha(p)==sha(Path(candidate_model)/p.name)
 if gain==0: preservation['zero_strain_file_byte_exact']=sha(candidate_ply)==srcsha
 if any(value is False for value in preservation.values()): failed.append('Serialized preservation gate failed'); accepted=False
iso_before=isolated(root/'isolated_before',s) if accepted else None; iso_after=isolated(root/'isolated_after',posed) if accepted else None
mapping=root/'deformation.npz'; np.savez_compressed(mapping,source_sha256=np.array(srcsha),indices=ids,pinned_indices=ids[pinned],frozen_indices=ids[frozen],source_positions=x,candidate_positions=py,axial_coordinate=h,center_strain=strain,axial_support_radius=r,finite_support_strain_min=1+elo,finite_support_strain_max=1+ehi,finite_field_displacement_max=ghi,nonlinear_remainder_bound=remainder,native_displacement_bound=native_bound,covariance_relative_error=covrel,pin_intrusion_increase=pin_intrusion,nearest_outside_indices=nearest,nearest_outside_distances=neardist,seam_center_jump=seamjump)
summary={'source_rows':N,'selected_rows':len(ids),'active_rows':int(active.sum()),'pinned_rows':int(pinned.sum()),'frozen_rows':int(frozen.sum()),'resolved_strain':gain,'center_displacement_max':float(delta.max()),'finite_field_displacement_max':float(ghi.max()),'native_support_displacement_bound_max':float(native_bound.max()),'nonlinear_remainder_bound_max':float(remainder.max()),'finite_support_stretch_min':1.,'finite_support_stretch_max':float((1+ehi).max()),'finite_min_determinant':float((1+elo).min()),'pin_crossing_rows':int(((lower<=pin)&(upper>pin)).sum()),'pinned_support_crossing_rows':int((pinned&(upper>pin)).sum()),'pin_intrusion_increase_max':float(pin_intrusion.max()),'seam_nearby_rows':int(seam.sum()),'seam_center_jump_max':float(seamjump.max()),'covariance_relative_error_max':float(covrel.max()),'normal_serialization_error_max':normalerr,'derivative_max_error':derivative_error,'quantile_levels':[0,.5,.9,.99,1],'remainder_quantiles':np.quantile(remainder,[0,.5,.9,.99,1]).tolist(),'native_displacement_bound_quantiles':np.quantile(native_bound,[0,.5,.9,.99,1]).tolist()}
report={'accepted':accepted,'geometry_passed':accepted,'source_sha256':srcsha,'selection_sha256':sel['sha256'],'camera_sha256':camsha,'stretch':D,'resolved_strain':gain,'bounds':B,'summary':summary,'preservation':preservation,'failure_reasons':failed,'review_views':A['review_views'],'audit_views':A['audit_views'],'evidence_views':A['evidence_views'],'audit_used_for_construction':False,'requires_visual_review':True,'limitations':['Input row scope and frame are caller reviewed; hashes prevent stale application, not incorrect scope.','Finite-sigma complete ellipsoid bounds exclude infinite Gaussian tails. Pinned refers to centers: frozen broad kernels can cross the transition; their nonlinear error is still gated.','Remainder is exact on the axial support interval in real arithmetic. Serialized native displacement adds conservative center/covariance-factor rounding bounds.','Nearest outside-center seam audit is a proximity diagnostic, not a complete overlapping-support or connectedness certificate.','No collision, topology or global injectivity certification of the selectively applied field.','No appearance refitting: source blur and directional texture can elongate. SPD axial J has identity polar rotation, so SH remains byte-exact.','Outside/pinned row bytes are exact, but pixels can change through occlusion and infinite tails.','Native full/isolated detail and attachment crops need visual review; accepted is numeric/preservation/render acceptance, not task or perceptual completion.']}
(root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
result={'accepted':accepted,'geometry_passed':accepted,'model':candidate_model if accepted else rollback_model,'point_cloud':candidate_ply if accepted else str(src),'rollback_model':rollback_model,'rollback_point_cloud':str(src),'candidate_model':candidate_model,'candidate_point_cloud':candidate_ply,'isolated_before':iso_before,'isolated_after':iso_after,'report':str(root/'report.json'),'deformation':str(mapping),'summary':summary,'preservation':preservation,'failure_reasons':failed,'requires_visual_review':True,'visual_review_complete':False,'images':[]}
(root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
'''

def run(arguments,ctx):
 a=dict(arguments); root=Path(ctx.path('direct_stretch')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); a['_dependencies']=[ctx.resources['gaussian_dependency_path']]
 cfg=root/'request.json'; cfg.write_text(json.dumps(a)); worker=root/'worker.py'; worker.write_text(WORKER); log=root/'numerics.log'; env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 with log.open('w') as f:
  p=subprocess.run([ctx.resources.get('gaussian_python',sys.executable),str(worker),str(cfg)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=a.get('timeout_seconds',600))
 if p.returncode: raise RuntimeError('Direct axial stretch validation failed: '+str(log)+'\n'+log.read_text()[-6000:])
 result=json.loads((root/'result.json').read_text())
 if not result['accepted']: return result
 names=a['review_views']+a['audit_views']; renders={}; images=[]; diagnostics={}
 try:
  for label,model in [('before',result['rollback_model']),('after',result['model']),('isolated_before',result['isolated_before']),('isolated_after',result['isolated_after'])]:
   rr=ctx.native('render_gaussian',{'model':model,'cameras':a['cameras'],'views':names,'resolution':a.get('resolution',600)})
   if 'images' not in rr: raise RuntimeError('Native renderer returned no images')
   renders[label]=rr
  import numpy as np
  from PIL import Image,ImageDraw
  def image(rr,n):
   paths=[p for p in rr['images'] if Path(p).stem==Path(n).stem]
   if len(paths)!=1: raise ValueError('Missing/ambiguous native view '+n)
   return Image.open(paths[0]).convert('RGB')
  for i,n in enumerate(names):
   ims={k:image(rr,n) for k,rr in renders.items()}; w,h=ims['before'].size
   if any(im.size!=(w,h) for im in ims.values()): raise ValueError('Native render size mismatch')
   view={'split':'audit' if n in a['audit_views'] else 'review','regions':{}}
   for region in ['detail','attachment']:
    l,t,r,b=a['regions'][n][region+'_box']; box=(int(l*w),int(t*h),min(w,math.ceil(r*w)),min(h,math.ceil(b*h)))
    if min(box[2]-box[0],box[3]-box[1])<3: raise ValueError('Region is too small for detail review')
    panels=[]
    for label,title in [('before','Before full'),('after','After full'),('isolated_before','Before isolated'),('isolated_after','After isolated')]:
     crop=ims[label].crop(box); crop=crop.resize((crop.width*2,crop.height*2),Image.Resampling.NEAREST); panel=Image.new('RGB',(crop.width,crop.height+24),'white'); panel.paste(crop,(0,24)); ImageDraw.Draw(panel).text((3,5),title,fill='black'); panels.append(panel)
    strip=Image.new('RGB',(sum(p.width for p in panels),panels[0].height),'white'); xx=0
    for panel in panels: strip.paste(panel,(xx,0)); xx+=panel.width
    path=root/('%03d_%s.png'%(i,region)); strip.save(path); images.append(str(path)); before=np.asarray(ims['before'].crop(box),float)/255; after=np.asarray(ims['after'].crop(box),float)/255
    def energy(z): return float((np.abs(np.diff(z,axis=0)).mean()+np.abs(np.diff(z,axis=1)).mean())/2)
    view['regions'][region]={'box_pixels':list(box),'crop':str(path),'fixed_box_rgb_mae':float(np.abs(after-before).mean()),'before_gradient_energy':energy(before),'after_gradient_energy':energy(after),'note':'Fixed image regions are diagnostic, not motion-aligned texture metrics or perceptual acceptance.'}
   diagnostics[n]=view
  result.update(renders=renders,images=images,view_diagnostics=diagnostics)
 except Exception as e:
  result.update(accepted=False,model=result['rollback_model'],point_cloud=result['rollback_point_cloud'],failure_reasons=['Native review failed; original returned: '+str(e)],renders=renders,images=images)
 report=json.loads(Path(result['report']).read_text()); report.update(accepted=result['accepted'],failure_reasons=result['failure_reasons'],renders=renders,images=images,view_diagnostics=diagnostics,visual_review_complete=False); Path(result['report']).write_text(json.dumps(report,indent=2,allow_nan=False)); (root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
 return result
