import os,json,subprocess
from pathlib import Path
WORKER=r'''
import sys,json,math,hashlib,shutil,itertools
from pathlib import Path
A=json.loads(Path(sys.argv[1]).read_text()); root=Path(A['_root'])
for p in A['_dependencies']: sys.path.append(p)
import numpy as np
from scipy.spatial.transform import Rotation
from plyfile import PlyData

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
 return max(fs,key=lambda q:int(q.parent.name.rsplit('_',1)[1]))
src=locate(A['model']); srcsha=sha(src); camsha=sha(A['cameras'])
if srcsha!=A['reviewed_selection']['source_sha256']: raise ValueError('Reviewed selection source SHA mismatch')
head=[]; binary=False; first=None
with src.open('rb') as f:
 for i in range(1000):
  line=f.readline(); head.append(line); t=line.decode('ascii').split()
  if t[:1]==['format']: binary=t[1].startswith('binary_')
  if t[:1]==['element']:
   if first is None: first=t[1]
   if t[1]!='vertex' and int(t[2]): raise ValueError('Vertex-only PLY required')
  if t[:2]==['property','list']: raise ValueError('Scalar PLY required')
  if t[:1]==['end_header']: break
 else: raise ValueError('Invalid PLY header')
if not binary or first!='vertex': raise ValueError('Binary vertex-first PLY required')
v=PlyData.read(src)['vertex'].data
if src.stat().st_size!=sum(map(len,head))+v.dtype.itemsize*len(v): raise ValueError('Unexpected PLY payload')
fields=['x','y','z','opacity']+['f_dc_'+str(i) for i in range(3)]+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
if any(t not in v.dtype.names for t in fields): raise ValueError('Missing native fields')
for key in v.dtype.names:
 if v[key].dtype.kind=='f' and not np.isfinite(v[key]).all(): raise ValueError('Nonfinite source field '+key)
rest=sorted([t for t in v.dtype.names if t.startswith('f_rest_')],key=lambda t:int(t.rsplit('_',1)[1])); K=1+len(rest)//3; degree=round(math.sqrt(K)-1)
if degree not in range(4) or K!=(degree+1)**2 or rest!=['f_rest_'+str(i) for i in range(3*(K-1))]: raise ValueError('Native SH degree 0..3 required')
z=np.load(A['reviewed_selection']['path'],allow_pickle=False); ids=np.asarray(z['indices'] if isinstance(z,np.lib.npyio.NpzFile) else z)
if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or (ids<0).any() or (ids>=len(v)).any(): raise ValueError('Invalid source row indices')
ids=np.unique(ids); rows=v[ids].copy(); parents=np.arange(len(ids)); B=A['budgets']; D=A['bend']; k=float(D['curvature']); pin=float(D['pinned_length']); sigma=float(B['support_sigma'])
b=np.asarray(D['anchor'],float); d=np.asarray(D['direction'],float); w=np.asarray(D['bend_direction'],float)
if not np.isfinite(np.r_[b,d,w,k,pin]).all() or np.linalg.norm(d)<1e-12: raise ValueError('Invalid bend frame')
d/=np.linalg.norm(d); w-=d*np.dot(w,d)
if np.linalg.norm(w)<1e-10: raise ValueError('Bend direction must have a component perpendicular to direction')
w/=np.linalg.norm(w); axis=np.cross(d,w); frame=np.stack([d,w,axis],1); lo,hi=B['stretch_bounds']
if not 0<lo<=1<=hi: raise ValueError('Stretch bounds must contain unity')
def xyz(r): return np.stack([r[t] for t in ['x','y','z']],1).astype(float)
def covariance(r):
 sc=np.exp(np.stack([r['scale_'+str(j)] for j in range(3)],1).astype(float)); q=np.stack([r['rot_'+str(j)] for j in range(4)],1).astype(float)
 if not np.isfinite(sc).all() or (sc<=0).any() or (np.linalg.norm(q,axis=1)<1e-15).any(): raise ValueError('Invalid covariance')
 R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix(); M=R*sc[:,None,:]; return M@M.transpose(0,2,1),sc,R
source_x=xyz(rows); source_active=((source_x-b)@d)>pin; sourceC=covariance(rows)[0]
# In the active region the exact local determinant is 1-k*u.
def field(x):
 n=len(x); q=(x-b)@frame; s,u,z=q.T; t=np.maximum(s-pin,0); angle=k*t; co=np.cos(angle); si=np.sin(angle); active=s>pin
 if k==0: return x.copy(),np.broadcast_to(np.eye(3),(n,3,3)).copy()
 # Stable circular arc integrals also handle very small nonzero curvature.
 arc=t*np.sinc(angle/np.pi); rise=.5*k*t*t*np.sinc(angle/(2*np.pi))**2
 local=np.stack([pin+arc-u*si,rise+u*co,z],1); local[~active]=q[~active]
 L=np.zeros((n,3,3)); L[:,0,0]=co*(1-k*u); L[:,1,0]=si*(1-k*u); L[:,0,1]=-si; L[:,1,1]=co; L[:,2,2]=1; L[~active]=np.eye(3)
 return b+local@frame.T,frame[None]@L@frame.T
# Validate analytic derivatives on actual centers away from the nondifferentiable pin seam.
check_ids=np.linspace(0,len(rows)-1,min(257,len(rows)),dtype=int); check=source_x[check_ids]; step=1e-6*max(1.,float(np.max(abs(check-b)))); away=abs((check-b)@d-pin)>step*2; check=check[away]; jacerror=0.
if len(check):
 _,jj=field(check)
 for j in range(3):
  e=np.eye(3)[j]*step; fd=(field(check+e)[0]-field(check-e)[0])/(2*step); jacerror=max(jacerror,float(abs(fd-jj[:,:,j]).max()))
 if jacerror>1e-5: raise ValueError('Analytic Jacobian finite-difference verification failed')
directions=np.array([p for p in itertools.product([-1.,0.,1.],repeat=3) if any(p)]); directions/=np.linalg.norm(directions,axis=1)[:,None]; probes=np.concatenate([directions*r for r in [.5,1.]])
def audit(r):
 x=xyz(r); C,sc,R=covariance(r); y,J=field(x); n=len(x); q=(x-b)@frame; ds=sigma*np.sqrt(np.maximum(np.einsum('i,nij,j->n',d,C,d),0)); du=sigma*np.sqrt(np.maximum(np.einsum('i,nij,j->n',w,C,w),0)); umax=abs(q[:,1])+du; intersects=q[:,0]+ds>pin
 # Complete finite-sigma ellipsoid is inside this (s,u) rectangle. Taylor Hessian bound plus pin derivative jump.
 bound=.5*abs(k)*(1+abs(k)*umax)*ds**2+abs(k)*ds*du; crosses=(q[:,0]-ds<=pin)&intersects; bound+=crosses*abs(k)*umax*ds; bound*=intersects
 if k==0: bound[:]=0
 cdet=np.linalg.det(J); singular=np.linalg.svd(J,compute_uv=False); mindet=cdet.copy(); mins=singular.min(1); maxs=singular.max(1); sampled=np.zeros(n); relative=np.zeros(n); maxdisp=np.linalg.norm(y-x,axis=1); newC=J@C@J.transpose(0,2,1)
 for start in range(0,n,1024):
  end=min(n,start+1024); m=end-start; offsets=np.einsum('nij,sj->nsi',R[start:end]*sc[start:end,None,:],probes*sigma); p=x[start:end,None]+offsets; fp,jp=field(p.reshape(-1,3)); fp=fp.reshape(m,-1,3); jp=jp.reshape(m,-1,3,3); residual=fp-y[start:end,None]-np.einsum('nij,nsj->nsi',J[start:end],offsets); sampled[start:end]=np.linalg.norm(residual,axis=2).max(1); eig=np.linalg.eigvalsh(newC[start:end]); relative[start:end]=sampled[start:end]/np.sqrt(np.maximum(eig[:,0],1e-30)); sd=np.linalg.svd(jp,compute_uv=False); mins[start:end]=np.minimum(mins[start:end],sd.min((1,2))); maxs[start:end]=np.maximum(maxs[start:end],sd.max((1,2))); mindet[start:end]=np.minimum(mindet[start:end],np.linalg.det(jp).min(1)); maxdisp[start:end]=np.maximum(maxdisp[start:end],np.linalg.norm(fp-p,axis=2).max(1))
 amin=1-k*q[:,1]-abs(k)*du; amax=1-k*q[:,1]+abs(k)*du; mindet=np.minimum(mindet,np.where(intersects,amin,1)); mins=np.minimum(mins,np.where(intersects,np.minimum(1,np.maximum(amin,0)),1)); maxs=np.maximum(maxs,np.where(intersects,np.maximum(1,np.maximum(abs(amin),abs(amax))),1)); relbound=bound/np.maximum(singular.min(1)*sc.min(1),1e-30)
 reasons={'world_error':bound>B['max_world_error'],'relative_error':relbound>B['max_relative_error'],'determinant':mindet<B['min_determinant'],'stretch':(mins<lo)|(maxs>hi),'displacement':maxdisp>B['max_displacement']}; bad=np.logical_or.reduce(list(reasons.values()))
 return dict(x=x,C=C,y=y,J=J,bound=bound,sampled=sampled,relative=relative,relative_bound=relbound,mindet=mindet,minstretch=mins,maxstretch=maxs,maxdisp=maxdisp,bad=bad,crosses=crosses,reasons=reasons)
def set_cov(r,C):
 ev,U=np.linalg.eigh(C)
 if (ev<=0).any(): raise ValueError('Nonpositive covariance')
 U[np.linalg.det(U)<0,:,0]*=-1; quat=Rotation.from_matrix(U).as_quat()[:,[3,0,1,2]]
 for j in range(3): r['scale_'+str(j)]=.5*np.log(ev[:,j])
 for j in range(4): r['rot_'+str(j)]=quat[:,j]
def stats(a):
 keys=['bound','sampled','relative','relative_bound','mindet','minstretch','maxstretch','maxdisp']
 return {key:{'min':float(a[key].min()),'p50':float(np.median(a[key])),'p95':float(np.quantile(a[key],.95)),'max':float(a[key].max())} for key in keys}|{'failing_kernels':int(a['bad'].sum()),'failure_counts':{key:int(value.sum()) for key,value in a['reasons'].items()},'pin_seam_crossing_kernels':int(a['crosses'].sum())}
if len(rows)>B['max_selected_kernels']: raise ValueError('Selected row count exceeds explicit kernel budget')
initial=audit(rows); history=[stats(initial)]; split_moment_error=0.; split_mass_error=0.; rounds=0
while A.get('allow_subdivision',False) and rounds<B['max_split_rounds']:
 a=audit(rows); counts=np.bincount(parents,minlength=len(ids)); eligible=np.flatnonzero(a['bad']&source_active[parents]&(counts[parents]<B['max_children_per_row'])); capacity=min(B['max_selected_kernels']-len(rows),B['max_added_rows']-(len(rows)-len(ids)))
 if not len(eligible) or capacity<=0: break
 eligible=eligible[np.argsort(-a['bound'][eligible],kind='stable')]; chosen=[]; projected=counts.copy()
 for j in eligible:
  p=parents[j]
  if projected[p]<B['max_children_per_row']:
   chosen.append(j); projected[p]+=1
   if len(chosen)>=capacity: break
 if not chosen: break
 chosen=np.asarray(chosen); C=a['C'][chosen]; ev,U=np.linalg.eigh(C); score=ev*(np.einsum('i,nij->nj',d,U)**2+np.einsum('i,nij->nj',w,U)**2); pick=score.argmax(1); vec=U[np.arange(len(chosen)),:,pick]; val=ev[np.arange(len(chosen)),pick]; offset=np.sqrt(.5*val)[:,None]*vec; childC=C-offset[:,:,None]*offset[:,None,:]; c1=rows[chosen].copy(); c2=c1.copy(); center=a['x'][chosen]
 for j,key in enumerate(['x','y','z']): c1[key]=center[:,j]-offset[:,j]; c2[key]=center[:,j]+offset[:,j]
 set_cov(c1,childC); set_cov(c2,childC)
 # 3D integrated optical mass, not native projected alpha identity. Rendering must validate the latter.
 tau=np.logaddexp(0.,rows['opacity'][chosen].astype(float)); ratio=np.sqrt(np.linalg.det(C)/np.linalg.det(childC))*.5; childtau=tau*ratio; logits=childtau+np.log(-np.expm1(-childtau)); c1['opacity']=logits; c2['opacity']=logits; split_moment_error=max(split_moment_error,float(abs(childC+offset[:,:,None]*offset[:,None,:]-C).max())); split_mass_error=max(split_mass_error,float(abs(2*childtau*np.sqrt(np.linalg.det(childC))-tau*np.sqrt(np.linalg.det(C))).max())); keep=np.ones(len(rows),bool); keep[chosen]=False; rows=np.concatenate([rows[keep],c1,c2]); parents=np.r_[parents[keep],parents[chosen],parents[chosen]]; rounds+=1; history.append(stats(audit(rows)))
a=audit(rows); geometry_passed=not a['bad'].any(); conditioned=rows.copy(); active=source_active[parents]; posed=rows.copy(); J=a['J']; newC=J@a['C']@J.transpose(0,2,1); sherror=0.
# Verify aggregate mixture moments after native float serialization, including all split generations.
childC=covariance(conditioned)[0]; masses=np.logaddexp(0.,conditioned['opacity'].astype(float))*np.sqrt(np.maximum(np.linalg.det(childC),1e-300)); totals=np.bincount(parents,weights=masses,minlength=len(ids)); weights=masses/np.maximum(totals[parents],1e-300); means=np.zeros_like(source_x); np.add.at(means,parents,weights[:,None]*xyz(conditioned)); delta=xyz(conditioned)-means[parents]; mixture=np.zeros_like(sourceC); np.add.at(mixture,parents,weights[:,None,None]*(childC+delta[:,:,None]*delta[:,None,:])); source_mass=np.logaddexp(0.,v['opacity'][ids].astype(float))*np.sqrt(np.maximum(np.linalg.det(sourceC),1e-300)); moment_audit={'mean_max_world_error':float(abs(means-source_x).max()),'covariance_max_relative_frobenius_error':float((np.linalg.norm(mixture-sourceC,axis=(1,2))/np.maximum(np.linalg.norm(sourceC,axis=(1,2)),1e-300)).max()),'optical_mass_max_relative_error':float((abs(totals-source_mass)/np.maximum(source_mass,1e-300)).max())}
if moment_audit['mean_max_world_error']>1e-5*max(1,float(abs(source_x).max())) or max(moment_audit['covariance_max_relative_frobenius_error'],moment_audit['optical_mass_max_relative_error'])>1e-4: raise ValueError('Serialized subdivision moment preservation failed: '+str(moment_audit))
if k!=0 and geometry_passed:
 for j,key in enumerate(['x','y','z']): posed[key][active]=a['y'][active,j]
 temp=posed[active].copy(); set_cov(temp,newC[active]); posed[active]=temp; L,S,V=np.linalg.svd(J); polar=L@V
 if all(key in posed.dtype.names for key in ['nx','ny','nz']):
  normal=np.stack([rows[key] for key in ['nx','ny','nz']],1).astype(float); normal=np.linalg.solve(J.transpose(0,2,1),normal[:,:,None])[:,:,0]; normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-30)
  for j,key in enumerate(['nx','ny','nz']): posed[key][active]=normal[active,j]
 if degree:
  sys.path.insert(0,A['_gaussian_repo']); from utils.sh_utils import eval_sh
  def basis(dirs):
   cs=np.eye(K); return np.stack([eval_sh(degree,cs[i:i+1],dirs) for i in range(K)],-1).reshape(-1,K)
  rng=np.random.default_rng(9821); dirs=rng.normal(size=(64,3)); dirs/=np.linalg.norm(dirs,axis=1)[:,None]; checks=rng.normal(size=(41,3)); checks/=np.linalg.norm(checks,axis=1)[:,None]; b0=basis(dirs); v0=basis(checks); oldsh=np.stack([rows[key] for key in rest],1).reshape(len(rows),3,K-1).astype(float); sh=oldsh.copy()
  for start in range(0,len(rows),256):
   end=min(len(rows),start+256); P=polar[start:end]; rb=basis(np.einsum('sj,njk->nsk',dirs,P).reshape(-1,3)).reshape(end-start,len(dirs),K); vb=basis(np.einsum('sj,njk->nsk',checks,P).reshape(-1,3)).reshape(end-start,len(checks),K)
   for l in range(1,degree+1):
    sl=slice(l*l,(l+1)**2); cl=slice(l*l-1,(l+1)**2-1); T=np.einsum('ks,nst->nkt',np.linalg.pinv(b0[:,sl]),rb[:,:,sl]); sherror=max(sherror,float(abs(np.einsum('sk,nkt->nst',v0[:,sl],T)-vb[:,:,sl]).max())); sh[start:end,:,cl]=np.einsum('nck,njk->ncj',oldsh[start:end,:,cl],T)
  if sherror>1e-7: raise ValueError('Independent SH transport verification failed')
  flat=sh.reshape(len(rows),-1)
  for j,key in enumerate(rest): posed[key][active]=flat[active,j]
# Original row positions are retained; split siblings alone append.
def assemble(local):
 out=v.copy(); seen=np.zeros(len(ids),bool); extras=[]; output_ids=np.empty(len(local),np.int64)
 for j,p in enumerate(parents):
  if not seen[p]: out[ids[p]]=local[j]; output_ids[j]=ids[p]; seen[p]=True
  else: output_ids[j]=len(v)+len(extras); extras.append(local[j:j+1])
 if extras: out=np.concatenate([out]+extras)
 return out,output_ids
def write(local,name):
 allrows,outputids=assemble(local)
 for key in allrows.dtype.names:
  if allrows[key].dtype.kind=='f' and not np.isfinite(allrows[key]).all(): raise ValueError('Nonfinite serialized candidate '+key)
 dst=root/name; out=dst/'point_cloud/iteration_1/point_cloud.ply'; out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('wb') as f:
  for line in head: f.write(('element vertex %d\n'%len(allrows)).encode() if line.startswith(b'element vertex ') else line)
  f.write(allrows.tobytes())
 shutil.copy2(A['cameras'],dst/'cameras.json'); sourcedir=src.parent.parent.parent
 if (sourcedir/'exposure.json').is_file(): shutil.copy2(sourcedir/'exposure.json',dst/'exposure.json')
 (dst/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dst)))
 actual=PlyData.read(out)['vertex'].data; outside=np.ones(len(v),bool); outside[ids]=False
 if actual[:len(v)][outside].tobytes()!=v[outside].tobytes(): raise ValueError('Outside serialized rows changed')
 if actual[ids[~source_active]].tobytes()!=v[ids[~source_active]].tobytes(): raise ValueError('Pinned serialized rows changed')
 if sha(dst/'cameras.json')!=camsha: raise ValueError('Camera bytes changed')
 if k==0 and len(local)==len(ids) and actual.tobytes()!=v.tobytes(): raise ValueError('Zero bend changed serialized source')
 return str(dst),str(out),outputids
conditioned_model,conditioned_ply,outids=write(conditioned,'conditioned_source'); candidate_model,candidate_ply,_=write(posed,'bend_candidate'); mapping=root/'mapping.npz'; np.savez_compressed(mapping,source_indices=ids[parents],output_indices=outids,reviewed_source_indices=ids,pinned_source_indices=ids[~source_active],source_sha256=np.array(srcsha),world_error_bound=a['bound'],sampled_world_error=a['sampled'],relative_error_bound=a['relative_bound'],sampled_relative_error=a['relative'],failed=a['bad'],pin_seam_crossing=a['crosses'],**{'failed_'+key:value for key,value in a['reasons'].items()}); unsplit=np.bincount(parents,minlength=len(ids))[parents]==1
report={'geometry_passed':geometry_passed,'source_sha256':srcsha,'camera_sha256':camsha,'selected_source_rows':len(ids),'active_source_rows':int(source_active.sum()),'pinned_source_rows':int((~source_active).sum()),'selected_output_kernels':len(rows),'added_rows':len(rows)-len(ids),'split_rounds':rounds,'subdivision_history':history,'geometry':stats(a),'failing_pinned_kernels':int((a['bad']&~active).sum()),'budgets':B,'frame':{'anchor':b.tolist(),'direction':d.tolist(),'bend_direction':w.tolist(),'axis':axis.tolist(),'curvature':k,'pinned_length':pin},'moment_covariance_max_error_float64':split_moment_error,'integrated_optical_mass_max_error_float64':split_mass_error,'serialized_mixture_moment_audit':moment_audit,'analytic_jacobian_max_error':jacerror,'sh_independent_basis_max_error':sherror,'preservation':{'outside_records_byte_exact':True,'pinned_records_byte_exact':True,'camera_bytes_exact':True,'zero_bend_all_rows_byte_exact':bool(k==0 and len(rows)==len(ids)),'unsplit_dc_opacity_byte_exact':all(posed[key][unsplit].tobytes()==v[ids[parents[unsplit]]][key].tobytes() for key in ['opacity','f_dc_0','f_dc_1','f_dc_2'])},'mapping':str(mapping),'mapping_applies_to_candidate':candidate_model,'conditioned_model':conditioned_model,'conditioned_ply':conditioned_ply,'candidate_model':candidate_model,'candidate_ply':candidate_ply,'rollback_model':A['model'],'rollback_ply':str(src),'limitations':['Rows are caller-reviewed, not semantically certified; hidden or shared backing may move.','Finite-sigma bounds exclude infinite Gaussian tails. Conservative rectangle bounds can reject valid bends.','Pinned source rows are frozen byte-exact; broad pinned support can fail the seam bound and cannot be subdivided.','Binary mixtures preserve moments and 3D optical mass, not alpha compositing or exact projected appearance; native source-pose fidelity gates are mandatory.','Source-pose render identity does not certify deformed detail; edited detail and attachment crops require visual review.','Gradient energies describe fixed image regions, not motion-aligned surface detail or semantic identity.','No collision or topology certification. Unrelated serialized rows can change appearance through edited occlusion.','Displacement and relative residual probes are sampled. World remainder, relative upper bound, active determinant and stretch bounds cover the complete finite covariance ellipsoid.','RGB/detail gates use quantized native output images, with 1/255 pixel precision.']}
(root/'numerics.json').write_text(json.dumps(report,indent=2,allow_nan=False))
'''

def run(arguments,ctx):
 a=dict(arguments); root=Path(ctx.path('direct_bend')); root.mkdir(parents=True,exist_ok=True); names=a['review_views']+a['audit_views']
 if len(set(names))!=len(names): raise ValueError('Review and audit views must be unique and disjoint')
 if any(n not in a['regions'] for n in names): raise ValueError('Every view needs detail and attachment regions')
 a['_root']=str(root); a['_dependencies']=[ctx.resources['gaussian_dependency_path']]; a['_gaussian_repo']=ctx.resources['gaussian_repo']; req=root/'request.json'; req.write_text(json.dumps(a)); worker=root/'numerics.py'; worker.write_text(WORKER); log=root/'numerics.log'; env=os.environ.copy(); env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 with log.open('w') as f: p=subprocess.run([ctx.resources['gaussian_python'],str(worker),str(req)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=a.get('timeout_seconds',600))
 if p.returncode: raise RuntimeError('Direct bend numerical validation failed: '+str(log)+'\n'+log.read_text()[-6000:])
 report=json.loads((root/'numerics.json').read_text()); failures=[]; images=[]; audits={}
 if not report['geometry_passed']: failures.append('Finite-support geometry budgets exceeded; no deformation promoted')
 def render_model(model): return ctx.native('render_gaussian',{'model':model,'cameras':a['cameras'],'views':names,'resolution':a.get('resolution',800)})
 # Independently render the serialized conditioned model, even when no rows split.
 source=render_model(a['model']); conditioned=render_model(report['conditioned_model']); candidate=render_model(report['candidate_model']) if report['geometry_passed'] and a['bend']['curvature']!=0 else (conditioned if report['geometry_passed'] else source)
 import numpy as np
 from PIL import Image,ImageDraw
 def image(result,n):
  found=[p for p in result['images'] if Path(p).stem==Path(n).stem]
  if len(found)!=1: raise ValueError('Renderer did not return unique requested image '+n)
  return Image.open(found[0]).convert('RGB')
 def detail(x): return [np.diff(x,axis=0),np.diff(x,axis=1)]
 gates=a['identity_gates']
 for i,n in enumerate(names):
  si=image(source,n); ci=image(conditioned,n); ei=image(candidate,n)
  if si.size!=ci.size or si.size!=ei.size: raise ValueError('Render framing changed')
  s=np.asarray(si,dtype=float)/255; c=np.asarray(ci,dtype=float)/255; e=np.asarray(ei,dtype=float)/255; delta=abs(c-s); r={'split':'audit' if n in a['audit_views'] else 'review','full_rgb_mae':float(delta.mean()),'pixel_max':float(delta.max()),'regions':{}}; passed=r['full_rgb_mae']<=gates['full_rgb_mae'] and r['pixel_max']<=gates['pixel_max']
  for label in ['detail','attachment']:
   box=a['regions'][n][label+'_box']; l,t,rr,bb=box
   if not 0<=l<rr<=si.width or not 0<=t<bb<=si.height or min(rr-l,bb-t)<3: raise ValueError('Region outside rendered image or too small: '+n+' '+label)
   ss=s[t:bb,l:rr]; cc=c[t:bb,l:rr]; ee=e[t:bb,l:rr]; d0=detail(ss); d1=detail(cc); d2=detail(ee); metric={'source_identity_rgb_mae':float(abs(cc-ss).mean()),'source_identity_detail_mae':float(np.mean([abs(u-v).mean() for u,v in zip(d0,d1)])),'source_gradient_energy':float(np.mean([abs(u).mean() for u in d0])),'edited_gradient_energy':float(np.mean([abs(u).mean() for u in d2]))}; passed=passed and metric['source_identity_rgb_mae']<=gates['region_rgb_mae'] and metric['source_identity_detail_mae']<=gates['detail_mae']; panels=[]
   third='bent candidate' if report['geometry_passed'] else 'returned source'
   for text,im in [('source',si),('conditioned source',ci),(third,ei)]:
    crop=im.crop(tuple(box)); panel=Image.new('RGB',(crop.width,crop.height+20),'white'); panel.paste(crop,(0,20)); ImageDraw.Draw(panel).text((2,2),text,fill='black'); panels.append(panel)
   strip=Image.new('RGB',(sum(p.width for p in panels),panels[0].height),'white'); xx=0
   for panel in panels: strip.paste(panel,(xx,0)); xx+=panel.width
   out=root/('%03d_%s.png'%(i,label)); strip.save(out); images.append(str(out)); metric['crop']=str(out); r['regions'][label]=metric
  protection=a['regions'][n].get('protected_mask')
  if protection:
   mask=Image.open(protection).convert('L')
   if abs(mask.width/mask.height-si.width/si.height)>.01: raise ValueError('Protected mask aspect mismatch')
   mask=np.asarray(mask.resize(si.size,Image.Resampling.NEAREST))>127
   if not mask.any(): raise ValueError('Protected mask is empty')
   r['edited_protected_max']=float(abs(e-s)[mask].max())
   if r['edited_protected_max']>gates['protected_max']: failures.append(n+': edited protected region exceeds gate')
  r['source_identity_passed']=bool(passed)
  if not passed: failures.append(n+': conditioned source identity/detail gate failed')
  audits[n]=r
 accepted=not failures; scope='Caller geometry and source-pose identity budgets passed; deformed appearance and semantic scope require visual review.'; report.update(accepted=accepted,acceptance_scope=scope,source_identity_audit=audits,review_views=a['review_views'],audit_views=a['audit_views'],audit_used_for_construction=False,identity_gates=gates,failure_reasons=failures,images=images,requires_visual_review=True); path=root/'report.json'; path.write_text(json.dumps(report,indent=2,allow_nan=False))
 return {'accepted':accepted,'acceptance_scope':scope if accepted else 'Rejected; returned original source.','model':report['candidate_model'] if accepted else a['model'],'point_cloud':report['candidate_ply'] if accepted else report['rollback_ply'],'rollback_model':a['model'],'report':str(path),'mapping':report['mapping'],'mapping_applies_to_candidate':report['candidate_model'],'conditioned_source_candidate':report['conditioned_model'],'geometry_passed':report['geometry_passed'],'geometry':report['geometry'],'added_rows':report['added_rows'],'source_identity_audit':audits,'preservation':report['preservation'],'failure_reasons':failures,'images':images,'requires_visual_review':True}
