import os, sys, json, subprocess, shutil
from pathlib import Path
WORKER=r'''
import sys,json,math,hashlib,shutil,itertools
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
A=json.loads(Path(sys.argv[1]).read_text());root=Path(A['_root']);stage=sys.argv[2]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def locate(p):
 p=Path(p)
 if p.is_file():return p
 fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not fs:raise ValueError('No Gaussian PLY')
 return max(fs,key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
def read(p):
 types={'char':'i1','uchar':'u1','short':'i2','ushort':'u2','int':'i4','uint':'u4','float':'f4','double':'f8','int8':'i1','uint8':'u1','int16':'i2','uint16':'u2','int32':'i4','uint32':'u4','float32':'f4','float64':'f8'}
 head=[];props=[];current=None;first=None;count=None;endian=None
 with open(p,'rb') as f:
  line=f.readline()
  if line.strip()!=b'ply':raise ValueError('Expected binary scalar PLY')
  head.append(line)
  for _ in range(10000):
   line=f.readline()
   if not line:raise ValueError('Truncated PLY header')
   head.append(line);t=line.decode('ascii').split()
   if not t:continue
   if t[0]=='format':endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(t[1])
   if t[0]=='element':
    current=t[1]
    if first is None:first=current
    if current=='vertex':
     if count is not None:raise ValueError('Duplicate vertex element')
     count=int(t[2])
    elif int(t[2])!=0:raise ValueError('Only vertex payload supported')
   if t[0]=='property' and current=='vertex':
    if len(t)!=3 or t[1] not in types:raise ValueError('Scalar vertex properties required')
    props.append((t[2],types[t[1]]))
   if t[0]=='end_header':offset=f.tell();break
  else:raise ValueError('Invalid PLY header')
 if not endian or first!='vertex' or count is None or count<1:raise ValueError('Binary vertex-first PLY required')
 dt=np.dtype([(k,endian+t) for k,t in props])
 if Path(p).stat().st_size!=offset+count*dt.itemsize:raise ValueError('Unexpected PLY payload length')
 return np.memmap(p,dtype=dt,mode='r',offset=offset,shape=(count,)),head,offset
cams=json.loads(Path(A['cameras']).read_text())
if not isinstance(cams,list):raise ValueError('Registered camera list required')
lookup={c['img_name']:c for c in cams}
if len(lookup)!=len(cams):raise ValueError('Duplicate registered camera names')
preview=A['preview_views'];audit=A['audit_views'];names=preview+audit
if not preview or not audit or len(set(names))!=len(names) or set(audit)&set(A['evidence_views']):raise ValueError('Preview/audit must be unique; audit disjoint from all evidence views')
if not set(A.get('contact_regions',{})).issubset(names):raise ValueError('Contact region keys must be rendered views')
for name,box in A.get('contact_regions',{}).items():
 if len(box)!=4 or not np.isfinite(box).all() or not 0<=box[0]<box[2]<=1 or not 0<=box[1]<box[3]<=1:raise ValueError('Ordered normalized contact regions required')
for name in set(names+A['evidence_views']):
 if name not in lookup:raise ValueError('Unregistered view: '+name)
 c=lookup[name];R=np.asarray(c['rotation'],float);C=np.asarray(c['position'],float)
 if R.shape!=(3,3) or C.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or abs(np.linalg.det(R)-1)>1e-5 or not np.isfinite([c['width'],c['height'],c['fx'],c['fy']]).all() or min(c['width'],c['height'],c['fx'],c['fy'])<=0:raise ValueError('Invalid registered C2W camera')
def project(p,name,w,h):
 c=lookup[name];q=(p-np.asarray(c['position']))@np.asarray(c['rotation']);z=q[:,2];uv=(q[:,:2]/np.maximum(z[:,None],1e-12)*[c['fx'],c['fy']]+[c.get('cx',c['width']/2),c.get('cy',c['height']/2)])*[w/c['width'],h/c['height']]
 return uv,z
if stage=='crops':
 result=json.loads((root/'result.json').read_text());rr=json.loads((root/'renders.json').read_text());Z=np.load(root/'deformation.npz',allow_pickle=False);points=Z['contact_samples'];crops=[];review={};missing=[]
 for i,name in enumerate(names):
  ims={k:Image.open(Path(v['rgb'])/(Path(name).stem+'.png')).convert('RGB') for k,v in rr.items()};w,h=ims['before'].size
  if any(im.size!=(w,h) for im in ims.values()):raise ValueError('Native render size mismatch')
  region=A.get('contact_regions',{}).get(name)
  if region is not None:
   x0,y0,x1,y1=region;box=(int(x0*w),int(y0*h),min(w,math.ceil(x1*w)),min(h,math.ceil(y1*h)));origin='explicit reviewed runtime region'
  else:
   uv,z=project(points,name,w,h);good=(z>.01)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
   if not good.any():
    missing.append(name);review[name]={'split':'audit' if name in audit else 'preview','contact_visible_proxy':False,'warning':'No in-frame contact samples. Supply reviewed contact_regions.'};continue
   uv=uv[good];pad=A.get('crop_padding_pixels',16);lo=np.floor(uv.min(0)).astype(int)-pad;hi=np.ceil(uv.max(0)).astype(int)+pad+1;box=(max(0,int(lo[0])),max(0,int(lo[1])),min(w,int(hi[0])),min(h,int(hi[1])));origin='projected finite contact kernel samples; not visibility certified'
  panels=[]
  for key,label in [('before','Before full'),('after','After full'),('isolated_before','Before isolated'),('isolated_after','After isolated')]:
   im=ims[key].crop(box);im=im.resize((im.width*2,im.height*2),Image.Resampling.NEAREST);panel=Image.new('RGB',(im.width,im.height+24),'white');panel.paste(im,(0,24));ImageDraw.Draw(panel).text((3,5),label,fill='black');panels.append(panel)
  strip=Image.new('RGB',(sum(p.width for p in panels),panels[0].height),'white');xpos=0
  for p in panels:strip.paste(p,(xpos,0));xpos+=p.width
  path=root/('contact_%03d.png'%i);strip.save(path);crops.append(str(path));b=np.asarray(ims['before'].crop(box),float);a=np.asarray(ims['after'].crop(box),float)
  review[name]={'split':'audit' if name in audit else 'preview','box_pixels':list(box),'region_source':origin,'full_rgb_mae':float(np.abs(a-b).mean()/255),'full_rgb_max_delta':float(np.abs(a-b).max()/255),'crop':str(path),'note':'Pinned records exact does not imply pixel invariance: occlusion/infinite tails change pixels. No automatic perceptual acceptance.'}
 result.update(renders=rr,view_diagnostics=review,images=crops,contact_review_available=not missing,visual_review_complete=False)
 if missing:raise ValueError('Contact review unavailable in '+str(missing))
 (root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));sys.exit(0)
src=locate(A['model']);v,head,offset=read(src);N=len(v);srcsha=sha(src);camsha=sha(A['cameras']);sel=A['reviewed_selection'];evidence=A['support_evidence']
if srcsha!=sel['source_sha256'] or sha(sel['path'])!=sel['sha256']:raise ValueError('Reviewed selection SHA mismatch')
if sha(evidence['path'])!=evidence['sha256']:raise ValueError('Support evidence SHA mismatch')
E=json.loads(Path(evidence['path']).read_text())
if E.get('source_sha256',E.get('current_ply_sha256'))!=srcsha:raise ValueError('Support evidence is not bound to this source PLY')
if not set(E.get('evidence_views',[])).issubset(A['evidence_views']):raise ValueError('Declare every support evidence view')
z=np.load(sel['path'],allow_pickle=False)
if isinstance(z,np.lib.npyio.NpzFile):
 if 'indices' not in z:raise ValueError('Selection NPZ requires indices')
 if 'source_sha256' in z and str(z['source_sha256'].item())!=srcsha:raise ValueError('Selection embedded SHA mismatch')
 ids=np.asarray(z['indices']);z.close()
else:ids=np.asarray(z)
if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or (ids<0).any() or (ids>=N).any() or len(np.unique(ids))!=len(ids):raise ValueError('Unique nonempty valid integer source rows required')
ids=np.sort(ids.astype(np.int64));s=v[ids].copy();keys=v.dtype.names;required=['x','y','z','opacity']+['f_dc_'+str(i) for i in range(3)]+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
if any(k not in keys for k in required) or any(v.dtype[k].kind!='f' for k in required):raise ValueError('Native floating Gaussian fields required')
for k in keys:
 if s[k].dtype.kind=='f' and not np.isfinite(s[k]).all():raise ValueError('Nonfinite reviewed row field: '+k)
rest=sorted([k for k in keys if k.startswith('f_rest_')],key=lambda k:int(k.rsplit('_',1)[1]));K=1+len(rest)//3;degree=round(math.sqrt(K)-1)
if degree not in range(4) or K!=(degree+1)**2 or len(rest)!=3*(K-1) or rest!=['f_rest_'+str(i) for i in range(len(rest))] or any(v.dtype[k].kind!='f' for k in rest):raise ValueError('Native SH degree 0..3 required')
n=np.asarray(A['plane']['normal'],float);d=float(A['plane']['offset']);up=np.asarray(A['world_up'],float);anchor=np.asarray(A['anchor'],float);scale=float(A['scale']);sigma=float(A['support_sigma']);bands=A['bands'];pin=float(bands['pin_height']);end=float(bands['transition_end_height']);contact=float(bands['contact_height']);B=A['bounds'];stretch=np.asarray(B['stretch_bounds'],float);tol=B.get('transport_relative_tolerance',1e-5)
if n.shape!=(3,) or up.shape!=(3,) or anchor.shape!=(3,) or stretch.shape!=(2,) or not np.isfinite(np.r_[n,d,up,anchor,scale,sigma,pin,end,contact,stretch,tol,B['min_determinant'],B['max_displacement'],B['max_linearization_error']]).all():raise ValueError('Finite plane/up/anchor/bands/bounds required')
if abs(np.linalg.norm(n)-1)>1e-6 or abs(np.linalg.norm(up)-1)>1e-6 or n@up<=0:raise ValueError('Unit plane normal oriented toward unit world_up required')
if not np.allclose(np.asarray(E['normal']),n,atol=1e-9,rtol=0) or abs(float(E['offset'])-d)>1e-9:raise ValueError('Runtime plane differs from reviewed support evidence')
if abs(anchor@n-d)>1e-6 or not contact<=pin<end or not scale>1 or not 1<=sigma<=4 or not 0<stretch[0]<=1<=stretch[1] or not 0<tol<=.001 or not 0<B['min_determinant']<=1 or min(B['max_displacement'],B['max_linearization_error'])<=0:raise ValueError('Invalid anchor, growth bands or bounds')
normalkeys=['nx','ny','nz'];hasnorm=all(k in keys for k in normalkeys)
if any(k in keys for k in normalkeys) and not hasnorm:raise ValueError('Incomplete normal fields')
if hasnorm and any(v.dtype[k].kind!='f' for k in normalkeys):raise ValueError('Floating normal fields required')
x=np.column_stack([s[k] for k in ['x','y','z']]).astype(float);sc=np.exp(np.column_stack([s['scale_'+str(i)] for i in range(3)]).astype(float));quats=np.column_stack([s['rot_'+str(i)] for i in [1,2,3,0]]).astype(float)
if not np.isfinite(sc).all() or (sc<=0).any() or (np.linalg.norm(quats,axis=1)<1e-12).any():raise ValueError('Invalid selected covariance')
Q=Rotation.from_quat(quats).as_matrix();axes=Q*sc[:,None,:];nr=sigma*np.linalg.norm(np.einsum('i,nij->nj',n,axes),axis=1);height=x@n-d;clearance=height-nr;pinned=clearance<=pin;contactrows=clearance<=contact;active=~pinned
if not pinned.any() or not contactrows.any():raise ValueError('No reviewed finite contact/pin rows; inspect scope, plane, bands')
def field(p,radius):
 # Original covariance radius is constant within each row-local map.
 t=np.clip((p@n-d-radius-pin)/(end-pin),0,1);w=t**3*(10+t*(-15+6*t));wp=30*t*t*(1-t)*(1-t)/(end-pin);a=(scale-1)*w;ap=(scale-1)*wp;delta=p-anchor
 return p+a[:,None]*delta,(1+a)[:,None,None]*np.eye(3)[None]+ap[:,None,None]*delta[:,:,None]*n[None,None,:],w
# Native real SH convention, checked degree-wise at independent directions.
def basis(p):
 x,y,z=p[...,0],p[...,1],p[...,2];out=[np.full_like(x,.28209479177387814)]
 if degree:
  c=.4886025119029199;out.extend([-c*y,c*z,-c*x])
 if degree>1:out.extend([1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*z*z-x*x-y*y),-1.0925484305920792*x*z,.5462742152960396*(x*x-y*y)])
 if degree>2:out.extend([-.5900435899266435*y*(3*x*x-y*y),2.890611442640554*x*y*z,-.4570457994644658*y*(4*z*z-x*x-y*y),.3731763325901154*z*(2*z*z-3*x*x-3*y*y),-.4570457994644658*x*(4*z*z-x*x-y*y),1.445305721320277*z*(x*x-y*y),-.5900435899266435*x*(x*x-3*y*y)])
 return np.stack(out,-1)
def dirs(count,phase):
 k=np.arange(count)+.5;z=1-2*k/count;r=np.sqrt(1-z*z);t=k*(math.pi*(3-math.sqrt(5)))+phase;return np.column_stack([r*np.cos(t),r*np.sin(t),z])
directions=dirs(40,0);checks=dirs(29,.71);B0=basis(directions);V0=basis(checks);inverses={l:np.linalg.pinv(B0[:,l*l:(l+1)**2]) for l in range(1,degree+1)}
posed=s.copy();y=x.copy();Jall=np.repeat(np.eye(3)[None],len(s),axis=0);weights=np.zeros(len(s));failures=[]
row_error=np.zeros(len(s));row_bound=np.zeros(len(s));row_native=np.zeros(len(s));row_stretch_min=np.ones(len(s));row_stretch_max=np.ones(len(s));row_det=np.ones(len(s));lower_after=clearance.copy();intruding=[]
stats={'sampled_min_determinant':1.,'sampled_stretch_min':1.,'sampled_stretch_max':1.,'sampled_field_max_displacement':0.,'sampled_native_max_displacement':0.,'native_displacement_upper_bound':0.,'sampled_max_linearization_error':0.,'max_covariance_relative_error':0.,'max_sh_basis_error':0.,'max_sh_coefficient_transport_error':0.,'max_jacobian_finite_difference_error':0.,'new_contact_intrusions':0}
sampledirs=np.array([q for q in itertools.product([-1.,0.,1.],repeat=3) if any(q)]);sampledirs/=np.linalg.norm(sampledirs,axis=1)[:,None];activeids=np.flatnonzero(active)
for start in range(0,len(activeids),2048):
 ii=activeids[start:start+2048];p=x[ii];ax=axes[ii];r=nr[ii];yy,J,w=field(p,r);y[ii]=yy;Jall[ii]=J;weights[ii]=w;eps=max(1e-7,(end-pin)*1e-6)
 for j in range(3):
  e=np.eye(3)[j]*eps;fd=(field(p+e,r)[0]-field(p-e,r)[0])/(2*eps);stats['max_jacobian_finite_difference_error']=max(stats['max_jacobian_finite_difference_error'],float(np.max(np.abs(fd-J[:,:,j]))))
 U,ss,_=np.linalg.svd(J@ax);bad=np.linalg.det(U)<0;U[bad,:,2]*=-1;quat=Rotation.from_matrix(U).as_quat()[:,[3,0,1,2]]
 for j,k in enumerate(['x','y','z']):posed[k][ii]=yy[:,j]
 for j in range(3):posed['scale_'+str(j)][ii]=np.log(ss[:,j])
 for j in range(4):posed['rot_'+str(j)][ii]=quat[:,j]
 if hasnorm:
  normals=np.column_stack([s[k][ii] for k in normalkeys]).astype(float);nn=np.linalg.solve(J.transpose(0,2,1),normals[:,:,None])[:,:,0];length=np.linalg.norm(nn,axis=1);nz=length>0;nn[nz]/=length[nz,None]
  for j,k in enumerate(normalkeys):posed[k][ii]=nn[:,j]
 L,_,V=np.linalg.svd(J);polar=L@V
 if degree:
  sh=np.column_stack([s[k][ii] for k in rest]).reshape(len(ii),3,K-1).astype(float);outsh=sh.copy();rb=basis(np.einsum('sj,njk->nsk',directions,polar));vb=basis(np.einsum('sj,njk->nsk',checks,polar))
  for l in range(1,degree+1):
   sl=slice(l*l,(l+1)**2);cs=slice(l*l-1,(l+1)**2-1);mat=np.einsum('ks,nst->nkt',inverses[l],rb[:,:,sl]);stats['max_sh_basis_error']=max(stats['max_sh_basis_error'],float(np.max(np.abs(np.einsum('sk,nkt->nst',V0[:,sl],mat)-vb[:,:,sl]))));outsh[:,:,cs]=np.einsum('nck,njk->ncj',sh[:,:,cs],mat)
  flat=outsh.reshape(len(ii),-1)
  for j,k in enumerate(rest):posed[k][ii]=flat[:,j]
  packed=np.column_stack([posed[k][ii] for k in rest]).reshape(len(ii),3,K-1).astype(float);expected=np.einsum('nsk,nck->nsc',vb[:,:,1:],sh);observed=np.einsum('sk,nck->nsc',V0[:,1:],packed);stats['max_sh_coefficient_transport_error']=max(stats['max_sh_coefficient_transport_error'],float(np.max(np.abs(expected-observed)/(1+np.abs(expected)))))
 psc=np.exp(np.column_stack([posed['scale_'+str(j)][ii] for j in range(3)]).astype(float));pq=Rotation.from_quat(np.column_stack([posed['rot_'+str(j)][ii] for j in [1,2,3,0]])).as_matrix();pax=pq*psc[:,None,:];intended=(J@ax)@(J@ax).transpose(0,2,1);observed=pax@pax.transpose(0,2,1);rel=np.linalg.norm(observed-intended,axis=(1,2))/np.linalg.norm(intended,axis=(1,2));stats['max_covariance_relative_error']=max(stats['max_covariance_relative_error'],float(rel.max()))
 py=np.column_stack([posed[k][ii] for k in ['x','y','z']]).astype(float);lower=py@n-d-sigma*np.linalg.norm(np.einsum('i,nij->nj',n,pax),axis=1);lower_after[ii]=lower;intruding.extend(ids[ii[lower<=contact]].tolist())
 # Native support displacement: triangle/operator-norm upper bound for all points in original finite ellipsoid.
 # Add a factor-rounding perturbation bound from the covariance residual, plus center rounding.
 center_error=np.linalg.norm(py-yy,axis=1);factor_error=sigma*np.sqrt(np.linalg.norm(observed-intended,ord=2,axis=(1,2)));row_bound[ii]=np.linalg.norm(yy-p,axis=1)+sigma*np.linalg.svd((J-np.eye(3)[None])@ax,compute_uv=False)[:,0]+center_error+factor_error
 offs=sigma*np.einsum('nij,sj->nsi',ax,sampledirs);localn=np.einsum('i,nij->nj',n,ax);normaloff=sigma*np.einsum('nij,nj->ni',ax,localn)/np.maximum(np.linalg.norm(localn,axis=1)[:,None],1e-30);offs=np.concatenate([np.zeros((len(ii),1,3)),offs,normaloff[:,None,:],-normaloff[:,None,:]],axis=1)
 pp=p[:,None,:]+offs;by,Js,_=field(pp.reshape(-1,3),np.repeat(r,pp.shape[1]));singular=np.linalg.svd(Js,compute_uv=False).reshape(len(ii),29,3);det=np.linalg.det(Js).reshape(len(ii),29);actual=by.reshape(pp.shape);affine=yy[:,None,:]+np.einsum('nij,nsj->nsi',J,offs)
 row_error[ii]=np.linalg.norm(actual-affine,axis=2).max(1);row_native[ii]=np.linalg.norm(affine-pp,axis=2).max(1);row_stretch_min[ii]=singular.min((1,2));row_stretch_max[ii]=singular.max((1,2));row_det[ii]=det.min(1);stats['sampled_field_max_displacement']=max(stats['sampled_field_max_displacement'],float(np.linalg.norm(actual-pp,axis=2).max()))
stats.update(sampled_min_determinant=float(row_det.min()),sampled_stretch_min=float(row_stretch_min.min()),sampled_stretch_max=float(row_stretch_max.max()),sampled_native_max_displacement=float(row_native.max()),native_displacement_upper_bound=float(row_bound.max()),sampled_max_linearization_error=float(row_error.max()),new_contact_intrusions=len(intruding))
for name,value,limit in [('field_displacement',stats['sampled_field_max_displacement'],B['max_displacement']),('native_support_displacement',stats['native_displacement_upper_bound'],B['max_displacement']),('max_linearization_error',stats['sampled_max_linearization_error'],B['max_linearization_error']),('covariance_transport',stats['max_covariance_relative_error'],tol),('sh_transport',stats['max_sh_coefficient_transport_error'],tol),('sh_basis',stats['max_sh_basis_error'],1e-8),('analytic_jacobian',stats['max_jacobian_finite_difference_error'],1e-6)]:
 if not math.isfinite(value) or value>limit:failures.append(name+' bound failed: '+str(value)+' > '+str(limit))
if stats['sampled_min_determinant']<B['min_determinant']:failures.append('Minimum determinant bound failed')
if stats['sampled_stretch_min']<stretch[0] or stats['sampled_stretch_max']>stretch[1]:failures.append('Finite-support stretch bounds failed')
if intruding:failures.append('Transformed finite covariance enters protected contact band')
if not active.any():failures.append('No active rows above pin band')
for k in keys:
 if posed[k].dtype.kind=='f' and not np.isfinite(posed[k]).all():failures.append('Nonfinite transported field '+k)
if posed[pinned].tobytes()!=s[pinned].tobytes():failures.append('Pinned record preservation failed')
allowed=set(['x','y','z']+['scale_'+str(j) for j in range(3)]+['rot_'+str(j) for j in range(4)]+rest+(normalkeys if hasnorm else []))
if any(posed[k].tobytes()!=s[k].tobytes() for k in keys if k not in allowed):failures.append('Unauthorized selected attribute change')
if sha(src)!=srcsha or sha(A['cameras'])!=camsha:raise ValueError('Input changed during operation')
accepted=not failures;source_dir=Path(A['model']) if Path(A['model']).is_dir() else src.parent.parent.parent
# Preserve existing native metadata bytes. Missing cfg only gets generic renderer defaults.
def metadata(dest):
 dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
 for k in ['cfg_args','exposure.json']:
  if (source_dir/k).is_file():shutil.copy2(source_dir/k,dest/k)
 shutil.copy2(A['cameras'],dest/'cameras.json')
 if not (dest/'cfg_args').exists():(dest/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dest)))
def fullmodel(dest,rows=None):
 dest=Path(dest);metadata(dest);out=dest/'point_cloud/iteration_1/point_cloud.ply';out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,out)
 if rows is not None:
  m=np.memmap(out,dtype=v.dtype,mode='r+',offset=offset,shape=(N,));m[ids]=rows;m.flush();del m
 return str(out)
def isolated(dest,rows):
 dest=Path(dest);metadata(dest);out=dest/'point_cloud/iteration_1/point_cloud.ply';out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('wb') as f:
  for line in head:f.write(('element vertex %d\n'%len(rows)).encode() if line.startswith(b'element vertex ') else line)
  f.write(rows.tobytes())
 return str(out)
before_model=str(source_dir)
if not Path(A['model']).is_dir():before_model=str(root/'source_model');fullmodel(before_model)
outmodel=str(root/'model') if accepted else before_model;output=fullmodel(outmodel,posed) if accepted else str(src)
preservation={'outside_records_byte_exact':True,'pinned_records_byte_exact':True,'contact_records_byte_exact':True,'opacity_and_dc_byte_exact':True,'unauthorized_attributes_byte_exact':True,'header_byte_exact':True,'camera_bytes_exact':True,'auxiliary_metadata_byte_exact':True}
if accepted:
 written,wh,wo=read(output);preservation['header_byte_exact']=head==wh and offset==wo
 for start in range(0,N,65536):
  stop=min(N,start+65536);aa=np.asarray(v[start:stop]);bb=np.asarray(written[start:stop]);local=np.zeros(stop-start,bool);lo=np.searchsorted(ids,start);hi=np.searchsorted(ids,stop);local[ids[lo:hi]-start]=True;preservation['outside_records_byte_exact'] &= aa[~local].tobytes()==bb[~local].tobytes()
  for k in keys:
   if k not in allowed:preservation['unauthorized_attributes_byte_exact'] &= aa[k].tobytes()==bb[k].tobytes()
 preservation['pinned_records_byte_exact']=written[ids[pinned]].tobytes()==s[pinned].tobytes();preservation['contact_records_byte_exact']=written[ids[contactrows]].tobytes()==s[contactrows].tobytes();preservation['opacity_and_dc_byte_exact']=all(written[k].tobytes()==v[k].tobytes() for k in ['opacity','f_dc_0','f_dc_1','f_dc_2']);preservation['camera_bytes_exact']=sha(Path(outmodel)/'cameras.json')==camsha
 for k in ['cfg_args','exposure.json']:
  if (source_dir/k).is_file():preservation['auxiliary_metadata_byte_exact'] &= sha(source_dir/k)==sha(Path(outmodel)/k)
 if not all(preservation.values()):failures.append('Serialized record/metadata preservation gate failed');accepted=False;shutil.rmtree(outmodel);outmodel=before_model;output=str(src)
iso_before=None;iso_after=None
if accepted:isolated(root/'isolated_before',s);isolated(root/'isolated_after',posed);iso_before=str(root/'isolated_before');iso_after=str(root/'isolated_after')
ci=np.flatnonzero(contactrows);cx=x[ci];ca=axes[ci];cp=np.concatenate([cx]+[cx+sign*sigma*ca[:,:,j] for j in range(3) for sign in [-1,1]])
np.savez_compressed(root/'deformation.npz',source_sha256=np.array(srcsha),source_vertex_count=np.array(N),indices=ids,pinned_indices=ids[pinned],contact_indices=ids[contactrows],source_positions=x,candidate_positions=y,candidate_jacobian=Jall,growth_weight=weights,finite_lower_before=clearance,candidate_finite_lower_after=lower_after,contact_samples=cp,sampled_linearization_error=row_error,native_displacement_upper_bound=row_bound,sampled_native_displacement=row_native,sampled_stretch_min=row_stretch_min,sampled_stretch_max=row_stretch_max,sampled_min_determinant=row_det,new_contact_intrusion_indices=np.asarray(intruding,np.int64))
quantiles={k:np.quantile(vals,[0,.5,.9,.99,.999,1]).tolist() for k,vals in [('linearization_error',row_error),('native_displacement_bound',row_bound)]}
summary={'source_rows':N,'selected_rows':len(ids),'pinned_rows':int(pinned.sum()),'contact_rows':int(contactrows.sum()),'active_rows':int(active.sum()),'fully_grown_rows':int((weights==1).sum()),'scale':scale,'candidate_maximum_center_displacement':float(np.linalg.norm(y-x,axis=1).max()),'output_contact_band_displacement':0.,'output_pin_band_displacement':0.,'requested_similarity_reached_only_above_clearance':end,'finite_support_samples_per_active_row':29,'diagnostic_quantile_levels':[0,.5,.9,.99,.999,1],'diagnostic_quantiles':quantiles,**stats}
limitations=['Reviewed scope/plane evidence is caller supplied. Hashes prevent stale application, not incorrect review.','C2 covariance-clearance growth uses row-local maps, not a uniform similarity or single global diffeomorphism. Large low kernels remain unchanged.','Finite-support Jacobian/affine-error sampling does not prove global injectivity, collision freedom or inter-kernel continuity.','Original finite contact kernels are exact; new finite kernels may not enter the protected contact band. Original unsupported contact is not repaired. Infinite Gaussian tails are not bounded.','Outside/pinned bytes are exact; pixels can change through occlusion/infinite tails. Appearance is transported, not refitted: large growth/shear can stretch texture.','Audit cameras never enter deformation/parameter fitting in this tool. The caller must disclose all prior evidence views and obtain fresh independent audits.','Automatic contact crops can be broad because of coarse kernels. Supply explicit reviewed normalized contact_regions when necessary.','accepted means geometry/preservation/native-preview gates passed, not perceptual completion. All before/after/full/isolated crops still require visual review.']
report={'accepted':accepted,'geometry_gates_passed':accepted,'source_sha256':srcsha,'camera_sha256':camsha,'selection_sha256':sel['sha256'],'support_evidence_sha256':evidence['sha256'],'plane':A['plane'],'bands':bands,'support_sigma':sigma,'anchor':anchor.tolist(),'bounds':B,'summary':summary,'preservation':preservation,'preservation_note':'Checks apply to promoted candidate if accepted; otherwise the original source is returned unchanged.','failure_reasons':failures,'evidence_views':A['evidence_views'],'preview_views':preview,'audit_views':audit,'audit_used_for_geometry':False,'limitations':limitations}
(root/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));result={'accepted':accepted,'geometry_gates_passed':accepted,'model':outmodel,'point_cloud':output,'rollback_model':before_model,'rollback_point_cloud':str(src),'isolated_before':iso_before,'isolated_after':iso_after,'report':str(root/'report.json'),'deformation':str(root/'deformation.npz'),'summary':summary,'preservation':preservation,'failure_reasons':failures,'requires_visual_review':True,'visual_review_complete':False,'images':[]};(root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
'''
def run(arguments,ctx):
 a=dict(arguments);root=Path(ctx.path('support_pinned_resize'));root.mkdir(parents=True,exist_ok=True);a['_root']=str(root);cfg=root/'request.json';cfg.write_text(json.dumps(a));worker=root/'worker.py';worker.write_text(WORKER);env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 def execute(stage):
  log=root/(stage+'.log')
  with log.open('w') as f:p=subprocess.run([sys.executable,str(worker),str(cfg),stage],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=a.get('timeout_seconds',1200))
  if p.returncode:raise RuntimeError('Support-pinned resize '+stage+' failed; '+str(log)+'\n'+log.read_text()[-6000:])
 execute('prepare');result=json.loads((root/'result.json').read_text())
 if not result['accepted']:return result
 renders={}
 try:
  for label,model in [('before',result['rollback_model']),('after',result['model']),('isolated_before',result['isolated_before']),('isolated_after',result['isolated_after'])]:
   rr=ctx.call('render_gaussian',{'model':model,'cameras':a['cameras'],'views':a['preview_views']+a['audit_views'],'resolution':a.get('resolution',600)})
   if 'rgb' not in rr:raise RuntimeError('Native render returned no RGB: '+str(rr))
   renders[label]=rr
  (root/'renders.json').write_text(json.dumps(renders));execute('crops');return json.loads((root/'result.json').read_text())
 except Exception as e:
  result.update(accepted=False,model=result['rollback_model'],point_cloud=result['rollback_point_cloud'],failure_reasons=['Native preview/audit failed; original returned: '+str(e)],renders=renders,contact_review_available=False,requires_visual_review=True)
  report=json.loads((root/'report.json').read_text());report.update(accepted=False,failure_reasons=result['failure_reasons']);(root/'report.json').write_text(json.dumps(report,indent=2));(root/'result.json').write_text(json.dumps(result,indent=2));return result
