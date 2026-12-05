import json,os,subprocess
from pathlib import Path
WORKER=r'''
import sys,json,math,hashlib,shutil,itertools
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw
from plyfile import PlyData
import torch
from torch.nn import functional as F
A=json.loads(Path(sys.argv[1]).read_text()); root=Path(A['_root']); sys.path.insert(0,A['gaussian_repo'])
from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2,getProjectionMatrix
from gaussian_renderer import render
if not torch.cuda.is_available(): raise ValueError('Native CUDA renderer required')
torch.set_num_threads(1); torch.manual_seed(0)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def read(path):
 p=Path(path)
 if p.is_dir():
  fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
  if not fs: raise ValueError('No Gaussian checkpoint')
  p=max(fs,key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
 head=[]; first=None; binary=False
 with p.open('rb') as f:
  for _ in range(1000):
   line=f.readline()
   if not line: raise ValueError('Truncated PLY')
   head.append(line); w=line.decode('ascii').split()
   if w[:1]==['format']: binary=w[1] in ['binary_little_endian','binary_big_endian']
   if w[:1]==['element']:
    if first is None: first=w[1]
    if w[1]!='vertex' and int(w[2]): raise ValueError('Scalar vertex-only PLY required')
   if w[:1]==['property'] and w[1]=='list': raise ValueError('Scalar PLY required')
   if w[:1]==['end_header']: break
  else: raise ValueError('Invalid PLY header')
 if first!='vertex' or not binary: raise ValueError('Binary vertex-first PLY required')
 v=PlyData.read(p)['vertex'].data
 if p.stat().st_size!=sum(map(len,head))+len(v)*v.dtype.itemsize: raise ValueError('Unexpected PLY payload')
 return p,v,head
src,v,head=read(A['model']); srcsha=sha(src); camsha=sha(A['cameras']); source_dir=src.parent.parent.parent; N=len(v)
if srcsha!=A['reviewed_selection']['source_sha256']: raise ValueError('Reviewed repair rows source SHA mismatch')
for k in v.dtype.names:
 if v[k].dtype.kind not in 'fiu' or not np.isfinite(v[k]).all(): raise ValueError('Finite scalar source fields required')
required=['x','y','z','opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]+['f_dc_'+str(i) for i in range(3)]
if any(k not in v.dtype.names for k in required): raise ValueError('Missing Gaussian fields')
rest=sorted([k for k in v.dtype.names if k.startswith('f_rest_')],key=lambda k:int(k.rsplit('_',1)[1])); K=1+len(rest)//3; degree=round(math.sqrt(K)-1)
if degree not in range(4) or K!=(degree+1)**2 or len(rest)!=3*(K-1) or rest!=['f_rest_'+str(i) for i in range(len(rest))]: raise ValueError('SH degree 0..3 required')
z=np.load(A['reviewed_selection']['path'],allow_pickle=False)
if isinstance(z,np.lib.npyio.NpzFile):
 if 'source_sha256' in z and str(z['source_sha256'].item())!=srcsha: raise ValueError('Embedded source SHA mismatch')
 z=z['indices']
ids=np.asarray(z)
if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or ids.min()<0 or ids.max()>=N: raise ValueError('Nonempty integer repair rows required')
ids=np.unique(ids); B=A['conditioning']; S=A['selection']; G=A['identity_gates']; T=A['subtraction_gates']; train=list(A['fit_views']); held=list(A['audit_views']); names=train+held
if len(train)<2 or not held or len(set(names))!=len(names): raise ValueError('Unique disjoint fit/audit views required')
if len(ids)>B['max_repair_rows'] or len(ids)==N: raise ValueError('Repair budget exceeded or whole-scene repair requested')
if S['minimum_views']>len(train): raise ValueError('Insufficient fit views')
if S.get('max_hidden_children',0) and not S.get('hidden_completion_radius'): raise ValueError('Hidden completion needs explicit radius')
if not all(np.isfinite(x) for d in [B,G,T,S] for x in d.values()): raise ValueError('Finite numeric budgets required')
camlist=json.loads(Path(A['cameras']).read_text()); lookup={c['img_name']:c for c in camlist}
if len(lookup)!=len(camlist): raise ValueError('Duplicate cameras')
labels=list(A['instances']); cams={}; camdata={}; masks={}; unions={}; bounds={}; maskhash={}
for label,spec in A['instances'].items():
 b=np.asarray(spec['bounds'],float)
 if b.shape!=(2,3) or not np.isfinite(b).all() or np.any(b[1]<=b[0]): raise ValueError('Invalid measured instance bounds')
 bounds[label]=b; maskhash[label]={key:{n:sha(spec[key][n]) for n in names if n in spec[key]} for key in ['positive_masks','allowed_masks','protected_masks']}
for n in names:
 if n not in lookup: raise ValueError('Missing registered camera '+n)
 c=lookup[n]; R=np.asarray(c['rotation'],float); C=np.asarray(c['position'],float)
 if R.shape!=(3,3) or C.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or abs(np.linalg.det(R)-1)>1e-5 or min(c['width'],c['height'],c['fx'],c['fy'])<=0: raise ValueError('Invalid registered C2W camera')
 r=A.get('resolution',512)/max(c['width'],c['height']); w=max(1,round(c['width']*r)); h=max(1,round(c['height']*r)); fx=2*math.atan(c['width']/(2*c['fx'])); fy=2*math.atan(c['height']/(2*c['fy']))
 view=torch.tensor(getWorld2View2(R,-R.T@C),device='cuda').T; proj=getProjectionMatrix(.01,100,fx,fy); proj[0,2]=2*c.get('cx',c['width']/2)/c['width']-1; proj[1,2]=2*c.get('cy',c['height']/2)/c['height']-1; proj=proj.T.cuda(); cams[n]=MiniCam(w,h,fy,fx,.01,100,view,view@proj); camdata[n]=(R,C,w,h,c)
 masks[n]={}
 for label,spec in A['instances'].items():
  mm={}
  for key in ['positive_masks','allowed_masks','protected_masks']:
   if n not in spec[key]: raise ValueError('All fit/audit masks must be explicit: '+label+' '+n+' '+key)
   im=Image.open(spec[key][n]).convert('L')
   if abs(im.width/im.height-w/h)>.005: raise ValueError('Unregistered mask aspect')
   mm[key]=np.asarray(im.resize((w,h),Image.Resampling.NEAREST))>127
  if (mm['positive_masks']&~mm['allowed_masks']).any(): raise ValueError('Positive evidence exceeds allowed mask')
  mm['positive_masks'] &= ~mm['protected_masks']; masks[n][label]=mm
 pos=np.logical_or.reduce([masks[n][l]['positive_masks'] for l in labels]); allow=np.logical_or.reduce([masks[n][l]['allowed_masks'] for l in labels]); protect=np.logical_or.reduce([masks[n][l]['protected_masks'] for l in labels]); pos &= ~protect
 if not pos.any(): raise ValueError('Empty positive evidence is not absence')
 unions[n]=(pos,allow,protect)
pipe=SimpleNamespace(debug=False,antialiasing=False,compute_cov3D_python=False,convert_SHs_python=False); bg=torch.zeros(3,device='cuda'); attrs=['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']
g=GaussianModel(degree); g.load_ply(str(src)); g.active_sh_degree=degree; orig={k:getattr(g,k).detach() for k in attrs}; index=torch.tensor(ids,device='cuda'); keep=np.ones(N,bool); keep[ids]=False; baseids=np.flatnonzero(keep); base={k:t[torch.tensor(baseids,device='cuda')] for k,t in orig.items()}; selected={k:t[index] for k,t in orig.items()}
class Pack:
 def __init__(self,d): self.d=d; self.active_sh_degree=degree; self.max_sh_degree=degree
 @property
 def get_xyz(self): return self.d['_xyz']
 @property
 def get_features(self): return torch.cat([self.d['_features_dc'],self.d['_features_rest']],1)
 @property
 def get_scaling(self): return torch.exp(self.d['_scaling'])
 @property
 def get_rotation(self): return F.normalize(self.d['_rotation'],dim=1)
 @property
 def get_opacity(self): return torch.sigmoid(self.d['_opacity'])
def scene(d): return Pack({k:torch.cat([base[k],d[k]],0) for k in attrs})
def rgb(p,n): return render(cams[n],p,pipe,bg)['render']
def alpha(p,n): return render(cams[n],p,pipe,bg,override_color=torch.ones_like(p.get_xyz))['render'][:1]
def marker(p,n,indices):
 color=torch.zeros_like(p.get_xyz); color[indices]=1
 return render(cams[n],p,pipe,bg,override_color=color)['render'][:1]
def native_mass(p,n,regions):
 out=[]
 for start in range(0,len(regions),3):
  regs=regions[start:start+3]; col=torch.full_like(p.get_xyz,.5,requires_grad=True); image=render(cams[n],p,pipe,bg,override_color=col)['render']; ww=torch.zeros_like(image)
  for j,m in enumerate(regs): ww[j]=torch.as_tensor(m.copy(),device='cuda',dtype=torch.float32)
  grad=torch.autograd.grad((image*ww).sum(),col)[0].detach().cpu().numpy()
  if not np.isfinite(grad).all() or grad.min() < -1e-5: raise RuntimeError('Invalid native contribution adjoint')
  out.extend([np.maximum(grad[:,j],0) for j in range(len(regs))])
 return np.stack(out,1)
def detail(t): return t-F.avg_pool2d(t[None],3,1,1)[0]
def meanerr(e,m): return (e*m).sum()/torch.clamp(m.sum()*e.shape[0],min=1)
def dilation(m): return F.max_pool2d(torch.as_tensor(m.copy(),device='cuda',dtype=torch.float32)[None,None],5,1,2)[0,0].bool().cpu().numpy()
def erosion(m): return ~dilation(~m)
def rotations(rows):
 q=np.stack([rows['rot_'+str(j)] for j in range(4)],1).astype(float); norm=np.linalg.norm(q,axis=1)
 if (norm<1e-12).any(): raise ValueError('Invalid quaternion')
 w,x,y,z=(q/norm[:,None]).T
 return np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1).reshape(-1,3,3)
def write(rows,label):
 dst=root/label; p=dst/'point_cloud/iteration_1/point_cloud.ply'; p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('wb') as f:
  for line in head: f.write(('element vertex %d\n'%len(rows)).encode() if line.startswith(b'element vertex ') else line)
  f.write(rows.tobytes())
 shutil.copy2(A['cameras'],dst/'cameras.json')
 if (source_dir/'exposure.json').is_file(): shutil.copy2(source_dir/'exposure.json',dst/'exposure.json')
 (dst/'cfg_args').write_text("Namespace(sh_degree=%d,white_background=False,train_test_exp=False,data_device='cuda',source_path='',model_path=%r,images='images',resolution=-1,eval=False)"%(degree,str(dst)))
 return p
# Audit RGB/alpha is deliberately not rendered until the training checkpoint is frozen.
targets={}; parent_mass=[]
for n in train:
 with torch.no_grad(): targets[n]={'full':rgb(Pack(orig),n),'iso':rgb(Pack(selected),n),'alpha':alpha(Pack(selected),n),'scene_alpha':alpha(Pack(orig),n)}
 pos,allow,protect=unions[n]; parent_mass.append(native_mass(Pack(orig),n,[pos,protect,~allow])[ids])
parent_mass=np.stack(parent_mass); mass_seen=(parent_mass[:,:,0]>=B['minimum_native_mass']).sum(0)
s=v[ids]; points=np.stack([s[k] for k in ['x','y','z']],1).astype(float); scales=np.exp(np.stack([s['scale_'+str(j)] for j in range(3)],1).astype(float)); rot=rotations(s)
if not np.isfinite(scales).all() or (scales<=0).any(): raise ValueError('Invalid covariance scales')
children=[]; parents=[]; split_flags=[]; cap_rows=[]; unseen_rows=[]; moment_error=0.; spacing_actual=0.
for i in range(len(ids)):
 compact=np.minimum(scales[i],B['max_child_scale']); axes=scales[i]>B['max_child_scale']; offsetstd=np.sqrt(np.maximum(0,scales[i]**2-compact**2)); counts=[]
 for j in range(3):
  if not axes[j]: counts.append(1); continue
  # Test the explicit cap before allocating any sampling array.
  ratio=2*B['support_sigma']*offsetstd[j]/compact[j]/B['spacing_fraction']
  countj=B['max_children_per_row']+1 if not np.isfinite(ratio) or ratio>B['max_children_per_row'] else int(math.ceil(ratio))+1
  countj+=int(countj%2==0); counts.append(countj)
 count=math.prod(counts); do_split=count>1 and mass_seen[i]>0
 if count>B['max_children_per_row']: do_split=False; cap_rows.append(int(ids[i]))
 if mass_seen[i]==0: unseen_rows.append(int(ids[i]))
 if not do_split:
  children.append(s[i:i+1].copy()); parents.append(i); split_flags.append(False); continue
 if len(parents)+count>B['max_total_children']: raise ValueError('Child budget exceeded; no silent truncation')
 grids=[]; gridweights=[]
 for j,countj in enumerate(counts):
  if countj==1: grids.append(np.zeros(1)); gridweights.append(np.ones(1)); continue
  xx=np.linspace(-B['support_sigma'],B['support_sigma'],countj); edges=np.r_[-B['support_sigma'],(xx[1:]+xx[:-1])/2,B['support_sigma']]; cdf=np.array([.5*(1+math.erf(t/math.sqrt(2))) for t in edges]); ww=np.diff(cdf); ww/=ww.sum(); xx/=math.sqrt(float((xx*xx*ww).sum())); grids.append(xx*offsetstd[j]); gridweights.append(ww); spacing_actual=max(spacing_actual,float(np.diff(grids[-1]).max()/compact[j]))
 indices=np.array(list(itertools.product(*[range(k) for k in counts]))); offsets=np.stack([grids[j][indices[:,j]] for j in range(3)],1); ww=np.prod(np.stack([gridweights[j][indices[:,j]] for j in range(3)],1),1); q=points[i]+offsets@rot[i].T; vals=np.repeat(s[i:i+1],len(q)); ratios=[]
 weighted_mean=(offsets*ww[:,None]).sum(0); cov=(offsets*ww[:,None]).T@offsets+np.diag(compact**2); err=max(float(np.max(abs(weighted_mean)/np.maximum(scales[i],1e-30))),float(np.max(abs(cov-np.diag(scales[i]**2))/np.maximum(np.outer(scales[i],scales[i]),1e-30)))); moment_error=max(moment_error,err)
 if err>1e-9: raise RuntimeError('Analytic parent covariance approximation failed')
 C=(rot[i]*scales[i][None,:])@(rot[i]*scales[i][None,:]).T; Cc=(rot[i]*compact[None,:])@(rot[i]*compact[None,:]).T
 for n in train:
  R,center,w,h,c=camdata[n]; p=(points[i]-center)@R
  if p[2]<=.01: continue
  J=np.array([[c['fx']/p[2],0,-c['fx']*p[0]/p[2]**2],[0,c['fy']/p[2],-c['fy']*p[1]/p[2]**2]])@R.T
  ratios.append(math.sqrt(max(np.linalg.det(J@C@J.T),1e-30)/max(np.linalg.det(J@Cc@J.T),1e-30)))
 ratio=float(np.median(ratios)) if ratios else 1.; tau=np.logaddexp(0.,float(s['opacity'][i])); al=np.clip(-np.expm1(-tau*ww*ratio),1e-7,1-1e-7); vals['opacity']=np.log(al/(1-al))
 for j,key in enumerate(['x','y','z']): vals[key]=q[:,j]
 for j in range(3): vals['scale_'+str(j)]=math.log(compact[j])
 children.append(vals); parents.extend([i]*len(q)); split_flags.extend([True]*len(q))
child=np.concatenate(children); parents=np.asarray(parents,int); split_flags=np.asarray(split_flags,bool); M=len(child)
if M>B['max_total_children']: raise ValueError('Child budget exceeded')
initfile=write(child,'initial_isolated'); cg=GaussianModel(degree); cg.load_ply(str(initfile)); local={k:getattr(cg,k).detach().clone() for k in attrs}; initial={k:t.clone() for k,t in local.items()}; initial_child=child.copy(); trainable=torch.tensor(split_flags,device='cuda'); learning=A.get('learning_rates',{})
for k in ['_features_dc','_features_rest','_opacity']: local[k].requires_grad_(True)
opt=torch.optim.Adam([{'params':[local['_features_dc']],'lr':learning.get('dc',.002)},{'params':[local['_features_rest']],'lr':learning.get('sh',.0001)},{'params':[local['_opacity']],'lr':learning.get('opacity',.02)}],eps=1e-8)
def objective(n):
 t=targets[n]; ci=rgb(Pack(local),n); cf=rgb(scene(local),n); ca=alpha(Pack(local),n); fa=alpha(scene(local),n); pos,allow,protect=unions[n]; support=(t['alpha'][0]>G['support_alpha']).detach(); regions=[support,torch.as_tensor(pos.copy(),device='cuda'),torch.as_tensor(protect.copy(),device='cuda')&support,~torch.as_tensor(allow.copy(),device='cuda')&support]; loss=ci.sum()*0
 for m in regions:
  if not m.any(): continue
  mm=m[None].float(); loss=loss+meanerr((ci-t['iso']).abs(),mm)+meanerr((cf-t['full']).abs(),mm)+meanerr((ca-t['alpha']).abs(),mm)+meanerr((fa-t['scene_alpha']).abs(),mm)+.25*meanerr((detail(ci)-detail(t['iso'])).abs(),mm)
 prior=sum((local[k]-initial[k]).square().mean() for k in ['_features_dc','_opacity'])
 if K>1: prior=prior+(local['_features_rest']-initial['_features_rest']).square().mean()
 return loss+A.get('prior_weight',.001)*prior
history=[]; best=None; bestscore=float('inf'); steps=A.get('steps',300)
for step in range(steps+1):
 if step%max(1,steps//10)==0 or step==steps:
  with torch.no_grad(): score=float(torch.stack([objective(n) for n in train]).mean())
  if not math.isfinite(score): raise RuntimeError('Nonfinite source fit')
  history.append({'step':step,'fit_objective':score})
  if score<bestscore: bestscore=score; best={k:t.detach().clone() for k,t in local.items()}
 if step==steps: break
 opt.zero_grad(set_to_none=True); loss=objective(train[step%len(train)]); loss.backward()
 for k in ['_features_dc','_features_rest','_opacity']:
  if local[k].grad is not None: local[k].grad[~trainable]=0
 opt.step()
 with torch.no_grad():
  local['_opacity'].clamp_(-16,12)
  for k in ['_features_dc','_features_rest','_opacity']: local[k][~trainable]=initial[k][~trainable]
local=best
for j in range(3): child['f_dc_'+str(j)]=local['_features_dc'][:,0,j].cpu().numpy()
child['opacity']=local['_opacity'][:,0].cpu().numpy()
if K>1:
 flat=local['_features_rest'].cpu().numpy().transpose(0,2,1).reshape(M,-1)
 for j,key in enumerate(rest): child[key]=flat[:,j]
child[~split_flags]=initial_child[~split_flags]
fitply=write(np.concatenate([v[keep],child]),'localized_model'); fit_model=fitply.parent.parent.parent
fg=GaussianModel(degree); fg.load_ply(str(fitply)); fitted={k:getattr(fg,k).detach() for k in attrs}; li=torch.arange(len(baseids),len(baseids)+M,device='cuda'); local={k:t[li] for k,t in fitted.items()}; identity={}; images=[]; failures=[]
def avg(x,m): return float(x[:,m].mean()) if m.any() else 0.
def peak(x,m): return float(x[:,m].max()) if m.any() else 0.
def montage(n,tensors,label):
 pos,allow,protect=unions[n]; yy,xx=np.where(allow); h,w=allow.shape; box=(max(0,int(xx.min())-10),max(0,int(yy.min())-10),min(w,int(xx.max())+11),min(h,int(yy.max())+11)) if len(xx) else (0,0,w,h); panels=[]
 for name,t in tensors:
  ar=np.uint8(np.clip(t.detach().cpu().numpy().transpose(1,2,0),0,1)*255+.5); im=Image.fromarray(ar).crop(box); panel=Image.new('RGB',(im.width,im.height+20),'white'); panel.paste(im,(0,20)); ImageDraw.Draw(panel).text((2,2),name,fill='black'); panels.append(panel)
 out=Image.new('RGB',(sum(x.width for x in panels),panels[0].height),'white'); x=0
 for p in panels: out.paste(p,(x,0)); x+=p.width
 path=root/(label+'_%03d.png'%names.index(n)); out.save(path); return str(path)
for n in names:
 if n in held:
  with torch.no_grad(): targets[n]={'full':rgb(Pack(orig),n),'iso':rgb(Pack(selected),n),'alpha':alpha(Pack(selected),n),'scene_alpha':alpha(Pack(orig),n)}
 t=targets[n]
 with torch.no_grad(): cf=rgb(Pack(fitted),n); ci=rgb(Pack(local),n); ca=alpha(Pack(local),n); fa=alpha(Pack(fitted),n)
 fd=(cf-t['full']).abs().cpu().numpy(); ii=(ci-t['iso']).abs().cpu().numpy(); aa=(ca-t['alpha']).abs().cpu().numpy(); ad=(fa-t['scene_alpha']).abs().cpu().numpy(); dd=(detail(ci)-detail(t['iso'])).abs().cpu().numpy(); pos,allow,protect=unions[n]; support=(t['alpha'][0].cpu().numpy()>G['support_alpha'])|pos; band=dilation(allow)&~erosion(allow); joint=np.maximum(fd,ad)
 r={'split':'audit' if n in held else 'fit','full_rgb_mae':avg(fd,support),'isolated_rgb_mae':avg(ii,support),'rgb_max':max(float(fd.max()),float(ii.max())),'alpha_mae':max(avg(aa,support),avg(ad,support)),'alpha_max':max(float(aa.max()),float(ad.max())),'detail_mae':avg(dd,support),'boundary_mae':avg(fd,band),'outside_max':peak(joint,~allow),'protected_max':peak(joint,protect)}
 r['passed']=max(r['full_rgb_mae'],r['isolated_rgb_mae'])<=G['rgb_mae'] and all(r[k]<=G[k] for k in ['rgb_max','alpha_mae','alpha_max','detail_mae','boundary_mae','outside_max','protected_max'])
 if not r['passed']: failures.append(n+': source identity failed')
 r['image']=montage(n,[('source',t['full']),('localized',cf),('source isolated',t['iso']),('localized isolated',ci)],'identity'); images.append(r['image']); identity[n]=r
source_passed=not failures; mapping=root/'mapping.npz'; np.savez_compressed(mapping,source_sha256=np.array(srcsha),source_count=np.array(N),reviewed_source_indices=ids,untouched_source_indices=baseids,localized_parent_source_indices=ids[parents],localized_output_indices=np.arange(len(baseids),len(baseids)+M),split_child=split_flags,parent_native_fit_contribution=parent_mass,fit_views=np.asarray(train),audit_views=np.asarray(held))
_,check,_=read(fitply); exact=check[:len(baseids)].tobytes()==v[keep].tobytes(); camera_exact=sha(fit_model/'cameras.json')==camsha
if not exact or not camera_exact: raise RuntimeError('Untouched source/camera bytes changed')
report={'source_sha256':srcsha,'camera_sha256':camsha,'mask_sha256':maskhash,'conditioning':B,'selection_budgets':S,'identity_gates':G,'subtraction_gates':T,'source_rows':N,'reviewed_repair_rows':len(ids),'localized_rows':M,'split_parent_rows':int(len(np.unique(parents[split_flags]))),'underresolved_retained_source_rows':cap_rows,'unseen_retained_source_rows':unseen_rows,'quadrature_moment_max_relative_error':moment_error,'measured_max_center_spacing_over_child_scale':spacing_actual,'history':history,'identity':identity,'source_identity_passed':source_passed,'audit_used_for_fit_selection_or_subtraction_classification':False,'untouched_source_records_byte_exact':exact,'camera_bytes_exact':camera_exact,'failure_reasons':failures,'accepted':False,'semantic_absence_certified':False,'review_required':True,'limitations':['Finite source cameras and Gaussian quadrature do not certify unseen fidelity.','Per-instance masks and measured bounds are caller-reviewed authorizations, not semantic identity inferred by attribution.','Source-only fitting cannot invent backing geometry or remove baked appearance from unreviewed retained rows.','High-opacity mixtures, perspective depth reordering and child budgets may prevent source identity; rollback is intentional.','Moment matching describes normalized spatial mixture initialization, not exact native alpha compositing; native fidelity gates are mandatory.','Reviewed-mass removal coverage is not object absence; unreviewed or occluded remnants may remain.','Audit masks never select children or tune checkpoints. A failed held-out check rolls back without retry.']}
result={'accepted':False,'edited':False,'model':A['model'],'point_cloud':str(src),'localized_candidate_model':str(fit_model),'source_identity_passed':source_passed,'mapping':str(mapping),'images':images,'review_required':True}
def finish():
 rp=root/'report.json'; rp.write_text(json.dumps(report,indent=2,allow_nan=False)); result['report']=str(rp); result['failure_reasons']=failures; result['identity']=identity; result['summary']={k:report[k] for k in ['source_rows','reviewed_repair_rows','localized_rows','split_parent_rows','source_identity_passed','accepted','semantic_absence_certified']}; (root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if not source_passed:
 report['subtraction_attempted']=False; finish(); sys.exit(0)
# Actual covariance volume evidence, with no interpretation of composited depth.
q=np.stack([child[k] for k in ['x','y','z']],1).astype(float); sc=np.exp(np.stack([child['scale_'+str(j)] for j in range(3)],1).astype(float)); rr=rotations(child); qo=S.get('geometry_quadrature_order',5); vn,vw=np.polynomial.hermite.hermgauss(qo); vn*=math.sqrt(2); vw/=math.sqrt(math.pi); samples=np.array(list(itertools.product(range(qo),repeat=3))); unit=vn[samples]; sw=np.prod(vw[samples],1); assigned=np.full(M,-1,np.int32); geom_candidates=[]; masses=[]; hidden_total=0; selection_stats={}; diagnostics={}
for n in train:
 pos,allow,protect=unions[n]; regs=[masks[n][l]['positive_masks'] for l in labels]+[protect,~allow]; masses.append(native_mass(Pack(fitted),n,regs)[len(baseids):])
masses=np.stack(masses); protected=masses[:,:,-2].max(0); outside=masses[:,:,-1].max(0)
for label_index,label in enumerate(labels):
 hits=np.zeros(M,int); allowed_ok=np.ones(M,bool); protect_ok=np.ones(M,bool); b=bounds[label]; bound_fraction=np.zeros(M)
 for start in range(0,M,1024):
  sl=slice(start,min(M,start+1024)); offsets=np.einsum('nij,nsj->nsi',rr[sl],sc[sl,None,:]*unit[None]); pts=q[sl,None,:]+offsets; inbounds=((pts>=b[0])&(pts<=b[1])).all(2); bound_fraction[sl]=(inbounds*sw).sum(1)
  for n in train:
   R,center,w,h,c=camdata[n]; p=(pts-center)@R; z=p[:,:,2]; uv=p[:,:,:2]/np.maximum(z[:,:,None],1e-12)*[c['fx']*w/c['width'],c['fy']*h/c['height']]+[c.get('cx',c['width']/2)*w/c['width'],c.get('cy',c['height']/2)*h/c['height']]; ij=np.rint(np.clip(np.nan_to_num(uv),-1e9,1e9)).astype(np.int64); on=(z>.01)&(ij[:,:,0]>=0)&(ij[:,:,0]<w)&(ij[:,:,1]>=0)&(ij[:,:,1]<h); x=np.clip(ij[:,:,0],0,w-1); y=np.clip(ij[:,:,1],0,h-1); mm=masks[n][label]; pf=(on&mm['positive_masks'][y,x])*sw; af=(on&mm['allowed_masks'][y,x])*sw; pp=(on&unions[n][2][y,x])*sw; hits[sl]+=(pf.sum(1)>=S['positive_fraction']); allowed_ok[sl]&=(af.sum(1)>=S['allowed_fraction']); protect_ok[sl]&=(pp.sum(1)<=S['max_protected_fraction'])
 bound_ok=bound_fraction>=S['bounds_fraction']; geom=(hits>=S['minimum_views'])&allowed_ok&protect_ok&bound_ok; pm=masses[:,:,label_index]; seen=(pm>=S['minimum_native_mass']).sum(0); native_protected_ok=protected<=S['max_native_protected_mass']; native_outside_ok=(outside<=S['max_native_outside_mass'])&((masses[:,:,-1]/np.maximum(pm+masses[:,:,-1],1e-12)).max(0)<=S['max_native_outside_fraction']); nat=(seen>=S['minimum_views'])&native_protected_ok&native_outside_ok; accepted=geom&nat; hidden=geom&(pm.max(0)<S['minimum_native_mass'])&native_protected_ok&(outside<=S['max_native_outside_mass']); confirmed=np.flatnonzero(accepted); hiddenids=np.flatnonzero(hidden); maxhidden=S.get('max_hidden_children',0); completed=0
 if maxhidden and len(confirmed):
  nearby=[]
  for st in range(0,len(hiddenids),128):
   hh=hiddenids[st:st+128]; distance=np.full(len(hh),np.inf)
   for tt in range(0,len(confirmed),2048): distance=np.minimum(distance,np.sqrt(((q[hh,None]-q[confirmed[tt:tt+2048]][None])**2).sum(2)).min(1))
   nearby.extend(hh[distance<=S['hidden_completion_radius']].tolist())
  if hidden_total+len(nearby)<=maxhidden: accepted[np.asarray(nearby,int)]=True; hidden_total+=len(nearby); completed=len(nearby)
  else: report.setdefault('hidden_completion_rejected',[]).append(label+': explicit hidden budget exceeded; retained all hidden candidates')
 assigned[(assigned<0)&accepted]=label_index; geom_candidates.append(geom); diagnostics[label]={'positive_view_hits':hits,'allowed_ok':allowed_ok,'protected_geometry_ok':protect_ok,'bounds_fraction':bound_fraction,'native_view_hits':seen,'native_protected_ok':native_protected_ok,'native_outside_ok':native_outside_ok}; selection_stats[label]={'positive_agreement_rows':int((hits>=S['minimum_views']).sum()),'allowed_crossing_rows':int((~allowed_ok).sum()),'protected_geometry_crossing_rows':int((~protect_ok).sum()),'bounds_crossing_rows':int((~bound_ok).sum()),'geometry_eligible_rows':int(geom.sum()),'native_protected_veto_rows':int((~native_protected_ok).sum()),'native_outside_veto_rows':int((~native_outside_ok).sum()),'native_visible_eligible_rows':int(nat.sum()),'hidden_eligible_rows':int(hidden.sum()),'hidden_completed_rows':completed,'selected_rows':int(accepted.sum())}
remove=assigned>=0; diagarrays={str(i)+'_'+key:val for i,label in enumerate(labels) for key,val in diagnostics[label].items()}; selectionfile=root/'child_selection.npz'; np.savez_compressed(selectionfile,remove=remove,instance=assigned,geometry_candidates=np.stack(geom_candidates),native_fit_contribution=masses,labels=np.asarray(labels),localized_model_sha256=np.array(sha(fitply)),**diagarrays)
report.update(subtraction_attempted=True,removed_localized_rows=int(remove.sum()),hidden_completed_children=hidden_total,uncertain_retained_localized_rows=int((np.logical_or.reduce(geom_candidates)&~remove).sum()),instance_selection=selection_stats); result['selection']=str(selectionfile); result['instance_selection']=selection_stats
if not remove.any():
 failures.append('No localized children satisfy independent covariance and native authorization'); finish(); sys.exit(0)
finalrows=np.concatenate([v[keep],child[~remove]]); outply=write(finalrows,'subtracted_model'); outmodel=outply.parent.parent.parent; og=GaussianModel(degree); og.load_ply(str(outply)); final={k:getattr(og,k).detach() for k in attrs}; removed=torch.tensor(np.flatnonzero(remove)+len(baseids),device='cuda'); remaining_local=torch.arange(len(baseids),len(finalrows),device='cuda'); subtraction={}; residuals=[]
for n in names:
 pos,allow,protect=unions[n]; t=targets[n]
 with torch.no_grad():
  after=rgb(Pack(final),n); aa=alpha(Pack(final),n); fittedfull=rgb(Pack(fitted),n); fittedalpha=alpha(Pack(fitted),n); removed_contribution=marker(Pack(fitted),n,removed)[0].cpu().numpy(); reviewed_contribution=marker(Pack(fitted),n,li)[0].cpu().numpy(); remaining=marker(Pack(final),n,remaining_local)[0].cpu().numpy()
 delta=np.maximum((after-t['full']).abs().cpu().numpy(),(aa-t['scene_alpha']).abs().cpu().numpy()); splitdelta=np.maximum((after-fittedfull).abs().cpu().numpy(),(aa-fittedalpha).abs().cpu().numpy()); fractions={}
 for label in labels:
  mm=masks[n][label]['positive_masks']&~protect; denom=float(reviewed_contribution[mm].sum()); fractions[label]=float(removed_contribution[mm].sum()/denom) if denom>1e-12 else None
 alpha_loss=np.maximum(t['scene_alpha'][0].cpu().numpy()-aa[0].cpu().numpy(),0); r={'split':'audit' if n in held else 'fit','outside_max':peak(delta,~allow),'protected_max':peak(delta,protect),'subtraction_only_outside_max':peak(splitdelta,~allow),'subtraction_only_protected_max':peak(splitdelta,protect),'reviewed_mass_removed_fraction':fractions,'remaining_reviewed_visible_alpha_peak':float(remaining[pos].max()) if pos.any() else 0.,'allowed_alpha_loss_max':float(alpha_loss[allow].max()) if allow.any() else 0.}
 r['passed']=r['outside_max']<=T['outside_max'] and r['protected_max']<=T['protected_max'] and r['allowed_alpha_loss_max']<=T['max_allowed_alpha_loss'] and all(x is not None and x>=T['minimum_reviewed_mass_fraction'] for x in fractions.values())
 if not r['passed']: failures.append(n+': subtraction preservation/coverage failed')
 r['image']=montage(n,[('source',t['full']),('localized',fittedfull),('subtraction',after)],'subtraction'); images.append(r['image']); subtraction[n]=r; np.savez_compressed(root/('contribution_%03d.npz'%names.index(n)),removed=removed_contribution,reviewed=reviewed_contribution,remaining_reviewed=remaining,alpha_loss=alpha_loss)
 mass=native_mass(Pack(final),n,[pos,protect,~allow]); path=root/('residual_rows_%03d.npy'%names.index(n)); np.save(path,mass); order=np.argsort(-mass[:,0],kind='stable'); residuals.append({'view':n,'current_candidate_sha256':sha(outply),'all_row_evidence':str(path),'total_positive_region_visible_mass':float(mass[:,0].sum()),'unreviewed_retained_visible_mass':float(mass[:len(baseids),0].sum()),'top_current_rows':order[:20].tolist(),'removal_authorized':False})
_,outv,_=read(outply)
if outv[:len(baseids)].tobytes()!=v[keep].tobytes() or sha(outmodel/'cameras.json')!=camsha: raise RuntimeError('Output untouched bytes changed')
provenance=root/'provenance.npz'; np.savez_compressed(provenance,source_sha256=np.array(srcsha),localized_sha256=np.array(sha(fitply)),output_sha256=np.array(sha(outply)),untouched_source_indices=baseids,retained_localized_parent_source_indices=ids[parents[~remove]],removed_localized_parent_source_indices=ids[parents[remove]],removed_localized_indices=np.flatnonzero(remove),retained_localized_indices=np.flatnonzero(~remove),camera_sha256=np.array(camsha))
accepted=not failures; report.update(accepted=accepted,subtraction=subtraction,residual_attribution=residuals,output_sha256=sha(outply),candidate_model=str(outmodel)); result.update(accepted=accepted,edited=accepted,model=str(outmodel) if accepted else A['model'],point_cloud=str(outply) if accepted else str(src),candidate_model=str(outmodel),provenance=str(provenance),subtraction=subtraction,images=images); finish()
'''
def run(arguments,ctx):
 a=dict(arguments); root=Path(ctx.path('split_subtract')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); cfg=root/'request.json'; cfg.write_text(json.dumps(a)); worker=root/'worker.py'; worker.write_text(WORKER); env=os.environ.copy(); env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 if 'gpu' in a: env['CUDA_VISIBLE_DEVICES']=str(a['gpu'])
 log=root/'worker.log'
 with log.open('w') as f: p=subprocess.run([ctx.resources['gaussian_python'],str(worker),str(cfg)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=a.get('timeout_seconds',1800))
 if p.returncode: raise RuntimeError('Source-faithful split/subtract failed: '+str(log)+'\n'+log.read_text()[-6000:])
 return json.loads((root/'result.json').read_text())
