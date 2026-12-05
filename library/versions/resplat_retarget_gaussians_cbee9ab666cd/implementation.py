import os, json, subprocess
from pathlib import Path
WORKER=r'''
import os,sys,json,math,hashlib,shutil,itertools
from pathlib import Path
from types import SimpleNamespace
A=json.loads(Path(sys.argv[1]).read_text()); root=Path(A['_root'])
for p in A.get('dependency_paths',[]):
 if not Path(p).is_dir(): raise ValueError('Dependency path is not a directory: '+p)
 sys.path.append(p)
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import ndtr,ndtri
from scipy.ndimage import binary_erosion,binary_dilation
from PIL import Image,ImageDraw
from plyfile import PlyData
import torch
from torch.nn import functional as F
sys.path.insert(0,A['gaussian_repo'])
from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2,getProjectionMatrix
from gaussian_renderer import render
from utils.sh_utils import eval_sh
if not torch.cuda.is_available(): raise ValueError('Native CUDA renderer required')
torch.set_num_threads(1); torch.manual_seed(0)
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
 p=locate(p); head=[]; first=None; binary=False
 with open(p,'rb') as f:
  for _ in range(1000):
   line=f.readline()
   if not line: raise ValueError('Incomplete PLY')
   head.append(line); t=line.decode('ascii').split()
   if t[:1]==['format']: binary=t[1] in ['binary_little_endian','binary_big_endian']
   if t[:1]==['element']:
    if first is None: first=t[1]
    if t[1]!='vertex' and int(t[2]): raise ValueError('Scalar vertex-only PLY required')
   if t[:1]==['property'] and t[1]=='list': raise ValueError('Scalar PLY required')
   if t[:1]==['end_header']: break
  else: raise ValueError('Invalid PLY header')
 if first!='vertex' or not binary: raise ValueError('Binary vertex-first PLY required')
 v=PlyData.read(p)['vertex'].data
 if any(v.dtype[k].kind=='O' for k in v.dtype.names): raise ValueError('Scalar PLY required')
 if p.stat().st_size!=sum(map(len,head))+len(v)*v.dtype.itemsize: raise ValueError('Unexpected PLY payload')
 return p,v,head
src,v,head=read(A['model']); srcsha=sha(src); camsha=sha(A['cameras']); source_dir=src.parent.parent.parent
if srcsha!=A['reviewed_selection']['source_sha256']: raise ValueError('Reviewed selection source SHA mismatch')
for k in v.dtype.names:
 if v[k].dtype.kind=='f' and not np.isfinite(v[k]).all(): raise ValueError('Nonfinite source field '+k)
required=['x','y','z','opacity']+['f_dc_'+str(i) for i in range(3)]+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
if any(k not in v.dtype.names for k in required): raise ValueError('Missing native Gaussian fields')
rest=sorted([k for k in v.dtype.names if k.startswith('f_rest_')],key=lambda k:int(k.rsplit('_',1)[1])); K=1+len(rest)//3; degree=round(math.sqrt(K)-1)
if degree not in range(4) or K!=(degree+1)**2 or len(rest)!=3*(K-1) or rest!=['f_rest_'+str(i) for i in range(len(rest))]: raise ValueError('Native SH degree 0..3 required')
z=np.load(A['reviewed_selection']['path'],allow_pickle=False); ids=np.asarray(z['indices'] if isinstance(z,np.lib.npyio.NpzFile) else z)
if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)==0 or (ids<0).any() or (ids>=len(v)).any(): raise ValueError('Selection must be nonempty valid integer source rows')
ids=np.unique(ids); keep=np.ones(len(v),bool); keep[ids]=False; outside_ids=np.flatnonzero(keep)
train=list(A['fit_views']); held=list(A['audit_views']); names=train+held
if len(train)<2 or not held or len(set(names))!=len(names): raise ValueError('Unique disjoint fit and audit cameras required')
B=A['conditioning']; gates=A['gates']; resolution=A.get('resolution',512)
if not 0<B['min_scale']<=B['max_normal_scale']<=B['max_tangent_scale'] or B['minimum_fit_views']>len(train): raise ValueError('Invalid conditioning bounds')
lookup={c['img_name']:c for c in json.loads(Path(A['cameras']).read_text())}; cams={}; masks={}; protections={}; camdata={}
for n in names:
 if n not in lookup or n not in A['positive_masks'] or n not in A['protected_masks']: raise ValueError('Missing registered camera, positive mask or protection mask: '+n)
 c=lookup[n]; R=np.asarray(c['rotation'],float); C=np.asarray(c['position'],float)
 if R.shape!=(3,3) or C.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or abs(np.linalg.det(R)-1)>1e-5: raise ValueError('Proper finite C2W cameras required')
 if min(c['width'],c['height'],c['fx'],c['fy'])<=0: raise ValueError('Positive intrinsics required')
 ratio=resolution/max(c['width'],c['height']); w=max(1,round(c['width']*ratio)); h=max(1,round(c['height']*ratio)); fx=2*math.atan(c['width']/(2*c['fx'])); fy=2*math.atan(c['height']/(2*c['fy']))
 view=torch.tensor(getWorld2View2(R,-R.T@C),device='cuda').T; proj=getProjectionMatrix(.01,100,fx,fy); proj[0,2]=2*c.get('cx',c['width']/2)/c['width']-1; proj[1,2]=2*c.get('cy',c['height']/2)/c['height']-1; proj=proj.T.cuda()
 cams[n]=MiniCam(w,h,fy,fx,.01,100,view,view@proj); camdata[n]=(R,C,w,h,c)
 def mask(p):
  im=Image.open(p).convert('L')
  if abs(im.width/im.height-w/h)>.015: raise ValueError('Mask camera aspect mismatch')
  return np.asarray(im.resize((w,h),Image.Resampling.NEAREST))>127
 protections[n]=mask(A['protected_masks'][n]); masks[n]=mask(A['positive_masks'][n])&~protections[n]
 if masks[n].sum()<4: raise ValueError('Empty positive mask after protection: '+n)
pipe=SimpleNamespace(debug=False,antialiasing=False,compute_cov3D_python=False,convert_SHs_python=False); bg=torch.zeros(3,device='cuda')
g=GaussianModel(degree); g.load_ply(str(src)); g.active_sh_degree=degree
attrs=['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']; orig={k:getattr(g,k).detach() for k in attrs}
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
index=torch.tensor(ids,device='cuda'); base={k:t[torch.tensor(outside_ids,device='cuda')] for k,t in orig.items()}; selected={k:t[index] for k,t in orig.items()}
def scene(local): return Pack({k:torch.cat([base[k],local[k]],0) for k in attrs})
def rgb(pack,n): return render(cams[n],pack,pipe,bg)['render']
def alpha(pack,n): return render(cams[n],pack,pipe,bg,override_color=torch.ones_like(pack.get_xyz))['render'][:1]
def saveimage(t,p):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); x=t.detach().cpu().numpy()
 if x.shape[0]==1: x=np.repeat(x,3,axis=0)
 Image.fromarray(np.uint8(np.clip(x.transpose(1,2,0),0,1)*255+.5)).save(p); return str(p)
# Original observations only: audit observations never enter construction, fit or checkpoint selection.
targets={}; visible=np.zeros(len(ids)); protected_mass=np.zeros(len(ids)); outside_mass=np.zeros(len(ids)); seen=np.zeros(len(ids),int)
for j,n in enumerate(names):
 with torch.no_grad():
  full=rgb(Pack(orig),n).detach(); iso=rgb(Pack(selected),n).detach(); al=alpha(Pack(selected),n).detach(); marker=torch.zeros_like(orig['_xyz']); marker[index]=1; sceneal=render(cams[n],Pack(orig),pipe,bg,override_color=marker)['render'][:1].detach()
 targets[n]={'full':full,'iso':iso,'alpha':al,'visible_alpha':sceneal}
 for label,t in targets[n].items(): saveimage(t,root/'observations'/('%03d_%s.png'%(j,label)))
 if n in train:
  marker=torch.zeros_like(orig['_xyz'],requires_grad=True); out=render(cams[n],Pack(orig),pipe,bg,override_color=marker)['render'][0]; mm=torch.tensor(masks[n],device='cuda'); pp=torch.tensor(protections[n],device='cuda')
  for label,m in [('visible',mm),('protected',pp),('outside',~mm&~pp)]:
   grad=torch.autograd.grad(out,marker,grad_outputs=m.float(),retain_graph=True)[0][index,0].detach().cpu().numpy()
   if label=='visible': visible+=grad; seen+=grad>B.get('min_visible_pixel_mass',1e-5)
   elif label=='protected': protected_mass+=grad
   else: outside_mass+=grad
  del marker,out
s=v[ids]; points=np.stack([s[k] for k in ['x','y','z']],1).astype(float); scales=np.exp(np.stack([s['scale_'+str(i)] for i in range(3)],1).astype(float)); quats=np.stack([s['rot_'+str(i)] for i in range(4)],1).astype(float)
if not np.isfinite(scales).all() or (scales<=0).any() or (np.linalg.norm(quats,axis=1)<1e-12).any(): raise ValueError('Invalid covariance')
rot=Rotation.from_quat(quats[:,[1,2,3,0]]).as_matrix(); tree=cKDTree(points); nk=min(B.get('neighborhood_k',16),len(points)); dist,nn=tree.query(points,k=nk)
if nk==1: dist=dist[:,None]; nn=nn[:,None]
radius=B['neighborhood_radius']; normals=rot[np.arange(len(s)),:,scales.argmin(1)]; coherent=np.zeros(len(s)); frames=np.empty_like(rot)
for i in range(len(s)):
 neighbors=nn[i][dist[i]<=radius]; dd=dist[i][dist[i]<=radius]
 if len(neighbors)>=4:
  w=np.exp(-.5*(dd/radius)**2); delta=points[neighbors]-points[i]; ev,U=np.linalg.eigh((delta*w[:,None]).T@delta/max(w.sum(),1e-12)); coherent[i]=max(0,1-ev[0]/max(ev[1],1e-20)); order=np.argsort(scales[i]); anis=1-(scales[i,order[0]]/scales[i,order[1]])**2
  if anis<B.get('normal_coherence_min',.2) and coherent[i]>=B.get('normal_coherence_min',.2): normals[i]=U[:,0]
 n=normals[i]/np.linalg.norm(normals[i]); u=rot[i,:,np.argmax(scales[i])]; u=u-n*(u@n)
 if np.linalg.norm(u)<1e-8: u=np.eye(3)[np.argmin(abs(n))]; u=u-n*(u@n)
 u/=np.linalg.norm(u); vv=np.cross(n,u); frames[i]=np.stack([u,vv,n],1)
newrows=[]; parents=[]; conf=[]; dropped=0; underresolved=0; maxscale=B['max_tangent_scale']; minscale=B['min_scale']; normalmax=B['max_normal_scale']; sigma=B['support_sigma']
def votes(q):
 hit=np.zeros(len(q),int); veto=np.zeros(len(q),bool)
 for n in train:
  R,C,w,h,c=camdata[n]; p=(q-C)@R; z=p[:,2]; uv=p[:,:2]/np.maximum(z[:,None],1e-12)*[c['fx']*w/c['width'],c['fy']*h/c['height']]+[c.get('cx',c['width']/2)*w/c['width'],c.get('cy',c['height']/2)*h/c['height']]; ij=np.rint(np.nan_to_num(uv,nan=-1,posinf=-1,neginf=-1)).astype(np.int64)
  on=(z>.01)&(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h); xx=np.clip(ij[:,0],0,w-1); yy=np.clip(ij[:,1],0,h-1); hit+=on&masks[n][yy,xx]; veto|=on&protections[n][yy,xx]
 return hit,veto
for i in range(len(s)):
 if seen[i]<B['minimum_fit_views']: dropped+=1; continue
 frame=frames[i]; C=(rot[i]*scales[i][None,:])@(rot[i]*scales[i][None,:]).T; std=np.sqrt(np.maximum(np.diag(frame.T@C@frame),minscale**2)); counts=np.maximum(1,np.ceil(std[:2]/maxscale).astype(int)); originalcount=int(np.prod(counts))
 while np.prod(counts)>B['max_children_per_row']: counts[np.argmax(counts)]=max(1,counts[np.argmax(counts)]-1)
 underresolved+=int(originalcount>np.prod(counts)); arrays=[ndtri(ndtr(-sigma)+(np.arange(k)+.5)/k*(ndtr(sigma)-ndtr(-sigma)))*std[j] if k>1 else np.zeros(1) for j,k in enumerate(counts)]; offsets=np.array(list(itertools.product(*arrays))); q=points[i]+offsets@frame[:,:2].T
 nearest,_=tree.query(q); hit,veto=votes(q); good=(nearest<=radius)&(hit>=B['minimum_fit_views'])&~veto; q=q[good]
 if not len(q): dropped+=1; continue
 vals=np.repeat(s[i:i+1],len(q)); st=np.array([np.clip(std[0]/counts[0],minscale,maxscale),np.clip(std[1]/counts[1],minscale,maxscale),np.clip(std[2],minscale,normalmax)]); quat=Rotation.from_matrix(frame).as_quat()[[3,0,1,2]]
 for j,k in enumerate(['x','y','z']): vals[k]=q[:,j]
 for j in range(3): vals['scale_'+str(j)]=np.log(st[j])
 for j in range(4): vals['rot_'+str(j)]=quat[j]
 if all(k in vals.dtype.names for k in ['nx','ny','nz']):
  for j,k in enumerate(['nx','ny','nz']): vals[k]=frame[j,2]
 # Preserve integrated tangent optical mass. Do not redistribute samples pruned by masks.
 tau=np.logaddexp(0.,float(s['opacity'][i])); ratio=(std[0]*std[1])/(int(np.prod(counts))*st[0]*st[1]); child=-np.expm1(-tau*ratio); child=float(np.clip(child,1e-6,.995)); vals['opacity']=math.log(child/(1-child))
 newrows.append(vals); parents.extend([i]*len(q)); conf.extend([float(min(1,visible[i]/max(1,float(visible.max()))))*float(seen[i]/len(train))]*len(q))
 if len(parents)>B['max_kernels']: raise ValueError('Compact support exceeds explicit max_kernels; increase bounds or narrow selection')
if not newrows: raise ValueError('No source-supported compact samples; inspect masks, visibility and conditioning')
candidate=np.concatenate(newrows); parents=np.asarray(parents,int); conf=np.asarray(conf); M=len(candidate)
def write(rows,dst):
 dst=Path(dst); out=dst/'point_cloud/iteration_1/point_cloud.ply'; out.parent.mkdir(parents=True,exist_ok=True)
 with out.open('wb') as f:
  for line in head: f.write(('element vertex %d\n'%len(rows)).encode() if line.startswith(b'element vertex ') else line)
  f.write(rows.tobytes())
 shutil.copy2(A['cameras'],dst/'cameras.json')
 if (source_dir/'exposure.json').exists(): shutil.copy2(source_dir/'exposure.json',dst/'exposure.json')
 (dst/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dst)))
 return str(out)
initfile=write(candidate,root/'initial_isolated'); cg=GaussianModel(degree); cg.load_ply(initfile); local={k:getattr(cg,k).detach().clone() for k in attrs}; initial={k:t.clone() for k,t in local.items()}
for k in ['_features_dc','_features_rest','_opacity','_scaling']: local[k].requires_grad_(True)
lr=A.get('learning_rates',{}); opt=torch.optim.Adam([{'params':[local['_features_dc']],'lr':lr.get('dc',.01)},{'params':[local['_features_rest']],'lr':lr.get('sh',.0005)},{'params':[local['_opacity']],'lr':lr.get('opacity',.01)},{'params':[local['_scaling']],'lr':lr.get('scale',.005)}],eps=1e-8); weights={n:torch.tensor(masks[n],device='cuda')[None].float() for n in names}
def meanerr(x,m): return (x*m).sum()/torch.clamp(m.sum()*x.shape[0],min=1)
def detail(x): return x-F.avg_pool2d(x[None],3,1,1)[0]
def objective(n):
 t=targets[n]; m=weights[n]; iso=rgb(Pack(local),n); full=rgb(scene(local),n); al=alpha(Pack(local),n)
 e=meanerr((iso-t['iso']).abs(),m)+meanerr((full-t['full']).abs(),m)+meanerr((al-t['alpha']).abs(),m)+.25*meanerr((detail(iso)-detail(t['iso'])).abs(),m)+meanerr((full-t['full']).abs(),1-m)+.25*meanerr((iso-t['iso']).abs(),1-m)
 prior=sum((local[k]-initial[k]).square().mean() for k in ['_features_dc','_opacity','_scaling'])
 if K>1: prior=prior+(local['_features_rest']-initial['_features_rest']).square().mean()
 return e+A.get('prior_weight',.001)*prior
history=[]; bestloss=float('inf'); best=None; steps=A.get('steps',200)
for step in range(steps+1):
 if step%max(1,steps//10)==0 or step==steps:
  with torch.no_grad(): score=float(torch.stack([objective(n) for n in train]).mean())
  if not math.isfinite(score): raise ValueError('Nonfinite native fit objective')
  history.append({'step':step,'training_objective':score})
  if score<bestloss: bestloss=score; best={k:t.detach().clone() for k,t in local.items()}
 if step==steps: break
 opt.zero_grad(set_to_none=True); loss=objective(train[step%len(train)]); loss.backward(); local['_scaling'].grad[:,2]=0; opt.step()
 with torch.no_grad():
  local['_scaling'][:,:2].clamp_(math.log(minscale),math.log(maxscale)); local['_scaling'][:,2]=initial['_scaling'][:,2]; local['_opacity'].clamp_(-13.8,5.3)
local=best
for j,k in enumerate(['x','y','z']): candidate[k]=local['_xyz'][:,j].cpu().numpy()
for j in range(3): candidate['scale_'+str(j)]=local['_scaling'][:,j].cpu().numpy(); candidate['f_dc_'+str(j)]=local['_features_dc'][:,0,j].cpu().numpy()
for j in range(4): candidate['rot_'+str(j)]=local['_rotation'][:,j].cpu().numpy()
candidate['opacity']=local['_opacity'][:,0].cpu().numpy()
if K>1:
 flat=local['_features_rest'].cpu().numpy().transpose(0,2,1).reshape(M,-1)
 for j,k in enumerate(rest): candidate[k]=flat[:,j]
fit_isolated=write(candidate,root/'source_fit_isolated'); fit_model=root/'source_fit_model'; fitfile=write(np.concatenate([v[keep],candidate]),fit_model); audit={}; images=[]; failures=[]
for i,n in enumerate(names):
 with torch.no_grad(): cf=rgb(scene(local),n); ci=rgb(Pack(local),n); ca=alpha(Pack(local),n)
 t=targets[n]; m=masks[n]; prot=protections[n]; outside=~m&~prot; band=binary_dilation(m,iterations=2)&~binary_erosion(m,iterations=2); fdelta=(cf-t['full']).abs().cpu().numpy(); idelta=(ci-t['iso']).abs().cpu().numpy(); dd=(detail(ci)-detail(t['iso'])).abs().cpu().numpy(); alpha0=t['alpha'][0].cpu().numpy(); alpha1=ca[0].cpu().numpy(); sil0=alpha0>gates['alpha_threshold']; sil1=alpha1>gates['alpha_threshold']; union=(sil0|sil1).sum(); visiblepixels=int((t['visible_alpha'][0].cpu().numpy()>gates['alpha_threshold'])[m].sum())
 def avg(x,z): return float(x[:,z].mean()) if z.any() else 0.
 def peak(x,z): return float(x[:,z].max()) if z.any() else 0.
 r={'split':'held_out' if n in held else 'fit','full_rgb_mae':avg(fdelta,m),'isolated_rgb_mae':avg(idelta,m),'detail_mae':avg(dd,m),'boundary_mae':avg(fdelta,band),'silhouette_iou':float((sil0&sil1).sum()/max(1,union)),'outside_max':peak(fdelta,outside),'protected_max':peak(fdelta,prot),'source_visible_pixels':visiblepixels}
 r['passed']=visiblepixels>0 and max(r['full_rgb_mae'],r['isolated_rgb_mae'])<=gates['rgb_mae'] and r['detail_mae']<=gates['detail_mae'] and r['boundary_mae']<=gates['boundary_mae'] and r['silhouette_iou']>=gates['silhouette_iou'] and r['outside_max']<=gates['outside_max'] and r['protected_max']<=gates['protected_max']
 if not r['passed']: failures.append(n+': source identity gate failed')
 audit[n]=r; saveimage(cf,root/'source_fit_views'/('%03d_full.png'%i)); saveimage(ci,root/'source_fit_views'/('%03d_isolated.png'%i)); saveimage(ca,root/'source_fit_views'/('%03d_alpha.png'%i)); yy,xx=np.where(m|sil0|sil1)
 if len(xx):
  h,w=m.shape; box=(max(0,int(xx.min())-6),max(0,int(yy.min())-6),min(w,int(xx.max())+7),min(h,int(yy.max())+7)); panels=[]
  for label,tensor in [('source full',t['full']),('fit full',cf),('source isolated',t['iso']),('fit isolated',ci)]:
   ar=np.uint8(np.clip(tensor.cpu().numpy().transpose(1,2,0),0,1)*255+.5); im=Image.fromarray(ar).crop(box); panel=Image.new('RGB',(im.width,im.height+20),'white'); panel.paste(im,(0,20)); ImageDraw.Draw(panel).text((2,2),label,fill='black'); panels.append(panel)
  strip=Image.new('RGB',(sum(p.width for p in panels),panels[0].height),'white'); offset=0
  for p in panels: strip.paste(p,(offset,0)); offset+=p.width
  path=root/('source_audit_%03d.png'%i); strip.save(path); images.append(str(path)); r['crop']=str(path)
source_passed=not failures; mapping=root/'mapping.npz'; np.savez_compressed(mapping,source_sha256=np.array(srcsha),source_vertex_count=np.array(len(v)),selected_source_indices=ids,surrogate_source_indices=ids[parents],surrogate_output_indices=np.arange(len(outside_ids),len(outside_ids)+M),outside_source_indices=outside_ids,outside_output_indices=np.arange(len(outside_ids)),source_fit_visibility_mass=visible,source_protected_mass=protected_mass,source_outside_mass=outside_mass,source_seen_fit_views=seen,confidence=conf,source_normal_coherence=coherent,surrogate_centers=np.stack([candidate[k] for k in ['x','y','z']],1))
warp_report=None; deform_images=[]; output_model=str(fit_model) if source_passed else A['model']; output_file=fitfile if source_passed else str(src); warp_passed=None
if A.get('deformation') and source_passed:
 D=A['deformation']; p=np.asarray(D['source_controls'],float); target=np.asarray(D['target_controls'],float); rad=D['radius']; reg=D['regularization']
 if p.ndim!=2 or p.shape[1]!=3 or target.shape!=p.shape or not np.isfinite(p).all() or not np.isfinite(target).all() or len(np.unique(p,axis=0))!=len(p): raise ValueError('Finite unique controls with matching targets required')
 stretch=np.asarray(D['stretch_bounds'],float)
 if stretch.shape!=(2,) or not 0<stretch[0]<=1<=stretch[1]: raise ValueError('Stretch bounds must contain unity')
 kernel=np.exp(-.5*np.sum((p[:,None]-p[None])**2,2)/rad**2); coeff=np.linalg.solve(kernel+np.eye(len(p))*reg,target-p)
 def field(x):
  delta=x[:,None]-p[None]; k=np.exp(-.5*np.sum(delta**2,2)/rad**2); return x+k@coeff,np.eye(3)[None]-np.einsum('nk,nkj,ki->nij',k,delta,coeff)/rad**2
 x=np.stack([candidate[k] for k in ['x','y','z']],1).astype(float); y,J=field(x); _,Jcontrols=field(p); residual=float(np.linalg.norm(field(p)[0]-target,axis=1).max()); singular=np.linalg.svd(J,compute_uv=False); det=np.linalg.det(J); Q=Rotation.from_quat(np.stack([candidate['rot_'+str(j)] for j in range(4)],1)[:,[1,2,3,0]]).as_matrix(); sc=np.exp(np.stack([candidate['scale_'+str(j)] for j in range(3)],1).astype(float)); support=np.concatenate([x+sign*sigma*Q[:,:,j]*sc[:,j,None] for j in range(3) for sign in [-1,1]]); _,Js=field(support); sj=np.concatenate([singular,np.linalg.svd(Js,compute_uv=False),np.linalg.svd(Jcontrols,compute_uv=False)]); dj=np.r_[det,np.linalg.det(Js),np.linalg.det(Jcontrols)]
 warp_passed=bool(np.isfinite(y).all() and np.isfinite(sj).all() and residual<=D['max_control_error'] and dj.min()>=D['min_determinant'] and sj.min()>=stretch[0] and sj.max()<=stretch[1]); warp_report={'passed':warp_passed,'control_max_error':residual,'sampled_min_determinant':float(dj.min()),'sampled_stretch_min':float(sj.min()),'sampled_stretch_max':float(sj.max()),'note':'Finite support sampling is not a proof of global injectivity or attachment continuity.'}
 if warp_passed:
  posed=candidate.copy(); C=(Q*sc[:,None,:])@(Q*sc[:,None,:]).transpose(0,2,1); newC=J@C@J.transpose(0,2,1); ev,U=np.linalg.eigh(newC); U[np.linalg.det(U)<0,:,0]*=-1; quat=Rotation.from_matrix(U).as_quat()[:,[3,0,1,2]]; L,_,V=np.linalg.svd(J); polar=L@V
  for j,k in enumerate(['x','y','z']): posed[k]=y[:,j]
  for j in range(3): posed['scale_'+str(j)]=.5*np.log(np.maximum(ev[:,j],1e-24))
  for j in range(4): posed['rot_'+str(j)]=quat[:,j]
  if all(k in posed.dtype.names for k in ['nx','ny','nz']):
   normal=np.stack([posed[k] for k in ['nx','ny','nz']],1).astype(float); normal=np.linalg.solve(J.transpose(0,2,1),normal[:,:,None])[:,:,0]; normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-20)
   for j,k in enumerate(['nx','ny','nz']): posed[k]=normal[:,j]
  if degree:
   rng=np.random.default_rng(17); dirs=rng.normal(size=(64,3)); dirs/=np.linalg.norm(dirs,axis=1)[:,None]; checks=rng.normal(size=(37,3)); checks/=np.linalg.norm(checks,axis=1)[:,None]
   def basis(d):
    values=[]
    for k in range(K):
     c=np.zeros((1,K)); c[0,k]=1; values.append(eval_sh(degree,c,np.asarray(d)))
    return np.stack(values,-1).reshape(-1,K)
   B0=basis(dirs); V0=basis(checks); sh=np.stack([candidate[k] for k in rest],1).reshape(M,3,K-1).astype(float); outsh=sh.copy(); error=0.
   for start in range(0,M,256):
    stop=min(M,start+256); r=polar[start:stop]; rotated=np.einsum('sj,njk->nsk',dirs,r); verified=np.einsum('sj,njk->nsk',checks,r); b=basis(rotated.reshape(-1,3)).reshape(stop-start,len(dirs),K); vv=basis(verified.reshape(-1,3)).reshape(stop-start,len(checks),K)
    for l in range(1,degree+1):
     sl=slice(l*l,(l+1)**2); mat=np.einsum('ks,nst->nkt',np.linalg.pinv(B0[:,sl]),b[:,:,sl]); error=max(error,float(np.max(abs(np.einsum('sk,nkt->nst',V0[:,sl],mat)-vv[:,:,sl])))); coeffsl=slice(l*l-1,(l+1)**2-1); outsh[start:stop,:,coeffsl]=np.einsum('nck,njk->ncj',sh[start:stop,:,coeffsl],mat)
   if error>1e-7: raise RuntimeError('Independent SH transport verification failed')
   flat=outsh.reshape(M,-1)
   for j,k in enumerate(rest): posed[k]=flat[:,j]
   warp_report['sh_basis_transport_max_error']=error
  posed_model=root/'deformed_model'; output_file=write(np.concatenate([v[keep],posed]),posed_model); output_model=str(posed_model); iso_file=write(posed,root/'deformed_isolated'); pg=GaussianModel(degree); pg.load_ply(iso_file); pd={k:getattr(pg,k).detach() for k in attrs}; deformed_views={}
  for i,n in enumerate(names):
   with torch.no_grad(): full=rgb(scene(pd),n); iso=rgb(Pack(pd),n)
   fp=saveimage(full,root/'deformed_views'/('%03d_full.png'%i)); ip=saveimage(iso,root/'deformed_views'/('%03d_isolated.png'%i)); deformed_views[n]={'full':fp,'isolated':ip}; deform_images.extend([fp,ip])
  warp_report['views']=deformed_views; np.savez_compressed(root/'deformation.npz',source=x,target=y,jacobian=J,polar_rotation=polar,source_controls=p,target_controls=target,coefficients=coeff)
 else: failures.append('Control deformation violates explicit conditioning bounds; returned source model, not an unposed repair'); output_model=A['model']; output_file=str(src)
elif A.get('deformation'): failures.append('Deformation skipped because source identity did not pass')
_,fitv,_=read(fitfile); outside_exact=fitv[:len(outside_ids)].tobytes()==v[keep].tobytes(); camera_exact=sha(fit_model/'cameras.json')==camsha
if source_passed and (not A.get('deformation') or warp_passed):
 _,finalv,_=read(output_file); outside_exact=outside_exact and finalv[:len(outside_ids)].tobytes()==v[keep].tobytes(); camera_exact=camera_exact and sha(Path(output_model)/'cameras.json')==camsha
if not outside_exact or not camera_exact: raise RuntimeError('Outside record or camera byte preservation failed')
accepted=bool(source_passed and (not A.get('deformation') or warp_passed)); uncertainty={'unseen_selected_rows':int((seen==0).sum()),'selected_rows_with_protected_contribution':int((protected_mass>B.get('min_visible_pixel_mass',1e-5)).sum()),'selected_rows_with_outside_contribution':int((outside_mass>B.get('min_visible_pixel_mass',1e-5)).sum()),'attachment_or_shared_tail_entanglement_possible':bool((protected_mass>1e-5).any() or (outside_mass>1e-5).any()),'confidence_note':'Training source-visible pixel mass and camera support only; not a calibrated probability or unseen-side certification.'}
report={'accepted':accepted,'source_fit_passed':source_passed,'deformation_passed':warp_passed,'source_sha256':srcsha,'camera_sha256':camsha,'source_rows':len(v),'selected_rows':len(ids),'surrogate_rows':M,'dropped_unobserved_or_unsupported_source_rows':dropped,'source_rows_underresolved_by_child_cap':underresolved,'outside_records_byte_exact':outside_exact,'camera_bytes_exact':camera_exact,'fit_views':train,'audit_views':held,'audit_used_for_training_or_checkpoint_selection':False,'depth_handling':'No depth values are interpreted or unprojected; construction uses native Gaussian support, source neighborhoods and registered projection only.','conditioning':B,'gates':gates,'history':history,'source_identity_audit':audit,'deformation':warp_report,'failure_reasons':failures,'uncertainty':uncertainty,'limitations':['Reviewed rows and masks are caller supplied, not semantically certified.','Tangent quadrature is local support reconstruction, not recovery of missing or unobserved surfaces. Thin structures below camera sampling can be lost; source silhouette/detail gates may reject.','Compact child limits and neighborhood bounds can leave elongated support underresolved. Rejection is intentional rather than hallucinating geometry.','Shared outside/protected source tails can make a clean connected replacement impossible; records outside selection are never subtracted or repaired.','The warp has sampled Jacobian checks, not collision detection, global injectivity, topology or connected-attachment guarantees. Include stationary boundary controls and review the isolated/full-scene previews.','Source-pose fidelity does not ensure fidelity after large view-direction changes. No edited geometry is trained against original unmasked images.','Outside bytes are preserved; their rendered appearance may change through new occlusion after deformation.','Finite-sigma kernels have infinite native tails; no hard silhouette clipping is claimed.']}
rp=root/'report.json'; rp.write_text(json.dumps(report,indent=2,allow_nan=False)); result={'accepted':accepted,'source_fit_passed':source_passed,'deformation_passed':warp_passed,'model':output_model,'point_cloud':output_file,'rollback_model':A['model'],'source_fit_candidate_model':str(fit_model),'source_fit_isolated':str(Path(fit_isolated).parent.parent.parent),'mapping':str(mapping),'report':str(rp),'failure_reasons':failures,'source_identity_audit':audit,'deformation':warp_report,'images':images+deform_images,'preservation':{'outside_records_byte_exact':outside_exact,'camera_bytes_exact':camera_exact},'uncertainty':uncertainty,'requires_visual_review':True}; (root/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
'''
def run(arguments,ctx):
 arguments=dict(arguments); arguments['python']=ctx.resources['gaussian_python']; arguments['dependency_paths']=[ctx.resources['gaussian_dependency_path']]
 a=dict(arguments); root=Path(ctx.path('resplat_retarget')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); cfg=root/'request.json'; cfg.write_text(json.dumps(a)); worker=root/'worker.py'; worker.write_text(WORKER); env=os.environ.copy(); env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 if 'gpu' in a: env['CUDA_VISIBLE_DEVICES']=str(a['gpu'])
 log=root/'worker.log'
 with log.open('w') as f: p=subprocess.run([a['python'],str(worker),str(cfg)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=a.get('timeout_seconds',1800))
 if p.returncode: raise RuntimeError('Native source-conditioned reconstruction failed: '+str(log)+'\n'+log.read_text()[-6000:])
 return json.loads((root/'result.json').read_text())
