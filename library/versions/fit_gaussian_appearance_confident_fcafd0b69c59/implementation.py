import json, os, subprocess, sys
from pathlib import Path
BASE_DEFAULTS={'mode':'paired_transport','resolution':512,'lattice_resolution':9,'steps':500,'learning_rate':.025,'pair_resolution':160,'samples_per_view':8000,'pool_kernel':5,'robust_epsilon':.035,'identity_weight':.01,'smoothness_weight':.03,'unchanged_anchor_weight':3.,'change_noise_floor':.025,'minimum_color_support':4.,'consistency_scale':.18,'max_rgb_residual':.45,'luminance_retention':.5,'strength':1.,'hdr_lookup_falloff':.3,'edit_row_fraction':.6,'protected_row_fraction':.01,'observation_mass_pixels':.15,'diagnose_all_cameras':True,'diagnostic_resolution':128,'background':[0,0,0],'seed':7,'color_metric':'chromaticity','color_tolerance':.18,'min_source_intensity':0.,'outside_row_fraction':.01,'max_affine_gain':4.,'max_affine_offset':1.}
COMMON=r'''
import json, sys, math, time, shutil, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from plyfile import PlyData
A=json.load(open(sys.argv[1])); root=Path(A['_root']); sys.path.insert(0,A['gaussian_repo'])
from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2,getProjectionMatrix
from utils.sh_utils import eval_sh
from gaussian_renderer import render
if not torch.cuda.is_available(): raise ValueError('CUDA and compiled Gaussian renderer required')
torch.set_num_threads(4); torch.manual_seed(A['seed']); C0=.28209479177387814; start=time.monotonic(); device='cuda'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def canonical(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def plypath(p):
 p=Path(p)
 if p.is_file(): return p
 fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not fs: raise ValueError('No Gaussian PLY')
 return max(fs,key=lambda q:int(q.parent.name.rsplit('_',1)[1]))
def fields(v,p): return sorted([k for k in v.dtype.names if k.startswith(p)],key=lambda k:int(k.rsplit('_',1)[1]))
src=plypath(A['model']); shash=sha(src); chash=sha(A['cameras'])
if A['target_reference']!={'model_sha256':shash,'cameras_sha256':chash}: raise ValueError('Final source/camera SHA256 mismatch')
ply=PlyData.read(src); v=ply['vertex'].data; N=len(v); dc=fields(v,'f_dc_'); rest=fields(v,'f_rest_'); coeffs=len(rest)//3+1; degree=round(math.sqrt(coeffs)-1)
if not N or len(dc)!=3 or len(rest) not in [0,9,24,45]: raise ValueError('Nonempty standard Gaussian SH degree 0..3 required')
with open(src,'rb') as f:
 first=None; binary=False
 while True:
  line=f.readline()
  if not line: raise ValueError('Truncated PLY')
  t=line.decode('ascii').split()
  if t and t[0]=='format': binary=t[1].startswith('binary_')
  if t and t[0]=='element' and first is None: first=t[1]
  if t and t[0]=='end_header': offset=f.tell(); break
if first!='vertex' or not binary or any(v.dtype[k].kind=='O' for k in v.dtype.names): raise ValueError('Binary scalar vertex-first PLY required')
cameradata=json.load(open(A['cameras'])); lookup={c['img_name']:c for c in cameradata}
if len(lookup)!=len(cameradata): raise ValueError('Duplicate camera names')
selected=np.ones(N,bool)
if 'appearance_indices' in A:
 x=A['appearance_indices']
 if isinstance(x,str):
  x=np.load(x,allow_pickle=False)
  if isinstance(x,np.lib.npyio.NpzFile): x=x['indices']
 x=np.asarray(x); selected=np.zeros(N,bool)
 if x.dtype==bool:
  if x.shape!=(N,): raise ValueError('Boolean selection must match source row count')
  selected=x.copy()
 else:
  if x.ndim!=1 or (len(x) and (not np.issubdtype(x.dtype,np.integer) or x.min()<0 or x.max()>=N)): raise ValueError('Invalid current-row selection')
  selected[x.astype('int64')]=True
if not selected.any(): raise ValueError('Empty selection')
g=GaussianModel(degree); g.load_ply(str(src)); g.active_sh_degree=degree
for p in [g._xyz,g._scaling,g._rotation,g._opacity,g._features_dc,g._features_rest]: p.requires_grad_(False)
originaldc=g._features_dc.detach().clone(); originalrest=g._features_rest.detach().clone(); rawrgb=originaldc[:,0]*C0+.5
if not torch.isfinite(g.get_features).all(): raise ValueError('Nonfinite source SH')
pipe=SimpleNamespace(debug=False,antialiasing=False,compute_cov3D_python=False,convert_SHs_python=False); bg=torch.tensor(A['background'],device=device,dtype=torch.float32); black=torch.zeros(3,device=device)
def camera(n,res):
 c=lookup[n]; R=np.asarray(c['rotation'],float); C=np.asarray(c['position'],float)
 if not np.isfinite(R).all() or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0: raise ValueError('Invalid C2W camera')
 if min(c['width'],c['height'],c['fx'],c['fy'])<=0: raise ValueError('Invalid camera intrinsics')
 ratio=res/max(c['width'],c['height']); w=max(8,round(c['width']*ratio)); h=max(8,round(c['height']*ratio)); fx=2*math.atan(c['width']/(2*c['fx'])); fy=2*math.atan(c['height']/(2*c['fy'])); view=torch.tensor(getWorld2View2(R,-R.T@C),device=device).T; proj=getProjectionMatrix(.01,100,fx,fy)
 proj[0,2]=2*c.get('cx',c['width']/2)/c['width']-1; proj[1,2]=2*c.get('cy',c['height']/2)/c['height']-1
 return MiniCam(w,h,fy,fx,.01,100,view,view@proj.T.cuda())
def image(p,c,mask=False):
 im=Image.open(p).convert('L' if mask else 'RGB'); w,h=c.image_width,c.image_height
 if abs(im.width/im.height-w/h)>.01: raise ValueError('Image aspect mismatch; implicit crop forbidden')
 im=im.resize((w,h),Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS); t=torch.tensor(np.asarray(im).copy(),device=device).float()/255
 return t[None] if mask else t.permute(2,0,1)
def save_image(t,p):
 Image.fromarray(np.uint8(t.detach().permute(1,2,0).clamp(0,1).cpu().numpy()*255)).save(p); return str(p)
def native_contributions(c,weights):
 # With a black background and positive override color below 1 the renderer's
 # display clamp is inactive. Its color adjoint is alpha * transmittance.
 result=[]; radii=None
 for i in range(0,len(weights),3):
  ws=weights[i:i+3]; zero=torch.zeros_like(ws[0]); ws=ws+[zero]*(3-len(ws)); colors=torch.full((N,3),.25,device=device,requires_grad=True)
  rr=render(c,g,pipe,black,override_color=colors); radii=rr['radii'].detach(); grad=torch.autograd.grad((rr['render']*torch.cat(ws,0)).sum(),colors)[0].detach().clamp_min(0)
  result.extend(grad[:,j] for j in range(min(3,len(weights)-i)))
 return result,radii
def serialize(changed,full_sh=False):
 out=root/'model'; out.mkdir(exist_ok=True); model=Path(A['model'])
 if model.is_dir():
  for p in model.iterdir():
   if p.is_file() and p.suffix!='.ply' and p.name!='cameras.json': shutil.copy2(p,out/p.name)
 pp=out/'point_cloud/iteration_1/point_cloud.ply'; pp.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,pp); shutil.copy2(A['cameras'],out/'cameras.json')
 if not (out/'cfg_args').exists(): (out/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(out)))
 changed=changed.detach().cpu().numpy().astype(bool); rows=np.flatnonzero(changed); fs=dc+rest if full_sh else dc
 written=np.memmap(pp,dtype=v.dtype,mode='r+',offset=offset,shape=(N,)); dcv=g._features_dc.detach().cpu().numpy()[:,0]
 for j,k in enumerate(dc): written[k][rows]=dcv[rows,j]
 if full_sh and rest:
  rv=g._features_rest.detach().cpu().numpy().transpose(0,2,1).reshape(N,-1)
  for j,k in enumerate(rest): written[k][rows]=rv[rows,j]
 written.flush(); del written; check=PlyData.read(pp)['vertex'].data
 nonappearance=all(v[k].tobytes()==check[k].tobytes() for k in v.dtype.names if k not in fs); frozen=True
 for b in range(0,N,100000):
  sl=slice(b,min(N,b+100000)); frozen &= v[sl][~changed[sl]].tobytes()==check[sl][~changed[sl]].tobytes()
 with open(src,'rb') as f: header=f.read(offset); f.seek(offset+N*v.dtype.itemsize); tail=f.read()
 with open(pp,'rb') as f: header_ok=f.read(offset)==header; f.seek(offset+N*v.dtype.itemsize); tail_ok=f.read()==tail
 camera_ok=sha(out/'cameras.json')==chash
 if not nonappearance or not frozen or not header_ok or not tail_ok or not camera_ok or len(check)!=N: raise RuntimeError('Byte preservation check failed')
 checks={'all_nonappearance_fields_byte_exact':bool(nonappearance),'all_non_dc_fields_byte_exact':all(v[k].tobytes()==check[k].tobytes() for k in v.dtype.names if k not in dc),'directional_sh_byte_exact':all(v[k].tobytes()==check[k].tobytes() for k in rest),'unchanged_and_out_of_scope_rows_byte_exact':bool(frozen),'camera_bytes_exact':camera_ok,'ply_header_bytes_exact':header_ok,'other_ply_elements_byte_exact':tail_ok,'geometry_opacity_row_count_unchanged':True,'input_sha256':shash,'output_sha256':sha(pp),'camera_sha256':chash}
 return out,pp,checks
def finish(report,changed,artifact,previews,full_sh=False):
 out,pp,checks=serialize(changed,full_sh); report.update(checks); report.update(mode=A['mode'],worker_sha256=sha(__file__),target_reference=A['target_reference'],settings={k:v for k,v in A.items() if k!='_root'},seconds=time.monotonic()-start)
 report['renderer_source_sha256']=sha(Path(A['gaussian_repo'])/'gaussian_renderer/__init__.py')
 report['artifact_sha256']={k:sha(p) for k,p in artifact.items()}
 paths=[]
 for entries in previews.values():
  if isinstance(entries,list):
   for e in entries:
    if isinstance(e,str): paths.append(e)
    elif isinstance(e,dict):
     if 'image' in e: paths.append(e['image'])
     for crop in e.get('crops',[]):
      for key in ['image','before','after']:
       if key in crop: paths.append(crop[key])
 report['preview_sha256']={p:sha(p) for p in paths}; json.dump(report,open(root/'report.json','w'),indent=2,allow_nan=False)
 result={'model':str(out),'point_cloud':str(pp),'cameras':str(out/'cameras.json'),'report':str(root/'report.json'),'metrics':report,'previews':previews,'images':[p['image'] for p in previews.get('after',[])],**artifact}; json.dump(result,open(root/'result.json','w'),indent=2,allow_nan=False)
def validate_views(trainnames,held,preview):
 if len(trainnames)<2 or len(set(trainnames))!=len(trainnames) or not held or set(held)&set(trainnames) or len(set(held))!=len(held): raise ValueError('Need >=2 unique training and disjoint held-out views')
 if any(n not in lookup for n in trainnames+held+preview): raise ValueError('Unregistered view')
'''
PAIRED=r'''
if A['pool_kernel']%2!=1: raise ValueError('pool_kernel must be odd')
trainnames=list(A['targets']); held=A['held_out_views']; preview=A.get('preview_views',trainnames[:2]); vals=A.get('validation_targets',{}); tm=A.get('target_masks',{}); pm=A.get('protected_masks',{})
validate_views(trainnames,held,preview)
if not set(vals).issubset(held) or not set(tm).issubset(trainnames) or not set(pm).issubset(trainnames): raise ValueError('Validation targets must be held out; masks must name training views')
if tm and set(tm)!=set(trainnames): raise ValueError('Provide edit masks for every training view')
camcache={n:camera(n,A['resolution']) for n in dict.fromkeys(trainnames+held+preview)}
train={n:image(p,camcache[n]) for n,p in A['targets'].items()}; valid={n:image(p,camcache[n]) for n,p in vals.items()}; masks={n:image(p,camcache[n],True) for n,p in tm.items()}; protected={n:image(p,camcache[n],True) for n,p in pm.items()}
input_hashes={k:{n:sha(p) for n,p in A.get(k,{}).items()} for k in ['targets','target_masks','protected_masks','validation_targets']}
@torch.no_grad()
def evaluate(targets): return {n:float((render(camcache[n],g,pipe,bg)['render']-t).abs().mean()) for n,t in targets.items()}
reviewnames=list(dict.fromkeys(preview+held))
@torch.no_grad()
def previews(label):
 result=[]
 for i,n in enumerate(reviewnames):
  rgb=render(camcache[n],g,pipe,bg)['render']; p=save_image(rgb,root/('%s_%03d.png'%(label,i))); crops=[]
  if n in held:
   h,w=rgb.shape[-2:]
   for j,(x0,y0,x1,y1) in enumerate([(0,0,w//2,h//2),(w//2,0,w,h//2),(0,h//2,w//2,h),(w//2,h//2,w,h)]): crops.append({'box_pixels':[x0,y0,x1,y1],'image':save_image(rgb[:,y0:y1,x0:x1],root/('%s_%03d_crop%d.png'%(label,i,j)))})
  result.append({'view':n,'held_out':n in held,'image':p,'crops':crops})
 return result
initial=evaluate(train); vb=evaluate(valid); before=previews('before')
mass=torch.zeros(N,device=device); editmass=torch.zeros_like(mass); protectmass=torch.zeros_like(mass); observations=torch.zeros_like(mass); maxradius=torch.zeros_like(mass)
pairs=[]; pair_counts={}; kernel=A['pool_kernel']; pairres=A['pair_resolution']
def pooled(x,m,size):
 w=F.adaptive_avg_pool2d(m[None],size); xx=F.adaptive_avg_pool2d((x*m)[None],size); ww=F.avg_pool2d(w,kernel,1,kernel//2,count_include_pad=False); xx=F.avg_pool2d(xx,kernel,1,kernel//2,count_include_pad=False)/ww.clamp_min(1e-8)
 return xx[0].permute(1,2,0).reshape(-1,x.shape[0]),ww.flatten()
for n in trainnames:
 c=camcache[n]; one=torch.ones_like(train[n][:1]); ed=masks.get(n,one); pr=protected.get(n,torch.zeros_like(one)); ed=ed*(1-pr); contrib,radii=native_contributions(c,[ed,pr,one])
 with torch.no_grad():
  mass+=contrib[2]; editmass+=contrib[0]; protectmass+=contrib[1]; observations+=contrib[2]/(contrib[2]+A['observation_mass_pixels']); maxradius=torch.maximum(maxradius,radii.float())
  source=render(c,g,pipe,bg)['render'].clamp(0,1); size=(max(8,round(c.image_height*min(1,pairres/max(c.image_height,c.image_width)))),max(8,round(c.image_width*min(1,pairres/max(c.image_height,c.image_width)))))
  teacher=source*(1-ed)+train[n]*ed; s,w=pooled(source,one,size); t,_=pooled(teacher,one,size); pp,_=pooled(pr,one,size); outside,_=pooled(1-ed,one,size)
  idx=torch.randperm(len(s),device=device)[:A['samples_per_view']]; s=s[idx]; d=t[idx]-s; dn=d.norm(dim=1); shrink=((dn-A['change_noise_floor'])/dn.clamp_min(1e-8)).clamp(0,1); d*=shrink[:,None]
  wt=1+(A['unchanged_anchor_weight']-1)*(1-shrink); hard=(pp[idx,0]>.5)|(outside[idx,0]>.95); d[hard]=0; wt[hard]=A['unchanged_anchor_weight']; wt/=wt.sum().clamp_min(1e-8)
  pairs.append((s,d,wt)); pair_counts[n]={'samples':len(s),'mean_observed_change':float(d.norm(dim=1).mean()),'identity_fraction':float((d.norm(dim=1)<1e-6).float().mean()),'mean_edit_mask':float(ed.mean()),'mean_protected_mask':float(pr.mean())}
S=torch.cat([x[0] for x in pairs]); D=torch.cat([x[1] for x in pairs]); W=torch.cat([x[2] for x in pairs]); W/=W.sum()
L=A['lattice_resolution']; V=L**3; bits=torch.tensor([[i//4,(i//2)%2,i%2] for i in range(8)],device=device,dtype=torch.long)
def basis(rgb):
 pos=rgb.clamp(0,1)*(L-1); lo=pos.floor().long().clamp(max=L-2); frac=pos-lo; xyz=lo[:,None]+bits[None]; ids=(xyz[:,:,0]*L+xyz[:,:,1])*L+xyz[:,:,2]; ww=torch.where(bits[None].bool(),frac[:,None],1-frac[:,None]).prod(2)
 return ids,ww
def interp(field,ids,ww): return (field[ids]*ww[...,None]).sum(1)
ids,ww=basis(S); counts=torch.zeros(V,device=device); counts.index_add_(0,ids.flatten(),ww.flatten())
def smooth_scalar(x): return F.avg_pool3d(F.pad(x.reshape(1,1,L,L,L),(1,1,1,1,1,1),mode='replicate'),3,1).flatten()
smoothcounts=smooth_scalar(counts); support=smoothcounts/(smoothcounts+A['minimum_color_support'])
field=torch.zeros(V,3,device=device,requires_grad=True); opt=torch.optim.Adam([field],lr=A['learning_rate']); eps=A['robust_epsilon']; history=[]
for step in range(A['steps']):
 opt.zero_grad(set_to_none=True); pred=interp(field,ids,ww); residual=pred-D; rho=(residual.square().sum(1)+eps*eps).sqrt()-eps; data=(rho*W).sum(); grid=field.reshape(L,L,L,3)
 smooth=sum((a-b).square().mean() for a,b in [(grid[1:],grid[:-1]),(grid[:,1:],grid[:,:-1]),(grid[:,:,1:],grid[:,:,:-1])])/3
 identity=(field.square()*(1-support[:,None]+.1)).mean(); loss=data+A['smoothness_weight']*smooth+A['identity_weight']*identity
 if not torch.isfinite(loss): raise ValueError('Nonfinite transport loss')
 loss.backward(); opt.step()
 with torch.no_grad(): field.clamp_(-A['max_rgb_residual'],A['max_rgb_residual'])
 if step%max(1,A['steps']//10)==0 or step==A['steps']-1: history.append({'step':step,'objective':float(loss.detach()),'paired_robust_loss':float(data.detach())})
with torch.no_grad():
 field=field.detach(); err=(interp(field,ids,ww)-D).square().mean(1); errors=torch.zeros(V,device=device); errors.index_add_(0,ids.flatten(),(ww*err[:,None]).flatten()); variance=smooth_scalar(errors)/smoothcounts.clamp_min(1e-8); consistency=1/(1+variance/(A['consistency_scale']**2)); evidence=(support*consistency).clamp(0,1)
 row_delta=torch.zeros_like(rawrgb); row_support=torch.zeros(N,device=device); row_consistency=torch.zeros_like(row_support); row_hdr=torch.zeros_like(row_support); lum=torch.tensor([.2126,.7152,.0722],device=device)
 for b in range(0,N,131072):
  sl=slice(b,min(N,b+131072)); rgb=rawrgb[sl]; ii,w=basis(rgb); ss=interp(support[:,None],ii,w)[:,0]; cc=interp(consistency[:,None],ii,w)[:,0]; ev=interp(evidence[:,None],ii,w)[:,0]; hdr=torch.exp(-(rgb-rgb.clamp(0,1)).square().sum(1)/(A['hdr_lookup_falloff']**2)); delta=interp(field,ii,w); delta-=A['luminance_retention']*(delta*lum).sum(1,keepdim=True)
  delta*=torch.minimum(torch.ones_like(delta[:,:1]),A['max_rgb_residual']/delta.abs().amax(1,keepdim=True).clamp_min(1e-8)); row_delta[sl]=delta*(ev*hdr*A['strength'])[:,None]; row_support[sl]=ss; row_consistency[sl]=cc; row_hdr[sl]=hdr
 editratio=editmass/mass.clamp_min(1e-8); protectratio=protectmass/mass.clamp_min(1e-8); effective=torch.tensor(selected,device=device)
 if tm: effective &= (editratio>=A['edit_row_fraction'])&(mass>=A['observation_mass_pixels'])
 if pm: effective &= (protectratio<A['protected_row_fraction'])|(protectmass<1e-6)
 row_delta[~effective]=0; changed=(row_delta.abs().amax(1)>1e-9)&effective; g._features_dc[changed,0]=originaldc[changed,0]+row_delta[changed]/C0
 actual_delta=(g._features_dc[:,0]-originaldc[:,0])*C0; newrgb=g._features_dc[:,0]*C0+.5
 train_after=evaluate(train); va=evaluate(valid); after=previews('after'); observable=(observations>=.25).float(); unsupported=(row_support<.5).float(); diagnostic=[]; diagnostic_paths=[]
 for i,n in enumerate(list(lookup) if A['diagnose_all_cameras'] else reviewnames):
  c=camera(n,A['diagnostic_resolution']); rr=render(c,g,pipe,black,override_color=torch.stack([1-observable,unsupported,torch.ones_like(mass)],1))['render']; alpha=rr[2:3]; a=alpha.clamp_min(1e-6); visible=alpha>.02; denom=alpha.sum().clamp_min(1e-8)
  entry={'view':n,'training':n in trainnames,'held_out':n in held,'unobserved_contribution_fraction':float(rr[0].sum()/denom),'unsupported_color_contribution_fraction':float(rr[1].sum()/denom),'visible_pixel_fraction':float(visible.float().mean())}
  if n in reviewnames:
   entry['diagnostic_image']=save_image(torch.cat([(rr[:1]/a).clamp(0,1),(rr[1:2]/a).clamp(0,1),torch.zeros_like(a)],0)*visible,root/('coverage_%04d.png'%i)); diagnostic_paths.append(entry['diagnostic_image'])
  diagnostic.append(entry)
 axis=torch.linspace(0,1,L,device=device); coords=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
 np.savez_compressed(root/'color_transport.npz',residual=field.reshape(L,L,L,3).cpu().numpy(),counts=counts.reshape(L,L,L).cpu().numpy(),support=support.reshape(L,L,L).cpu().numpy(),consistency=consistency.reshape(L,L,L).cpu().numpy(),evidence=evidence.reshape(L,L,L).cpu().numpy(),unsupported_rgb_nodes=coords[support<.5].cpu().numpy(),luminance_retention=A['luminance_retention'],directional_policy='preserve_source_bytes',output_policy='add_residual_to_raw_dc_rgb')
 np.savez_compressed(root/'row_evidence.npz',source_row_count=N,selected=selected,effective=effective.cpu().numpy(),changed=changed.cpu().numpy(),support=row_support.cpu().numpy(),consistency=row_consistency.cpu().numpy(),hdr_lookup_weight=row_hdr.cpu().numpy(),training_mass_pixels=mass.cpu().numpy(),training_observations=observations.cpu().numpy(),edit_fraction=editratio.cpu().numpy(),protected_fraction=protectratio.cpu().numpy(),max_training_radius_pixels=maxradius.cpu().numpy(),dc_rgb_delta=actual_delta.cpu().numpy())
 def quant(x): return [float(q) for q in x.float().quantile(torch.tensor([0.,.25,.5,.75,.95,.99,1.],device=device))] if x.numel() else []
 stats={'quantile_order':[0,.25,.5,.75,.95,.99,1],'selected_rows':int(selected.sum()),'effective_rows':int(effective.sum()),'changed_rows':int((actual_delta.abs().amax(1)>0).sum()),'unobserved_changed_rows':int((changed&(observations<.25)).sum()),'unsupported_color_rows':int(((row_support<.5)&effective).sum()),'support_quantiles':quant(row_support[effective]),'consistency_quantiles':quant(row_consistency[effective]),'delta_max_channel_quantiles':quant(actual_delta[effective].abs().amax(1)),'raw_dc_rgb_before_range':[float(rawrgb.min()),float(rawrgb.max())],'raw_dc_rgb_after_range':[float(newrgb.min()),float(newrgb.max())],'outside_unit_cube_rows':int(((rawrgb<0)|(rawrgb>1)).any(1).sum()),'residual_reconstruction_max_error':float((actual_delta-row_delta).abs().max()),'unsupported_lattice_nodes':int((support<.5).sum()),'lattice_nodes':V,'free_row_parameters':0,'shared_field_parameters':V*3,'all_camera_count':len(diagnostic),'paired_predicted_l1':float((interp(field,ids,ww)-D).abs().mean()),'paired_identity_l1':float(D.abs().mean())}
report={'image_sha256':input_hashes,'training_views':trainnames,'held_out_views':held,'initial_train_l1':initial,'final_train_l1':train_after,'held_out_l1_before':vb,'held_out_l1_after':va,'validation_status':'independent held-out teacher metrics' if vals else 'preview only; no held-out accuracy claim','pair_statistics':pair_counts,'diagnostics':stats,'all_camera_coverage':diagnostic,'history':history,'limitations':['Same-colored distinct materials require runtime masks or reviewed selection.','Unsupported color domains and HDR excursions back off toward identity.','Color-domain support is not geometric visibility or semantic certainty.','Unseen scoped regions require more masks.','Registration hashes do not prove teacher alignment.','No geometry/opacity edits or source artifact repair.','Nonlinear DC transport with byte-exact directional SH is not full directional color transport.']}
finish(report,changed,{'transport':str(root/'color_transport.npz'),'row_evidence':str(root/'row_evidence.npz')},{'before':before,'after':after,'coverage':diagnostic_paths})
'''
AFFINE=r'''
if A.get('targets') or A.get('target_masks') or A.get('validation_targets'): raise ValueError('material_affine does not accept teachers; use object_masks/material_masks')
trainnames=A['train_views']; held=A['held_out_views']; preview=A.get('preview_views',trainnames[:2]); validate_views(trainnames,held,preview)
reviewnames=list(dict.fromkeys(preview+held)); names=list(dict.fromkeys(trainnames+reviewnames)); om=A.get('object_masks',{}); mm=A.get('material_masks',{}); pm=A.get('protected_masks',{})
for masks in [om,mm,pm]:
 if any(n not in lookup for n in masks): raise ValueError('Mask names must be registered cameras')
if not set(trainnames).issubset(om): raise ValueError('Every training view requires a broad object mask')
if not A.get('source_colors') and not set(trainnames).issubset(mm): raise ValueError('Every training view needs a material mask when source_colors are absent')
if ('affine' in A)==('palette_pair' in A): raise ValueError('Provide exactly one affine or palette_pair')
if 'affine' in A: M=np.asarray(A['affine']['matrix'],dtype=np.float64); offsetrgb=np.asarray(A['affine']['offset'],dtype=np.float64)
else:
 pair=A['palette_pair']; s=np.asarray(pair['source'],float); t=np.asarray(pair['target'],float)
 if s.shape!=t.shape or s.ndim!=2 or s.shape[1]!=3: raise ValueError('Palette pair must have matching Nx3 RGB arrays')
 if len(s)==1:
  if np.any((s[0]==0)&(t[0]!=0)): raise ValueError('Zero source channel cannot determine a diagonal gain; supply an explicit affine')
  gains=np.ones(3); np.divide(t[0],s[0],out=gains,where=s[0]!=0); M=np.diag(gains); offsetrgb=np.zeros(3)
 else:
  design=np.c_[s,np.ones(len(s))]
  if np.linalg.matrix_rank(design)!=4: raise ValueError('Multiple palette pairs require full-rank affine support; supply explicit affine for underdetermined data')
  solution=np.linalg.lstsq(design,t,rcond=None)[0]; M=solution[:3].T; offsetrgb=solution[3]
  if np.max(np.abs(design@solution-t))>1e-5: raise ValueError('Palette pairs do not define one exact affine map')
if M.shape!=(3,3) or offsetrgb.shape!=(3,) or not np.isfinite(M).all() or not np.isfinite(offsetrgb).all(): raise ValueError('Invalid finite RGB affine')
if np.linalg.svd(M,compute_uv=False)[0]>A['max_affine_gain']+1e-8 or np.max(np.abs(offsetrgb))>A['max_affine_offset']: raise ValueError('Affine exceeds caller bounds; no silent clipping or map substitution')
M=np.eye(3)+A['strength']*(M-np.eye(3)); offsetrgb*=A['strength']; identity=np.array_equal(M,np.eye(3)) and np.array_equal(offsetrgb,np.zeros(3))
refs=None
if A.get('source_colors'):
 refs=torch.tensor(A['source_colors'],device=device,dtype=torch.float32)
 if refs.ndim!=2 or refs.shape[1]!=3 or not torch.isfinite(refs).all() or (refs<0).any() or (refs>1).any(): raise ValueError('source_colors must be finite display RGB Nx3 in [0,1]')
 if A['color_metric']=='chromaticity' and (refs.norm(dim=1)<1e-6).any(): raise ValueError('Zero chromaticity reference is undefined; use rgb metric')
def matches(rgb):
 if refs is None: return torch.ones(rgb.shape[:-1],device=device,dtype=torch.bool)
 shape=rgb.shape[:-1]; rgb=rgb.reshape(-1,3).clamp(0,1); intensity=rgb.amax(1); r=refs
 if A['color_metric']=='chromaticity': rgb=F.normalize(rgb,dim=1,eps=1e-6); r=F.normalize(refs,dim=1,eps=1e-6)
 out=torch.zeros(len(rgb),device=device,dtype=torch.bool)
 for i in range(0,len(rgb),131072): out[i:i+131072]=(torch.cdist(rgb[i:i+131072],r).amin(1)<=A['color_tolerance'])&(intensity[i:i+131072]>=A['min_source_intensity'])
 return out.reshape(shape)
camcache={n:camera(n,A['resolution']) for n in names}; cache={}
@torch.no_grad()
def view_data(n):
 if n in cache: return cache[n]
 c=camcache[n]; rgb=render(c,g,pipe,bg)['render']; one=torch.ones_like(rgb[:1]); zero=torch.zeros_like(one)
 obj=image(om[n],c,True) if n in om else None; pr=image(pm[n],c,True) if n in pm else zero
 ed=(obj if obj is not None else one)*(image(mm[n],c,True) if n in mm else one)*matches(rgb.permute(1,2,0))[None]*(1-pr)
 cache[n]=(rgb,obj,ed,pr); return cache[n]
hashes={k:{n:sha(p) for n,p in A.get(k,{}).items()} for k in ['object_masks','material_masks','protected_masks']}
scope_settings={k:A[k] for k in ['resolution','color_metric','color_tolerance','min_source_intensity','edit_row_fraction','protected_row_fraction','outside_row_fraction','observation_mass_pixels','background']}
scope_settings.update(version=1,source_model_sha256=shash,camera_sha256=chash,train_views=trainnames,source_colors=A.get('source_colors'),mask_sha256=hashes,selected_sha256=hashlib.sha256(selected.tobytes()).hexdigest())
signature=canonical(scope_settings); evidence={}; scope_reused=False
if 'scope' in A:
 with np.load(A['scope'],allow_pickle=False) as artifact:
  meta=json.loads(str(artifact['metadata']))
  if meta.get('signature')!=signature or meta.get('settings')!=scope_settings: raise ValueError('Scope source/camera/mask/settings binding mismatch')
  for k in ['mass','material_mass','protected_mass','outside_mass','observations']: evidence[k]=torch.tensor(artifact[k].copy(),device=device)
  if any(x.shape!=(N,) or not torch.isfinite(x).all() or (x<0).any() for x in evidence.values()): raise ValueError('Invalid scope evidence arrays')
 scope_reused=True
else:
 evidence={k:torch.zeros(N,device=device) for k in ['mass','material_mass','protected_mass','outside_mass','observations']}
 for n in trainnames:
  rgb,obj,ed,pr=view_data(n); one=torch.ones_like(ed); contrib,_=native_contributions(camcache[n],[ed,pr,one,1-obj])
  with torch.no_grad():
   material=contrib[0]
   if refs is not None:
    dirs=g.get_xyz-camcache[n].camera_center; dirs=F.normalize(dirs,dim=1,eps=1e-8); source_rgb=eval_sh(degree,g.get_features.transpose(1,2),dirs)+.5; material=material*matches(source_rgb)
   evidence['mass']+=contrib[2]; evidence['material_mass']+=material; evidence['protected_mass']+=contrib[1]; evidence['outside_mass']+=contrib[3]; evidence['observations']+=contrib[2]/(contrib[2]+A['observation_mass_pixels'])
mass=evidence['mass']; ratio=lambda x:x/mass.clamp_min(1e-8); er=ratio(evidence['material_mass']); pr=ratio(evidence['protected_mass']); outr=ratio(evidence['outside_mass']); observed=mass>=A['observation_mass_pixels']; domain=er>=A['edit_row_fraction']
protected=(evidence['protected_mass']>1e-6)&(pr>=A['protected_row_fraction']); outside=(evidence['outside_mass']>1e-6)&(outr>=A['outside_row_fraction']); effective=torch.tensor(selected,device=device)&observed&domain&~protected&~outside
ambiguous=torch.tensor(selected,device=device)&observed&~effective; unobserved=torch.tensor(selected,device=device)&~observed
metadata={'signature':signature,'settings':scope_settings,'source_row_count':N,'policy':'full-strength authorized rows; pin protected/outside/ambiguous/unobserved'}
np.savez_compressed(root/'material_scope.npz',metadata=json.dumps(metadata,sort_keys=True),indices=np.flatnonzero(effective.cpu().numpy()),authorized=effective.cpu().numpy(),ambiguous=ambiguous.cpu().numpy(),unobserved=unobserved.cpu().numpy(),**{k:x.cpu().numpy() for k,x in evidence.items()})
# Capture genuine full-scene source images before changing any coefficients.
before=[]
for i,n in enumerate(names):
 rgb,obj,ed,prmask=view_data(n)
 if n in reviewnames: before.append({'view':n,'held_out':n in held,'image':save_image(rgb,root/('before_%03d.png'%i)),'crops':[]})
with torch.no_grad():
 if not identity:
  matrix=torch.tensor(M,device=device,dtype=originaldc.dtype); bias=torch.tensor((M@np.full(3,.5)+offsetrgb-.5)/C0,device=device,dtype=originaldc.dtype)
  g._features_dc[effective,0]=originaldc[effective,0]@matrix.T+bias
  g._features_rest[effective]=originalrest[effective]@matrix.T
 changed=((g._features_dc-originaldc).abs().amax((1,2))>0)
 if rest: changed |= (g._features_rest-originalrest).abs().amax((1,2))>0
 if not torch.isfinite(g.get_features).all(): raise ValueError('Affine produced nonfinite SH')
 # Validate the algebra on actual directional source SH, before renderer clamps.
 errors=[]
 for n in trainnames:
  ids=torch.nonzero(effective).flatten()[::max(1,int(effective.sum())//4096)]
  if not len(ids): continue
  dirs=F.normalize(g.get_xyz[ids]-camcache[n].camera_center,dim=1,eps=1e-8); orig=torch.cat([originaldc[ids],originalrest[ids]],1).transpose(1,2); old=eval_sh(degree,orig,dirs)+.5; new=eval_sh(degree,g.get_features[ids].transpose(1,2),dirs)+.5
  expected=old@torch.tensor(M,device=device,dtype=old.dtype).T+torch.tensor(offsetrgb,device=device,dtype=old.dtype); errors.append(float((new-expected).abs().max()))
 algebra_error=max(errors,default=0.)
def boundary_crops(n,i,old,new,obj,ed,prmask):
 if obj is None: return []
 dilate=lambda t:F.max_pool2d(t[None],7,1,3)[0]; erode=lambda t:1-dilate(1-t)
 boundary=(dilate(ed)-erode(ed)+dilate(obj)-erode(obj)+dilate(prmask)*dilate(ed)).clamp(0,1); h,w=old.shape[-2:]; bh=max(16,h//4); bw=max(16,w//4)
 score=boundary*(.01+(new-old).abs().mean(0,keepdim=True)); scores=F.avg_pool2d(score[None],(bh,bw),stride=1)[0,0].clone(); crops=[]
 for j in range(3):
  if float(scores.max())<=0: break
  loc=int(scores.argmax()); y=loc//scores.shape[1]; x=loc%scores.shape[1]; box=[x,y,x+bw,y+bh]; files={}
  for label,t in [('before',old),('after',new)]:
   enlarged=F.interpolate(t[:,y:y+bh,x:x+bw][None],scale_factor=2,mode='nearest')[0]; files[label]=save_image(enlarged,root/('boundary_%03d_%d_%s.png'%(i,j,label)))
  crops.append({'box_pixels':box,'enlargement':2,**files}); scores[max(0,y-bh):min(scores.shape[0],y+bh),max(0,x-bw):min(scores.shape[1],x+bw)]=0
 return crops
perview=[]; after=[]; coverage=[]
with torch.no_grad():
 selector=torch.stack([effective.float(),ambiguous.float(),torch.ones_like(mass)],1)
 for i,n in enumerate(names):
  c=camcache[n]; old,obj,ed,prmask=cache[n]; new=render(c,g,pipe,bg)['render']; delta=(new-old).abs(); cov=render(c,g,pipe,black,override_color=selector)['render']; denom=(cov[2:3]*ed).sum(); completed=float((cov[:1]*ed).sum()/denom.clamp_min(1e-8)); ambiguous_fraction=float((cov[1:2]*ed).sum()/denom.clamp_min(1e-8))
  def metric(mask):
   return {'mean_abs_rgb_change':float((delta*mask).sum()/(3*mask.sum()).clamp_min(1e-8)),'max_abs_rgb_change':float((delta*mask).max()),'mask_pixels':float(mask.sum())}
  entry={'view':n,'training':n in trainnames,'held_out':n in held,'material_mask_pixels':float(ed.sum()),'material_contribution_authorized_fraction':completed,'material_contribution_ambiguous_fraction':ambiguous_fraction,'material_pixels':metric(ed),'protected_pixels':metric(prmask)}
  if obj is not None: entry['outside_object_pixels']=metric(1-obj)
  else: entry['outside_object_pixels']=None
  perview.append(entry)
  if n in reviewnames:
   crops=boundary_crops(n,i,old,new,obj,ed,prmask); after.append({'view':n,'held_out':n in held,'image':save_image(new,root/('after_%03d.png'%i)),'crops':crops}); coverage.append(save_image(cov,root/('scope_coverage_%03d.png'%i)))
 allcoverage=[]
 if A['diagnose_all_cameras']:
  for n in lookup:
   cov=render(camera(n,A['diagnostic_resolution']),g,pipe,black,override_color=selector)['render']; denom=cov[2].sum().clamp_min(1e-8); allcoverage.append({'view':n,'authorized_contribution_fraction_full_scene':float(cov[0].sum()/denom),'ambiguous_contribution_fraction_full_scene':float(cov[1].sum()/denom)})
np.savez_compressed(root/'affine_transport.npz',matrix=M,offset=offsetrgb,scope_signature=signature,source_sha256=shash,sh_convention='RGB=SH+.5; coefficients channel-last; c0=.28209479177387814')
report={'training_views':trainnames,'held_out_views':held,'image_sha256':hashes,'scope_signature':signature,'scope_reused':scope_reused,'affine_matrix':M.tolist(),'affine_offset':offsetrgb.tolist(),'identity_transform':identity,'scope_counts':{'source_rows':N,'candidate_rows':int(selected.sum()),'authorized_rows':int(effective.sum()),'changed_rows':int(changed.sum()),'ambiguous_observed_rows':int(ambiguous.sum()),'unobserved_rows':int(unobserved.sum()),'protected_veto_rows':int((protected&torch.tensor(selected,device=device)).sum()),'outside_veto_rows':int((outside&torch.tensor(selected,device=device)).sum())},'directional_affine_max_error':algebra_error,'per_view':perview,'all_camera_coverage':allcoverage,'coverage_image_channels':{'red':'authorized contribution','green':'ambiguous observed contribution','blue':'total alpha'},'validation_status':'native contribution coverage and actual preservation changes; no target-image accuracy claim','free_row_parameters':0,'limitations':['Ambiguous/unobserved rows remain source-colored; inspect coverage and supply more registered material/protected evidence.','Same-colored distinct materials require masks; source RGB references alone cannot establish semantic identity.','Pixel masks and their registration are caller evidence, not guaranteed semantic truth.','Native alpha/transmittance resolves multilayer contribution, but a single row spanning material boundaries cannot be split by appearance editing.','Affine transport is exact on raw SH evaluation up to floating point, not after nonlinear native color clipping.','Boundary crops prioritize changed mask boundaries; they do not replace review of all views.','Held-out views without supplied masks have no material/outside preservation measurement.']}
finish(report,changed,{'scope':str(root/'material_scope.npz'),'transport':str(root/'affine_transport.npz'),'row_evidence':str(root/'material_scope.npz')},{'before':before,'after':after,'coverage':coverage},True)
'''
def _run_confident(arguments,ctx):
 a=dict(BASE_DEFAULTS); a.update(arguments)
 if a['mode'] not in ['paired_transport','material_affine']: raise ValueError('Unknown appearance transport mode')
 root=Path(ctx.path('appearance_transport')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); cfg=root/'config.json'; cfg.write_text(json.dumps(a,allow_nan=False)); worker=root/'worker.py'; worker.write_text(COMMON+(AFFINE if a['mode']=='material_affine' else PAIRED)); env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
 if 'cuda_device' in a: env['CUDA_VISIBLE_DEVICES']=str(a['cuda_device'])
 log=root/'transport.log'
 with log.open('w') as f: p=subprocess.run([ctx.resources['gaussian_python'],str(worker),str(cfg)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=3600)
 if p.returncode: raise RuntimeError('Appearance transport failed: '+str(log)+'\n'+log.read_text()[-7000:])
 return json.loads((root/'result.json').read_text())


import ast, hashlib, json, os, subprocess, sys
from pathlib import Path
RESIDUAL_DEFAULTS=dict(color_metric='chromaticity',color_tolerance=.24,evidence_transition=.12,min_source_intensity=.02,resolution=512,steps=160,learning_rate=.05,checkpoint_interval=32,identity_weight=.001,unchanged_anchor_weight=3.,protected_anchor_weight=10.,observation_mass_pixels=.02,minimum_material_mass=.002,minimum_material_fraction=.01,strength=1.,max_affine_gain=4.,max_affine_offset=1.,max_outside_mean_change=.002,max_protected_mean_change=.002,background=[0,0,0],seed=7)
SOLVER=r'''
trainnames=list(A['train_views']); held=list(A['held_out_views']); preview=A.get('preview_views',trainnames[:2]); validate_views(trainnames,held,preview)
om=A['object_masks']; mm=A.get('material_masks',{}); pm=A.get('protected_masks',{})
if not set(trainnames).issubset(om): raise ValueError('Every training view needs an object mask')
if not A.get('source_colors') and not set(trainnames).issubset(mm): raise ValueError('Every training view needs a material mask or source colors')
if any(n not in lookup for masks in [om,mm,pm] for n in masks): raise ValueError('Unregistered mask view')
M=np.asarray(A['affine']['matrix'],float); bias=np.asarray(A['affine']['offset'],float)
if M.shape!=(3,3) or bias.shape!=(3,) or not np.isfinite(M).all() or not np.isfinite(bias).all(): raise ValueError('Invalid finite affine')
if np.linalg.svd(M,compute_uv=False)[0]>A['max_affine_gain']+1e-8 or np.abs(bias).max()>A['max_affine_offset']: raise ValueError('Affine exceeds caller bounds')
M=np.eye(3)+A['strength']*(M-np.eye(3)); bias*=A['strength']; matrix=torch.tensor(M,device=device,dtype=originaldc.dtype); biasrgb=torch.tensor(bias,device=device,dtype=originaldc.dtype)
identity=np.array_equal(M,np.eye(3)) and np.array_equal(bias,np.zeros(3)); refs=None
if A.get('source_colors'):
 refs=torch.tensor(A['source_colors'],device=device,dtype=torch.float32)
 if refs.ndim!=2 or refs.shape[1]!=3 or not torch.isfinite(refs).all() or (refs<0).any() or (refs>1).any(): raise ValueError('Finite display source_colors Nx3 required')
 if A['color_metric']=='chromaticity' and (refs.norm(dim=1)<1e-6).any(): raise ValueError('Undefined zero chromaticity reference')
def soft_match(rgb):
 if refs is None: return torch.ones_like(rgb[:1])
 flat=rgb.permute(1,2,0).reshape(-1,3).clamp(0,1); intensity=flat.amax(1); reference=refs
 if A['color_metric']=='chromaticity': flat=F.normalize(flat,dim=1,eps=1e-6); reference=F.normalize(reference,dim=1,eps=1e-6)
 distance=torch.cat([torch.cdist(flat[i:i+131072],reference).amin(1) for i in range(0,len(flat),131072)])
 lo=max(0.,A['color_tolerance']-A['evidence_transition']); hi=A['color_tolerance']+A['evidence_transition']; t=((hi-distance)/(hi-lo)).clamp(0,1); weight=t*t*(3-2*t)
 if A['min_source_intensity']>0:
  it=(intensity/A['min_source_intensity']).clamp(0,1); weight*=it*it*(3-2*it)
 return weight.reshape(1,rgb.shape[1],rgb.shape[2])
camcache={}; data={}
@torch.no_grad()
def prepare(n):
 if n in data: return data[n]
 c=camera(n,A['resolution']); camcache[n]=c; old=render(c,g,pipe,bg)['render'].detach(); one=torch.ones_like(old[:1]); zero=torch.zeros_like(one)
 obj=image(om[n],c,True).clamp(0,1) if n in om else None; protect=image(pm[n],c,True).clamp(0,1) if n in pm else zero
 # Explicit material masks are authoritative; no second row-SH membership veto.
 material=image(mm[n],c,True).clamp(0,1) if n in mm else soft_match(old); ed=(obj if obj is not None else zero)*material*(1-protect)
 mapped=(old.permute(1,2,0)@matrix.T+biasrgb).permute(2,0,1).clamp(0,1); target=old+ed*(mapped-old)
 weight=1+(A['unchanged_anchor_weight']-1)*(1-ed)+(A['protected_anchor_weight']-1)*protect
 dirs=F.normalize(g.get_xyz-c.camera_center,dim=1,eps=1e-8); raw=eval_sh(degree,torch.cat([originaldc,originalrest],1).transpose(1,2),dirs)+.5; dr=raw@matrix.T+biasrgb-raw
 check=render(c,g,pipe,bg,override_color=raw.clamp_min(0))['render']; error=float((check-old).abs().max())
 if error>2e-4: raise RuntimeError('Native source SH override mismatch: '+str(error))
 data[n]=dict(old=old,obj=obj,protect=protect,ed=ed,target=target,weight=weight,raw=raw,dr=dr,normalizer=(3*ed.sum()).clamp_min(1),override_error=error); return data[n]
evidence={k:torch.zeros(N,device=device) for k in ['mass','material_mass','protected_mass','outside_mass','observations']}
for n in trainnames:
 d=prepare(n); one=torch.ones_like(d['ed']); contrib,_=native_contributions(camcache[n],[d['ed'],d['protect'],one,1-d['obj']])
 with torch.no_grad():
  evidence['material_mass']+=contrib[0]; evidence['protected_mass']+=contrib[1]; evidence['mass']+=contrib[2]; evidence['outside_mass']+=contrib[3]; evidence['observations']+=contrib[2]/(contrib[2]+A['observation_mass_pixels'])
mass=evidence['mass']; fraction=evidence['material_mass']/mass.clamp_min(1e-8); observed=mass>=A['observation_mass_pixels']; selectedt=torch.tensor(selected,device=device)
eligible=selectedt&observed&(evidence['material_mass']>=A['minimum_material_mass'])&(fraction>=A['minimum_material_fraction']); ids=eligible.nonzero().flatten(); K=len(ids)
regweights=mass[ids]/mass[ids].sum().clamp_min(1e-8); scalar=torch.zeros(K,device=device,requires_grad=True)
def fullscalar(s): return torch.zeros(N,device=device).index_copy(0,ids,s)
def predicted(n,s):
 d=data[n]; colors=(d['raw']+fullscalar(s)[:,None]*d['dr']).clamp_min(0); return render(camcache[n],g,pipe,bg,override_color=colors)['render']
def fitloss(n,pred):
 d=data[n]; return ((pred-d['target']).square()*d['weight']).sum()/d['normalizer']
def reg(s): return A['identity_weight']*(s.square()*regweights).sum()
@torch.no_grad()
def training_score(s):
 losses=[]; on=od=pn=pd=0.; per=[]
 for n in trainnames:
  d=data[n]; pred=predicted(n,s); delta=(pred-d['old']).abs(); loss=float(fitloss(n,pred)); losses.append(loss); outside=1-d['obj']
  ons=float((delta*outside).sum()); ods=float(3*outside.sum()); pns=float((delta*d['protect']).sum()); pds=float(3*d['protect'].sum()); on+=ons; od+=ods; pn+=pns; pd+=pds
  per.append(dict(view=n,weighted_residual=loss,outside_mean_change=ons/max(1,ods),protected_mean_change=pns/max(1,pds)))
 return dict(objective=sum(losses)/len(losses)+float(reg(s)),rgb_objective=sum(losses)/len(losses),outside_mean_change=on/max(1,od),protected_mean_change=pn/max(1,pd),max_view_outside_mean_change=max(p['outside_mean_change'] for p in per),max_view_protected_mean_change=max(p['protected_mean_change'] for p in per),per_view=per)
initial=training_score(scalar.detach()); bestscore=initial['objective']; best=scalar.detach().clone(); history=[dict(step=0,**initial)]
if K and not identity:
 opt=torch.optim.Adam([scalar],lr=A['learning_rate']); order=[]
 for step in range(A['steps']):
  if not order: order=torch.randperm(len(trainnames)).tolist()
  n=trainnames[order.pop()]; opt.zero_grad(set_to_none=True); loss=fitloss(n,predicted(n,scalar))+reg(scalar)
  if not torch.isfinite(loss): raise RuntimeError('Nonfinite scalar objective')
  loss.backward(); opt.step()
  with torch.no_grad(): scalar.clamp_(0,1)
  if (step+1)%A['checkpoint_interval']==0 or step+1==A['steps']:
   score=training_score(scalar.detach()); history.append(dict(step=step+1,**score))
   if score['objective']<bestscore: bestscore=score['objective']; best=scalar.detach().clone()
# Freeze all choices before inspecting held-out cameras.
tradeoff=[]; chosen=torch.zeros_like(best); chosenscore=initial['objective']; chosenfactor=0.
for factor in [0.,.25,.5,.75,1.]:
 s=best*factor; score=training_score(s); feasible=score['max_view_outside_mean_change']<=A['max_outside_mean_change']+1e-8 and score['max_view_protected_mean_change']<=A['max_protected_mean_change']+1e-8; tradeoff.append(dict(strength=factor,feasible=bool(feasible),**score))
 if feasible and score['objective']<chosenscore: chosen=s.clone(); chosenscore=score['objective']; chosenfactor=factor
sf=fullscalar(chosen).detach(); active=sf>0; training_fitted={n:predicted(n,chosen).detach() for n in trainnames}
with torch.no_grad():
 dc_delta=originaldc[:,0]@matrix.T+(matrix@torch.full((3,),.5,device=device)+biasrgb-.5)/C0-originaldc[:,0]; rest_delta=originalrest@matrix.T-originalrest
 g._features_dc[active,0]=originaldc[active,0]+sf[active,None]*dc_delta[active]
 if rest: g._features_rest[active]=originalrest[active]+sf[active,None,None]*rest_delta[active]
 changed=(g._features_dc-originaldc).abs().amax((1,2))>0
 if rest: changed|=(g._features_rest-originalrest).abs().amax((1,2))>0
 if not torch.isfinite(g.get_features).all(): raise RuntimeError('Nonfinite transported coefficients')
 newdc=g._features_dc.clone(); newrest=g._features_rest.clone(); g._features_dc.copy_(originaldc); g._features_rest.copy_(originalrest)
 for n in list(dict.fromkeys(preview+held)): prepare(n)
 g._features_dc.copy_(newdc); g._features_rest.copy_(newrest)
reviewnames=list(dict.fromkeys(preview+held)); names=list(dict.fromkeys(trainnames+reviewnames)); before=[]; after=[]; coverage=[]; residuals=[]; targets=[]; evidence_images=[]; perview=[]
def crops(i,d,new):
 if d['obj'] is None: return []
 ed=d['ed']; dil=lambda t:F.max_pool2d(t[None],7,1,3)[0]; boundary=(dil(ed)+dil(1-ed)-1).clamp(0,1); error=(new-d['target']).abs().mean(0,keepdim=True); score=boundary*(.01+error)
 h,w=new.shape[-2:]; bh=max(16,h//4); bw=max(16,w//4); scores=F.avg_pool2d(score[None],(bh,bw),stride=1)[0,0].clone(); out=[]
 for j in range(3):
  if float(scores.max())<=0: break
  loc=int(scores.argmax()); y=loc//scores.shape[1]; x=loc%scores.shape[1]; files={}
  for key,t in [('before',d['old']),('after',new),('target',d['target'])]:
   crop=F.interpolate(t[:,y:y+bh,x:x+bw][None],scale_factor=2,mode='nearest')[0]; files[key]=save_image(crop,root/('boundary_%03d_%d_%s.png'%(i,j,key)))
  # Include the target under an ordinary image key so the shared finisher hashes it.
  out.append(dict(box_pixels=[x,y,x+bw,y+bh],enlargement=2,image=files['target'],**files)); scores[max(0,y-bh):min(scores.shape[0],y+bh),max(0,x-bw):min(scores.shape[1],x+bw)]=0
 return out
@torch.no_grad()
def metrics(delta,mask):
 if mask is None: return None
 values=delta*mask; valid=mask[0]>.01; vals=values.permute(1,2,0)[valid].amax(1)
 return dict(mask_pixels=float(mask.sum()),mean_abs_rgb_change=float(values.sum()/(3*mask.sum()).clamp_min(1e-8)),max_abs_rgb_change=float(values.max()),p99_weighted_max_channel_change=float(vals.quantile(.99)) if len(vals) else 0.,pixels_changed_over_2_255=int(((delta.amax(0)>2/255)&valid).sum()))
render_error=0.; algebra_error=0.; issues=[]
with torch.no_grad():
 for i,n in enumerate(names):
  d=data[n]; new=render(camcache[n],g,pipe,bg)['render']; delta=(new-d['old']).abs(); ed=d['ed']; base_error=(d['target']-d['old']).abs(); final_error=(d['target']-new).abs()
  if n in training_fitted: render_error=max(render_error,float((new-training_fitted[n]).abs().max()))
  if K:
   sample=ids[::max(1,K//4096)]; dirs=F.normalize(g.get_xyz[sample]-camcache[n].camera_center,dim=1,eps=1e-8); raw=eval_sh(degree,torch.cat([originaldc[sample],originalrest[sample]],1).transpose(1,2),dirs)+.5; updated=eval_sh(degree,g.get_features[sample].transpose(1,2),dirs)+.5; expected=raw+sf[sample,None]*(raw@matrix.T+biasrgb-raw); algebra_error=max(algebra_error,float((updated-expected).abs().max()))
  completion=None
  if float(ed.sum())>1e-6:
   denom=float((base_error*ed).sum()); completion=1-float((final_error*ed).sum())/denom if denom>1e-8 else None
  outside=metrics(delta,1-d['obj']) if d['obj'] is not None else None; protected=metrics(delta,d['protect'])
  entry=dict(view=n,training=n in trainnames,held_out=n in held,source_override_max_error=d['override_error'],analytic_target_completion=completion,weighted_residual=float(fitloss(n,new)) if d['obj'] is not None and float(ed.sum())>0 else None,material_pixels=metrics(delta,ed),outside_object_pixels=outside,protected_pixels=protected,unchanged_object_pixels=metrics(delta,(d['obj']-ed).clamp_min(0)) if d['obj'] is not None else None); perview.append(entry)
  reasons=[]
  if d['obj'] is None: reasons.append('no object mask: no completion/outside measurement')
  if outside and outside['max_abs_rgb_change']>.05: reasons.append('localized outside-mask change exceeds .05 RGB')
  if outside and outside['mean_abs_rgb_change']>A['max_outside_mean_change']: reasons.append('outside mean exceeds training budget; diagnostic only, no held-out rollback')
  if protected['mean_abs_rgb_change']>A['max_protected_mean_change']: reasons.append('protected mean exceeds training budget; diagnostic only, no held-out rollback')
  if reasons: issues.append(dict(view=n,reasons=reasons))
  if n in reviewnames:
   before.append(dict(view=n,held_out=n in held,image=save_image(d['old'],root/('before_%03d.png'%i)),crops=[])); after.append(dict(view=n,held_out=n in held,image=save_image(new,root/('after_%03d.png'%i)),crops=crops(i,d,new)))
   cov=render(camcache[n],g,pipe,black,override_color=torch.stack([sf,(eligible&~active).float(),torch.ones_like(sf)],1))['render']; coverage.append(save_image(cov,root/('scope_coverage_%03d.png'%i)))
   goal=(d['target']-d['old']).norm(dim=0); err=(new-d['target']).norm(dim=0); got=(new-d['old']).norm(dim=0); scale=max(float(goal.max()),1e-6); residuals.append(save_image(torch.stack([err/scale,got/scale,goal/scale]),root/('residual_coverage_%03d.png'%i)))
   targets.append(dict(view=n,image=save_image(d['target'],root/('analytic_target_%03d.png'%i)))); evidence_images.append(dict(view=n,image=save_image(ed.expand(3,-1,-1),root/('material_evidence_%03d.png'%i))))
if render_error>2e-4 or algebra_error>2e-4: raise RuntimeError('Native/SH affine-line verification failed: '+str((render_error,algebra_error)))
hashes={k:{n:sha(p) for n,p in A.get(k,{}).items()} for k in ['object_masks','material_masks','protected_masks']}; binding=dict(version=2,policy='native_residual_scalar',model_sha256=shash,cameras_sha256=chash,source_row_count=N,mask_sha256=hashes,selected_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),settings={k:v for k,v in A.items() if k not in ['_root','prepared_transport']}); signature=canonical(binding)
np.savez_compressed(root/'material_scalar_scope.npz',metadata=json.dumps(dict(signature=signature,binding=binding),sort_keys=True),scalar=sf.cpu().numpy(),eligible=eligible.cpu().numpy(),changed=changed.cpu().numpy(),source_sha256=shash,cameras_sha256=chash,material_fraction=fraction.cpu().numpy(),**{k:v.cpu().numpy() for k,v in evidence.items()})
np.savez_compressed(root/'affine_transport.npz',matrix=M,offset=bias,scope_signature=signature,source_sha256=shash,policy='original_SH + scalar * (requested_affine_SH - original_SH)')
report=dict(mode='material_affine',solver='native_residual_scalar',scope_signature=signature,training_views=trainnames,held_out_views=held,held_out_selection_uses=0,held_out_final_evaluations=1,preparation_worker_sha256=A['_preparation_worker_sha256'],image_sha256=hashes,scope_counts=dict(source_rows=N,eligible_rows=K,changed_rows=int(changed.sum()),unobserved_changed_rows=int((changed&~observed).sum()),unselected_changed_rows=int((changed&~selectedt).sum())),free_row_parameters=K,parameterization='one bounded shared affine blend scalar per eligible row; no free RGB or SH residual',initial_train=initial,history=history,training_strength_tradeoff=tradeoff,spill_budget_policy='every training view; mean RGB change; not a pixelwise guarantee',chosen_strength=chosenfactor,rolled_back_to_identity=not bool(changed.any()),native_override_to_published_max_error=render_error,directional_affine_line_max_error=algebra_error,affine_matrix=M.tolist(),affine_offset=bias.tolist(),per_view=perview,review_required=bool(issues),review_issues=issues,coverage_image_channels=dict(red='native scalar-weighted contribution',green='eligible zero-scalar contribution',blue='total alpha'),residual_image_channels=dict(red='remaining analytic-target RGB norm',green='actual RGB change norm',blue='desired RGB change norm'),validation_status='single frozen held-out analytic-target and preservation evaluation; no semantic quality proof',limitations=['Caller masks/colors are evidence, not guaranteed semantic identity.','Desaturated highlights may remain unsupported; broad hue-only matching can contaminate neutral materials and is not used.','Analytic pixel targets approximate layer isolation and can mix unchanged layers.','A scalar cannot spatially split a Gaussian crossing material boundaries.','Per-view mean spill budgets do not constrain every boundary pixel or generalize automatically to held-out cameras.','Unobserved or insufficiently material-evidenced rows remain source-exact.','Affine-line SH transport is exact before nonlinear native clipping.','Compatible hash-verified confident-tool common runtime required.'])
finish(report,changed,dict(scope=str(root/'material_scalar_scope.npz'),row_evidence=str(root/'material_scalar_scope.npz'),transport=str(root/'affine_transport.npz')),dict(before=before,after=after,coverage=coverage,residuals=residuals,analytic_targets=targets,material_evidence=evidence_images),True)
'''
def _sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def _run_material_residual(arguments,ctx):
 a=dict(RESIDUAL_DEFAULTS); a.update(arguments); a['mode']='material_affine'
 if 'prepared_transport' in a:
  reportpath=Path(a['prepared_transport']); report=json.loads(reportpath.read_text())
 else:
  keys=['model','cameras','gaussian_repo','python','cuda_device','target_reference','train_views','held_out_views','object_masks','material_masks','protected_masks','source_colors','appearance_indices','resolution','background','seed','color_metric','color_tolerance','min_source_intensity','max_affine_gain','max_affine_offset']
  prep={k:a[k] for k in keys if k in a}; prep.update(mode='material_affine',affine=a['affine'],strength=0,preview_views=[],diagnose_all_cameras=False); result=_run_confident(prep,ctx); reportpath=Path(result['report']); report=json.loads(reportpath.read_text())
 if report.get('mode')!='material_affine' or report.get('input_sha256')!=a['target_reference']['model_sha256'] or report.get('camera_sha256')!=a['target_reference']['cameras_sha256']: raise ValueError('Prepared runtime must match source/cameras and material_affine mode')
 workerpath=reportpath.parent/'worker.py'
 if not workerpath.is_file() or _sha(workerpath)!=report.get('worker_sha256'): raise ValueError('Prepared worker integrity mismatch')
 text=workerpath.read_text(); tree=ast.parse(text); helper=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_views'),None)
 if helper is None: raise ValueError('Unsupported common runtime ABI')
 prefix=''.join(text.splitlines(keepends=True)[:helper.end_lineno]); parsed=ast.parse(prefix); functions={n.name for n in parsed.body if isinstance(n,ast.FunctionDef)}
 if not {'sha','canonical','camera','image','native_contributions','serialize','finish','validate_views','save_image'}.issubset(functions): raise ValueError('Incomplete common runtime ABI')
 root=Path(ctx.path('material_affine_residual')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); a['_preparation_worker_sha256']=_sha(workerpath); (root/'config.json').write_text(json.dumps(a,allow_nan=False)); (root/'worker.py').write_text(prefix+'\n'+SOLVER); env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4')
 if 'cuda_device' in a: env['CUDA_VISIBLE_DEVICES']=str(a['cuda_device'])
 log=root/'fit.log'
 with log.open('w') as f: p=subprocess.run([ctx.resources['gaussian_python'],str(root/'worker.py'),str(root/'config.json')],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=3600)
 if p.returncode: raise RuntimeError('Native scalar residual fit failed: '+str(log)+'\n'+log.read_text()[-7000:])
 return json.loads((root/'result.json').read_text())


def run(arguments,ctx):
    a=dict(arguments)
    if a.get("mode")=="material_affine_residual":
        a.pop("mode")
        return _run_material_residual(a,ctx)
    return _run_confident(a,ctx)
