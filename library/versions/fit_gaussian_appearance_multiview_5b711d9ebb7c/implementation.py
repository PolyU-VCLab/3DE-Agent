import json, os, subprocess, sys
from pathlib import Path
WORKER = r'''
import json, sys, math, shutil, hashlib, time
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData
import torch
from torch.nn import functional as F
from types import SimpleNamespace
A=json.load(open(sys.argv[1])); root=Path(A['_root']); sys.path.insert(0,A['gaussian_repo'])
from scene.gaussian_model import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2,getProjectionMatrix
from gaussian_renderer import render
if not torch.cuda.is_available(): raise ValueError('CUDA renderer required')
torch.manual_seed(A.get('seed',7)); torch.set_num_threads(4)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def plypath(p):
 p=Path(p)
 if p.is_file(): return p
 fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not fs: raise ValueError('Missing Gaussian PLY')
 return max(fs,key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
def fields(v,prefix): return sorted([k for k in v.dtype.names if k.startswith(prefix)],key=lambda k:int(k.rsplit('_',1)[1]))
def require(ok,message):
 if not ok: raise ValueError(message)
def tensor(x): return torch.as_tensor(x,dtype=torch.float32,device='cuda')
src=plypath(A['model']); sourcehash=sha(src); camhash=sha(A['cameras'])
require(sourcehash==A['target_reference']['model_sha256'] and camhash==A['target_reference']['cameras_sha256'],'Target geometry/camera reference does not match current input')
ply=PlyData.read(src); v=ply['vertex'].data; N=len(v); dc=fields(v,'f_dc_'); rest=fields(v,'f_rest_'); coeffs=len(rest)//3+1; degree=round(math.sqrt(coeffs)-1)
require(len(dc)==3 and len(rest) in [0,9,24,45] and degree<=3,'Expected standard Gaussian SH degree 0..3')
with open(src,'rb') as f:
 first=None; binary=False
 while True:
  line=f.readline(); require(bool(line),'Truncated PLY'); t=line.decode('ascii').split()
  if t and t[0]=='format': binary=t[1].startswith('binary_')
  if t and t[0]=='element' and first is None: first=t[1]
  if t and t[0]=='end_header': offset=f.tell(); break
require(first=='vertex' and binary and all(v.dtype[k].kind!='O' for k in v.dtype.names),'Binary scalar vertex-first Gaussian PLY required')
S=A.get('spatial_reference'); spatial=S is not None
require(('targets' in A)!=spatial,'Choose targets or spatial_reference, not both')
if spatial: require('appearance_scope' in A and not any(k in A for k in ['appearance_indices','target_masks','validation_targets']),'Spatial mode requires only appearance_scope and its own masks')
lookup={c['img_name']:c for c in json.load(open(A['cameras']))}; trainnames=list(S['train_views'] if spatial else A['targets']); held=A['held_out_views']; preview=A.get('preview_views',trainnames[:2]); vals=A.get('validation_targets',{})
require(len(trainnames)>=2 and len(set(trainnames))==len(trainnames),'At least two distinct training views required')
require(len(held)>0 and len(set(held))==len(held) and not set(held)&set(trainnames),'Held-out views must be unique and disjoint from training')
require(set(vals).issubset(held),'Validation targets must be held out'); require(all(n in lookup for n in trainnames+held+preview),'Unregistered camera')
if spatial: require(set(preview).issubset(set(trainnames+held)),'Spatial previews must be training or held-out views')
selected=np.ones(N,bool); scope=A.get('appearance_scope')
if scope:
 require(scope['model_sha256']==sourcehash and scope['row_count']==N,'Appearance scope is stale or references a different row set'); require('appearance_indices' not in A,'Do not provide two appearance scopes')
x=scope['indices'] if scope else A.get('appearance_indices')
if x is not None:
 if isinstance(x,str):
  loaded=np.load(x,allow_pickle=False)
  if isinstance(loaded,np.lib.npyio.NpzFile):
   with loaded: x=loaded['indices'].copy()
  else: x=loaded
 x=np.asarray(x); selected=np.zeros(N,bool)
 if x.dtype==bool:
  require(x.shape==(N,),'Boolean appearance mask must match current rows'); selected=x.copy()
 else:
  require(x.ndim==1 and (not len(x) or (np.issubdtype(x.dtype,np.integer) and x.min()>=0 and x.max()<N)),'Invalid current row appearance indices'); selected[x.astype('int64')]=True
require(selected.any(),'Empty appearance selection'); ix=np.where(selected)[0]
g=GaussianModel(degree); g.load_ply(str(src)); g.active_sh_degree=degree
for p in [g._xyz,g._scaling,g._rotation,g._opacity]: p.requires_grad_(False)
originaldc=g._features_dc.detach().clone(); originalrest=g._features_rest.detach().clone(); mask=torch.tensor(selected,device='cuda'); trained_degree=min(A.get('train_sh_degree',2),degree); trained_coeff=(trained_degree+1)**2-1
pipe=SimpleNamespace(debug=False,antialiasing=False,compute_cov3D_python=False,convert_SHs_python=False); bg=tensor(A.get('background',[0,0,0])); black=torch.zeros_like(bg); resolution=A.get('resolution',600)
def camera(name):
 c=lookup[name]; R=np.asarray(c['rotation'],float); C=np.asarray(c['position'],float)
 require(np.isfinite(R).all() and np.isfinite(C).all() and np.allclose(R.T@R,np.eye(3),atol=1e-4) and np.linalg.det(R)>0,'Invalid camera C2W pose'); require(min(c['width'],c['height'],c['fx'],c['fy'])>0,'Invalid intrinsics')
 ratio=resolution/max(c['width'],c['height']); w=max(1,round(c['width']*ratio)); h=max(1,round(c['height']*ratio)); fx=2*math.atan(c['width']/(2*c['fx'])); fy=2*math.atan(c['height']/(2*c['fy'])); view=tensor(getWorld2View2(R,-R.T@C)).T; proj=getProjectionMatrix(.01,100,fx,fy)
 proj[0,2]=2*c.get('cx',c['width']/2)/c['width']-1; proj[1,2]=2*c.get('cy',c['height']/2)/c['height']-1; proj=proj.T.cuda(); return MiniCam(w,h,fy,fx,.01,100,view,view@proj)
camcache={n:camera(n) for n in set(trainnames+held+preview)}
def image(path,c,maskimage=False):
 im=Image.open(path).convert('L' if maskimage else 'RGB'); w,h=c.image_width,c.image_height; require(abs(im.width/im.height-w/h)<.01,'Target/mask aspect mismatch; implicit cropping is forbidden'); im=im.resize((w,h),Image.Resampling.NEAREST if maskimage else Image.Resampling.LANCZOS); t=tensor(np.asarray(im).copy())/255; return t[None] if maskimage else t.permute(2,0,1)
def saveimage(t,path):
 ar=t.detach().clamp(0,1).cpu().numpy()
 if ar.ndim==3: ar=ar.transpose(1,2,0)
 if ar.ndim==3 and ar.shape[2]==1: ar=ar[:,:,0]
 Image.fromarray(np.uint8(np.round(ar*255))).save(path); return str(path)
def blur(t,r=2): return F.avg_pool2d(F.pad(t[None],(r,r,r,r),mode='replicate'),2*r+1,1)[0]
def linear(rgb): return torch.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055).clamp_min(0)**2.4)
def encode(rgb): return torch.where(rgb<=.0031308,12.92*rgb,1.055*rgb.clamp_min(0)**(1/2.4)-.055)
M1=tensor([[.4122214708,.5363325363,.0514459929],[.2119034982,.6806995451,.1073969566],[.0883024619,.2817188376,.6299787005]])
M2=tensor([[.2104542553,.793617785,-.0040720468],[1.9779984951,-2.428592205,.4505937099],[.0259040371,.7827717662,-.808675766]])
I1=torch.linalg.inv(M1); I2=torch.linalg.inv(M2)
def lab(rgb):
 x=torch.einsum('ij,j...->i...',M1,linear(rgb)); x=torch.sign(x)*x.abs().clamp_min(1e-12)**(1/3); return torch.einsum('ij,j...->i...',M2,x)
def unlab(x): return torch.einsum('ij,j...->i...',I1,torch.einsum('ij,j...->i...',I2,x)**3)
def compress(L,ab):
 lo=torch.zeros_like(L); hi=torch.ones_like(L)
 for unused in range(14):
  mid=(lo+hi)/2; rgb=unlab(torch.cat([L,ab*mid],0)); good=((rgb>=-1e-6)&(rgb<=1+1e-6)).all(0,keepdim=True); lo=torch.where(good,mid,lo); hi=torch.where(good,hi,mid)
 return encode(unlab(torch.cat([L,ab*lo],0)).clamp(0,1)),lo
def chromaticity(rgb):
 total=rgb.sum(0,keepdim=True); return torch.where(total>1e-6,rgb/total.clamp_min(1e-6),torch.ones_like(rgb)/3)
def smooth(x):
 x=x.clamp(0,1); return x*x*(3-2*x)
if spatial:
 requiredviews=set(trainnames+held); require(requiredviews.issubset(S['object_masks']),'Object masks must cover every training and held-out view')
 for key in ['object_masks','material_masks','protected_masks','detail_regions']: require(set(S.get(key,{})).issubset(requiredviews),'Unknown '+key+' view')
 axis=tensor(S['world_axis']); require(bool(torch.isfinite(axis).all()) and float(axis.norm())>1e-8,'Nonzero finite world_axis required'); axis=axis/axis.norm(); origin=tensor(S.get('world_origin',[0,0,0])); require(bool(torch.isfinite(origin).all()),'Finite world_origin required'); low,high=S['interval']; require(np.isfinite([low,high]).all() and high>low,'Increasing finite interval required')
 if 'palette_rgb' in S:
  require('reference_image' not in S,'Choose palette or reference line'); palette=tensor(S['palette_rgb']).T
 else:
  require('reference_image' in S and 'reference_line' in S,'Supply palette or reference image line'); ref=tensor(np.asarray(Image.open(S['reference_image']).convert('RGB')).copy()).permute(2,0,1)/255; line=tensor(S['reference_line']); require(float((line[1]-line[0]).norm())>1e-6,'Reference line must have distinct endpoints'); t=torch.linspace(0,1,S.get('palette_samples',256),device='cuda'); xy=line[0,None]+t[:,None]*(line[1]-line[0])[None]; direction=line[1]-line[0]; perp=torch.stack([-direction[1],direction[0]])/direction.norm(); shifts=torch.linspace(-.5,.5,9,device='cuda')*S.get('reference_band_width',.01); grid=xy[None]+shifts[:,None,None]*perp[None,None]; grid=(grid.clamp(0,1)*2-1)[None]; palette=F.grid_sample(ref[None],grid,mode='bilinear',padding_mode='border',align_corners=True)[0].median(1).values
 require(palette.ndim==2 and palette.shape[0]==3 and palette.shape[1]>=2 and bool(torch.isfinite(palette).all()) and float(palette.min())>=0 and float(palette.max())<=1,'Invalid RGB palette'); palette_lab=lab(palette); saveimage(palette[:,:,None].expand(-1,-1,24).transpose(1,2),root/'sampled_palette.png'); source_chroma=chromaticity(linear(tensor(S['source_palette_rgb']).T)) if S.get('source_palette_rgb') is not None else None
else: require(set(A.get('target_masks',{})).issubset(trainnames),'Target masks must name training views')
@torch.no_grad()
def native_source(n): return render(camcache[n],g,pipe,bg)['render'].detach().clone()
@torch.no_grad()
def build_target(n,source):
 c=camcache[n]; h,w=c.image_height,c.image_width; meta=lookup[n]; R=tensor(meta['rotation']); C=tensor(meta['position']); obj=image(S['object_masks'][n],c,True); protected=image(S['protected_masks'][n],c,True) if n in S.get('protected_masks',{}) else torch.zeros_like(obj); require(float(obj.sum())>=1,'Empty object mask '+n)
 # Normalized native z moments avoid RGB clamping and inverse-depth API ambiguity.
 zrow=((g.get_xyz-C)@R)[:,2]; zscale=max(float(zrow.clamp_min(0).max()),1e-4); zn=zrow.clamp_min(0)/zscale; aux=render(c,g,pipe,black,override_color=torch.stack([zn,zn.square(),torch.ones_like(zn)],1))['render']; alpha=aux[2:3]; depth=aux[:1]/alpha.clamp_min(1e-6)*zscale; variance=(aux[1:2]/alpha.clamp_min(1e-6)*zscale*zscale-depth.square()).clamp_min(0); relstd=variance.sqrt()/depth.clamp_min(1e-6); coverage=render(c,g,pipe,black,override_color=mask.float()[:,None].expand(-1,3).contiguous())['render'][:1]
 yy,xx=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij'); sx=w/meta['width']; sy=h/meta['height']; fx=meta['fx']*sx; fy=meta['fy']*sy; cx=meta.get('cx',meta['width']/2)*sx; cy=meta.get('cy',meta['height']/2)*sy
 # Native ndc2Pix(v,S)=((v+1)*S-1)/2: integer pixel centers need +0.5.
 xyzcam=torch.stack([(xx+.5-cx)/fx,(yy+.5-cy)/fy,torch.ones_like(xx)],0)*depth; world=torch.einsum('ij,jhw->ihw',R,xyzcam)+C[:,None,None]; coordinate=((world-origin[:,None,None])*axis[:,None,None]).sum(0); t=((coordinate-low)/(high-low)).clamp(0,1); u=t*(palette.shape[1]-1); idx=u.floor().long(); nxt=(idx+1).clamp_max(palette.shape[1]-1); frac=u-idx; targetlab=palette_lab[:,idx]*(1-frac)+palette_lab[:,nxt]*frac; sourceLab=lab(source); L=sourceLab[:1]; material=torch.ones_like(obj)
 if source_chroma is not None:
  rgb=chromaticity(linear(source)); distance=((rgb[:,None]-source_chroma[:,:,None,None]).square().sum(0)).sqrt().min(0).values[None]; tol=S.get('source_chroma_tolerance',.16); soft=S.get('source_chroma_softness',.06); material=smooth((tol+soft-distance)/soft); material*=smooth((L-S.get('minimum_source_lightness',.03))/.03)
 if n in S.get('material_masks',{}): material*=image(S['material_masks'][n],c,True)
 depthgood=(alpha>=S.get('minimum_alpha',.95))&(depth>0)&torch.isfinite(depth)&(relstd<=S.get('maximum_depth_relative_std',.08)); contribution=smooth((coverage-S.get('minimum_scope_contribution',.05))/.15); edit=obj*material*(1-protected)*depthgood.float()*contribution; require(float(edit.sum())>=1,'No valid scoped material/depth coverage for '+n)
 base=blur(L,S.get('detail_radius',2)); newL=base+(L-base)*S.get('detail_gain',1); newL+=S.get('shadow_lift',.02)*(1-base).square(); mix=S.get('palette_lightness_mix',0); newL=newL*(1-mix)+targetlab[:1]*mix; delta=S.get('maximum_lightness_change',.06); newL=torch.minimum(torch.maximum(newL,L-delta),L+delta).clamp(.001,.999); colored,gamut=compress(newL,targetlab[1:]*S.get('chroma_scale',1)); target=source*(1-edit)+colored*edit; require(bool(torch.isfinite(target).all()),'Nonfinite analytic target'); stem='view_%03d'%(list(dict.fromkeys(trainnames+held)).index(n)); paths={}
 for label,value in [('source',source),('target',target),('object',obj),('material',material),('protected',protected),('edit',edit),('coverage',coverage),('depth_valid',depthgood.float()),('gamut_chroma_scale',gamut)]: paths[label]=saveimage(value,root/(stem+'_'+label+'.png'))
 dp=root/(stem+'_camera_z.npz'); np.savez_compressed(dp,camera_z=depth.cpu().numpy()[0],relative_std=relstd.cpu().numpy()[0],alpha=alpha.cpu().numpy()[0],coordinate=coordinate.cpu().numpy(),model_sha256=sourcehash,cameras_sha256=camhash); paths['registered_depth']=str(dp); sel=edit[0]>.1; diag={'image_size':[w,h],'object_pixels':float(obj.sum()),'material_pixels':float((obj*material).sum()),'edit_pixels':float(edit.sum()),'object_edit_fraction':float(edit.sum()/obj.sum()),'valid_depth_fraction':float((obj*depthgood).sum()/obj.sum()),'mean_chroma_gamut_scale':float(gamut[0][sel].mean()),'mean_abs_lightness_change':float((newL-L).abs()[0][sel].mean()),'max_unblended_lightness_change':float((lab(colored)[:1]-L).abs()[0][sel].max()),'paths':paths}; return {'source':source,'target':target.detach(),'edit':edit.detach(),'object':obj,'material':material,'protected':protected,'diagnostics':diag}
train={}; records={}; masks={}; source_train={n:native_source(n) for n in trainnames}; valid={}
if spatial:
 for n in trainnames: records[n]=build_target(n,source_train[n]); train[n]=records[n]['target']; masks[n]=records[n]['edit']
else:
 train={n:image(p,camcache[n]) for n,p in A['targets'].items()}; masks={n:image(p,camcache[n],True) for n,p in A.get('target_masks',{}).items()}
 for n,m in masks.items(): require(float(m.sum())>=1,'Empty target weight mask '+n)
def weighted(diff,m): return (diff*m).sum()/(m.sum()*diff.shape[0]).clamp_min(1)
def loss_for(o,t,n):
 m=masks.get(n,torch.ones_like(t[:1])); l1=weighted((o-t).abs(),m); r=S.get('detail_radius',2) if spatial else 2; high=weighted(((o-blur(o,r))-(t-blur(t,r))).abs(),m); objective=l1+A.get('high_frequency_weight',.25)*high
 if spatial:
  rec=records[n]; d=(o-rec['source']).abs(); objective+=S.get('outside_weight',1)*weighted(d,1-m)+S.get('protected_weight',4)*weighted(d,rec['protected'])
 return objective,l1
@torch.no_grad()
def evaluate(targets): return {n:float((render(camcache[n],g,pipe,bg)['render']-t).abs().mean()) for n,t in targets.items()}
@torch.no_grad()
def snapshot(): return (g._features_dc[mask].detach().clone(),g._features_rest[mask,:trained_coeff].detach().clone())
@torch.no_grad()
def install(state,strength=1):
 g._features_dc.copy_(originaldc); g._features_rest.copy_(originalrest)
 if state is not None:
  g._features_dc[mask]=originaldc[mask]+strength*(state[0]-originaldc[mask]); g._features_rest[mask,:trained_coeff]=originalrest[mask,:trained_coeff]+strength*(state[1]-originalrest[mask,:trained_coeff])
@torch.no_grad()
def gate_measure(o,rec):
 diff=(o-rec['source']).abs(); pixel=diff.mean(0); outside=rec['edit'][0]<=.001; prot=rec['protected'][0]>.5; om=float(pixel[outside].mean()) if outside.any() else 0.; op=float(torch.quantile(diff[:,outside].flatten(),.99)) if outside.any() else 0.; pm=float(pixel[prot].mean()) if prot.any() else 0.; px=float(diff[:,prot].max()) if prot.any() else 0.; passed=om<=S.get('outside_mae_limit',.006) and op<=S.get('outside_p99_limit',.03) and pm<=S.get('protected_mae_limit',.004) and px<=S.get('protected_max_limit',.04); return {'outside_mae':om,'outside_p99':op,'protected_mae':pm,'protected_max':px,'outside_pixels':int(outside.sum()),'protected_pixels':int(prot.sum()),'passed':bool(passed)}
@torch.no_grad()
def train_measure():
 errors={}; gates={}; safe=True
 for n in trainnames:
  o=render(camcache[n],g,pipe,bg)['render']; m=masks.get(n,torch.ones_like(o[:1])); errors[n]=float(weighted((o-train[n]).abs(),m))
  if spatial: gates[n]=gate_measure(o,records[n]); safe=safe and gates[n]['passed']
 return float(np.mean(list(errors.values()))),errors,gates,safe
initial=evaluate(train); initialscore,initialmasked,initialgates,unused=train_measure(); best_score=initialscore; best_state=None; best_step=0; best_strength=0.; selection_history=[]; history=[]; initialization={'method':'none'}
opt=torch.optim.Adam([{'params':[g._features_dc],'lr':A.get('dc_learning_rate',.02)},{'params':[g._features_rest],'lr':A.get('sh_learning_rate',.001)}],eps=1e-8); steps=A.get('steps',500); started=time.monotonic(); interval=S.get('checkpoint_every',max(1,steps//8)) if spatial else steps
if spatial:
 # Native SH clamps can otherwise give permanently zero channel gradients.
 # This initialization has no reference/target hue: only a small positive shader floor.
 from utils.sh_utils import eval_sh
 floor=torch.full((int(mask.sum()),3),float('inf'),device='cuda'); observed=torch.zeros(int(mask.sum()),device='cuda',dtype=torch.bool)
 with torch.no_grad(): sh=g.get_features[mask].transpose(1,2).contiguous()
 for n in trainnames:
  # The derivative of neutral override-color compositing measures actual row contribution,
  # unlike a frustum/radius visibility test which includes fully occluded rows.
  with torch.enable_grad():
   probe=torch.full((N,3),.5,dtype=torch.float32,device='cuda',requires_grad=True); probe_image=render(camcache[n],g,pipe,black,override_color=probe)['render']; weights=torch.autograd.grad(probe_image.sum(),probe)[0]; contributes=weights.abs().sum(1)[mask]>1e-10
  with torch.no_grad():
   d=g.get_xyz[mask]-camcache[n].camera_center[None]; d=d/d.norm(dim=1,keepdim=True).clamp_min(1e-8); raw=eval_sh(degree,sh,d)+.5; floor=torch.minimum(floor,torch.where(contributes[:,None],raw,torch.full_like(raw,float('inf')))); observed|=contributes
  del probe,probe_image,weights
 with torch.no_grad():
  boost=torch.where(torch.isfinite(floor),(.01-floor).clamp_min(0),torch.zeros_like(floor))/.28209479177387814; require(bool(torch.isfinite(boost).all()),'Nonfinite gradient initialization'); g._features_dc[mask]=g._features_dc[mask]+boost[:,None,:]; initialization={'method':'native_contributing_rows_shader_floor','shader_floor':.01,'observed_authorized_rows':int(observed.sum()),'unobserved_authorized_rows':int((~observed).sum()),'unlocked_channels':int((boost>0).sum()),'maximum_rgb_floor_lift':float(boost.max()*.28209479177387814),'target_independent':True,'training_views_only':True}
 del floor,sh,boost
for step in range(steps):
 n=trainnames[int(torch.randint(len(trainnames),()).item())]; opt.zero_grad(set_to_none=True); o=render(camcache[n],g,pipe,bg)['render']; loss,l1=loss_for(o,train[n],n); prior=(g._features_dc[mask]-originaldc[mask]).square().mean()
 if trained_coeff: prior=prior+(g._features_rest[mask,:trained_coeff]-originalrest[mask,:trained_coeff]).square().mean()
 loss=loss+A.get('prior_weight',.004)*prior; require(bool(torch.isfinite(loss)),'Nonfinite appearance objective'); loss.backward()
 if g._features_dc.grad is not None: g._features_dc.grad[~mask]=0
 if g._features_rest.grad is not None: g._features_rest.grad[~mask]=0; g._features_rest.grad[:,trained_coeff:]=0
 opt.step()
 with torch.no_grad():
  g._features_dc[~mask]=originaldc[~mask]; g._features_rest[~mask]=originalrest[~mask]; g._features_rest[:,trained_coeff:]=originalrest[:,trained_coeff:]
 if step%max(1,steps//20)==0 or step==steps-1: history.append({'step':step+1,'view':n,'objective':float(loss),'l1':float(l1)})
 if spatial and ((step+1)%interval==0 or step==steps-1):
  state=snapshot()
  for strength in sorted(S.get('strengths',[1,.75,.5,.25]),reverse=True):
   install(state,strength); score,errors,gates,passed=train_measure(); selection_history.append({'step':step+1,'strength':strength,'masked_train_l1':errors,'gates':gates,'passed':bool(passed)})
   if passed and score<best_score-1e-7: best_score=score; best_state=snapshot(); best_step=step+1; best_strength=strength
  install(state)
if spatial: install(best_state)
final=evaluate(train); score,finalmasked,finalgates,passed=train_measure(); fitting_seconds=time.monotonic()-started
if spatial: require(passed,'Selected checkpoint unexpectedly failed preservation gates')
# Decision is frozen before any held-out render/target evaluation.
chosen=snapshot(); final_train={n:native_source(n) for n in trainnames}; install(None); held_source={n:native_source(n) for n in held}; validation_before={}; heldrecords={}
if spatial:
 for n in held: heldrecords[n]=build_target(n,held_source[n]); valid[n]=heldrecords[n]['target']; validation_before[n]=float((held_source[n]-valid[n]).abs().mean())
else:
 valid={n:image(p,camcache[n]) for n,p in vals.items()}; validation_before={n:float((held_source[n]-t).abs().mean()) for n,t in valid.items()}
install(chosen); held_final={n:native_source(n) for n in held}; validation_after={n:float((held_final[n]-t).abs().mean()) for n,t in valid.items()}; heldgates={n:gate_measure(held_final[n],heldrecords[n]) for n in held} if spatial else {}; prebefore=[]; preafter=[]; crops=[]; detail_metrics={}
for i,n in enumerate(dict.fromkeys(preview+held)):
 before=held_source[n] if n in held else source_train.get(n); after=held_final[n] if n in held else final_train.get(n)
 if before is None: install(None); before=native_source(n); install(chosen); after=native_source(n)
 prebefore.append({'view':n,'held_out':n in held,'image':saveimage(before,root/('before_%03d.png'%i))}); preafter.append({'view':n,'held_out':n in held,'image':saveimage(after,root/('after_%03d.png'%i))})
for i,n in enumerate(trainnames+held):
 before=source_train[n] if n in trainnames else held_source[n]; after=final_train[n] if n in trainnames else held_final[n]; target=train[n] if n in trainnames else valid.get(n,before); h,w=before.shape[1:]
 if spatial:
  rec=records[n] if n in trainnames else heldrecords[n]; edit=rec['edit']; Lb=lab(before)[:1]; La=lab(after)[:1]; hp=Lb-blur(Lb,S.get('detail_radius',2)); hpa=La-blur(La,S.get('detail_radius',2)); e=edit>.5
  if e.any():
   x=hp[e]; y=hpa[e]; corr=((x-x.mean())*(y-y.mean())).sum()/(((x-x.mean()).square().sum()*(y-y.mean()).square().sum()).sqrt().clamp_min(1e-8)); detail_metrics[n]={'lightness_highpass_correlation':float(corr),'lightness_highpass_mae':float((x-y).abs().mean())}
  region=S.get('detail_regions',{}).get(n)
  if region:
   x0,y0,x1,y1=region; require(x1>x0 and y1>y0,'Detail region must have positive area'); box=[int(x0*w),int(y0*h),max(int(x1*w),int(x0*w)+1),max(int(y1*h),int(y0*h)+1)]
  else:
   energy=blur(hp.abs()*edit,max(1,min(h,w)//30))[0]; k=int(energy.argmax()); yy,xx=divmod(k,w); cw=max(16,w//3); ch=max(16,h//3); x0=max(0,min(w-cw,xx-cw//2)); y0=max(0,min(h-ch,yy-ch//2)); box=[x0,y0,x0+cw,y0+ch]
 else: box=[0,0,w,h]
 x0,y0,x1,y1=box; trip=torch.cat([before[:,y0:y1,x0:x1],target[:,y0:y1,x0:x1],after[:,y0:y1,x0:x1]],2); path=saveimage(trip,root/('detail_%03d.png'%i)); crops.append({'view':n,'held_out':n in held,'box_xyxy':box,'order':['source','target','final'],'image':path})
# Patch only authorized SH fields in a byte copy of the original container.
out=root/'model'; out.mkdir(parents=True,exist_ok=True); source=Path(A['model'])
if source.is_dir():
 for f in source.iterdir():
  if f.is_file() and f.suffix!='.ply': shutil.copy2(f,out/f.name)
pp=out/'point_cloud/iteration_1/point_cloud.ply'; pp.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,pp); shutil.copy2(A['cameras'],out/'cameras.json')
if not (out/'cfg_args').exists(): (out/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(out)))
dcvals=g._features_dc.detach().cpu().numpy()[:,0,:]; rv=g._features_rest.detach().cpu().numpy().transpose(0,2,1).reshape(N,3*(coeffs-1)); require(np.isfinite(dcvals).all() and np.isfinite(rv).all(),'Nonfinite fitted SH'); written=np.memmap(pp,dtype=v.dtype,mode='r+',offset=offset,shape=(N,))
for j,k in enumerate(dc): written[k][ix]=dcvals[ix,j]
restper=coeffs-1; changedfields=list(dc)
for channel in range(3):
 for j in range(trained_coeff):
  k=rest[channel*restper+j]; written[k][ix]=rv[ix,channel*restper+j]; changedfields.append(k)
written.flush(); del written; check=PlyData.read(pp)['vertex'].data; unchanged=True; unselected=True
for k in v.dtype.names:
 if k not in changedfields: unchanged &= v[k].tobytes()==check[k].tobytes()
for rowstart in range(0,N,100000):
 sl=slice(rowstart,min(rowstart+100000,N)); keep=~selected[sl]; unselected &= v[sl][keep].tobytes()==check[sl][keep].tobytes()
with open(src,'rb') as f: original_header=f.read(offset)
with open(pp,'rb') as f: header_exact=f.read(offset)==original_header
require(unchanged and unselected and header_exact and len(check)==N and pp.stat().st_size==src.stat().st_size and sha(out/'cameras.json')==camhash and sha(A['cameras'])==camhash and sha(src)==sourcehash,'Frozen field/camera/input preservation failed'); np.savez_compressed(root/'provenance.npz',indices=ix,source_row_count=N,trained_sh_degree=trained_degree,source_sha256=sourcehash,camera_sha256=camhash)
report={'mode':'spatial_reference' if spatial else 'targets','input_sha256':sourcehash,'output_sha256':sha(pp),'camera_sha256':camhash,'target_reference':A['target_reference'],'source_row_count':N,'authorized_rows':int(selected.sum()),'steps':steps,'seconds':fitting_seconds,'initialization':initialization,'training_views':trainnames,'held_out_views':held,'initial_train_l1':initial,'final_train_l1':final,'initial_masked_train_l1':initialmasked,'final_masked_train_l1':finalmasked,'held_out_l1_before':validation_before,'held_out_l1_after':validation_after,'held_out_used_for_selection':False,'held_out_preservation_report_only':heldgates,'history':history,'selection_history':selection_history,'selected_step':best_step if spatial else steps,'selected_strength':best_strength if spatial else 1,'rolled_back_to_source':bool(spatial and best_state is None),'final_training_gates':finalgates,'spatial_mapping':{'unit_world_axis':axis.cpu().tolist(),'world_origin':origin.cpu().tolist(),'interval':[low,high],'pixel_center_convention':'native ndc2Pix; backprojection uses pixel+0.5'} if spatial else None,'target_diagnostics':{n:r['diagnostics'] for n,r in {**records,**heldrecords}.items()},'detail_metrics':detail_metrics,'all_nontrained_fields_byte_exact':bool(unchanged),'unselected_rows_byte_exact':bool(unselected),'camera_bytes_exact':True,'ply_header_and_length_exact':bool(header_exact),'geometry_opacity_row_count_unchanged':True,'trained_sh_degree':trained_degree,'source_sh_degree':degree,'limitations':['Masks and runtime axis/interval require review; hashes establish provenance, not semantic correctness.','Native alpha-normalized expected camera-z rejects mixed surfaces by alpha/variance but cannot perfectly disambiguate them.','Finite SH and inconsistent targets can limit chroma transfer or blur directional detail. Strict preservation gates can underpaint sparse training coverage.','Training render gates do not certify unseen views. Held-out evaluation is report-only and never tunes or rolls back the selected result.']}; json.dump(report,open(root/'report.json','w'),indent=2); result={'model':str(out),'point_cloud':str(pp),'cameras':str(out/'cameras.json'),'report':str(root/'report.json'),'provenance':str(root/'provenance.npz'),'metrics':report,'previews':{'before':prebefore,'after':preafter},'detail_crops':crops,'images':[x['image'] for x in preafter]}; json.dump(result,open(root/'result.json','w'),indent=2)
'''
def run(arguments,ctx):
 a=dict(arguments); root=Path(ctx.path('appearance_fit')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); cfg=root/'config.json'; cfg.write_text(json.dumps(a)); worker=Path(ctx.path('appearance_fit_worker.py')); worker.write_text(WORKER); env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4'); log=root/'fit.log'
 with log.open('w') as f: p=subprocess.run([ctx.resources['gaussian_python'],str(worker),str(cfg)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=3600)
 if p.returncode: raise RuntimeError('Appearance fit failed: '+str(log)+'\n'+log.read_text()[-6000:])
 return json.loads((root/'result.json').read_text())
