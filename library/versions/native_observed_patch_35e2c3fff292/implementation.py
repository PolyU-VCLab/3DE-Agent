import json,os,subprocess,math,shutil,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from plyfile import PlyData,PlyElement
from scipy.spatial import ConvexHull
from scipy.ndimage import binary_dilation

GPU=r'''
import sys,json,math
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData
from argparse import ArgumentParser
cfg=json.load(open(sys.argv[1]));sys.path.insert(0,cfg['repo'])
import torch
from arguments import PipelineParams
from gaussian_renderer import GaussianModel,render
from scene.cameras import Camera
torch.set_num_threads(1)
v=PlyData.read(cfg['ply'])['vertex'].data;rest=sum(k.startswith('f_rest_') for k in v.dtype.names);degree=int(round(math.sqrt(rest/3+1)-1))
pc=GaussianModel(degree);pc.load_ply(cfg['ply']);pc.active_sh_degree=degree
for key in ['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']:getattr(pc,key).requires_grad_(False)
parser=ArgumentParser(add_help=False);pipe=PipelineParams(parser).extract(parser.parse_args([]));bg=torch.zeros(3,device='cuda');root=Path(cfg['out']);root.mkdir(parents=True,exist_ok=True)
cams={c['img_name']:c for c in json.load(open(cfg['cameras']))}
for j,name in enumerate(cfg['views']):
 c=cams[name];W0,H0=c['width'],c['height'];f=cfg['resolution']/max(W0,H0);W,H=max(1,round(W0*f)),max(1,round(H0*f));C=np.eye(4);C[:3,:3]=c['rotation'];C[:3,3]=c['position'];M=np.linalg.inv(C)
 cam=Camera(resolution=(W,H),colmap_id=j,R=M[:3,:3].T,T=M[:3,3],FoVx=2*math.atan(W0/(2*c['fx'])),FoVy=2*math.atan(H0/(2*c['fy'])),depth_params=None,image=Image.new('RGB',(W,H)),invdepthmap=None,image_name=Path(name).stem,uid=j,data_device='cuda')
 cam.projection_matrix[2,0]=2*c.get('cx',W0/2)/W0-1;cam.projection_matrix[2,1]=2*c.get('cy',H0/2)/H0-1;cam.full_proj_transform=cam.world_view_transform.unsqueeze(0).bmm(cam.projection_matrix.unsqueeze(0)).squeeze(0);prefix=root/('%03d'%j)
 if cfg['action']=='attribute':
  regions=np.load(cfg['regions'][name],allow_pickle=False)
  if regions.shape!=(H,W,3):raise ValueError('Regions do not match native camera')
  color=torch.full((len(v),3),.5,device='cuda',requires_grad=True);image=render(cam,pc,pipe,bg,override_color=color)['render'];weights=torch.tensor(regions.transpose(2,0,1),device='cuda',dtype=torch.float32);(image*weights).sum().backward();contribution=color.grad.detach().cpu().numpy()
  if not np.isfinite(contribution).all() or contribution.min() < -1e-5:raise ValueError('Invalid native color adjoint')
  np.save(str(prefix)+'_rows.npy',np.maximum(contribution,0));del color,image,weights
 else:
  with torch.no_grad():
   out=render(cam,pc,pipe,bg);alpha=render(cam,pc,pipe,bg,override_color=torch.ones((len(v),3),device='cuda'))['render'][0];rgb=out['render'].permute(1,2,0).cpu().numpy();inv=out['depth'].cpu().numpy().squeeze();al=alpha.cpu().numpy();rem=np.zeros((H,W),np.float32);don=rem.copy()
   if cfg.get('membership'):
    z=np.load(cfg['membership'],allow_pickle=False);color=torch.zeros((len(v),3),device='cuda');color[torch.tensor(z['remaining'],device='cuda'),0]=1;color[torch.tensor(z['donor'],device='cuda'),1]=1;mass=render(cam,pc,pipe,bg,override_color=color)['render'].cpu().numpy();rem,don=mass[0],mass[1]
   overlap=np.zeros((H,W),np.float32)
   if cfg.get('membership') and 'group_labels' in z and (z['group_labels']>=0).any():
    parts=[]
    for label in np.unique(z['group_labels'][z['group_labels']>=0]):
     group=np.flatnonzero(z['group_labels']==label)
     color=torch.zeros((len(v),3),device='cuda');color[torch.tensor(group,device='cuda'),:]=1
     parts.append(render(cam,pc,pipe,bg,override_color=color)['render'][0].cpu().numpy())
    stack=np.stack(parts);overlap=stack.sum(0)-stack.max(0)
   np.savez_compressed(str(prefix)+'.npz',rgb=rgb,alpha=al,inverse_depth=inv,remaining_alpha=rem,donor_alpha=don,transport_overlap_alpha=overlap);Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).save(str(prefix)+'.png')
 del cam;torch.cuda.empty_cache()
'''
def plypath(model):
 p=Path(model)
 if p.is_file():return p
 ps=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not ps:raise ValueError('No Gaussian PLY')
 return max(ps,key=lambda x:int(x.parent.name.split('_')[-1]))
def ids(value,n):
 z=np.load(value,allow_pickle=False) if isinstance(value,str) else np.asarray(value)
 if isinstance(z,np.lib.npyio.NpzFile):
  if 'indices' not in z:raise ValueError('Index NPZ requires indices key')
  z=z['indices']
 if z.dtype==bool:
  if z.shape!=(n,):raise ValueError('Wrong boolean row count')
  z=np.flatnonzero(z)
 if z.ndim!=1 or (len(z) and (not np.issubdtype(z.dtype,np.integer) or z.min()<0 or z.max()>=n)):raise ValueError('Invalid current row indices')
 return np.unique(z.astype(np.int64))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def boundary_metrics(b,old,region):
 ring=binary_dilation(region,iterations=3)&~region;observed=ring&(old['alpha']>.5)&np.isfinite(old['inverse_depth'])&(old['inverse_depth']>0)
 def gradient(arr,axis):return abs(np.diff(arr,axis=axis))
 seams=[];agreements=[]
 for axis in [0,1]:
  edge=np.diff(region.astype(int),axis=axis)!=0
  if not edge.any():continue
  rgb=gradient(b['rgb'],axis).mean(2);alpha=gradient(b['alpha'],axis);depth=gradient(np.log(np.maximum(b['inverse_depth'],1e-8)),axis);seams.append(float((rgb[edge]+.25*alpha[edge]+.05*np.minimum(depth[edge],5)).mean()))
  sl0=[slice(None),slice(None)];sl1=sl0.copy();sl0[axis]=slice(None,-1);sl1[axis]=slice(1,None);sl0=tuple(sl0);sl1=tuple(sl1)
  exterior=observed[sl0]&observed[sl1]
  if exterior.any():
   baseline=gradient(old['rgb'],axis).mean(2);ad=gradient(old['alpha'],axis);dd=gradient(np.log(np.maximum(old['inverse_depth'],1e-8)),axis)
   ref=[float(baseline[exterior].mean()),float(ad[exterior].mean()),float(np.minimum(dd[exterior],5).mean())]
   val=[float(rgb[edge].mean()),float(alpha[edge].mean()),float(np.minimum(depth[edge],5).mean())];agreements.append(abs(val[0]-ref[0])+.25*abs(val[1]-ref[1])+.05*abs(val[2]-ref[2]))
 return dict(boundary_structure_jump=float(np.mean(seams)) if seams else 0.,boundary_observed_agreement=float(np.mean(agreements)) if agreements else None,boundary_observed_exterior_fraction=float(observed.sum()/max(1,ring.sum())))
def _run_native_patch(a,ctx):
 root=Path(ctx.path('native_patch'));root.mkdir(parents=True,exist_ok=True);worker=root/'native_worker.py';worker.write_text(GPU);train=a['training_views'];held=a.get('held_out_views',[]);views=train+held;mode=a.get('mode','attribute');patch=a.get('patch');resolution=a.get('resolution',600)
 if len(set(views))!=len(views):raise ValueError('Training and held-out views must be unique/disjoint')
 if mode=='apply' and not held:raise ValueError('Apply requires independent held-out views')
 cams=json.load(open(a['cameras']));lookup={c['img_name']:c for c in cams};regions={};maskdata={}
 for name in views:
  c=lookup[name];R=np.asarray(c['rotation'],float)
  if not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0:raise ValueError('Invalid C2W registration')
  f=resolution/max(c['width'],c['height']);W,H=max(1,round(c['width']*f)),max(1,round(c['height']*f))
  def mask(key,required=False):
   p=a.get(key,{}).get(name)
   if p is None:
    if required:raise ValueError('Explicit '+key+' required for '+name)
    return np.zeros((H,W),bool)
   im=Image.open(p).convert('L')
   if abs(im.width/im.height-c['width']/c['height'])>.005:raise ValueError('Unregistered mask aspect ratio')
   return np.asarray(im.resize((W,H),Image.Resampling.NEAREST))>127
  allow=mask('allowed_masks',True);protect=mask('protected_masks',True);residual=mask('residual_masks',True);gap=mask('gap_masks',bool(patch))
  if not allow.any():raise ValueError('Empty allowed mask')
  if (residual&~allow).any() or (gap&~allow).any():raise ValueError('Residual/gap outside allowed region')
  if (residual&gap).any():raise ValueError('Residual and gap masks must be disjoint')
  residual &= ~protect;gap &= ~protect
  if patch and not gap.any():raise ValueError('Patch requires nonempty unprotected gap evidence in every view')
  maskdata[name]=dict(allowed=allow,protected=protect,residual=residual,gap=gap)
  if name in train:
   p=root/('regions_%03d.npy'%len(regions));np.save(p,np.stack([residual,protect,~allow],2).astype('float32'));regions[name]=str(p)
 sourceply=plypath(a['model']);template=PlyData.read(str(sourceply));v=template['vertex'].data.copy();N=len(v);sourcehash=sha(sourceply)
 if not N or any(not np.isfinite(v[k]).all() for k in v.dtype.names):raise ValueError('Invalid scene records')
 if a.get('source_sha256') is not None and a['source_sha256']!=sourcehash:raise ValueError('Reviewed rows do not match current PLY SHA256')
 if mode=='apply' and a.get('source_sha256')!=sourcehash:raise ValueError('Apply requires source_sha256 binding for current reviewed rows')
 candidates=ids(a['candidate_indices'],N);env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
 def native(ply,vs,label,action='render',remaining=None,donor=None,groups=None,region_files=None):
  member=None
  if remaining is not None or donor is not None:
   member=root/(label+'_membership.npz');np.savez(member,remaining=np.asarray([] if remaining is None else remaining,dtype=np.int64),donor=np.asarray([] if donor is None else donor,dtype=np.int64));member=str(member)
   if groups is not None:
    labels=np.full(len(PlyData.read(str(ply))['vertex'].data),-1,np.int32)
    for gi,group in enumerate(groups):labels[group]=gi
    np.savez(member,remaining=np.asarray([] if remaining is None else remaining,dtype=np.int64),donor=np.asarray([] if donor is None else donor,dtype=np.int64),group_labels=labels)
  out=root/label;cfg=root/(label+'.json');cfg.write_text(json.dumps(dict(repo=a['gaussian_repo'],ply=str(ply),cameras=a['cameras'],views=vs,out=str(out),resolution=resolution,action=action,regions=regions if region_files is None else region_files,membership=member)));log=root/(label+'.log')
  with log.open('w') as f:p=subprocess.run([a['gaussian_python'],str(worker),str(cfg)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=1800)
  if p.returncode:raise RuntimeError('Native evidence/render failed: '+str(log)+'\n'+log.read_text()[-4000:])
  return out
 evidence=native(sourceply,train,'attribution','attribute');masses=[];hits=np.zeros(len(candidates),int);pv=np.zeros(len(candidates),bool);ov=pv.copy()
 for j,name in enumerate(train):
  mass=np.load(evidence/('%03d_rows.npy'%j),allow_pickle=False)[candidates];inside,protect,outside=mass.T;hits+=inside>=a.get('minimum_row_mass',.05);pv |= protect>a.get('max_row_protected_mass',.01);ov |= (outside>a.get('max_row_outside_mass',.1))|(outside/np.maximum(inside+outside,1e-12)>a.get('max_row_outside_fraction',.01));masses.append(mass)
 minimum=a.get('minimum_evidence_views',2)
 if minimum>len(train):raise ValueError('Minimum evidence exceeds training views')
 eligible=(hits>=minimum)&~pv&~ov;selected=candidates[eligible];remaining=candidates[~eligible];np.save(root/'eligible_indices.npy',selected);np.save(root/'remaining_indices.npy',remaining);np.savez_compressed(root/'row_evidence.npz',candidate_indices=candidates,contributions=np.stack(masses),training_views=np.asarray(train),evidence_hits=hits,protected_veto=pv,outside_veto=ov)
 report=dict(source_sha256=sourcehash,source_rows=N,reviewed_candidates=len(candidates),eligible_rows=len(selected),remaining_candidates=len(remaining),protected_veto_rows=int(pv.sum()),outside_veto_rows=int(ov.sum()),attribution='Native override-color adjoint: per-row summed transmittance-weighted alpha in residual/protected/outside masks; no center or scale rejection. Pixel mass at requested resolution.',completion=dict(semantic_absence_certified=False,review_required=True,note='Eligibility requires caller-reviewed unwanted rows. Invisible/unlisted unwanted rows cannot be ruled out by alpha.'))
 def finish(extra):
  report.update(extra);p=root/'report.json';p.write_text(json.dumps(report,indent=2));return dict(report,report=str(p),eligible_indices=str(root/'eligible_indices.npy'),remaining_indices=str(root/'remaining_indices.npy'),row_evidence=str(root/'row_evidence.npz'))
 report['native_all_row_evidence']=[str(evidence/('%03d_rows.npy'%j)) for j in range(len(train))]
 report['review_binding']=dict(source_sha256=sourcehash,camera_sha256=sha(a['cameras']),training_views=train,resolution=resolution,mask_sha256={key:{name:sha(a[key][name]) for name in train} for key in ['allowed_masks','protected_masks','residual_masks']})
 if mode=='attribute':return finish(dict(model=a['model'],accepted=False,edited=False))
 keep=np.setdiff1d(np.arange(N),selected,assume_unique=True)
 if not len(keep):raise ValueError('Refusing entire-scene deletion')
 base=v[keep].copy();remids=np.searchsorted(keep,remaining)
 def save(rows,label):
  dest=root/label;p=dest/'point_cloud/iteration_1/point_cloud.ply';p.parent.mkdir(parents=True,exist_ok=True);PlyData([PlyElement.describe(rows,'vertex')]+[e for e in template.elements if e.name!='vertex'],text=False,byte_order=template.byte_order,comments=template.comments,obj_info=template.obj_info).write(str(p));shutil.copy2(a['cameras'],dest/'cameras.json');rest=sum(k.startswith('f_rest_') for k in rows.dtype.names);degree=int(round(math.sqrt(rest/3+1)-1));(dest/'cfg_args').write_text("Namespace(sh_degree=%d,white_background=False,train_test_exp=False,data_device='cuda',source_path='',model_path=%r,images='images',resolution=-1,eval=False)"%(degree,str(dest)))
  if Path(a['model']).is_dir() and (Path(a['model'])/'exposure.json').exists():shutil.copy2(Path(a['model'])/'exposure.json',dest/'exposure.json')
  return dest,p
 def load(folder,j):return dict(np.load(folder/('%03d.npz'%j),allow_pickle=False))
 def assess(folder,reference,vs,repair=False):
  metrics={};passed=True;scores=[]
  for j,name in enumerate(vs):
   b=load(folder,j);old=load(reference,j);m=maskdata[name];allow=m['allowed'];protect=m['protected'];gap=m['gap'];outside=~allow;rgbdelta=abs(b['rgb']-old['rgb']).max(2);delta=np.maximum(rgbdelta,abs(b['alpha']-old['alpha']));ext=float(delta[outside].max()) if outside.any() else 0.;prot=float(delta[protect].max()) if protect.any() else 0.;boundary=boundary_metrics(b,old,gap if repair else allow);structural=boundary['boundary_structure_jump'];agreement=boundary['boundary_observed_agreement'];structural_score=structural if agreement is None else (structural+agreement)*.5;coverage=None;holes=None;totalcoverage=None;donormean=None;gain=None
   if repair:
    total=(b['alpha']>=patch['minimum_gap_alpha'])&np.isfinite(b['inverse_depth'])&(b['inverse_depth']>0);donor=(b['donor_alpha']>=patch['minimum_gap_alpha']*patch.get('minimum_donor_fraction',.5));covered=total&donor;coverage=float(covered[gap].mean());holes=int((gap&~covered).sum());totalcoverage=float(total[gap].mean());donormean=float(b['donor_alpha'][gap].mean());gain=float((b['alpha']-old['alpha'])[gap].mean())
   peak=float(b['remaining_alpha'][m['residual']].max()) if m['residual'].any() else 0.;preserved=ext<=a.get('max_change_outside',.02) and prot<=a.get('max_change_protected',.01);completion=peak<=a.get('max_remaining_residual_alpha',.02);overlap=float(b.get('transport_overlap_alpha',np.zeros_like(b['alpha'])).max());seampass=not repair or (structural<=patch.get('max_boundary_structure_jump',.2) and agreement is not None and agreement<=patch.get('max_boundary_observed_agreement',.12) and boundary['boundary_observed_exterior_fraction']>=patch.get('minimum_observed_exterior_fraction',.1));repairpass=not repair or (coverage>=patch['minimum_gap_coverage'] and overlap<=patch.get('max_transport_overlap_alpha',.02) and seampass);passed &= preserved and completion and repairpass;metrics[name]=dict(boundary,transport_overlap_alpha_max=overlap,seam_passed=seampass,outside_max_rgb_or_alpha=ext,protected_max_rgb_or_alpha=prot,outside_rgb_mae=float(rgbdelta[outside].mean()) if outside.any() else 0.,gap_coverage=coverage,total_scene_gap_coverage=totalcoverage,gap_holes=holes,mean_donor_visible_alpha=donormean,gap_alpha_gain=gain,remaining_reviewed_residual_alpha_peak=peak,preservation_passed=preserved,reviewed_residual_passed=completion,disocclusion_passed=repairpass);scores.append(structural_score+(1-coverage if coverage is not None else 0)+ext+prot)
  return metrics,bool(passed),float(np.mean(scores))
 def previews(folder,reference,vs,label):
  result=[]
  for j,name in enumerate(vs):
   old=Image.open(reference/('%03d.png'%j));new=Image.open(folder/('%03d.png'%j));y,x=np.where(maskdata[name]['allowed']);box=(max(0,int(x.min())-16),max(0,int(y.min())-16),min(old.width,int(x.max())+17),min(old.height,int(y.max())+17));old=old.crop(box);new=new.crop(box);im=Image.new('RGB',(old.width*2,old.height+20),'white');im.paste(old,(0,20));im.paste(new,(old.width,20));ImageDraw.Draw(im).text((4,3),'Before / '+label+' candidate',fill='black');p=root/(label+'_%03d_crop.png'%j);im.save(p);result.append(str(p))
  return result
 base_model,baseply=save(base,'subtracted');before=native(sourceply,train,'before_train');afterbase=native(baseply,train,'subtracted_train',remaining=remids);bm,bp,_=assess(afterbase,before,train);report['subtraction']=bm;report['images']=previews(afterbase,before,train,'subtraction')
 def reattribute(ply,label):
  folder=native(ply,train,label,'attribute');summaries=[]
  for j,name in enumerate(train):
   z=np.load(folder/('%03d_rows.npy'%j),allow_pickle=False);ix=np.flatnonzero(z[:,0]>=a.get('minimum_row_mass',.05));order=ix[np.argsort(-z[ix,0],kind='stable')];np.save(folder/('%03d_review_indices.npy'%j),order)
   summaries.append(dict(view=name,total_residual_visible_mass=float(z[:,0].sum()),contributors_above_threshold=len(ix),top_current_rows=order[:20].tolist(),all_row_evidence=str(folder/('%03d_rows.npy'%j)),review_indices=str(folder/('%03d_review_indices.npy'%j))))
  return dict(current_ply_sha256=sha(ply),views=summaries,removal_authorized=False,semantic_absence_certified=False,note='Newly exposed legitimate content also contributes. Re-review masks and row identity; do not automatically subtract these rows.')
 report['post_subtraction_attribution']=reattribute(baseply,'post_subtraction_attribution')
 if not bp:return finish(dict(accepted=False,edited=False,model=a['model'],candidate_model=str(base_model),rollback_reason='Native subtraction preservation or reviewed residual gate failed',disocclusion=dict(attempted=False)))
 winner_model,winnerply,winner_train=base_model,baseply,afterbase;donor_ids=np.empty(0,np.int64);shift=np.zeros(3);winner_groups=[];winner_translations=np.empty((0,3));ranked=[];bestscore=float('inf')
 if patch:
  frame=json.load(open(patch['frame']))
  if frame.get('current_ply_sha256')!=sourcehash:raise ValueError('Frame does not belong to current input PLY; refit or validate a current frame')
  n=np.asarray(frame['normal'],float);norm=np.linalg.norm(n)
  if not np.isfinite(norm) or norm<1e-10:raise ValueError('Invalid frame normal')
  n/=norm;d=frame['offset']/norm;B=np.asarray(frame['basis'],float);origin=np.asarray(frame['origin'],float)
  if not np.isfinite(B).all() or B.shape!=(3,2) or not np.isfinite(origin).all() or not np.allclose(B.T@B,np.eye(2),atol=1e-5) or not np.allclose(B.T@n,0,atol=1e-5):raise ValueError('Invalid runtime frame')
  poly=np.asarray(patch['world_polygon'],float)
  if not np.isfinite(poly).all() or np.max(abs(poly@n-d))>1e-4*max(1,np.linalg.norm(np.ptp(poly,axis=0))):raise ValueError('Polygon not on fitted plane n dot x = d')
  hull=ConvexHull((poly-origin)@B)
  if len(hull.vertices)!=len(poly):raise ValueError('World polygon must be convex without duplicate/interior points')
  eq=hull.equations
  def inside(points):return (points@eq[:,:2].T+eq[:,2]<=1e-7).all(1)
  xyz=np.stack([v[k] for k in ['x','y','z']],1).astype(float);scales=np.exp(np.stack([v['scale_'+str(k)] for k in range(3)],1).astype(float)).max(1);pool=np.setdiff1d(ids(patch['donor_indices'],N),candidates);hr=np.asarray(patch['height_range'],float)
  if not np.isfinite(hr).all() or hr[1]<=hr[0]:raise ValueError('Invalid signed layer range')
  if not len(pool):raise ValueError('No reviewed donor records')
  donor_regions={}
  for j,name in enumerate(train):
   if name not in a.get('donor_masks',{}):raise ValueError('Clean registered donor_masks required for all training views')
   im=Image.open(a['donor_masks'][name]).convert('L');m=maskdata[name];H,W=m['allowed'].shape;c=lookup[name]
   if abs(im.width/im.height-c['width']/c['height'])>.005:raise ValueError('Unregistered clean donor observation')
   cleanmask=np.asarray(im.resize((W,H),Image.Resampling.NEAREST))>127
   if not cleanmask.any():raise ValueError('Empty clean donor observation')
   p=root/('donor_regions_%03d.npy'%j);np.save(p,np.stack([cleanmask,np.zeros_like(cleanmask),~cleanmask],2).astype('float32'));donor_regions[name]=str(p)
  donor_evidence=native(sourceply,train,'donor_source_attribution','attribute',region_files=donor_regions)
  donor_mass=[np.load(donor_evidence/('%03d_rows.npy'%j),allow_pickle=False) for j in range(len(train))]
  report['disocclusion']=dict(attempted=True,source_depth_stack_range=hr.tolist(),donor_pool=len(pool),transport='Bounded coherent observed stacks; exact non-xyz records, no height/scale pruning or opacity taper.',donor_observation_sha256={name:sha(a['donor_masks'][name]) for name in train})
  def polygon(world):
   pp=np.asarray(world,float)
   if pp.ndim!=2 or pp.shape[1]!=3 or not np.isfinite(pp).all() or np.max(abs(pp@n-d))>1e-4*max(1,np.linalg.norm(np.ptp(poly,axis=0))):raise ValueError('Transport polygon not on measured plane')
   uv=(pp-origin)@B;hh=ConvexHull(uv)
   if len(hh.vertices)!=len(pp):raise ValueError('Transport polygon must be convex')
   return uv[hh.vertices],hh.equations
  def inpoly(uv,e):return (uv@e[:,:2].T+e[:,2]<=1e-7).all(1)
  def overlaps(p,q):
   for verts in [p,q]:
    for edge in np.roll(verts,-1,axis=0)-verts:
     axis=np.array([-edge[1],edge[0]]);axis/=np.linalg.norm(axis);x=p@axis;y=q@axis
     if min(x.max(),y.max())-max(x.min(),y.min())<=1e-7:return False
   return True
  arrangements=patch.get('transport_sets')
  if arrangements is None:arrangements=[[dict(shift=s,world_polygon=patch['world_polygon'])] for s in patch.get('candidate_shifts',[])]
  if not 1<=len(arrangements)<=32:raise ValueError('Provide one to 32 bounded transport sets')
  for k,parts in enumerate(arrangements):
   if not 1<=len(parts)<=4:raise ValueError('Each set must contain one to four coherent transports')
   rec=dict(candidate=k,training_passed=False,transports=[]);ixs=[];adds=[];translations=[];polygons=[];failure=None
   for part in parts:
    s=np.asarray(part['shift'],float)
    if s.shape!=(3,) or not np.isfinite(s).all() or abs(s@n)>1e-5*max(1,np.linalg.norm(s)):raise ValueError('Transport shift must be tangent')
    uv,ee=polygon(part['world_polygon'])
    if not inside(uv).all():raise ValueError('Transport exceeds authorized world polygon')
    if any(overlaps(uv,p) for p in polygons):raise ValueError('Transport target interiors overlap')
    polygons.append(uv)
    localpool=pool if 'donor_indices' not in part else np.intersect1d(pool,ids(part['donor_indices'],N))
    ix=localpool[inpoly((xyz[localpool]+s-origin)@B,ee)]
    h=xyz[ix]@n-d;meta=dict(shift=s.tolist(),rows=len(ix));rec['transports'].append(meta)
    if not len(ix):failure='No observed rows in transport';break
    if inside((xyz[ix]-origin)@B).any():failure='Source donor stack overlaps authorized target footprint';break
    if any(np.intersect1d(ix,old).size for old in ixs):failure='Donor row reused by overlapping source transports';break
    envelope=(h>=hr[0])&(h<=hr[1])&(scales[ix]<=patch['max_donor_scale'])
    if not envelope.all():meta['out_of_envelope_rows']=ix[~envelope].tolist();failure='Complete stack exceeds explicit envelope; no layer pruning';break
    observed=[]
    for name,dm in zip(train,donor_mass):
     good=float(dm[ix,0].sum());bad=float(dm[ix,2].sum());total=good+bad
     observed.append(dict(view=name,clean_mass=good,total_visible_mass=total,clean_fraction=good/max(total,1e-12)))
    meta['source_observations']=observed
    witnesses=[x for x in observed if x['total_visible_mass']>=a.get('minimum_row_mass',.05)]
    if len(witnesses)<patch.get('minimum_donor_observation_views',1) or any(x['clean_fraction']<patch.get('minimum_clean_donor_fraction',.95) for x in witnesses):failure='Source stack lacks sufficient clean native observations';break
    hist,edges=np.histogram(h,bins=8,range=tuple(hr));meta.update(depth_stack_histogram=hist.tolist(),depth_stack_bin_edges=edges.tolist())
    valid=np.ones(len(ix),bool)
    for name in train:
     c=lookup[name];H,W=maskdata[name]['allowed'].shape;q=(xyz[ix]+s-c['position'])@np.asarray(c['rotation']);uv=q[:,:2]/np.maximum(q[:,2,None],1e-12);uv=(uv*[c['fx'],c['fy']]+[c.get('cx',c['width']/2),c.get('cy',c['height']/2)])*[W/c['width'],H/c['height']];ij=np.rint(np.clip(uv,-1e9,1e9)).astype(int);good=(q[:,2]>0)&(ij[:,0]>=0)&(ij[:,0]<W)&(ij[:,1]>=0)&(ij[:,1]<H);jj=np.flatnonzero(good);hit=np.zeros(len(ix),bool);hit[jj]=maskdata[name]['allowed'][ij[jj,1],ij[jj,0]]&~maskdata[name]['protected'][ij[jj,1],ij[jj,0]];valid &= hit
    if not valid.all():failure='Coherent stack center spill; no layer pruning';break
    added=v[ix].copy()
    for j,key in enumerate(['x','y','z']):added[key]=xyz[ix,j]+s[j]
    ixs.append(ix);adds.append(added);translations.append(np.broadcast_to(s,(len(ix),3)).copy())
   if failure:rec['rejection']=failure;ranked.append(rec);continue
   ix=np.concatenate(ixs);added=np.concatenate(adds);translation=np.concatenate(translations);groups=[];cursor=len(base)
   for ii in ixs:groups.append(np.arange(cursor,cursor+len(ii)));cursor+=len(ii)
   model,pp=save(np.concatenate([base,added]),'candidate_%02d'%k);renders=native(pp,train,'candidate_%02d_train'%k,remaining=remids,donor=np.arange(len(base),len(base)+len(ix)),groups=groups);metrics,passed,score=assess(renders,before,train,True);rec.update(appended_rows=len(ix),score=score,training_passed=passed,training_metrics=metrics,model=str(model));ranked.append(rec)
   if passed and score<bestscore:winner_model,winnerply,winner_train,donor_ids,winner_translations,winner_groups,bestscore=model,pp,renders,ix,translation,groups,score
  report['donor_ranking']=sorted(ranked,key=lambda r:r.get('score',float('inf')))
  report['preparation']=dict(frame_sha256=sha(patch['frame']),world_polygon=patch['world_polygon'],donor_indices=pool.tolist(),source_sha256=sourcehash,transport_set_count=len(arrangements),no_automatic_background_removal=True)
  if winner_model==base_model:return finish(dict(accepted=False,edited=False,model=a['model'],candidate_model=str(base_model),rollback_reason='No native-render donor passes training gates; no planar proxy fallback'))
 held_before=native(sourceply,held,'before_held');held_after=native(winnerply,held,'winner_held',remaining=remids,donor=np.arange(len(base),len(base)+len(donor_ids)),groups=winner_groups);audit,auditpass,_=assess(held_after,held_before,held,bool(patch));report['held_out_audit']=audit;report['completion'].update(remaining_reviewed_candidates=len(remaining),reviewed_residual_audit_passed=all(m['reviewed_residual_passed'] for m in audit.values()));report['images']+=previews(held_after,held_before,held,'held_out')
 final=PlyData.read(str(winnerply))['vertex'].data;exact=final[:len(keep)].tobytes()==v[keep].tobytes();keys=[k for k in v.dtype.names if k not in ['x','y','z']];donorexact=all(final[k][len(keep):].tobytes()==v[k][donor_ids].tobytes() for k in keys)
 if not exact or not donorexact or sha(winner_model/'cameras.json')!=sha(a['cameras']):raise RuntimeError('Exact preservation assertion failed')
 report['post_candidate_attribution']=reattribute(winnerply,'post_candidate_attribution')
 report['output_current_row_mapping_note']='Post-candidate evidence indexes candidate_model, even if held-out rollback returns input.'
 prov=root/'provenance.npz';np.savez_compressed(prov,retained_source_indices=keep,removed_source_indices=selected,appended_donor_source_indices=donor_ids,source_row_count=N,source_sha256=sourcehash,translation=winner_translations,appended_transport_id=np.concatenate([np.full(len(g),i,np.int32) for i,g in enumerate(winner_groups)]) if winner_groups else np.empty(0,np.int32),camera_sha256=sha(a['cameras']))
 return finish(dict(accepted=auditpass,edited=auditpass,model=str(winner_model) if auditpass else a['model'],candidate_model=str(winner_model),point_cloud=str(winnerply) if auditpass else str(sourceply),provenance=str(prov),retained_rows_byte_exact=exact,donor_attributes_except_xyz_byte_exact=donorexact,rollback_reason=None if auditpass else 'One-shot held-out audit failed; input returned, no held-out tuning',limitations=['Native adjoint attribution is integrated visible contribution, not semantic identity or per-pixel row IDs. Reviewed rows and residual masks remain necessary.','Observed donors approximate hidden content; correct hidden geometry is not recoverable without observations.','Native donor-visible alpha/depth gap checks do not certify texture correctness; local seam confidence is reported when exterior observations are absent.','Each donor stack is selected by tangent footprint and explicit reviewed pool; caller must include all legitimate backing layers. Source mapping across edits must be explicitly chained.','Gaussian tails are not clipped. Outside/protected native maxima veto measured tail spill.']))

import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation

def _discover_sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def _run_discover(a,ctx):
 request={k:a[k] for k in ['model','cameras','gaussian_repo','gaussian_python','training_views','allowed_masks','protected_masks','residual_masks']}
 request.update(mode='attribute',candidate_indices=[],resolution=a.get('resolution',600),minimum_evidence_views=a.get('minimum_evidence_views',1),minimum_row_mass=a.get('minimum_row_mass',.05))
 if 'source_sha256' in a:request['source_sha256']=a['source_sha256']
 native=_run_native_patch(request,ctx)
 paths=[Path(p) for p in native['native_all_row_evidence']]
 if len(paths)!=len(a['training_views']):raise ValueError('Native evidence view count mismatch')
 masses=np.stack([np.load(p,allow_pickle=False) for p in paths]);minimum=a.get('minimum_evidence_views',1)
 if minimum>len(paths):raise ValueError('Minimum evidence exceeds view count')
 model=Path(a['model'])
 if model.is_file():pp=model
 else:
  ps=list(model.glob('point_cloud/iteration_*/point_cloud.ply'))
  if not ps:raise ValueError('No Gaussian PLY')
  pp=max(ps,key=lambda p:int(p.parent.name.split('_')[-1]))
 if _discover_sha(pp)!=native['source_sha256']:raise ValueError('Scene changed since native evidence')
 v=PlyData.read(str(pp))['vertex'].data
 if masses.shape!=(len(paths),len(v),3) or not np.isfinite(masses).all() or (masses<0).any():raise ValueError('Invalid all-row native evidence')
 threshold=a.get('minimum_row_mass',.05);hits=(masses[:,:,0]>=threshold).sum(0);visible=hits>=minimum
 indices=np.flatnonzero(visible);scores=masses[:,indices,0].sum(0,dtype=np.float64);order=np.argsort(-scores,kind='stable');indices=indices[order];mass=masses[:,indices,:]
 centers=np.stack([v[k][indices] for k in ['x','y','z']],1);scales=np.exp(np.stack([v['scale_'+str(k)][indices] for k in range(3)],1)).max(1)
 root=Path(ctx.path('residual_discovery'));root.mkdir(parents=True,exist_ok=True);table=root/'contributors.npz';extra={};height=None;spread=None
 if a.get('frame'):
  frame=json.load(open(a['frame']))
  if frame.get('current_ply_sha256')!=native['source_sha256']:raise ValueError('Diagnostic frame is not current/hash-bound')
  normal=np.asarray(frame['normal'],float);norm=np.linalg.norm(normal)
  if normal.shape!=(3,) or not np.isfinite(norm) or norm<1e-10:raise ValueError('Invalid diagnostic plane')
  normal/=norm;offset=frame['offset']/norm;height=centers@normal-offset
  spread=np.empty(0,np.float64)
  if len(indices):
   q=np.stack([v['rot_'+str(j)][indices] for j in [1,2,3,0]],1);rot=Rotation.from_quat(q).as_matrix();sc=np.exp(np.stack([v['scale_'+str(k)][indices] for k in range(3)],1));spread=np.sqrt(np.sum((np.einsum('i,nij->nj',normal,rot)*sc)**2,axis=1))
  extra=dict(signed_center_height=height,normal_standard_deviation=spread,frame_sha256=_discover_sha(a['frame']))
 np.savez_compressed(table,indices=indices,contributions=mass,centers=centers,max_scale=scales,evidence_hits=hits[indices],training_views=np.asarray(a['training_views']),source_sha256=native['source_sha256'],**extra);np.save(root/'review_indices.npy',indices)
 top=[]
 for j,i in enumerate(indices[:a.get('summary_rows',30)]):
  rec=dict(current_row=int(i),residual_mass=float(mass[:,j,0].sum()),protected_mass=float(mass[:,j,1].sum()),outside_mass=float(mass[:,j,2].sum()),center=centers[j].tolist(),max_scale=float(scales[j]),evidence_views=int(hits[i]))
  if height is not None:rec.update(signed_center_height=float(height[j]),normal_standard_deviation=float(spread[j]),below_plane_center=bool(height[j]<0))
  top.append(rec)
 accounting=[]
 for j,name in enumerate(a['training_views']):
  allmass=masses[j,:,0].astype(np.float64);total=float(allmass.sum());ranked=float(allmass[indices].sum());accounting.append(dict(view=name,total_residual_visible_mass=total,listed_mass=ranked,unlisted_mass=max(0.,total-ranked),listed_mass_fraction=ranked/max(total,1e-12),positive_contributors=int((allmass>0).sum()),listed_contributors=int((allmass[indices]>0).sum()),threshold=threshold))
 images=[]
 if a.get('render_overlays',True):
  renders=ctx.call('render_gaussian',{'model':a['model'],'cameras':a['cameras'],'views':a['training_views'],'resolution':a.get('resolution',600)})
  for j,name in enumerate(a['training_views']):
   matches=[Path(p) for p in renders.get('images',[]) if Path(p).stem.casefold()==Path(name).stem.casefold()]
   if len(matches)!=1:raise ValueError('Cannot unambiguously resolve registered native render')
   im=Image.open(matches[0]).convert('RGB');mask=np.asarray(Image.open(a['residual_masks'][name]).convert('L').resize(im.size,Image.Resampling.NEAREST))>127;arr=np.asarray(im).astype(float);arr[mask]=arr[mask]*.6+np.array([255,40,0])*.4;out=Image.fromarray(np.uint8(arr));y,x=np.where(mask)
   if len(x):out=out.crop((max(0,int(x.min())-16),max(0,int(y.min())-16),min(im.width,int(x.max())+17),min(im.height,int(y.max())+17)))
   p=root/('%03d_review.png'%j);out.save(p);images.append(str(p))
 result=dict(source_sha256=native['source_sha256'],source_rows=len(v),discovered_rows=len(indices),contributors=str(table),review_indices=str(root/'review_indices.npy'),review_binding=native['review_binding'],native_all_row_evidence=[str(p) for p in paths],mass_accounting=accounting,below_plane_listed_rows=int((height<0).sum()) if height is not None else None,top_rows=top,images=images,edited=False,removal_authorized=False,semantic_absence_certified=False,review_required=True,note='All native residual-visible contributors can include legitimate background. The review list is not removal authorization; an empty list is not absence. No center, scale or inferred object-bound exclusion was applied.',limitations=['Native transmittance-weighted contribution is visibility, not semantic identity.','Weak contributions below threshold are quantified but not all listed; occluded and unobserved unwanted content cannot be ruled out.','Source-site changes may expose legitimate backing layers. Refresh masks and review current identities before another subtraction.'])
 report=root/'report.json';report.write_text(json.dumps(result,indent=2));return dict(result,report=str(report))

def run(arguments,ctx):
    a=dict(arguments)
    a['gaussian_python']=ctx.resources['gaussian_python']
    if a.get("mode")=="discover":
        a.pop("mode")
        return _run_discover(a,ctx)
    return _run_native_patch(a,ctx)
