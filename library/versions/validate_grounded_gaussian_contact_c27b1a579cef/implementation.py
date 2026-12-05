import json, subprocess, sys, os
from pathlib import Path
WORKER=r'''
import json, sys, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
A=json.load(open(sys.argv[1])); root=Path(A['_root']); reportpath=Path(A['grounding_report']); parent=reportpath.parent
metrics=json.load(open(reportpath)); cfg=json.load(open(parent/'config.json')); result=json.load(open(parent/'result.json')); prov=np.load(result['provenance'],allow_pickle=False); renders=result['renders']
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def plypath(p):
 p=Path(p)
 if p.is_file(): return p
 fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
 if not fs: raise ValueError('Missing PLY')
 return max(fs,key=lambda x:int(x.parent.name.rsplit('_',1)[1]))
if sha(plypath(cfg['model']))!=metrics['input_sha256'] or sha(result['point_cloud'])!=metrics['output_sha256']: raise ValueError('Model changed since grounding; re-audit with matching provenance')
if sha(cfg['cameras'])!=sha(result['cameras']): raise ValueError('Camera bytes differ from grounding input')
views=A.get('views',cfg['held_out_views']); evidence=set(cfg.get('object_masks',{}))|set(cfg.get('exclude_masks',{}))|set(cfg['support'].get('masks',{}))
samples=cfg['support'].get('samples')
if samples and Path(samples).with_suffix('.json').is_file(): evidence.update(json.load(open(Path(samples).with_suffix('.json'))).get('views',[]))
if not views or len(set(views))!=len(views) or not set(views).issubset(cfg['held_out_views']) or evidence&set(views): raise ValueError('Audit views must be genuinely disjoint held-out views rendered by grounding')
if not set(A.get('independent_before_masks',{})).issubset(views): raise ValueError('Independent masks must name audited held-out views')
lookup={c['img_name']:c for c in json.load(open(result['cameras']))}; n=prov['normal']; d=float(prov['offset']); B=prov['footprint_basis']; poly=prov['footprint_uv']; tol=cfg['contact_tolerance']; ptol=cfg['support']['plane_tolerance']; radius=cfg['support']['coverage_radius']; records={}; images=[]
def readimage(label,name): return Image.open(Path(renders[label]['rgb'])/(Path(name).stem+'.png')).convert('RGB')
def unproject(xx,yy,z,c,w,h):
 q=np.column_stack([(xx*c['width']/w-c.get('cx',c['width']/2))*z/c['fx'],(yy*c['height']/h-c.get('cy',c['height']/2))*z/c['fy'],z]); return q@np.asarray(c['rotation']).T+np.asarray(c['position'])
def project(p,c,w,h):
 q=(p-np.asarray(c['position']))@np.asarray(c['rotation']); zz=q[:,2]; uv=(q[:,:2]/np.maximum(zz[:,None],1e-12)*[c['fx'],c['fy']]+[c.get('cx',c['width']/2),c.get('cy',c['height']/2)])*[w/c['width'],h/c['height']]; return uv,zz
center=poly.mean(0); direction=poly-center; direction/=np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1e-9); ringpoly=poly+direction*max(radius*2,tol*3); ring=[]
for a,b in zip(ringpoly,np.roll(ringpoly,-1,axis=0)):
 for t in np.linspace(0,1,max(3,int(np.linalg.norm(a-b)/max(radius*.4,1e-5))),endpoint=False): ring.append(a*(1-t)+b*t)
ring=np.asarray(ring); world=ring@B.T+d*n
for name in views:
 c=lookup[name]; after=readimage('after',name); before=readimage('before',name); w,h=after.size; am=np.asarray(readimage('membership_after',name),float).max(2)/255; bm=np.asarray(readimage('membership_before',name),float).max(2)/255
 depth=np.asarray(np.load(Path(renders['after']['depth'])/(Path(name).stem+'.npy'),allow_pickle=False)).squeeze()
 if depth.ndim!=2 or abs(depth.shape[1]/depth.shape[0]-w/h)>.01: raise ValueError('Expected rendered camera-z depth with registered aspect ratio')
 if depth.shape!=(h,w): depth=np.asarray(Image.fromarray(depth.astype('f4')).resize((w,h),Image.Resampling.NEAREST))
 selected=(am>.5)&np.isfinite(depth)&(depth>0); yy,xx=np.where(selected); points=unproject(xx,yy,depth[yy,xx],c,w,h); heights=points@n-d; validheights=heights[np.isfinite(heights)]; objq=float(np.quantile(validheights,.01)) if len(validheights)>=20 else None
 uv,zz=project(world,c,w,h); ij=np.rint(np.clip(uv,-1e8,1e8)).astype(int); ok=(zz>0)&(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h); ii=np.where(ok)[0]; ii=ii[(am[ij[ii,1],ij[ii,0]]<.02)&np.isfinite(depth[ij[ii,1],ij[ii,0]])&(depth[ij[ii,1],ij[ii,0]]>0)]
 if len(ii):
  _,unique=np.unique(ij[ii],axis=0,return_index=True); ii=ii[unique]
 ringpoints=unproject(ij[ii,0],ij[ii,1],depth[ij[ii,1],ij[ii,0]],c,w,h); residual=ringpoints@n-d; absres=abs(residual); depththreshold=max(ptol*3,tol*2); supported=(absres<=depththreshold); supportfraction=float(supported.mean()) if len(ii) else None; supportmedian=float(np.median(absres)) if len(ii) else None; supportq90=float(np.quantile(absres,.9)) if len(ii) else None
 status='inconclusive'; reasons=[]
 if len(ii)<8: reasons.append('Too little unoccluded depth-visible contact-ring support')
 if objq is None: reasons.append('Too few opaque selected-object depth samples')
 if len(ii)>=8 and objq is not None:
  if supportfraction<.75: status='fail'; reasons.append('Observed support-ring depths disagree with the placement plane')
  elif objq>max(tol*4,ptol*3): status='fail'; reasons.append('Visible object base remains above measured remaining support')
  elif objq<-max(tol*4,ptol*3): status='fail'; reasons.append('Visible object depths penetrate measured support')
  else: status='pass'; reasons.append('Independent visible object and surrounding support depths agree within tolerance')
 rec={'held_out':True,'contact_status':status,'reasons':reasons,'rendered_selected_pixels':int(selected.sum()),'rendered_object_height_q01':objq,'unoccluded_ring_pixels':len(ii),'observed_support_ring_fraction':supportfraction,'support_ring_abs_residual_median':supportmedian,'support_ring_abs_residual_q90':supportq90,'depth_support_tolerance':depththreshold,'rendered_object_tolerance':max(tol*4,ptol*3)}
 if name in A.get('independent_before_masks',{}):
  im=Image.open(A['independent_before_masks'][name]).convert('L')
  if abs(im.width/im.height-w/h)>.01: raise ValueError('Independent mask aspect differs from held-out camera')
  truth=np.asarray(im.resize((w,h),Image.Resampling.NEAREST))>127; pred=bm>.1; rec['selection_iou_before']=float((truth&pred).sum()/max(1,(truth|pred).sum())); rec['selection_precision_before']=float((truth&pred).sum()/max(1,pred.sum())); rec['selection_recall_before']=float((truth&pred).sum()/max(1,truth.sum())); rec['selection_caveat']='Independent 2D segmentation is not 3D semantic ground truth; source table occlusion can change lower contours'
 ann=after.copy(); dr=ImageDraw.Draw(ann)
 for j,good in zip(ii,supported):
  x,y=ij[j]; dr.ellipse((x-1,y-1,x+1,y+1),fill=(20,220,80) if good else (240,20,20))
 if len(heights):
  lo=heights<=np.quantile(heights,.025)
  for x,y in zip(xx[lo][::max(1,lo.sum()//500)],yy[lo][::max(1,lo.sum()//500)]): dr.point((x,y),fill=(20,200,255))
 union=(am>.02)|(bm>.02); allring=np.where(ok)[0]; union[ij[allring,1],ij[allring,0]]=True; y,x=np.where(union); box=(max(0,int(x.min())-35),max(0,int(y.min())-35),min(w,int(x.max())+36),min(h,int(y.max())+36)) if len(x) else (0,0,w,h)
 panels=[before.crop(box),after.crop(box),ann.crop(box)]; cw,ch=panels[0].size; montage=Image.new('RGB',(cw*3,ch+28),'white'); draw=ImageDraw.Draw(montage)
 for j,(im,label) in enumerate(zip(panels,['Before','After','Observed depths: '+status])): montage.paste(im,(j*cw,28)); draw.text((j*cw+3,5),label,fill='black')
 path=root/('audit_%03d.png'%views.index(name)); montage.save(path); images.append(str(path)); rec['image']=str(path); records[name]=rec
statuses=[r['contact_status'] for r in records.values()]; overall='fail' if 'fail' in statuses else ('inconclusive' if 'inconclusive' in statuses else 'pass')
out={'contact_status':overall,'views':records,'images':images,'source_sha256_verified':metrics['input_sha256'],'output_sha256_verified':metrics['output_sha256'],'camera_sha256_verified':sha(result['cameras']),'geometry_changed':False,'limitations':['Rendered Gaussian depth is opacity-weighted evidence, not a physical mesh or a contact shadow.','Ring support may be occluded; insufficient evidence is inconclusive.','Object base uses a conservative interior-pixel quantile, not the faintest Gaussian tail.','No pose update uses these held-out observations. Exact index provenance cannot independently certify which views originally informed caller-supplied indices.']}; json.dump(out,open(root/'audit.json','w'),indent=2)
'''
def run(arguments,ctx):
 a=dict(arguments); root=Path(ctx.path('contact_audit')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root); cfg=root/'config.json'; cfg.write_text(json.dumps(a)); worker=Path(ctx.path('contact_audit_worker.py')); worker.write_text(WORKER); env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'); log=root/'audit.log'
 with log.open('w') as f: p=subprocess.run([sys.executable,str(worker),str(cfg)],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=300)
 if p.returncode: raise RuntimeError('Contact audit failed: '+str(log)+'\n'+log.read_text()[-4000:])
 result=json.loads((root/'audit.json').read_text()); result['report']=str(root/'audit.json'); return result
