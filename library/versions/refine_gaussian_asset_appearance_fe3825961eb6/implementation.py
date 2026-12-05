import os, sys, json, math, hashlib, shutil, subprocess
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation
from PIL import Image, ImageDraw
C0=.28209479177387814
TYPES={'float':'f4','float32':'f4','double':'f8','float64':'f8','int':'i4','int32':'i4','uint':'u4','uint32':'u4','short':'i2','int16':'i2','ushort':'u2','uint16':'u2','char':'i1','int8':'i1','uchar':'u1','uint8':'u1'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8388608),b''): h.update(b)
 return h.hexdigest()
def load(model,mode='r'):
 p=Path(model)
 if p.is_dir():
  fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
  if not fs: raise ValueError('No Gaussian checkpoint')
  p=max(fs,key=lambda x:int(x.parent.name.rsplit('_',1)[1]))
 props=[]; element=None; n=None; endian=None
 with p.open('rb') as f:
  for _ in range(1000):
   t=f.readline().decode('ascii').strip().split()
   if not t: raise ValueError('Incomplete PLY header')
   if t[0]=='format': endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(t[1])
   if t[0]=='element':
    element=t[1]
    if element=='vertex': n=int(t[2])
    elif int(t[2]): raise ValueError('Scalar Gaussian vertex PLY only')
   if t[0]=='property' and element=='vertex':
    if len(t)!=3 or t[1] not in TYPES: raise ValueError('Unsupported vertex property')
    props.append((t[2],t[1]))
   if t[0]=='end_header': break
  else: raise ValueError('Invalid PLY header')
  offset=f.tell()
 if not endian or not n: raise ValueError('Binary Gaussian PLY required')
 dt=np.dtype([(k,endian+TYPES[v]) for k,v in props])
 if p.stat().st_size!=offset+n*dt.itemsize: raise ValueError('Unexpected PLY payload')
 req=['x','y','z','opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]+['f_dc_'+str(i) for i in range(3)]
 if any(k not in dt.names for k in req): raise ValueError('Gaussian fields missing')
 rest=sorted([k for k in dt.names if k.startswith('f_rest_')],key=lambda k:int(k.rsplit('_',1)[1])); K=1+len(rest)//3
 if len(rest)!=3*(K-1) or int(math.sqrt(K))**2!=K or rest!=['f_rest_'+str(i) for i in range(len(rest))]: raise ValueError('Invalid SH schema')
 return p,np.memmap(p,dtype=dt,mode=mode,offset=offset,shape=(n,)),int(math.sqrt(K))-1

def unit(v):
 v=np.asarray(v,float)
 if v.shape!=(3,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-12: raise ValueError('Finite nonzero world direction required')
 return v/np.linalg.norm(v)
def quant(x): return np.quantile(x,[0,.1,.5,.9,.99,1]).tolist() if len(x) else []

WORKER=r'''
import sys,json,math
from pathlib import Path
import numpy as np
from PIL import Image
from types import SimpleNamespace
r=json.loads(Path(sys.argv[1]).read_text()); sys.path.insert(0,r['gaussian_repo'])
import torch
from gaussian_renderer import GaussianModel,render
from scene.cameras import Camera
torch.set_num_threads(1)
g=GaussianModel(r['degree']);g.load_ply(r['model'])
for k in ['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation']:
 getattr(g,k).requires_grad_(False)
pipe=SimpleNamespace(debug=False,antialiasing=False,compute_cov3D_python=False,convert_SHs_python=False)
bg=torch.zeros(3,device='cuda'); lo,hi=r['range']; marker=torch.zeros((len(g.get_xyz),3),device='cuda');marker[lo:hi]=1
entries={c['img_name']:c for c in json.loads(Path(r['cameras']).read_text())};out=Path(r['output']);out.mkdir(parents=True,exist_ok=True)
for i,name in enumerate(r['views']):
 c=entries[name];scale=r['resolution']/max(c['width'],c['height']);size=(max(1,round(c['width']*scale)),max(1,round(c['height']*scale)));R=np.array(c['rotation']);p=np.array(c['position'])
 cam=Camera(resolution=size,colmap_id=int(c.get('id',i)),R=R,T=-R.T@p,FoVx=2*math.atan(c['width']/(2*c['fx'])),FoVy=2*math.atan(c['height']/(2*c['fy'])),depth_params=None,image=Image.new('RGB',size),invdepthmap=None,image_name=Path(name).stem,uid=i,data_device='cuda')
 cam.projection_matrix[2,0]=2*float(c.get('cx',c['width']/2))/c['width']-1;cam.projection_matrix[2,1]=2*float(c.get('cy',c['height']/2))/c['height']-1;cam.full_proj_transform=cam.world_view_transform.unsqueeze(0).bmm(cam.projection_matrix.unsqueeze(0)).squeeze(0)
 with torch.no_grad(): mask=render(cam,g,pipe,bg,override_color=marker)['render'][0].cpu().numpy()
 mass=np.zeros(hi-lo,dtype=np.float32)
 if name in r['training_views']:
  colors=torch.zeros_like(marker,requires_grad=True)
  frame=render(cam,g,pipe,bg,override_color=colors)['render'];frame[0].sum().backward();mass=colors.grad[lo:hi,0].detach().cpu().numpy();del colors,frame
 np.savez_compressed(out/('%03d.npz'%i),alpha=mask,mass=mass)
 print(name,flush=True)
'''

def run(arguments,ctx):
 a=dict(arguments); root=Path(ctx.path('geometry_appearance'));root.mkdir(parents=True,exist_ok=True)
 mp,m,degree=load(a['model']);lo,hi=map(int,a['asset_index_range'])
 if not 0<=lo<hi<=len(m): raise ValueError('Invalid half-open selected range')
 views=list(a['views']);held=list(a['held_out_views']);names=views+held
 if not views or not held or len(set(names))!=len(names): raise ValueError('Unique nonempty training and disjoint held-out views required')
 cameras=json.loads(Path(a['cameras']).read_text());byname={c['img_name']:c for c in cameras}
 if any(n not in byname for n in names): raise ValueError('Unregistered camera')
 source_dir=mp.parent.parent.parent
 if (source_dir/'cameras.json').exists() and sha(source_dir/'cameras.json')!=sha(a['cameras']): raise ValueError('Model and supplied cameras differ')
 light=unit(a['light_direction'])
 if 'support_normal' in a and light@unit(a['support_normal'])<.15: raise ValueError('Light is outside observed support hemisphere')
 v=m[lo:hi];xyz=np.stack([v[k] for k in ['x','y','z']],1).astype(float);s=np.exp(np.stack([v['scale_'+str(i)] for i in range(3)],1).astype(float));q=np.stack([v['rot_'+str(i)] for i in range(4)],1).astype(float);op=1/(1+np.exp(-np.clip(v['opacity'].astype(float),-50,50)))
 if not np.isfinite(xyz).all() or not np.isfinite(s).all() or not np.isfinite(q).all() or (s<=0).any() or (np.linalg.norm(q,axis=1)<1e-12).any(): raise ValueError('Invalid geometry evidence')
 R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix();raw=R[np.arange(len(v)),:,s.argmin(1)];ss=np.sort(s,axis=1);anis=np.clip(1-(ss[:,0]/ss[:,1])**2,0,1)
 valid=op>.02
 if valid.sum()<32: raise ValueError('Insufficient selected opaque geometry')
 extent=float(np.linalg.norm(np.quantile(xyz[valid],.99,axis=0)-np.quantile(xyz[valid],.01,axis=0)))
 if extent<1e-9: raise ValueError('Degenerate selected geometry')
 fraction=float(a.get('smoothing_fraction',.03));width=extent*fraction;cell=width/2
 mapped=np.zeros(len(v),bool);surface_conf=np.zeros(len(v));surface_hash=None
 if 'surface_samples' in a:
  z=np.load(a['surface_samples'],allow_pickle=False);sx=np.asarray(z['xyz'],float);sn=np.asarray(z['normals'],float);sc=np.asarray(z['confidence'],float) if 'confidence' in z else np.ones(len(sx))
  if sx.ndim!=2 or sx.shape[1]!=3 or sn.shape!=sx.shape or sc.shape!=(len(sx),) or not np.isfinite(sx).all() or not np.isfinite(sn).all() or not np.isfinite(sc).all() or (np.linalg.norm(sn,axis=1)<1e-10).any() or ((sc<0)|(sc>1)).any(): raise ValueError('Invalid world-space surface samples')
  dist,near=cKDTree(sx).query(xyz);mapped=dist<extent*float(a.get('surface_max_distance_fraction',.005));raw[mapped]=sn[near[mapped]]/np.linalg.norm(sn[near[mapped]],axis=1)[:,None];surface_conf[mapped]=sc[near[mapped]];anis[mapped]=surface_conf[mapped];surface_hash=sha(a['surface_samples'])
 eligible=valid&(ss[:,2]<width*2)&(anis>.1);weights=op*anis*eligible
 if (weights>0).sum()<32: raise ValueError('No reliable tangent-normal evidence; supply actual surface samples')
 keys=np.floor((xyz-xyz.min(0))/cell).astype(np.int64);unique,inv=np.unique(keys,axis=0,return_inverse=True);G=len(unique)
 def aggregate(values,w):
  denom=np.bincount(inv,weights=w,minlength=G);flat=values.reshape(len(v),-1);out=np.stack([np.bincount(inv,weights=w*flat[:,i],minlength=G) for i in range(flat.shape[1])],1);return out/np.maximum(denom[:,None],1e-30),denom
 centers,_=aggregate(xyz,np.maximum(weights,1e-8));mom,counts=aggregate((raw[:,:,None]*raw[:,None,:]).reshape(len(v),9),weights)
 tree=cKDTree(centers);d,nn=tree.query(xyz,k=min(48,G))
 if d.ndim==1:d=d[:,None];nn=nn[:,None]
 ww=np.exp(-.5*(d/width)**2)*(d<2.5*width)*(counts[nn]>0);ww/=np.maximum(ww.sum(1,keepdims=True),1e-30)
 def smooth(grid):return np.einsum('nk,nkj->nj',ww,grid[nn])
 eigen,basis=np.linalg.eigh(smooth(mom).reshape(-1,3,3));normal=basis[:,:,-1];coherence=np.clip((eigen[:,2]-eigen[:,1])/np.maximum(eigen[:,2],1e-12),0,1)
 # Exact composited alpha and color-gradient row mass. Held-out masses are never computed.
 resolution=int(a.get('resolution',730));request={'model':str(mp),'degree':degree,'range':[lo,hi],'views':names,'training_views':views,'resolution':resolution,'cameras':a['cameras'],'output':str(root/'visibility'),'gaussian_repo':a.get('gaussian_repo',ctx.resources.get('gaussian_repo',''))}
 worker=root/'visibility_worker.py';worker.write_text(WORKER);req=root/'visibility_request.json';req.write_text(json.dumps(request));env=os.environ.copy();env['OMP_NUM_THREADS']='1'
 if 'gpu' in a:env['CUDA_VISIBLE_DEVICES']=str(a['gpu'])
 python=ctx.resources['gaussian_python'];log=root/'visibility.log'
 with log.open('w') as f:proc=subprocess.run([python,str(worker),str(req)],stdout=f,stderr=subprocess.STDOUT,env=env)
 if proc.returncode:raise RuntimeError('Training visibility failed: '+str(log)+'\n'+log.read_text()[-4000:])
 votes=np.zeros_like(normal);total=np.zeros(len(v));masses=[]
 for i,name in enumerate(views):
  mass=np.load(root/'visibility'/('%03d.npz'%i))['mass'].astype(float);direction=np.asarray(byname[name]['position'])-xyz;direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-20);dot=np.einsum('ni,ni->n',normal,direction);w=mass*np.clip(abs(dot),0,1);votes+=normal*np.sign(dot)[:,None]*w[:,None];total+=w;masses.append(mass)
 signed=bool(a.get('surface_normals_signed',False))
 if signed and 'surface_samples' not in a:raise ValueError('Signed normals require supplied surface evidence')
 if signed:
  sw=np.maximum(total.max(),1)*surface_conf*mapped;sg=np.sign(np.einsum('ni,ni->n',normal,raw));votes+=normal*sg[:,None]*sw[:,None];total+=sw
 grid,_=aggregate(votes,weights);tg,_=aggregate(total[:,None],weights);orient_vector=smooth(grid);local_mass=smooth(tg)[:,0];od=np.einsum('ni,ni->n',normal,orient_vector);agreement=np.clip(abs(od)/np.maximum(local_mass,1e-20),0,1);normal*=np.where(od>=0,1.,-1.)[:,None]
 minvis=float(a.get('minimum_visibility_pixels',.002));coverage=np.clip(local_mass/minvis,0,1);confidence=coherence*agreement*coverage
 minconf=float(a.get('minimum_normal_confidence',.3));reliable=eligible&(confidence>=minconf)
 # Confidence is geometric-neighborhood support, not a discontinuous row visibility mask.
 blend=np.clip((confidence-minconf)/(1-minconf),0,1);blend=blend*blend*(3-2*blend);blend*=reliable
 dot=np.clip(normal@light,0,1);amb=float(a.get('ambient',.68));diff=float(a.get('diffuse',.32));highlight=float(a.get('broad_highlight',0));illum=amb+diff*dot+highlight*dot**4
 w=np.sum(masses,axis=0)*reliable
 if signed:w+=mapped*surface_conf*op
 if w.sum()<=1e-10:raise ValueError('No training-supported reliable oriented normals; candidate not modified')
 norm=float(np.average(illum,weights=w));gain=1+float(a.get('strength',1))*blend*(illum/max(norm,1e-12)-1)
 bounds=np.asarray(a.get('gain_bounds',[.72,1.08]),float)
 if bounds.shape!=(2,) or not .65<=bounds[0]<=1<=bounds[1]<=1.15:raise ValueError('Gain interval must contain unity within conservative bounds')
 gain=np.clip(gain,*bounds)
 # Interpolate a continuous scalar field from training-supported reliable rows.
 # No view-specific RGB target or change to material channels is introduced.
 field,field_weight=aggregate((gain-1)[:,None],weights*reliable)
 numerator=smooth(field*field_weight[:,None])[:,0]
 denominator=smooth(field_weight[:,None])[:,0]
 field_delta=np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>1e-12)
 gain=np.where(reliable,np.clip(1+field_delta,*bounds),1.)
 rgb=np.stack([v['f_dc_'+str(i)] for i in range(3)],1).astype(float)*C0+.5
 # SH addition theorem provides a camera-independent upper bound for each channel.
 upper=rgb.copy();K=(degree+1)**2
 if K>1:
  rest=np.stack([v['f_rest_'+str(i)] for i in range(3*(K-1))],1).astype(float).reshape(-1,3,K-1)
  for l in range(1,degree+1):upper+=np.linalg.norm(rest[:,:,l*l-1:(l+1)**2-1],axis=2)*math.sqrt((2*l+1)/(4*math.pi))
 cap=np.where(upper.max(1)>1,1,1/np.maximum(upper.max(1),1e-6));gain=np.minimum(gain,np.maximum(1,cap));gain[~reliable]=1
 excluded=np.zeros(len(v),bool)
 if 'preserve_indices' in a:
  ids=np.load(a['preserve_indices'],allow_pickle=False)
  if ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or (ids<0).any() or (ids>=len(m)).any():raise ValueError('Preserve indices must be global integer row IDs')
  ids=ids[(ids>=lo)&(ids<hi)];excluded[ids-lo]=True
 if 'preserve_luminance_below' in a:excluded|=(rgb@np.array([.2126,.7152,.0722]))<=float(a['preserve_luminance_below'])
 gain[excluded]=1;changed_local=np.flatnonzero(gain!=1);changed=changed_local+lo
 model=root/'candidate_model';out=model/'point_cloud/iteration_1/point_cloud.ply';out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(mp,out)
 for name in ['cfg_args','exposure.json']:
  if (source_dir/name).exists():shutil.copy2(source_dir/name,model/name)
 shutil.copy2(a['cameras'],model/'cameras.json');_,ov,_=load(out,'r+');shkeys=[k for k in m.dtype.names if k.startswith(('f_dc_','f_rest_'))];transport=True
 for k in shkeys:
  values=m[k][changed].astype(float);g=gain[changed_local];expected=(values+.5/C0)*g-.5/C0 if k.startswith('f_dc_') else values*g;ov[k][changed]=expected;transport&=np.array_equal(ov[k][changed],expected.astype(ov[k].dtype))
 ov.flush();geometry=True;untouched=True;modified=np.zeros(len(m),bool);modified[changed]=True
 for st in range(0,len(m),40000):
  en=min(len(m),st+40000);geometry&=all(m[k][st:en].tobytes()==ov[k][st:en].tobytes() for k in m.dtype.names if k not in shkeys);mask=~modified[st:en];untouched&=m[st:en][mask].tobytes()==ov[st:en][mask].tobytes()
 preservation={'geometry_opacity_non_SH_byte_exact':bool(geometry),'unselected_and_pinned_rows_byte_exact':bool(untouched),'camera_bytes_exact':sha(a['cameras'])==sha(model/'cameras.json'),'row_count_exact':len(m)==len(ov),'scalar_SH_transport_storage_exact':bool(transport)}
 if not all(preservation.values()):raise RuntimeError('Appearance preservation invariant failed')
 np.savez_compressed(root/'field.npz',indices=np.arange(lo,hi),xyz=xyz,normals=normal,confidence=confidence,reliable=reliable,training_mass=np.sum(masses,axis=0),excluded=excluded,gain=gain,light_direction=light,input_sha256=sha(mp),camera_sha256=sha(a['cameras']))
 render_args={'cameras':a['cameras'],'views':names,'resolution':resolution};before=ctx.call('render_gaussian',dict(render_args,model=a['model']));after=ctx.call('render_gaussian',dict(render_args,model=str(model)))
 if not before.get('rgb') or not after.get('rgb'):raise RuntimeError('Native appearance audit render failed; no verified result')
 limits=a.get('audit_limits',{});audits={};crops=[];failures=[]
 def path(result,name):
  p=Path(result['rgb'])/name
  return p if p.exists() else Path(result['rgb'])/(Path(name).stem+'.png')
 for i,name in enumerate(names):
  im0=Image.open(path(before,name)).convert('RGB');im1=Image.open(path(after,name)).convert('RGB');x=np.asarray(im0,float)/255;y=np.asarray(im1,float)/255
  alpha=np.load(root/'visibility'/('%03d.npz'%i))['alpha'];inside=binary_erosion(alpha>.8,iterations=2);outside=~binary_dilation(alpha>1e-6,iterations=3);delta=abs(y-x);l0=x@np.array([.2126,.7152,.0722]);l1=y@np.array([.2126,.7152,.0722]);safe=inside&(l0>.02)&(x.max(2)<.995)&(y.max(2)<.995)
  audit={'split':'held_out' if name in held else 'training','visible_selected_pixels':int((alpha>.2).sum()),'interior_audit_pixels':int(safe.sum()),'outside_selected_envelope_max_change':float(delta[outside].max()) if outside.any() else 0.,'outside_pixels_changed_over_2_255':int(((delta.max(2)>2/255)&outside).sum())}
  if audit['outside_pixels_changed_over_2_255']:failures.append(name+':outside scene changed')
  if safe.sum()>32:
   chrom0=x/np.maximum(x.sum(2,keepdims=True),.02);chrom1=y/np.maximum(y.sum(2,keepdims=True),.02);chroma=float(np.linalg.norm(chrom1-chrom0,axis=2)[safe].mean());ratio=l1/np.maximum(l0,.02)
   denom=np.maximum(gaussian_filter(safe.astype(float),2),1e-9);ratio_smooth=gaussian_filter(ratio*safe,2)/denom;base_smooth=gaussian_filter(l0*safe,2)/denom
   flat=binary_erosion(safe&(abs(l0-base_smooth)<.03*np.maximum(base_smooth,.02)),iterations=1);grain=float(np.quantile(abs((ratio-ratio_smooth)[flat]),.95)) if flat.sum()>32 else None
   cut=float(np.quantile(l0[safe],.1));dark=safe&(l0<=cut);body=safe&(l0>=np.quantile(l0[safe],.5));r0=float(l0[dark].mean()/max(l0[body].mean(),.02));r1=float(l1[dark].mean()/max(l1[body].mean(),.02));growth=r1/max(r0,1e-6)
   med=np.median(chrom0[safe],axis=0);dist=np.linalg.norm(chrom0-med,axis=2);material=safe&(dist<=np.quantile(dist[safe],.5));b0=gaussian_filter(l0,2);b1=gaussian_filter(l1,2)
   def spread(z):return float((np.quantile(z[material],.9)-np.quantile(z[material],.1))/max(np.median(z[material]),.02))
   audit.update(mean_chromaticity_change=chroma,relative_gain_grain_p95=grain,flat_source_pixels=int(flat.sum()),dark_to_body_ratio_before=r0,dark_to_body_ratio_after=r1,dark_to_body_ratio_growth=growth,homogeneous_material_form_spread_before=spread(b0),homogeneous_material_form_spread_after=spread(b1),diagnostic_note='Gain-grain uses normalized filtering and eroded flat-source regions; material boundaries and quantization are not grain. Dark-detail contrast is separately audited. No perceptual-success score.')
   if chroma>limits.get('mean_chromaticity_change',.025):failures.append(name+':material chromaticity regression')
   if grain is not None and grain>limits.get('relative_gain_grain_p95',.025):failures.append(name+':flat-source high-frequency gain regression')
   if growth>limits.get('dark_to_body_ratio_growth',1.12):failures.append(name+':dark-detail contrast regression')
  else:audit['status']='inconclusive: insufficient visible unsaturated interior'
  ys,xs=np.where(alpha>.05)
  if len(xs):
   box=(max(0,int(xs.min())-10),max(0,int(ys.min())-10),min(im0.width,int(xs.max())+11),min(im0.height,int(ys.max())+11));regions=[('form_boundary',box)]
   if safe.sum()>32:
    dy,dx=np.where(dark);j=np.argmin(l0[dy,dx]);xx=int(dx[j]);yy=int(dy[j]);rad=max(8,int(min(box[2]-box[0],box[3]-box[1])*.18));regions.append(('dark_detail',(max(box[0],xx-rad),max(box[1],yy-rad),min(box[2],xx+rad+1),min(box[3],yy+rad+1))))
   for label,b in regions:
    c0=im0.crop(b);c1=im1.crop(b);scale=min(4,420/max(c0.size));size=(max(1,round(c0.width*scale)),max(1,round(c0.height*scale)));panel=Image.new('RGB',(size[0]*2,size[1]+28),'white');panel.paste(c0.resize(size,Image.Resampling.NEAREST),(0,28));panel.paste(c1.resize(size,Image.Resampling.NEAREST),(size[0],28));draw=ImageDraw.Draw(panel);draw.text((3,4),name+' '+label+' before',fill='black');draw.text((size[0]+3,4),'candidate '+audit['split'],fill='black');cp=root/('%03d_%s.png'%(i,label));panel.save(cp);crops.append(str(cp))
   audit['crop_box']=list(box)
  audits[name]=audit
 accepted=not failures;report={'method':'Covariance unsigned moments, exact training composited visibility, one world light, multiplicative SH material transport','accepted':accepted,'rejection_reasons':failures,'input_sha256':sha(mp),'candidate_sha256':sha(out),'camera_sha256':sha(a['cameras']),'surface_samples_sha256':surface_hash,'training_views':views,'held_out_views':held,'settings':a,'geometry_extent':extent,'smoothing_width':width,'lighting_normalization_training_only':norm,'normal_evidence':{'eligible_rows':int(eligible.sum()),'reliable_rows':int(reliable.sum()),'pinned_rows':int((~reliable|excluded).sum()),'direct_training_unseen_rows':int((np.sum(masses,axis=0)==0).sum()),'locally_supported_direct_unseen_rows':int((reliable&(np.sum(masses,axis=0)==0)).sum()),'mapped_surface_rows':int(mapped.sum()),'confidence_quantiles':quant(confidence),'training_mass_quantiles':quant(np.sum(masses,axis=0))},'gain_quantiles':quant(gain),'changed_rows':len(changed),'preservation':preservation,'view_audits':audits,'limitations':['Explicit light is a runtime observation; this is bounded form transfer, not inverse lighting or removal of baked illumination.','Covariance axes may not be surface normals; unreliable, oversized and conflicting normal neighborhoods are pinned. Directly unseen rows can receive transport only through supported local geometric normal evidence.','Scalar SH transport preserves row chromaticity before compositing/clipping, not exact rendered texture contrast through occlusion mixtures.','Held-out cameras are diagnostics and rollback gates only, never normal orientation, normalization or illumination fitting.','No geometry/faceting, support-contact, palette, placement or lower-SH native-render compatibility repair.','Insufficient visible unsaturated interior or flat-source pixels is inconclusive and requires visual review; acceptance means measured safeguards passed, not perceptual success.']}
 rp=root/'report.json';rp.write_text(json.dumps(report,indent=2,allow_nan=False))
 return {'model':str(model) if accepted else a['model'],'point_cloud':str(out) if accepted else str(mp),'candidate_model':str(model),'candidate_point_cloud':str(out),'accepted':accepted,'requires_visual_review':True,'rejection_reasons':failures,'report':str(rp),'field':str(root/'field.npz'),'before_renders':before,'candidate_renders':after,'crops':crops,'preservation':preservation,'normal_evidence':report['normal_evidence'],'gain_quantiles':report['gain_quantiles'],'view_audits':audits}
