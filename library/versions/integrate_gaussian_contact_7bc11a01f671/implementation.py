import json, math, hashlib, shutil, subprocess, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt, label, map_coordinates, gaussian_filter, binary_dilation
from PIL import Image, ImageDraw
TYPES={'float':'f4','float32':'f4','double':'f8','float64':'f8','int':'i4','int32':'i4','uint':'u4','uint32':'u4','short':'i2','int16':'i2','ushort':'u2','uint16':'u2','char':'i1','int8':'i1','uchar':'u1','uint8':'u1'}
C0=.28209479177387814

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(8388608),b''): h.update(block)
    return h.hexdigest()

def load(path,mode='r'):
    p=Path(path)
    if p.is_dir():
        fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
        if not fs: raise ValueError('No native Gaussian PLY found')
        p=max(fs,key=lambda x:int(x.parent.name.rsplit('_',1)[1]))
    props=[]; elem=None; n=None; endian=None
    with open(p,'rb') as f:
        for _ in range(1000):
            raw=f.readline()
            if not raw: raise ValueError('Incomplete PLY')
            s=raw.decode('ascii').strip(); t=s.split()
            if s.startswith('format '): endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(t[1])
            if s.startswith('element '):
                elem=t[1]
                if elem=='vertex': n=int(t[2])
                elif int(t[2]): raise ValueError('Only scalar vertex Gaussian PLY supported')
            if s.startswith('property ') and elem=='vertex':
                if len(t)!=3 or t[1] not in TYPES: raise ValueError('Scalar Gaussian PLY required')
                props.append((t[2],t[1]))
            if s=='end_header': break
        else: raise ValueError('Invalid PLY header')
        off=f.tell()
    if endian is None or n is None or n<1: raise ValueError('Binary Gaussian PLY required')
    dt=np.dtype([(k,endian+TYPES[v]) for k,v in props])
    if p.stat().st_size!=off+n*dt.itemsize: raise ValueError('Unexpected PLY payload')
    req=['x','y','z','opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]+['f_dc_'+str(i) for i in range(3)]
    if any(k not in dt.names for k in req): raise ValueError('Native Gaussian fields missing')
    rest=[k for k in dt.names if k.startswith('f_rest_')]; K=len(rest)//3+1
    if len(rest)!=3*(K-1) or int(math.sqrt(K))**2!=K: raise ValueError('Invalid SH schema')
    return p,np.memmap(p,mode=mode,dtype=dt,offset=off,shape=(n,))

def xyz(v): return np.stack([v[k] for k in ['x','y','z']],1).astype(float)
def covariance(v):
    s=np.exp(np.stack([v['scale_'+str(i)] for i in range(3)],1).astype(float)); q=np.stack([v['rot_'+str(i)] for i in range(4)],1).astype(float)
    if not np.isfinite(s).all() or not np.isfinite(q).all() or (s<=0).any() or (np.linalg.norm(q,axis=1)<1e-12).any(): raise ValueError('Invalid Gaussian covariance')
    R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix(); cov=(R*s[:,None,:]**2)@R.transpose(0,2,1)
    return cov,s,R

def opacity(v): return 1/(1+np.exp(-np.clip(v['opacity'].astype(float),-50,50)))
def tangent(n):
    axis=np.eye(3)[np.argmin(abs(n))]; u=np.cross(n,axis); u/=np.linalg.norm(u)
    return np.stack([u,np.cross(n,u)],1)
def equal(a,b): return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
def compact(d,w):
    z=np.maximum(d,0)/w
    return np.exp(-.5*z*z)*np.maximum(1-(z/3)**2,0)**2

VISIBILITY_WORKER = r'''
import sys, json, math
from pathlib import Path
import numpy as np
from PIL import Image
r=json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0,r['gaussian_repo'])
import torch
from gaussian_renderer import GaussianModel, render
from scene.cameras import Camera
from utils.sh_utils import eval_sh
from types import SimpleNamespace
torch.set_num_threads(1)
g=GaussianModel(r['degree']); g.load_ply(r['model'])
h=GaussianModel(r['degree']); h.load_ply(r['after_model'])
field=np.load(r['field']); n=len(g.get_xyz)
marker=torch.zeros((n,3),dtype=torch.float32,device='cuda')
marker[field['support_indices'],0]=1
marker[field['base_row_indices'],1]=1
rg=field['asset_range']; marker[int(rg[0]):int(rg[1]),2]=1
weighted=torch.zeros_like(marker)
weighted[field['large_support_indices'],0]=1
weighted[field['base_row_indices'],1]=torch.as_tensor(1-field['attenuation'],dtype=torch.float32,device='cuda')
pipe=SimpleNamespace(debug=False,antialiasing=False,compute_cov3D_python=False,convert_SHs_python=False)
bg=torch.zeros(3,device='cuda'); entries={c['img_name']:c for c in json.loads(Path(r['cameras']).read_text())}
out=Path(r['output']); out.mkdir(parents=True,exist_ok=True)
def array(x): return x.permute(1,2,0).detach().cpu().numpy()
with torch.no_grad():
    for i,name in enumerate(r['views']):
        c=entries[name]; scale=r['resolution']/max(c['width'],c['height']); size=(max(1,round(c['width']*scale)),max(1,round(c['height']*scale)))
        R=np.asarray(c['rotation'],float); p=np.asarray(c['position'],float)
        camera=Camera(resolution=size,colmap_id=int(c.get('id',i)),R=R,T=-R.T@p,FoVx=2*math.atan(c['width']/(2*c['fx'])),FoVy=2*math.atan(c['height']/(2*c['fy'])),depth_params=None,image=Image.new('RGB',size),invdepthmap=None,image_name=Path(name).stem,uid=i,data_device='cuda')
        camera.projection_matrix[2,0]=2*float(c.get('cx',c['width']/2))/c['width']-1
        camera.projection_matrix[2,1]=2*float(c.get('cy',c['height']/2))/c['height']-1
        camera.full_proj_transform=camera.world_view_transform.unsqueeze(0).bmm(camera.projection_matrix.unsqueeze(0)).squeeze(0)
        f0=render(camera,g,pipe,bg)['render']; f1=render(camera,h,pipe,bg)['render']
        m=render(camera,g,pipe,bg,override_color=marker)['render']
        w=render(camera,g,pipe,bg,override_color=weighted)['render']
        directions=g.get_xyz-camera.camera_center; directions=directions/directions.norm(dim=1,keepdim=True)
        rgb0=torch.clamp_min(eval_sh(g.active_sh_degree,g.get_features.transpose(1,2),directions)+.5,0)
        rgb1=torch.clamp_min(eval_sh(h.active_sh_degree,h.get_features.transpose(1,2),directions)+.5,0)
        scale_rgb=max(1.,float(rgb0.max()),float(rgb1.max()))
        raw0=render(camera,g,pipe,bg,override_color=rgb0/scale_rgb)['render']*scale_rgb
        raw_delta=render(camera,g,pipe,bg,override_color=torch.clamp_min(rgb0-rgb1,0)/scale_rgb)['render']*scale_rgb
        delta=raw0.clamp(0,1)-(raw0-raw_delta).clamp(0,1)
        np.savez_compressed(out/('%03d.npz'%i),before=array(f0),after=array(f1),marker=array(m),weighted=array(w),delta=array(delta),saturated=array((raw0>1).to(torch.float32)))
        print(name,flush=True)
'''

def run(arguments,ctx):
    a=dict(arguments); p=a['observed_support']; par=a.get('contact',{})
    root=Path(ctx.path('analytic_contact')); root.mkdir(parents=True,exist_ok=True)
    mp,m=load(a['model']); bp,b=load(a['base_model']); rg=a['asset_index_range']; nb=len(b)
    if len(rg)!=2 or rg[0]!=nb or rg[1]!=len(m) or rg[1]<=rg[0]: raise ValueError('Asset must be the appended half-open row range after the entire original base')
    if m.dtype!=b.dtype: raise ValueError('Base and composition schemas must match')
    for st in range(0,nb,50000):
        if not equal(m[st:min(nb,st+50000)],b[st:min(nb,st+50000)]): raise ValueError('Use pristine composition: original base payload must be exact, before learned contact darkening')
    source_dir=mp.parent.parent.parent
    if (source_dir/'cameras.json').exists() and sha(source_dir/'cameras.json')!=sha(a['cameras']): raise ValueError('Registered cameras differ from composition cameras')
    main=list(dict.fromkeys(a['views'])); held=list(dict.fromkeys(a['validation_views']))
    if not main or not held or set(main)&set(held): raise ValueError('Supply nonempty disjoint inspection and held-out views')
    cameras=json.loads(Path(a['cameras']).read_text())
    if not isinstance(cameras,list): raise ValueError('Registered cameras.json must be a native camera list')
    byname={c['img_name']:c for c in cameras}
    if any(v not in byname for v in main+held): raise ValueError('Requested view is not registered')
    n=np.asarray(p['normal'],float); norm=np.linalg.norm(n)
    if n.shape!=(3,) or not np.isfinite(n).all() or norm<1e-10: raise ValueError('Invalid object-facing plane normal')
    n/=norm; off=float(float(p['offset'])/norm)
    if not np.isfinite(off): raise ValueError('Invalid plane offset')
    bounds=np.asarray(p['evidence_bounds'],float)
    if bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0]): raise ValueError('Supply finite bounded observed support evidence')
    av=m[rg[0]:rg[1]]; aq=xyz(av); ac,asc,ar=covariance(av); ap=opacity(av); valid=ap>.02
    if valid.sum()<32 or not np.isfinite(aq).all(): raise ValueError('Too few finite opaque asset samples')
    B=tangent(n); uv=aq@B; lo,hi=np.quantile(uv[valid],[.01,.99],axis=0); radius=float(np.linalg.norm(hi-lo)/(2*np.sqrt(2)))
    if not np.isfinite(radius) or radius<=1e-9: raise ValueError('Degenerate asset footprint')
    center=np.median(aq[valid],axis=0); origin=center-n*(center@n+off); original_n=n.copy(); original_off=off
    bq=xyz(b); initial_h=bq@n+off; buv=(bq-origin)@B; distance=np.linalg.norm(buv,axis=1)
    maxdist=p.get('max_plane_distance_fraction',.4)*radius
    evidence=np.all((bq>=bounds[0])&(bq<=bounds[1]),axis=1)&(abs(initial_h)<=maxdist)&(distance<3.2*radius)
    if 'row_indices' in p:
        indices=np.asarray(p['row_indices'],int)
        if indices.ndim!=1 or len(indices)<32 or (indices<0).any() or (indices>=nb).any(): raise ValueError('Support evidence indices must select original base rows')
        permitted=np.zeros(nb,bool); permitted[indices]=True; evidence&=permitted
    ids=np.flatnonzero(evidence)
    if len(ids)<64: raise ValueError('Insufficient actual support evidence near the supplied plane')
    bc,bs,br=covariance(b[ids]); bop=opacity(b[ids]); align=abs(np.einsum('i,ni->n',n,br[np.arange(len(ids)),:,bs.argmin(1)]))
    anchor_mask=(bop>.1)&(align>.5)&(bs.max(1)<.15*radius)&(distance[ids]<1.8*radius); anchor_ids=ids[anchor_mask]
    if len(anchor_ids)<64: raise ValueError('Insufficient compact, aligned observed support anchors')
    anchor_uv=(bq[anchor_ids]-origin)@B; anchor_h=bq[anchor_ids]@n+off; coverage=np.linalg.eigvalsh(np.cov(anchor_uv.T))
    if coverage[0]<(.1*radius)**2: raise ValueError('Observed support anchors do not span the tangent plane')
    train=(np.arange(len(anchor_ids))%3)!=0; test=~train; X=np.c_[anchor_uv,np.ones(len(anchor_ids))]
    if p.get('fit_plane',True):
        Xt=X[train]; ht=anchor_h[train]; w=bop[anchor_mask][train].copy()
        for _ in range(10):
            beta=np.linalg.lstsq(Xt*np.sqrt(w[:,None]),ht*np.sqrt(w),rcond=None)[0]; res=ht-Xt@beta; scale=max(float(np.median(abs(res-np.median(res)))*1.4826),radius*.01)
            w=bop[anchor_mask][train]*np.minimum(1.,1.5*scale/np.maximum(abs(res),1e-15))
        nn=n-B@beta[:2]; factor=np.linalg.norm(nn); nn/=factor; oo=(off+(B@beta[:2])@origin-beta[2])/factor
        shift=abs(float(origin@nn+oo)); angle=float(np.degrees(np.arccos(np.clip(nn@n,-1,1))))
        if shift>p.get('max_fit_shift_fraction',.25)*radius or angle>p.get('max_fit_angle_degrees',10): raise ValueError('Actual support fit exceeds allowed plane shift/tilt')
        n,off=nn,float(oo)
    else: shift=0.; angle=0.
    validation_residual=bq[anchor_ids[test]]@n+off; residual90=float(np.quantile(abs(validation_residual),.9))
    if residual90>p.get('max_anchor_residual_fraction',.3)*radius: raise ValueError('Held-out support anchors disagree with the observed plane')
    B=tangent(n); origin=center-n*(center@n+off); auv=(aq-origin)@B; ah=aq@n+off
    sigma=float(par.get('sigma_extent',3)); sn=np.sqrt(np.einsum('i,nij,j->n',n,ac,n)); finite_lower=ah-sigma*sn; floor=float(np.quantile(finite_lower[valid],.01)); gap=max(0.,floor)
    if gap>p.get('max_contact_gap_fraction',.35)*radius: raise ValueError('Asset is too far above the observed support for appearance-only integration')
    if np.quantile(ah[valid],.01)<-.25*radius: raise ValueError('Asset penetrates observed support; correct placement before appearance integration')
    band=par.get('footprint_height_fraction',.16)*radius; low=valid&(finite_lower<=floor+band)&(ah>=floor-.2*radius)&(asc.max(1)<.15*radius)
    if low.sum()<16: raise ValueError('Insufficient finite-covariance asset foot samples')
    core_width=par.get('core_width_fraction',.065)*radius; soft_width=par.get('soft_width_fraction',.18)*radius
    if soft_width<core_width: raise ValueError('Soft width must be at least core width')
    G=int(par.get('grid_resolution',320)); broad_width=par.get('broad_width_fraction',.32)*radius
    max_reach=par.get('max_footprint_distance_fraction',1.0)*radius; broad_strength=par.get('broad_strength',.24)
    light=par.get('light_direction')
    if light is not None:
        light=np.asarray(light,float)
        if light.shape!=(3,) or not np.isfinite(light).all() or np.linalg.norm(light)<1e-10: raise ValueError('Invalid world direction from support toward light')
        light=light/np.linalg.norm(light)
        if light@n<.2: raise ValueError('Light must point toward the object-facing hemisphere, at least 11.5 degrees above support')
    angular=math.radians(par.get('light_angular_spread_degrees',20))
    gmin=np.min(auv[valid],axis=0)-max_reach-.2*radius; gmax=np.max(auv[valid],axis=0)+max_reach+.2*radius
    step=float(np.max(gmax-gmin)/(G-1))
    def occupancy(mask,projection=None,cov_basis=None):
        basis=B if cov_basis is None else cov_basis
        points=auv[mask] if projection is None else projection; covs=np.einsum('ia,nij,jb->nab',basis,ac[mask],basis); img=np.zeros((G,G),bool)
        for pt,cov in zip(points,covs):
            rad=sigma*math.sqrt(max(float(np.linalg.eigvalsh(cov)[-1]),0))+step; xy=(pt-gmin)/step
            ll=np.maximum(np.floor(xy-rad/step).astype(int),0); hh=np.minimum(np.ceil(xy+rad/step).astype(int)+1,G)
            if np.any(hh<=ll): continue
            xx,yy=np.meshgrid(np.arange(ll[0],hh[0]),np.arange(ll[1],hh[1])); delta=np.stack([xx*step+gmin[0]-pt[0],yy*step+gmin[1]-pt[1]],-1)
            inv=np.linalg.inv(cov+np.eye(2)*(step/sigma)**2); ellipse=np.einsum('...i,ij,...j->...',delta,inv,delta)<=sigma*sigma
            img[ll[1]:hh[1],ll[0]:hh[0]]|=ellipse
        return img
    foot=occupancy(low)
    components,count=label(foot); sizes=np.bincount(components.ravel()); keep=sizes>=max(3,int(foot.sum()*.001)); keep[0]=False; foot=keep[components]
    if not foot.any(): raise ValueError('No stable contact footprint')
    dist=distance_transform_edt(~foot)*step; broad=np.zeros((G,G),float); height_records=[]
    top=float(np.quantile(ah[valid],.99)); edges=np.linspace(max(0.,floor),max(top,band),9)
    for k in range(len(edges)-1):
        mask=valid&(ah>=edges[k])&(ah<=edges[k+1])&(asc.max(1)<.2*radius)
        if mask.sum()<8: continue
        h=max(0.,float(np.median(ah[mask])))
        projected=auv[mask] if light is None else auv[mask]-np.maximum(ah[mask],0)[:,None]*(light@B)[None,:]/(light@n)
        layer=occupancy(mask,projected,None if light is None else B-n[:,None]*(light@B)[None,:]/(light@n)); width=broad_width+.3*h if light is None else core_width+math.tan(angular)*h
        blurred=gaussian_filter(layer.astype(float),max(.5,width/step),mode='constant'); weight=math.exp(-h/(1.2*radius)) if light is None else 1.
        broad=np.maximum(broad,weight*blurred); height_records.append({'height':h,'rows':int(mask.sum()),'blur_width':width,'weight':weight})
    cap=np.clip(1-(dist/max_reach)**2,0,1)**2; gap_factor=math.exp(-gap/(.5*radius))
    field_grid=np.minimum(.88,gap_factor*(1-(1-par.get('core_strength',.72)*compact(dist,core_width))*(1-par.get('soft_strength',.16)*compact(dist,soft_width))*(1-broad_strength*broad)))*cap
    def sample_grid(grid,points,cval=0.):
        c=(np.asarray(points)-gmin)/step
        return map_coordinates(grid,[c[...,1],c[...,0]],order=1,mode='constant',cval=cval)
    def sample_distance(points): return sample_grid(dist,points,1e6)
    def sample_field(points): return sample_grid(field_grid,points)
    mad=float(np.median(abs(bq[anchor_ids]@n+off-np.median(bq[anchor_ids]@n+off)))*1.4826)
    slab=max(par.get('support_layer_width_fraction',.18)*radius,residual90,2.5*mad)
    compact_support=bs.max(1)<=par.get('max_support_scale_fraction',.6)*radius
    support_eligible=compact_support&(bop>.01)&((align>.35)|(bs.min(1)/bs.max(1)>.65))
    order=int(par.get('covariance_order',3)); nodes,weights=np.polynomial.hermite.hermgauss(order); nodes=nodes*np.sqrt(2); weights=weights/np.sqrt(np.pi)
    strengths=np.zeros(len(ids),float); coverage_mass=np.zeros(len(ids),float); L=br*bs[:,None,:]
    for i in range(order):
        for j in range(order):
            for k in range(order):
                z=np.array([nodes[i],nodes[j],nodes[k]]); weight=weights[i]*weights[j]*weights[k]; points=bq[ids]+np.einsum('nij,j->ni',L,z)
                hh=points@n+off; authorized=np.all((points>=bounds[0])&(points<=bounds[1]),axis=1); nw=np.exp(-.5*(hh/slab)**2)*(abs(hh)<3*slab)
                val=sample_field((points-origin)@B)*nw*authorized; strengths+=weight*val; coverage_mass+=weight*((val>1e-4)&authorized)
    strengths=np.minimum(strengths*support_eligible,.88); active=strengths>1e-5; changed=ids[active]; attenuation=1-strengths[active]
    if len(changed)<16: raise ValueError('Too few observed support rows under contact footprint')
    model=root/'model'; out=model/'point_cloud/iteration_1/point_cloud.ply'; out.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(mp,out)
    for name in ['cfg_args','exposure.json']:
        if (source_dir/name).exists(): shutil.copy2(source_dir/name,model/name)
    shutil.copy2(a['cameras'],model/'cameras.json'); _,outv=load(out,'r+'); shkeys=[k for k in m.dtype.names if k.startswith(('f_dc_','f_rest_'))]
    for key in shkeys:
        values=m[key][changed].astype(float); outv[key][changed]=(values+.5/C0)*attenuation-.5/C0 if key.startswith('f_dc_') else values*attenuation
    outv.flush(); del outv; _,ov=load(out); sh_exact=True
    for key in shkeys:
        values=m[key][changed].astype(float); expected=(values+.5/C0)*attenuation-.5/C0 if key.startswith('f_dc_') else values*attenuation; sh_exact&=np.array_equal(ov[key][changed],expected.astype(ov[key].dtype))
    geometry=[k for k in m.dtype.names if k not in shkeys]; geom_exact=True; untouched_exact=True; asset_exact=equal(ov[rg[0]:rg[1]],m[rg[0]:rg[1]]); modified=np.zeros(len(m),bool); modified[changed]=True
    for st in range(0,len(m),50000):
        en=min(len(m),st+50000); geom_exact&=all(ov[k][st:en].tobytes()==m[k][st:en].tobytes() for k in geometry); mask=~modified[st:en]; untouched_exact&=equal(ov[st:en][mask],m[st:en][mask])
    checks={'all_geometry_opacity_and_non_SH_fields_byte_exact':bool(geom_exact),'asset_rows_byte_exact':bool(asset_exact),'noncontact_rows_byte_exact':bool(untouched_exact),'camera_bytes_exact':sha(a['cameras'])==sha(model/'cameras.json'),'row_count_exact':len(m)==len(ov),'support_SH_multiplication_exact_to_storage_precision':bool(sh_exact)}
    if not all(checks.values()): raise RuntimeError('Contact integration preservation invariant failed')
    np.savez_compressed(root/'contact_field.npz',base_row_indices=changed,attenuation=attenuation,plane_normal=n,plane_offset=off,tangent_basis=B,origin=origin,grid_origin=gmin,grid_step=step,footprint=foot,distance=dist,asset_range=rg,field=field_grid,broad=broad,support_indices=ids[support_eligible],large_support_indices=ids[support_eligible&(bs.max(1)>.12*radius)],support_covariance_coverage=coverage_mass[active])
    field_img=np.zeros((G,G,3),np.uint8); field_img[:,:,0]=np.uint8(np.clip(field_grid*255,0,255)); field_img[:,:,1]=foot*150; field_img[:,:,2]=np.uint8(np.clip(broad*255,0,255)); Image.fromarray(field_img[::-1]).save(root/'footprint.png')
    names=main+held; render_args={'cameras':a['cameras'],'views':names,'resolution':a.get('resolution',700)}
    before=ctx.call('render_gaussian',dict(render_args,model=a['model'])); after=ctx.call('render_gaussian',dict(render_args,model=str(model)))
    if not before.get('rgb') or not after.get('rgb'): raise RuntimeError('Contact audit rendering failed')
    worker=root/'visibility_worker.py'; worker.write_text(VISIBILITY_WORKER)
    request=dict(render_args,model=str(mp),after_model=str(out),field=str(root/'contact_field.npz'),output=str(root/'visibility'),gaussian_repo=a.get('gaussian_repo',ctx.resources.get('gaussian_repo','')),degree=int(math.sqrt(1+sum(k.startswith('f_rest_') for k in m.dtype.names)//3))-1)
    req=root/'visibility_request.json'; req.write_text(json.dumps(request)); env=os.environ.copy()
    if 'gpu' in a: env['CUDA_VISIBLE_DEVICES']=str(a['gpu'])
    env['OMP_NUM_THREADS']='1'; log=root/'visibility.log'
    python=ctx.resources['gaussian_python']
    with log.open('w') as f: proc=subprocess.run([python,str(worker),str(req)],stdout=f,stderr=subprocess.STDOUT,env=env)
    if proc.returncode: raise RuntimeError('Exact alpha contribution audit failed: '+str(log)+'\n'+log.read_text()[-4000:])
    audits={}; crops=[]; panels=[]
    for i,name in enumerate(names):
        def image_path(result):
            path=Path(result['rgb'])/name
            if not path.exists(): path=Path(result['rgb'])/(Path(name).stem+'.png')
            return path
        im0=Image.open(image_path(before)).convert('RGB'); im1=Image.open(image_path(after)).convert('RGB'); im0arr=np.asarray(im0).astype(float)/255; im1arr=np.asarray(im1).astype(float)/255; H,W=im0arr.shape[:2]
        if im1arr.shape!=im0arr.shape: raise RuntimeError('Render framing changed')
        cam=byname[name]; R=np.asarray(cam['rotation'],float); pos=np.asarray(cam['position'],float); fx=float(cam['fx'])*W/cam['width']; fy=float(cam['fy'])*H/cam['height']; cx=float(cam.get('cx',cam['width']/2))*W/cam['width']; cy=float(cam.get('cy',cam['height']/2))*H/cam['height']; xx,yy=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5)
        rays=np.stack([(xx-cx)/fx,(yy-cy)/fy,np.ones_like(xx)],-1)@R.T; denom=rays@n; t=np.divide(-(pos@n+off),denom,out=np.full((H,W),-1.),where=abs(denom)>1e-9); points=pos+rays*t[:,:,None]; planeuv=(points-origin)@B; field=sample_field(planeuv); authorized=np.all((points>=bounds[0])&(points<=bounds[1]),axis=2); analytic=(field>1e-4)&(t>0)&authorized
        def project(points):
            qq=(points-pos)@R; uv=np.stack([fx*qq[:,0]/np.maximum(qq[:,2],1e-9)+cx,fy*qq[:,1]/np.maximum(qq[:,2],1e-9)+cy],1)
            return uv,qq[:,2]
        canvas=Image.new('L',(W,H)); draw=ImageDraw.Draw(canvas); px,z=project(bq[changed]); ss=bs[active].max(1)
        for pt,zz,sd in zip(px,z,ss):
            if zz<=3*sd: continue
            rr=math.ceil(3*max(fx,fy)*sd/(zz-3*sd))+2
            if not np.isfinite(pt).all() or rr>2*max(H,W): continue
            draw.ellipse([pt[0]-rr,pt[1]-rr,pt[0]+rr,pt[1]+rr],fill=255)
        envelope=np.asarray(canvas)>0; delta=im1arr-im0arr; magnitude=np.max(abs(delta),axis=2); l0=im0arr@np.array([.2126,.7152,.0722]); l1=im1arr@np.array([.2126,.7152,.0722]); visible=(l0-l1)>2/255
        def zone(mask): return {'pixels':int(mask.sum()),'mean_abs_rgb_change':float(abs(delta[mask]).mean()) if mask.any() else 0.,'max_abs_rgb_change':float(abs(delta[mask]).max()) if mask.any() else 0.}
        outside=~binary_dilation(envelope,iterations=2); meaningful=magnitude>2/255
        audit={'split':'held_out' if name in held else 'inspection','inside_analytic_contact':zone(analytic),'outside_analytic_contact':zone(~binary_dilation(analytic,iterations=3)),'outside_changed_Gaussian_envelope':zone(outside),'meaningfully_changed_pixels':int(meaningful.sum()),'changed_pixels_outside_analytic_fraction':float((meaningful&~binary_dilation(analytic,iterations=3)).sum()/max(1,meaningful.sum())),'changed_pixels_outside_envelope':int((meaningful&outside).sum()),'support_detail_note':'Rendered relative highpass correlation is diagnostic only; exact SH transport is the texture-preservation invariant.'}
        exact=np.load(root/'visibility'/('%03d.npz'%i)); marker=exact['marker']; weighted=exact['weighted']; f0=exact['before']; f1=exact['after']; predicted=exact['delta']; fd=f0-f1; dark=fd@np.array([.2126,.7152,.0722])
        plane_distance=sample_distance(planeuv); ring=analytic&(plane_distance>step)&(plane_distance<.65*radius)
        visible_support=ring&(marker[:,:,0]>.2)&(marker[:,:,2]<.05); near=analytic&(plane_distance<max(.15*radius,2*step))&(marker[:,:,0]>.2)&(marker[:,:,2]<.05)
        def exact_zone(mask):
            count=int(mask.sum())
            return {'pixels':count,'mean_luminance_reduction':float(dark[mask].mean()) if count else None,'fraction_reduced_over_2_255':float((dark[mask]>2/255).mean()) if count else None,'mean_visible_support_alpha_contribution':float(marker[:,:,0][mask].mean()) if count else None,'mean_changed_row_alpha_contribution':float(marker[:,:,1][mask].mean()) if count else None,'mean_large_support_alpha_contribution':float(weighted[:,:,0][mask].mean()) if count else None}
        def visibility_status(mask):
            if mask.sum()<32: return 'inconclusive_occluded_or_insufficient_visible_support'
            if dark[mask].mean()<2/255 or (dark[mask]>2/255).mean()<.1: return 'weak_visible_effect'
            return 'visible_attenuation_measured_requires_visual_review'
        audit['visible_support_ring']=exact_zone(visible_support); audit['visible_contact_boundary']=exact_zone(near); audit['ring_status']=visibility_status(visible_support); audit['contact_boundary_status']=visibility_status(near)
        audit['exact_alpha_audit']={'method':'Full-scene color override; all Gaussian geometry, alpha, depth ordering, occluders and early transmittance termination unchanged','max_rgb_delta_reconstruction_error':float(np.max(abs(fd-predicted))),'mean_rgb_delta_reconstruction_error':float(np.mean(abs(fd-predicted))),'output_saturated_pixels':int(exact['saturated'].max(2).sum()),'clipping_reconstruction':'Unclamped before radiance and support reduction rendered at bounded scale, then output-clipped before differencing','visible_ring_pixels':int(visible_support.sum()),'projected_ring_pixels':int(ring.sum()),'visible_ring_fraction':float(visible_support.sum()/max(1,ring.sum()))}
        audit['outside_authorized_projected_field_float']={'pixels_changed_over_2_255':int(((np.max(abs(fd),2)>2/255)&~binary_dilation(analytic,iterations=3)).sum()),'max_abs_rgb_change':float(np.max(abs(fd[~binary_dilation(analytic,iterations=3)]))) if (~binary_dilation(analytic,iterations=3)).any() else 0.}
        heat=np.zeros((H,W,3),np.uint8); heat[:,:,1]=np.uint8(np.clip(marker[:,:,0]*255,0,255)); heat[:,:,0]=np.uint8(np.clip(marker[:,:,2]*255,0,255)); heat[visible_support,2]=255; Image.fromarray(heat).save(root/('support_visibility_%03d.png'%i))
        detail=visible&analytic
        if detail.sum()>32:
            hp0=l0/np.maximum(gaussian_filter(l0,2),.02)-1; hp1=l1/np.maximum(gaussian_filter(l1,2),.02)-1; audit['visible_support_relative_highpass_correlation']=float(np.corrcoef(hp0[detail],hp1[detail])[0,1]) if hp0[detail].std()>1e-8 and hp1[detail].std()>1e-8 else None
        assetpx,az=project(aq[valid]); visiblepx=assetpx[az>0]
        if len(visiblepx):
            crop_lo=np.floor(np.quantile(visiblepx,.005,axis=0)-12).astype(int); crop_hi=np.ceil(np.quantile(visiblepx,.995,axis=0)+12).astype(int); ys,xs=np.where(analytic)
            if len(xs): crop_lo=np.minimum(crop_lo,[xs.min()-6,ys.min()-6]); crop_hi=np.maximum(crop_hi,[xs.max()+7,ys.max()+7])
            box=(max(0,int(crop_lo[0])),max(0,int(crop_lo[1])),min(W,int(crop_hi[0])),min(H,int(crop_hi[1])))
            if box[2]>box[0] and box[3]>box[1]:
                c0=im0.crop(box); c1=im1.crop(box); scale=min(3.,360/max(c0.size)); size=(max(1,round(c0.width*scale)),max(1,round(c0.height*scale))); c0=c0.resize(size); c1=c1.resize(size); panel=Image.new('RGB',(2*size[0],size[1]+25),'white'); panel.paste(c0,(0,25)); panel.paste(c1,(size[0],25)); pd=ImageDraw.Draw(panel); pd.text((3,5),name+' before',fill='black'); pd.text((size[0]+3,5),'soft occlusion',fill='black'); crop=root/('contact_%03d.png'%i); panel.save(crop); crops.append(str(crop)); panels.append(panel); audit['crop']=str(crop); audit['crop_box']=box
        audits[name]=audit
    comparison=None
    if panels:
        combined=Image.new('RGB',(max(x.width for x in panels),sum(x.height for x in panels)),'white'); y=0
        for panel in panels: combined.paste(panel,(0,y)); y+=panel.height
        comparison=root/'contact_comparison.png'; combined.save(comparison)
    review_reasons=[]
    if gap>min(.05*radius,.5*core_width): review_reasons.append('Finite asset base is above fitted observed support by more than half the narrow contact width or 5% of asset radius; correct placement if visible across cameras')
    if residual90>.15*radius: review_reasons.append('Observed support anchors have substantial thickness/nonplanarity; review plane and bounded evidence')
    report={'method':'Observed support covariance-integrated multilevel soft occlusion; no image fitting','requires_placement_review':bool(review_reasons),'review_reasons':review_reasons,'preservation':checks,'asset_radius':radius,'support':{'input_normal':original_n.tolist(),'input_offset':original_off,'normal':n.tolist(),'offset':off,'fit_shift':shift,'fit_angle_degrees':angle,'anchor_count':len(anchor_ids),'held_out_anchor_count':int(test.sum()),'held_out_absolute_residual_p90':residual90,'robust_residual_scale':mad,'support_slab_halfwidth':slab,'selected_evidence_rows':len(ids),'excluded_oversize_support_rows':int((~compact_support).sum()),'eligible_support_rows':int(support_eligible.sum()),'changed_larger_support_rows':int((active&(bs.max(1)>.12*radius)).sum()),'covariance_quadrature_order':order,'covariance_samples_per_row':order**3,'normal_layer_width':slab},'footprint':{'finite_sigma':sigma,'finite_lower_height_quantiles':np.quantile(finite_lower[valid],[0,.001,.01,.05,.5]).tolist(),'center_height_quantiles':np.quantile(ah[valid],[0,.01,.5]).tolist(),'low_height_rows':int(low.sum()),'finite_gap_at_q01':gap,'height_band':band,'core_width':core_width,'soft_width':soft_width,'footprint_area':float(foot.sum()*step*step),'grid_resolution':G,'grid_step':step,'stable_components':int(label(foot)[1])},'occlusion':{'mode':'isotropic_ambient' if light is None else 'explicit_directional','light_direction':None if light is None else light.tolist(),'light_angular_spread_degrees':math.degrees(angular),'maximum_footprint_distance':max_reach,'broad_strength':broad_strength,'height_layers':height_records},'visible_effect_status':{name:audits[name]['ring_status'] for name in names},'changed_support_rows':len(changed),'attenuation_quantiles':np.quantile(attenuation,[0,.1,.5,.9,1]).tolist(),'views':audits,'limitations':['Supplied support evidence must describe the actual object-facing surface; geometry anchor holdout is not exact rendered depth.','Appearance-only attenuation cannot repair geometry or relight the object. Directional lighting is a runtime observation, never inferred.','A single SH multiplier per finite support row cannot produce a spatially exact shadow within that row. Projected spill is measured and may require tighter support selection.','No image targets or validation gradients are used.']}
    rp=root/'report.json'; rp.write_text(json.dumps(report,indent=2,allow_nan=False))
    return {'model':str(model),'point_cloud':str(out),'report':str(rp),'contact_field':str(root/'contact_field.npz'),'footprint_preview':str(root/'footprint.png'),'requires_placement_review':bool(review_reasons),'review_reasons':review_reasons,'preservation':checks,'support':report['support'],'footprint':report['footprint'],'occlusion':report['occlusion'],'visible_effect_status':report['visible_effect_status'],'visibility_directory':str(root/'visibility'),'changed_support_rows':len(changed),'attenuation_quantiles':report['attenuation_quantiles'],'contact_crops':crops,'comparison':str(comparison) if comparison else None,'view_diagnostics':audits,'renders':after}
