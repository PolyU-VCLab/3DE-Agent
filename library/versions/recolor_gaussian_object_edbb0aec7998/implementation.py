from concurrent.futures import ThreadPoolExecutor
import os, sys, json, subprocess
from pathlib import Path

WORKER = r'''
import sys, json, math, hashlib, shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter, map_coordinates
from scipy.stats import binned_statistic_dd
from plyfile import PlyData
cfg=json.load(open(sys.argv[1])); root=Path(cfg['_root']); stage=sys.argv[2]
C0=.28209479177387814; LUMA=np.array([.2126,.7152,.0722])
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()
def ply_path(p):
    p=Path(p)
    if p.is_file(): return p
    fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
    if not fs: raise ValueError('No Gaussian PLY found')
    return max(fs,key=lambda f:int(f.parent.name.split('_')[-1]))
def fields(v,p): return sorted([k for k in v.dtype.names if k.startswith(p)],key=lambda k:int(k.rsplit('_',1)[1]))
def xyz(v): return np.stack([v[k] for k in ['x','y','z']],1).astype(float)
source=ply_path(cfg['model']); ply=PlyData.read(str(source)); v=ply['vertex'].data
if ply.text or ply.byte_order not in ['<','=']: raise ValueError('Binary native/little-endian PLY required for byte-preserving updates')
ks=fields(v,'f_rest_'); K=len(ks)//3+1; degree=round(math.sqrt(K)-1)
if K!=(degree+1)**2 or len(ks)!=3*(K-1) or degree>3: raise ValueError('Supported SH degree is 0..3')
required=['x','y','z','opacity']+['scale_'+str(j) for j in range(3)]+['rot_'+str(j) for j in range(4)]+['f_dc_'+str(j) for j in range(3)]
if any(k not in v.dtype.names for k in required): raise ValueError('Not a standard Gaussian PLY')
lookup={c['img_name']:c for c in json.load(open(cfg['cameras']))}; views=cfg['train_views']+cfg['validation_views']
for name in views:
    if name not in lookup: raise ValueError('Unregistered view '+name)
    c=lookup[name]; R=np.asarray(c['rotation'])
    if R.shape!=(3,3) or not np.allclose(R.T@R,np.eye(3),atol=1e-4): raise ValueError('Cameras must contain C2W rotations')
    if c['fx']<=0 or c['fy']<=0: raise ValueError('Invalid camera intrinsics')
def image(p,c,mask=False):
    im=Image.open(p).convert('L' if mask else 'RGB'); w,h=c['width'],c['height']
    if abs(im.width/im.height-w/h)>.015: raise ValueError('Image aspect differs from registered camera: '+str(p))
    return np.asarray(im.resize((w,h),Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR),dtype='float32')/255

def frame(name):
    c=lookup[name]; m=image(cfg['masks'][name],c,True)>.5
    if m.sum()<16: raise ValueError('Empty or tiny mask for '+name)
    d=np.load(cfg['_renders'][name]['depth']).squeeze()
    if d.ndim!=2: raise ValueError('Expected native depth array')
    if d.shape!=(c['height'],c['width']): d=np.array(Image.fromarray(d.astype('float32')).resize((c['width'],c['height']),Image.Resampling.NEAREST))
    return {'name':name,'c':c,'m':m,'depth':d,'R':np.asarray(c['rotation']),'C':np.asarray(c['position'])}
def project(q,f):
    c=f['c']; cam=(q-f['C'])@f['R']; z=cam[:,2]; zz=np.maximum(z,1e-8)
    u=cam[:,0]/zz*c['fx']+c.get('cx',c['width']/2); w=cam[:,1]/zz*c['fy']+c.get('cy',c['height']/2)
    return u,w,z,cam

def footprint(q,inds,f):
    # Anisotropic covariance projected with the perspective Jacobian.
    u,w,z,cam=project(q,f); n=len(q)
    scale=np.exp(np.clip(np.stack([v['scale_'+str(j)][inds] for j in range(3)],1),-25,12))
    quat=np.stack([v['rot_'+str(j)][inds] for j in range(4)],1).astype(float); quat/=np.maximum(np.linalg.norm(quat,axis=1,keepdims=True),1e-12)
    a,b,c,d=quat.T; R=np.empty((n,3,3))
    R[:,0,0]=1-2*(c*c+d*d); R[:,0,1]=2*(b*c-a*d); R[:,0,2]=2*(b*d+a*c)
    R[:,1,0]=2*(b*c+a*d); R[:,1,1]=1-2*(b*b+d*d); R[:,1,2]=2*(c*d-a*b)
    R[:,2,0]=2*(b*d-a*c); R[:,2,1]=2*(c*d+a*b); R[:,2,2]=1-2*(b*b+c*c)
    axes=np.einsum('ij,njk->nik',f['R'].T,R)*scale[:,None,:]
    zz=np.maximum(z,1e-5); ju=f['c']['fx']/zz[:,None]*(axes[:,0,:]-cam[:,0:1]/zz[:,None]*axes[:,2,:]); jv=f['c']['fy']/zz[:,None]*(axes[:,1,:]-cam[:,1:2]/zz[:,None]*axes[:,2,:])
    xx=(ju*ju).sum(1)+.25; yy=(jv*jv).sum(1)+.25; xy=(ju*jv).sum(1)
    angle=.5*np.arctan2(2*xy,xx-yy); disc=np.sqrt((xx-yy)**2+4*xy*xy); cap=.025*max(f['c']['width'],f['c']['height'])
    s1=np.minimum(np.sqrt(np.maximum((xx+yy+disc)/2,0)),cap); s2=np.minimum(np.sqrt(np.maximum((xx+yy-disc)/2,0)),cap)
    co=np.cos(angle); si=np.sin(angle)
    return u,w,z,np.stack([u,u+s1*co,u-s1*co,u-s2*si,u+s2*si],1),np.stack([w,w+s1*si,w-s1*si,w+s2*co,w-s2*co],1)

def localization():
    fs=[frame(n) for n in cfg['train_views']]; samples=[]
    # Depth is a broad search bound and occlusion cue, never a center-surface requirement.
    for f in fs:
        y,x=np.where(binary_erosion(f['m'],iterations=3)); stride=max(1,len(x)//12000); x=x[::stride]; y=y[::stride]
        z=f['depth'][y,x]; ok=np.isfinite(z)&(z>0); x=x[ok]; y=y[ok]; z=z[ok]; c=f['c']
        if len(z)<16: raise ValueError('Insufficient valid masked depth')
        lim=np.quantile(z,[.005,.995]); good=(z>=lim[0])&(z<=lim[1]); x=x[good]; y=y[good]; z=z[good]
        q=np.stack([(x-c.get('cx',c['width']/2))*z/c['fx'],(y-c.get('cy',c['height']/2))*z/c['fy'],z],1); samples.append(q@f['R'].T+f['C'])
    samples=np.concatenate(samples); lo,hi=np.quantile(samples,[.005,.995],axis=0); span=float(np.linalg.norm(hi-lo))
    if not np.isfinite(span) or span<=1e-8: raise ValueError('Invalid masked world extent')
    lo-=.08*span; hi+=.08*span; ids=[]
    for start in range(0,len(v),150000):
        q=xyz(v[start:start+150000]); ids.append(np.flatnonzero(np.all((q>=lo)&(q<=hi)&np.isfinite(q),1))+start)
    ids=np.concatenate(ids); q=xyz(v[ids]); N=len(ids)
    if N<16: raise ValueError('No points in multiview search region')
    hits=np.zeros(N,np.int16); centers=hits.copy(); contradictions=hits.copy(); available=hits.copy(); supportvotes=hits.copy()
    tol=cfg.get('depth_tolerance_fraction',.04)*span; dil=cfg.get('mask_tolerance',2); perview={}
    for f in fs:
        signed=distance_transform_edt(~f['m']); sm=None
        if f['name'] in cfg.get('support_masks',{}): sm=binary_erosion(image(cfg['support_masks'][f['name']],f['c'],True)>.5,iterations=3)
        c=f['c']; total=0
        for start in range(0,N,50000):
            end=min(N,start+50000); sl=slice(start,end); ii=ids[sl]; u,w,z,us,vs=footprint(q[sl],ii,f)
            ok=(z>0)&(u>=0)&(u<c['width'])&(w>=0)&(w<c['height']); available[sl]+=ok
            uu=np.rint(np.clip(u,0,c['width']-1)).astype(int); vv=np.rint(np.clip(w,0,c['height']-1)).astype(int)
            good=(us>=0)&(us<c['width'])&(vs>=0)&(vs<c['height'])&(z[:,None]>0)
            us=np.rint(np.clip(us,0,c['width']-1)).astype(int); vs=np.rint(np.clip(vs,0,c['height']-1)).astype(int)
            samp=(signed[vs,us]<=dil)&good; coverage=(samp*np.array([.4,.15,.15,.15,.15])[None]).sum(1)
            inside=(coverage>=.3)&ok; hits[sl]+=inside; centers[sl]+=(signed[vv,uu]<=dil)&ok
            dep=f['depth'][vv,uu]; near=np.isfinite(dep)&(dep>0)&(z<=dep+tol)
            contradictions[sl]+=(~samp.any(1))&ok&near; total+=int(inside.sum())
            if sm is not None:
                compact=np.exp(np.stack([v['scale_'+str(j)][ii] for j in range(3)],1)).max(1)<cfg.get('compact_scale_fraction',.009)*span
                anch=ok&sm[vv,uu]&compact&(np.abs(z-dep)<tol)&(~f['m'][vv,uu]); supportvotes[sl]+=anch
        perview[f['name']]={'footprint_hits':total}
    keep=(hits>=cfg.get('min_views',2))&(contradictions<=cfg.get('max_contradictions',1)); before=int(keep.sum()); plane=None; height=np.full(N,np.nan)
    if cfg.get('support_masks'):
        si=np.flatnonzero(supportvotes); anchors=q[si]
        if len(anchors)<50: raise ValueError('Too few compact support anchors; check support masks')
        rng=np.random.default_rng(23)
        if len(anchors)>25000: anchors=anchors[rng.choice(len(anchors),25000,replace=False)]
        up=-np.mean([f['R'][:,1] for f in fs],axis=0); up/=max(np.linalg.norm(up),1e-12); eps=cfg.get('support_plane_tolerance_fraction',.005)*span; best=0; winner=None
        for _ in range(500):
            a,b,c=anchors[rng.choice(len(anchors),3,replace=False)]; normal=np.cross(b-a,c-a); normal/=max(np.linalg.norm(normal),1e-12)
            if abs(normal@up)<.65: continue
            offset=-normal@a; inlier=np.abs(anchors@normal+offset)<eps; count=int(inlier.sum())
            if count>best: winner=inlier; best=count
        if winner is None or best<max(50,.08*len(anchors)): raise ValueError('No reliable support plane in observed anchors')
        # Mean-centered orthogonal least squares preserves the observed plane.
        for _ in range(3):
            sp=anchors[winner]; center=np.mean(sp,axis=0); _,_,vh=np.linalg.svd(sp-center,full_matrices=False); normal=vh[-1]; offset=-normal@center; winner=np.abs(anchors@normal+offset)<eps
        sp=anchors[winner]; residual=float(np.median(np.abs(sp@normal+offset)))
        if len(sp)<50 or residual>eps or abs(normal@up)<.65: raise ValueError('Support-plane refit inconsistent with anchors')
        if normal@up<0: normal=-normal; offset=-offset
        if not keep.any(): raise ValueError('No multiview object rows')
        if np.median(q[keep]@normal+offset)<0: normal=-normal; offset=-offset
        height=q@normal+offset; clearance=cfg.get('support_clearance_fraction',.003)*span; keep&=(height>clearance)
        plane={'normal':normal.tolist(),'offset':float(offset),'anchors':len(si),'ransac_inliers':best,'refit_inliers':len(sp),'sampled_anchors':len(anchors),'tolerance':eps,'clearance':clearance,'residual_median':residual}
    selected=ids[keep]
    if len(selected)<16: raise ValueError('Localization selected too few rows')
    if len(selected)>.6*len(v): raise ValueError('Selection covers most of scene; masks or coverage are ambiguous')
    meta={'source_sha256':sha(source),'vertex_count':len(v),'selection_views':cfg['train_views'],'validation_views':cfg['validation_views'],'masks':cfg.get('masks',{}),'support_masks':cfg.get('support_masks',{}),'prompt':cfg.get('prompt'),'world_span':span,'support_plane':plane,'candidate_count':N,'before_support':before,'selected_count':len(selected),'per_view':perview,'notes':['Depth is a broad bound and occlusion cue, not a mandatory near-depth test.','Five covariance footprint samples; compact-center observed support anchors.','Held-out masks/cameras never contribute to selection.','No support protection inferred without support masks.','Overlays show projected selected centers, including occluded centers; use actual transfer renders to judge spill.']}
    path=root/'selection.npz'; np.savez_compressed(path,indices=selected,metadata=np.array(json.dumps(meta)))
    np.savez_compressed(root/'selection_diagnostics.npz',candidate_indices=ids,hits=hits,center_hits=centers,contradictions=contradictions,available=available,support_votes=supportvotes,height=height,selected=keep)
    json.dump(meta,open(root/'selection_report.json','w'),indent=2); overlays=[]
    for name in views:
        c=lookup[name]; f={'c':c,'R':np.asarray(c['rotation']),'C':np.asarray(c['position'])}; u,w,z,_=project(q[keep],f)
        im=image(cfg['_renders'][name]['rgb'],c); points=np.zeros((c['height'],c['width']),bool); ok=(z>0)&(u>=0)&(u<c['width'])&(w>=0)&(w<c['height'])
        uu=np.rint(np.clip(u[ok],0,c['width']-1)).astype(int); vv=np.rint(np.clip(w[ok],0,c['height']-1)).astype(int); points[vv,uu]=1; points=binary_dilation(points,iterations=1); im[points]=im[points]*.45+np.array([1,.25,0])*.55
        op=root/('selection_'+str(len(overlays)).zfill(3)+'.png'); Image.fromarray((np.clip(im,0,1)*255).astype('uint8')).save(op); overlays.append(str(op))
    return {'selection':str(path),'selection_report':str(root/'selection_report.json'),'diagnostics':str(root/'selection_diagnostics.npz'),'selected_count':len(selected),'support_plane':plane,'overlays':overlays}

def basis(d):
    x,y,z=np.moveaxis(d,-1,0); ar=[np.ones_like(x)*C0]
    if degree>=1: ar += [-.4886025119029199*y,.4886025119029199*z,-.4886025119029199*x]
    if degree>=2: ar += [1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*z*z-x*x-y*y),-1.0925484305920792*x*z,.5462742152960396*(x*x-y*y)]
    if degree>=3: ar += [-.5900435899266435*y*(3*x*x-y*y),2.890611442640554*x*y*z,-.4570457994644658*y*(4*z*z-x*x-y*y),.3731763325901154*z*(2*z*z-3*x*x-3*y*y),-.4570457994644658*x*(4*z*z-x*x-y*y),1.445305721320277*z*(x*x-y*y),-.5900435899266435*x*(x*x-3*y*y)]
    return np.stack(ar,-1)

def transfer():
    art=np.load(cfg['selection'],allow_pickle=False); sel=np.asarray(art['indices'],dtype=np.int64); meta=json.loads(str(art['metadata']))
    if meta['source_sha256']!=sha(source) or meta['vertex_count']!=len(v): raise ValueError('Selection is not bound to this exact source PLY')
    if set(meta['selection_views'])&set(cfg['validation_views']): raise ValueError('Validation views were used for selection')
    if set(meta['selection_views'])!=set(cfg['train_views']): raise ValueError('Transfer train views must match selection provenance')
    if sel.ndim!=1 or len(sel)<16 or np.any(sel<0) or np.any(sel>=len(v)) or np.any(np.diff(sel)<=0): raise ValueError('Invalid selection indices')
    q=xyz(v[sel]); dc=np.stack([v['f_dc_'+str(j)][sel] for j in range(3)],1); Y=dc@LUMA*C0+.5
    if not np.isfinite(Y).all(): raise ValueError('Nonfinite selected source SH')
    G=cfg.get('illumination_grid',18); lo,hi=np.quantile(q,[.005,.995],axis=0); scale=np.maximum(hi-lo,.01*np.linalg.norm(hi-lo)); qq=np.clip((q-lo)/scale,0,1)*(G-1)
    sourceY=np.clip(Y,.005,1.5); lim=np.quantile(sourceY,[.05,.95]); robust=np.clip(sourceY,*lim)
    grid=binned_statistic_dd(qq,robust,statistic='median',bins=G,range=[[-.5,G-.5]]*3).statistic; valid=np.isfinite(grid); smooth=gaussian_filter(np.nan_to_num(grid),1.3)/np.maximum(gaussian_filter(valid.astype(float),1.3),1e-8)
    low=np.maximum(map_coordinates(smooth,qq.T,order=1,mode='nearest'),.02); med=float(np.median(low))
    target=np.asarray(cfg['target_rgb'],float); yt=float(target@LUMA); brightness=cfg.get('brightness',max(.13,yt)); chroma=target/yt if yt>1e-6 else np.ones(3); ceiling=cfg.get('max_luminance',max(.4,brightness*1.8)); floor=min(.006,brightness*.08)
    db=cfg.get('detail_bound',.35); base=brightness*(low/med)**cfg.get('illumination_retention',.9); detail=cfg.get('detail_retention',.4)*db*np.tanh((sourceY-low)/db); base=(base+detail)[:,None]*chroma[None,:]
    # Sphere samples constrain extrapolation; exact train-camera directions emphasize observed views.
    S=max(48,3*K); t=np.arange(S); zz=1-2*(t+.5)/S; phi=t*np.pi*(3-np.sqrt(5)); dirs=np.stack([np.sqrt(1-zz*zz)*np.cos(phi),np.sqrt(1-zz*zz)*np.sin(phi),zz],1); B0=basis(dirs)
    centers=np.array([lookup[n]['position'] for n in cfg['train_views']]); D=len(centers); weights=np.r_[np.ones(S),np.full(D,3.)]
    dst=root/'model'; out=dst/'point_cloud/iteration_1/point_cloud.ply'; out.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,out)
    # plyfile opens path strings read-only; explicitly pass a writable file for a persistent mmap.
    handle=open(out,'r+b'); dest=PlyData.read(handle,mmap='r+'); vv=dest['vertex'].data
    fit_error=0.; sat=0; samples_n=0; new_dc=[]; old_directional=[]; new_directional=[]
    for start in range(0,len(sel),4096):
        end=min(len(sel),start+4096); inds=sel[start:end]; n=len(inds); coeff=np.empty((n,3,K)); coeff[:,:,0]=dc[start:end]
        if ks: coeff[:,:,1:]=np.stack([v[k][inds] for k in ks],1).reshape(n,3,K-1)
        if not np.isfinite(coeff).all(): raise ValueError('Nonfinite source SH coefficients')
        lum=np.einsum('nck,c->nk',coeff,LUMA); d=q[start:end,None,:]-centers[None,:,:]; d/=np.maximum(np.linalg.norm(d,axis=2,keepdims=True),1e-9); B=np.concatenate([np.broadcast_to(B0,(n,S,K)),basis(d)],1)
        residual=np.einsum('nsk,nk->ns',B[:,:,1:],lum[:,1:]) if K>1 else np.zeros((n,S+D)); rb=cfg.get('directional_bound',.25); directional=cfg.get('directional_retention',.45)*rb*np.tanh(residual/rb)
        raw=base[start:end,None,:]+directional[:,:,None]; mapped=np.clip(raw,floor,ceiling); sat+=int(((raw<=floor)|(raw>=ceiling)).sum()); samples_n+=mapped.size
        gram=np.einsum('nsk,nsl,s->nkl',B,B,weights); gram+=np.eye(K)[None]*1e-5; rhs=np.einsum('nsk,nsc,s->nkc',B,mapped-.5,weights); fitted=np.linalg.solve(gram,rhs).transpose(0,2,1); pred=np.einsum('nsk,nck->nsc',B,fitted)+.5; fit_error+=float(((pred-mapped)**2).sum())
        for j in range(3): vv['f_dc_'+str(j)][inds]=fitted[:,j,0]
        flat=fitted[:,:,1:].reshape(n,-1)
        for j,k in enumerate(ks): vv[k][inds]=flat[:,j]
        new_dc.append(fitted[:,:,0]@LUMA*C0+.5); old_directional.append(float(np.mean(np.abs(residual)))); new_directional.append(float(np.mean(np.abs(pred@LUMA-(fitted[:,:,0]@LUMA*C0+.5)[:,None]))))
    ob=vv
    while ob is not None:
        if hasattr(ob,'flush'): ob.flush(); break
        ob=getattr(ob,'base',None)
    handle.close(); preserved=True; frozen=True; shnames=fields(v,'f_dc_')+ks
    for start in range(0,len(v),100000):
        end=min(len(v),start+100000); keep=np.ones(end-start,bool); keep[sel[(sel>=start)&(sel<end)]-start]=False
        if v[start:end][keep].tobytes()!=vv[start:end][keep].tobytes(): preserved=False
        for k in v.dtype.names:
            if k not in shnames and v[k][start:end].tobytes()!=vv[k][start:end].tobytes(): frozen=False
    if not preserved or not frozen: raise RuntimeError('Exact preservation failed')
    shutil.copy2(cfg['cameras'],dst/'cameras.json'); modeldir=source.parent.parent.parent
    for name in ['cfg_args','exposure.json']:
        f=modeldir/name
        if f.exists(): shutil.copy2(f,dst/name)
    if not (dst/'cfg_args').exists(): (dst/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dst)))
    np.savez_compressed(root/'photometric_decomposition.npz',indices=sel,source_luminance=Y,low_frequency=low,target_base=base,voxel_medians=grid,voxel_smooth=smooth,source_bounds=np.array([lo,hi])); newY=np.concatenate(new_dc)
    report={'selected_count':len(sel),'sh_degree':degree,'brightness':brightness,'target_rgb':target.tolist(),'source_luminance_quantiles':np.quantile(Y,[.05,.25,.5,.75,.95]).tolist(),'new_dc_luminance_quantiles':np.quantile(newY,[.05,.25,.5,.75,.95]).tolist(),'source_low_frequency_median':med,'sample_fit_rmse':math.sqrt(fit_error/samples_n),'clipped_sample_fraction':sat/samples_n,'mean_directional_absolute_before':float(np.mean(old_directional)),'mean_directional_absolute_after':float(np.mean(new_directional)),'unselected_serialized_rows_exact':preserved,'nonappearance_properties_exact':frozen,'camera_bytes_exact':sha(cfg['cameras'])==sha(dst/'cameras.json'),'source_sha256':meta['source_sha256'],'output_sha256':sha(out),'selection_provenance':meta,'limitations':['Spatial luminance smoothing is heuristic; baked shadows and paint/reflectance cannot be uniquely separated.','Finite SH can overshoot between samples. Review rendered views and fit diagnostics.','Support assumes a dominant image-up surface. No plane protection without support masks.','Very dark cavities and contact fringes may remain.']}
    json.dump(report,open(root/'transfer_report.json','w'),indent=2)
    return {'model':str(dst),'point_cloud':str(out),'selection':cfg['selection'],'decomposition':str(root/'photometric_decomposition.npz'),'transfer_report':str(root/'transfer_report.json'),'preservation':{k:report[k] for k in ['unselected_serialized_rows_exact','nonappearance_properties_exact','camera_bytes_exact']},'photometric':{k:report[k] for k in ['brightness','source_luminance_quantiles','new_dc_luminance_quantiles','sample_fit_rmse','clipped_sample_fraction']}}
result=localization() if stage=='localize' else transfer(); json.dump(result,open(root/(stage+'_result.json'),'w'),indent=2)
'''

def run(arguments, ctx):
    a=dict(arguments); train=a['train_views']; val=a['validation_views']; mode=a.get('mode', 'transfer' if a.get('selection') else 'edit')
    if len(set(train))!=len(train) or len(set(val))!=len(val) or set(train)&set(val): raise ValueError('Selection and held-out views must be unique and disjoint')
    if a.get('min_views',2)>len(train): raise ValueError('min_views exceeds train view count')
    if mode=='transfer' and not a.get('selection'): raise ValueError('transfer requires a hash-bound selection artifact')
    if mode!='transfer' and not a.get('masks') and not a.get('prompt'): raise ValueError('Supply runtime masks or a semantic prompt')
    if mode!='localize' and 'target_rgb' not in a: raise ValueError('Transfer requires explicit target_rgb')
    root=ctx.path('analytic_recolor'); root.mkdir(exist_ok=True); a['_root']=str(root); worker=ctx.path('analytic_recolor_worker.py'); worker.write_text(WORKER); python=sys.executable
    masks=dict(a.get('masks',{})); supports=dict(a.get('support_masks',{}))
    if mode=='transfer':
        code="import json,numpy as np,sys; print(json.dumps(json.loads(str(np.load(sys.argv[1],allow_pickle=False)['metadata']))))"; meta=json.loads(subprocess.check_output([python,'-c',code,a['selection']],text=True)); masks={**meta.get('masks',{}),**masks}; supports={**meta.get('support_masks',{}),**supports}
        if not a.get('prompt') and meta.get('prompt'): a['prompt']=meta['prompt']
    renders=dict(a.get('reference_renders',{})); names=train+val; missing=[n for n in names if n not in renders]
    if missing:
        out=ctx.call('render_gaussian',{'model':a['model'],'cameras':a['cameras'],'views':missing,'resolution':a.get('resolution',729)})
        for n in missing: renders[n]={'rgb':str(Path(out['rgb'])/n),'depth':str(Path(out['depth'])/Path(n).with_suffix('.npy'))}
    def segment(name,prompt):
        r=ctx.call('segment_image',{'image':renders[name]['rgb'],'prompt':prompt,'threshold':.4}); ins=r.get('instances',[])
        if not ins: raise ValueError('No segmentation for '+name+'; supply observed mask')
        if len(ins)>1 and 'instance_index' not in a: raise ValueError('Multiple instances; supply masks or instance_index')
        return ins[a.get('instance_index',0)]['mask']
    pending=[('masks',n,a['prompt']) for n in names if n not in masks and a.get('prompt')]
    pending += [('supports',n,a['support_prompt']) for n in train if mode!='transfer' and n not in supports and a.get('support_prompt')]
    with ThreadPoolExecutor(max_workers=min(8,max(1,len(pending)))) as pool:
        futures={(kind,n):pool.submit(segment,n,prompt) for kind,n,prompt in pending}
        for kind,n,prompt in pending:
            (masks if kind=='masks' else supports)[n]=futures[(kind,n)].result()
    for n in train:
        if n not in masks: raise ValueError('Missing selection mask '+n)
    a['masks']=masks; a['support_masks']=supports; a['_renders']=renders; env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def execute(stage):
        config=root/'config.json'; config.write_text(json.dumps(a)); log=root/(stage+'.log')
        with log.open('w') as f: p=subprocess.run([python,str(worker),str(config),stage],env=env,stdout=f,stderr=subprocess.STDOUT,timeout=1800)
        if p.returncode: raise RuntimeError(stage+' failed: '+str(log)+'\n'+log.read_text()[-6000:])
        return json.loads((root/(stage+'_result.json')).read_text())
    local={}
    if mode!='transfer':
        local=execute('localize'); a['selection']=local['selection']
        if mode=='localize': return {**local,'before':renders,'held_out_views':val}
    result=execute('transfer'); after=ctx.call('render_gaussian',{'model':result['model'],'cameras':a['cameras'],'views':names,'resolution':a.get('resolution',729)})
    from PIL import Image
    import numpy as np
    from scipy.ndimage import gaussian_filter, binary_dilation, binary_erosion
    metrics={}; comparisons=[]
    for i,n in enumerate(names):
        p=str(Path(after['rgb'])/n); ai=Image.open(p).convert('RGB'); wh=ai.size; A=np.asarray(ai,dtype=float)/255; B=np.asarray(Image.open(renders[n]['rgb']).convert('RGB').resize(wh),dtype=float)/255; rec={'held_out':n in val,'before':renders[n]['rgb'],'after':p}
        if n in masks:
            m=np.asarray(Image.open(masks[n]).convert('L').resize(wh,Image.Resampling.NEAREST))>127; inner=binary_erosion(m,iterations=2); outside=~binary_dilation(m,iterations=4)
            if inner.sum()>16:
                y=A@np.array([.2126,.7152,.0722]); by=B@np.array([.2126,.7152,.0722]); hp=y-gaussian_filter(y,2); bhp=by-gaussian_filter(by,2)
                rec.update(luminance_quantiles=np.quantile(y[inner],[.1,.5,.9]).tolist(),fraction_below_022=float((y[inner]<.22).mean()),highpass_rms=float(np.sqrt(np.mean(hp[inner]**2))),source_highpass_rms=float(np.sqrt(np.mean(bhp[inner]**2))),highpass_retention=float(np.sqrt(np.mean(hp[inner]**2)/max(np.mean(bhp[inner]**2),1e-12))),highpass_correlation=float(np.corrcoef(hp[inner],bhp[inner])[0,1]) if np.std(hp[inner])>1e-9 and np.std(bhp[inner])>1e-9 else None)
            if outside.any(): rec['outside_mae']=float(np.abs(A-B)[outside].mean()); rec['outside_max']=float(np.abs(A-B)[outside].max())
            yy,xx=np.where(m)
            if len(xx):
                pad=max(4,round(.02*max(wh))); box=(max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),min(wh[0],int(xx.max())+pad+1),min(wh[1],int(yy.max())+pad+1)); before=Image.fromarray((B*255).round().astype('uint8')).crop(box); aft=ai.crop(box); canvas=Image.new('RGB',(before.width*2,before.height)); canvas.paste(before,(0,0)); canvas.paste(aft,(before.width,0)); cp=root/('comparison_'+str(i).zfill(3)+'.png'); canvas.save(cp); comparisons.append(str(cp))
        if n in supports:
            sm=np.asarray(Image.open(supports[n]).convert('L').resize(wh,Image.Resampling.NEAREST))>127; sm=binary_erosion(sm,iterations=2)
            if sm.any(): rec['support_mae']=float(np.abs(A-B)[sm].mean()); rec['support_changed_fraction']=float((np.max(np.abs(A-B),axis=2)[sm]>2/255).mean())
        metrics[n]=rec
    mp=root/'render_metrics.json'; mp.write_text(json.dumps(metrics,indent=2)); return {**result,'localization':local,'before':renders,'after':after,'render_metrics':str(mp),'metrics':metrics,'comparisons':comparisons,'images':comparisons,'held_out_views':val,'note':'Held-out cameras and masks never feed selection or SH fitting. Render metrics are diagnostics, not a perceptual success guarantee.'}
