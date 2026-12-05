import json, os, subprocess, sys, shutil
from pathlib import Path

WORKER = r'''
import json, math, shutil, sys, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from plyfile import PlyData, PlyElement
from scipy.ndimage import binary_dilation, distance_transform_edt, map_coordinates, gaussian_filter
from scipy.spatial import cKDTree, ConvexHull
from scipy.spatial.transform import Rotation
cfg=json.load(open(sys.argv[1])); root=Path(cfg['_root']); stage=sys.argv[2]

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()
def plypath(p):
    p=Path(p)
    if p.is_file(): return p
    files=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
    if not files: raise ValueError('No Gaussian PLY under '+str(p))
    return max(files,key=lambda x:int(x.parent.name.rsplit('_',1)[1]))
def fields(v,p): return sorted([k for k in v.dtype.names if k.startswith(p)],key=lambda x:int(x.rsplit('_',1)[1]))
def xyz(v): return np.stack([v[k] for k in ['x','y','z']],1).astype(float)
def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-80,80)))
def indices(value,n):
    if value is None: return np.zeros(n,bool)
    if isinstance(value,str):
        value=np.load(value,allow_pickle=False)
        if isinstance(value,np.lib.npyio.NpzFile):
            keys=[k for k in ['indices','remove'] if k in value]
            if len(keys)!=1: raise ValueError('NPZ needs one indices or remove key; export .npy to disambiguate')
            value=value[keys[0]]
    a=np.asarray(value)
    if a.dtype==bool:
        if a.shape!=(n,): raise ValueError('Boolean index mask has wrong original row count')
        return a.copy()
    if a.ndim!=1 or (len(a) and (not np.issubdtype(a.dtype,np.integer) or a.min()<0 or a.max()>=n)): raise ValueError('Invalid Gaussian indices')
    out=np.zeros(n,bool); out[a.astype(np.int64)]=True; return out

def inbounds(p,b):
    b=np.asarray(b,float)
    if b.shape!=(2,3) or not np.isfinite(b).all() or np.any(b[1]<=b[0]): raise ValueError('Expected finite nonempty world AABB')
    return ((p>=b[0])&(p<=b[1])).all(1)
cams=json.load(open(cfg['cameras']))
if not isinstance(cams,list): raise ValueError('Expected standard cameras.json list with C2W rotation and position')
lookup={c['img_name']:c for c in cams}
if len(lookup)!=len(cams): raise ValueError('Duplicate camera names')
for c in cams:
    R=np.asarray(c['rotation'],float)
    if not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0: raise ValueError('Invalid C2W rotation')
def camera(name):
    if name not in lookup: raise ValueError('Unregistered camera '+name)
    return lookup[name]
def project(p,c,w,h):
    q=(p-np.asarray(c['position']))@np.asarray(c['rotation']); z=q[:,2]; den=np.maximum(z,1e-12)
    x=(q[:,0]/den*c['fx']+c.get('cx',c['width']/2))*w/c['width']; y=(q[:,1]/den*c['fy']+c.get('cy',c['height']/2))*h/c['height']
    return np.stack([x,y],1),z
def maskload(path,c,dilate=0):
    im=Image.open(path).convert('L'); w,h=im.size
    if abs(w/h-c['width']/c['height'])>.01: raise ValueError('Mask aspect ratio differs from registered camera')
    m=np.asarray(im)>127
    return binary_dilation(m,iterations=dilate) if dilate else m

def mask_votes(p,masks,dilation=0,axes=None,depths=None):
    votes=np.zeros(len(p),np.uint16); center_votes=np.zeros(len(p),np.uint16)
    for name,path in masks.items():
        c=camera(name); m=maskload(path,c,dilation); h,w=m.shape; depth=None
        if depths and name in depths:
            depth=np.asarray(np.load(depths[name],allow_pickle=False)).squeeze()
            if depth.ndim!=2 or abs(depth.shape[1]/depth.shape[0]-w/h)>.01: raise ValueError('Depth must be camera-z array with registered aspect ratio')
            if depth.shape!=m.shape: depth=np.asarray(Image.fromarray(depth.astype('float32')).resize((w,h),Image.Resampling.NEAREST))
        for start in range(0,len(p),100000):
            stop=min(start+100000,len(p)); points=p[start:stop]; offsets=[np.zeros_like(points)]
            if axes is not None:
                for j in range(3): offsets += [axes[start:stop,:,j],-axes[start:stop,:,j]]
            anyhit=np.zeros(len(points),bool)
            for k,off in enumerate(offsets):
                uv,z=project(points+off,c,w,h); ij=np.rint(np.clip(uv,-1e8,1e8)).astype(np.int64)
                valid=(z>0)&(ij[:,0]>=0)&(ij[:,0]<w)&(ij[:,1]>=0)&(ij[:,1]<h); ii=np.where(valid)[0]
                hit=np.zeros(len(points),bool); hit[ii]=m[ij[ii,1],ij[ii,0]]
                if depth is not None:
                    ds=np.zeros(len(points)); ds[ii]=depth[ij[ii,1],ij[ii,0]]
                    hit &= np.isfinite(ds)&(ds>0)&(np.abs(z-ds)<=cfg.get('depth_tolerance',cfg['support']['plane_tolerance']*3))
                anyhit |= hit
                if k==0: center_votes[start:stop]+=hit
            votes[start:stop]+=anyhit
    return votes,center_votes

def save_model(v,dest,template=None):
    dest=Path(dest); p=dest/'point_cloud/iteration_1/point_cloud.ply'; p.parent.mkdir(parents=True,exist_ok=True)
    others=[] if template is None else [e for e in template.elements if e.name!='vertex']
    PlyData([PlyElement.describe(v,'vertex')]+others,text=False,byte_order=template.byte_order if template else '<',comments=template.comments if template else [],obj_info=template.obj_info if template else []).write(str(p))
    shutil.copy2(cfg['cameras'],dest/'cameras.json'); n=len(fields(v,'f_rest_')); degree=round(math.sqrt(n/3+1)-1)
    (dest/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dest)))
    source=Path(cfg['model'])
    if source.is_dir() and (source/'exposure.json').is_file(): shutil.copy2(source/'exposure.json',dest/'exposure.json')
    return p

def membership(v,membership,dest):
    v=v.copy()
    for k in fields(v,'f_dc_'): v[k]=(membership.astype(float)-.5)/.28209479177387814
    for k in fields(v,'f_rest_'): v[k]=0
    save_model(v,dest)
def get_render(rec,name):
    p=Path(rec['rgb'])/(Path(name).stem+'.png')
    if not p.is_file():
        found=[Path(x) for x in rec.get('images',[]) if Path(x).stem==Path(name).stem]
        if len(found)!=1: raise ValueError('Cannot resolve rendered view '+name)
        p=found[0]
    return p

if stage=='diagnostics':
    renders=json.load(open(root/'render_results.json')); result=json.load(open(root/'result.json')); reports={}; crops=[]
    for j,name in enumerate(cfg.get('preview_views',[])+cfg.get('held_out_views',[])):
        p0=get_render(renders['before'],name); p1=get_render(renders['after'],name)
        a=np.asarray(Image.open(p0).convert('RGB'),float)/255; b=np.asarray(Image.open(p1).convert('RGB'),float)/255
        rm=np.asarray(Image.open(get_render(renders['removed_membership'],name)).convert('RGB'),float).max(2)/255
        am=np.asarray(Image.open(get_render(renders['added_membership'],name)).convert('RGB'),float).max(2)/255
        m=(rm>.005)|(am>.005); external=name in cfg.get('object_masks',{})
        user=np.asarray(Image.open(cfg['object_masks'][name]).convert('L').resize((a.shape[1],a.shape[0]),Image.Resampling.NEAREST))>127 if external else m
        ring=binary_dilation(m,iterations=4)&~m; outside=~binary_dilation(m,iterations=2); delta=np.abs(a-b)
        report={'held_out':name in cfg.get('held_out_views',[]),'mask_pixels':int(m.sum()),'removed_visible_pixels':int((rm>.005).sum()),'added_visible_pixels':int((am>.005).sum()),'outside_contribution_mae':float(delta[outside].mean()) if outside.any() else None,'outside_contribution_max':float(delta[outside].max()) if outside.any() else None,'outer_boundary_delta_mae':float(delta[ring].mean()) if ring.any() else None,'user_mask_outside_mae':float(delta[~user].mean()) if external and (~user).any() else None}
        band=binary_dilation(m,iterations=3)&~binary_dilation(m,iterations=1)
        for arr,key in [(a,'boundary_gradient_before'),(b,'boundary_gradient_after')]:
            grad=np.zeros(arr.shape[:2]); grad[:-1]+=np.mean(np.abs(arr[1:]-arr[:-1]),2); grad[:,:-1]+=np.mean(np.abs(arr[:,1:]-arr[:,:-1]),2)
            report[key]=float(grad[band].mean()) if band.any() else None
        outdir=root/'diagnostics'; outdir.mkdir(exist_ok=True); stem='%03d'%j
        maskp=outdir/(stem+'_contribution.png'); Image.fromarray(m.astype('uint8')*255).save(maskp)
        overlay=a.copy(); overlay[m]=overlay[m]*.5+np.array([1,.15,0])*.5
        overlayp=outdir/(stem+'_overlay.png'); Image.fromarray(np.uint8(np.clip(overlay,0,1)*255)).save(overlayp)
        yy,xx=np.where(m)
        box=(max(0,xx.min()-20),max(0,yy.min()-20),min(a.shape[1],xx.max()+21),min(a.shape[0],yy.max()+21)) if len(xx) else (0,0,a.shape[1],a.shape[0])
        ims=[Image.fromarray(np.uint8(np.clip(im,0,1)*255)).crop(box) for im in [a,b,overlay]]
        montage=Image.new('RGB',(ims[0].width*3,ims[0].height+22),'white'); draw=ImageDraw.Draw(montage)
        for k,(im,label) in enumerate(zip(ims,['Source','Candidate','Removed/added contribution'])):
            montage.paste(im,(k*im.width,22)); draw.text((k*im.width+3,3),label,fill='black')
        cp=outdir/(stem+'_crop.png'); montage.save(cp); crops.append(str(cp))
        report.update({'before':str(p0),'after':str(p1),'mask':str(maskp),'overlay':str(overlayp),'crop':str(cp)}); reports[name]=report
    result.update({'renders':renders,'view_diagnostics':reports,'crops':crops,'diagnostic_caveat':'Membership renders are occlusion-aware opacity-weighted contributions, not semantic truth. Outside-contribution error measures spill, not independent correctness. Boundary deltas lack hidden-surface ground truth. Held-out views do not enter donor ranking; an object-mask view is not held out from selection.'})
    json.dump(result,open(root/'result.json','w'),indent=2); sys.exit(0)

sourceply=plypath(cfg['model']); template=PlyData.read(str(sourceply)); v=template['vertex'].data.copy(); N=len(v)
required=['x','y','z','opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]+['f_dc_'+str(i) for i in range(3)]
if any(k not in v.dtype.names for k in required): raise ValueError('Not a standard Gaussian PLY')
if any(not np.isfinite(v[k]).all() for k in v.dtype.names): raise ValueError('Nonfinite Gaussian parameters')
if len(fields(v,'f_rest_')) not in [0,9,24,45]: raise ValueError('SH degree must be 0..3')
p=xyz(v); scales=np.exp(np.stack([v['scale_'+str(i)] for i in range(3)],1).astype(float))
if not np.isfinite(scales).all() or (scales<=0).any(): raise ValueError('Invalid scales')
q=np.stack([v['rot_'+str(i)] for i in [1,2,3,0]],1).astype(float)
if (np.linalg.norm(q,axis=1)<1e-12).any(): raise ValueError('Zero quaternion')
axes=Rotation.from_quat(q).as_matrix()*scales[:,None,:]
s=cfg['support']; tol=float(s['plane_tolerance']); maxscale=float(s['max_splat_scale']); compact=scales.max(1)<=maxscale
scope=np.ones(N,bool); supplied=False
if 'indices' in s: scope &= indices(s['indices'],N); supplied=True
if 'bounds' in s: scope &= inbounds(p,s['bounds']); supplied=True
if s.get('masks'):
    sv,_=mask_votes(p,s['masks']); scope &= sv>=min(2,len(s['masks'])); supplied=True
if not supplied: raise ValueError('Bounded plane anchors (indices, bounds, or masks) are required; no unobserved plane is invented')
scope &= compact
if scope.sum()<30: raise ValueError('Fewer than 30 compact plane anchors')
pts=p[scope]
if len(pts)>30000: pts=pts[np.random.default_rng(11).choice(len(pts),30000,False)]
if 'plane' in s:
    normal=np.asarray(s['plane']['normal'],float); norm=np.linalg.norm(normal)
    if not np.isfinite(norm) or norm<1e-12: raise ValueError('Invalid support normal')
    normal/=norm; offset=float(s['plane']['offset'])/norm
else:
    if 'normal_hint' not in s: raise ValueError('Plane inference needs normal_hint defining the object side')
    hint=np.asarray(s['normal_hint'],float)
    if not np.isfinite(hint).all() or np.linalg.norm(hint)<1e-12: raise ValueError('Invalid normal_hint')
    hint/=np.linalg.norm(hint); rng=np.random.default_rng(29); best=None; count=0
    for _ in range(320):
        a=pts[rng.choice(len(pts),3,False)]; n=np.cross(a[1]-a[0],a[2]-a[0]); norm=np.linalg.norm(n)
        if norm<1e-10: continue
        n/=norm
        if abs(n@hint)<.9: continue
        d=a[0]@n; ok=np.abs(pts@n-d)<=tol
        if ok.sum()>count: best=(n,d,ok); count=int(ok.sum())
    if best is None or count<30: raise ValueError('No compact plane consensus; improve support evidence')
    good=pts[best[2]]; mid=good.mean(0); _,_,vh=np.linalg.svd(good-mid,full_matrices=False); normal=vh[-1]; offset=mid@normal
    if normal@hint<0: normal=-normal; offset=-offset
residual=np.abs(pts@normal-offset); consensus=float((residual<=tol).mean())
if not np.isfinite(offset) or consensus<.55: raise ValueError('Plane explains less than 55% of bounded compact anchors; tighten evidence')
h=p@normal-offset; support=scope&(np.abs(h)<=tol); protected=compact&(np.abs(h)<=tol); layer=np.zeros(N,bool)
if 'layer_indices' in s:
    if 'layer_height_range' not in s or 'max_layer_scale' not in s: raise ValueError('Reviewed layers need layer_height_range and max_layer_scale')
    bounds=np.asarray(s['layer_height_range'],float)
    if bounds.shape!=(2,) or not np.isfinite(bounds).all() or bounds[1]<=bounds[0]: raise ValueError('Invalid layer_height_range')
    layer=indices(s['layer_indices'],N)
    valid=(h>=bounds[0])&(h<=bounds[1])&(scales.max(1)<=s['max_layer_scale'])
    if (layer&~valid).any(): raise ValueError('Reviewed layer rows exceed supplied height/scale limits')
    support |= layer; protected |= layer
origin=np.median(p[scope&(np.abs(h)<=tol)],axis=0); origin-=normal*(origin@normal-offset)
if 'repair' in cfg:
    polyworld=np.asarray(cfg['repair']['footprint_world'],float)
    if polyworld.ndim!=2 or polyworld.shape[1]!=3 or not np.isfinite(polyworld).all() or np.max(np.abs(polyworld@normal-offset))>tol*2: raise ValueError('Repair polygon must be finite/coplanar with evidenced support')
    origin=polyworld.mean(0); origin-=normal*(origin@normal-offset)
u=np.asarray(s.get('tangent_u',np.eye(3)[np.argmin(np.abs(normal))]),float); u-=normal*(u@normal)
if not np.isfinite(u).all() or np.linalg.norm(u)<1e-10: raise ValueError('Invalid tangent_u')
u/=np.linalg.norm(u); w=np.cross(normal,u); B=np.stack([u,w],1); local=(p-origin)@B
remove=indices(cfg.get('remove_indices'),N); explicit=remove.copy(); votes=np.zeros(N,np.uint16); centers=votes.copy(); warnings=[]
if cfg.get('object_masks'):
    if len(cfg['object_masks'])<cfg.get('min_votes',2): raise ValueError('min_votes exceeds object mask count')
    votes,centers=mask_votes(p,cfg['object_masks'],cfg.get('mask_dilation',2),axes*cfg.get('covariance_sigma',2),cfg.get('object_depths'))
    selected=(votes>=cfg.get('min_votes',2))&(h>cfg.get('minimum_object_height',tol))&~protected
    if 'object_bounds' in cfg: selected &= inbounds(p,cfg['object_bounds'])
    else: warnings.append('No object_bounds: mask visual hull may include aligned background.')
    if not cfg.get('object_depths'): warnings.append('No depth visibility checks: inspect aligned background and extended splats.')
    remove |= selected
if (explicit&protected).any(): raise ValueError('remove_indices contains protected support; use explicit contaminated_indices inside repair polygon')
contam=indices(cfg.get('contaminated_indices'),N)
if contam.any() and 'repair' not in cfg: raise ValueError('Contamination deletion needs bounded repair polygon')
if (contam&~protected).any(): raise ValueError('Contaminated rows must be in protected compact slab or explicitly reviewed support layers')
repair_report={'enabled':'repair' in cfg}; added=v[:0].copy(); donor_ids=np.array([],np.int64); added_weights=np.array([],float)
if 'repair' in cfg:
    r=cfg['repair']; cell=float(r['cell_size']); poly=(polyworld-origin)@B; hull=ConvexHull(poly)
    if len(hull.vertices)!=len(poly): raise ValueError('footprint_world must be a nondegenerate convex polygon')
    poly=poly[hull.vertices]; eq=hull.equations
    def inside(points): return (points@eq[:,:2].T+eq[:,2]<=cell*.01).all(1)
    if (contam&~inside(local)).any(): raise ValueError('Contaminated centers outside authorized polygon')
    remove |= contam; clean=support&~remove; donor=clean.copy()
    if 'donor_indices' in r: donor &= indices(r['donor_indices'],N)
    donor &= ~inside(local)
    if donor.sum()<30: raise ValueError('Fewer than 30 clean donor rows outside contact footprint')
    ids=np.where(support)[0]; covaxes=np.einsum('ai,nij->naj',B.T,axes[ids]); cov=np.einsum('nik,njk->nij',covaxes,covaxes)
    extent=scales[ids].max(); lo=np.minimum(local[ids].min(0),poly.min(0))-3*extent; hi=np.maximum(local[ids].max(0),poly.max(0))+3*extent
    shape=np.ceil((hi-lo)/cell).astype(int)+1; W,H=int(shape[0]),int(shape[1])
    if W*H>r.get('max_grid_cells',1000000): raise ValueError('Coverage grid too large; tighten support or increase cell_size')
    yy,xx=np.indices((H,W)); gridxy=lo+np.stack([xx.ravel(),yy.ravel()],1)*cell; footprint=inside(gridxy).reshape(H,W)
    if r.get('contact_masks'):
        world=origin+gridxy@B.T
        for name,path in r['contact_masks'].items():
            vv,_=mask_votes(world,{name:path}); footprint &= (vv>0).reshape(H,W)
    if not footprint.any(): raise ValueError('No repair cells after footprint/mask intersection')
    # Contamination centers must also pass contact masks, not merely their outer polygon.
    def sample(grid,xy,order=1,cval=0):
        coords=(xy-lo)/cell
        return map_coordinates(grid,[coords[:,1],coords[:,0]],order=order,mode='constant',cval=cval)
    if contam.any() and (sample(footprint.astype(float),local[contam],0)<.5).any(): raise ValueError('Contaminated centers outside contact masks')
    def raster(rowids,positions,covs,alphas):
        tau=np.zeros((H,W),np.float32)
        for xy,C,alpha in zip(positions,covs,alphas):
            C=C+np.eye(2)*cell*cell*.02; inv=np.linalg.inv(C); e=3*np.sqrt(np.diag(C)); a=np.maximum(0,np.floor((xy-e-lo)/cell).astype(int)); b=np.minimum([W-1,H-1],np.ceil((xy+e-lo)/cell).astype(int))
            if np.any(b<a): continue
            X=lo[0]+np.arange(a[0],b[0]+1)*cell-xy[0]; Y=lo[1]+np.arange(a[1],b[1]+1)*cell-xy[1]
            d=X[None,:]**2*inv[0,0]+2*X[None,:]*Y[:,None]*inv[0,1]+Y[:,None]**2*inv[1,1]
            opacity=np.clip(alpha*np.exp(-.5*d),0,.999); tau[a[1]:b[1]+1,a[0]:b[0]+1]+=-np.log1p(-opacity)
        return tau
    alpha=sigmoid(v['opacity'][ids]); cleanmask=clean[ids]; donormask=donor[ids]
    tau=raster(ids[cleanmask],local[ids[cleanmask]],cov[cleanmask],alpha[cleanmask]); dtau=raster(ids[donormask],local[ids[donormask]],cov[donormask],alpha[donormask])
    coverage=1-np.exp(-tau); donorrows=ids[donormask]; donor_tree=cKDTree(local[donorrows]); cleanids=ids[cleanmask]; clean_tree=cKDTree(local[cleanids])
    # Calibrate to the observed support, including its translucency/sparse detail layers.
    dd,_=donor_tree.query(gridxy); donor_region=(dd.reshape(H,W)<max(cell*4,float(np.median(scales[donorrows].max(1)))*2))&~footprint
    reference=float(np.median(dtau[donor_region])) if donor_region.any() else 0.
    if reference<1e-5: raise ValueError('Donor support has no measurable planar optical mass; do not invent an opaque replacement')
    relative=r.get('coverage_mode','donor_relative')=='donor_relative'
    threshold=reference*r.get('hole_coverage',.5) if relative else -math.log(1-r.get('hole_coverage',.5))
    hole=footprint&(tau<threshold)
    if relative and reference<.2: warnings.append('Donor support is sparse/translucent; coverage is donor-relative, not an assumption of an opaque plane.')
    Image.fromarray(np.uint8(np.clip(coverage,0,1)*255)).save(root/'coverage_before.png'); Image.fromarray(hole.astype('uint8')*255).save(root/'holes.png')
    repair_report.update({'grid_shape':[H,W],'cell_size':cell,'grid_origin_uv':lo.tolist(),'authorized_cells':int(footprint.sum()),'hole_cells':int(hole.sum()),'hole_area':float(hole.sum()*cell*cell),'support_rows':int(support.sum()),'reviewed_layer_rows':int(layer.sum()),'clean_donor_rows':len(donorrows),'reference_optical_mass':reference,'hole_mass_threshold':threshold,'coverage_mode':r.get('coverage_mode','donor_relative'),'coverage_proxy':'Projected anisotropic covariance alpha accumulation, not camera-ray depth or hidden-surface truth.'})
    filled_tau=tau.copy()
    if hole.any():
        targetxy=gridxy[hole.ravel()]
        if len(targetxy)>1500: targetxy=targetxy[np.linspace(0,len(targetxy)-1,1500).astype(int)]
        boundary=binary_dilation(hole,iterations=2)&~hole
        bxy=gridxy[boundary.ravel()]
        if len(bxy)>512: bxy=bxy[np.linspace(0,len(bxy)-1,512).astype(int)]
        coeffkeys=fields(v,'f_dc_')+fields(v,'f_rest_'); coeff=np.stack([v[k] for k in coeffkeys],1).astype(float)
        if 'candidate_shifts' in r:
            shifts=np.asarray(r['candidate_shifts'],float)
            if shifts.ndim!=2 or shifts.shape[1]!=3 or not len(shifts) or not np.isfinite(shifts).all(): raise ValueError('Invalid donor shifts')
            if (np.abs(shifts@normal)>tol*.1).any(): raise ValueError('Donor shifts must be tangential')
            shifts=shifts@B
        else:
            diameter=float(np.linalg.norm(poly.max(0)-poly.min(0))); lower=max(diameter*.55,cell*4); maximum=r.get('max_shift',diameter*3)
            if maximum<lower: raise ValueError('max_shift too small for disjoint donor patch')
            shifts=np.array([[rad*np.cos(a),rad*np.sin(a)] for rad in np.linspace(lower,maximum,7) for a in np.arange(32)*np.pi/16])
        ranked=[]; span=max(float(np.linalg.norm(poly.max(0)-poly.min(0))),cell); bd,bi=clean_tree.query(bxy); refids=cleanids[bi]
        for shift in shifts:
            sourcexy=targetxy-shift; noncontact=~inside(sourcexy); sourcemass=sample(dtau,sourcexy)
            fraction=float(((sourcemass>=threshold)&noncontact).mean())
            if fraction<r.get('min_donor_coverage',.65) or not noncontact.all(): continue
            dist,ii=donor_tree.query(bxy-shift); did=donorrows[ii]; valid=(dist<maxscale*3)&(bd<maxscale*3)
            if valid.sum()<8: continue
            sherr=float(np.sqrt(np.mean((coeff[did[valid]]-coeff[refids[valid]])**2)/(4*np.pi)))
            height=float(np.mean(np.abs(h[did[valid]]-h[refids[valid]]))/max(tol,float(np.std(h[donorrows]))))
            geometry=float(np.mean(np.abs(np.log(scales[did[valid]])-np.log(scales[refids[valid]]))))
            score=sherr+.025*height+.02*geometry+.2*(1-fraction)+.003*np.linalg.norm(shift)/span
            ranked.append({'shift_uv':shift.tolist(),'shift_world':(B@shift).tolist(),'score':float(score),'donor_covered_fraction':fraction,'boundary_sh_rms_proxy':sherr,'boundary_height_proxy':height,'boundary_logscale_proxy':geometry})
        ranked.sort(key=lambda x:x['score']); repair_report['ranked_donors']=ranked[:12]
        if not ranked: raise ValueError('No clean coherent donor covers bounded holes. Inspect saved coverage maps, tighten contact/donor evidence or supply shifts; no uniform fallback.')
        shift=np.asarray(ranked[0]['shift_uv']); translated=local[donorrows]+shift; feather=r.get('feather_cells',1)
        fmask=gaussian_filter(hole.astype(float),feather*.5) if feather else hole.astype(float)
        source_mass=sample(dtau,local[donorrows]); retained_mass=sample(tau,translated); cap=-math.log(1-r.get('target_coverage',.95))
        deficit=np.maximum(0,np.minimum(source_mass,cap)-retained_mass)
        weight=sample(fmask,translated)*np.clip(deficit/np.maximum(source_mass,1e-6),0,1)
        inside_dist=distance_transform_edt(footprint)*cell; weight*=np.clip(sample(inside_dist,translated)/np.maximum(scales[donorrows].max(1)*2,cell),0,1); weight*=inside(translated)
        chosen=weight>.005; donor_ids=donorrows[chosen]; added_weights=weight[chosen]
        if not len(donor_ids): raise ValueError('Donor contains no bounded fill rows; inspect grid/coverage')
        added=v[donor_ids].copy(); newxyz=p[donor_ids]+B@shift
        for j,k in enumerate(['x','y','z']): added[k]=newxyz[:,j]
        al=np.clip(sigmoid(added['opacity'])*added_weights,1e-7,1-1e-7); added['opacity']=np.log(al/(1-al))
        filled_tau+=raster(donor_ids,translated[chosen],cov[donormask][chosen],al)
        repair_report.update({'selected_donor':ranked[0],'appended_rows':len(added),'donor_sh_coeff_std':np.std(coeff[donor_ids],axis=0).tolist(),'remaining_proxy_hole_cells':int((footprint&(filled_tau<threshold)).sum()),'mean_hole_mass_before':float(tau[hole].mean()),'mean_hole_mass_after':float(filled_tau[hole].mean())})
        visual=np.zeros((H,W,3),np.uint8); visual[:]=np.uint8(coverage[:,:,None]*170); visual[footprint,1]=200; visual[hole]=[220,50,20]
        srcij=np.rint((local[donor_ids]-lo)/cell).astype(int); good=(srcij[:,0]>=0)&(srcij[:,0]<W)&(srcij[:,1]>=0)&(srcij[:,1]<H); visual[srcij[good,1],srcij[good,0]]=[40,100,255]; Image.fromarray(visual).save(root/'repair_topdown.png')
    else: repair_report['note']='No evidence of coverage holes: no donor addition or implicit support replacement.'
    Image.fromarray(np.uint8(np.clip(1-np.exp(-filled_tau),0,1)*255)).save(root/'coverage_after.png')
    np.savez_compressed(root/'coverage.npz',coverage_before=coverage,coverage_after=1-np.exp(-filled_tau),donor_coverage=1-np.exp(-dtau),footprint=footprint,holes=hole,grid_origin_uv=lo,cell_size=cell,frame_origin=origin,frame_basis=B,normal=normal)
remove |= contam; keep=np.where(~remove)[0]; removed=np.where(remove)[0]
if not len(keep): raise ValueError('Refusing to delete entire scene')
out=np.concatenate([v[keep],added]); output=root/'model'; outply=save_model(out,output,template); written=PlyData.read(str(outply))['vertex'].data
retained_exact=written[:len(keep)].tobytes()==v[keep].tobytes(); assert retained_exact
keys=[k for k in v.dtype.names if k not in ['x','y','z','opacity']]; donor_exact=all(written[k][len(keep):].tobytes()==v[k][donor_ids].tobytes() for k in keys); assert donor_exact
assert sha(output/'cameras.json')==sha(cfg['cameras'])
np.savez_compressed(root/'provenance.npz',retained_source_indices=keep,removed_source_indices=removed,appended_donor_source_indices=donor_ids,appended_opacity_multipliers=added_weights,source_row_count=N,mask_votes=votes,center_mask_votes=centers,contaminated_source_indices=np.where(contam)[0]); np.save(root/'removed_indices.npy',removed)
report={'source_rows':N,'retained_rows':len(keep),'removed_rows':len(removed),'appended_rows':len(added),'retained_serialized_row_bytes_exact':retained_exact,'appended_full_SH_covariance_and_other_attributes_exact':donor_exact,'camera_bytes_exact':True,'input_sha256':sha(sourceply),'camera_sha256':sha(cfg['cameras']),'output_sha256':sha(outply),'protected_support_rows':int(protected.sum()),'explicitly_removed_support_rows':int(contam.sum()),'extended_only_selected_rows':int(((votes>=cfg.get('min_votes',2))&(centers<cfg.get('min_votes',2))&remove).sum()),'support':{'normal':normal.tolist(),'offset':float(offset),'origin':origin.tolist(),'tangent_basis':B.tolist(),'plane_consensus_fraction':consensus,'median_plane_residual':float(np.median(residual))},'repair':repair_report,'warnings':warnings,'coordinate_system':'Original world/camera coordinates. Only donor xyz translate tangentially; no support flattening, recoloring or SH fitting.','limitations':['Covariance voting samples center plus six principal-axis endpoints, not exact integrated mask overlap.','Coverage and SH seams are proxies; inspected held-out images are required to assess holes, duplicates, contact ghosts and shadows.','Gaussian tails can extend outside polygon; opacity taper reduces but does not strictly clip them. Original retained rows remain byte-exact.','Donors reuse observed detail; they cannot recover the true previously hidden surface. Layer selection and contamination semantics remain caller responsibilities.']}
json.dump(report,open(root/'report.json','w'),indent=2)
result={'model':str(output),'point_cloud':str(outply),'cameras':str(output/'cameras.json'),'provenance':str(root/'provenance.npz'),'removed_indices':str(root/'removed_indices.npy'),'report':str(root/'report.json'),'metrics':report,'coverage_data':str(root/'coverage.npz') if 'repair' in cfg else None,'coverage_images':[str(x) for x in [root/'coverage_before.png',root/'coverage_after.png',root/'holes.png',root/'repair_topdown.png'] if x.is_file()]}
if cfg.get('preview_views') or cfg.get('held_out_views'):
    membership(v,remove,root/'removed_membership_model'); mask=np.zeros(len(out),bool); mask[len(keep):]=True; membership(out,mask,root/'added_membership_model')
json.dump(result,open(root/'result.json','w'),indent=2)
'''

def run(arguments,ctx):
    a=dict(arguments); preview=a.get('preview_views',[]); held=a.get('held_out_views',[])
    if len(set(preview+held))!=len(preview)+len(held): raise ValueError('Preview and held-out lists must be unique/disjoint')
    if 'remove_indices' not in a and not a.get('object_masks') and not a.get('contaminated_indices') and 'repair' not in a: raise ValueError('Provide removal evidence or bounded support repair')
    root=Path(ctx.path('donor_removal')); root.mkdir(parents=True,exist_ok=True); a['_root']=str(root)
    worker=Path(ctx.path('donor_removal_worker.py')); worker.write_text(WORKER); config=root/'config.json'; config.write_text(json.dumps(a))
    python=sys.executable
    env=os.environ.copy(); env['OPENBLAS_NUM_THREADS']='1'; env['OMP_NUM_THREADS']='1'
    def execute(stage):
        log=root/(stage+'.log')
        with log.open('w') as f: p=subprocess.run([python,str(worker),str(config),stage],stdout=f,stderr=subprocess.STDOUT,env=env,timeout=1800)
        if p.returncode: raise RuntimeError(stage+' failed; diagnostics at '+str(root)+'; '+str(log)+'\n'+log.read_text()[-6000:])
    execute('prepare'); result=json.loads((root/'result.json').read_text())
    if preview or held:
        renders={}
        for label,model in [('before',a['model']),('after',result['model']),('removed_membership',str(root/'removed_membership_model')),('added_membership',str(root/'added_membership_model'))]:
            if label=='before' and Path(model).is_file():
                dest=root/'source_render_model'; (dest/'point_cloud/iteration_1').mkdir(parents=True,exist_ok=True)
                shutil.copy2(model,dest/'point_cloud/iteration_1/point_cloud.ply'); shutil.copy2(a['cameras'],dest/'cameras.json'); shutil.copy2(root/'model/cfg_args',dest/'cfg_args'); model=str(dest)
            renders[label]=ctx.call('render_gaussian',{'model':model,'cameras':a['cameras'],'views':preview+held,'resolution':a.get('resolution',600)})
        (root/'render_results.json').write_text(json.dumps(renders)); execute('diagnostics'); result=json.loads((root/'result.json').read_text())
    return result
