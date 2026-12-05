import json, math, hashlib, shutil
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes, binary_closing, binary_erosion, distance_transform_edt, map_coordinates
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtr

TYPES={'float':'f4','float32':'f4','double':'f8','float64':'f8','int':'i4','int32':'i4','uint':'u4','uint32':'u4','short':'i2','int16':'i2','ushort':'u2','uint16':'u2','char':'i1','int8':'i1','uchar':'u1','uint8':'u1'}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()
def resolve_render(result,name,kind='rgb'):
    stem=Path(name).stem.casefold()
    matches=[]
    if kind=='rgb': matches=[Path(p) for p in result.get('images',[]) if Path(p).stem.casefold()==stem]
    if not matches:
        directory=Path(result[kind]); suffixes={'.npy'} if kind=='depth' else {'.png','.jpg','.jpeg','.tif','.tiff','.webp','.bmp'}
        if not directory.is_dir(): raise ValueError('Renderer did not return a '+kind+' directory: '+str(directory))
        matches=[p for p in directory.iterdir() if p.is_file() and p.stem.casefold()==stem and p.suffix.lower() in suffixes]
    matches=list(dict.fromkeys(str(p) for p in matches))
    if len(matches)!=1 or not Path(matches[0]).is_file(): raise ValueError('Missing or ambiguous renderer '+kind+' output for registered view '+name+': '+repr(matches))
    return matches[0]
def ply_path(p):
    p=Path(p)
    if p.is_file(): return p
    fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
    if not fs: raise ValueError('No Gaussian PLY: '+str(p))
    return max(fs,key=lambda x:int(x.parent.name.rsplit('_',1)[1]))
def load(p):
    p=ply_path(p); head=[]; props=[]; n=None; elem=None; endian=None
    with open(p,'rb') as f:
        for _ in range(1000):
            line=f.readline()
            if not line: raise ValueError('Incomplete PLY header')
            s=line.decode('ascii').strip(); head.append(line)
            if s.startswith('format '): endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(s.split()[1])
            if s.startswith('element '):
                _,elem,count=s.split()
                if elem=='vertex': n=int(count)
                elif int(count): raise ValueError('Only scalar vertex PLY supported; extra elements cannot be discarded')
            if s.startswith('property ') and elem=='vertex':
                sp=s.split()
                if len(sp)!=3 or sp[1] not in TYPES: raise ValueError('Scalar native Gaussian PLY required')
                props.append((sp[2],sp[1]))
            if s=='end_header': break
        else: raise ValueError('Excessive PLY header')
        if endian is None or n is None or n<1: raise ValueError('Binary Gaussian PLY required')
        dt=np.dtype([(k,endian+TYPES[t]) for k,t in props]); offset=f.tell()
    if p.stat().st_size!=offset+n*dt.itemsize: raise ValueError('Unexpected PLY payload length')
    return p,np.memmap(p,mode='r',dtype=dt,offset=offset,shape=(n,)),head

def fields(v,p): return sorted([k for k in v.dtype.names if k.startswith(p)],key=lambda k:int(k.rsplit('_',1)[1]))
def xyz(v): return np.stack([v[k] for k in ['x','y','z']],1).astype(float)
def check(v):
    req=['x','y','z','opacity']+['f_dc_'+str(j) for j in range(3)]+['scale_'+str(j) for j in range(3)]+['rot_'+str(j) for j in range(4)]
    if any(k not in v.dtype.names for k in req): raise ValueError('Missing native Gaussian fields')
    ks=fields(v,'f_rest_'); K=len(ks)//3+1; degree=round(math.sqrt(K)-1)
    if K!=(degree+1)**2 or len(ks)!=3*(K-1) or degree>3: raise ValueError('SH degree 0..3 required')
    return degree

def save(v,head,dst,cameras,source_dir,degree):
    dst=Path(dst); out=dst/'point_cloud/iteration_1/point_cloud.ply'; out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'wb') as f:
        for line in head: f.write(('element vertex %d\n'%len(v)).encode() if line.startswith(b'element vertex ') else line)
        f.write(v.tobytes())
    shutil.copy2(cameras,dst/'cameras.json')
    p=source_dir/'exposure.json'
    if p.exists(): shutil.copy2(p,dst/p.name)
    (dst/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dst)))
    return str(out)

def covariances(v):
    q=np.stack([v['rot_'+str(j)] for j in range(4)],1).astype(float)
    if not np.isfinite(q).all() or np.any(np.linalg.norm(q,axis=1)<1e-10): raise ValueError('Invalid Gaussian rotations')
    sc=np.stack([v['scale_'+str(j)] for j in range(3)],1).astype(float)
    if not np.isfinite(sc).all() or np.any(np.abs(sc)>60): raise ValueError('Invalid Gaussian log scales')
    R=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix(); A=R*np.exp(sc)[:,None,:]
    return A@A.transpose(0,2,1)

def set_geometry(v,q,C,changed):
    if not changed.any(): return
    ids=np.flatnonzero(changed); eig,R=np.linalg.eigh(C[ids]); eig=np.maximum(eig,1e-20); neg=np.linalg.det(R)<0; R[neg,:,0]*=-1
    quat=Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
    for j,k in enumerate(['x','y','z']): v[k][ids]=q[ids,j]
    for j in range(3): v['scale_'+str(j)][ids]=.5*np.log(eig[:,j])
    for j in range(4): v['rot_'+str(j)][ids]=quat[:,j]

def run(arguments,ctx):
    a=dict(arguments); train=a['selection_views']; val=a['held_out_views']; names=train+val
    if a.get('object_prompt'):
        masks=dict(a.get('positive_masks',{})); missing=[n for n in train if n not in masks]
        if missing:
            seg=ctx.call('registered_multiview_region_masks',{'model':a['model'],'cameras':a['cameras'],'views':missing,'regions':{'object':{'prompts':[a['object_prompt']]}},'resolution':a.get('resolution',731)})
            if not seg.get('complete'): raise ValueError('Object segmentation ambiguous or empty; inspect masks and provide reviewed masks')
            masks.update(seg['masks']['object'])
        a['positive_masks']=masks
    if not a.get('positive_masks'): raise ValueError('Supply positive_masks or object_prompt')
    if len(set(names))!=len(names) or len(train)<2 or not val: raise ValueError('Unique disjoint selection and held-out cameras required')
    if a.get('min_views',2)>len(train): raise ValueError('min_views exceeds selection views')
    if a.get('support_plane') and a.get('support_masks'): raise ValueError('Supply a plane OR support masks, not both')
    root=ctx.path('object_localization'); root.mkdir(exist_ok=True)
    src,v,head=load(a['model']); deg=check(v); source_sha=sha(src); source_dir=src.parent.parent.parent
    lookup={c['img_name']:c for c in json.load(open(a['cameras']))}
    renders=dict(a.get('reference_renders',{})); missing=[n for n in names if n not in renders]
    if missing:
        rr=ctx.call('render_gaussian',{'model':a['model'],'cameras':a['cameras'],'views':missing,'resolution':a.get('resolution',731)})
        for n in missing: renders[n]={'rgb':resolve_render(rr,n),'depth':resolve_render(rr,n,'depth')}
    def read_mask(spec,wh):
        paths=spec if isinstance(spec,list) else [spec]; m=np.zeros((wh[1],wh[0]),bool)
        for p in paths:
            im=Image.open(p).convert('L')
            if abs(im.width/im.height-wh[0]/wh[1])>.015: raise ValueError('Mask camera aspect mismatch: '+str(p))
            m |= np.asarray(im.resize(wh,Image.Resampling.NEAREST))>127
        return m
    fs={}; maskpaths={}; deps=[]; k=float(a.get('sigma_extent',3)); tolpx=a.get('mask_tolerance_pixels',1)
    for i,n in enumerate(names):
        if n not in lookup: raise ValueError('Unregistered camera '+n)
        c=lookup[n]; R=np.asarray(c['rotation'],float); center=np.asarray(c['position'],float)
        if R.shape!=(3,3) or center.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(center).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0: raise ValueError('Proper C2W camera required')
        if min(c['fx'],c['fy'],c['width'],c['height'])<=0: raise ValueError('Invalid intrinsics')
        wh=(c['width'],c['height']); mask=None; neg=np.zeros((wh[1],wh[0]),bool)
        if n in a.get('exclusion_masks',{}): neg=read_mask(a['exclusion_masks'][n],wh)
        if n in a['positive_masks']:
            mask=read_mask(a['positive_masks'][n],wh); closing=a.get('closing_pixels',0)
            if closing: mask |= binary_closing(mask,iterations=closing)
            if a.get('fill_holes',False): mask=binary_fill_holes(mask)
            mask &= ~neg
            if mask.sum()<16: raise ValueError('Empty or tiny positive mask '+n)
            p=root/('mask_%03d.png'%i); Image.fromarray(mask.astype('uint8')*255).save(p); maskpaths[n]=str(p)
        elif n in train: raise ValueError('Missing positive selection mask '+n)
        d=np.load(renders[n]['depth']).squeeze()
        if d.ndim!=2: raise ValueError('Native camera-z depth must be HxW')
        if d.shape!=(wh[1],wh[0]): d=np.array(Image.fromarray(d.astype('float32')).resize(wh,Image.Resampling.NEAREST))
        f={'c':c,'R':R,'center':center,'mask':mask,'negative':neg,'depth':d}
        if mask is not None:
            signed=distance_transform_edt(mask)-distance_transform_edt(~mask); f['signed']=signed; f['grad']=np.gradient(signed)
        fs[n]=f
    def project(q,f):
        c=f['c']; p=(q-f['center'])@f['R']; z=p[:,2]; zz=np.maximum(z,1e-8)
        uv=p[:,:2]/zz[:,None]*np.array([c['fx'],c['fy']])+np.array([c.get('cx',c['width']/2),c.get('cy',c['height']/2)])
        J=np.zeros((len(q),2,3)); J[:,0,0]=c['fx']/zz; J[:,1,1]=c['fy']/zz; J[:,0,2]=-c['fx']*p[:,0]/zz**2; J[:,1,2]=-c['fy']*p[:,1]/zz**2
        return uv,z,J@f['R'].T
    for n in train:
        f=fs[n]; yy,xx=np.where(binary_erosion(f['mask'],iterations=2)); step=max(1,len(xx)//12000); xx=xx[::step]; yy=yy[::step]; z=f['depth'][yy,xx]
        good=np.isfinite(z)&(z>0); z=z[good]; xx=xx[good]; yy=yy[good]
        if len(z)<16: raise ValueError('Insufficient masked native depth '+n)
        loz,hiz=np.quantile(z,[.005,.995]); good=(z>=loz)&(z<=hiz); z=z[good]; xx=xx[good]; yy=yy[good]; c=f['c']
        p=np.stack([(xx-c.get('cx',c['width']/2))*z/c['fx'],(yy-c.get('cy',c['height']/2))*z/c['fy'],z],1); deps.append(p@f['R'].T+f['center'])
    depq=np.concatenate(deps); low,high=np.quantile(depq,[.002,.998],axis=0); span=float(np.linalg.norm(high-low))
    if not np.isfinite(span) or span<1e-8: raise ValueError('Invalid masked world extent')
    low-=.12*span; high+=.12*span
    if 'bounds' in a:
        b=np.asarray(a['bounds'],float)
        if b.shape!=(2,3) or not np.isfinite(b).all() or np.any(b[1]<=b[0]): raise ValueError('Invalid world bounds')
        low=np.maximum(low,b[0]); high=np.minimum(high,b[1])
    reviewed=None
    if a.get('reviewed_selection'):
        r=a['reviewed_selection']
        if r['source_sha256']!=source_sha: raise ValueError('Reviewed rows do not match exact source SHA')
        rr=np.load(r['path'],allow_pickle=False); reviewed=np.asarray(rr['indices'] if isinstance(rr,np.lib.npyio.NpzFile) else rr)
        if reviewed.ndim!=1 or reviewed.dtype.kind not in 'iu' or np.any(reviewed<0) or np.any(reviewed>=len(v)): raise ValueError('Invalid reviewed row indices')
        reviewed=np.unique(reviewed)
    ids=[]
    for start in range(0,len(v),100000):
        q=xyz(v[start:start+100000]); ii=np.flatnonzero(np.isfinite(q).all(1)&((q>=low)&(q<=high)).all(1))+start
        if reviewed is not None: ii=np.intersect1d(ii,reviewed,assume_unique=True)
        ids.append(ii)
    ids=np.concatenate(ids); N=len(ids)
    if N<16: raise ValueError('No candidates within observed source bounds')
    q=xyz(v[ids]); C=covariances(v[ids]); depthtol=a.get('depth_tolerance_fraction',.02)*span
    grid=np.linspace(-k,k,a.get('quadrature_steps',9)); gx,gy=np.meshgrid(grid,grid); rr=gx*gx+gy*gy; take=rr<=k*k+1e-8
    nodes=np.stack([gx[take],gy[take]],1); weights=np.exp(-.5*rr[take]); weights/=weights.sum()
    hits=np.zeros(N,np.int16); visiblehits=hits.copy(); contradictions=hits.copy(); available=hits.copy(); pf=np.zeros((len(train),N),np.float32); nf=pf.copy(); vf=pf.copy(); giant=np.zeros(N,bool)
    def evidence(qq,CC,f):
        uv,z,J=project(qq,f); S=J@CC@J.transpose(0,2,1); S+=np.eye(2)[None]*.3
        L=np.linalg.cholesky(S); delta=np.einsum('nij,sj->nsi',L,nodes); samples=uv[:,None,:]+delta; c=f['c']; x=samples[:,:,0]; y=samples[:,:,1]
        onscreen=(x>=0)&(x<c['width'])&(y>=0)&(y<c['height'])&(z[:,None]>0); cc=np.array([np.clip(y,0,c['height']-1),np.clip(x,0,c['width']-1)])
        inside=map_coordinates(f['signed'],cc,order=1,mode='nearest')>=-tolpx; ex=map_coordinates(f['negative'].astype(float),cc,order=0,mode='nearest')>.5; dep=map_coordinates(f['depth'],cc,order=0,mode='nearest')
        rz=f['R'][:,2]; cross=np.einsum('i,nij,nkj->nk',rz,CC,J); regression=np.linalg.solve(S,cross[:,:,None])[:,:,0]; zs=z[:,None]+np.einsum('ni,nsi->ns',regression,delta)
        varz=np.maximum(np.einsum('i,nij,j->n',rz,CC,rz)-np.einsum('ni,ni->n',cross,regression),0); known=np.isfinite(dep)&(dep>0); visible=onscreen&known&(zs<=dep+depthtol+np.sqrt(varz)[:,None])
        den=(onscreen*weights).sum(1); pos=(onscreen&inside&~ex)*weights; neg=(visible&((~inside)|ex))*weights
        pp=pos.sum(1)/np.maximum(den,1e-12); nn=neg.sum(1)/np.maximum(den,1e-12); vv=(visible&inside&~ex)*weights; vis=vv.sum(1)/np.maximum(pos.sum(1),1e-12)
        avail=(den>.2)&(z>k*np.sqrt(np.maximum(np.einsum('i,nij,j->n',rz,CC,rz),0))); huge=np.linalg.eigvalsh(S)[:,-1]>(2*max(c['width'],c['height']))**2
        return pp,nn,vis,avail,huge
    for j,n in enumerate(train):
        for st in range(0,N,4096):
            sl=slice(st,min(N,st+4096)); pp,nn,vis,av,huge=evidence(q[sl],C[sl],fs[n]); pf[j,sl]=pp; nf[j,sl]=nn; vf[j,sl]=vis
            good=av&~huge; available[sl]+=good; hits[sl]+=good&(pp>=a.get('min_positive_fraction',.5)); visiblehits[sl]+=good&(pp>=a.get('min_positive_fraction',.5))&(vis>.1); contradictions[sl]+=good&(nn>=a.get('max_negative_fraction',.6)); giant[sl]|=huge
    keep=(hits>=a.get('min_views',2))&(contradictions<=a.get('max_contradictions',0))
    if keep.sum()<16: raise ValueError('Too few rows supported by supplied masks; inspect masks or lower explicit thresholds')
    selected=ids[keep]
    def mask_hashes(masks):
        return {name:[sha(p) for p in (value if isinstance(value,list) else [value])] for name,value in masks.items()}
    selection_args={key:a[key] for key in ['positive_masks','exclusion_masks','fill_holes','closing_pixels','mask_tolerance_pixels','reference_renders','bounds','reviewed_selection','resolution','sigma_extent','quadrature_steps','depth_tolerance_fraction','min_views','min_positive_fraction','max_negative_fraction','max_contradictions'] if key in a}
    selection_args['reference_renders']=renders
    metadata={'source_sha256':source_sha,'camera_sha256':sha(a['cameras']),'vertex_count':len(v),'selection_views':train,'validation_views':val,'masks':maskpaths,'support_masks':{},'prompt':a.get('object_prompt'),'world_span':span,'selection_arguments':selection_args,'positive_mask_hashes':mask_hashes(a['positive_masks']),'exclusion_mask_hashes':mask_hashes(a.get('exclusion_masks',{}))}
    artifact=root/'selection.npz';np.savez_compressed(artifact,indices=selected,metadata=np.array(json.dumps(metadata)),source_sha256=np.array(source_sha),source_vertex_count=np.array(len(v)),candidate_source_indices=ids,selection=keep,positive_fraction=pf,negative_fraction=nf,visible_fraction=vf,hits=hits,visible_hits=visiblehits,contradictions=contradictions,available=available,giant=giant)
    images=[];overlays={}
    for n in names:
        f=fs[n];c=f['c'];im=Image.open(renders[n]['rgb']).convert('RGB'); sx=im.width/c['width'];sy=im.height/c['height'];uv,z,_=project(q[keep],f)
        xy=np.rint(uv*np.array([sx,sy])).astype(np.int64);ok=(z>0)&(xy[:,0]>=0)&(xy[:,0]<im.width)&(xy[:,1]>=0)&(xy[:,1]<im.height);xy=xy[ok]; xy=xy[::max(1,len(xy)//30000)]
        pixels=np.asarray(im).copy();pixels[xy[:,1],xy[:,0]]=[255,30,30];path=root/(Path(n).stem+'_selection.png');Image.fromarray(pixels).save(path);images.append(str(path));overlays[n]=str(path)
    report={'source_sha256':source_sha,'camera_sha256':metadata['camera_sha256'],'source_rows':len(v),'selected_rows':len(selected),'candidate_rows':N,'selection_views':train,'held_out_views':val,'held_out_used_for_selection':False,'unseen_selected_rows':int((visiblehits[keep]==0).sum()),'review_required':True,'limitations':['Projected center overlays are not visibility-aware and do not certify semantic completeness.','Selection reflects supplied masks and depth; inspect held-out views and exclusions.']}
    reportpath=root/'report.json';reportpath.write_text(json.dumps(report,indent=2));return {'selection':str(artifact),'reviewed_selection':{'path':str(artifact),'source_sha256':source_sha},'object_indices':str(artifact),'source_sha256':source_sha,'camera_sha256':metadata['camera_sha256'],'selected_count':len(selected),'unseen_selected_rows':report['unseen_selected_rows'],'unseen_selected_fraction':float(report['unseen_selected_rows']/len(selected)),'normalized_masks':maskpaths,'reference_renders':renders,'projected_overlays':overlays,'images':images,'report':str(reportpath),'review_required':True}
