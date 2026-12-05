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
    a=dict(arguments)
    if a.get('selection'):
        z=np.load(a['selection'],allow_pickle=False); meta=json.loads(str(z['metadata']))
        if meta['camera_sha256']!=sha(a['cameras']): raise ValueError('Selection bound to different cameras')
        if meta['source_sha256']!=sha(ply_path(a['model'])): raise ValueError('Selection bound to different source Gaussian')
        if a['selection_views']!=meta['selection_views'] or a['held_out_views']!=meta['validation_views']: raise ValueError('Selection/held-out camera lists differ from localization')
        for key,value in meta['selection_arguments'].items():
            if key in a and a[key]!=value: raise ValueError('Selection input differs from localization: '+key)
            a[key]=value
        def mask_hashes(masks):return {name:[sha(p) for p in (value if isinstance(value,list) else [value])] for name,value in masks.items()}
        if mask_hashes(a['positive_masks'])!=meta['positive_mask_hashes'] or mask_hashes(a.get('exclusion_masks',{}))!=meta['exclusion_mask_hashes']: raise ValueError('Selection masks have changed')
    train=a['selection_views']; val=a['held_out_views']; names=train+val
    if len(set(names))!=len(names) or len(train)<2 or not val: raise ValueError('Unique disjoint selection and held-out cameras required')
    if a.get('min_views',2)>len(train): raise ValueError('min_views exceeds selection views')
    if a.get('support_plane') and a.get('support_masks'): raise ValueError('Supply a plane OR support masks, not both')
    root=ctx.path('asset_cutout'); root.mkdir(exist_ok=True)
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
    if a.get('selection'):
        z=np.load(a['selection'],allow_pickle=False);ids=z['candidate_source_indices'];keep=z['selection'];N=len(ids)
        if N<16 or keep.shape!=(N,) or not np.array_equal(ids[keep],z['indices']): raise ValueError('Invalid localized evidence or selection indices')
        q=xyz(v[ids]);C=covariances(v[ids]);depthtol=a.get('depth_tolerance_fraction',.02)*span
        grid=np.linspace(-k,k,a.get('quadrature_steps',9));gx,gy=np.meshgrid(grid,grid);rr=gx*gx+gy*gy;nodes=np.stack([gx[rr<=k*k+1e-8],gy[rr<=k*k+1e-8]],1)
        pf=z['positive_fraction'];nf=z['negative_fraction'];vf=z['visible_fraction'];hits=z['hits'];visiblehits=z['visible_hits'];contradictions=z['contradictions'];available=z['available'];giant=z['giant']
    else:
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
    plane=None; fitreport=None
    if a.get('support_plane'):
        p=a['support_plane']; normal=np.asarray(p['normal'],float); length=np.linalg.norm(normal)
        if length<1e-10 or not np.isfinite(normal).all() or not np.isfinite(p['offset']): raise ValueError('Invalid observed support plane')
        plane={'normal':(normal/length).tolist(),'offset':float(p['offset']/length),'clearance':float(p.get('clearance',0)),'source':'explicit_observed_plane'}
    elif a.get('support_masks'):
        up=np.asarray(a.get('support_up',[]),float)
        if up.shape!=(3,) or not np.isfinite(up).all() or np.linalg.norm(up)<1e-10: raise ValueError('support_masks requires explicit support_up')
        up/=np.linalg.norm(up); maxscale=a.get('support_anchor_scale',span*.01); anchors=[]
        for n in train:
            if n not in a['support_masks']: continue
            f=fs[n]; c=f['c']; sm=binary_erosion(read_mask(a['support_masks'][n],(c['width'],c['height'])),iterations=2)&(f['signed']<-2)
            for st in range(0,len(v),100000):
                vv=v[st:st+100000]; qq=xyz(vv); uv,z,J=project(qq,f); ui=np.rint(np.nan_to_num(uv[:,0],nan=-1)).astype(np.int64); vi=np.rint(np.nan_to_num(uv[:,1],nan=-1)).astype(np.int64)
                ok=np.isfinite(qq).all(1)&(z>0)&(ui>=0)&(ui<c['width'])&(vi>=0)&(vi<c['height']); ui=np.clip(ui,0,c['width']-1); vi=np.clip(vi,0,c['height']-1); dd=f['depth'][vi,ui]; sc=np.exp(np.stack([vv['scale_'+str(j)] for j in range(3)],1)).max(1)
                ok &= sm[vi,ui]&(sc<maxscale)&np.isfinite(dd)&(dd>0)&(np.abs(z-dd)<depthtol)
                if ok.any(): anchors.append(qq[ok])
        if not anchors: raise ValueError('No visible compact support anchors')
        anchors=np.concatenate(anchors); rng=np.random.default_rng(31)
        if len(anchors)>20000: anchors=anchors[rng.choice(len(anchors),20000,replace=False)]
        eps=a.get('support_fit_tolerance',span*.003); best=None; count=0
        if len(anchors)<30: raise ValueError('Insufficient support anchors')
        for _ in range(300):
            u,w,t=anchors[rng.choice(len(anchors),3,replace=False)]; nn=np.cross(w-u,t-u); length=np.linalg.norm(nn)
            if length<1e-10: continue
            nn/=length
            if abs(nn@up)<.7: continue
            dd=-nn@u; good=np.abs(anchors@nn+dd)<eps
            if good.sum()>count: best=good; count=int(good.sum())
        if best is None or count<max(30,.2*len(anchors)): raise ValueError('Support masks do not establish a reliable plane')
        for _ in range(3):
            aa=anchors[best]; center=aa.mean(0); _,_,vh=np.linalg.svd(aa-center,full_matrices=False); nn=vh[-1]; dd=-nn@center; best=np.abs(anchors@nn+dd)<eps
        if nn@up<0: nn=-nn; dd=-dd
        aa=anchors[best]; rms=float(np.sqrt(np.mean((aa@nn+dd)**2))); ext=np.linalg.eigvalsh(np.cov(aa.T))
        if len(aa)<30 or rms>eps or abs(nn@up)<.7 or ext[1]<eps*eps: raise ValueError('Support refit uncertain or degenerate')
        fitreport={'sampled_anchors':len(anchors),'inliers':int(best.sum()),'rms':rms,'tolerance':eps,'inlier_covariance_eigenvalues':ext.tolist()}; plane={'normal':nn.tolist(),'offset':float(dd),'clearance':float(a.get('support_clearance',0)),'source':'compact_visible_mask_anchors'}
    selected=ids[keep]; raw=v[selected].copy(); q0=q[keep].copy(); C0v=C[keep].copy(); qq=q0.copy(); CC=C0v.copy(); M=len(raw)
    alive=np.ones(M,bool); changed=np.zeros(M,bool); mass=np.ones(M); clipped=np.zeros(M,np.int16); skipped=np.zeros(M,np.int16)
    def clip(normal,offset,eligible,force_support=False):
        nonlocal qq,CC,alive,changed,mass,clipped,skipped
        nn=np.broadcast_to(np.asarray(normal,float),(M,3)); dd=np.broadcast_to(np.asarray(offset,float),(M,)); cn=np.einsum('nij,nj->ni',CC,nn); var=np.maximum(np.einsum('ni,ni->n',nn,cn),1e-20); sig=np.sqrt(var); h=np.einsum('ni,ni->n',qq,nn)+dd
        crossing=eligible&alive&(h<k*sig); t=h/sig; prob=ndtr(t); drop=crossing&(prob<a.get('minimum_retained_mass',.25)) if force_support else np.zeros(M,bool); alive[drop]=False
        lam=np.exp(-.5*np.minimum(t*t,1400))/np.sqrt(2*np.pi)/np.maximum(prob,1e-100); shift=cn/sig[:,None]*lam[:,None]; qnew=qq+shift
        Cnew=CC-(lam*(lam+t)/var)[:,None,None]*(cn[:,:,None]*cn[:,None,:]); hnew=h+sig*lam; varnew=np.maximum(var*(1-lam*(lam+t)),1e-20); factor=np.minimum(1,np.maximum(hnew,0)/(k*np.sqrt(varnew))); cnn=np.einsum('nij,nj->ni',Cnew,nn)
        Cnew-=(1-factor*factor)[:,None,None]*(cnn[:,:,None]*cnn[:,None,:])/varnew[:,None,None]
        std_retention=factor*np.sqrt(varnew/var)
        good=crossing&~drop&(lam<=a.get('max_center_shift_sigma',.5))&(prob>=a.get('minimum_retained_mass',.25))&(std_retention>=a.get('minimum_normal_std_retention',.8))
        skipped[crossing&~drop&~good]+=1; qq[good]=qnew[good]; CC[good]=Cnew[good]; mass[good]*=prob[good]; changed[good]=True; clipped[good]+=1
    if a.get('boundary_clip',False):
        for n in train:
            f=fs[n]; uv,z,J=project(qq,f); c=f['c']; coords=np.array([np.clip(uv[:,1],0,c['height']-1),np.clip(uv[:,0],0,c['width']-1)])
            d=map_coordinates(f['signed'],coords,order=1); gy=map_coordinates(f['grad'][0],coords,order=1); gx=map_coordinates(f['grad'][1],coords,order=1); ng=np.stack([gx,gy],1); norm=np.linalg.norm(ng,axis=1); nw=np.einsum('nki,nk->ni',J,ng); length=np.linalg.norm(nw,axis=1); normal=nw/np.maximum(length,1e-20)[:,None]
            offset=d/np.maximum(length,1e-20)-np.einsum('ni,ni->n',normal,qq); dep=map_coordinates(f['depth'],coords,order=0); sig=np.sqrt(np.maximum(np.einsum('ni,nij,nj->n',normal,CC,normal),0))
            eligible=(z>0)&(uv[:,0]>=2)&(uv[:,0]<c['width']-2)&(uv[:,1]>=2)&(uv[:,1]<c['height']-2)&(d>0)&(d<k*sig*length)&(norm>.7)&(norm<1.3)&np.isfinite(dep)&(dep>0)&(z<dep+depthtol)&(clipped<3); clip(normal,offset,eligible)
    if plane: clip(np.asarray(plane['normal']),plane['offset']-plane['clearance'],np.ones(M,bool),True)
    if alive.sum()<16: raise ValueError('Support clipping removes almost all selected rows; check plane orientation/clearance')
    candidate=raw[alive].copy(); set_geometry(candidate,qq[alive],CC[alive],changed[alive]); geometry={'x','y','z'}|{'scale_'+str(j) for j in range(3)}|{'rot_'+str(j) for j in range(4)}
    appearance_exact=all(candidate[n].tobytes()==raw[n][alive].tobytes() for n in raw.dtype.names if n not in geometry); interior_exact=candidate[~changed[alive]].tobytes()==raw[alive][~changed[alive]].tobytes()
    if not appearance_exact or not interior_exact: raise RuntimeError('Source preservation assertion failed')
    raw_dir=root/'rollback_model'; candidate_dir=root/'candidate_model'; save(raw,head,raw_dir,a['cameras'],source_dir,deg); save(candidate,head,candidate_dir,a['cameras'],source_dir,deg)
    voxel=a.get('connectivity_voxel_size',span/128); cells,inv=np.unique(np.floor(q0/voxel).astype(np.int64),axis=0,return_inverse=True); pairs=cKDTree(cells).query_pairs(1.75,output_type='ndarray')
    if len(pairs):
        graph=coo_matrix((np.ones(2*len(pairs)),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(cells),len(cells))); nc,labels=connected_components(graph,directed=False)
    else: nc=len(cells); labels=np.arange(len(cells))
    rowlabels=labels[inv]; counts=np.bincount(rowlabels); connectivity={'voxel_size':voxel,'components':int(nc),'largest_component_rows':sorted(counts.tolist(),reverse=True)[:20]}
    metrics={}; images=[]; rrout={}; accepted=True; reasons=[]; proposed=bool(changed.any() or (~alive).any())
    if a.get('render_diagnostics',True):
        def render_model(model): return ctx.call('render_gaussian',{'model':str(model),'cameras':a['cameras'],'views':names,'resolution':a.get('resolution',731)})
        def contribution(vv,label):
            white=vv.copy()
            for j in range(3): white['f_dc_'+str(j)]=(1-.5)/.28209479177387814
            for key in fields(white,'f_rest_'): white[key]=0
            path=root/(label+'_contribution_model'); save(white,head,path,a['cameras'],source_dir,deg); p=path/'exposure.json'
            if p.exists(): p.unlink()
            return render_model(path)
        rraw=render_model(raw_dir); rcan=render_model(candidate_dir); araw=contribution(raw,'rollback'); acan=contribution(candidate,'candidate'); rrout={'rollback':rraw,'candidate':rcan,'rollback_contribution':araw,'candidate_contribution':acan}
        for i,n in enumerate(names):
            baseim=Image.open(renders[n]['rgb']).convert('RGB'); A=Image.open(resolve_render(rcan,n)).convert('RGB'); B=Image.open(resolve_render(rraw,n)).convert('RGB'); wh=A.size; source=np.asarray(baseim.resize(wh,Image.Resampling.BILINEAR),float)/255; ca=np.asarray(A,float)/255; ra=np.asarray(B.resize(wh),float)/255
            al=np.asarray(Image.open(resolve_render(acan,n)).convert('RGB').resize(wh),float).mean(2)/255; bl=np.asarray(Image.open(resolve_render(araw,n)).convert('RGB').resize(wh),float).mean(2)/255
            rec={'held_out':n in val,'mask_available':n in maskpaths,'contribution_note':'White render on black approximates accumulated asset alpha, not scene-visible membership.'}
            if n in maskpaths:
                m=np.asarray(Image.open(maskpaths[n]).resize(wh,Image.Resampling.NEAREST))>127; inner=binary_erosion(m,iterations=2); boundary=m&(distance_transform_edt(m)<=max(3,.04*max(wh))); union_pixels=max(int(m.sum()),1)
                def measure(rgb,alpha):
                    sil=alpha>.05; inter=int((sil&m).sum()); un=int((sil|m).sum()); leak=float(alpha[~m].sum()/max(alpha.sum(),1e-12))
                    return {'silhouette_iou':inter/max(un,1),'silhouette_recall':inter/union_pixels,'alpha_leakage_fraction':leak,'foreground_rgb_mse':float(np.mean((rgb[inner]-source[inner])**2)) if inner.any() else None,'boundary_rgb_mse':float(np.mean((rgb[boundary]-source[boundary])**2)) if boundary.any() else None}
                rec['rollback']=measure(ra,bl); rec['candidate']=measure(ca,al); r0=rec['rollback']; r1=rec['candidate']
                for key,limit in [('foreground_rgb_mse',a.get('max_heldout_rgb_mse_increase',.00025)),('boundary_rgb_mse',a.get('max_boundary_rgb_mse_increase',.001)),('alpha_leakage_fraction',a.get('max_alpha_leakage_increase',.005))]:
                    if r0[key] is not None and r1[key]>r0[key]+limit: accepted=False; reasons.append(n+': '+key+' regressed')
                if n in val and r1['silhouette_recall']<r0['silhouette_recall']-a.get('max_heldout_recall_loss',.03): accepted=False; reasons.append(n+': held-out recall regressed')
                yy,xx=np.where(m)
                if len(xx):
                    pad=12; box=(max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),min(wh[0],int(xx.max())+pad+1),min(wh[1],int(yy.max())+pad+1)); srcim=baseim.resize(wh).crop(box); bb=B.crop(box); aa=A.crop(box); im=Image.new('RGB',(3*aa.width,aa.height)); im.paste(srcim,(0,0)); im.paste(bb,(aa.width,0)); im.paste(aa,(2*aa.width,0)); op=root/('crop_%03d.png'%i); im.save(op); images.append(str(op)); rec['crop']=str(op)
            metrics[n]=rec
    if not any(n in maskpaths for n in val):
        reasons.append('No held-out masks: geometry change is unvalidated')
        if proposed: accepted=False
    if not a.get('render_diagnostics',True):
        reasons.append('Render diagnostics disabled: proposed clipping is not promoted')
        if proposed: accepted=False
    chosen=candidate if accepted else raw; mapping=selected[alive] if accepted else selected; final_dir=root/'model'; output=save(chosen,head,final_dir,a['cameras'],source_dir,deg)
    provenance=root/'source_rows.npz'; np.savez_compressed(provenance,source_indices=mapping,rollback_source_indices=selected,candidate_source_indices=selected[alive],source_sha256=np.array(source_sha),source_vertex_count=np.array(len(v)),selection_views=np.array(train),held_out_views=np.array(val))
    np.savez_compressed(root/'diagnostics.npz',candidate_source_indices=ids,positive_fraction=pf,visible_fraction=vf,negative_fraction=nf,hits=hits,visible_hits=visiblehits,contradictions=contradictions,available=available,selection=keep,selected_source_indices=selected,clipped=clipped,skipped_clip=skipped,retained=alive,retained_probability=mass,original_xyz=q0,candidate_xyz=qq,original_covariance=C0v,candidate_covariance=CC,component_labels=rowlabels)
    def contact_metrics(points,covs):
        if not plane: return None
        nn=np.asarray(plane['normal']); dd=plane['offset']-plane['clearance']; h=points@nn+dd; sd=np.sqrt(np.maximum(np.einsum('i,nij,j->n',nn,covs,nn),0))
        return {'finite_sigma_lower_quantiles':np.quantile(h-k*sd,[0,.01,.05,.5]).tolist(),'remaining_crossing_rows':int((h<k*sd-1e-7*span).sum()),'center_height_quantiles':np.quantile(h,[0,.01,.5]).tolist()}
    contact=contact_metrics(qq[alive],CC[alive]); finalcontact=contact if accepted else contact_metrics(q0,C0v)
    report={'source_sha256':source_sha,'source_rows':len(v),'candidate_rows':N,'selected_rows':M,'output_rows':len(chosen),'clipped_rows':int((clipped>0).sum()),'dropped_support_rows':int((~alive).sum()),'skipped_uncertain_clip_rows':int((skipped>0).sum()),'all_non_geometry_fields_exact':appearance_exact,'untouched_interior_rows_exact':interior_exact,'camera_bytes_exact':sha(final_dir/'cameras.json')==sha(a['cameras']),'selection_views':train,'held_out_views':val,'held_out_masks_used_for_selection':False,'uncapped_covariance_quadrature_samples':len(nodes),'sigma_extent':k,'support_plane':plane,'support_fit':fitreport,'candidate_contact':contact,'output_contact':finalcontact,'connectivity':connectivity,'unseen_selected_rows':int((visiblehits[keep]==0).sum()),'giant_footprint_candidates':int(giant.sum()),'clipping_accepted':accepted,'review_required':bool(not accepted or (skipped>0).any() or (visiblehits[keep]==0).any()),'acceptance_notes':reasons,'metrics':metrics,'resolved_reference_renders':renders,'limitations':['Weighted finite footprint quadrature and linearized projection are approximations; no radius cap is used.','No missing geometry is generated; indistinguishable reflections require better views or explicit exclusions.','Finite-sigma constraints do not hard clip the infinite tails used by native Gaussian rendering.','Acceptance compares selected raw and clipped assets, not semantic selection or shadows.','Source shell and support can share coarse rows: conservative skipping or rollback is expected when clipping damages the shell.','Connectivity is voxel-resolution dependent and diagnostic only.']}
    rp=root/'report.json'; rp.write_text(json.dumps(report,indent=2)); return {'model':str(final_dir),'point_cloud':output,'rollback_model':str(raw_dir),'candidate_model':str(candidate_dir),'source_rows':str(provenance),'diagnostics':str(root/'diagnostics.npz'),'report':str(rp),'clipping_accepted':accepted,'review_required':report['review_required'],'summary':{key:report[key] for key in ['selected_rows','output_rows','clipped_rows','dropped_support_rows','skipped_uncertain_clip_rows','unseen_selected_rows','all_non_geometry_fields_exact','untouched_interior_rows_exact']},'support_plane':plane,'candidate_contact':contact,'output_contact':finalcontact,'renders':rrout,'metrics':metrics,'images':images,'normalized_masks':maskpaths,'resolved_reference_renders':renders,'rollback_note':'rollback_model is source-exact selected rows; source_rows contains separate final, rollback and candidate row mappings. Candidate crops are not final if clipping_accepted is false.'}
