from concurrent.futures import ThreadPoolExecutor
import json, math, shutil, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix

TYPES={'float':'f4','float32':'f4','double':'f8','float64':'f8','int':'i4','int32':'i4','uint':'u4','uint32':'u4','short':'i2','int16':'i2','ushort':'u2','uint16':'u2','char':'i1','int8':'i1','uchar':'u1','uint8':'u1'}
C0=.28209479177387814

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()

def load_model(path):
    p=Path(path)
    if p.is_dir():
        files=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
        if not files: raise ValueError('No Gaussian checkpoint')
        p=max(files,key=lambda x:int(x.parent.name.rsplit('_',1)[1]))
    head=[]; props=[]; endian=None; n=None; elem=None
    with open(p,'rb') as f:
        for _ in range(1000):
            line=f.readline()
            if not line: raise ValueError('Truncated PLY header')
            head.append(line); s=line.decode('ascii').strip(); w=s.split()
            if s.startswith('format '): endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(w[1])
            if s.startswith('element '):
                elem=w[1]
                if elem=='vertex': n=int(w[2])
                elif int(w[2]): raise ValueError('Only scalar vertex PLY supported; cannot discard extra elements')
            if s.startswith('property ') and elem=='vertex':
                if len(w)!=3 or w[1] not in TYPES: raise ValueError('Scalar binary Gaussian PLY required')
                props.append((w[2],w[1]))
            if s=='end_header': break
        else: raise ValueError('Excessive PLY header')
        off=f.tell()
    if endian is None or n is None or n<1: raise ValueError('Nonempty binary PLY required')
    dt=np.dtype([(k,endian+TYPES[t]) for k,t in props])
    if p.stat().st_size!=off+n*dt.itemsize: raise ValueError('Unexpected PLY payload')
    v=np.memmap(p,mode='r',dtype=dt,offset=off,shape=(n,))
    required=['x','y','z','opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]+['f_dc_'+str(i) for i in range(3)]
    if any(k not in dt.names for k in required): raise ValueError('Missing native Gaussian fields')
    rest=[k for k in dt.names if k.startswith('f_rest_')]
    if len(rest) not in [0,9,24,45]: raise ValueError('SH degrees 0..3 required')
    return p,v,head,int(round(math.sqrt(len(rest)/3+1)-1))

def xyz(v): return np.stack([v[k] for k in ['x','y','z']],1).astype(float)

def geometry(v):
    sc=np.stack([v['scale_'+str(i)] for i in range(3)],1).astype(float)
    rot=np.stack([v['rot_'+str(i)] for i in range(4)],1).astype(float)
    good=np.isfinite(sc).all(1)&(np.abs(sc)<60).all(1)&np.isfinite(rot).all(1)&(np.linalg.norm(rot,axis=1)>1e-10)
    sc=np.where(good[:,None],sc,0); rot=np.where(good[:,None],rot,[1,0,0,0]); R=Rotation.from_quat(rot[:,[1,2,3,0]]).as_matrix(); A=R*np.exp(sc)[:,None,:]
    return A@A.transpose(0,2,1),good

def load_rows(spec,n,source_sha):
    if spec['source_sha256']!=source_sha: raise ValueError('Reviewed rows SHA mismatch')
    z=np.load(spec['path'],allow_pickle=False)
    if isinstance(z,np.lib.npyio.NpzFile):
        if 'indices' not in z: raise ValueError('Reviewed NPZ needs indices key')
        if 'source_sha256' in z and str(z['source_sha256'].item())!=source_sha: raise ValueError('Embedded source SHA mismatch')
        z=z['indices']
    z=np.asarray(z)
    if z.dtype==bool:
        if z.shape!=(n,): raise ValueError('Reviewed boolean rows must match full source count')
        z=np.flatnonzero(z)
    if z.ndim!=1 or z.dtype.kind not in 'iu' or (len(z) and (z.min()<0 or z.max()>=n)): raise ValueError('Invalid reviewed rows')
    return np.unique(z.astype(np.int64))

def write_model(v,head,dest,cameras,degree,source_dir,keep=None,diagnostic=None):
    dest=Path(dest); p=dest/'point_cloud/iteration_1/point_cloud.ply'; p.parent.mkdir(parents=True,exist_ok=True)
    count=len(v) if keep is None else int(keep.sum())
    with open(p,'wb') as f:
        for line in head: f.write(('element vertex %d\n'%count).encode() if line.startswith(b'element vertex ') else line)
        for st in range(0,len(v),50000):
            sl=slice(st,min(len(v),st+50000)); b=v[sl].copy()
            if diagnostic is not None:
                removal,protect=diagnostic
                b['f_dc_0']=(1-.5)/C0; b['f_dc_1']=(removal[sl].astype(float)-.5)/C0; b['f_dc_2']=(protect[sl].astype(float)-.5)/C0
                for key in b.dtype.names:
                    if key.startswith('f_rest_'): b[key]=0
            if keep is not None: b=b[keep[sl]]
            f.write(b.tobytes())
    shutil.copy2(cameras,dest/'cameras.json')
    if diagnostic is None and (source_dir/'exposure.json').is_file(): shutil.copy2(source_dir/'exposure.json',dest/'exposure.json')
    (dest/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(degree,str(dest)))
    return p

def read_mask(spec,wh):
    out=np.zeros((wh[1],wh[0]),bool)
    for path in spec if isinstance(spec,list) else [spec]:
        im=Image.open(path).convert('L')
        if abs(im.width/im.height-wh[0]/wh[1])>.015: raise ValueError('Mask camera aspect mismatch')
        out |= np.asarray(im.resize(wh,Image.Resampling.NEAREST))>127
    return out

def projection(q,C,f,near,k):
    c=f['c']; p=(q-f['center'])@f['R']; z=p[:,2]; rz=f['R'][:,2]
    varz=np.maximum(np.einsum('i,nij,j->n',rz,C,rz),0)
    good=np.isfinite(p).all(1)&np.isfinite(C).all((1,2))&(z-k*np.sqrt(varz)>near)
    uv=np.zeros((len(q),2)); J=np.zeros((len(q),2,3)); ids=np.flatnonzero(good)
    if len(ids):
        t=p[ids]; zz=z[ids]; uv[ids]=t[:,:2]/zz[:,None]*[c['fx'],c['fy']]+[c['cx'],c['cy']]
        J[ids,0,0]=c['fx']/zz; J[ids,1,1]=c['fy']/zz; J[ids,0,2]=-c['fx']*t[:,0]/zz**2; J[ids,1,2]=-c['fy']*t[:,1]/zz**2
        J=J@f['R'].T
    return uv,z,J,varz,good

def evidence(q,C,f,a,nodes,weights):
    uv,z,J,varz,valid=projection(q,C,f,a.get('near_plane',.01),a.get('sigma_extent',3))
    out=np.zeros((len(q),7),np.float32); status=np.zeros(len(q),np.uint8); status[~valid]=1
    S=J@C@J.transpose(0,2,1); S=(S+S.transpose(0,2,1))*.5; valid &= np.isfinite(S).all((1,2)); ids=np.flatnonzero(valid)
    if not len(ids): return out,status
    ev,U=np.linalg.eigh(S[ids]); huge=ev[:,-1]>(max(f['c']['width'],f['c']['height'])*2)**2
    status[ids[huge]]=2; ids=ids[~huge]; ev=ev[~huge]; U=U[~huge]
    if not len(ids): return out,status
    ev=np.maximum(ev,.09); L=U*np.sqrt(ev)[:,None,:]
    delta=np.einsum('nij,sj->nsi',L,nodes); samples=uv[ids,None,:]+delta; x=samples[:,:,0]; y=samples[:,:,1]; c=f['c']
    on=(x>=0)&(x<c['width'])&(y>=0)&(y<c['height']); coords=np.array([np.clip(y,0,c['height']-1),np.clip(x,0,c['width']-1)])
    rm=map_coordinates(f['remove_signed'],coords,order=1,mode='nearest')>=-a.get('mask_tolerance_pixels',1)
    rawrm=map_coordinates(f['remove'].astype(float),coords,order=0,mode='nearest')>.5
    pm=map_coordinates(f['protect'].astype(float),coords,order=0,mode='nearest')>.5; dep=map_coordinates(f['depth'],coords,order=0,mode='nearest')
    cross=np.einsum('i,nij,nkj->nk',f['R'][:,2],C[ids],J[ids]); invS=(U/ev[:,None,:])@U.transpose(0,2,1)
    regression=np.einsum('nij,nj->ni',invS,cross); zs=z[ids,None]+np.einsum('ni,nsi->ns',regression,delta)
    residual=np.sqrt(np.maximum(varz[ids]-np.einsum('ni,ni->n',cross,regression),0))
    tol=a.get('depth_tolerance_world',0)+a.get('depth_tolerance_fraction',.025)*np.maximum(zs,a.get('near_plane',.01)); tol=tol+np.minimum(residual[:,None],tol)
    known=on&np.isfinite(dep)&(dep>0)&(zs>a.get('near_plane',.01)); near=known&(np.abs(zs-dep)<=tol); occluded=known&(zs>dep+tol); front=known&(zs<dep-tol)
    den=np.maximum((on*weights).sum(1),1e-9)
    vals=[near&rm&~pm,near&~rm&~pm,near&pm&~rawrm,occluded,front,on&rm,near&pm&rawrm]
    for j,val in enumerate(vals): out[ids,j]=(val*weights).sum(1)/den
    out[ids[(on*weights).sum(1)<.2]]=0
    return out,status

def solve_graph(q,C,color,E,a,explicit_protect):
    N=len(q); R=E[:,:,0].sum(0); B=E[:,:,1].sum(0); P=E[:,:,2].sum(0); bmax=E[:,:,1].max(0); pmax=E[:,:,2].max(0)
    phits=(E[:,:,5]>=a.get('seed_positive_fraction',.55)).sum(0); vhits=(E[:,:,0]>=a.get('seed_positive_fraction',.55)).sum(0)
    veto=(pmax>=a.get('protected_veto_fraction',.15))|explicit_protect; negseed=(bmax>.65)&(B>R*1.5)
    seeds=(vhits>=a.get('minimum_seed_views',2))&(R/(R+2*B+4*P+1e-9)>.9)&(bmax<.25)&~veto
    weak=(phits>=2)&(E[:,:,5].sum(0)>1.5)&(B<.2)&(P<.05)
    eligible=(phits>=2)&((R>.05)|weak)&(bmax<.6)&~veto&~negseed; eligible |= seeds
    tree=cKDTree(q); K=min(N,a.get('graph_neighbors',12)+1); sample=q[np.linspace(0,N-1,min(N,10000)).astype(int)]
    dd,_=tree.query(sample,k=min(4,N),workers=1); dd=dd[:,-1] if dd.ndim==2 else dd; positive=dd[dd>1e-10]
    spacing=float(np.median(positive)) if len(positive) else 1e-4
    covscale=float(np.median(np.sqrt(np.maximum(np.linalg.eigvalsh(C)[:,-1],0))))
    radius=max(float(a.get('graph_radius',max(spacing*4,covscale*2))),1e-9)
    inv=np.linalg.inv(C+np.eye(3)*radius*radius*.0025); shape=C/np.maximum(np.trace(C,axis1=1,axis2=2)[:,None,None],1e-30)
    _,anchors=np.unique(np.floor((q-q.min(0))/(radius*.5)).astype(np.int64),axis=0,return_index=True); anchor_tree=cKDTree(q[anchors]); KA=min(6,len(anchors))
    edgei=[]; edgej=[]; edgew=[]
    for st in range(0,N,16000):
        ix=np.arange(st,min(st+16000,N)); d1,j1=tree.query(q[ix],k=K,distance_upper_bound=radius,workers=1)
        d2,j2=anchor_tree.query(q[ix],k=KA,distance_upper_bound=radius,workers=1)
        if d1.ndim==1: d1=d1[:,None]; j1=j1[:,None]
        if d2.ndim==1: d2=d2[:,None]; j2=j2[:,None]
        good2=j2<len(anchors); mapped=np.full(j2.shape,N,np.int64); mapped[good2]=anchors[j2[good2]]
        dd=np.concatenate([d1,d2],1); jj=np.concatenate([j1,mapped],1); ii=np.broadcast_to(ix[:,None],jj.shape)
        good=(jj<N)&(ii!=jj)&np.isfinite(dd); ii=ii[good]; jj=jj[good]; dist=dd[good]; delta=q[ii]-q[jj]
        mah=.5*(np.einsum('ni,nij,nj->n',delta,inv[ii],delta)+np.einsum('ni,nij,nj->n',delta,inv[jj],delta))
        dc=np.sum((color[ii]-color[jj])**2,1)/a.get('graph_color_sigma',.15)**2; ds=np.sum((shape[ii]-shape[jj])**2,(1,2))
        weight=np.exp(-.5*(dist/radius)**2-.08*np.minimum(mah,200)-.5*dc-2*ds); good=(weight>.025)&(mah<80)
        edgei.append(ii[good]); edgej.append(jj[good]); edgew.append(weight[good].astype(np.float32))
    W=coo_matrix((np.concatenate(edgew),(np.concatenate(edgei),np.concatenate(edgej))),shape=(N,N)).tocsr(); W=(W+W.T)*.5
    degree=np.asarray(W.sum(1)).ravel(); prior=R/(R+2*B+4*P+.25); prior=np.where(weak&(R<.05),.5,prior); unary=.5+R+B+P
    probability=prior.astype(np.float32); probability[veto|negseed]=0; probability[seeds]=1
    for _ in range(a.get('graph_iterations',24)):
        probability=((unary*prior+2*(W@probability))/(unary+2*degree)).astype(np.float32); probability[veto|negseed]=0; probability[seeds]=1
    reachable=seeds.copy(); hops=np.full(N,-1,np.int16); hops[seeds]=0
    for h in range(1,a.get('completion_hops',3)+1):
        nxt=(W@reachable.astype(np.float32)>0)&eligible&~reachable; hops[nxt]=h; reachable |= nxt
    completion=eligible&reachable&(probability>=a.get('completion_probability',.8))&~seeds; selected=seeds|completion
    return selected,probability,veto,seeds,hops,{'radius':radius,'anchors':len(anchors),'edges':int(W.nnz),'remove_seeds':int(seeds.sum()),'protected_veto_rows':int(veto.sum()),'negative_seeds':int(negseed.sum()),'completed_rows':int(completion.sum()),'uncertain_evidence_rows':int((eligible&~selected).sum())}

def run(arguments,ctx):
    a=dict(arguments); train=list(a['selection_views']); held=list(a.get('held_out_views',[])); names=train+held; resolution=a.get('resolution',600)
    if len(set(names))!=len(names) or len(train)<2: raise ValueError('Unique disjoint selection and held-out views required; at least two selection views')
    minimum_seed_views=a.get('minimum_seed_views',2)
    if not isinstance(minimum_seed_views,int) or not 1<=minimum_seed_views<=len(train): raise ValueError('minimum_seed_views must be between 1 and selection view count')
    coverage_threshold=a.get('minimum_removal_coverage',.7)
    if not np.isfinite(coverage_threshold) or not 0<=coverage_threshold<=1: raise ValueError('minimum_removal_coverage must be finite in [0,1]')
    bypass=coverage_threshold==0
    if not a.get('protected_masks') and not a.get('protected_prompt') and not a.get('protected_rows'): raise ValueError('Protection evidence required: provide protected_masks for at least two selection views and each held-out view, or protected_prompt to segment them, or reviewed protected_rows. Inspect the masks before use.')
    root=ctx.path('preservation_removal'); root.mkdir(exist_ok=True); src,v,head,deg=load_model(a['model']); source_sha=sha(src); Nsrc=len(v); source_dir=src.parent.parent.parent
    localized_ids=None
    if a.get('selection'):
        if a.get('reviewed_candidates'): raise ValueError('Provide selection or reviewed_candidates, not both')
        artifact=np.load(a['selection'],allow_pickle=False);meta=json.loads(str(artifact['metadata']))
        if meta['source_sha256']!=source_sha or meta['camera_sha256']!=sha(a['cameras']): raise ValueError('Selection belongs to another source model or cameras')
        if set(meta['selection_views']) & set(held): raise ValueError('Removal held-out views were used in localization')
        localized_ids=load_rows({'path':a['selection'],'source_sha256':source_sha},Nsrc,source_sha)
    if localized_ids is not None and not a.get('remove_masks') and not a.get('remove_prompt'):
        recorded=meta['selection_arguments'].get('positive_masks',{})
        expected=meta['positive_mask_hashes']
        for name,paths in recorded.items():
            paths=paths if isinstance(paths,list) else [paths]
            if [sha(path) for path in paths]!=expected.get(name): raise ValueError('Selection masks have changed')
        a['remove_masks']={name:recorded[name] for name in names if name in recorded}
    if not a.get('remove_masks') and not a.get('remove_prompt'): raise ValueError('Runtime remove masks or prompt required')
    source_model=a['model']
    if Path(source_model).is_file():
        source_model=root/'source_render_model'; write_model(v,head,source_model,a['cameras'],deg,source_dir)
    def render(model,views): return ctx.call('render_gaussian',{'model':str(model),'cameras':a['cameras'],'views':views,'resolution':resolution})
    cams=json.load(open(a['cameras'])); lookup={c['img_name']:c for c in cams}
    if len(lookup)!=len(cams): raise ValueError('Duplicate registered cameras')
    references=dict(a.get('reference_renders',{})); before=None
    if a.get('mode','remove')=='remove':
        before=render(source_model,names)
        for n in names: references[n]={'rgb':str(Path(before['rgb'])/(Path(n).stem+'.png')),'depth':str(Path(before['depth'])/(Path(n).stem+'.npy'))}
    else:
        missing=[n for n in names if n not in references]
        if missing:
            rr=render(source_model,missing)
            for n in missing: references[n]={'rgb':str(Path(rr['rgb'])/(Path(n).stem+'.png')),'depth':str(Path(rr['depth'])/(Path(n).stem+'.npy'))}
    masks={key:dict(a.get(key,{})) for key in ['remove_masks','protected_masks']}; segmentation=[]
    pending=[(key,n,a[promptkey]) for key,promptkey in [('remove_masks','remove_prompt'),('protected_masks','protected_prompt')]
             if a.get(promptkey) for n in names if n not in masks[key]]
    with ThreadPoolExecutor(max_workers=min(8,max(1,len(pending)))) as pool:
        futures={(key,n):pool.submit(ctx.call,'segment_image',{'image':references[n]['rgb'],'prompt':prompt}) for key,n,prompt in pending}
        segments={key:future.result() for key,future in futures.items()}
    for key,promptkey in [('remove_masks','remove_prompt'),('protected_masks','protected_prompt')]:
        if a.get(promptkey):
            for n in names:
                if n in masks[key]: continue
                seg=segments[(key,n)]
                if seg.get('count',len(seg.get('instances',[])))!=1: raise ValueError('Ambiguous/empty prompt for '+key+' '+n+': provide reviewed mask(s), not absence assumptions')
                masks[key][n]=seg['instances'][0]['mask']; segmentation.append({'kind':key,'view':n,'mask':masks[key][n]})
    fs={}; maskpaths={}
    for i,n in enumerate(names):
        if n not in lookup: raise ValueError('Unregistered camera '+n)
        c=dict(lookup[n]); R=np.asarray(c['rotation'],float); center=np.asarray(c['position'],float)
        if R.shape!=(3,3) or center.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(center).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<0: raise ValueError('Proper finite C2W camera required')
        if min(c['width'],c['height'],c['fx'],c['fy'])<=0: raise ValueError('Invalid camera intrinsics')
        w,h=int(c['width']),int(c['height']); scale=resolution/max(w,h); W=max(1,round(w*scale)); H=max(1,round(h*scale))
        c.update({'width':W,'height':H,'fx':c['fx']*W/w,'fy':c['fy']*H/h,'cx':c.get('cx',w/2)*W/w,'cy':c.get('cy',h/2)*H/h})
        if n in train and n not in masks['remove_masks']: raise ValueError('Missing selection remove mask '+n)
        rm=read_mask(masks['remove_masks'][n],(W,H)) if n in masks['remove_masks'] else np.zeros((H,W),bool)
        pm=read_mask(masks['protected_masks'][n],(W,H)) if n in masks['protected_masks'] else np.zeros((H,W),bool)
        if n in train and rm.sum()<4: raise ValueError('Empty remove mask is not evidence of absence')
        dep=np.load(references[n]['depth'],allow_pickle=False).squeeze()
        if dep.ndim!=2 or abs(dep.shape[1]/dep.shape[0]-w/h)>.015: raise ValueError('Registered native camera-z HxW depth required')
        dep=np.asarray(Image.fromarray(dep.astype('float32')).resize((W,H),Image.Resampling.NEAREST))
        fs[n]={'c':c,'R':R,'center':center,'remove':rm,'protect':pm,'remove_signed':distance_transform_edt(rm)-distance_transform_edt(~rm),'depth':dep}; maskpaths[n]={}
        for key,mask in [('remove',rm),('protected',pm)]:
            path=root/('%03d_%s.png'%(i,key)); Image.fromarray(mask.astype('uint8')*255).save(path); maskpaths[n][key]=str(path)
    protected_ids=load_rows(a['protected_rows'],Nsrc,source_sha) if a.get('protected_rows') else np.array([],np.int64)
    if sum(bool(fs[n]['protect'].any()) for n in train)<2 and not len(protected_ids): raise ValueError('At least two selection protected masks or reviewed protected rows required')
    bounds=np.asarray(a['bounds'],float) if 'bounds' in a else None
    if bounds is not None and (bounds.shape!=(2,3) or not np.isfinite(bounds).all() or np.any(bounds[1]<=bounds[0])): raise ValueError('Invalid reviewed bounds')
    if a.get('use_localized_selection'):
        if localized_ids is None: raise ValueError('use_localized_selection requires selection')
        ids=localized_ids
        if bounds is not None:
            qq=xyz(v[ids]); ids=ids[((qq>=bounds[0])&(qq<=bounds[1])).all(1)]
    elif a.get('reviewed_candidates'):
        ids=load_rows(a['reviewed_candidates'],Nsrc,source_sha)
        if bounds is not None:
            qq=xyz(v[ids]); ids=ids[((qq>=bounds[0])&(qq<=bounds[1])).all(1)]
    else:
        candidates=[]
        for st in range(0,Nsrc,50000):
            sl=slice(st,min(st+50000,Nsrc)); block=v[sl]; q=xyz(block); C,good=geometry(block); good &= np.isfinite(q).all(1); hit=np.zeros(len(q),bool)
            if bounds is not None: good &= ((q>=bounds[0])&(q<=bounds[1])).all(1)
            for n in train:
                f=fs[n]; uv,z,J,varz,valid=projection(q,C,f,a.get('near_plane',.01),a.get('sigma_extent',3)); c=f['c']; S=J@C@J.transpose(0,2,1)
                radius=a.get('sigma_extent',3)*np.sqrt(np.maximum(np.trace(S,axis1=1,axis2=2),0))
                coord=[np.clip(uv[:,1],0,c['height']-1),np.clip(uv[:,0],0,c['width']-1)]; dist=map_coordinates(f['remove_signed'],coord,order=1,mode='nearest')
                onscreen=(uv[:,0]+radius>=0)&(uv[:,0]-radius<c['width'])&(uv[:,1]+radius>=0)&(uv[:,1]-radius<c['height'])
                hit |= valid&onscreen&(dist>=-radius-a.get('mask_tolerance_pixels',1))
            candidates.append(np.flatnonzero(good&hit)+st)
        ids=np.concatenate(candidates)
    if localized_ids is not None:
        if bounds is not None:
            qloc=xyz(v[localized_ids]);localized_ids=localized_ids[((qloc>=bounds[0])&(qloc<=bounds[1])).all(1)]
        ids=np.union1d(ids,localized_ids)
    if len(ids)>a.get('max_candidates',1800000): raise ValueError('Candidate budget exceeded: supply reviewed candidates/bounds; no silent truncation')
    if len(ids)<2: raise ValueError('Too few source candidates')
    q=xyz(v[ids]); C,valid=geometry(v[ids]); valid &= np.isfinite(q).all(1); invalid_count=int((~valid).sum()); ids=ids[valid]; q=q[valid]; C=C[valid]; N=len(ids)
    if N<2: raise ValueError('No valid candidate geometry')
    k=a.get('sigma_extent',3); grid=np.linspace(-k,k,a.get('quadrature_steps',7)); x,y=np.meshgrid(grid,grid); take=x*x+y*y<=k*k+1e-9
    nodes=np.stack([x[take],y[take]],1); weights=np.exp(-.5*(x[take]**2+y[take]**2)); weights/=weights.sum()
    E=np.zeros((len(train),N,7),np.float32); statuses=np.zeros((len(train),N),np.uint8)
    for j,n in enumerate(train):
        for st in range(0,N,4096):
            sl=slice(st,min(st+4096,N)); E[j,sl],statuses[j,sl]=evidence(q[sl],C[sl],fs[n],a,nodes,weights)
    color=np.stack([v['f_dc_'+str(i)][ids] for i in range(3)],1)*C0+.5; colorvalid=np.isfinite(color).all(1); color=np.nan_to_num(color,nan=0,posinf=0,neginf=0)
    if a.get('use_localized_selection'):
        veto=(E[:,:,2].max(0)>=a.get('protected_veto_fraction',.15))|np.isin(ids,protected_ids)|~colorvalid
        selected=~veto; probability=selected.astype(np.float32); seeds=selected.copy(); hops=np.zeros(N,np.int16)
        graph={'mode':'localized_selection','protected_veto_rows':int(veto.sum())}
    else:
        selected,probability,veto,seeds,hops,graph=solve_graph(q,C,color,E,a,np.isin(ids,protected_ids)|~colorvalid); selected &= ~veto
    remove_ids=ids[selected]; remove=np.zeros(Nsrc,bool); remove[remove_ids]=True
    if remove.all(): raise ValueError('Refusing whole-scene removal')
    selection=root/'selection.npz'; np.savez_compressed(selection,indices=remove_ids,source_sha256=np.array(source_sha),source_vertex_count=np.array(Nsrc),selection_views=np.array(train),held_out_views=np.array(held))
    diagnostics=root/'evidence.npz'; channels=['near_remove','near_background','near_protected','occluded','front_uncertain','silhouette','overlap_uncertain']
    np.savez_compressed(diagnostics,candidate_source_indices=ids,evidence=E,evidence_channels=np.array(channels),projection_status=statuses,probability=probability,protected_veto=veto,remove_seeds=seeds,completion_hops=hops,selected=selected)
    images=[]; overlays={}
    for i,n in enumerate(names):
        f=fs[n]; c=f['c']; wh=(c['width'],c['height']); im=np.array(Image.open(references[n]['rgb']).convert('RGB').resize(wh)); uv,z,J,varz,ok=projection(q,C,f,a.get('near_plane',.01),k)
        ii=np.rint(uv).astype(np.int64); ok &= (ii[:,0]>=0)&(ii[:,0]<wh[0])&(ii[:,1]>=0)&(ii[:,1]<wh[1])
        for subset,rgb in [(~selected&~veto&(probability>.3),[255,220,0]),(veto,[0,220,255]),(selected,[255,20,0])]:
            jj=np.flatnonzero(ok&subset); im[ii[jj,1],ii[jj,0]]=rgb
        p=root/('%03d_projected_review.png'%i); Image.fromarray(im).save(p); overlays[n]=str(p)
        if a.get('mode','remove')=='select': images.append(str(p))
    report={'source_sha256':source_sha,'source_rows':Nsrc,'candidate_rows':N,'selected_rows':len(remove_ids),'invalid_candidate_geometry':invalid_count,'near_camera_or_invalid_view_rows':int((statuses==1).sum()),'oversize_footprint_view_rows':int((statuses==2).sum()),'graph':graph,'selection_views':train,'held_out_views':held,'held_out_used_for_selection':False,'independent_held_out_available':bool(held),'selection_view_count':len(train),'minimum_seed_views':minimum_seed_views,'bounds_applied':bounds is not None,'coverage_gate_disabled':bypass,'minimum_removal_coverage':coverage_threshold,'quadrature_samples':len(nodes),'segmentation':segmentation,'evidence_channels':channels,'accepted':False,'preservation_passed':False,'coverage_passed':False,'review_required':True,'limitations':['Near-depth is uncertain: native inverse-depth is an alpha-composited moment, not hidden-surface truth.','Finite quadrature and linearized projection can miss thin details; review omitted fragments and yellow uncertain centers.','Graph completion is bounded and may retain disconnected or unobserved parts. Red/cyan/yellow center overlays are not occlusion-aware.','Protected-only gates cannot certify hidden protected geometry or overlapping inaccurate masks.','Coverage is mean source-visible removed contribution on exclusive masks, not semantic absence; broad/fill masks require review.','No disocclusion reconstruction, planar geometry, donor ranking or automatic appearance synthesis.','Native alpha and contributions are quantized to 8 bits; differences below 1/255 are unresolved.','Zero coverage threshold explicitly publishes the candidate regardless of diagnostic failures; accepted is not semantic completion.','With no held-out views, diagnostics are on selection views only, not independent validation.']}
    result={'selection':str(selection),'diagnostics':str(diagnostics),'source_sha256':source_sha,'selected_count':len(remove_ids),'normalized_masks':maskpaths,'accepted':False,'preservation_passed':False,'coverage_passed':False,'coverage_gate_disabled':bypass,'independent_held_out_available':bool(held),'review_required':True,'model':str(a['model']),'candidate_model':None,'projected_overlays':overlays,'images':images}
    if a.get('mode','remove')=='select': report['acceptance_notes']=['Selection only: subtraction and preservation/coverage acceptance not performed']
    else:
        keep=~remove; candidate=root/'candidate_model'; output=write_model(v,head,candidate,a['cameras'],deg,source_dir,keep)
        _,written,_,_=load_model(candidate); at=0; exact=True
        for st in range(0,Nsrc,50000):
            sl=slice(st,min(st+50000,Nsrc)); b=v[sl][keep[sl]]
            if written[at:at+len(b)].tobytes()!=b.tobytes(): exact=False; break
            at+=len(b)
        if not exact or sha(candidate/'cameras.json')!=sha(a['cameras']): raise RuntimeError('Exact source row/camera preservation failed')
        provenance=root/'provenance.npz'; np.savez_compressed(provenance,retained_source_indices=np.flatnonzero(keep),removed_source_indices=remove_ids,source_sha256=np.array(source_sha),source_row_count=np.array(Nsrc),camera_sha256=np.array(sha(a['cameras'])))
        protectall=np.zeros(Nsrc,bool); protectall[ids[veto]]=True; protectall[protected_ids]=True
        source_diag=root/'source_alpha_membership'; after_diag=root/'after_alpha_membership'
        write_model(v,head,source_diag,a['cameras'],deg,source_dir,diagnostic=(remove,protectall)); write_model(v,head,after_diag,a['cameras'],deg,source_dir,keep,diagnostic=(remove,protectall))
        rendered={'before':before,'after':render(candidate,names),'source_alpha_membership':render(source_diag,names),'after_alpha_membership':render(after_diag,names)}
        metrics={}; images=[]; reasons=[]; preserve_reasons=[]; coverage_reasons=[]; complete=True; diagdir=root/'view_diagnostics'; diagdir.mkdir(exist_ok=True)
        for i,n in enumerate(names):
            f=fs[n]; wh=(f['c']['width'],f['c']['height']); stem=Path(n).stem
            def arr(label):
                im=Image.open(Path(rendered[label]['rgb'])/(stem+'.png')).convert('RGB')
                if im.size!=wh: raise RuntimeError('Renderer camera dimensions changed')
                return np.asarray(im,float)/255
            b=arr('before'); ca=arr('after'); ds=arr('source_alpha_membership'); da=arr('after_alpha_membership')
            rm=f['remove']; pm=f['protect']; tolerance=int(math.ceil(a.get('mask_tolerance_pixels',1)))+2; envelope=binary_dilation(rm,iterations=tolerance)
            protected_only=binary_erosion(pm,iterations=1)&~envelope; outside=~envelope; overlap=pm&envelope; delta=np.abs(ca-b); changed=delta.max(2)>2/255
            exclusive=rm&~binary_dilation(pm,iterations=1); coverage=float(ds[:,:,1][exclusive].mean()) if exclusive.any() else None
            rec={'held_out':n in held,'remove_mask_available':n in masks['remove_masks'],'protected_mask_available':n in masks['protected_masks'],'protected_only_pixels':int(protected_only.sum()),'protected_overlap_pixels':int(overlap.sum()),'exclusive_remove_pixels':int(exclusive.sum()),'visible_removal_coverage_proxy':coverage}
            def measure(region,key):
                rec[key+'_mae']=float(delta[region].mean()) if region.any() else None; rec[key+'_changed_fraction']=float(changed[region].mean()) if region.any() else None; rec[key+'_max']=float(delta[region].max()) if region.any() else None
            measure(protected_only,'protected'); measure(overlap,'protected_overlap'); measure(outside,'outside_remove')
            if n in held and (not rec['remove_mask_available'] or not rec['protected_mask_available'] or protected_only.sum()<16):
                complete=False; preserve_reasons.append(n+': incomplete held-out remove/protected evidence or no protected-only pixels')
            for key,limit in [('protected_mae',a.get('max_protected_mae',.002)),('protected_changed_fraction',a.get('max_protected_changed_fraction',.01)),('outside_remove_mae',a.get('max_outside_mae',.001)),('outside_remove_changed_fraction',a.get('max_outside_changed_fraction',.01))]:
                if rec[key] is not None and rec[key]>limit: preserve_reasons.append(n+': '+key+' exceeded gate')
            if coverage is None or coverage<coverage_threshold: coverage_reasons.append(n+': insufficient source-visible removal coverage; retained object/uncertainty review required')
            loss=np.maximum(ds[:,:,0]-da[:,:,0],0); exposed=(ds[:,:,1]>1/255)&(loss>2/255); holes=exposed&(da[:,:,0]<.98)
            rec.update({'source_visible_removal_pixels':int((ds[:,:,1]>1/255).sum()),'new_disocclusion_pixels':int(exposed.sum()),'uncovered_support_pixels':int(holes.sum()),'protected_alpha_loss_pixels':int((protected_only&(loss>2/255)).sum())})
            for label,data in [('source_alpha',ds[:,:,0]),('after_alpha',da[:,:,0]),('removed_visible_contribution',ds[:,:,1]),('protected_seed_visible_contribution',ds[:,:,2]),('alpha_loss',loss),('new_disocclusion',exposed),('uncovered_support',holes),('protected_changed',protected_only&changed),('undercovered_remove',exclusive&(ds[:,:,1]<.5))]:
                p=diagdir/('%03d_%s.png'%(i,label)); Image.fromarray(np.uint8(np.clip(data,0,1)*255)).save(p); rec[label]=str(p)
            affected=rm|pm|(ds[:,:,1]>1/255); yy,xx=np.where(affected); box=(max(0,int(xx.min())-12),max(0,int(yy.min())-12),min(wh[0],int(xx.max())+13),min(wh[1],int(yy.max())+13)) if len(xx) else (0,0,*wh)
            overlay=b.copy(); visible=ds[:,:,1]>1/255; overlay[visible]=.5*overlay[visible]+[.5,0,0]; overlay[protected_only&changed]=[0,1,1]
            ims=[Image.fromarray(np.uint8(np.clip(data,0,1)*255)).crop(box) for data in [b,ca,overlay]]; montage=Image.new('RGB',(ims[0].width*3,ims[0].height+20),'white'); draw=ImageDraw.Draw(montage)
            for j,(im,label) in enumerate(zip(ims,['Source','Subtraction candidate','Red: removed; cyan: protected change'])): montage.paste(im,(j*im.width,20)); draw.text((j*im.width+2,3),label,fill='black')
            p=diagdir/('%03d_crop.png'%i); montage.save(p); images.append(str(p)); rec['crop']=str(p); metrics[n]=rec
        if not len(remove_ids): coverage_reasons.append('No confident removal rows: request better evidence')
        preservation_passed=complete and not preserve_reasons; coverage_passed=bool(len(remove_ids)) and not coverage_reasons
        accepted=bypass or (preservation_passed and coverage_passed)
        basis='explicit_zero_coverage_candidate_override' if bypass else 'preservation_and_coverage_gates'
        reasons=preserve_reasons+coverage_reasons
        if bypass: reasons.append('minimum_removal_coverage=0: caller explicitly requested candidate output regardless of gate diagnostics; inspect rendered views')
        if not held: reasons.append('No independent held-out views: diagnostics use selection views only')
        report.update({'accepted':accepted,'preservation_passed':preservation_passed,'coverage_passed':coverage_passed,'acceptance_basis':basis,'acceptance_notes':reasons,'held_out_evidence_complete':complete if held else False,'retained_serialized_row_bytes_exact':exact,'camera_bytes_exact':True,'retained_rows':int(keep.sum()),'output_sha256':sha(output),'metrics':metrics,'candidate_model':str(candidate),'alpha_semantics':'R=native accumulated alpha; G=removed-row contribution with source occlusion; B=protected-seed contribution, not full semantic mask. 8-bit quantized.','review_required':True})
        result.update({'accepted':accepted,'preservation_passed':preservation_passed,'coverage_passed':coverage_passed,'acceptance_basis':basis,'model':str(candidate) if accepted else str(a['model']),'candidate_model':str(candidate),'point_cloud':str(output) if accepted else str(src),'candidate_point_cloud':str(output),'provenance':str(provenance),'renders':rendered,'metrics':metrics,'images':images,'repair_note':'Uncovered support/new-disocclusion images bound review only, not a planar fill authorization. Review observed support layers and donors; recheck actual views/preservation after bounded repair.'})
    rp=root/'report.json'; rp.write_text(json.dumps(report,indent=2,allow_nan=False)); result['report']=str(rp); result['summary']={key:report[key] for key in ['source_rows','candidate_rows','selected_rows','graph','accepted','preservation_passed','coverage_passed','coverage_gate_disabled','independent_held_out_available']}; result['acceptance_notes']=report.get('acceptance_notes',[]); result['held_out_evidence_complete']=report.get('held_out_evidence_complete',False)
    return result
