import json, math, hashlib, shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

TYPES={'float':'f4','float32':'f4','double':'f8','float64':'f8','int':'i4','int32':'i4','uint':'u4','uint32':'u4','short':'i2','int16':'i2','ushort':'u2','uint16':'u2','char':'i1','int8':'i1','uchar':'u1','uint8':'u1'}
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()
def locate(p):
    p=Path(p)
    if p.is_file(): return p
    fs=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
    if not fs: raise ValueError('No Gaussian PLY at '+str(p))
    return max(fs,key=lambda x:int(x.parent.name.rsplit('_',1)[1]))
def load(p):
    p=locate(p); head=[]; props=[]; n=None; elem=None; endian=None
    with open(p,'rb') as f:
        for _ in range(1000):
            line=f.readline()
            if not line: raise ValueError('Incomplete PLY header')
            s=line.decode('ascii').strip(); head.append(line)
            if s.startswith('format '): endian={'binary_little_endian':'<','binary_big_endian':'>'}.get(s.split()[1])
            if s.startswith('element '):
                _,elem,num=s.split()
                if elem=='vertex': n=int(num)
                elif int(num): raise ValueError('Only scalar vertex PLY supported')
            if s.startswith('property ') and elem=='vertex':
                sp=s.split()
                if len(sp)!=3 or sp[1] not in TYPES: raise ValueError('Scalar native Gaussian PLY required')
                props.append((sp[2],sp[1]))
            if s=='end_header': break
        else: raise ValueError('Invalid PLY header')
        if endian is None or n is None or n<1: raise ValueError('Binary Gaussian PLY required')
        offset=f.tell(); dt=np.dtype([(k,endian+TYPES[t]) for k,t in props])
    if p.stat().st_size!=offset+n*dt.itemsize: raise ValueError('Unexpected PLY payload')
    return p,np.memmap(p,mode='r',dtype=dt,offset=offset,shape=(n,)),head,offset

def fields(v,p): return sorted([k for k in v.dtype.names if k.startswith(p)],key=lambda k:int(k.rsplit('_',1)[1]))
def xyz(v): return np.stack([v[k] for k in ['x','y','z']],1).astype(float)
def degree(v):
    required=['x','y','z','opacity']+['scale_'+str(j) for j in range(3)]+['rot_'+str(j) for j in range(4)]+['f_dc_'+str(j) for j in range(3)]
    if any(k not in v.dtype.names for k in required): raise ValueError('Native Gaussian parameters missing')
    ks=fields(v,'f_rest_'); K=len(ks)//3+1; d=round(math.sqrt(K)-1)
    if K!=(d+1)**2 or len(ks)!=3*(K-1) or d>3: raise ValueError('Supported real SH degree is 0..3')
    return d

def basis(d,degree):
    x,y,z=d.T; ar=[np.ones_like(x)*.28209479177387814]
    if degree>=1: ar += [-.4886025119029199*y,.4886025119029199*z,-.4886025119029199*x]
    if degree>=2: ar += [1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*z*z-x*x-y*y),-1.0925484305920792*x*z,.5462742152960396*(x*x-y*y)]
    if degree>=3: ar += [-.5900435899266435*y*(3*x*x-y*y),2.890611442640554*x*y*z,-.4570457994644658*y*(4*z*z-x*x-y*y),.3731763325901154*z*(2*z*z-3*x*x-3*y*y),-.4570457994644658*x*(4*z*z-x*x-y*y),1.445305721320277*z*(x*x-y*y),-.5900435899266435*x*(x*x-3*y*y)]
    return np.stack(ar,1)

def run(arguments,ctx):
    a=dict(arguments); root=ctx.path('asset_composition'); root.mkdir(exist_ok=True)
    ap,av,ah,ao=load(a['asset_model']); ad=degree(av); ash=sha(ap)
    if a.get('asset_sha256') and a['asset_sha256']!=ash: raise ValueError('Asset SHA does not match reviewed source')
    rg=a.get('asset_index_range',[0,len(av)])
    if len(rg)!=2 or not 0<=rg[0]<rg[1]<=len(av): raise ValueError('Invalid half-open asset row range')
    original=av[rg[0]:rg[1]]; av=original.copy()
    for name in av.dtype.names:
        if av[name].dtype.kind=='f' and not np.isfinite(av[name]).all(): raise ValueError('Nonfinite asset field '+name)
    if a.get('base_model'):
        bp,bv,head,bo=load(a['base_model']); bd=degree(bv); bsha=sha(bp); nb=len(bv)
    else: bp=None; bv=None; bd=ad; head=ah; bsha=None; nb=0
    if ad>bd: raise ValueError('Asset SH degree exceeds base; truncation not allowed')
    T=np.asarray(a.get('world_transform',np.eye(4)),float)
    if T.size!=16: raise ValueError('world_transform must have 16 values')
    T=T.reshape(4,4)
    if not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1],atol=1e-10): raise ValueError('Invalid homogeneous transform')
    s=float(np.linalg.norm(T[:3,:3],axis=0).mean()); R=T[:3,:3]/max(s,1e-30)
    if s<=0 or not np.allclose(R.T@R,np.eye(3),atol=1e-6) or abs(np.linalg.det(R)-1)>1e-6: raise ValueError('Only proper rotation and positive uniform scale are allowed; no shear, reflection or anisotropy')
    q=xyz(av)@T[:3,:3].T+T[:3,3]; quat=np.stack([av['rot_'+str(j)] for j in range(4)],1).astype(float)
    if np.any(np.linalg.norm(quat,axis=1)<1e-10): raise ValueError('Zero covariance quaternion')
    rotated=not np.allclose(R,np.eye(3),atol=1e-12); logscale=math.log(s)
    newquat=(Rotation.from_matrix(R)*Rotation.from_quat(quat[:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]] if rotated else quat
    scales=np.exp(np.stack([av['scale_'+str(j)] for j in range(3)],1).astype(float))*s
    if not np.isfinite(scales).all() or np.any(scales<=0): raise ValueError('Invalid transformed Gaussian scales')
    for j in range(3): av['scale_'+str(j)]+=logscale
    if rotated:
        for j in range(4): av['rot_'+str(j)]=newquat[:,j]
        if all(k in av.dtype.names for k in ['nx','ny','nz']):
            normal=np.stack([av[k] for k in ['nx','ny','nz']],1)@R.T
            for j,k in enumerate(['nx','ny','nz']): av[k]=normal[:,j]
    K=(ad+1)**2; shres=0.; verifyres=0.; ks=fields(av,'f_rest_'); matrices={}
    if rotated and ad:
        dirs=np.random.default_rng(47).normal(size=(160,3)); dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
        checks=np.random.default_rng(61).normal(size=(113,3)); checks/=np.linalg.norm(checks,axis=1,keepdims=True)
        B=basis(dirs,ad); B0=basis(dirs@R,ad); V=basis(checks,ad); V0=basis(checks@R,ad)
        # Independent degree blocks avoid numerical leakage into DC or other orders.
        for l in range(1,ad+1):
            sl=slice(l*l,(l+1)**2); A=np.linalg.lstsq(B[:,sl],B0[:,sl],rcond=None)[0]; matrices[l]=A
            shres=max(shres,float(np.max(np.abs(B[:,sl]@A-B0[:,sl])))); verifyres=max(verifyres,float(np.max(np.abs(V[:,sl]@A-V0[:,sl]))))
        if verifyres>1e-8: raise RuntimeError('Directional SH rotation verification failed')
        for st in range(0,len(av),16384):
            en=min(len(av),st+16384); coeff=np.stack([original[key][st:en] for key in ks],1).reshape(en-st,3,K-1).astype(float); out=coeff.copy()
            for l,A in matrices.items():
                sl=slice(l*l-1,(l+1)**2-1); out[:,:,sl]=coeff[:,:,sl]@A.T
            flat=out.reshape(en-st,-1)
            for j,key in enumerate(ks): av[key][st:en]=flat[:,j]
    contact=None; shift=0.
    if a.get('observed_support'):
        p=a['observed_support']; n=np.asarray(p['normal'],float); norm=np.linalg.norm(n)
        if n.shape!=(3,) or not np.isfinite(n).all() or norm<1e-10 or not np.isfinite(p['offset']): raise ValueError('Invalid observed support plane')
        n/=norm; off=float(p['offset']/norm-p.get('clearance',0)); kr=float(p.get('sigma_extent',3))
        Q=Rotation.from_quat(newquat[:,[1,2,3,0]]).as_matrix(); std=np.sqrt(np.sum((np.einsum('i,nij->nj',n,Q)*scales)**2,1)); before=q@n+off; finite=before-kr*std
        if p.get('ground',False):
            if 'asset_anchor' in p:
                anchor=np.asarray(p['asset_anchor'],float)
                if anchor.shape!=(3,) or not np.isfinite(anchor).all(): raise ValueError('Invalid asset foot anchor')
                point=anchor@T[:3,:3].T+T[:3,3]; shift=-float(point@n+off)
            elif 'contact_quantile' in p: shift=-float(np.quantile(finite,p['contact_quantile']))
            else: raise ValueError('Grounding needs reviewed asset_anchor or explicit finite-support contact_quantile')
            if 'max_ground_shift' in p and abs(shift)>p['max_ground_shift']: raise ValueError(f'Grounding requires signed shift {shift:.8g} along the normalized support normal in world units, exceeding max_ground_shift {p["max_ground_shift"]:.8g}. Review the transform, support plane, and anchor or quantile before deciding whether the bound should change.')
            q+=shift*n; T[:3,3]+=shift*n
        lower=finite+shift; heights=before+shift
        contact={'plane_normal':n.tolist(),'plane_offset':off,'ground_shift':shift,'sigma_extent':kr,'finite_lower_quantiles':np.quantile(lower,[0,.001,.01,.05,.5]).tolist(),'center_height_quantiles':np.quantile(heights,[0,.001,.01,.5]).tolist(),'finite_penetration_fraction':float((lower<0).mean()),'center_penetration_fraction':float((heights<0).mean()),'note':'Finite covariance quantiles are geometric diagnostics, not observed contact or shadow correctness.'}
    for j,key in enumerate(['x','y','z']): av[key]=q[:,j]
    if bv is not None:
        unsupported=set(av.dtype.names)-set(bv.dtype.names)
        if unsupported: raise ValueError('Asset attributes absent from target schema: '+str(sorted(unsupported)))
        dest=np.zeros(len(av),dtype=bv.dtype)
        for key in bv.dtype.names:
            if key in av.dtype.names and not key.startswith('f_rest_'): dest[key]=av[key]
        if bd:
            oldrest=np.stack([av[key] for key in fields(av,'f_rest_')],1).reshape(len(av),3,K-1) if ad else np.zeros((len(av),3,0)); newrest=np.zeros((len(av),3,(bd+1)**2-1)); newrest[:,:,:K-1]=oldrest
            flat=newrest.reshape(len(av),-1)
            for j,key in enumerate(fields(dest,'f_rest_')): dest[key]=flat[:,j]
    else: dest=av
    model=root/'model'; output=model/'point_cloud/iteration_1/point_cloud.ply'; output.parent.mkdir(parents=True,exist_ok=True)
    # Target records are streamed verbatim after updating only the vertex-count header.
    with open(output,'wb') as f:
        for line in head: f.write(('element vertex %d\n'%(nb+len(dest))).encode() if line.startswith(b'element vertex ') else line)
        if bp:
            with open(bp,'rb') as b:
                b.seek(bo)
                while True:
                    block=b.read(8388608)
                    if not block: break
                    f.write(block)
        f.write(dest.tobytes())
    shutil.copy2(a['cameras'],model/'cameras.json')
    metadata_dir=(bp if bp else ap).parent.parent.parent
    exp=metadata_dir/'exposure.json'
    if exp.exists(): shutil.copy2(exp,model/'exposure.json')
    (model/'cfg_args').write_text("Namespace(sh_degree=%d, white_background=False, train_test_exp=False, data_device='cuda', source_path='', model_path=%r, images='images', resolution=-1, eval=False)"%(bd,str(model)))
    op,ov,oh,oo=load(output); base_exact=True
    if bv is not None:
        for st in range(0,nb,100000):
            if bv[st:st+100000].tobytes()!=ov[st:min(nb,st+100000)].tobytes(): base_exact=False
    if not base_exact: raise RuntimeError('Target row byte preservation failed')
    unchanged=[key for key in original.dtype.names if key not in {'x','y','z','nx','ny','nz'} and not key.startswith(('scale_','rot_','f_rest_'))]
    attr_exact=all(av[key].tobytes()==original[key].tobytes() for key in unchanged)
    if not attr_exact: raise RuntimeError('Nontransform asset attributes changed')
    np.savez_compressed(root/'row_mapping.npz',asset_source_indices=np.arange(rg[0],rg[1]),output_indices=np.arange(nb,nb+len(dest)),asset_source_sha256=np.array(ash),base_sha256=np.array(bsha or ''),world_transform=T)
    report={'asset_sha256':ash,'base_sha256':bsha,'output_sha256':sha(output),'base_rows':nb,'asset_rows':len(dest),'asset_row_range':rg,'output_asset_range':[nb,nb+len(dest)],'asset_sh_degree':ad,'output_sh_degree':bd,'world_transform':T.tolist(),'positive_scale':s,'target_rows_byte_exact':base_exact,'camera_bytes_exact':sha(a['cameras'])==sha(model/'cameras.json'),'nontransform_asset_attributes_exact':attr_exact,'sh_fit_max_basis_error':shres,'sh_independent_direction_max_basis_error':verifyres,'contact':contact,'limitations':['No shadows, shell completion, exposure harmonization or semantic collision checks.','SH rotation uses degree-wise floating-point basis refit; target payload is copied verbatim.','Observed-support grounding is only as reliable as the supplied plane and foot evidence.']}
    rp=root/'report.json'; rp.write_text(json.dumps(report,indent=2)); rendered=None
    if a.get('views'): rendered=ctx.call('render_gaussian',{'model':str(model),'cameras':a['cameras'],'views':a['views'],'resolution':a.get('resolution',731)})
    return {'model':str(model),'point_cloud':str(output),'report':str(rp),'mapping':str(root/'row_mapping.npz'),'preservation':{'target_rows_byte_exact':base_exact,'camera_bytes_exact':report['camera_bytes_exact'],'nontransform_asset_attributes_exact':attr_exact},'sh_rotation_max_error':verifyres,'output_asset_range':[nb,nb+len(dest)],'world_transform':T.tolist(),'contact':contact,'renders':rendered}
