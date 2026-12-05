import json, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial import ConvexHull

def plypath(model):
    p=Path(model)
    if p.is_file(): return p
    ps=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
    if not ps: raise ValueError('No Gaussian PLY')
    return max(ps,key=lambda p:int(p.parent.name.split('_')[-1]))
def ids(value,n):
    a=np.load(value,allow_pickle=False) if isinstance(value,str) else np.asarray(value)
    if isinstance(a,np.lib.npyio.NpzFile):
        if 'indices' not in a: raise ValueError('Index NPZ requires indices key')
        a=a['indices']
    if a.dtype==bool:
        if a.shape!=(n,): raise ValueError('Boolean row count mismatch')
        a=np.flatnonzero(a)
    if a.ndim!=1 or (len(a) and (not np.issubdtype(a.dtype,np.integer) or a.min()<0 or a.max()>=n)): raise ValueError('Invalid row indices')
    return np.unique(a.astype(np.int64))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8388608),b''): h.update(b)
    return h.hexdigest()
def run(a,ctx):
    root=Path(ctx.path('registered_frame')); root.mkdir(parents=True,exist_ok=True)
    pp=plypath(a['model']); v=PlyData.read(str(pp))['vertex'].data
    p=np.stack([v[k] for k in ['x','y','z']],1).astype(float)
    scales=np.exp(np.stack([v['scale_'+str(j)] for j in range(3)],1).astype(float)).max(1)
    if not np.isfinite(p).all() or not np.isfinite(scales).all(): raise ValueError('Nonfinite records')
    selected=np.ones(len(v),bool); mapped=None; missing=[]
    if 'anchor_indices' in a:
        if a.get('source_model'):
            if not a.get('retained_provenance'): raise ValueError('Source indices require retained provenance')
            sv=PlyData.read(str(plypath(a['source_model'])))['vertex'].data
            ix=ids(a['anchor_indices'],len(sv)); z=np.load(a['retained_provenance'],allow_pickle=False)
            key='retained_source_indices'
            if key not in z: raise ValueError('Provenance needs retained_source_indices')
            m=z[key].astype(np.int64)
            if len(m)>len(v) or len(np.unique(m))!=len(m) or (len(m) and (m.min()<0 or m.max()>=len(sv))): raise ValueError('Invalid retained provenance')
            if v.dtype!=sv.dtype: raise ValueError('Row layouts differ')
            for start in range(0,len(m),50000):
                if v[start:start+50000].tobytes()!=sv[m[start:start+50000]].tobytes(): raise ValueError('Provenance not exact for current retained prefix; chain provenance explicitly')
            inverse=np.full(len(sv),-1,np.int64); inverse[m]=np.arange(len(m)); mapped=inverse[ix]; missing=ix[mapped<0].tolist(); ix=mapped[mapped>=0]
            np.save(root/'source_to_current.npy',inverse)
        else: ix=ids(a['anchor_indices'],len(v))
        selected[:]=False; selected[ix]=True
    masks=a.get('anchor_masks',{}); cameras=json.load(open(a['cameras'])); lookup={c['img_name']:c for c in cameras}
    if not masks and 'anchor_indices' not in a: raise ValueError('Bounded observed anchor masks or indices required')
    if masks:
        minimum=a.get('minimum_views',2)
        if len(masks)<minimum: raise ValueError('Insufficient anchor views')
        votes=np.zeros(len(v),np.int16)
        for name,path in masks.items():
            c=lookup[name]; R=np.asarray(c['rotation'],float)
            if not np.allclose(R.T@R,np.eye(3),atol=1e-4): raise ValueError('Invalid C2W rotation')
            m=np.asarray(Image.open(path).convert('L'))>127; H,W=m.shape
            if abs(W/H-c['width']/c['height'])>.005: raise ValueError('Unregistered mask aspect')
            ix=np.flatnonzero(selected&(scales<=a['max_anchor_scale'])); q=(p[ix]-c['position'])@R; uv=q[:,:2]/np.maximum(q[:,2,None],1e-12)
            uv=(uv*np.array([c['fx'],c['fy']])+[c.get('cx',c['width']/2),c.get('cy',c['height']/2)])*[W/c['width'],H/c['height']]
            ij=np.rint(np.clip(uv,-1e9,1e9)).astype(int); valid=(q[:,2]>0)&(ij[:,0]>=0)&(ij[:,0]<W)&(ij[:,1]>=0)&(ij[:,1]<H); jj=np.flatnonzero(valid); hit=m[ij[jj,1],ij[jj,0]]
            if name in a.get('anchor_depths',{}):
                if 'depth_tolerance' not in a: raise ValueError('Depth tolerance required')
                d=np.load(a['anchor_depths'][name],allow_pickle=False).squeeze()
                if d.shape!=m.shape: raise ValueError('Depth and mask must be exactly registered')
                ds=d[ij[jj,1],ij[jj,0]]; hit &= np.isfinite(ds)&(ds>0)&(abs(q[jj,2]-ds)<=a['depth_tolerance'])
            votes[ix[jj[hit]]]+=1
        selected &= votes>=minimum
    selected &= scales<=a['max_anchor_scale']; ii=np.flatnonzero(selected)
    if len(ii)<30: raise ValueError('Fewer than 30 compact observed anchors')
    pts=p[ii]; rng=np.random.default_rng(0)
    if len(pts)>30000: pts=pts[rng.choice(len(pts),30000,False)]
    hint=np.asarray(a['normal_hint'],float); length=np.linalg.norm(hint)
    if not np.isfinite(length) or length<1e-10: raise ValueError('Invalid normal hint')
    hint/=length; tol=a['plane_tolerance']; best=np.zeros(len(pts),bool)
    for _ in range(512):
        s=pts[rng.choice(len(pts),3,False)]; n=np.cross(s[1]-s[0],s[2]-s[0]); norm=np.linalg.norm(n)
        if norm<1e-10: continue
        n/=norm
        if abs(n@hint)<.8: continue
        hit=abs(pts@n-s[0]@n)<=tol
        if hit.sum()>best.sum(): best=hit
    if best.sum()<30: raise ValueError('No plane consensus')
    good=pts[best]; center=good.mean(0); _,sing,vh=np.linalg.svd(good-center,full_matrices=False); n=vh[-1]
    if sing[1]<tol: raise ValueError('Degenerate/collinear plane anchors')
    if n@hint<0: n=-n
    d=float(n@center); residual=abs(pts@n-d); consensus=float((residual<=tol).mean())
    if consensus<a.get('minimum_consensus',.65): raise ValueError('Weak plane consensus: '+str(consensus))
    ii=ii[abs(p[ii]@n-d)<=tol]; np.save(root/'anchor_indices.npy',ii)
    u=np.eye(3)[np.argmin(abs(n))]; u-=n*(u@n); u/=np.linalg.norm(u); B=np.stack([u,np.cross(n,u)],1)
    lifted=[]
    for f in a.get('footprints',[]):
        c=lookup[f['view']]
        if ('mask' in f)==('pixels' in f): raise ValueError('Each footprint needs exactly mask or pixels')
        if 'mask' in f:
            m=np.asarray(Image.open(f['mask']).convert('L'))>127; y,x=np.where(m)
            if len(x)<3: raise ValueError('Empty footprint')
            pix=np.stack([x,y],1); pix=pix[ConvexHull(pix).vertices]; W,H=m.shape[1],m.shape[0]
        else:
            pix=np.asarray(f['pixels'],float); W,H=f.get('image_size',[c['width'],c['height']])
        if not np.isfinite(pix).all() or abs(W/H-c['width']/c['height'])>.005: raise ValueError('Unregistered footprint')
        pix=pix*[c['width']/W,c['height']/H]; rays=np.c_[(pix[:,0]-c.get('cx',c['width']/2))/c['fx'],(pix[:,1]-c.get('cy',c['height']/2))/c['fy'],np.ones(len(pix))]@np.asarray(c['rotation']).T
        denom=rays@n; numerator=d-n@np.asarray(c['position']); t=numerator/np.where(abs(denom)>1e-8,denom,np.nan)
        if not np.isfinite(t).all() or (t<=0).any(): raise ValueError('Grazing or behind-camera plane intersections')
        poly=np.asarray(c['position'])+rays*t[:,None]; poly=poly[ConvexHull((poly-center)@B).vertices]
        lifted.append({'view':f['view'],'world_polygon':poly.tolist(),'convex_envelope_only':'mask' in f})
    report={'plane_convention':'dot(normal,x)=offset; camera rotation is C2W','normal':n.tolist(),'offset':d,'origin':center.tolist(),'basis':B.tolist(),'anchor_indices':str(root/'anchor_indices.npy'),'anchors':len(ii),'consensus':consensus,'median_residual':float(np.median(residual)),'footprints':lifted,'current_ply_sha256':sha(pp),'source_indices_absent':missing,'source_to_current':str(root/'source_to_current.npy') if mapped is not None else None,'warning':'Mask convex envelopes bound centers only; supply native-view allowed/protected masks before editing. Without registered depths anchor visibility is not certified.'}
    path=root/'frame.json'; path.write_text(json.dumps(report,indent=2)); return dict(report,frame=str(path))