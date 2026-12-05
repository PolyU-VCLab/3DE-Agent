"""Experimental reference-supervised Gaussian color fitting; geometry remains fixed."""
import argparse, json, math, os, shutil, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser()
for name in ('asset','reference','distillation','pose','out'): p.add_argument('--'+name,required=True)
p.add_argument('--steps',type=int,default=350);p.add_argument('--size',type=int,default=256)
p.add_argument('--regularization',type=float,default=.02)
p.add_argument('--mode',choices=['per_gaussian','global','smooth'],default='per_gaussian')
p.add_argument('--guard-weight',type=float,default=1.0);p.add_argument('--smooth-weight',type=float,default=.5)
p.add_argument('--align-flow',action='store_true')
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
repo=os.environ.get('GAUSSIAN_SPLATTING_REPO')
if not repo:raise ValueError('GAUSSIAN_SPLATTING_REPO must point to the Gaussian renderer repository')
sys.path.insert(0,repo)
from gaussian_renderer import render
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix
torch.set_num_threads(2);device='cuda';C0=.28209479177387814
def t(x):return torch.as_tensor(np.asarray(x).copy(),device=device,dtype=torch.float32)
v=PlyData.read(str(Path(a.asset)/'point_cloud/iteration_1/point_cloud.ply'))['vertex'].data.copy()
z=np.load(Path(a.distillation)/'initial.npz');center=z['center'];extent=float(z['extent'])
xyz=t((np.stack([v[k] for k in 'xyz'],1)-center)/extent)
color=t(np.stack([v[f'f_dc_{j}'] for j in range(3)],1)*C0+.5)
opacity=t(1/(1+np.exp(-v['opacity'])))[:,None]
sc=t(np.exp(np.stack([v[f'scale_{j}'] for j in range(3)],1))/extent)
rotation=F.normalize(t(np.stack([v[f'rot_{j}'] for j in range(4)],1)),dim=1)
ref=Image.open(a.reference).convert('RGBA'); alpha=ref.getchannel('A');bbox=alpha.point(lambda x:255 if x>25 else 0).getbbox()
if not bbox:raise ValueError('Reference requires an alpha mask')
patch=ref.crop(bbox);s=a.size*.72/max(patch.size);patch=patch.resize((round(patch.width*s),round(patch.height*s)),Image.Resampling.LANCZOS)
canvas=Image.new('RGBA',(a.size,a.size));canvas.alpha_composite(patch,((a.size-patch.width)//2,(a.size-patch.height)//2))
target=np.asarray(canvas).astype('float32')/255;rgb=t(target[:,:,:3].transpose(2,0,1));mask=t(target[:,:,3])[None]
mask=1-F.max_pool2d((1-mask)[None],kernel_size=9,stride=1,padding=4)[0]
rec=json.load(open(a.pose))['candidates'][0]
def camera(eye,R,fov):
    W=np.eye(4);W[:3,:3]=np.asarray(R).T;W[:3,3]=-np.asarray(R).T@np.asarray(eye)
    vm=t(W).T.contiguous();pm=getProjectionMatrix(.01,100.,fov,fov).T.to(device)
    return MiniCam(a.size,a.size,fov,fov,.01,100.,vm,vm@pm)
cam=camera(rec['normalized_eye'],rec['rotation'],rec['fov'])
pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False);bg=torch.ones(3,device=device)
def draw(cam,col):
    pc=SimpleNamespace(get_xyz=xyz,get_rotation=rotation,get_scaling=sc,get_opacity=opacity,get_features=((col-.5)/C0)[:,None],active_sh_degree=0)
    return render(cam,pc,pipe,bg)['render']
def save(img,path):Image.fromarray((img.clamp(0,1).detach().cpu().permute(1,2,0).numpy()*255).astype('uint8')).save(path)
with torch.no_grad():before=draw(cam,color);save(before,out/'anchor_before.png')
Image.fromarray(np.uint8(np.clip(target[:,:,:3]*target[:,:,3,None]+1-target[:,:,3,None],0,1)*255)).save(out/'reference.png')
if a.align_flow:
    import cv2
    src=(before.detach().cpu().permute(1,2,0).numpy()*255).clip(0,255).astype('uint8')
    dst=np.uint8(np.clip(target[:,:,:3]*target[:,:,3,None]+1-target[:,:,3,None],0,1)*255)
    src=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY);dst=cv2.cvtColor(dst,cv2.COLOR_RGB2GRAY)
    flow=cv2.calcOpticalFlowFarneback(src,dst,None,.5,4,31,5,7,1.5,0)
    xx,yy=np.meshgrid(np.arange(a.size,dtype='float32'),np.arange(a.size,dtype='float32'))
    mapped=cv2.remap(target,xx+flow[:,:,0],yy+flow[:,:,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    rgb=t(mapped[:,:,:3].transpose(2,0,1));mask=t(mapped[:,:,3])[None]
    mask=1-F.max_pool2d((1-mask)[None],kernel_size=9,stride=1,padding=4)[0]
    Image.fromarray(np.uint8(np.clip(mapped[:,:,:3]*mapped[:,:,3,None]+1-mapped[:,:,3,None],0,1)*255)).save(out/'flow_warped_reference.png')
delta=torch.nn.Parameter(torch.zeros((3,2),device=device) if a.mode=='global' else torch.zeros_like(color));optim=torch.optim.Adam([delta],lr=.015);history=[]
if a.mode=='smooth':
    ns=np.load(Path(a.distillation)/'material_neighbors.npz'); neighbors=torch.as_tensor(ns['indices'],device=device,dtype=torch.long); weights=t(ns['weights'])
    defs=json.load(open(Path(a.distillation)/'synthetic_normalized.json'))
    guards=[]
    with torch.no_grad():
        for i in range(0,len(defs),5):
            c=defs[i];fov=2*math.atan(c['width']/(2*c['fx']));gc=camera(c['position'],c['rotation'],fov);guards.append((gc,draw(gc,color).detach()))
def corrected():
    if a.mode!='global':return (color+.35*torch.tanh(delta)).clamp(0,1)
    return (color*(1+.5*torch.tanh(delta[:,0]))+.3*torch.tanh(delta[:,1])).clamp(0,1)
for step in range(a.steps):
    adjusted=corrected();image=draw(cam,adjusted)
    data=((image-rgb).square()*mask).sum()/(mask.sum()*3+1e-8)
    reg=(adjusted-color).square().mean();loss=data+a.regularization*reg
    if a.mode=='smooth':
        gc,base=guards[step%len(guards)];guard=(draw(gc,adjusted)-base).square().mean()
        subset=torch.randint(len(color),(20000,),device=device);d=adjusted-color
        smooth=((d[subset,None,:]-d[neighbors[subset]]).square().mean(dim=2)*weights[subset]).mean()
        loss=loss+a.guard_weight*guard+a.smooth_weight*smooth
    optim.zero_grad(set_to_none=True);loss.backward();optim.step()
    if step%50==0 or step==a.steps-1:
        history.append({'step':step,'loss':float(loss.detach()),'reference_mse':float(data.detach()),'color_delta':float(reg.detach())})
        print(json.dumps(history[-1]),flush=True)
with torch.no_grad():
    new=corrected();after=draw(cam,new);save(after,out/'anchor_after.png')
    for j in range(3):v[f'f_dc_{j}']=((new[:,j].cpu().numpy()-.5)/C0)
    dest=out/'asset/point_cloud/iteration_1';dest.mkdir(parents=True,exist_ok=True);PlyData([PlyElement.describe(v,'vertex')]).write(str(dest/'point_cloud.ply'))
    for filename in ('cameras.json','cfg_args'):
        source=Path(a.asset)/filename
        if source.is_file():shutil.copy2(source,out/'asset'/filename)
    cams=json.load(open(Path(a.distillation)/'synthetic_normalized.json'))
    for i in sorted(set(min(j,len(cams)-1) for j in (0,10,20,30))):
        c=cams[i];fov=2*math.atan(c['width']/(2*c['fx']));other=camera(c['position'],c['rotation'],fov)
        save(draw(other,color),out/f'view_{i:02d}_before.png');save(draw(other,new),out/f'view_{i:02d}_after.png')
(out/'report.json').write_text(json.dumps({'history':history,'reference':a.reference,'pose':rec,'caveat':'One input view cannot supervise hidden surfaces.'},indent=2))
