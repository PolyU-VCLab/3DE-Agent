"""Optimize a reference-camera hypothesis against a single RGBA input.

The source model is read-only. This is experimental pose registration, not a
claim that hidden surfaces or lighting can be inferred from one image.
"""
import argparse,json,math,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw
from plyfile import PlyData
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser();p.add_argument('--asset',required=True);p.add_argument('--reference',required=True)
p.add_argument('--distillation',required=True);p.add_argument('--coarse',required=True);p.add_argument('--out',required=True)
p.add_argument('--starts',type=int,default=4);p.add_argument('--steps',type=int,default=240);p.add_argument('--size',type=int,default=256)
a=p.parse_args();root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
repo=os.environ.get('GAUSSIAN_SPLATTING_REPO');
if not repo:raise ValueError('GAUSSIAN_SPLATTING_REPO must point to the Gaussian renderer repository')
sys.path.insert(0,repo)
from gaussian_renderer import render
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix
from utils.general_utils import build_rotation
torch.set_num_threads(2);device='cuda';C0=.28209479177387814
def tensor(x):return torch.as_tensor(np.asarray(x).copy(),dtype=torch.float32,device=device)
ref=Image.open(a.reference).convert('RGBA'); alpha=ref.getchannel('A');bbox=alpha.point(lambda x:255 if x>25 else 0).getbbox()
if bbox is None:raise ValueError('Reference has no alpha foreground; provide an RGBA cutout')
patch=ref.crop(bbox);scale=(a.size*.72)/max(patch.size);patch=patch.resize((round(patch.width*scale),round(patch.height*scale)),Image.Resampling.LANCZOS)
canvas=Image.new('RGBA',(a.size,a.size),(0,0,0,0));canvas.alpha_composite(patch,((a.size-patch.width)//2,(a.size-patch.height)//2))
im=np.asarray(canvas).astype('float32')/255;target_a=tensor(im[:,:,3])[None];target_rgb=tensor(im[:,:,:3].transpose(2,0,1))*target_a
Image.fromarray(np.uint8(np.clip(im[:,:,:3]*im[:,:,3,None]+1-im[:,:,3,None],0,1)*255)).save(root/'target.png')
v=PlyData.read(str(Path(a.asset)/'point_cloud/iteration_1/point_cloud.ply'))['vertex'].data
z=np.load(Path(a.distillation)/'initial.npz');center=np.asarray(z['center']);extent=float(z['extent'])
xyz=tensor((np.stack([v[k] for k in 'xyz'],1)-center)/extent)
rgb0=tensor(np.stack([v[f'f_dc_{j}'] for j in range(3)],1))*C0+.5
op=tensor(1/(1+np.exp(-v['opacity'])))[:,None]
sc=tensor(np.exp(np.stack([v[f'scale_{j}'] for j in range(3)],1))/extent)
rot=tensor(np.stack([v[f'rot_{j}'] for j in range(4)],1));rot=F.normalize(rot,dim=1)
defs={c['img_name']:c for c in json.load(open(Path(a.distillation)/'synthetic_normalized.json'))};best=json.load(open(a.coarse))['candidates'][:a.starts]
pipe=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False,antialiasing=False);background=torch.zeros(3,device=device);ones=torch.ones_like(xyz)
def quatmul(q,r):
    qv=q[1:];rv=r[:,1:];return torch.cat([q[0]*r[:,:1]-(rv*qv).sum(1,keepdim=True),q[0]*rv+r[:,:1]*qv+torch.cross(qv.expand_as(rv),rv,dim=1)],1)
def metric(image,opacity):
    loss=0
    for s,weight in [(64,.6),(128,.4),(a.size,.3)]:
        aa=F.interpolate(opacity[None],size=(s,s),mode='area')[0];ta=F.interpolate(target_a[None],size=(s,s),mode='area')[0]
        ri=F.interpolate(image[None],size=(s,s),mode='area')[0];tr=F.interpolate(target_rgb[None],size=(s,s),mode='area')[0]
        shape=(aa-ta).square().mean(); inter=(aa*ta).detach();color=((ri-tr).square()*inter).sum()/(inter.sum()*3+1e-5)
        loss=loss+weight*(shape*3+.5*color)
    return loss
records=[]
for cand in best:
    c=defs[cand['id']];eye=np.array(c['position']);R=np.array(c['rotation']);W=np.eye(4);W[:3,:3]=R.T;W[:3,3]=-R.T@eye
    fov=2*math.atan(c['width']/(2*c['fx']));vm=tensor(W).T.contiguous();pm=getProjectionMatrix(.01,100.,fov,fov).T.to(device);cam=MiniCam(a.size,a.size,fov,fov,.01,100.,vm,vm@pm)
    quat=torch.nn.Parameter(tensor([1.,0.,0.,0.]));trans=torch.nn.Parameter(torch.zeros(3,device=device));opt=torch.optim.Adam([quat,trans],lr=.006)
    best_loss=float('inf');best_state=None;history=[]
    for step in range(a.steps):
        q=F.normalize(quat,dim=0);mat=build_rotation(q[None])[0];
        pc=SimpleNamespace(get_xyz=xyz@mat.T+trans,get_rotation=quatmul(q,rot),get_scaling=sc,get_opacity=op,get_features=((rgb0-.5)/C0)[:,None],active_sh_degree=0)
        out=render(cam,pc,pipe,background)['render'];alpha_r=render(cam,pc,pipe,background,override_color=ones)['render'][:1]
        loss=metric(out,alpha_r)+.005*trans.square().sum();opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            trans.clamp_(-.6,.6)
            score=float(loss)
            if math.isfinite(score) and score<best_loss:best_loss=score;best_state=(quat.detach().clone(),trans.detach().clone(),step)
        if step%60==0:history.append([step,score])
    quat.data.copy_(best_state[0]);trans.data.copy_(best_state[1]);q=F.normalize(quat,dim=0);mat=build_rotation(q[None])[0]
    pc=SimpleNamespace(get_xyz=xyz@mat.T+trans,get_rotation=quatmul(q,rot),get_scaling=sc,get_opacity=op,get_features=((rgb0-.5)/C0)[:,None],active_sh_degree=0)
    with torch.no_grad():
        img=render(cam,pc,pipe,background)['render'];aa=render(cam,pc,pipe,background,override_color=ones)['render'][:1]
    render_rgb=(img+1-aa).clamp(0,1).cpu().permute(1,2,0).numpy();Image.fromarray(np.uint8(render_rgb*255)).save(root/f"aligned_{cand['id']}.png")
    G=mat.detach().cpu().numpy();t=trans.detach().cpu().numpy();neweye=G.T@(eye-t);newrot=G.T@R
    rec={'id':cand['id'],'loss':best_loss,'best_step':int(best_state[2]),'quat':q.detach().cpu().numpy().tolist(),'translation':t.tolist(),
         'normalized_eye':neweye.tolist(),'asset_eye':(neweye*extent+center).tolist(),'rotation':newrot.tolist(),
         'fov':fov,'fx':float((a.size/2)/math.tan(fov/2)),'fy':float((a.size/2)/math.tan(fov/2)),
         'size':a.size,'history':history,'preview':str(root/f"aligned_{cand['id']}.png")}
    records.append(rec);print(json.dumps({'id':rec['id'],'loss':best_loss,'step':rec['best_step']}),flush=True)
records.sort(key=lambda r:r['loss']);(root/'pose_candidates.json').write_text(json.dumps({'reference':a.reference,'reference_bbox':bbox,'reference_canvas_size':a.size,'foreground_fraction':.72,'candidates':records},indent=2))
sheet=Image.new('RGB',(a.size*2,a.size*len(records)),'white');target=Image.open(root/'target.png')
for i,r in enumerate(records):
    sheet.paste(target,(0,i*a.size));sheet.paste(Image.open(r['preview']),(a.size,i*a.size));ImageDraw.Draw(sheet).text((a.size+3,i*a.size+3),f"{r['id']} {r['loss']:.4f}",fill='black')
sheet.save(root/'pose_comparison.png')
