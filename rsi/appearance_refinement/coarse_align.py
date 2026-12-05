"""Rank synthetic mesh views against an RGBA object reference; no ground-truth pose assumed."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import minimize

ap=argparse.ArgumentParser();ap.add_argument('--reference',required=True);ap.add_argument('--teachers',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
out=Path(args.out);out.mkdir(parents=True,exist_ok=True);size=192
rgba=np.asarray(Image.open(args.reference).convert('RGBA')).astype(np.float32)/255
def normalize(rgb,alpha):
    m=alpha>.1; yy,xx=np.where(m)
    if len(xx)<10:raise ValueError('Insufficient visible reference or rendered foreground')
    x0,x1,y0,y1=xx.min(),xx.max()+1,yy.min(),yy.max()+1
    extent=max(x1-x0,y1-y0); factor=(size*.72)/extent
    nh,nw=max(1,int(round((y1-y0)*factor))),max(1,int(round((x1-x0)*factor)))
    a=cv2.resize(alpha[y0:y1,x0:x1],(nw,nh),interpolation=cv2.INTER_AREA)
    c=cv2.resize(rgb[y0:y1,x0:x1],(nw,nh),interpolation=cv2.INTER_AREA)
    canvas=np.zeros((size,size,3),np.float32);mask=np.zeros((size,size),np.float32);top=(size-nh)//2;left=(size-nw)//2
    canvas[top:top+nh,left:left+nw]=c; mask[top:top+nh,left:left+nw]=a
    return canvas,mask,{'bbox':[int(x0),int(y0),int(x1),int(y1)],'scale':float(factor),'left':int(left),'top':int(top)}
ref,refa,refmap=normalize(rgba[:,:,:3]*rgba[:,:,3,None],rgba[:,:,3]); Image.fromarray(np.uint8(np.clip(ref+1-refa[:,:,None],0,1)*255)).save(out/'reference_normalized.png')
candidates=[]
for path in sorted(Path(args.teachers).glob('*.npz')):
    z=np.load(path);rgb,alpha,mapping=normalize(z['rgb'],z['alpha'][:,:,0]); ref_fg=refa>.5
    def warp(p):
        dx,dy,angle,logscale=p
        mat=cv2.getRotationMatrix2D((size/2,size/2),angle,float(np.exp(logscale)));mat[:,2]+=[dx,dy]
        return cv2.warpAffine(rgb,mat,(size,size)),cv2.warpAffine(alpha,mat,(size,size)),mat
    def objective(p):
        r,a,_=warp(p); fg=(a>.45)|ref_fg; weight=(a*refa); overlap=max(float(weight.sum()),1.)
        shape=np.mean((a-refa)**2); color=((r-ref)**2*weight[:,:,None]).sum()/(overlap*3)
        return float(1.5*shape+color+.00002*(p[0]**2+p[1]**2)+.001*p[3]**2)
    opt=minimize(objective,[0,0,0,0],method='Powell',bounds=[(-20,20),(-20,20),(-24,24),(-.3,.3)],options={'maxiter':24,'xtol':.15,'ftol':1e-4})
    r,a,mat=warp(opt.x); candidates.append({'id':path.stem,'loss':float(opt.fun),'params':opt.x.tolist(),'teacher_map':mapping,'affine':mat.tolist(),'render':r,'alpha':a})
candidates.sort(key=lambda x:x['loss']);chosen=candidates[:6];sheet=Image.new('RGB',(size*2,size*len(chosen)),'white');dr=ImageDraw.Draw(sheet)
refimg=Image.fromarray(np.uint8(np.clip(ref+1-refa[:,:,None],0,1)*255))
for i,item in enumerate(chosen):
    sheet.paste(refimg,(0,size*i));arr=np.uint8(np.clip(item['render']+1-item['alpha'][:,:,None],0,1)*255);sheet.paste(Image.fromarray(arr),(size,size*i));dr.text((size+2,size*i+2),f"{item['id']} loss={item['loss']:.4f}",fill='black')
sheet.save(out/'ranked_alignment.png')
for x in candidates:x.pop('render');x.pop('alpha')
(out/'alignment.json').write_text(json.dumps({'reference':args.reference,'reference_map':refmap,'candidates':candidates},indent=2))
print('best',[(i['id'],round(i['loss'],5),[round(v,2) for v in i['params']]) for i in chosen],flush=True)
