import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

def run(arguments,ctx):
    a=dict(arguments); views=list(a['views']); regions=a['regions']
    if not views or len(set(views))!=len(views): raise ValueError('Nonempty unique registered view list required')
    cameras=json.loads(Path(a['cameras']).read_text()); lookup={c['img_name']:c for c in cameras}
    if len(lookup)!=len(cameras) or any(v not in lookup for v in views): raise ValueError('Duplicate/unregistered camera names')
    if not regions: raise ValueError('At least one runtime region required')
    for label,spec in regions.items():
        if not spec.get('prompts') and any(v not in spec.get('existing_masks',{}) for v in views): raise ValueError('Missing masks require runtime region prompts: '+label)
    root=ctx.path('registered_region_masks'); root.mkdir(parents=True,exist_ok=True)
    rr=ctx.call('render_gaussian',{'model':a['model'],'cameras':a['cameras'],'views':views,'resolution':a.get('resolution',600)})
    # Independent view/prompt inferences; preserve result ordering below.
    pending=[]
    for vi,view in enumerate(views):
        rgb=Path(rr['rgb'])/(Path(view).stem+'.png')
        for ri,(label,spec) in enumerate(regions.items()):
            if view not in spec.get('existing_masks',{}):
                for pi,prompt in enumerate(spec.get('prompts',[])):
                    pending.append(((vi,ri,pi),str(rgb),prompt))
    with ThreadPoolExecutor(max_workers=min(8,max(1,len(pending)))) as pool:
        futures={key:pool.submit(ctx.call,'segment_image',{'image':rgb,'prompt':prompt}) for key,rgb,prompt in pending}
        segmentations={key:future.result() for key,future in futures.items()}
    masks={label:{} for label in regions}; overlays={label:{} for label in regions}; refs={}; records=[]; issues=[]; images=[]
    for vi,view in enumerate(views):
        rgb=Path(rr['rgb'])/(Path(view).stem+'.png'); depth=Path(rr['depth'])/(Path(view).stem+'.npy')
        im=Image.open(rgb).convert('RGB'); wh=im.size
        refs[view]={'rgb':str(rgb),'depth':str(depth)}
        for ri,(label,spec) in enumerate(regions.items()):
            record={'region':label,'view':view,'source_masks':[],'segmentation':[],'used_existing':view in spec.get('existing_masks',{})}; paths=[]; valid=True
            if record['used_existing']:
                value=spec['existing_masks'][view]; paths=value if isinstance(value,list) else [value]
            else:
                for pi,prompt in enumerate(spec.get('prompts',[])):
                    seg=segmentations[(vi,ri,pi)]
                    instances=seg.get('instances',[]); record['segmentation'].append({'prompt':prompt,'instances':instances,'count':seg.get('count',len(instances))})
                    if seg.get('count',len(instances))!=1 or len(instances)!=1:
                        valid=False; issues.append({'region':label,'view':view,'prompt':prompt,'reason':('Segmentation tool failed: '+str(seg.get('error')) if seg.get('status')=='failed' else 'Ambiguous or empty detection; provide reviewed registered mask(s)')})
                        for instance in instances:
                            if instance.get('overlay'): images.append(instance['overlay'])
                    else: paths.append(instances[0]['mask'])
            if not valid or not paths:
                records.append(record); continue
            union=np.zeros((wh[1],wh[0]),bool)
            for path in paths:
                mask=Image.open(path).convert('L')
                if abs(mask.width/mask.height-wh[0]/wh[1])>.015: raise ValueError('Mask camera aspect mismatch for '+view)
                union |= np.asarray(mask.resize(wh,Image.Resampling.NEAREST))>127
            record['source_masks']=[str(p) for p in paths]; record['mask_pixels']=int(union.sum())
            if not union.any():
                issues.append({'region':label,'view':view,'reason':'Empty union mask is not evidence of absence'}); records.append(record); continue
            out=root/('%03d_%03d_mask.png'%(vi,ri)); Image.fromarray(np.uint8(union)*255).save(out)
            pixels=np.asarray(im,float).copy(); pixels[union]=.5*pixels[union]+.5*np.array([255,64,32]); review=Image.fromarray(np.uint8(pixels)); draw=ImageDraw.Draw(review); draw.text((4,4),label+' | '+view,fill='white',stroke_width=1,stroke_fill='black')
            overlay=root/('%03d_%03d_overlay.png'%(vi,ri)); review.save(overlay)
            masks[label][view]=str(out); overlays[label][view]=str(overlay); images.append(str(overlay)); record['mask']=str(out); records.append(record)
    complete=all(len(masks[label])==len(views) for label in regions)
    report={'model':a['model'],'cameras':a['cameras'],'views':views,'view_count':len(views),'complete':complete,'records':records,'issues':issues,'review_required':True,'registration_caveat':'Caller-provided masks must be registered to this source model and camera, not just share dimensions.'}
    p=root/'report.json'; p.write_text(json.dumps(report,indent=2,allow_nan=False))
    return {'masks':masks,'overlays':overlays,'reference_renders':refs,'renders':rr,'view_count':len(views),'complete':complete,'issues':issues,'review_required':True,'images':images,'report':str(p)}
