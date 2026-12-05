"""Experimental composable tool; not installed in the active library."""
import json
import os
from pathlib import Path
import subprocess
import sys

def run(arguments,ctx):
    """Distill a mesh and refine its asset using one isolated RGBA reference."""
    a=dict(arguments);reference=a.pop('reference_image')
    size=a.pop('appearance_resolution',512);steps=a.pop('appearance_steps',350)
    if a.get('base_model') or a.get('world_transform'):
        raise ValueError('Reference refinement currently produces an unplaced asset; compose or transform it afterwards.')
    result=ctx.call('distill_mesh_to_gaussian',a)
    if result.get('status')!='success':raise RuntimeError('Mesh distillation failed: '+str(result.get('error','unknown error')))
    return refine_distillation(result,reference,ctx,size,steps,a.get('gpu'))

def refine_distillation(result,reference,ctx,size=512,steps=350,gpu=None):
    """Refine a completed distillation result within the caller's output."""
    source=Path(result['asset_model']);distillation=Path(result['teachers']).parent
    output=ctx.path('reference_appearance');output.mkdir(parents=True,exist_ok=True)
    candidate=Path(__file__).resolve().parent/'candidate.py'
    argv=[sys.executable,str(candidate),'--image-python',sys.executable,'--gaussian-python',ctx.resources['gaussian_python'],
          '--gaussian-repo',ctx.resources['gaussian_repo'],'--asset',str(source),'--reference',str(reference),
          '--distillation',str(distillation),'--out',str(output),'--size',str(size),'--steps',str(steps)]
    log=output/'pipeline.log'
    env=os.environ.copy()
    if gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(gpu)
    with log.open('w') as f:
        proc=subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=7200)
    if proc.returncode:raise RuntimeError('Reference appearance optimization failed; see '+str(log)+'\n'+log.read_text()[-4000:])
    rec=json.loads((output/'result.json').read_text());asset=Path(rec['asset']);images=Path(rec['comparison'])
    view_pairs=sorted(images.glob('view_*_before.png'))
    view_previews=[]
    if view_pairs:
        first=view_pairs[-1];view_previews=[str(first),str(first.with_name(first.name.replace('_before','_after')))]
    return {'asset_model':str(asset),'point_cloud':str(asset/'point_cloud/iteration_1/point_cloud.ply'),
            'source_asset':str(source),'reference':str(reference),'reference_pose':rec['pose'],
            'previews':[str(images/name) for name in ('reference.png','anchor_before.png','anchor_after.png')]+view_previews,
            'report':str(images/'report.json'),'log':str(log),
            'limitations':'Single-view supervision does not reveal hidden surfaces; inspect alignment and other views.'}
