"""Experimental two-stage reference-aware Gaussian appearance pipeline.

The reference must be an RGBA isolated object. This candidate consumes the
Gaussian and synthetic-camera artifacts of mesh distillation. It does not edit
the inputs and does not claim unseen geometry is reconstructed from one view.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--asset',required=True);p.add_argument('--reference',required=True)
p.add_argument('--distillation',required=True);p.add_argument('--out',required=True)
p.add_argument('--image-python',default=sys.executable);p.add_argument('--gaussian-python',required=True);p.add_argument('--gaussian-repo',required=True)
p.add_argument('--starts',type=int,default=4);p.add_argument('--steps',type=int,default=350);p.add_argument('--size',type=int,default=512)
a=p.parse_args(); scripts=Path(__file__).resolve().parent; out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);os.environ['GAUSSIAN_SPLATTING_REPO']=a.gaussian_repo
def run(python,script,args):
    cmd=[python,str(scripts/script),*map(str,args)]
    print('Running',script,flush=True);subprocess.run(cmd,check=True,env=os.environ.copy())
coarse=out/'coarse';pose=out/'pose';global_fit=out/'global';refined=out/'refined';d=Path(a.distillation).resolve()
run(a.image_python,'coarse_align.py',['--reference',a.reference,'--teachers',d/'teachers','--out',coarse])
run(a.gaussian_python,'align_reference.py',['--asset',a.asset,'--reference',a.reference,'--distillation',d,'--coarse',coarse/'alignment.json','--out',pose,'--starts',a.starts])
common=['--reference',a.reference,'--distillation',d,'--pose',pose/'pose_candidates.json','--steps',a.steps,'--size',a.size]
run(a.gaussian_python,'fit_reference.py',['--asset',a.asset,*common,'--mode','global','--out',global_fit])
run(a.gaussian_python,'fit_reference.py',['--asset',global_fit/'asset',*common,'--mode','smooth','--guard-weight','5','--smooth-weight','1.5','--align-flow','--out',refined])
result={'asset':str(refined/'asset'),'comparison':str(refined),'pose':str(pose/'pose_candidates.json'),
        'note':'Experimental. Inspection of input-view alignment and other views is required; unseen material is not supervised.'}
(out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
