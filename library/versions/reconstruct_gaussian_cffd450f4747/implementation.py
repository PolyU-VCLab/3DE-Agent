import os, sys, json, math, hashlib, shutil, subprocess, importlib.util, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

TRAIN_WORKER = r'''
import sys, json, copy, random, numpy as np
from pathlib import Path
p = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, p['repo'])
import torch
from argparse import ArgumentParser
from arguments import ModelParams, OptimizationParams, PipelineParams
import scene
import scene.dataset_readers as dr
import train
root = Path(p['root']); train_names = set(p['train_views'])
orig_reader = dr.readColmapSceneInfo

def fixed_reader(path, images, depths, ev, exp):
    if depths or exp: raise ValueError('No depth/exposure or train/test mixing')
    info = orig_reader(path, images, '', False, False)
    selected = [c for c in info.train_cameras if c.image_name in train_names]
    if set(c.image_name for c in selected) != train_names:
        raise ValueError('Native reader changed registered names')
    # Held-out RGB never becomes a Camera/original_image in training or
    # training_report. SfM points and normalization are shared, disclosed.
    return info._replace(train_cameras=selected, test_cameras=[])
scene.sceneLoadTypeCallbacks['Colmap'] = fixed_reader
orig_list = scene.cameraList_from_camInfos

def capped_list(infos, resolution_scale, args, synthetic, test):
    cams = []
    for info in infos:
        a = copy.copy(args); cap = p['training_resolution']
        scale = min(1., cap/max(info.width, info.height)) if cap else 1.
        a.resolution = max(16, round(info.width*scale))
        # Retain native FOV/pose loader. Avoid -r's special 1/2/4/8 divisors.
        cams.extend(orig_list([info], resolution_scale, a, synthetic, test))
    return cams
scene.cameraList_from_camInfos = capped_list
parser = ArgumentParser()
lp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
a = parser.parse_args([])
a.source_path = str(root/'input'); a.model_path = str(root/'trained')
a.images = 'images'; a.resolution = 1; a.data_device = 'cpu'
a.eval = False; a.train_test_exp = False; a.iterations = p['iterations']
for key,value in p['optimization'].items(): setattr(a,key,value)
random.seed(p['seed']); np.random.seed(p['seed']); torch.manual_seed(p['seed']); torch.cuda.manual_seed_all(p['seed'])
torch.set_num_threads(1)
(root/'effective_training.json').write_text(json.dumps(dict(model=vars(lp.extract(a)), optimization=vars(op.extract(a)), pipeline=vars(pp.extract(a))),indent=2))
train.training(lp.extract(a), op.extract(a), pp.extract(a), [], p['save_iterations'], [], None, -1)
print('Fixed-camera native fresh training complete',flush=True)
'''

def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def checkpoint(model):
    p=Path(model)
    if p.is_file(): return p
    plies=list(p.glob('point_cloud/iteration_*/point_cloud.ply'))
    if not plies: raise ValueError('No checkpoint: '+str(p))
    return max(plies,key=lambda x:int(x.parent.name.rsplit('_',1)[-1]))

def row_count(path):
    with open(path,'rb') as f:
        if f.readline().strip()!=b'ply': raise ValueError('Not a PLY: '+str(path))
        for _ in range(1024):
            line=f.readline()
            if line.startswith(b'element vertex '): return int(line.split()[-1])
            if line.strip()==b'end_header': break
    raise ValueError('No PLY vertex count')

def names_list(value,allowed,label):
    if not isinstance(value,list) or any(not isinstance(v,str) for v in value): raise ValueError(label+' must be a filename list')
    if len(value)!=len(set(value)) or set(value)-allowed: raise ValueError(label+' has duplicates or unregistered names')
    return value

def calibration(scene_path,repo):
    spec=importlib.util.spec_from_file_location('_fixed_colmap_reader',str(Path(repo)/'scene/colmap_loader.py'))
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    s=scene_path/'sparse/0'
    if (s/'cameras.bin').is_file() and (s/'images.bin').is_file():
        intr,extr=mod.read_intrinsics_binary(str(s/'cameras.bin')),mod.read_extrinsics_binary(str(s/'images.bin'))
    else:
        intr,extr=mod.read_intrinsics_text(str(s/'cameras.txt')),mod.read_extrinsics_text(str(s/'images.txt'))
    if not extr: raise ValueError('No registered cameras')
    cams=[]
    for e in sorted(extr.values(),key=lambda x:x.name):
        n=e.name
        if Path(n).is_absolute() or '..' in Path(n).parts or Path(n).name!=n: raise ValueError('Registered names must be flat native-render filenames: '+n)
        c=intr[e.camera_id]; params=np.asarray(c.params,dtype=float)
        if c.model=='SIMPLE_PINHOLE': fx=fy=float(params[0]); cx,cy=params[1:3]
        elif c.model=='PINHOLE': fx,fy,cx,cy=params[:4]
        else: raise ValueError('Native trainer requires undistorted PINHOLE/SIMPLE_PINHOLE, not '+c.model)
        if not np.isfinite(params).all() or min(fx,fy,c.width,c.height)<=0: raise ValueError('Invalid intrinsic calibration')
        # Native FoV training ignores offsets. Fail closed; never recenter K.
        if abs(cx-c.width/2)>1e-5 or abs(cy-c.height/2)>1e-5: raise ValueError('Off-center principal point unsupported; cameras will not be changed')
        q=np.asarray(e.qvec,dtype=float); t=np.asarray(e.tvec,dtype=float)
        if not np.isfinite(q).all() or not np.isfinite(t).all() or abs(np.linalg.norm(q)-1)>1e-5: raise ValueError('Invalid pose: '+n)
        R=mod.qvec2rotmat(q)
        if not np.allclose(R.T@R,np.eye(3),atol=1e-5) or np.linalg.det(R)<0: raise ValueError('Invalid rotation')
        cams.append(dict(id=len(cams),img_name=n,width=int(c.width),height=int(c.height),fx=float(fx),fy=float(fy),cx=float(cx),cy=float(cy),position=(-R.T@t).tolist(),rotation=R.T.tolist()))
    if len({c['img_name'] for c in cams})!=len(cams) or len({Path(c['img_name']).stem for c in cams})!=len(cams): raise ValueError('Duplicate filenames/stems are ambiguous to native renderer')
    return cams

def compare_cameras(entries,registered,require_complete=True):
    if not isinstance(entries,list): raise ValueError('Cameras must be Gaussian cameras.json list (img_name, dimensions, C2W rotation/position and fx/fy)')
    mapping={c['img_name']:c for c in entries}; expected={c['img_name']:c for c in registered}
    if len(mapping)!=len(entries): raise ValueError('Duplicate camera names')
    if (require_complete and mapping.keys()!=expected.keys()) or set(mapping)-set(expected): raise ValueError('Camera filename set differs from COLMAP')
    for n,c in mapping.items():
        r=expected[n]
        for key in ('width','height'):
            if c[key]!=r[key]: raise ValueError('Camera dimension mismatch: '+n)
        for key in ('fx','fy','rotation','position'):
            if not np.allclose(c[key],r[key],atol=1e-6,rtol=1e-7): raise ValueError('Calibration/pose mismatch: '+n+' '+key)
        for key,fallback in [('cx',r['width']/2),('cy',r['height']/2)]:
            if abs(c.get(key,fallback)-r[key])>1e-6: raise ValueError('Principal point mismatch')
    return True

def luma(rgb): return rgb@np.array([0.2126,0.7152,0.0722],dtype=np.float64)
def lap(y): return y[1:-1,:-2]+y[1:-1,2:]+y[:-2,1:-1]+y[2:,1:-1]-4*y[1:-1,1:-1]
def metric(rgb,ref):
    d=rgb-ref; mse=float(np.mean(d*d)); lr,lg=lap(luma(rgb)),lap(luma(ref))
    re,ge=float(np.mean(lr*lr)),float(np.mean(lg*lg)); le=float(np.mean((lr-lg)**2))
    # Error against registered detail, not energy alone (noise is not detail).
    return dict(psnr_db=-10*math.log10(max(mse,1e-12)),rgb_mse=mse,rgb_mae=float(np.mean(abs(d))),laplacian_energy=re,reference_laplacian_energy=ge,detail_energy_ratio=re/max(ge,1e-12),laplacian_mse=le,normalized_detail_error=le/max(ge,1e-12))
def aggregate(metrics,views):
    return {k:float(np.mean([metrics[n][k] for n in views])) for k in next(iter(metrics.values()))} if views else None

def run(arguments,ctx):
    a=dict(arguments); root=ctx.path('fresh_reconstruction'); root.mkdir()
    images,scene_path=Path(a['images']).resolve(),Path(a['scene']).resolve()
    repo=ctx.resources['gaussian_repo']; cams=calibration(scene_path,repo); cammap={c['img_name']:c for c in cams}; allowed=set(cammap)
    def image_set(p): return {x.name for x in p.iterdir() if x.is_file() and x.suffix.lower() in ('.png','.jpg','.jpeg','.tif','.tiff','.bmp','.webp')}
    if image_set(images)!=allowed or image_set(scene_path/'images')!=allowed: raise ValueError('Complete image filename sets must exactly match registered COLMAP')
    source=a.get('source_model')
    if a.get('source_cameras') and not source: raise ValueError('source_cameras requires source_model')
    image_audit={}
    for c in cams:
        n=c['img_name']; ip,origpath=images/n,scene_path/'images'/n
        with Image.open(ip) as im,Image.open(origpath) as orig:
            if im.size!=(c['width'],c['height']) or orig.size!=im.size: raise ValueError('Registered image/calibration dimensions differ: '+n)
            if min(im.size)<16: raise ValueError('Native training/audit requires image dimensions >=16')
            if source and im.mode not in ('RGB','L'): raise ValueError('Original rehabilitation requires opaque RGB/L: '+n)
        ih,oh=sha(ip),sha(origpath)
        if source and ih!=oh: raise ValueError('Source rehabilitation trains only original registered bytes, not edited/mixed supervision: '+n)
        image_audit[n]=dict(input_sha256=ih,registered_sha256=oh,width=c['width'],height=c['height'])
    val=names_list(a.get('validation_views',[]),allowed,'validation_views')
    train_views=names_list(a.get('train_views',sorted(allowed-set(val))),allowed,'train_views')
    if not train_views or set(val)&set(train_views) or set(train_views)|set(val)!=allowed: raise ValueError('Train/validation must disjointly partition every registered filename with training nonempty')
    if source and not val: raise ValueError('Audited source rehabilitation requires explicit nonempty validation_views')
    idxs=sorted(set(np.linspace(0,len(train_views)-1,min(4,len(train_views)),dtype=int).tolist()))
    audit_train=names_list(a.get('audit_train_views',[train_views[i] for i in idxs]),set(train_views),'audit_train_views'); audit_views=audit_train+val
    iters=a.get('iterations',30000 if source else 7000)
    if isinstance(iters,bool) or not isinstance(iters,int) or iters<=0: raise ValueError('iterations must be positive')
    saves=sorted(set(a.get('save_iterations',[iters])+[iters]))
    if any(isinstance(i,bool) or not isinstance(i,int) or i<1 or i>iters for i in saves): raise ValueError('save_iterations must be within budget')
    train_res,eval_res=a.get('training_resolution',0),a.get('evaluation_resolution',0)
    if (train_res and train_res<16) or (eval_res and eval_res<16): raise ValueError('Resolution must be 0 or >=16')
    eval_res=eval_res or max(max(c['width'],c['height']) for c in cams)
    cam_path=root/'registered_cameras.json'; cam_path.write_text(json.dumps(cams))
    source_ckpt=source_hash=source_cam_path=None
    if source:
        source_ckpt=checkpoint(source); source_hash=sha(source_ckpt)
        if Path(source).is_file() and not a.get('source_cameras'): raise ValueError('A source PLY needs explicit source_cameras')
        source_cam_path=Path(a.get('source_cameras',str(Path(source)/'cameras.json')))
        compare_cameras(json.loads(source_cam_path.read_text()),cams); shutil.copyfile(source_cam_path,cam_path)
    cam_hash=sha(cam_path); s=scene_path/'sparse/0'
    files=['cameras.bin','images.bin','points3D.bin'] if (s/'cameras.bin').exists() else ['cameras.txt','images.txt','points3D.txt']
    if any(not (s/f).is_file() for f in files): raise ValueError('Complete native COLMAP sparse initialization required')
    sparse_hashes={f:sha(s/f) for f in files}
    stage=root/'input'; (stage/'sparse/0').mkdir(parents=True); (stage/'images').symlink_to(images,target_is_directory=True)
    for f in files: shutil.copyfile(s/f,stage/'sparse/0'/f)
    opt_keys=('densify_from_iter','densify_until_iter','densification_interval','densify_grad_threshold','opacity_reset_interval','position_lr_max_steps','lambda_dssim')
    optimization={k:a[k] for k in opt_keys if k in a}
    payload=dict(root=str(root),repo=str(repo),iterations=iters,train_views=train_views,training_resolution=train_res,seed=a.get('seed',0),save_iterations=saves,optimization=optimization)
    (root/'training_request.json').write_text(json.dumps(payload,indent=2)); worker=ctx.path('fixed_training_worker.py'); worker.write_text(TRAIN_WORKER)
    interpreter=ctx.resources['gaussian_python']
    if not Path(interpreter).is_file(): raise ValueError('Set python to the native Gaussian interpreter: '+interpreter)
    report=dict(mode='original_scene_rehabilitation' if source else 'fresh_registered_reconstruction',initialization='COLMAP sparse points, not supplied Gaussian',camera_optimization=False,train_views=train_views,validation_views=val,audit_train_views=audit_train,training_resolution=train_res,evaluation_resolution=eval_res,iterations=iters,save_iterations=saves,seed=payload['seed'],optimization_overrides=optimization,sparse_sha256=sparse_hashes,registered_images=image_audit,source_checkpoint=str(source_ckpt) if source else None,source_sha256=source_hash,cameras_sha256=cam_hash,limitations=['Validation is held out from RGB optimization, not from supplied COLMAP sparse geometry/colors and normalization.', 'Full-view RGB and Laplacian are proxies, not semantic preservation, absolute fidelity or hidden-surface guarantees.', 'Fresh reconstruction changes topology/row identities: redo instance selection, then exact subtraction.', 'No removal or support transport here. Original-scene rehabilitation must precede localized edits.', 'Centered undistorted pinhole cameras only; unsupported calibrations fail rather than being revised.'])
    report_path=root/'report.json'
    def save_report(): report_path.write_text(json.dumps(report,indent=2))
    report['status']='training'; save_report()
    def render_model(model): return ctx.call('render_gaussian',dict(model=str(model),cameras=str(cam_path),views=audit_views,resolution=eval_res)) if audit_views else None
    def model_view(ply,folder):
        p=folder/'point_cloud/iteration_1'; p.mkdir(parents=True); (p/'point_cloud.ply').symlink_to(ply.resolve()); shutil.copyfile(cam_path,folder/'cameras.json'); return folder
    source_adapter=model_view(source_ckpt,root/'source_comparison_model') if source else None
    before=render_model(source_adapter) if source else None
    log=root/'training.log'; start=time.monotonic()
    with open(log,'w') as f:
        try: proc=subprocess.run([interpreter,str(worker),str(root/'training_request.json')],stdout=f,stderr=subprocess.STDOUT,timeout=a.get('timeout_seconds',10800),env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
        except subprocess.TimeoutExpired:
            report.update(status='training_timeout',selected='source' if source else None,accepted=False); save_report(); raise RuntimeError('Native reconstruction timed out; inputs unchanged; log='+str(log))
    report['training_elapsed_seconds']=time.monotonic()-start
    if proc.returncode:
        report.update(status='training_failed',selected='source' if source else None,accepted=False); save_report(); raise RuntimeError('Native reconstruction failed; log='+str(log)+'\n'+log.read_text()[-5000:])
    trained=root/'trained'; native_cams=json.loads((trained/'cameras.json').read_text()); compare_cameras(native_cams,cams,False)
    if {c['img_name'] for c in native_cams}!=set(train_views): raise ValueError('Native cameras not exactly training-only')
    shutil.copyfile(cam_path,trained/'cameras.json')
    if {f:sha(s/f) for f in files}!=sparse_hashes or (source and (sha(source_ckpt)!=source_hash or sha(source_cam_path)!=cam_hash)): raise RuntimeError('Input provenance changed during reconstruction')
    report['effective_training']=json.loads((root/'effective_training.json').read_text()); report['initialization_points']=row_count(trained/'input.ply')
    refs={}; arrays={}; comparisons=[]; details=[]
    def score_render(rendered,key):
        metrics={}
        for n in audit_views:
            rp=Path(rendered['rgb'])/(Path(n).stem+'.png'); c=cammap[n]
            scale=eval_res/max(c['width'],c['height']); expected=(max(1,round(c['width']*scale)),max(1,round(c['height']*scale)))
            with Image.open(rp) as im:
                if im.size!=expected: raise ValueError('Audit render dimensions changed: '+n)
                rgb=np.asarray(im.convert('RGB'),dtype=np.float64)/255.
                if n not in refs:
                    with Image.open(images/n) as original: refs[n]=np.asarray(original.convert('RGB').resize(im.size,Image.Resampling.LANCZOS),dtype=np.float64)/255.
                if refs[n].shape!=rgb.shape: raise ValueError('Audit dimension mismatch')
            metrics[n]=metric(rgb,refs[n]); arrays[key,n]=rgb
        return dict(per_view=metrics,validation=aggregate(metrics,val),train=aggregate(metrics,audit_train))
    before_scores=score_render(before,'source') if before else None; candidates=[]
    for iteration in saves:
        ply=trained/f'point_cloud/iteration_{iteration}/point_cloud.ply'
        if not ply.is_file(): raise RuntimeError('Missing checkpoint: '+str(ply))
        model=model_view(ply,root/f'candidates/iteration_{iteration}'); rendered=render_model(model)
        scores=score_render(rendered,str(iteration)) if rendered else dict(per_view={},validation=None,train=None)
        gates={}; passes=True
        if source:
            gains=[scores['per_view'][n]['psnr_db']-before_scores['per_view'][n]['psnr_db'] for n in val]
            ratio=scores['validation']['normalized_detail_error']/max(before_scores['validation']['normalized_detail_error'],1e-12)
            gates=dict(mean_psnr_gain_db=float(np.mean(gains)),worst_view_psnr_gain_db=float(min(gains)),validation_detail_error_ratio=float(ratio))
            passes=gates['mean_psnr_gain_db']>=a.get('min_validation_psnr_gain_db',0.25) and gates['worst_view_psnr_gain_db']>=-a.get('max_per_view_psnr_drop_db',0.5) and ratio<=a.get('max_validation_detail_error_ratio',1.)
        candidates.append(dict(iteration=iteration,model=str(model),checkpoint=str(model/'point_cloud/iteration_1/point_cloud.ply'),trained_checkpoint=str(ply),sha256=sha(ply),point_count=row_count(ply),renders=rendered,scores=scores,gates=gates,validation_passed=bool(passes) if source else None))
    def rank(c): return c['scores']['validation']['psnr_db'] if val else c['iteration']
    best=max(candidates,key=rank); eligible=[c for c in candidates if c['validation_passed'] is not False]; chosen=max(eligible,key=rank) if eligible else None
    accepted=bool(chosen)
    if chosen: selected_model,selected_ckpt=chosen['model'],chosen['checkpoint']
    else: selected_model,selected_ckpt=(str(Path(source).resolve()) if Path(source).is_dir() else str(source_adapter)),str(source_ckpt)
    for j,n in enumerate(audit_views):
        keys=(['source'] if source else [])+[str(best['iteration'])]
        if chosen and chosen is not best: keys.append(str(chosen['iteration']))
        arrs=[refs[n]]+[arrays[k,n] for k in keys]; labels=['registered RGB']+keys
        ims=[]
        for arr in arrs:
            im=Image.fromarray(np.uint8(np.clip(arr,0,1)*255)); im.thumbnail((640,640)); ims.append(im)
        w,h=ims[0].size; panel=Image.new('RGB',(w*len(arrs),h+24)); draw=ImageDraw.Draw(panel)
        for i,im in enumerate(ims): panel.paste(im,(i*w,24)); draw.text((i*w+4,4),labels[i],fill=(255,255,255))
        path=root/f'comparison_{j:03d}.png'; panel.save(path); comparisons.append(str(path))
        dp=Image.new('RGB',(refs[n].shape[1]*len(arrs),refs[n].shape[0]))
        for i,arr in enumerate(arrs):
            di=Image.fromarray(np.uint8(np.clip(np.pad(np.abs(lap(luma(arr))),1)*4,0,1)*255)).convert('RGB'); dp.paste(di,(i*di.width,0))
        path=root/f'detail_{j:03d}.png'; dp.save(path); details.append(str(path))
    improved=bool(source) and accepted
    report.update(status='complete',accepted=accepted,review_required=True,selected='source' if not chosen else 'fresh',selected_iteration=chosen['iteration'] if chosen else None,rollback=not accepted,validation_audited=bool(val),quality_verified_on_validation=improved,camera_bytes_preserved=cam_hash==sha(trained/'cameras.json'),source_scores=before_scores,candidates=candidates,selection_criteria=dict(min_validation_psnr_gain_db=a.get('min_validation_psnr_gain_db',0.25),max_validation_detail_error_ratio=a.get('max_validation_detail_error_ratio',1.),max_per_view_psnr_drop_db=a.get('max_per_view_psnr_drop_db',0.5)),selection_note='Highest validation PSNR among gated checkpoints; source retained if none pass. Validation never drives optimization or retries. No source: selection is audited but improvement is unverified. No validation: final iteration is returned. Every result needs visual review for absolute fidelity.',selected_model=selected_model,selected_checkpoint=selected_ckpt,images=comparisons,detail_images=details)
    save_report()
    return dict(model=selected_model,checkpoint=selected_ckpt,point_cloud=selected_ckpt,cameras=str(cam_path),candidate_model=best['model'],trained_model=str(trained),accepted=accepted,rollback=not accepted,quality_verified_on_validation=improved,validation_audited=bool(val),review_required=True,report=str(report_path),training_log=str(log),images=comparisons,detail_images=details,source_scores=before_scores,candidate_scores=best['scores'],selected_iteration=report['selected_iteration'],renders=dict(before=before,candidate=best['renders'],selected=chosen['renders'] if chosen else before))
