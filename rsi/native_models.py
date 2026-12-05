"""Native model adapters only: no scene-specific policy or composed edit route."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def segment_image(a, cfg, out):
    import torch
    from transformers import Sam3Model, Sam3Processor
    image = Image.open(a['image']).convert('RGB')
    processor = Sam3Processor.from_pretrained(cfg['sam_model'], local_files_only=True)
    model = Sam3Model.from_pretrained(cfg['sam_model'], local_files_only=True).cuda().eval()
    kw = {}
    if a.get('box') is not None:
        x0, y0, x1, y1 = a['box']
        if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
            raise ValueError('SAM box must be nonempty pixel xyxy inside the image')
        kw = {'input_boxes': [[a['box']]], 'input_boxes_labels': [[1]]}
    inputs = processor(images=[image], text=[a['prompt']], return_tensors='pt', **kw).to('cuda')
    with torch.inference_mode():
        prediction = model(**inputs)
    result = processor.post_process_instance_segmentation(
        prediction, threshold=a.get('threshold', .4), mask_threshold=.5,
        target_sizes=[image.size[::-1]])[0]
    instances = []
    for index, mask in enumerate(result.get('masks', [])):
        array = mask.detach().cpu().numpy().astype(bool)
        path = out / f'mask_{index:03d}.png'
        Image.fromarray(array.astype(np.uint8) * 255).save(path)
        rgb = np.asarray(image).copy()
        rgb[array] = (.55 * rgb[array] + .45 * np.array([255, 0, 0])).astype(np.uint8)
        overlay = out / f'overlay_{index:03d}.png'
        Image.fromarray(rgb).save(overlay)
        instances.append({'mask': str(path), 'overlay': str(overlay),
                          'score': float(result['scores'][index]),
                          'area_fraction': float(array.mean())})
    return {'instances': instances, 'count': len(instances),
            'images': [x['overlay'] for x in instances],
            'empty_detection_is_not_absence': True}


def fast_reconstruction_camera_estimation(a, cfg, out):
    import torch
    sys.path.insert(0, cfg['depth_repo'] + '/src')
    from depth_anything_3.api import DepthAnything3
    model = DepthAnything3.from_pretrained(cfg['depth_model']).cuda().eval()
    with torch.inference_mode():
        prediction = model.inference(a['images'], process_res=504)
    keys = ('depth', 'conf', 'extrinsics', 'intrinsics', 'processed_images')
    data = {k: getattr(prediction, k) for k in keys if getattr(prediction, k, None) is not None}
    path = out / 'prediction.npz'
    np.savez_compressed(path, **data)
    return {'prediction': str(path), 'coordinate_frame': 'DA3-predicted; not COLMAP-aligned',
            'input_images': a['images']}


def trellis_input_image(image_path, mask_path=None):
    with Image.open(image_path) as source:
        image = source.convert('RGBA')
    if mask_path is not None:
        with Image.open(mask_path) as mask:
            if mask.mode not in ('1', 'L') or mask.size != image.size:
                raise ValueError('Supply a grayscale foreground mask at the input image size')
            image.putalpha(mask.convert('L'))
    alpha = np.asarray(image.getchannel('A'))
    if alpha.min() == 255 or not np.any(alpha > 204):
        raise ValueError('This installed TRELLIS backend requires a nonempty RGBA object cutout '
                         'with a transparent background; its optional background-removal model '
                         'is not installed. Segment the provided image and supply its alpha mask. '
                         'No background-removal or alternative object is generated automatically.')
    return image


def generate_object(a, cfg, out):
    image = trellis_input_image(a['image'], a.get('mask'))
    import torch
    os.environ['TRELLIS_DINOV3_MODEL'] = cfg['dinov3_model']
    sys.path.insert(0, cfg['trellis_repo'])
    from trellis2.pipelines import Trellis2ImageTo3DPipeline
    from .trellis_loading import load_pipeline
    pipeline = load_pipeline(Trellis2ImageTo3DPipeline, cfg['trellis_model'])
    # TRELLIS Pipeline.cuda() moves models in place and returns None.
    pipeline.cuda()
    with torch.inference_mode():
        mesh = pipeline.run(image, seed=a.get('seed', 0))[0]
        vertices = mesh.vertices.detach().float().cpu().numpy()
        faces = mesh.faces.detach().cpu().numpy()
        attrs = mesh.query_vertex_attrs().detach().float().cpu().numpy()
    rgb = (np.clip(attrs[:, mesh.layout['base_color']], 0, 1) * 255).round().astype(np.uint8)
    path = out / 'raw_mesh.npz'
    np.savez(path, vertices=vertices, faces=faces, rgb=rgb, pbr_attrs=attrs,
             pbr_layout=json.dumps({k: [v.start, v.stop] for k, v in mesh.layout.items()}))
    return {'mesh': str(path), 'vertices': len(vertices), 'faces': len(faces),
            'representation': 'native mesh; not yet a Gaussian'}


def opsd_view_batches(count, reference_index):
    """Anchor each ten-slot batch at the same registered reference camera."""
    pending = [i for i in range(count) if i != reference_index]
    batches = []
    for start in range(0, len(pending), 9):
        valid = pending[start:start + 9]
        slots = [reference_index, *valid]
        for index in range(count):
            if len(slots) == 10:
                break
            if index not in slots:
                slots.append(index)
        slots += [reference_index] * (10 - len(slots))
        batches.append((slots, valid))
    return batches


def repair_views(a, cfg, out):
    """Refine any number of registered views with one model and one reference."""
    paths = list(a['images'])
    indicators = list(a['indicators'])
    if not paths or len(paths) != len(indicators):
        raise ValueError('Provide a nonempty image list and one corresponding indicator per image')
    stems = [Path(path).stem for path in paths]
    if len(set(stems)) != len(stems):
        raise ValueError('Registered image names must have unique stems')
    ref_name = Path(a.get('reference_view', paths[0])).stem
    if ref_name not in stems:
        raise ValueError('reference_view must name a registered input image')
    ref_index = stems.index(ref_name)
    entries = json.loads(Path(a['cameras']).read_text())
    by_stem = {Path(x['img_name']).stem: x for x in entries}
    if any(stem not in by_stem for stem in stems):
        raise ValueError('Every input image must have a registered camera')
    cameras = [by_stem[stem] for stem in stems]
    expanded_dir = out / 'indicators_expanded'
    expanded_dir.mkdir(parents=True, exist_ok=True)
    expanded = []
    for index, path in enumerate(indicators):
        with Image.open(path) as mask, Image.open(paths[index]) as source:
            if mask.size != source.size:
                raise ValueError('Indicator must match source image dimensions')
            # Black means repair. Expand by 20 pixels at the OPSD 576 raster.
            indicator = mask.convert('L').resize((576, 576), Image.Resampling.NEAREST)
            indicator = indicator.filter(ImageFilter.MinFilter(41))
            indicator.save(expanded_dir / (stems[index] + '.png'))
            expanded.append(indicator)
    image_dir = out / 'refined_views'
    image_dir.mkdir(parents=True, exist_ok=True)
    outputs = [str(image_dir / Path(path).name) for path in paths]
    with Image.open(paths[ref_index]) as original, Image.open(a['reference']) as clean:
        clean.convert('RGB').resize(original.size, Image.Resampling.LANCZOS).save(outputs[ref_index])
    batches = opsd_view_batches(len(paths), ref_index)
    if not batches:
        return {'images': outputs, 'image_dir': str(image_dir), 'reference_view': stems[ref_index],
                'batch_count': 0, 'indicators_expanded': str(expanded_dir),
                'postprocessing': 'full reference resized to registered dimensions'}
    import torch
    from omegaconf import OmegaConf
    sys.path.insert(0, cfg['opsd_root'])
    from seva.eval import get_value_dict, load_img_and_K, transform_img_and_K
    from sgm.util import instantiate_from_config
    config = OmegaConf.load(cfg['opsd_config'])
    steps = a.get('steps', 40)
    config.VERSION_DICT.options.num_steps = steps
    config.VERSION_DICT.options.cfg = config.VERSION_DICT.options.cfg_min = 1.
    config.VERSION_DICT.options.guider_types = 1
    config.model.params.load_teacher = False
    config.model.params.pop('ckpt_path', None)
    config.model.params.first_stage_config.params.ckpt_path = cfg['opsd_vae_checkpoint']
    model = instantiate_from_config(config.model).cuda().eval()
    weights = torch.load(cfg['opsd_checkpoint'], map_location='cpu', weights_only=False)['state_dict']
    model.load_state_dict(weights, strict=True)
    for batch_index, (slots, valid) in enumerate(batches):
        frame_paths = [paths[i] for i in slots] + [a['reference']] + [paths[i] for i in slots]
        camera_ids = slots + [ref_index] + slots
        images, ks, poses = [], [], []
        for path, idx in zip(frame_paths, camera_ids):
            camera = cameras[idx]
            image, _ = load_img_and_K(path, None, K=None, device='cpu')
            image, _ = transform_img_and_K(image, (576, 576), mode='stretch')
            images.append(image)
            ks.append(torch.tensor([[camera['fx']/camera['width'], 0, camera.get('cx', camera['width']/2)/camera['width']],
                                    [0, camera['fy']/camera['height'], camera.get('cy', camera['height']/2)/camera['height']],
                                    [0, 0, 1]], dtype=torch.float32))
            c2w = torch.eye(4)
            c2w[:3, :3] = torch.tensor(camera['rotation'])
            c2w[:3, 3] = torch.tensor(camera['position'])
            poses.append(c2w[:3])
        images = torch.cat(images)
        value = get_value_dict(curr_imgs=images, curr_imgs_clip=images,
            curr_input_frame_indices=list(range(11)), curr_c2ws=torch.stack(poses),
            curr_Ks=torch.stack(ks), curr_input_camera_indices=list(range(11)),
            all_c2ws=torch.stack(poses), camera_scale=2.)
        indicator = torch.zeros(21, 1, 72, 72)
        for slot, index in enumerate(slots):
            indicator[slot, 0] = torch.from_numpy(np.asarray(
                expanded[index].resize((72, 72), Image.Resampling.BOX), dtype=np.float32)/255.)
        indicator[10] = 1.
        value['indicator_map'] = indicator
        value['source_view_mask'] = torch.tensor([1.]*10 + [0.]*11)[:, None, None, None]
        flat = {k: v.unsqueeze(0).cuda() if torch.is_tensor(v) else v for k, v in value.items()}
        flat = {k: v.flatten(0, 1).contiguous() if torch.is_tensor(v) and v.ndim >= 2 else v
                for k, v in flat.items()}
        seed = a.get('seed', 23) + batch_index
        torch.manual_seed(seed)
        with torch.inference_mode(), torch.amp.autocast('cuda', dtype=torch.float16):
            conditioning, unconditional, model_inputs, sampler_inputs = model.SEVA_CONDITIONER(flat)
            sigmas = model.sampler.discretization(steps, device='cuda')
            generator = torch.Generator(device='cuda').manual_seed(seed)
            state = torch.randn((21, 4, 72, 72), device='cuda', dtype=flat['cond_frames'].dtype,
                                generator=generator) * torch.sqrt(1. + sigmas[0].square())
            one = state.new_ones([21])
            for index in range(steps):
                denoised = model._cfg_denoise(model.MODEL, model.DENOISER, state,
                    one*sigmas[index], conditioning, unconditional, model_inputs, sampler_inputs)
                state = model._euler(state, one*sigmas[index], one*sigmas[index+1], denoised)
            decoded = model.SEVA_CONDITIONER.ae.decode(state, model.options['decoding_t']).float().cpu()
        for index in valid:
            slot = slots.index(index)
            array = ((decoded[11+slot].clamp(-1, 1)+1)/2).permute(1, 2, 0).numpy()
            prediction = Image.fromarray((array*255).round().astype(np.uint8))
            with Image.open(paths[index]) as original:
                source = np.asarray(original.convert('RGB')).copy()
                prediction = np.asarray(prediction.resize(original.size, Image.Resampling.LANCZOS))
                trusted = np.asarray(expanded[index].resize(original.size, Image.Resampling.NEAREST)) >= 128
            source[~trusted] = prediction[~trusted]
            Image.fromarray(source).save(outputs[index])
    return {'images': outputs, 'image_dir': str(image_dir), 'reference_view': stems[ref_index],
            'batch_count': len(batches), 'indicators_expanded': str(expanded_dir),
            'postprocessing': 'full reference; other views locked outside expanded repair mask before encoding'}


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    out = Path(request['output'])
    out.mkdir(parents=True, exist_ok=True)
    result = globals()[request['name']](request['arguments'], request['resources'], out)
    Path(request['result']).write_text(json.dumps(result))


if __name__ == '__main__':
    main()
