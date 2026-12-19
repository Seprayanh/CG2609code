"""[Table 3, GPU ablation; first five scenes] Freeze and run the matched five-scene GPU implementation ablation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

RUN = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get('SCPS_PROJECT', '/mnt/c/Users/rex/Desktop/CG/Graphics'))
TOOLS = Path(os.environ.get('SCPS_TOOLS', '/home/rex/cg-experiments'))
ENV = TOOLS / 'tools/bin/cg-env'
STOCK = TOOLS / 'Graphics/build/gps/build/gps_headless'
BINARY = Path(os.environ.get('SCPS_ABLATION_BIN', TOOLS / 'gpu-ablation-2026-12-10/gps_headless_ablation'))
DOF = RUN.parent / '04_thin_lens_references_20_scenes_2026-12-10'
TEMPLATE = RUN.parent / '07_five_real_scenes_dof16_2026-12-10/stump/ours/jobs_gps.json'
OUT = PROJECT / 'results/dof16/gpu_ablation_g0_g3'
SCENES = ('drjohnson', 'playroom', 'auditorium', 'courthouse', 'lighthouse')
VARIANTS = {
    'G0': 'Full implementation',
    'G1': 'Without per-mode kernel splitting',
    'G2': 'Without class-test-first',
    'G3': 'Without warp compaction',
}
SEED, FRAMES, WIDTH = 17, 64, 1920
SAMPLER = 'ld_fixed_jitter'
RESOURCE = re.compile(r'^GPU_ABLATION (preprocess|splat) registers=(\d+) local_bytes=(\d+) shared_bytes=(\d+)$', re.M)

sys.path[:0] = [str(PROJECT), str(DOF / 'protocol')]
from reference.image_io import read_pfm, write_png


def load(path):
    return json.loads(path.read_bytes())


def save(path, value, frozen=False):
    data = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
    if frozen and path.exists() and path.read_bytes() != data:
        raise ValueError(f'Frozen protocol differs: {path}')
    part = path.with_suffix(path.suffix + '.part')
    part.write_bytes(data)
    part.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else sha_blocks(stream)


def sha_blocks(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def new_views(scene, model, cameras, root):
    import torch
    from eval.make_jobs import resolve_effect, sample_means_opacity, visible_depths, weighted_quantile
    from reference.cameras import gps_camera
    from reference.ply_io import load_3dgs_ply
    from reference.rasterize import FAR_PLANE, GsplatBackend, NEAR_PLANE
    from prepare_cohort_references import choose_views, make_jobs
    from refine_reference_focus import surface_depth

    graphics = SimpleNamespace(gps_camera=gps_camera, resolve_effect=resolve_effect,
                               sample_means_opacity=sample_means_opacity, visible_depths=visible_depths,
                               weighted_quantile=weighted_quantile)
    torch.set_num_threads(2)
    backend = GsplatBackend(load_3dgs_ply(str(model)))
    choices = choose_views(cameras, backend.scene, backend, [0, 0, 0], graphics)
    views = make_jobs({'name': scene, 'background': 'black'}, model, cameras, choices, graphics)
    for view, choice in zip(views, choices):
        anchor = (0.5, 0.5)
        surface = surface_depth(backend, choice['camera'], anchor, weighted_quantile, NEAR_PLANE, FAR_PLANE)
        if surface is not None:
            view['dof']['focus_distance'] = surface
            view['dof']['aperture_radius'] = 16 * surface / (view['fy_pixels'] * (1 - 1/3))
        view['focus_selection'] = dict(anchor_uv=list(anchor), surface_depth=surface,
                                      method='alpha-weighted visible surface depth' if surface else 'visible Gaussian depth')
        write_png(str(root / f"{view['name']}_camera_preview.png"), choice['preview'])
    return views


def prepare(scene, input_data, template):
    from reference.cameras import gps_camera, load_cameras_json

    root = RUN / scene
    root.mkdir(exist_ok=True)
    model_dir = PROJECT / 'data/models' / scene
    model = model_dir / 'point_cloud/iteration_30000/point_cloud.ply'
    camera_file = model_dir / 'cameras.json'
    cameras = load_cameras_json(str(camera_file))
    recorded = input_data.get(scene)
    point_hash, camera_hash = sha(model), sha(camera_file)
    if recorded and (recorded['point_sha256'], recorded['camera_sha256']) != (point_hash, camera_hash):
        raise ValueError(f'Invalid downloaded input: {scene}')
    if recorded and np.max(np.abs(recorded['principal_point_offsets_px'])) > 0.5:
        raise ValueError(f'Camera principal points require explicit support: {scene}')
    manifest = root / 'views_dof16.json'
    if manifest.exists():
        views = load(manifest)['jobs']
    elif recorded:
        views = new_views(scene, model, cameras, root)
    else:
        views = load(DOF / scene / 'jobs_dof16.json')['jobs']
    if len({view['camera_index'] for view in views}) != 3 or len(views) != 3:
        raise ValueError(f'Expected three distinct views: {scene}')
    for view in views:
        cam = gps_camera(cameras[view['camera_index']], WIDTH, size_from=cameras[0])
        if (cam.width, cam.height) != (view['width'], view['height']):
            raise ValueError(f'Camera dimensions disagree: {view["name"]}')
    save(manifest, {'jobs': views}, frozen=True)
    save(root / 'inputs.json', dict(scene=scene, point_sha256=point_hash, camera_sha256=camera_hash,
                                   views_source='new archived test cameras' if recorded else str(DOF / scene / 'jobs_dof16.json'),
                                   download=recorded), frozen=True)
    print(f'{scene}: fixed cameras '+', '.join(str(v['camera_index']) for v in views), flush=True)
    jobs = {}
    for variant in VARIANTS:
        jobs[variant] = [dict(template, name=view['name'], camera_index=view['camera_index'],
                              frames=FRAMES, warmup_frames=4, seed=SEED, interleave=2,
                              method='interleaved', frame_sampler=SAMPLER, dof=view['dof'],
                              background=view['background'], interleave_compaction=variant != 'G3',
                              save_pfm=True, save_png=variant == 'G0') for view in views]
    return root, model_dir, camera_file, views, jobs


def render(target, model, cameras, jobs, variant, binary=BINARY):
    target.mkdir(exist_ok=True)
    manifest = target / 'jobs.json'
    save(manifest, {'jobs': jobs}, frozen=True)
    log = target / 'render.log'
    if (target / 'complete.json').exists():
        if load(target / 'complete.json')['binary_sha256'] != sha(binary):
            raise ValueError(f'Previous output used a different binary: {target}')
        return
    proc = [ENV, 'gps', binary, '--model-path', model, '--camera-path', cameras,
            '--set-target-width', str(WIDTH), '--samples-per-pixel', '1',
            '--supersampling-factor', '2', '--jobs', manifest, '--out-dir', target]
    with log.open('w', encoding='utf-8') as stream:
        stream.write(' '.join(map(str, proc)) + f'\nGPS_GPU_ABLATION={variant}\n')
        stream.flush()
        env = dict(os.environ, GPS_GPU_ABLATION=variant)
        subprocess.run(proc, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    if not all((target / (j['name'] + ext)).is_file() for j in jobs for ext in ('.pfm', '.json')):
        raise ValueError(f'Render outputs incomplete: {target}')
    save(target / 'complete.json', {'binary_sha256': sha(binary)})


def resources(render_dir):
    matches = RESOURCE.findall((render_dir / 'render.log').read_text(errors='replace'))
    info = {label: dict(registers_per_thread=int(reg), local_bytes_per_thread=int(local),
                        static_shared_bytes_per_block=int(shared)) for label, reg, local, shared in matches}
    if set(info) != {'preprocess', 'splat'} or len(matches) != 2:
        raise ValueError(f'Missing GPU runtime resource data: {render_dir}')
    return info


def check_report(report, view, variant):
    expected = dict(camera_index=view['camera_index'], frames=FRAMES, run_seed=SEED,
                    supersampling_factor=2, samples_per_pixel=1, frame_sampler=SAMPLER,
                    interleave=2, method='interleaved', compacted_kernel=variant != 'G3')
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f'{variant}/{view["name"]}: {key}: {report[key]} != {value}')
    effects = report['effects']
    if effects['camera_motion_blur'] or effects['object_motion'] or not effects['dof_enabled']:
        raise ValueError(f'Unexpected optics mode: {variant}/{view["name"]}')
    for key in ('aperture_radius', 'focus_distance', 'coc_max_px'):
        if not np.isclose(effects[key], view['dof'][key], rtol=1e-6, atol=0):
            raise ValueError(f'Unexpected {key}: {variant}/{view["name"]}')
    if len(report['frame_seeds']) != FRAMES:
        raise ValueError(f'Missing reported seed sequence: {variant}/{view["name"]}')


def compare_view(root, view, variant, target=None):
    stem = view['name']
    baseline = root / 'G0'
    target = target or root / variant
    original = load(baseline / f'{stem}.json')
    other = load(target / f'{stem}.json')
    check_report(original, view, 'G0')
    check_report(other, view, variant)
    fixed = ('camera_index','effects','fovy','frame_cameras','frame_index','frame_interleave','frame_method',
             'frame_sampler','frame_seeds','frames','hierarchical_culling','interleave','method','model_path',
             'occlusion_culling','reduce_point_count','resolution','run_offsets','run_seed',
             'samples_per_pixel','supersampling_factor','warmup_frames')
    for key in fixed:
        if key == 'effects':
            a = {k:v for k,v in original[key].items() if k != 'interleave_compaction'}
            b = {k:v for k,v in other[key].items() if k != 'interleave_compaction'}
        else:
            a, b = original[key], other[key]
        if a != b:
            raise ValueError(f'{variant}/{stem}: changed controlled parameter {key}')
    base_pfm, variant_pfm = baseline / f'{stem}.pfm', target / f'{stem}.pfm'
    base_bytes = base_pfm.read_bytes()
    variant_bytes = base_bytes if variant_pfm == base_pfm else variant_pfm.read_bytes()
    bit_equal = base_bytes == variant_bytes
    original_image = read_pfm(str(base_pfm))
    shape = (view['height'], view['width'], 3)
    if original_image.shape != shape or not np.isfinite(original_image).all():
        raise ValueError(f'Invalid baseline PFM: {base_pfm}')
    if bit_equal:
        pixels, max_diff = 0, 0.0
    else:
        variant_image = read_pfm(str(variant_pfm))
        if variant_image.shape != shape or not np.isfinite(variant_image).all():
            raise ValueError(f'Invalid variant PFM: {variant_pfm}')
        delta = np.abs(original_image - variant_image)
        pixels, max_diff = int(np.count_nonzero(np.any(delta != 0, axis=2))), float(np.max(delta))
    return dict(scene=view['scene'], camera_index=view['camera_index'], camera_id=view['camera_id'],
                width=view['width'], height=view['height'], variant=variant, differing_pixels=pixels,
                max_absolute_pixel_difference=max_diff, pfm_byte_identical=bit_equal,
                g0_pfm_sha256=hashlib.sha256(base_bytes).hexdigest(),
                variant_pfm_sha256=hashlib.sha256(variant_bytes).hexdigest(),
                sample_stream_sha256=hashlib.sha256(json.dumps([original['frame_seeds'],
                                                               original['run_offsets']]).encode()).hexdigest())


def summarize(records, proof):
    OUT.mkdir(parents=True, exist_ok=True)
    by_scene, overall = {}, {}
    for scene in SCENES:
        by_scene[scene] = {}
        for variant in VARIANTS:
            by_scene[scene][variant] = aggregate([r for r in records if r['scene'] == scene and r['variant'] == variant])
    for variant, name in VARIANTS.items():
        overall[variant] = dict(label=name, **proof['resources'][variant],
                                **aggregate([r for r in records if r['variant'] == variant]))
    save(OUT / 'per_view.json', records)
    save(OUT / 'summary.json', dict(proof, by_scene=by_scene, overall=overall))
    return overall


def aggregate(records):
    return dict(views=len(records), total_pixels=sum(v['width'] * v['height'] for v in records),
                differing_pixels=sum(v['differing_pixels'] for v in records),
                max_absolute_pixel_difference=max(v['max_absolute_pixel_difference'] for v in records),
                pfm_byte_identical_views=sum(v['pfm_byte_identical'] for v in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    input_data = load(RUN / 'protocol/downloaded_scenes.json')
    if set(input_data) != set(SCENES[2:]):
        raise ValueError('Complete and verify the three downloads before the GPU runs')
    template = load(TEMPLATE)['jobs'][0]
    assert template['supersampling_factor'] == 2 and 'motion' not in template
    configs = {scene: prepare(scene, input_data, template) for scene in SCENES}
    if args.prepare_only:
        return
    records, resource_info = [], {}
    stock_proof = None
    for scene, (root, model, cameras, views, jobs) in configs.items():
        for variant, suite in jobs.items():
            print(f'{scene}/{variant}: rendering {len(suite)} views', flush=True)
            render(root / variant, model, cameras, suite, variant)
            observed = resources(root / variant)
            if resource_info.setdefault(variant, observed) != observed:
                raise ValueError(f'{scene}/{variant}: mixed GPU resource readings')
            matched = [compare_view(root, view, variant) for view in views]
            records.extend(matched)
            result = aggregate(matched)
            print(f'{scene}/{variant}: {result["pfm_byte_identical_views"]}/{len(views)} PFM byte matches; '
                  f'{result["differing_pixels"]} differing pixels; max {result["max_absolute_pixel_difference"]:.9g}',
                  flush=True)
            if scene == SCENES[0] and variant == 'G0':
                check = root / 'stock_check'
                render(check, model, cameras, suite[:1], 'G0', STOCK)
                stock_proof = compare_view(root, views[0], 'G0', check)
                if not stock_proof['pfm_byte_identical']:
                    raise ValueError('Instrumented G0 is not byte-identical to the stock renderer')
                print(f'{scene}: independent stock renderer check passed', flush=True)
        save(root / 'comparison.json', [r for r in records if r['scene'] == scene])
    device = subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],
                                     text=True).strip()
    proof = dict(scenes=list(SCENES), seed=SEED, frames=FRAMES, warmup_frames=4, width=WIDTH,
                 supersampling_factor=2, interleave=2, frame_sampler=SAMPLER, optics='dof16',
                 gpu=device, binary_sha256=sha(BINARY), stock_binary_sha256=sha(STOCK),
                 patch_sha256=sha(RUN / 'protocol/gpu_ablation.patch'),
                 ptxas_sha256=sha(RUN / 'protocol/ptxas.log'), resources=resource_info, stock_g0_check=stock_proof,
                 scene_inputs={s: load(RUN / s / 'inputs.json') for s in SCENES}, raw_run=str(RUN))
    overall = summarize(records, proof)
    print(json.dumps(overall, indent=2), flush=True)


if __name__ == '__main__':
    main()
