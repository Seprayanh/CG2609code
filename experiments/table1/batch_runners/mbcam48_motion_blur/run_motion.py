"""[Table 1 right, MBcam48 batch] Render and score the agreed 60-scene mbcam48 experiment."""
import argparse
import fcntl
import gc
import math
from pathlib import Path
from statistics import mean
import shutil
import sys
import traceback

import numpy as np
from PIL import Image, ImageDraw
import torch

from select_scenes import HERE, PROJECT, RESULTS, read

sys.path.insert(0, str(RESULTS / 'dof16/next_cohort_protocol'))
import run_cohort as shared
from publish_comparisons import font, save_figure, wrapped_label
from reference.ply_io import sample_means_opacity

WIDTH = 1920
SEEDS = (17, 29, 43)
METHODS = ('3DGS', 'GPS', 'Ours')
REFERENCE = 'Shutter Reference'
PANEL_TITLES = ('3DGS (Pinhole)', 'GPS (Pinhole)', 'Ours', REFERENCE)


def work_paths(case):
    folder = HERE / 'scenes' / case['name']
    folder.mkdir(parents=True, exist_ok=True)
    camera_file = Path(case['cameras'])
    point = Path(case['model']) / 'point_cloud/iteration_30000/point_cloud.ply'
    return folder, camera_file, point


def prepare_views(case, folder, camera_file, point):
    shared.save(folder / 'inputs.json', dict(case, point_sha256=shared.sha256(point),
        cameras_sha256=shared.sha256(camera_file), binary_sha256=shared.sha256(shared.GPS),
        width=WIDTH, seeds=SEEDS, target_shift_px=48), freeze=True)
    cameras = shared.load_cameras_json(str(camera_file))
    job_file = folder / 'jobs_mbcam48.json'
    if job_file.is_file():
        return cameras, read(job_file)['jobs']
    xyz, opacity, _ = sample_means_opacity(str(point))
    views = []
    for index in case['camera_indices']:
        camera = shared.gps_camera(cameras[index], WIDTH, size_from=cameras[0])
        depth, weights = shared.visible_depths(xyz, opacity, camera)
        z_ref = float(shared.weighted_quantile(depth, weights, 0.5))
        if not math.isfinite(z_ref) or z_ref <= 0:
            raise ValueError(f'Invalid visible median depth for {case["name"]}/c{index:03d}')
        position = camera.c2w[:3, 3] + (48 * z_ref / camera.fx) * camera.c2w[:3, 0]
        views.append(dict(name=f'{case["name"]}_c{index:03d}_mbcam48',
            camera_index=index, width=camera.width, height=camera.height, background=[0.0]*3,
            visible_median_depth=z_ref, target_shift_px=48,
            motion=dict(shutter_open_camera=dict(position=position.tolist(), rotation=camera.c2w[:3, :3].tolist()),
                        motion_max_px=0)))
    shared.save(job_file, {'jobs': views}, freeze=True)
    return cameras, views


def stems(folder, view):
    return {kind: folder / kind / view['name'] for kind in ('reference', '3dgs')}


def render_shutter_and_pinhole(case, folder, point, cameras, views):
    missing = []
    for v in views:
        paths = stems(folder, v)
        need_ref = not (shared.complete_image(paths['reference'], v) and paths['reference'].with_suffix('.json').is_file())
        need_3dgs = case['group'] == 'five' and not shared.complete_image(paths['3dgs'], v)
        if need_ref or need_3dgs:
            missing.append((v, paths, need_ref, need_3dgs))
    if not missing:
        return
    scene = shared.load_3dgs_ply(str(point))
    backend = shared.GsplatBackend(scene)
    for view, paths, need_ref, need_3dgs in missing:
        if need_ref:
            for samples in (128, 256, 512, 1024):
                rgb, partial = shared.render_job(scene, backend, view, cameras, WIDTH, samples,
                    sampler='sobol', seed=0, batch=2, checkpoints=(samples//2,),
                    background=tuple(view['background']))
                level = shared.psnr(partial[samples//2], rgb)
                if level >= 40:
                    path = paths['reference']
                    shared.write_image_set(str(path), shared.validate_rgb(rgb, view))
                    shared.save(path.with_suffix('.json'), dict(view, samples=samples, seed=0, sampler='sobol',
                        checkpoint_psnr=level if math.isfinite(level) else None, identical=math.isinf(level)))
                    print(f'  {view["name"]}: shutter reference {samples} samples, {level:.2f} dB', flush=True)
                    break
            else:
                raise ValueError(f'Unconverged shutter reference for {view["name"]}')
        if need_3dgs:
            camera = shared.gps_camera(cameras[view['camera_index']], WIDTH, size_from=cameras[0])
            rgb = backend.render([(camera.w2c, camera.K)], camera.width, camera.height, view['background'])[0]
            shared.write_image_set(str(paths['3dgs']), shared.validate_rgb(rgb, view))


def render_gps(case, folder, camera_file, views):
    template = read(shared.RUNS / '03_ours_bicycle_dof16_2026-12-10/jobs_gps.json')['jobs'][0]
    template.pop('dof')
    out = folder / 'gps'
    out.mkdir(exist_ok=True)
    batches = {}
    for view in views:
        for method in (('Ours', 'GPS') if case['group'] == 'five' else ('Ours',)):
            jobs = []
            for seed in SEEDS:
                name = f'{view["name"]}_{method.lower()}_s{seed}_f64'
                job = dict(template, name=name, seed=seed, camera_index=view['camera_index'],
                           background=view['background'], profile_stages=False, save_png=seed==17)
                if method == 'Ours':
                    job['motion'] = view['motion']
                else:
                    for k in ('method', 'interleave', 'frame_sampler', 'interleave_compaction'):
                        job.pop(k)
                jobs.append(job)
            batches[view['name'], method] = jobs
    all_jobs = [j for batch in batches.values() for j in batch]
    shared.save(folder / 'jobs_gps.json', {'jobs': all_jobs}, freeze=True)
    pending = [j for j in all_jobs if not all(
        (out / (j['name']+suffix)).is_file()
        for suffix in (('.pfm', '.json', '.png') if j['save_png'] else ('.pfm', '.json')))]
    if pending:
        shared.save(folder / 'pending_gps.json', {'jobs': pending})
        shared.invoke([shared.ENV, 'gps', shared.GPS, '--model-path', case['model'], '--camera-path', camera_file,
            '--set-target-width', str(WIDTH), '--samples-per-pixel', '1', '--supersampling-factor', '2',
            '--jobs', folder / 'pending_gps.json', '--out-dir', out], folder / 'gps.log')
    return batches


def verified_paths(folder, batches, view, method):
    paths = []
    for job in batches[view['name'],method]:
        stem = folder / 'gps' / job['name']
        report = read(stem.with_suffix('.json'))
        effects = report['effects']
        expected = dict(camera_index=view['camera_index'], frames=64, run_seed=job['seed'],
                        resolution=[view['width'],view['height']], supersampling_factor=2,
                        samples_per_pixel=1, compacted_kernel=method=='Ours')
        assert all(report[k]==v for k,v in expected.items()), stem
        assert not effects['dof_enabled'] and not effects['object_motion'], stem
        assert effects['camera_motion_blur'] == (method=='Ours') and effects['motion_max_px']==0, stem
        if method == 'Ours':
            assert report['frame_sampler']=='ld_fixed_jitter' and report['method']=='interleaved' and report['interleave']==2, stem
        paths.append(stem)
    return paths


def draw_comparison(case, rows, destination):
    methods = list(rows[0]['images'])
    assert all(list(row['images']) == methods for row in rows)
    tile, gap, left, top = 488, 14, 156, 56
    heights = [round(tile * row['height'] / WIDTH) for row in rows]
    page = Image.new('RGB', (left + len(methods)*(tile+gap), top + sum(heights) + len(rows)*gap), 'white')
    pen = ImageDraw.Draw(page)
    title, small = font('arialbd.ttf',22), font('arial.ttf',15)
    labels = dict(zip((*METHODS,REFERENCE),PANEL_TITLES))
    for col, method in enumerate(methods):
        pen.text((left + col*(tile+gap)+tile//2, 28), labels[method], font=title, fill='#192731', anchor='mm')
    y = top
    for row, height in zip(rows, heights):
        pen.text((19,y+height//2-18),f'c{row["camera_index"]:03d}',font=title,fill='#192731',anchor='lm')
        name = wrapped_label(case['name'].replace('_',' '), small, left-32)
        pen.multiline_text((19,y+height//2+3),name,font=small,fill='#192731',spacing=2)
        for col, method in enumerate(methods):
            with Image.open(row['images'][method]) as src:
                assert src.size==(WIDTH,row['height']), src.filename
                page.paste(src.convert('RGB').resize((tile,height),Image.Resampling.LANCZOS),(left+col*(tile+gap),y))
        y += height + gap
    save_figure(page, destination)


def run_case(case):
    folder, camera_file, point = work_paths(case)
    completed = folder / 'scene_means.json'
    destination = HERE / 'comparisons' / f'{case["name"]}_mbcam48.png'
    if completed.is_file() and destination.is_file():
        print(f'{case["name"]} already complete', flush=True)
        return
    if shutil.disk_usage(HERE).free < 4 * 1024**3:
        raise OSError('Less than 4 GiB free for the current scene scratch data')
    cameras, views = prepare_views(case, folder, camera_file, point)
    render_shutter_and_pinhole(case, folder, point, cameras, views)
    gc.collect()
    torch.cuda.empty_cache()
    batches = render_gps(case, folder, camera_file, views)
    methods = METHODS if case['group']=='five' else ('Ours',)
    scores = {method: [] for method in methods}
    rows = []
    ref_counts = []
    for view in views:
        paths = stems(folder, view)
        ref = shared.validate_rgb(shared.read_pfm(str(paths['reference'].with_suffix('.pfm'))), view)
        ref_counts.append(read(paths['reference'].with_suffix('.json'))['samples'])
        images = {}
        for method in methods:
            inputs = [paths['3dgs']] if method=='3DGS' else verified_paths(folder,batches,view,method)
            per_seed = []
            for stem in inputs:
                rgb = shared.validate_rgb(shared.read_pfm(str(stem.with_suffix('.pfm'))),view)
                result = shared.metrics.compare(rgb,ref)
                assert all(result.get(k) is not None and math.isfinite(result[k]) for k in shared.FIELDS), stem
                per_seed.append(result)
            scores[method].append({field:mean(s[field] for s in per_seed) for field in shared.FIELDS})
            images[method]=str(inputs[0].with_suffix('.png'))
        images[REFERENCE]=str(paths['reference'].with_suffix('.png'))
        rows.append(dict(camera_index=view['camera_index'],height=view['height'],images=images))
    shared.save(folder/'figure_inputs.json',rows,freeze=True)
    if not destination.exists():
        draw_comparison(case,rows,destination)
    shared.save(completed, dict(scene=case['name'],group=case['group'],effect='mbcam48',
        views=len(views),stochastic_seeds=SEEDS,reference_samples=ref_counts,
        methods={method:{field:mean(s[field] for s in scores[method]) for field in shared.FIELDS} for method in methods}))
    for file in folder.rglob('*.pfm'):
        file.unlink(missing_ok=True)
    print(f'{case["name"]} complete ({len(methods)} methods)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', action='append')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cases = read(HERE/'cases.json')
    if args.scene:
        names = set(args.scene)
        assert names <= {c['name'] for c in cases}
        cases = [c for c in cases if c['name'] in names]
    with (HERE/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        failures = []
        for case in cases:
            print(f'[{case["group"]}] {case["name"]}',flush=True)
            try:
                run_case(case)
            except Exception:
                failures.append(case['name'])
                detail = traceback.format_exc()
                print(detail,file=sys.stderr,flush=True)
                with (HERE/'failures.log').open('a',encoding='utf-8') as report:
                    report.write(f'{case["name"]}\n{detail}\n')
            finally:
                gc.collect()
                torch.cuda.empty_cache()
        if failures:
            raise RuntimeError(f'Incomplete scenes: {failures}')


if __name__ == '__main__':
    main()

