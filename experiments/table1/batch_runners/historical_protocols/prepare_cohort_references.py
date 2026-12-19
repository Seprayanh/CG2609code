"""[Tables 1-2, early-cohort protocol] Select fixed cameras and render thin-lens references for the 20-scene cohort."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

WIDTH = 1920
N_LENS = 256
SEED = 0
EFFECT = {'name': 'dof16', 'dof': {'focus': 'auto', 'coc_px': 16, 'at_depth_factor': 3.0, 'coc_max_px': 0}}
ROLES = ('primary', 'alternate_a', 'alternate_b')


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    stage = path.with_suffix(path.suffix + '.part')
    stage.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    stage.replace(path)


def preview_score(image, background):
    distance = np.max(np.abs(image - np.asarray(background)), axis=-1)
    covered = np.mean(distance > 0.05)
    h, w = image.shape[:2]
    center = image[h//4:3*h//4, w//4:3*w//4]
    edges = (np.abs(np.diff(center, axis=0)).mean() + np.abs(np.diff(center, axis=1)).mean()) / 2
    central_coverage = np.mean(distance[h//4:3*h//4, w//4:3*w//4] > 0.05)
    return float(np.sqrt(covered * central_coverage)), float(edges)


def choose_views(cameras, scene, backend, bg, graphics):
    ids = np.linspace(0, len(cameras) - 1, min(20, len(cameras)), dtype=int)
    xyz, op = scene.means[::max(1, len(scene)//220000)], scene.opacities[::max(1, len(scene)//220000)]
    cameras_for_score = [graphics.gps_camera(cameras[i], 320, size_from=cameras[0]) for i in ids]
    candidates = []
    for idx, cam in zip(ids, cameras_for_score):
        quick = backend.render([(cam.w2c, cam.K)], cam.width, cam.height, bg)[0]
        coverage, detail = preview_score(quick, bg)
        depths, weights = graphics.visible_depths(xyz, op, cam)
        if not len(depths) or not np.isfinite(quick).all():
            continue
        p10, p50, p90 = (graphics.weighted_quantile(depths, weights, x) for x in (.1, .5, .9))
        candidates.append(dict(index=int(idx), coverage=coverage, detail=detail,
                               depth=[float(p10), float(p50), float(p90)], preview=quick, camera=cam))
    if len(candidates) < 3:
        raise ValueError('Fewer than three usable cameras')
    detail_scale = max(np.median([c['detail'] for c in candidates]), 0.002)
    positions = np.stack([c['camera'].c2w[:3, 3] for c in candidates])
    position_scale = max(float(np.median(np.linalg.norm(positions - np.median(positions, axis=0), axis=1))), 1e-6)
    for c in candidates:
        near, _, far = c['depth']
        c['score'] = (0.48 * c['coverage'] + 0.28 * min(c['detail'] / (2 * detail_scale), 1.0)
                      + 0.24 * min(np.log(far / near) / np.log(4), 1.0))
    chosen = [max(candidates, key=lambda c: (c['score'], -c['index']))]

    def separation(a, b):
        pose_a, pose_b = a['camera'].c2w, b['camera'].c2w
        orientation = np.arccos(np.clip(np.dot(pose_a[:3, 2], pose_b[:3, 2]), -1, 1)) / np.pi
        translation = min(np.linalg.norm(pose_a[:3, 3] - pose_b[:3, 3]) / (2 * position_scale), 1.0)
        return 0.6 * orientation + 0.4 * translation

    while len(chosen) < 3:
        used = {v['index'] for v in chosen}
        upcoming = [v for v in candidates if v['index'] not in used]
        chosen.append(max(upcoming, key=lambda c: (0.62 * c['score'] + 0.38 * min(separation(c, v) for v in chosen), -c['index'])))
    return chosen


def make_jobs(entry, model, cameras, selection, graphics):
    xyz, op, _ = graphics.sample_means_opacity(str(model))
    jobs = []
    for role, pick in zip(ROLES, selection):
        idx = pick['index']
        camera = graphics.gps_camera(cameras[idx], WIDTH, size_from=cameras[0])
        depths, weights = graphics.visible_depths(xyz, op, camera)
        if not len(depths) or not weights.sum() > 0:
            raise ValueError(f'{entry["name"]}/{idx}: camera sees no positive-opacity geometry')
        fields, lens = graphics.resolve_effect(EFFECT, camera, depths, weights)
        jobs.append(dict(name=f'{entry["name"]}_c{idx:03d}_dof16', scene=entry['name'], role=role,
                         camera_index=idx, camera_id=cameras[idx]['id'], image_name=cameras[idx].get('img_name', ''),
                         width=camera.width, height=camera.height, fx_pixels=camera.fx, fy_pixels=camera.fy,
                         near_z_p10=graphics.weighted_quantile(depths, weights, .1),
                         far_z_p90=graphics.weighted_quantile(depths, weights, .9),
                         preview_score=pick['score'], background=[1,1,1] if entry['background']=='white' else [0,0,0],
                         reference=dict(samples=N_LENS, sampler='sobol', seed=SEED), **fields))
    return jobs


def copy_bicycle(entry, cameras, args, graphics):
    out = args.run / entry['name']
    out.mkdir(exist_ok=True)
    previous = read_json(args.bicycle_run / 'jobs_dof16.json')['jobs']
    jobs, reports = [], []
    for role, job in zip(ROLES, previous):
        idx = job['camera_index']
        camera = graphics.gps_camera(cameras[idx], WIDTH, size_from=cameras[0])
        updated = dict(job, scene=entry['name'], role=role, camera_id=cameras[idx]['id'],
                       image_name=cameras[idx]['img_name'], width=camera.width, height=camera.height,
                       fx_pixels=camera.fx, fy_pixels=camera.fy)
        updated['reference'] = dict(samples=N_LENS, sampler='sobol', seed=SEED)
        jobs.append(updated)
        source = args.bicycle_run / 'samples' / job['name']
        target = out / job['name']
        target.mkdir(exist_ok=True)
        for filename in ('reference.pfm','reference.png','reference_n128.pfm'):
            if not (target / filename).is_file():
                shutil.copyfile(source / filename, target / filename)
        prior = read_json(source / 'reference_config.json')
        item = report_for(updated, prior['psnr_n128_vs_n256'], 'reused exact previous bicycle reference', args.run)
        save_json(target / 'reference_config.json', item)
        reports.append(item)
    save_json(out / 'jobs_dof16.json', {'jobs': jobs})
    return reports


def report_for(job, psnr, source, run):
    base = Path(job['scene']) / job['name']
    return dict(job, status='ready', reference_source=source, reference_pfm=(base/'reference.pfm').as_posix(),
                reference_png=(base/'reference.png').as_posix(), psnr_128_vs_256=None if not np.isfinite(psnr) else psnr,
                checkpoints=[128,256], color_average='3DGS colour space')


def run_scene(entry, args, graphics):
    name = entry['name']
    model_dir = args.project / 'data/models' / name
    model_path = model_dir / 'point_cloud/iteration_30000/point_cloud.ply'
    cameras = graphics.load_cameras_json(str(model_dir/'cameras.json'))
    if entry['camera_count'] != len(cameras) or model_path.stat().st_size != entry['point_bytes']:
        raise ValueError(f'Unexpected model or camera files for {name}')
    if name == 'bicycle':
        return copy_bicycle(entry, cameras, args, graphics)
    scene_dir = args.run / name
    scene_dir.mkdir(exist_ok=True)
    manifest = scene_dir / 'jobs_dof16.json'
    if manifest.exists():
        jobs = read_json(manifest)['jobs']
        if all((scene_dir / j['name'] / 'reference_config.json').is_file() for j in jobs):
            return [read_json(scene_dir / j['name'] / 'reference_config.json') for j in jobs]
    print(f'{name}: loading model and selecting camera views', flush=True)
    scene = graphics.load_3dgs_ply(str(model_path))
    backend = graphics.GsplatBackend(scene)
    if not manifest.exists():
        bg = [1,1,1] if entry['background']=='white' else [0,0,0]
        choices = choose_views(cameras, scene, backend, bg, graphics)
        jobs = make_jobs(entry, model_path, cameras, choices, graphics)
        save_json(manifest, {'jobs': jobs})
        for job, selected in zip(jobs, choices):
            folder = scene_dir / job['name']
            folder.mkdir(exist_ok=True)
            graphics.write_png(str(folder/'camera_preview.png'), selected['preview'])
        del choices
    for job in jobs:
        sample = scene_dir / job['name']
        sample.mkdir(exist_ok=True)
        record = sample / 'reference_config.json'
        if record.exists():
            continue
        print(f'{job["name"]} [{job["role"]}] focus={job["dof"]["focus_distance"]:.5f} A={job["dof"]["aperture_radius"]:.5f}', flush=True)
        options = dict(sampler='sobol', seed=SEED, checkpoints=(128,), background=tuple(job['background']))
        try:
            mean, saved = graphics.render_job(scene, backend, job, cameras, WIDTH, N_LENS, batch=args.batch, **options)
        except torch.cuda.OutOfMemoryError:
            if args.batch <= 1:
                raise
            torch.cuda.empty_cache()
            mean, saved = graphics.render_job(scene, backend, job, cameras, WIDTH, N_LENS, batch=1, **options)
        if mean.shape != (job['height'], job['width'], 3) or not np.isfinite(mean).all():
            raise ValueError(f'Invalid render for {job["name"]}: {mean.shape}')
        convergence = graphics.psnr(saved[128], mean)
        graphics.write_image_set(str(sample/'reference'), mean)
        graphics.write_pfm(str(sample/'reference_n128.pfm'), saved[128])
        save_json(record, report_for(job, convergence, 'locally rendered', args.run))
        print(f'{job["name"]}: 128 vs 256 {convergence:.3f} dB', flush=True)
        del mean, saved
    return [read_json(scene_dir / j['name'] / 'reference_config.json') for j in jobs]


def write_index(args, cohort):
    rows = []
    for entry in cohort:
        directory = args.run / entry['name']
        jobs_file = directory/'jobs_dof16.json'
        if not jobs_file.is_file():
            continue
        for job in read_json(jobs_file)['jobs']:
            path = directory/job['name']/'reference_config.json'
            if path.is_file():
                rows.append(read_json(path))
    save_json(args.run/'reference_index.json', {'views':rows})
    with (args.run/'camera_focus_aperture.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['scene','role','camera_index','camera_id','source_image','width','height','focus_z_world',
                    'aperture_radius_world','coc_radius_at_3xfocus_px','psnr_128_vs_256_db','png'])
        for row in rows:
            w.writerow([row['scene'],row['role'],row['camera_index'],row['camera_id'],row['image_name'],
                        row['width'],row['height'],row['dof']['focus_distance'],row['dof']['aperture_radius'],
                        row['fy_pixels']*row['dof']['aperture_radius']*(1-1/3)/row['dof']['focus_distance'],
                        row['psnr_128_vs_256'],row['reference_png']])
    print(f'Saved {len(rows)} reference views for {len(Counter(r["scene"] for r in rows))} scenes', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('project','cohort','run','bicycle_run'):
        ap.add_argument(name, type=Path)
    ap.add_argument('--scenes', nargs='+')
    ap.add_argument('--batch', type=int, default=2)
    args = ap.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project.resolve()))
    from types import SimpleNamespace
    from eval.make_jobs import resolve_effect, sample_means_opacity, visible_depths, weighted_quantile
    from reference.cameras import gps_camera, load_cameras_json
    from reference.image_io import write_image_set, write_pfm, write_png
    from reference.ply_io import load_3dgs_ply
    from reference.rasterize import GsplatBackend
    from reference.render_reference import psnr, render_job

    graphics = SimpleNamespace(**{key: value for key, value in locals().items() if callable(value)})
    torch.set_num_threads(2)
    cohort = read_json(args.cohort)
    selected = cohort if not args.scenes else [e for e in cohort if e['name'] in args.scenes]
    if args.scenes and set(args.scenes) != {e['name'] for e in selected}:
        raise ValueError('Unrecognized scenes in --scenes')
    failures = []
    for entry in selected:
        try:
            run_scene(entry, args, graphics)
            print(f'{entry["name"]}: references ready', flush=True)
        except Exception as error:
            print(f'{entry["name"]}: {type(error).__name__}: {error}', flush=True)
            failures.append(entry['name'])
        torch.cuda.empty_cache()
    write_index(args, cohort)
    raise SystemExit(bool(failures))


if __name__ == '__main__':
    main()

