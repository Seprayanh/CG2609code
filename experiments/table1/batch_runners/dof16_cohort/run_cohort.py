"""[Table 1 left, DoF16 batch] Run the requested scene cohorts with matched dof16 optics and scene means."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import traceback

import numpy as np
from PIL import Image
import torch


PROTOCOL = Path(__file__).resolve().parent
RESULTS = PROTOCOL.parent
PROJECT = RESULTS.parents[1]
RUNS = Path(os.environ.get('SCPS_RUNS', '/mnt/d/CG-Experiments/runs'))
RUN = RUNS / '13_next_cohort_dof16_2026-12-11'
TOOLS = Path(os.environ.get('SCPS_TOOLS', Path.home() / 'cg-experiments'))
ENV = TOOLS / 'tools/bin/cg-env'
GPS = TOOLS / 'Graphics/build/gps/build/gps_headless'
WIDTH = 1920
SEEDS = (17, 29, 43)
FIELDS = ('psnr', 'ssim', 'lpips', 'flip')
REFERENCE = 'Thin-lens Reference'
OFFICIAL = {
    'dofgs': ('Official DOF-GS', 'dofgs_official.py', 'DOFGS_implementation',
              'cfd635c7d215eec1cbb104c6f6d139b29278ece7', 'official_dofgs'),
    'dof-gaussian': ('Official DoF-Gaussian', 'dof_gaussian_official.py', 'DoF-Gaussian',
                     'a33dda66b4824121eac4127aa86452ebcd2f5771', 'official_dof_gaussian'),
}

sys.path[:0] = [str(PROJECT), str(PROJECT / 'eval/tools'),
                str(RUNS / '04_thin_lens_references_20_scenes_2026-12-10/protocol'),
                str(RUNS / '12_five_method_dof16_2026-12-10/protocol')]
from eval import metrics
from eval.make_jobs import visible_depths, weighted_quantile
from finish_ours_dof_comparison import verify_gps
from reference.cameras import gps_camera, load_cameras_json
from reference.image_io import read_pfm, write_image_set
from reference.ply_io import load_3dgs_ply
from reference.rasterize import FAR_PLANE, NEAR_PLANE, GsplatBackend
from reference.render_reference import psnr, render_job
from refine_reference_focus import surface_depth
from run_five_method import validate_gps as validate_pinhole_gps


def read(path):
    return json.loads(path.read_bytes())


def save(path, value, freeze=False):
    data = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode('utf-8')
    if freeze and path.is_file() and path.read_bytes() != data:
        raise ValueError(f'Input manifest changed for {path}')
    staging = path.with_suffix('.json.part')
    staging.write_bytes(data)
    staging.replace(path)


def sha256(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def labels_for(case):
    baselines = ('3DGS', 'GPS') if case['method_count'] == 5 else ()
    return (*baselines, *(value[0] for value in OFFICIAL.values()), 'Ours', REFERENCE)


def invoke(command, logfile):
    with logfile.open('a', encoding='utf-8') as log:
        log.write(' '.join(map(str, command)) + '\n')
        log.flush()
        subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)


def adapter(key, arguments, out):
    _, script, checkout, commit, _ = OFFICIAL[key]
    official = TOOLS / 'sources' / checkout
    if (official / 'UPSTREAM_COMMIT').read_text().strip() != commit:
        raise ValueError(f'Unexpected upstream revision for {key}')
    return [ENV, key, 'python', '-B', '-u', PROJECT / 'eval/baselines' / script,
            *arguments, '--official', official, '--out', out]


def complete_image(path, view):
    if not path.with_suffix('.pfm').is_file() or not path.with_suffix('.png').is_file():
        return False
    if path.with_suffix('.pfm').stat().st_size < view['width'] * view['height'] * 12:
        return False
    with Image.open(path.with_suffix('.png')) as image:
        if image.size != (view['width'], view['height']):
            return False
        image.verify()
    return True


def validate_rgb(image, view):
    if image.shape != (view['height'], view['width'], 3) or not np.isfinite(image).all():
        raise ValueError(f'Invalid RGB at {view["name"]}')
    return image


def depth_for_view(scene, backend, camera, anchor):
    focus = surface_depth(backend, camera, anchor, weighted_quantile, NEAR_PLANE, FAR_PLANE)
    if focus is not None:
        return focus, 'alpha-weighted subject surface depth'
    z, opacity = visible_depths(scene.means, scene.opacities, camera)
    if not len(z):
        raise ValueError(f'No visible Gaussians in camera {camera.name}')
    return weighted_quantile(z, opacity, 0.5), 'visible-Gaussian weighted median'


def refine_real_focus(backend, camera, focus, origin):
    from gsplat import rasterization

    matrices = [torch.as_tensor(value[None], dtype=torch.float32, device=backend.device)
                for value in (camera.w2c, camera.K)]
    with torch.no_grad():
        depth, alpha, _ = rasterization(
            backend.means, backend.quats, backend.scales, backend.opacities, backend.sh,
            *matrices, camera.width, camera.height, sh_degree=backend.scene.sh_degree,
            near_plane=NEAR_PLANE, far_plane=FAR_PLANE, render_mode='ED', eps2d=0.3,
            rasterize_mode='classic',
        )
    depth = depth[0, ..., 0].cpu().numpy()
    alpha = alpha[0, ..., 0].cpu().numpy()
    visible = depth[(alpha > 0.65) & (depth > NEAR_PLANE) & np.isfinite(depth)]
    if visible.size < 25:
        return focus, origin, {}
    # DoF16 sets a 24 px far-plane radius, doubled at internal 2x resolution.
    median, p95 = map(float, np.quantile(48 * abs(focus / visible - 1), [0.50, 0.95]))
    audit = dict(anchor_focus_distance=focus, predicted_internal_coc_p50=median, predicted_internal_coc_p95=p95)
    if median <= 48 and p95 <= 112:
        return focus, origin, audit
    near, middle = map(float, np.quantile(visible, [0.05, 0.50]))
    return min(middle, 2.6 * near), 'visible foreground or mid-depth surface', audit


def prepare_views(root, case, point, cameras_file):
    cameras = load_cameras_json(str(cameras_file))
    case_record = dict(case, model_sha256=sha256(point), cameras_sha256=sha256(cameras_file),
                       gps_sha256=sha256(GPS), width=WIDTH, reference_samples=256)
    save(root / 'inputs.json', case_record, freeze=True)
    manifest = root / 'jobs_dof16.json'
    if manifest.is_file():
        views = read(manifest)['jobs']
        if all(reference_ready(root, view) for view in views) and (
            case['method_count'] != 5 or all(complete_image(root / '3dgs' / v['name'], v) for v in views)
        ):
            return views
    else:
        views = []
    scene = load_3dgs_ply(str(point))
    backend = GsplatBackend(scene)
    if not views:
        for item in case['views']:
            index = item['camera_index']
            if not 0 <= index < len(cameras):
                raise ValueError(f'Camera {index} out of range for {case["name"]}')
            entry = cameras[index]
            if not math.isclose(float(np.linalg.det(entry['rotation'])), 1.0, abs_tol=0.01):
                raise ValueError(f'Invalid camera rotation at {case["name"]}/{index}')
            full = gps_camera(entry, WIDTH, size_from=cameras[0])
            preview = gps_camera(entry, 384, size_from=cameras[0])
            anchor = item.get('anchor_uv', [0.5, 0.5])
            focus, origin = depth_for_view(scene, backend, preview, anchor)
            audit = {}
            if case['kind'] == 'real_scenes':
                focus, origin, audit = refine_real_focus(backend, preview, focus, origin)
            if not math.isfinite(focus) or focus <= NEAR_PLANE:
                raise ValueError(f'Invalid focus at {case["name"]}/{index}')
            dof = dict(focus_distance=focus, aperture_radius=16 * focus / (full.fy * (1 - 1/3)), coc_max_px=0)
            views.append(dict(name=f'{case["name"]}_c{index:03d}_dof16', camera_index=index,
                              width=full.width, height=full.height, dof=dof,
                              background=case['background'], reference=dict(samples=256, seed=0, sampler='sobol'),
                              camera_id=entry['id'], source_image=entry.get('img_name'),
                              focus_selection=dict(anchor_uv=anchor, method=origin, **audit)))
        save(manifest, {'jobs': views}, freeze=True)
    (root / 'reference').mkdir(exist_ok=True)
    if case['method_count'] == 5:
        (root / '3dgs').mkdir(exist_ok=True)
    for view in views:
        name = view['name']
        if not reference_ready(root, view):
            print(f'  {name} thin-lens reference', flush=True)
            rgb, saved = render_job(scene, backend, view, cameras, WIDTH, 256, sampler='sobol', seed=0,
                                    batch=2, checkpoints=(128,), background=tuple(view['background']))
            output = root / 'reference' / name
            write_image_set(str(output), validate_rgb(rgb, view))
            convergence = psnr(saved[128], rgb)
            save(output.with_suffix('.json'), dict(view, psnr_128_vs_256=convergence if math.isfinite(convergence) else None,
                                                   convergence_identical=math.isinf(convergence)))
            del rgb, saved
        if case['method_count'] == 5 and not complete_image(root / '3dgs' / name, view):
            camera = gps_camera(cameras[view['camera_index']], WIDTH, size_from=cameras[0])
            pinhole = backend.render([(camera.w2c, camera.K)], camera.width, camera.height, view['background'])[0]
            write_image_set(str(root / '3dgs' / name), validate_rgb(pinhole, view))
    return views


def reference_ready(root, view):
    path = root / 'reference' / view['name']
    return path.with_suffix('.json').is_file() and complete_image(path, view)


def render_official(root, model, cameras, views, key, compact_output):
    _, _, _, commit, stem = OFFICIAL[key]
    out = root / key
    jobs = root / 'jobs_dof16.json'
    args = ['--jobs', jobs, '--model', model, '--cameras', cameras]
    compact = ['--compact-output'] if compact_output else []

    def todo(status):
        return [view for view in views if not (out / view['name'] / status).is_file()]

    if key == 'dof-gaussian':
        if todo('rasterization_status.json'):
            invoke(adapter(key, ['rasterize', *args, *compact], out), root / f'{key}_rasterize.log')
        pending = todo('official_status.json')
        if pending:
            method_jobs = root / 'scatter_pending.json'
            save(method_jobs, {'jobs': pending})
            try:
                invoke(adapter(key, ['scatter', '--jobs', method_jobs, *compact], out), root / f'{key}_scatter.log')
            except subprocess.CalledProcessError:
                if len(pending) == 1:
                    raise
                for view in todo('official_status.json'):
                    invoke(adapter(key, ['scatter', '--jobs', jobs, '--camera', str(view['camera_index']), *compact], out),
                           root / f'{key}_scatter.log')
    elif todo('official_status.json'):
        invoke(adapter(key, [*args, *compact], out), root / f'{key}.log')

    paths = {}
    for view in views:
        name = view['name']
        status = read(out / name / 'official_status.json')
        config = read(out / name / 'official_config.json')
        if status['status'] != 'ok' or config['official_commit'] != commit:
            raise ValueError(f'Invalid official result for {name}/{key}')
        if any(config[k] != view[k] for k in ('camera_index', 'width', 'height', 'dof', 'background')):
            raise ValueError(f'Official method settings changed for {name}/{key}')
        if not complete_image(out / name / stem, view):
            raise ValueError(f'Official image missing for {name}/{key}')
        paths[name] = [out / name / f'{stem}.pfm']
    return paths


def render_gps(root, model, cameras, views, seeds, baseline):
    template = read(RUNS / '03_ours_bicycle_dof16_2026-12-10/jobs_gps.json')['jobs'][0]
    jobs = []
    pairs = {view['name']: [] for view in views}
    out = root / 'gps'
    out.mkdir(exist_ok=True)
    for view in views:
        for kind in ('ours', 'gps') if baseline else ('ours',):
            for seed in seeds:
                name = f'{view["name"]}_{kind}_s{seed}_f64'
                job = dict(template, name=name, camera_index=view['camera_index'], seed=seed, dof=view['dof'],
                           background=view['background'], profile_stages=False, save_png=seed == 17)
                if kind == 'gps':
                    for field in ('dof', 'method', 'interleave', 'frame_sampler', 'interleave_compaction'):
                        job.pop(field)
                jobs.append(job)
                pairs[view['name']].append((kind, job, view))
    save(root / 'jobs_gps.json', {'jobs': jobs}, freeze=True)
    pending = [job for job in jobs if not all((out / (job['name'] + ext)).is_file()
                                        for ext in (('.pfm', '.json', '.png') if job['save_png'] else ('.pfm', '.json')))]
    if pending:
        path = root / 'gps_pending.json'
        save(path, {'jobs': pending})
        invoke([ENV, 'gps', GPS, '--model-path', model, '--camera-path', cameras, '--set-target-width', str(WIDTH),
                '--samples-per-pixel', '1', '--supersampling-factor', '2', '--jobs', path, '--out-dir', out],
               root / 'gps.log')
    sources = {'Ours': {v['name']: [] for v in views}}
    if baseline:
        sources['GPS'] = {v['name']: [] for v in views}
    for name, renders in pairs.items():
        for kind, job, view in renders:
            path = out / (job['name'] + '.pfm')
            if kind == 'gps':
                validate_pinhole_gps(path, job, view)
            else:
                report = read(path.with_suffix('.json'))
                verify_gps(report, job)
                if report['resolution'] != [view['width'], view['height']]:
                    raise ValueError(f'Wrong output dimensions for {path}')
            sources['GPS' if kind == 'gps' else 'Ours'][name].append(path)
    return sources


def scene_mean(case, method, paths, views, root, seeds=()):
    filename = method.lower().replace('official ', '').replace('-', '_') + '_scene_mean.json'
    published = RESULTS / 'next_cohort_scene_means' / case['kind'] / case['name']
    published.mkdir(parents=True, exist_ok=True)
    output = published / filename
    if output.is_file():
        return read(output)
    scores = []
    for view in views:
        name = view['name']
        target = validate_rgb(read_pfm(str(root / 'reference' / f'{name}.pfm')), view)
        if len(paths[name]) != (len(seeds) or 1):
            raise ValueError(f'Unexpected seed count for {name}/{method}')
        for path in paths[name]:
            score = metrics.compare(validate_rgb(read_pfm(str(path)), view), target)
            if not all(score.get(k) is not None and math.isfinite(score[k]) for k in FIELDS):
                raise ValueError(f'Invalid quality metric for {path}: {score}')
            scores.append(score)
    result = dict(scene=case['name'], method=method, effect='dof16', views=len(views),
                  mean={field: mean(row[field] for row in scores) for field in FIELDS})
    if seeds:
        result['seeds'] = list(seeds)
    save(output, result)
    print(f'  {method} mean saved', flush=True)
    return result


def object_crop(path, view, case):
    with Image.open(path) as source:
        rgb = np.asarray(source.convert('RGB'))
    mask = rgb.min(axis=2) < 230
    ys, xs = np.where(mask)
    if not len(xs) or len(xs) < mask.size * 0.01:
        raise ValueError(f'Object occupies too few pixels in {case["name"]}')
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    w, h = x1 - x0, y1 - y0
    margin = round(max(w, h) * 0.10)
    whole = [max(0, x0-margin), max(0, y0-margin), min(view['width'], x1+margin), min(view['height'], y1+margin)]
    crop = [round(fraction * view[axis]) for fraction, axis in zip(
        case['crop_fraction'], ('width', 'height', 'width', 'height'))]
    whole = [min(whole[0], crop[0]), min(whole[1], crop[1]), max(whole[2], crop[2]), max(whole[3], crop[3])]
    return whole, crop


def run_scene(case, run, compact_output):
    root = run / case['kind'] / case['name']
    root.mkdir(parents=True, exist_ok=True)
    model = PROJECT / 'data/models' / case['kind'] / case['name']
    point = model / 'point_cloud/iteration_30000/point_cloud.ply'
    camera_path = Path(case['camera_path']) if case.get('camera_path') else model / 'cameras.json'
    manifest = root / 'figure_inputs.json'
    if manifest.is_file():
        if case['kind'] == 'objects':
            rows = read(manifest)
            view, = read(root / 'jobs_dof16.json')['jobs']
            whole, crop = object_crop(rows[0]['images'][REFERENCE], view, case)
            if (rows[0]['framing_xyxy'], rows[0]['crop_xyxy']) != (whole, crop):
                rows[0].update(framing_xyxy=whole, crop_xyxy=crop)
                save(manifest, rows)
        return
    print(f'{case["kind"]}/{case["name"]} · {case["method_count"]} methods', flush=True)
    views = prepare_views(root, case, point, camera_path)
    gc.collect()
    torch.cuda.empty_cache()
    comparison = {}
    baseline = case['method_count'] == 5
    seeds = (17,) if case['kind'] == 'objects' else SEEDS
    if baseline:
        comparison['3DGS'] = {v['name']: [root / '3dgs' / f"{v['name']}.pfm"] for v in views}
        scene_mean(case, '3DGS', comparison['3DGS'], views, root)
    for key, (label, *_) in OFFICIAL.items():
        print(f'  {label}', flush=True)
        comparison[label] = render_official(root, point, camera_path, views, key, compact_output)
        scene_mean(case, label, comparison[label], views, root)
    print('  GPS renderer', flush=True)
    comparison.update(render_gps(root, model, camera_path, views, seeds, baseline))
    for method in ('GPS', 'Ours') if baseline else ('Ours',):
        scene_mean(case, method, comparison[method], views, root, seeds)
    rows = []
    for view in views:
        name = view['name']
        comparison[REFERENCE] = {name: [root / 'reference' / f'{name}.pfm']}
        images = {method: str(comparison[method][name][0].with_suffix('.png')) for method in labels_for(case)}
        row = dict(name=case.get('display_name', case['name'].replace('_', ' ')), camera_index=view['camera_index'],
                   images=images)
        if case['kind'] == 'objects':
            row['framing_xyxy'], row['crop_xyxy'] = object_crop(images[REFERENCE], view, case)
        rows.append(row)
    save(manifest, rows)
    print(f'  {case["name"]} complete', flush=True)


def publish(cases, run):
    from publish_comparisons import publish_objects, publish_real

    for case in cases:
        source = run / case['kind'] / case['name'] / 'figure_inputs.json'
        if case['kind'] == 'real_scenes' and source.is_file():
            name, count = case['name'], case['method_count']
            destination = RESULTS / 'real_scene_comparisons' / f'cohort_next_{name}_dof16_{count}methods.png'
            if not destination.is_file():
                publish_real(name, read(source), destination)
    for group in sorted({c['group'] for c in cases if c['kind'] == 'objects'}):
        sources = [run / c['kind'] / c['name'] / 'figure_inputs.json' for c in cases if c.get('group') == group]
        if all(path.is_file() for path in sources):
            destination = RESULTS / 'blender_qualitative/method_comparison' / f'cohort_next_objects_group_{group:02d}_dof16_5methods.png'
            if not destination.is_file():
                publish_objects([read(path)[0] for path in sources], destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    cli.add_argument('--compact-output', action='store_true')
    cli.add_argument('--scene', action='append')
    cli.add_argument('--publish-only', action='store_true')
    args = cli.parse_args()
    cases = read(args.plan)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    figure_ready = (PROTOCOL / 'publish_comparisons.py').is_file()
    torch.set_num_threads(2)
    for case in cases if not args.publish_only else []:
        if args.scene and case['name'] not in args.scene:
            continue
        try:
            run_scene(case, args.run_dir, args.compact_output)
            if figure_ready:
                publish(cases, args.run_dir)
        except Exception:
            failures.append(case['name'])
            detail = traceback.format_exc()
            print(detail, file=sys.stderr, flush=True)
            with (args.run_dir / 'failures.log').open('a', encoding='utf-8') as log:
                log.write(f'{case["kind"]}/{case["name"]}\n{detail}\n')
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    if figure_ready and args.publish_only:
        publish(cases, args.run_dir)
    if failures:
        print(f'Incomplete: {", ".join(failures)}', flush=True)
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
