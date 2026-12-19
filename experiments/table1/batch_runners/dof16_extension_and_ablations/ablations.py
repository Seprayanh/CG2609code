"""[Tables 1-3, balanced extension cohort] Paired sampling and GPU ablations on the same cameras as the method table."""
from collections import defaultdict
import math
from statistics import mean

import numpy as np
import torch

from extension import HERE, MODELS, POINT, WORK, cohort, compact_case, import_historical, read, save

SAMPLING = import_historical('sampling')
GPU = import_historical('gpu')
TEMPLATE = read(GPU.TEMPLATE)['jobs'][0]
FIELDS = SAMPLING.FIELDS
MODES = SAMPLING.MODES


def inputs(case):
    model = MODELS / case['kind'] / case['name']
    root = WORK / case['kind'] / case['name']
    assert (root / 'figure_inputs.json').is_file(), case['name']
    views = read(root / 'jobs_dof16.json')['jobs']
    assert [v['camera_index'] for v in views] == [v['camera_index'] for v in case['views']]
    return model, model / 'cameras.json', root, views


def crop_for(view, case):
    if case['kind'] == 'objects':
        bounds = case['crop_fraction']
    else:
        x, y = view['focus_selection']['anchor_uv']
        bounds = (max(0, x-.19), max(0, y-.19), min(1, x+.19), min(1, y+.19))
    return [round(value * view[key]) for value, key in zip(bounds, ('width', 'height', 'width', 'height'))]


def make_joint(view, cameras):
    camera = cohort.gps_camera(cameras[view['camera_index']], view['width'], size_from=cameras[0])
    delta = 32 * view['dof']['focus_distance'] / camera.fx
    position = camera.c2w[:3, 3] + delta * camera.c2w[:3, 0]
    motion = dict(shutter_open_camera=dict(position=position.tolist(),
                                          rotation=camera.c2w[:3, :3].tolist()), motion_max_px=0)
    return dict(view, name=view['name']+'_mbcam32', motion=motion,
                reference=dict(samples=512, sampler='sobol', seed=0))


def joint_reference(folder, view, cameras, scene, backend):
    for samples in (512, 1024, 2048, 4096):
        ref, checkpoints = cohort.render_job(scene, backend, view, cameras, cohort.WIDTH, samples,
            sampler='sobol', seed=0, batch=2, checkpoints=(samples//2,), background=tuple(view['background']))
        delta = float(cohort.psnr(checkpoints[samples//2], ref))
        print(f'  {view["name"]}: {samples} samples, convergence {delta:.3f} dB', flush=True)
        if delta >= 40:
            metadata = dict(samples=samples, sampler='sobol_3d', seed=0,
                            checkpoint_psnr=delta if math.isfinite(delta) else None,
                            convergence_identical=math.isinf(delta), job=view)
            save(folder / 'joint_reference.json', metadata)
            return np.clip(ref, 0, 1), metadata
    raise ValueError(f'Joint reference did not reach 40 dB at {samples} samples')


def sampling_view(case, model, camera_file, root, view, cameras, scene, backend):
    folder = root / 'sampling' / view['name']
    folder.mkdir(parents=True, exist_ok=True)
    evidence = folder / 'scores.json'
    if evidence.exists():
        compact_case(folder, keep_sampling_inputs=False)
        return read(evidence)
    seeds = cohort.SEEDS if case['kind'] == 'real_scenes' else (17,)
    joint = make_joint(view, cameras)
    dof = SAMPLING.unit_rgb(root / 'reference' / (view['name']+'.pfm'), view)
    both, audit = joint_reference(folder, joint, cameras, scene, backend)
    torch.cuda.empty_cache()
    crop = crop_for(view, case)
    x0, y0, x1, y1 = crop
    region = np.s_[y0:y1, x0:x1]
    configs = {}
    for mode, (order, sampler) in MODES.items():
        for seed in seeds:
            for count in (16, 64):
                configs[mode, seed, count] = dict(TEMPLATE, name=f'{mode}_s{seed}_f{count}',
                    frames=count, seed=seed, interleave=order, frame_sampler=sampler,
                    camera_index=view['camera_index'], dof=view['dof'], background=view['background'],
                    profile_stages=False, save_png=False)
                if mode == 'S4':
                    configs[mode, seed, count]['motion'] = joint['motion']
    save(folder / 'jobs.json', {'jobs': list(configs.values())}, freeze=True)
    pending = [j for j in configs.values() if not all(
        (folder / (j['name']+ext)).is_file() for ext in ('.pfm', '.json'))]
    if pending:
        save(folder / 'pending.json', {'jobs': pending})
        cohort.invoke([cohort.ENV, 'gps', cohort.GPS, '--model-path', model, '--camera-path', camera_file,
                       '--set-target-width', str(cohort.WIDTH), '--samples-per-pixel', '1',
                       '--supersampling-factor', '2', '--jobs', folder / 'pending.json',
                       '--out-dir', folder], folder / 'gps.log')

    result = dict(crop_xyxy=crop, joint_reference=audit, scores={})
    low_tiles, error_tiles = [SAMPLING.array_image(dof[region])], [None]
    for mode in MODES:
        result['scores'][mode] = {}
        ref = both if mode == 'S4' else dof
        for seed in seeds:
            path16, path64 = [folder / (configs[mode, seed, n]['name']+'.pfm') for n in (16, 64)]
            p16 = SAMPLING.verify_report(path16, view, mode, 16, seed)
            p64 = SAMPLING.verify_report(path64, view, mode, 64, seed)
            assert p64['frame_seeds'][:16] == p16['frame_seeds']
            low, high = [SAMPLING.unit_rgb(path, view) for path in (path16, path64)]
            full = cohort.metrics.compare(high, ref)
            scores = dict(psnr_at_16=cohort.metrics.psnr(low.astype(np.float64), ref),
                          psnr_at_64=full['psnr'], ssim_at_64=full['ssim'], lpips_at_64=full['lpips'],
                          flip_at_64=full['flip'],
                          crop_rmse_at_64=cohort.metrics.crop_metrics(high, ref, crop)['rmse'])
            if not all(np.isfinite(x) for x in scores.values()):
                raise ValueError(f'Nonfinite sampling metric for {view["name"]}/{mode}/{seed}')
            result['scores'][mode][str(seed)] = scores
            if seed == 17:
                if mode == 'S4':
                    tag = f'c{view["camera_index"]:03d}'
                    SAMPLING.make_grid(folder / 'joint.png', case['display_name'],
                        ('S4 · 16 frames', 'S4 · 64 frames', 'Joint reference', 'Error · 0–0.10'),
                        [(tag, [SAMPLING.array_image(low), SAMPLING.array_image(high),
                                SAMPLING.array_image(ref),
                                SAMPLING.array_image(np.abs(low-ref).mean(axis=2), error=True)])])
                else:
                    low_tiles.append(SAMPLING.array_image(low[region]))
                    error_tiles.append(SAMPLING.array_image(np.abs(low-ref)[region].mean(axis=2), error=True))
    SAMPLING.make_grid(folder / 'sampling.png', case['display_name']+' · 16 frames · Seed 17',
        ('Thin-lens reference', 'S1', 'S2', 'S3'),
        [(f'c{view["camera_index"]:03d}', low_tiles), ('Error', error_tiles)])
    save(evidence, result)
    compact_case(folder, keep_sampling_inputs=False)
    return result


def run_sampling(case):
    model, camera_file, root, views = inputs(case)
    output = root / 'sampling_mean.json'
    if output.is_file():
        compact_case(root, keep_sampling_inputs=False)
        return
    cameras = cohort.load_cameras_json(str(camera_file))
    scene = cohort.load_3dgs_ply(str(model / POINT))
    backend = cohort.GsplatBackend(scene)
    bundle = [sampling_view(case, model, camera_file, root, view, cameras, scene, backend) for view in views]
    methods = {}
    for mode in MODES:
        seeds = bundle[0]['scores'][mode].keys()
        by_seed = {s: SAMPLING.mean_fields(row['scores'][mode][s] for row in bundle) for s in seeds}
        methods[mode] = dict(mean=SAMPLING.mean_fields(by_seed.values()), mean_by_seed_over_views=by_seed)
    save(output, dict(scene=case['name'], view_count=len(views), methods=methods))
    compact_case(root, keep_sampling_inputs=False)


def run_gpu(case):
    model, camera_file, root, views = inputs(case)
    output = root / 'gpu_mean.json'
    if output.is_file():
        compact_case(root, keep_sampling_inputs=False)
        return
    folder = root / 'gpu_ablation'
    folder.mkdir(exist_ok=True)
    views = [dict(v, scene=case['name']) for v in views]
    resources, records = {}, defaultdict(list)
    for variant in GPU.VARIANTS:
        jobs = [dict(TEMPLATE, name=v['name'], camera_index=v['camera_index'], frames=64, seed=17,
                     interleave=2, frame_sampler=GPU.SAMPLER, dof=v['dof'], background=v['background'],
                     interleave_compaction=variant != 'G3', save_png=False) for v in views]
        out = folder / variant
        GPU.render(out, model, camera_file, jobs, variant)
        resources[variant] = GPU.resources(out)
        for view in views:
            score = GPU.compare_view(folder, view, variant)
            report = read(out / (view['name']+'.json'))
            score['gpu_ms_median'] = report['gpu_ms_median']
            records[variant].append(score)
    means = {}
    for variant, rows in records.items():
        means[variant] = dict(GPU.aggregate(rows),
                              mean_differing_pixels=mean(r['differing_pixels'] for r in rows),
                              byte_match_rate=mean(r['pfm_byte_identical'] for r in rows),
                              mean_gpu_ms_median=mean(r['gpu_ms_median'] for r in rows),
                              mean_view_max=mean(r['max_absolute_pixel_difference'] for r in rows),
                              resources=resources[variant])
    save(folder / 'comparison.json', records)
    save(output, dict(scene=case['name'], binary_sha256=GPU.sha(GPU.BINARY), variants=means))
    compact_case(root, keep_sampling_inputs=False)

