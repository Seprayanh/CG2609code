"""[Tables 1-2, early-cohort protocol] Check the selected focal planes against rendered surface depths and refine when needed."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from gsplat import rasterization

from prepare_cohort_references import N_LENS, SEED, report_for, read_json, save_json, write_index


SUBJECT_ANCHORS = {
    ('truck', 171): (0.50, 0.52),
    ('truck', 131): (0.30, 0.57),
    ('truck', 65): (0.33, 0.51),
    ('garden', 38): (0.51, 0.44),
    ('garden', 0): (0.51, 0.39),
    ('garden', 77): (0.47, 0.34),
    ('train', 173): (0.67, 0.52),
    ('stump', 97): (0.70, 0.47),
    ('treehill', 36): (0.56, 0.47),
    ('bonsai', 183): (0.55, 0.32),
    ('bonsai', 0): (0.58, 0.29),
    ('room', 195): (0.54, 0.12),
    ('room', 0): (0.31, 0.31),
    ('drjohnson', 124): (0.73, 0.58),
    ('playroom', 58): (0.48, 0.69),
}


def surface_depth(backend, cam, anchor, quantile, near, far):
    def on_gpu(values):
        return torch.as_tensor(values, dtype=torch.float32, device=backend.device)

    with torch.no_grad():
        depth, alpha, _ = rasterization(
            backend.means, backend.quats, backend.scales, backend.opacities, backend.sh,
            on_gpu(cam.w2c[None]), on_gpu(cam.K[None]), cam.width, cam.height,
            sh_degree=backend.scene.sh_degree, near_plane=near, far_plane=far,
            render_mode='ED', eps2d=0.3, rasterize_mode='classic',
        )
    depth = depth[0, ..., 0].cpu().numpy()
    alpha = alpha[0, ..., 0].cpu().numpy()
    dx = (np.arange(cam.width) + 0.5) / cam.width - anchor[0]
    dy = (np.arange(cam.height) + 0.5) / cam.height - anchor[1]
    r2 = dx[None, :]**2 + dy[:, None]**2
    for radius in (0.075, 0.15, 0.30):
        valid = (r2 < radius**2) & (alpha >= 0.70) & np.isfinite(depth) & (depth > near)
        if np.count_nonzero(valid) >= 25:
            weights = alpha[valid] * np.exp(-2 * r2[valid] / radius**2)
            return quantile(depth[valid], weights, 0.5)
    return None


def refine_scene(entry, args, graphics):
    scene = entry['name']
    if scene == 'bicycle':
        return
    src = args.project/'data/models'/scene
    destination = args.run/scene
    manifest = destination/'jobs_dof16.json'
    jobs = read_json(manifest)['jobs']
    paths = [destination/job['name']/'reference_config.json' for job in jobs]
    records = [read_json(path) for path in paths]
    if all('focus_selection' in record for record in records):
        # A restart can occur after updating the last image but before rewriting the manifest.
        for job, record in zip(jobs, records):
            job.update(dof=record['dof'], focus_selection=record['focus_selection'])
        save_json(manifest, {'jobs': jobs})
        return
    cams = graphics.load_cameras_json(str(src/'cameras.json'))
    model = graphics.load_3dgs_ply(str(src/'point_cloud/iteration_30000/point_cloud.ply'))
    backend = graphics.GsplatBackend(model)
    for job, record, path in zip(jobs, records, paths):
        if 'focus_selection' in record:
            job.update(dof=record['dof'], focus_selection=record['focus_selection'])
            continue
        idx = job['camera_index']
        preview = graphics.gps_camera(cams[idx], 320, size_from=cams[0])
        anchor = SUBJECT_ANCHORS.get((scene, idx), (0.5, 0.5))
        focus = surface_depth(backend, preview, anchor, graphics.weighted_quantile,
                              graphics.NEAR_PLANE, graphics.FAR_PLANE)
        prior = job['dof']['focus_distance']
        coc = job['fy_pixels'] * job['dof']['aperture_radius'] * abs(1/focus - 1/prior) if focus else None
        keep = coc is None or coc <= 2.0
        audit = dict(anchor_uv=list(anchor), method='alpha-weighted visible surface depth',
                     surface_depth=focus, original_focus_distance=prior,
                     original_coc_radius_on_surface_px=coc, refined=not keep)
        job['focus_selection'] = audit
        if keep:
            record['focus_selection'] = audit
            save_json(path, record)
            print(f'{job["name"]}: initial focus retained, subject CoC {coc}', flush=True)
            continue
        print(f'{job["name"]}: focus {prior:.4f} -> {focus:.4f}, subject CoC {coc:.1f} px', flush=True)
        job['dof']['focus_distance'] = focus
        job['dof']['aperture_radius'] = 16*focus/(job['fy_pixels']*(1-1/3))
        settings = dict(sampler='sobol', seed=SEED, checkpoints=(128,), background=tuple(job['background']))
        mean, checkpoints = graphics.render_job(model, backend, job, cams, job['width'],
                                                N_LENS, batch=args.batch, **settings)
        if mean.shape != (job['height'], job['width'], 3) or not np.isfinite(mean).all():
            raise ValueError(f'Invalid output from {job["name"]}')
        stage = path.parent/'focus-stage'
        stage.mkdir(exist_ok=True)
        graphics.write_image_set(str(stage/'reference'), mean)
        graphics.write_pfm(str(stage/'reference_n128.pfm'), checkpoints[128])
        updated = report_for(job, graphics.psnr(checkpoints[128], mean), 'locally rendered', args.run)
        for name in ('reference.pfm', 'reference.png', 'reference_n128.pfm'):
            (stage/name).replace(path.parent/name)
        stage.rmdir()
        save_json(path, updated)
        del mean, checkpoints
    save_json(manifest, {'jobs': jobs})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('project', 'cohort', 'run'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--scenes', nargs='+')
    cli.add_argument('--batch', default=2, type=int)
    args = cli.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from types import SimpleNamespace
    from eval.make_jobs import weighted_quantile
    from reference.cameras import gps_camera, load_cameras_json
    from reference.image_io import write_image_set, write_pfm
    from reference.ply_io import load_3dgs_ply
    from reference.rasterize import GsplatBackend, NEAR_PLANE, FAR_PLANE
    from reference.render_reference import psnr, render_job
    graphics = SimpleNamespace(**{key: value for key, value in locals().items()
                                  if callable(value) or key in ('NEAR_PLANE', 'FAR_PLANE')})
    torch.set_num_threads(2)
    cohort = read_json(args.cohort)
    failed = []
    for entry in cohort:
        if args.scenes and entry['name'] not in args.scenes:
            continue
        try:
            refine_scene(entry, args, graphics)
        except Exception as error:
            print(f'{entry["name"]}: {type(error).__name__}: {error}', flush=True)
            failed.append(entry['name'])
        torch.cuda.empty_cache()
    write_index(args, cohort)
    raise SystemExit(bool(failed))


if __name__ == '__main__':
    main()

