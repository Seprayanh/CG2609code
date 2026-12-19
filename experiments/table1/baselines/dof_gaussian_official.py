"""[Table 1, baseline adapter: DoF-Gaussian] Evaluate the official DoF-Gaussian RGB/depth and scatter renderers on a fixed 3DGS scene."""

import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cupy
import numpy as np
import torch
from torch.nn.functional import avg_pool2d

from dofgs_official import (
    PIPE, SS, WIDTH, cuda_tensor, image_chw_to_hwc, official_camera, write_json,
)
from reference.cameras import PinholeCamera, gps_camera, load_cameras_json
from reference.image_io import read_pfm, write_image_set, write_pfm
from reference.ply_io import GaussianScene, load_3dgs_ply


GAMMA = 2  # Explicit setting in the upstream train.py call to render_bokeh.


def official_model(scene):
    # The shared 3DGS checkpoint has no DoF-Gaussian 3D-filter field.
    return SimpleNamespace(
        get_xyz=cuda_tensor(scene.means), get_rotation=cuda_tensor(scene.quats),
        get_features=cuda_tensor(scene.sh), active_sh_degree=scene.sh_degree,
        get_scaling_n_opacity_with_3D_filter=(cuda_tensor(scene.scales), cuda_tensor(scene.opacities[:, None])),
    )


def depth_and_disparity(package):
    alpha = package['mask']
    depth = package['depth'] / alpha
    valid = (alpha > 0) & torch.isfinite(depth) & (depth > 0)
    depth = torch.where(valid, depth, 0.0)
    # A ray without a rasterized surface has zero disparity (background at infinity).
    disparity = torch.where(valid, depth.reciprocal(), 0.0)
    return depth, disparity, valid


def signed_defocus(disparity, focus, aperture, focal_pixels):
    return (disparity - 1 / focus) * (focal_pixels * aperture)


def scatter_image(scatter, rgb, defocus):
    stable_rgb = torch.where(rgb != 0, rgb, 1e-5)
    image = stable_rgb[None].contiguous().pow(GAMMA)
    radius = defocus[None].contiguous()
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        return scatter(image, radius)[0].pow(1 / GAMMA)


def calibrate(render, projection, scatter, output):
    model = official_model(GaussianScene(
        means=np.array([[0, 0, 4]], np.float32), quats=np.array([[1, 0, 0, 0]], np.float32),
        scales=np.full((1, 3), 0.1, np.float32), opacities=np.array([0.8], np.float32),
        sh=np.full((1, 1, 3), 0.5 / 0.28209479177387814, np.float32), sh_degree=0,
    ))
    cam = PinholeCamera(129, 129, 96, 96, 64.5, 64.5, np.eye(4))
    view = official_camera(cam, 1, projection)
    package = render(view, model, PIPE, cuda_tensor([0, 0, 0]))
    depth, disparity, valid = depth_and_disparity(package)
    center_depth = depth[0, 64, 64].item()
    center_rgb = package['render'][0, 64, 64].item()
    center_alpha = package['mask'][0, 64, 64].item()
    focus_coc = signed_defocus(disparity, 4, 0.25, 96)[0, 64, 64].item()
    if (not valid[0, 64, 64] or abs(center_depth - 4) > 1e-4 or abs(focus_coc) > 5e-5
            or center_alpha <= 0 or abs(center_rgb - center_alpha) > 1e-6):
        raise RuntimeError(f'RGB/depth/focus fixture failed: {center_depth=}, {center_rgb=}, {center_alpha=}, {focus_coc=}')

    smooth = torch.linspace(0.15, 0.85, 129, device='cuda').expand(3, 129, 129).contiguous()
    zero = torch.zeros((1, 129, 129), device='cuda')
    zero_output = scatter_image(scatter, smooth, zero)
    zero_delta = (smooth - zero_output).abs().max().item()
    if zero_delta > 2e-4 or not torch.isfinite(zero_output).all():
        raise RuntimeError(f'Zero-aperture scatter failed: {zero_delta=}')

    flat = cuda_tensor([0.2, 0.45, 0.8])[:, None, None].expand(3, 129, 129).contiguous()
    impulse = torch.zeros_like(flat)
    impulse[:, 64, 64] = 1.0
    radius_checks = []
    for scale in (1, SS):
        # z=2 and F=4 yield radii 6 and 12 pixels at 1x and 2x intrinsics.
        radius = signed_defocus(torch.full_like(zero, 0.5), 4, 0.25, 96 * scale)
        result = scatter_image(scatter, impulse, radius)
        constant_delta = (scatter_image(scatter, flat, radius) - flat).abs().max().item()
        peak = result[0, 64, 64].item()
        measured = (result[0, 64, 64:] >= (peak * 2 ** (-1 / GAMMA) - 1e-6)).nonzero()[-1].item()
        expected = 6 * scale
        if radius[0, 64, 64].item() != expected or measured != expected or constant_delta > 2e-5:
            raise RuntimeError(f'Signed CoC/gamma scatter fixture failed: {measured=}, {expected=}, {constant_delta=}')
        radius_checks.append({'supersampling': scale, 'expected_radius_px': expected,
                              'measured_half_weight_radius_px': measured,
                              'constant_colour_max_abs': constant_delta})
        write_image_set(str(output / f'scatter_impulse_ss{scale}'), image_chw_to_hwc(result))

    write_image_set(str(output / 'zero_aperture'), image_chw_to_hwc(zero_output))
    write_image_set(str(output / 'rgb_fixture'), image_chw_to_hwc(package['render']))
    write_pfm(output / 'normalized_depth.pfm', depth[0].cpu().numpy())
    report = {'status': 'passed', 'fixture_expected_depth': 4, 'fixture_camera_z': center_depth,
              'fixture_rgb': center_rgb, 'fixture_alpha': center_alpha, 'in_focus_signed_coc_px': focus_coc,
              'zero_aperture_max_abs': zero_delta, 'gamma': GAMMA, 'radius_checks': radius_checks}
    write_json(output / 'calibration.json', report)
    print(json.dumps(report, indent=2), flush=True)


def rasterize_samples(args, jobs, render, projection, commit):
    cameras = load_cameras_json(str(args.cameras))
    scene = load_3dgs_ply(str(args.model))
    print(f'Loaded {len(scene)} Gaussians, SH degree {scene.sh_degree}', flush=True)
    count, degree = len(scene), scene.sh_degree
    model = official_model(scene)
    del scene
    for job in jobs:
        lens = job['dof']
        if lens['coc_max_px'] != 0 or job.get('motion'):
            raise ValueError(f'Expected an unclamped DoF-only job: {job}')
        sample = args.out / job['name']
        sample.mkdir(parents=True, exist_ok=True)
        cam = gps_camera(cameras[job['camera_index']], WIDTH, size_from=cameras[0])
        view = official_camera(cam, SS, projection)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        package = render(view, model, PIPE, cuda_tensor(job['background']))
        rgb = package['render']
        depth, disparity, valid = depth_and_disparity(package)
        coc = signed_defocus(disparity, lens['focus_distance'], lens['aperture_radius'], cam.fy * SS)
        if not torch.isfinite(rgb).all() or not torch.isfinite(coc).all() or not valid.any():
            raise RuntimeError(f'Invalid rasterization for {job["name"]}')
        seconds = time.perf_counter() - started
        write_pfm(sample / 'pinhole_internal.pfm', image_chw_to_hwc(rgb))
        if not args.compact_output:
            write_image_set(str(sample / 'pinhole'), image_chw_to_hwc(avg_pool2d(rgb[None], SS, SS)[0]))
            write_pfm(sample / 'depth_internal.pfm', depth[0].cpu().numpy())
            write_pfm(sample / 'alpha_internal.pfm', package['mask'][0].cpu().numpy())
        radius = coc[0].cpu().numpy()
        write_pfm(sample / 'signed_coc_internal.pfm', radius)
        q = np.quantile(np.abs(radius), [0.5, 0.95, 0.99, 0.999, 1])
        config = dict(job, model=str(args.model), camera_path=str(args.cameras), gaussian_count=count,
                      sh_degree=degree, official_commit=commit, width=cam.width, height=cam.height,
                      internal_width=view.image_width, internal_height=view.image_height, supersampling=SS,
                      focal_y_internal_px=cam.fy * SS, scatter='official ModuleRenderScatter, circular kernel',
                      gamma=GAMMA, zero_rgb_epsilon=1e-5, depth='official rendered D / alpha',
                      missing_depth='infinite background; zero disparity',
                      coc='fy_internal * aperture_radius * (1 / depth - 1 / focus_distance)',
                      downsample='2x2 box average after inverse gamma in 3DGS colour space',
                      filter_3d='identity for the shared checkpoint', rng='no random draws',
                      gpu=torch.cuda.get_device_name())
        write_json(sample / 'official_config.json', config)
        write_json(sample / 'rasterization_status.json', {'status': 'ok', 'seconds': seconds,
                   'peak_torch_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
                   'missing_depth_pixels': valid.numel() - int(valid.sum().item()),
                   'absolute_coc_internal_px': dict(zip(('p50', 'p95', 'p99', 'p99_9', 'max'), q.tolist()))})
        print(f'{job["name"]}: {view.image_width} x {view.image_height}, CoC p50/p95/p99/p99.9/max {q.tolist()}', flush=True)
        del package, rgb, depth, disparity, valid, coc


def scatter_samples(args, jobs, scatter):
    for job in jobs:
        sample = args.out / job['name']
        rgb = cuda_tensor(read_pfm(sample / 'pinhole_internal.pfm').transpose(2, 0, 1))
        defocus = cuda_tensor(read_pfm(sample / 'signed_coc_internal.pfm')[None])
        print(f'{job["name"]}: starting official scatter at {rgb.shape[2]} x {rgb.shape[1]}', flush=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        rendered = scatter_image(scatter, rgb, defocus)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if not torch.isfinite(rendered).all() or rendered.max().item() < 0.01:
            raise RuntimeError(f'Invalid scatter output for {job["name"]}')
        if not args.compact_output:
            write_pfm(sample / 'official_internal.pfm', image_chw_to_hwc(rendered))
        write_image_set(str(sample / 'official_dof_gaussian'), image_chw_to_hwc(avg_pool2d(rendered[None], SS, SS)[0]))
        write_json(sample / 'official_status.json', {'status': 'ok', 'scatter_seconds': elapsed,
                   'peak_torch_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2})
        print(f'{job["name"]}: official scatter finished in {elapsed:.3f} s', flush=True)
        del rgb, defocus, rendered


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step', choices=('calibrate', 'rasterize', 'scatter'))
    cli.add_argument('--official', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--jobs', type=Path)
    cli.add_argument('--model', type=Path)
    cli.add_argument('--cameras', type=Path)
    cli.add_argument('--camera', type=int)
    cli.add_argument('--compact-output', action='store_true',
                     help='Keep the inputs to scatter and final color, omitting diagnostic images.')
    args = cli.parse_args()
    if args.step != 'calibrate' and not args.jobs:
        cli.error('--jobs is required for scene rendering')
    if args.step == 'rasterize' and not (args.model and args.cameras):
        cli.error('--model and --cameras are required for rasterization')
    args.out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.official.resolve()))
    from bokeh_renderer.scatter import ModuleRenderScatter
    from gaussian_renderer import render
    from utils.graphics_utils import getProjectionMatrix

    commit = (args.official / 'UPSTREAM_COMMIT').read_text().strip()
    print(f'Official DoF-Gaussian {commit}, torch {torch.__version__}, CUDA {torch.version.cuda}, CuPy {cupy.__version__}', flush=True)
    if args.step == 'calibrate':
        calibrate(render, getProjectionMatrix, ModuleRenderScatter().cuda(), args.out)
        return
    jobs = json.loads(args.jobs.read_text(encoding='utf-8'))['jobs']
    if args.camera is not None:
        jobs = [job for job in jobs if job['camera_index'] == args.camera]
        if not jobs:
            cli.error('The requested camera is missing from the manifest')
    if args.step == 'rasterize':
        rasterize_samples(args, jobs, render, getProjectionMatrix, commit)
    else:
        scatter_samples(args, jobs, ModuleRenderScatter().cuda())


if __name__ == '__main__':
    main()
