"""[Table 1, baseline adapter: DOF-GS] Render a fixed 3DGS checkpoint with the official DOF-GS renderer."""

import argparse
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import avg_pool2d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from reference.cameras import PinholeCamera, gps_camera, load_cameras_json
from reference.image_io import write_image_set, write_pfm
from reference.ply_io import GaussianScene, load_3dgs_ply


PIPE = SimpleNamespace(debug=False, compute_cov3D_python=False, convert_SHs_python=False)
KERNEL_SIZE = 0.1
WIDTH = 1920
SS = 2


def cuda_tensor(value):
    return torch.as_tensor(value, dtype=torch.float32, device='cuda').contiguous()


def official_model(scene):
    return SimpleNamespace(
        get_xyz=cuda_tensor(scene.means), get_opacity=cuda_tensor(scene.opacities[:, None]),
        get_rotation=cuda_tensor(scene.quats), get_scaling=cuda_tensor(scene.scales),
        get_features=cuda_tensor(scene.sh), active_sh_degree=scene.sh_degree,
    )


def official_camera(camera, supersampling, projection_matrix):
    width = camera.width * supersampling
    height = camera.height * supersampling
    fov_x = 2 * math.atan(camera.width / (2 * camera.fx))
    fov_y = 2 * math.atan(camera.height / (2 * camera.fy))
    view = cuda_tensor(camera.w2c.T)
    projection = cuda_tensor(projection_matrix(0.2, 10000.0, fov_x, fov_y).T)
    return SimpleNamespace(
        image_width=width, image_height=height, FoVx=fov_x, FoVy=fov_y,
        world_view_transform=view, full_proj_transform=view @ projection,
        camera_center=cuda_tensor(camera.c2w[:3, 3]),
    )


def render_at_aperture(render, camera, model, bg, focus, k_aperture):
    return render(
        camera, model, PIPE, bg, focal_distance=cuda_tensor([focus]),
        K_apert=cuda_tensor([k_aperture]), select_view=0, kernel_size=KERNEL_SIZE,
        band_limit=False,
    )


def image_chw_to_hwc(rgb):
    return rgb.permute(1, 2, 0).contiguous().cpu().numpy()


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def calibrate(render, projection_matrix, output):
    fixture = GaussianScene(
        means=np.array([[0, 0, 4]], np.float32), quats=np.array([[1, 0, 0, 0]], np.float32),
        scales=np.full((1, 3), 0.1, np.float32), opacities=np.array([0.8], np.float32),
        sh=np.full((1, 1, 3), 0.5 / 0.28209479177387814, np.float32), sh_degree=0,
    )
    model = official_model(fixture)
    background = cuda_tensor([0, 0, 0])
    camera = PinholeCamera(129, 129, 96, 96, 64.5, 64.5, np.eye(4))
    native = official_camera(camera, 1, projection_matrix)
    internal = official_camera(camera, SS, projection_matrix)
    zero = render_at_aperture(render, native, model, background, 2, 0)
    zero_other_focus = render_at_aperture(render, native, model, background, 8, 0)
    open_at_focus = render_at_aperture(render, native, model, background, 4, 2 * camera.fy * 0.2)
    variance = (camera.fy * 0.1 / 4) ** 2
    expected_peak = 0.8 * math.sqrt(variance**2 / ((variance + KERNEL_SIZE)**2 + 1e-6) + 1e-6)
    peak = zero['render'][0, 64, 64].item()
    zero_error = (zero['render'] - zero_other_focus['render']).abs().max().item()
    focus_error = (zero['render'] - open_at_focus['render']).abs().max().item()
    if zero_error != 0 or focus_error != 0 or abs(peak - expected_peak) > 5e-6:
        raise RuntimeError(f'Pinhole calibration failed: {peak=}, {expected_peak=}, {zero_error=}, {focus_error=}')

    report = {'zero_aperture_focus_invariance_max_abs': zero_error, 'in_focus_max_abs': focus_error,
              'pinhole_peak': peak, 'pinhole_expected_peak': expected_peak, 'coc_checks': []}
    write_image_set(str(output / 'zero_aperture'), image_chw_to_hwc(zero['render']))
    write_image_set(str(output / 'open_in_focus'), image_chw_to_hwc(open_at_focus['render']))
    for ss, view in ((1, native), (SS, internal)):
        k_aperture = 2 * camera.fy * ss * 0.2
        result = render_at_aperture(render, view, model, background, 2, k_aperture)
        row, col = view.image_height // 2, view.image_width // 2
        opacity = result['render'][0, row, col].item()  # White Gaussian on black.
        measured = result['coc_alpha'][0, row, col].item() / opacity
        expected = camera.fy * ss * 0.2 * abs(1 / 2 - 1 / 4)
        radius_growth = result['radii_diff'].item()
        if abs(measured - expected) > 5e-5 or radius_growth <= 0:
            raise RuntimeError(f'GPU single-Gaussian CoC calibration failed: {measured=}, {expected=}')
        report['coc_checks'].append({'supersampling': ss, 'expected_radius_px': expected,
                                     'observed_radius_px': measured, 'footprint_growth_px': radius_growth})
        write_image_set(str(output / f'out_of_focus_ss{ss}'), image_chw_to_hwc(result['render']))
    report['status'] = 'passed'
    write_json(output / 'calibration.json', report)
    print(json.dumps(report, indent=2), flush=True)


def render_samples(args, render, projection_matrix, commit):
    cameras = load_cameras_json(str(args.cameras))
    jobs = json.loads(args.jobs.read_text(encoding='utf-8'))['jobs']
    print(f'Loading {args.model}', flush=True)
    scene = load_3dgs_ply(str(args.model))
    num_points, sh_degree = len(scene), scene.sh_degree
    model = official_model(scene)
    del scene
    for job in jobs:
        sample = args.out / job['name']
        sample.mkdir(parents=True, exist_ok=True)
        ci = job['camera_index']
        cam = gps_camera(cameras[ci], WIDTH, size_from=cameras[0])
        lens = job['dof']
        if lens['coc_max_px'] != 0 or job.get('motion'):
            raise ValueError(f'Expected an unclamped DoF-only job: {job}')
        focus = lens['focus_distance']
        k_aperture = 2 * (cam.fy * SS) * lens['aperture_radius']
        view = official_camera(cam, SS, projection_matrix)
        config = dict(job, width=cam.width, height=cam.height, supersampling=SS,
                      internal_width=view.image_width, internal_height=view.image_height,
                      fy_output_px=cam.fy, K_apert=k_aperture, model=str(args.model),
                      camera_path=str(args.cameras), gaussian_count=num_points, sh_degree=sh_degree,
                      official_commit=commit, band_limit=False, kernel_size=KERNEL_SIZE,
                      tone_map='none', downsample='2x2 box average in 3DGS colour space',
                      rng='no random draws', gpu=torch.cuda.get_device_name())
        write_json(sample / 'official_config.json', config)
        print(f'{job["name"]}: {view.image_width} x {view.image_height}, F={focus:.9f}, K={k_aperture:.9f}', flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = render_at_aperture(render, view, model, cuda_tensor(job['background']), focus, k_aperture)
        rgb = result['render']
        downsampled = avg_pool2d(rgb[None], SS, SS)[0]
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        output = image_chw_to_hwc(downsampled)
        if output.shape != (cam.height, cam.width, 3) or not np.isfinite(output).all() or output.max() < 0.01:
            raise RuntimeError(f'Invalid RGB result for {job["name"]}')
        if not args.compact_output:
            write_pfm(str(sample / 'official_internal.pfm'), image_chw_to_hwc(rgb))
        write_image_set(str(sample / 'official_dofgs'), output)
        status = {'status': 'ok', 'render_seconds': seconds,
                  'peak_torch_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2}
        write_json(sample / 'official_status.json', status)
        print(f'{job["name"]}: {status}', flush=True)
        del rgb, downsampled, result


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--official', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--calibrate', action='store_true')
    cli.add_argument('--jobs', type=Path)
    cli.add_argument('--model', type=Path)
    cli.add_argument('--cameras', type=Path)
    cli.add_argument('--compact-output', action='store_true', help='Skip the supersampled diagnostic PFM.')
    args = cli.parse_args()
    if not args.calibrate and not all((args.jobs, args.model, args.cameras)):
        cli.error('Specifying --jobs, --model and --cameras is required for scene rendering')
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.official.resolve()))
    from src.model_dofgs.renderer import render
    from src.utils.graphics_utils import getProjectionMatrix

    commit = (args.official / 'UPSTREAM_COMMIT').read_text().strip()
    print(f'Official DOF-GS {commit}, torch {torch.__version__}, CUDA {torch.version.cuda}', flush=True)
    if args.calibrate:
        calibrate(render, getProjectionMatrix, args.out)
    else:
        render_samples(args, render, getProjectionMatrix, commit)


if __name__ == '__main__':
    main()
