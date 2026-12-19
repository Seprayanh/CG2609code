"""[Tables 1-2, early-cohort protocol] Evaluate S1–S4 using paired references and archive scene-level metrics and example figures."""
import os
import argparse
from collections import defaultdict
import math
from pathlib import Path
import shutil
from statistics import mean, stdev

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_sampling import DOF, MODES, PROJECT, RUN, SCENES, SEEDS, load, save
from eval import metrics
from reference.image_io import read_pfm
from reference.render_reference import job_camera, open_c2w
from reference.cameras import load_cameras_json

FIELDS = ('psnr_at_16','psnr_at_64','ssim_at_64','lpips_at_64','flip_at_64','crop_rmse_at_64')
OUTPUT = PROJECT/'results/dof16/sampling_ablation_s1_s4'
FONT = os.path.join(os.environ.get('SCPS_FONT_DIR', '/mnt/c/Windows/Fonts'), 'arial.ttf')
FONT_BOLD = os.path.join(os.environ.get('SCPS_FONT_DIR', '/mnt/c/Windows/Fonts'), 'arialbd.ttf')
ERROR_MAX = 0.10


def unit_rgb(path, view):
    array = read_pfm(path)
    if array.shape != (view['height'],view['width'],3) or not np.isfinite(array).all():
        raise ValueError(f'Wrong RGB shape or nonfinite output: {path}')
    return np.clip(array,0,1)


def mean_fields(items):
    items = tuple(items)
    return {name:mean(row[name] for row in items) for name in FIELDS}


def std_fields(items):
    return {name:stdev(row[name] for row in items) for name in FIELDS}


def verify_report(path, view, mode, frames, seed):
    report = load(path.with_suffix('.json'))
    order,sampler = MODES[mode]
    expected = dict(camera_index=view['camera_index'],frames=frames,run_seed=seed,
                    interleave=order,frame_sampler=sampler,method='interleaved',
                    supersampling_factor=2,samples_per_pixel=1,warmup_frames=4,
                    occlusion_culling=False,hierarchical_culling=False,reduce_point_count=True,compacted_kernel=order>1)
    for key,value in expected.items():
        if report[key] != value:
            raise ValueError(f'{path.name} echoed {key}={report[key]} instead of {value}')
    effects=report['effects']
    if not effects['dof_enabled'] or effects['camera_motion_blur'] != (mode=='S4') or effects['object_motion']:
        raise ValueError(f'Wrong lens/motion mode for {path}')
    if effects['coc_max_px'] != 0 or effects['motion_max_px'] != 0:
        raise ValueError(f'Unexpected blur clamp for {path}')
    for key in ('focus_distance','aperture_radius'):
        if not math.isclose(effects[key],view['dof'][key],rel_tol=1e-6):
            raise ValueError(f'Wrong {key} for {path}')
    return report


def array_image(array, error=False):
    if error:
        return Image.fromarray(np.rint(np.clip(array/ERROR_MAX,0,1)*255).astype(np.uint8)).convert('RGB')
    return Image.fromarray(np.rint(np.clip(array,0,1)*255).astype(np.uint8), 'RGB')


def make_grid(path, title, columns, rows):
    label, width, height, gap = 70,330,220,10
    margin, top = 18,72
    canvas = Image.new('RGB',(2*margin+label+len(columns)*(width+gap)-gap, top+len(rows)*(height+gap)+margin),'white')
    draw = ImageDraw.Draw(canvas)
    bold=ImageFont.truetype(FONT_BOLD,20)
    body=ImageFont.truetype(FONT,15)
    draw.text((margin,13),title,fill='#18242f',font=bold)
    for i,column in enumerate(columns):
        draw.text((margin+label+i*(width+gap)+width/2,51),column,anchor='mm',font=body,fill='#18242f')
    for i,(tag,images) in enumerate(rows):
        y=top+i*(height+gap)
        draw.text((margin,y+height/2),tag,font=body,anchor='lm',fill='#18242f')
        for j,tile in enumerate(images):
            if tile is None:
                continue
            tile.thumbnail((width,height),Image.Resampling.LANCZOS)
            x=margin+label+j*(width+gap)
            canvas.paste(tile,(x+(width-tile.width)//2,y+(height-tile.height)//2))
    canvas.save(path,optimize=True)
    with Image.open(path) as verification:
        verification.verify()


def score(scene, crop_table, reference_audit):
    root=RUN/scene
    views=load(root/'jobs_dof16.json')['jobs']
    joint=load(root/'jobs_joint_ref.json')['jobs']
    cameras=load_cameras_json(load(root/'inputs.json')['cameras'])
    reuse=load(root/'s3_f64_reuse.json')
    per_seed=defaultdict(list)
    grids_dof,grids_joint=[],[]
    for view,joint_view in zip(views,joint):
        name=view['name']
        x0,y0,x1,y1=crop_table[name]
        if not (0<=x0<x1<=view['width'] and 0<=y0<y1<=view['height']):
            raise ValueError(f'Invalid fixed foreground region for {name}')
        region=(slice(y0,y1),slice(x0,x1))
        tag=f'c{view["camera_index"]:03d}'
        s4_meta=load(root/'joint_ref'/f'{joint_view["name"]}_selected.json')
        cam=job_camera(joint_view,cameras,view['width'])
        opened=open_c2w(joint_view,cameras,cam)
        local_move=cam.c2w[:3,:3].T@(opened[:3,3]-cam.c2w[:3,3])
        assert np.allclose(opened[:3,:3],cam.c2w[:3,:3])
        assert np.allclose(local_move,[32*view['dof']['focus_distance']/cam.fx,0,0])
        assert s4_meta['samples'] >= 512 and s4_meta['checkpoint_psnr'] >= 40
        reference_audit[name]=s4_meta
        dof=unit_rgb(DOF/scene/name/'reference.pfm',view)
        both=unit_rgb(Path(s4_meta['path']),view)
        crops=[array_image(dof[region])]
        errors=[None]
        for mode in MODES:
            ref=both if mode=='S4' else dof
            for seed in SEEDS:
                first=f'{name}_{mode}_s{seed}_f16'
                last=f'{name}_{mode}_s{seed}_f64'
                low_path=root/'gps'/f'{first}.pfm'
                high_path=Path(reuse[last]).with_suffix('.pfm') if last in reuse else root/'gps'/f'{last}.pfm'
                low_echo=verify_report(low_path,view,mode,16,seed)
                high_echo=verify_report(high_path,view,mode,64,seed)
                if high_echo['frame_seeds'][:16] != low_echo['frame_seeds']:
                    raise ValueError(f'Frame seeds differ between 16 and 64 frames for {name} {mode} {seed}')
                low=unit_rgb(low_path,view)
                high=unit_rgb(high_path,view)
                full=metrics.compare(high,ref)
                pair=dict(psnr_at_16=metrics.psnr(low.astype(np.float64),ref.astype(np.float64)),
                          psnr_at_64=full['psnr'],ssim_at_64=full['ssim'],lpips_at_64=full['lpips'],
                          flip_at_64=full['flip'],crop_rmse_at_64=metrics.crop_metrics(high,ref,crop_table[name])['rmse'])
                if any(v is None or not math.isfinite(v) for v in pair.values()):
                    raise ValueError(f'Missing metric for {high_path}')
                per_seed[mode,seed].append(pair)
                if seed==SEEDS[0]:
                    if mode=='S4':
                        grids_joint.append((tag,[array_image(low),array_image(high),array_image(both),
                                                  array_image(np.abs(low-both).mean(axis=2),error=True)]))
                    else:
                        crops.append(array_image(low[region]))
                        errors.append(array_image(np.abs(low[region]-ref[region]).mean(axis=2),error=True))
        grids_dof.extend(((tag,crops),('Error',errors)))
    means={}
    for mode in MODES:
        by_seed={str(seed):mean_fields(per_seed[mode,seed]) for seed in SEEDS}
        means[mode]=dict(mean=mean_fields(by_seed.values()),
                         sd_across_seed_means=std_fields(by_seed.values()),mean_by_seed_over_views=by_seed)
    save(root/'scene_means.json',dict(scene=scene,view_count=len(views),seeds=SEEDS,methods=means))
    scene_output=OUTPUT/'figures'
    make_grid(scene_output/f'{scene}_sampling_crops.png',
              f'{scene} | Foreground crops at 16 frames, seed 17 | Mean absolute RGB error scale 0 to 0.10',
              ('DoF reference','S1 · R1 random','S2 · R2 random','S3 · R2 LD'),grids_dof)
    make_grid(scene_output/f'{scene}_joint_comparison.png',
              f'{scene} | S4: dof16 + mbcam32, seed 17 | Mean absolute RGB error scale 0 to 0.10',
              ('S4 · 16 frames','S4 · 64 frames','Joint reference','16-frame error'),grids_joint)
    print(f'{scene}: saved 4 scene means and 2 diagnostics',flush=True)
    return means


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scenes',nargs='*')
    cli.add_argument('--summarize-only',action='store_true')
    options=cli.parse_args()
    selected=options.scenes or SCENES
    crops=load(RUN/'protocol/foreground_crops.json')['crops']
    (OUTPUT/'figures').mkdir(parents=True,exist_ok=True)
    audit,scene_means={},{}
    for scene in selected:
        if scene not in SCENES:
            cli.error(f'Unknown scene {scene}')
        if options.summarize_only:
            report=load(RUN/scene/'scene_means.json')
            if report['scene'] != scene or report['view_count'] != 3 or tuple(report['seeds']) != SEEDS:
                raise ValueError(f'Incomplete scene result: {scene}')
            scene_means[scene]=report['methods']
            for view in load(RUN/scene/'jobs_dof16.json')['jobs']:
                name=view['name']
                audit[name]=load(RUN/scene/'joint_ref'/f'{name}_mbcam32_selected.json')
        else:
            scene_means[scene]=score(scene,crops,audit)
    if tuple(selected)==SCENES:
        table={}
        for mode in MODES:
            rows=[scene_means[scene][mode] for scene in SCENES]
            across_seeds=[mean_fields(row['mean_by_seed_over_views'][str(seed)] for row in rows) for seed in SEEDS]
            table[mode]=dict(mean=mean_fields(row['mean'] for row in rows),
                             sd_across_seed_means=std_fields(across_seeds))
        save(OUTPUT/'five_scene_means.json',dict(scenes=SCENES,seeds=SEEDS,methods=table,
             protocol=dict(dof='dof16',motion='mbcam32',S1_S3_reference_samples=256,
                           S4_reference='independent Sobol 3D, minimum 512 samples',supersampling='2x2')))
        save(OUTPUT/'joint_reference_convergence.json',audit)
        save(OUTPUT/'per_scene_means.json',scene_means)
        shutil.copyfile(RUN/'protocol/foreground_crops.json',OUTPUT/'foreground_crops.json')
        print('Exported metrics for four settings over five scenes',flush=True)


