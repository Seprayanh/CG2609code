"""[Tables 1-2, early-cohort protocol] Run the frozen five-scene S1–S4 protocol and preserve original renderer outputs."""
import os
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

RUN = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get('SCPS_PROJECT', '/mnt/c/Users/rex/Desktop/CG/Graphics'))
TOOLS = Path(os.environ.get('SCPS_TOOLS', '/home/rex/cg-experiments'))
ENV = TOOLS/'tools/bin/cg-env'
GPS = TOOLS/'Graphics/build/gps/build/gps_headless'
SOURCE = RUN.parent/'07_five_real_scenes_dof16_2026-12-10'
DOF = RUN.parent/'04_thin_lens_references_20_scenes_2026-12-10'
SCENES = ('stump','counter','bonsai','treehill','room')
SEEDS = (17,29,43)
MODES = {'S1': (1,'random'), 'S2': (2,'random'), 'S3': (2,'ld_fixed_jitter'), 'S4': (2,'ld_fixed_jitter')}
sys.path.insert(0, str(PROJECT))
from reference.cameras import gps_camera, load_cameras_json


def load(path):
    return json.loads(path.read_bytes())


def save(path, content, frozen=False):
    data = (json.dumps(content, indent=2, allow_nan=False)+'\n').encode()
    if frozen and path.exists() and path.read_bytes() != data:
        raise ValueError(f'Frozen protocol changed: {path}')
    temp = path.with_suffix(path.suffix+'.part')
    temp.write_bytes(data)
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def invoke(script, log_file):
    with log_file.open('ab') as log:
        log.write((' '.join(map(str,script))+'\n').encode())
        log.flush()
        subprocess.run(script, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT, check=True)


def prepare(scene):
    original = SOURCE/scene/'ours'
    root = RUN/scene
    root.mkdir(exist_ok=True)
    for folder in ('gps','joint_ref','logs'):
        (root/folder).mkdir(exist_ok=True)
    views = load(original/'jobs_dof16.json')['jobs']
    model = PROJECT/'data/models'/scene
    source_proof = load(SOURCE/scene/'input_provenance.json')
    camera_path = original/'protocol/cameras.json'
    assert sha(camera_path) == source_proof['cameras_sha256']
    assert sha(model/'point_cloud/iteration_30000/point_cloud.ply') == source_proof['model_sha256']
    cameras = load_cameras_json(str(camera_path))
    base_views = load(DOF/scene/'jobs_dof16.json')['jobs']
    assert len(views) == 3 and views == base_views
    template = load(original/'jobs_gps.json')['jobs'][0]
    assert not template.get('motion') and template['frames'] == 64 and template['supersampling_factor'] == 2
    joint, gps_jobs, reuse = [], [], {}
    for view in views:
        assert view['reference'] == dict(samples=256, sampler='sobol', seed=0)
        name = view['name']
        ref = DOF/scene/name/'reference.pfm'
        assert sha(ref) == source_proof['reference'][name]['pfm_sha256']
        camera = gps_camera(cameras[view['camera_index']], view['width'], size_from=cameras[0])
        assert (camera.width,camera.height) == (view['width'],view['height'])
        delta = 32*view['dof']['focus_distance']/camera.fx
        origin = camera.c2w[:3,3] + delta*camera.c2w[:3,0]
        motion = dict(shutter_open_camera=dict(position=origin.tolist(),
                                              rotation=camera.c2w[:3,:3].tolist()), motion_max_px=0)
        joint.append(dict(view,name=f'{name}_mbcam32',motion=motion,reference=dict(samples=512,sampler='sobol',seed=0)))
        for mode,(r,sampler) in MODES.items():
            for frames in (16,64):
                for seed in SEEDS:
                    stem = f'{name}_{mode}_s{seed}_f{frames}'
                    if mode == 'S3' and frames == 64:
                        reuse[stem] = str(original/'gps'/f'{name}_ours_s{seed}_f64')
                    else:
                        job = dict(template,name=stem,camera_index=view['camera_index'],frames=frames,seed=seed,
                                   dof=view['dof'],background=view['background'],interleave=r,frame_sampler=sampler,
                                   save_png=seed == SEEDS[0])
                        if mode == 'S4':
                            job['motion']=motion
                        gps_jobs.append(job)
    save(root/'jobs_dof16.json', {'jobs':views}, frozen=True)
    save(root/'jobs_joint_ref.json', {'jobs':joint}, frozen=True)
    save(root/'jobs_gps.json', {'jobs':gps_jobs}, frozen=True)
    save(root/'s3_f64_reuse.json', reuse, frozen=True)
    save(root/'inputs.json', dict(source_proof,cameras=str(camera_path),gps_sha256=sha(GPS)), frozen=True)
    return root, model, camera_path, joint, gps_jobs


def joint_reference(root, model, camera, jobs):
    out = root/'joint_ref'
    base = [ENV,'gpsref','python','-B','-u',PROJECT/'reference/render_reference.py',
            '--jobs',root/'jobs_joint_ref.json','--model-path',model,'--camera-path',camera,
            '--out-dir',out,'--seed','0','--batch','2']
    for job in jobs:
        name = job['name']
        evidence = out/f'{name}_ref.json'
        result = out/f'{name}.pfm'
        if not all(p.is_file() for p in (evidence,result)):
            invoke([*base,'--only',name,'--samples','512','--checkpoints','256'],root/'logs/joint_ref.log')
        report = load(evidence)
        samples = report['samples']
        check = report.get(f'psnr_n{samples//2}_vs_n{samples}',0)
        if check < 40:
            stronger = out/f'{name}_convergence'
            stronger.mkdir(exist_ok=True)
            if not (stronger/f'{name}_ref.json').is_file():
                invoke([*base,'--out-dir',stronger,'--only',name,'--samples','1024','--checkpoints','512'],
                       root/'logs/joint_ref.log')
            refined = load(stronger/f'{name}_ref.json')
            check = refined['psnr_n512_vs_n1024']
            result = stronger/f'{name}.pfm'
            samples = 1024
        if check < 40:
            raise ValueError(f'{name}: joint reference convergence below 40 dB at {samples} samples')
        save(out/f'{name}_selected.json',dict(path=str(result),samples=samples,checkpoint_psnr=float(check),sampler='sobol_3d',seed=0))
        print(f'{name}: joint reference {samples} samples, convergence {check:.2f} dB',flush=True)


def run(scene):
    root,model,camera,joint,gps_jobs=prepare(scene)
    joint_reference(root,model,camera,joint)
    remaining = [j for j in gps_jobs if not all((root/'gps'/(j['name']+ext)).is_file() for ext in ('.pfm','.json'))]
    if remaining:
        save(root/'pending_gps_jobs.json',{'jobs':remaining})
        print(f'{scene}: rendering {len(remaining)} GPS jobs',flush=True)
        invoke([ENV,'gps',GPS,'--model-path',model,'--camera-path',camera,'--set-target-width','1920',
                '--samples-per-pixel','1','--supersampling-factor','2','--jobs',root/'pending_gps_jobs.json',
                '--out-dir',root/'gps'],root/'logs/gps.log')
    assert all((root/'gps'/(j['name']+'.pfm')).is_file() for j in gps_jobs)
    print(f'{scene}: references and GPS outputs ready',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenes', nargs='*')
    ns = parser.parse_args()
    failures = False
    for scene in ns.scenes or SCENES:
        if scene not in SCENES:
            parser.error(f'Unknown scene {scene}')
        try:
            run(scene)
        except Exception:
            import traceback
            traceback.print_exc()
            failures = True
    raise SystemExit(failures)
