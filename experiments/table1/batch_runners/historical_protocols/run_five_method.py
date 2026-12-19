"""[Tables 1-2, early-cohort protocol] Complete the frozen DoF16 cases with the two E8 pinhole baselines."""
import os
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

RUN = Path(__file__).resolve().parents[1]
RUNS = RUN.parent
PROJECT = Path(os.environ.get('SCPS_PROJECT', '/mnt/c/Users/rex/Desktop/CG/Graphics'))
RESULTS = PROJECT / 'results/dof16'
sys.path[:0] = [str(PROJECT), str(PROJECT / 'eval/tools')]
from reference.cameras import load_cameras_json
from reference.image_io import read_pfm, write_image_set
from reference.ply_io import load_3dgs_ply
from reference.rasterize import GsplatBackend
from reference.render_reference import job_camera
from finish_ours_dof_comparison import verify_gps

ENV_ROOT = Path(os.environ.get('SCPS_TOOLS', '/home/rex/cg-experiments'))
ENV = ENV_ROOT / 'tools/bin/cg-env'
GPS = ENV_ROOT / 'Graphics/build/gps/build/gps_headless'
REFERENCE = RUNS / '04_thin_lens_references_20_scenes_2026-12-10'
BICYCLE = RUNS / '03_ours_bicycle_dof16_2026-12-10'
BASELINES = {
    'Official DOF-GS': ('dofgs','official_dofgs'),
    'Official DoF-Gaussian': ('dof-gaussian','official_dof_gaussian'),
}
LABELS = ('3DGS', 'GPS', *BASELINES, 'Ours')
REAL = ('bicycle','truck','train','flowers','garden','stump','counter','bonsai','treehill','room')
OBJECTS = ('lego','drums','materials','ship','mic','ficus','chair')
SEEDS = (17,29,43)
FIELDS = ('psnr', 'ssim', 'lpips', 'flip')


def load(path):
    return json.loads(path.read_bytes())


def save(path,value,frozen=False):
    data=(json.dumps(value,indent=2,allow_nan=False)+'\n').encode()
    if frozen and path.is_file() and path.read_bytes()!=data:
        raise ValueError(f'Frozen material changed at {path}')
    part=path.with_suffix(path.suffix+'.part')
    part.write_bytes(data)
    part.replace(path)


def sha(path):
    with path.open('rb') as stream:
        if hasattr(hashlib,'file_digest'):
            return hashlib.file_digest(stream,'sha256').hexdigest()
        digest=hashlib.sha256()
        for block in iter(lambda:stream.read(2**20),b''):
            digest.update(block)
        return digest.hexdigest()


def read_rgb(path,view):
    data=read_pfm(str(path))
    if data.shape!=(view['height'],view['width'],3) or not np.isfinite(data).all():
        raise ValueError(f'Invalid RGB data: {path}')
    return data


def old_roots(scene):
    if scene in OBJECTS:
        run = ('09_blender_qualitative_dof16_2026-12-10' if scene in OBJECTS[:4]
               else '10_blender_qualitative_extension_2026-12-10')
        directory = RUNS / run / scene
        return directory, directory, {method:directory/key for method,(key,_) in BASELINES.items()}
    if scene=='bicycle':
        return BICYCLE,BICYCLE,dict(zip(BASELINES, (
            RUNS/'01_dofgs_bicycle_dof16_2026-12-09'/'samples',
            RUNS/'02_dof_gaussian_bicycle_dof16_2026-12-10'/'samples')))
    run = ('05_truck_train_dof16_2026-12-10' if scene in ('truck','train')
           else '06_flowers_garden_dof16_2026-12-10' if scene in ('flowers','garden')
           else '07_five_real_scenes_dof16_2026-12-10')
    directory=RUNS/run/scene
    return directory,directory/'ours',{method:directory/key/'samples' for method,(key,_) in BASELINES.items()}


def old_inputs(scene,ours,official,view,ref,object_case):
    name=view['name']
    result={}
    for method,(_,stem) in BASELINES.items():
        folder=official[method]/name
        config=load(folder/'official_config.json')
        for key in ('dof','camera_index','width','height','background'):
            if config[key]!=view[key]:
                raise ValueError(f'Historical {method} {key} changed for {name}')
        if (config['supersampling'],config['internal_width'],config['internal_height'])!=(2,2*view['width'],2*view['height']):
            raise ValueError(f'Wrong internal size for {method}/{name}')
        if (folder/'reference.pfm').is_file() and sha(folder/'reference.pfm')!=sha(ref):
            raise ValueError(f'Thin-lens reference differs for {method}/{name}')
        result[method]=[folder/f'{stem}.pfm']
    seeds=(17,) if object_case else SEEDS
    gpsjobs=load(ours/'jobs_gps.json')['jobs']
    result['Ours']=[]
    for seed in seeds:
        stem=f'{name}_ours_s{seed}_f64'
        job=next(job for job in gpsjobs if job['name']==stem)
        path=ours/'gps'/f'{stem}.pfm'
        verify_gps(load(path.with_suffix('.json')),job)
        if job['dof']!=view['dof'] or job['background']!=view['background']:
            raise ValueError(f'Ours lens settings changed: {name}')
        result['Ours'].append(path)
    for files in result.values():
        for file in files:
            if not file.is_file():
                raise FileNotFoundError(file)
    return result


def prepare(scene):
    root=RUN/scene
    root.mkdir(exist_ok=True)
    old,ours,official=old_roots(scene)
    object_case=scene in OBJECTS
    if scene=='bicycle':
        proof=None
        views=load(REFERENCE/scene/'jobs_dof16.json')['jobs']
    else:
        proof=load(old/'input_provenance.json')
        views=[proof['view']] if object_case else load(ours/'jobs_dof16.json')['jobs']
    if len(views)!=(1 if object_case else 3):
        raise ValueError(f'Unexpected number of historical cameras: {scene}')
    model=PROJECT/'data/models'/scene
    cameras=model/'cameras.json'
    point=model/'point_cloud/iteration_30000/point_cloud.ply'
    if proof:
        expected=proof['ply_sha256' if object_case else 'model_sha256']
        if sha(point)!=expected or sha(cameras)!=proof['cameras_sha256']:
            raise ValueError(f'Current inputs differ from historical checkpoint or cameras: {scene}')
    else:
        cohort=load(REFERENCE/'protocol/cg-model-cohort.json')
        expected=next(e['sha'] for e in cohort if e['name']==scene)
        if sha(point)!=expected or sha(cameras)!=sha(BICYCLE/'protocol/cameras.json'):
            raise ValueError('Current bicycle inputs differ from historical checkpoint or cameras')
    all_views=[]
    template=load(BICYCLE/'jobs_gps.json')['jobs'][0]
    gpsjobs=[]
    for view in views:
        name=view['name']
        ref=REFERENCE/scene/name/'reference.pfm'
        ref_digest=sha(ref)
        if object_case and (Path(proof['reference'])!=ref.parent or ref_digest!=proof['reference_pfm_sha256']):
            raise ValueError(f'Object reference differs for {scene}')
        if proof and not object_case and ref_digest!=proof['reference'][name]['pfm_sha256']:
            raise ValueError(f'Real scene reference changed: {name}')
        if not proof and ref_digest!=sha(BICYCLE/'samples'/name/'reference.pfm'):
            raise ValueError(f'Bicycle reference changed: {name}')
        originals=old_inputs(scene,ours,official,view,ref,object_case)
        all_views.append(dict(view, reference_pfm=str(ref), reference_pfm_sha256=ref_digest,
                              sources={method:[str(p) for p in paths] for method,paths in originals.items()}))
        for seed in (17,) if object_case else SEEDS:
            job=dict(template,name=f'{name}_gps_s{seed}_f64',camera_index=view['camera_index'],
                     background=view['background'],seed=seed,save_png=seed==17,profile_stages=False)
            for field in ('dof','method','interleave','frame_sampler','interleave_compaction'):
                job.pop(field)
            gpsjobs.append(job)
    record=dict(scene=scene,object_case=object_case,point=str(point),model_sha256=expected,
                cameras=str(cameras),cameras_sha256=sha(cameras),views=all_views)
    if object_case:
        record.update(framing_xyxy=proof['framing_xyxy'],crop_xyxy=proof['crop_xyxy'])
    save(root/'matched_inputs.json',record,frozen=True)
    manifest=root/'gps_jobs.json'
    if manifest.is_file() and all(j.get('method')=='pinhole' for j in load(manifest)['jobs']):
        if any((root/'gps').glob('*.pfm')):
            raise ValueError(f'Rejected pinhole job unexpectedly produced frames: {root}')
        save(manifest,{'jobs':gpsjobs})
    else:
        save(manifest,{'jobs':gpsjobs},frozen=True)
    return record,gpsjobs


def validate_gps(path,job,view):
    r=load(path.with_suffix('.json'))
    expected=dict(camera_index=job['camera_index'],frames=64,supersampling_factor=2,samples_per_pixel=1,
                  run_seed=job['seed'],resolution=[view['width'],view['height']])
    if any(r[k]!=v for k,v in expected.items()):
        raise ValueError(f'Wrong baseline GPS render settings: {path}')
    effects=r['effects']
    if effects['dof_enabled'] or effects['camera_motion_blur'] or effects['object_motion']:
        raise ValueError(f'GPS baseline unexpectedly enabled a lens or shutter effect: {path}')
    if r['compacted_kernel']:
        raise ValueError(f'The pinhole GPS baseline should use its plain splat kernel: {path}')
    if not path.is_file():
        raise FileNotFoundError(path)


def render(scene):
    import gc
    import torch

    record,jobs=prepare(scene)
    root=RUN/scene
    gs=root/'3dgs'
    gs.mkdir(exist_ok=True)
    views=record['views']
    pending=[v for v in views if not all((gs/f"{v['name']}.{e}").is_file() for e in ('pfm','png'))]
    if pending:
        print(f'{scene}: 3DGS pinhole at native output size, {len(pending)} views',flush=True)
        model=load_3dgs_ply(record['point'])
        backend=GsplatBackend(model)
        cams=load_cameras_json(record['cameras'])
        for view in pending:
            cam=job_camera(view,cams,view['width'])
            if (cam.width,cam.height)!=(view['width'],view['height']):
                raise ValueError(f"Camera resolution mismatch: {view['name']}")
            image=backend.render([(cam.w2c,cam.K)],cam.width,cam.height,view['background'])[0]
            if not np.isfinite(image).all():
                raise ValueError(f'3DGS produced non-finite output for {scene}')
            write_image_set(str(gs/view['name']),image)
        del model,backend
        gc.collect()
        torch.cuda.empty_cache()
    gps=root/'gps'
    gps.mkdir(exist_ok=True)
    remaining=[j for j in jobs if not all((gps/f"{j['name']}.{e}").is_file()
                                        for e in (('json','pfm','png') if j['save_png'] else ('json','pfm')))]
    if remaining:
        pending_jobs=root/'pending_gps.json'
        save(pending_jobs,{'jobs':remaining})
        print(f'{scene}: GPS pinhole, {len(remaining)} view/seed renders',flush=True)
        command=[ENV,'gps',GPS,'--model-path',Path(record['point']).parents[2],'--camera-path',record['cameras'],
                 '--set-target-width','1920','--samples-per-pixel','1','--supersampling-factor','2',
                 '--jobs',pending_jobs,'--out-dir',gps]
        with (root/'gps.log').open('a',encoding='utf-8') as f:
            f.write(' '.join(map(str,command))+'\n')
            f.flush()
            subprocess.run(command,cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,check=True)
    by_id={view['camera_index']:view for view in views}
    for job in jobs:
        validate_gps(gps/f"{job['name']}.pfm",job,by_id[job['camera_index']])
    print(f'{scene}: new baselines complete',flush=True)


def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scene',nargs='*',choices=None)
    args=ap.parse_args()
    import torch
    torch.set_num_threads(2)
    errors=[]
    for scene in args.scene or REAL+OBJECTS:
        try:
            render(scene)
        except Exception:
            import traceback
            traceback.print_exc()
            errors.append(scene)
    if errors:
        print('Failed: '+', '.join(errors),flush=True)
    return bool(errors)


if __name__=='__main__':
    raise SystemExit(cli())
