"""[Tables 1-2, early-cohort protocol] Score the frozen views and compose the five-method real-scene and object plates."""
import os
from pathlib import Path
import shutil
from statistics import mean
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_five_method import (FIELDS,LABELS,OBJECTS,PROJECT,REAL,RESULTS,RUN,SEEDS,load,
                             read_rgb,save,sha,validate_gps)

REAL_OUT=RESULTS/'real_scene_comparisons'
OBJECT_OUT=RESULTS/'blender_qualitative/method_comparison'
STAGE=RUN/'publication'
THIN='Thin-lens Reference'
ORIGINAL=('Official DOF-GS','Official DoF-Gaussian','Ours')
FONT=Path(os.environ.get('SCPS_FONT_DIR', '/mnt/c/Windows/Fonts'))
INK='#192731'


def source_pfms(root, view):
    stem=view['name']
    jobs=load(root/'gps_jobs.json')['jobs']
    pinhole=[]
    for job in jobs:
        if job['camera_index']==view['camera_index']:
            path=root/'gps'/f'{job["name"]}.pfm'
            validate_gps(path,job,view)
            pinhole.append(path)
    return {'3DGS':[root/'3dgs'/f'{stem}.pfm'], 'GPS':pinhole,
            **{method:[Path(x) for x in paths] for method,paths in view['sources'].items()},
            THIN:[Path(view['reference_pfm'])]}


def reduce_scores(rows):
    output={field:mean(r[field] for r in rows) for field in FIELDS}
    if not all(np.isfinite(v) for v in output.values()):
        raise ValueError('Non-finite image metric')
    return output


def score_scene(scene,old):
    from eval import metrics

    root=RUN/scene
    record=load(root/'matched_inputs.json')
    views=record['views']
    by_view=[source_pfms(root,v) for v in views]
    targets=[]
    for view in views:
        ref=Path(view['reference_pfm'])
        if sha(ref)!=view['reference_pfm_sha256']:
            raise ValueError(f'Frozen reference changed: {ref}')
        targets.append(read_rgb(ref,view))
    rows=[]
    for method in LABELS:
        if scene in REAL and method in ORIGINAL:
            item=old[scene,method]
        else:
            label={'3DGS':'3dgs','GPS':'gps','Official DOF-GS':'dofgs',
                   'Official DoF-Gaussian':'dof_gaussian','Ours':'ours'}[method]
            cached=root/f'{label}_scene_mean.json'
            if cached.exists():
                item=load(cached)
            else:
                measured=[]
                seeds=(1 if method in ('3DGS',*ORIGINAL[:2]) or scene in OBJECTS else len(SEEDS))
                for view,paths,ref in zip(views,by_view,targets):
                    if len(paths[method])!=seeds:
                        raise ValueError(f'Unexpected sample count for {scene}/{method}')
                    measured.append(reduce_scores([metrics.compare(read_rgb(file,view),ref) for file in paths[method]]))
                item=dict(scene=scene,method=method,mean=reduce_scores(measured),views=len(views))
                if method in ('GPS','Ours'):
                    item['seeds']=[17] if scene in OBJECTS else list(SEEDS)
                if scene in REAL:
                    item['source_summary']=cached.relative_to(RUN.parent).as_posix()
                save(cached,item)
                print(f'{scene} {method}: {item["mean"]}',flush=True)
        if not all(np.isfinite(item['mean'][k]) for k in FIELDS):
            raise ValueError(f'Invalid historical or new scene mean {scene}/{method}')
        rows.append(item)
    return rows


def font(name,size):
    return ImageFont.truetype(str(FONT/name),size)


def color_image(path,view):
    png=path.with_suffix('.png')
    if png.is_file():
        with Image.open(png) as f:
            im=f.convert('RGB')
    else:
        im=Image.fromarray(np.rint(np.clip(read_rgb(path,view),0,1)*255).astype(np.uint8))
    if im.size!=(view['width'],view['height']):
        raise ValueError(f'Unexpected picture size for {path}')
    return im


def save_figure(canvas,path):
    part=path.with_suffix('.part.png')
    canvas.save(part,optimize=True)
    with Image.open(part) as verified:
        assert verified.size==canvas.size
        verified.verify()
    part.replace(path)


def real_figure(scene):
    root=RUN/scene
    views=load(root/'matched_inputs.json')['views']
    labels=(*LABELS[:-1],'Ours · 64 frames','Thin-lens Reference')
    tile,gap,left,top,bottom=488,14,96,63,20
    heights=[round(tile*v['height']/v['width']) for v in views]
    canvas=Image.new('RGB',(left+len(labels)*(tile+gap)-gap+22,
                            top+sum(heights)+(len(views)-1)*gap+bottom),'white')
    draw=ImageDraw.Draw(canvas)
    header=font('arialbd.ttf',22)
    meta=font('arial.ttf',15)
    for col,label in enumerate(labels):
        draw.text((left+col*(tile+gap)+tile/2,35),label,font=header,fill=INK,anchor='mm')
    y=top
    for view,h in zip(views,heights):
        paths=source_pfms(root,view)
        center=y+h/2
        draw.text((20,center-10),f'c{view["camera_index"]:03d}',font=header,fill=INK,anchor='lm')
        draw.text((20,center+16),scene,font=meta,fill=INK,anchor='lm')
        for col,method in enumerate((*LABELS,THIN)):
            im=color_image(paths[method][0],view).resize((tile,h),Image.Resampling.LANCZOS)
            canvas.paste(im,(left+col*(tile+gap),y))
        y+=h+gap
    save_figure(canvas,STAGE/f'{scene}_dof16_comparison_5methods.png')


def tile_crop(canvas,draw,image,xy,size,crop,marked=None):
    x,y=xy
    w,h=size
    draw.rectangle((x,y,x+w-1,y+h-1),outline='#d5dfe4')
    detail=image.crop(crop)
    detail.thumbnail((w-10,h-10),Image.Resampling.LANCZOS)
    px,py=x+(w-detail.width)//2,y+(h-detail.height)//2
    canvas.paste(detail,(px,py))
    if marked:
        sx,sy=detail.width/(crop[2]-crop[0]),detail.height/(crop[3]-crop[1])
        box=tuple(round(q) for q in (px+(marked[0]-crop[0])*sx,py+(marked[1]-crop[1])*sy,
                                     px+(marked[2]-crop[0])*sx,py+(marked[3]-crop[1])*sy))
        draw.rectangle(box,outline='#14788b',width=2)


def object_figure():
    labels=(*LABELS[:-1],'Ours · 64 frames · seed 17',THIN)
    left,top,tile,height=134,74,252,243
    inner,outer,ygap=6,13,8
    step=2*tile+inner+outer
    canvas=Image.new('RGB',(left+len(labels)*step-outer+18,
                            top+len(OBJECTS)*(height+ygap)-ygap+16),'white')
    draw=ImageDraw.Draw(canvas)
    for col,name in enumerate(labels):
        x=left+col*step
        draw.text((x+(2*tile+inner)/2,23),name,
                  font=font('timesbd.ttf' if name.startswith('Ours') else 'times.ttf',28),fill=INK,anchor='mm')
        for shift,caption in ((0,'Full'),(tile+inner,'Crop')):
            draw.text((x+shift+tile/2,54),caption,font=font('times.ttf',19),fill='#4e626b',anchor='mm')
    for row,scene in enumerate(OBJECTS):
        root=RUN/scene
        record=load(root/'matched_inputs.json')
        view,=record['views']
        paths=source_pfms(root,view)
        y=top+row*(height+ygap)
        draw.text((18,y+height/2),scene,font=font('times.ttf',25),fill=INK,anchor='lm')
        for col,method in enumerate((*LABELS,THIN)):
            image=color_image(paths[method][0],view)
            x=left+col*step
            if min(image.getpixel((0,0)))<254:
                raise ValueError(f'Expected white backdrop for {scene}/{method}')
            tile_crop(canvas,draw,image,(x,y),(tile,height),record['framing_xyxy'],record['crop_xyxy'])
            tile_crop(canvas,draw,image,(x+tile+inner,y),(tile,height),record['crop_xyxy'])
    save_figure(canvas,STAGE/'01_methods_dof16.png')


def summary(rows,scenes):
    grouped=[]
    for method in LABELS:
        group=[r for r in rows if r['method']==method and r['scene'] in scenes]
        if len(group)!=len(scenes):
            raise ValueError(f'Expected one result per scene for {method}')
        grouped.append(dict(method=method,mean=reduce_scores([r['mean'] for r in group])))
    return dict(effect='dof16',reference_samples=256,scene_count=len(scenes),
                aggregation='equal weight per scene; seed and view means taken within each scene',
                scenes=list(scenes),methods=grouped)


def publish():
    target_objects=OBJECT_OUT/'01_methods_dof16.png'
    target_objects.parent.mkdir(parents=True,exist_ok=True)
    copies=[(STAGE/f'{s}_dof16_comparison_5methods.png',REAL_OUT/f'{s}_dof16_comparison_5methods.png') for s in REAL]
    copies.extend((STAGE/'01_methods_dof16.png',p) for p in (REAL_OUT/'01_methods_dof16.png',target_objects))
    for name in ('scene_means.json','ten_scene_means.json','object_scene_means.json','seven_object_means.json','seventeen_case_means.json'):
        copies.append((STAGE/name,RESULTS/name))
    previous=RUN/'previous'
    previous.mkdir(exist_ok=True)
    for source,target in copies:
        if target.exists() and target.name in ('01_methods_dof16.png','scene_means.json','ten_scene_means.json'):
            archive=previous/(target.name if target!=target_objects else 'blender_01_methods_dof16.png')
            if not archive.is_file():
                shutil.copyfile(target,archive)
        staged=target.with_suffix(target.suffix+'.part')
        shutil.copyfile(source,staged)
        if sha(source)!=sha(staged):
            raise ValueError(f'Copy differs: {target}')
        staged.replace(target)


def main():
    if '--publish' in sys.argv:
        publish()
        return
    import torch

    torch.set_num_threads(3)
    STAGE.mkdir(exist_ok=True)
    ledger=load(RESULTS/'scene_means.json')
    old={(r['scene'],r['method']):r for r in ledger['records']}
    real_rows=[row for scene in REAL for row in score_scene(scene,old)]
    object_rows=[row for scene in OBJECTS for row in score_scene(scene,old)]
    assert len(real_rows)==50 and len(object_rows)==35
    real_summary=summary(real_rows,REAL)
    real_summary['source']='scene_means.json'
    object_summary=summary(object_rows,OBJECTS)
    object_summary['source']='object_scene_means.json'
    all_summary=summary(real_rows+object_rows,REAL+OBJECTS)
    all_summary['source']=['scene_means.json','object_scene_means.json']
    for k,v in old.items():
        if k[0] in REAL and k[1] in ORIGINAL:
            assert next(r for r in real_rows if (r['scene'],r['method'])==k)==v
    save(STAGE/'scene_means.json',dict(ledger,records=real_rows))
    save(STAGE/'ten_scene_means.json',real_summary)
    save(STAGE/'object_scene_means.json',dict(effect='dof16',reference_samples=256,records=object_rows))
    save(STAGE/'seven_object_means.json',object_summary)
    save(STAGE/'seventeen_case_means.json',all_summary)
    for scene in REAL:
        real_figure(scene)
    object_figure()
    print('All aggregate metrics and 11 five-method plates staged.',flush=True)


if __name__=='__main__':
    main()
