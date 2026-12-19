"""[Table 1 right, MBcam48 aggregation] Audit the complete motion-blur cohort and publish its section of Table 1."""
from collections import Counter
import json
import math
import os
import re
from statistics import mean
import sys

import pypdfium2
from PIL import Image
from pypdf import PdfReader

from select_scenes import HERE, PROJECT, read

sys.path.insert(0,str(PROJECT/'scripts'))
import build_experiment_plan_pdf as pdf_builder

METHODS = ('3DGS','GPS','Ours')
FIELDS = ('psnr','ssim','lpips','flip')
PREFIX = '/mnt/c/'


def local_path(path):
    if os.name=='nt' and path.startswith(PREFIX):
        return 'C:/'+path[len(PREFIX):]
    return path


def collect():
    cases = read(HERE/'cases.json')
    counts = Counter(c['group'] for c in cases)
    assert len({c['name'] for c in cases})==60 and counts=={'five':30,'three':30}
    by_scene, references = {}, Counter()
    for case in cases:
        name = case['name']
        folder = HERE/'scenes'/name
        record = read(folder/'scene_means.json')
        paths = read(folder/'figure_inputs.json')
        methods = record['methods']
        expect = METHODS if case['group']=='five' else ('Ours',)
        assert tuple(methods)==expect and record['scene']==name and record['effect']=='mbcam48'
        assert record['views']==3 and record['stochastic_seeds']==[17,29,43]
        assert [p['camera_index'] for p in paths]==case['camera_indices']
        views = read(folder/'jobs_mbcam48.json')['jobs']
        assert [v['camera_index'] for v in views]==case['camera_indices']
        for view, row, samples in zip(views, paths, record['reference_samples']):
            assert 'dof' not in view and view['target_shift_px']==48
            assert len(row['images'])==len(expect)+1 and list(row['images'])==[*expect,'Shutter Reference']
            reference=read(folder/'reference'/f'{view["name"]}.json')
            assert reference['samples']==samples and reference['seed']==0 and reference['sampler']=='sobol'
            assert reference['identical'] or reference['checkpoint_psnr']>=40
            references[samples] += 1
            for file in row['images'].values():
                with Image.open(local_path(file)) as image:
                    assert image.size==(1920,view['height'])
                    image.verify()
        with Image.open(HERE/'comparisons'/f'{name}_mbcam48.png') as image:
            image.verify()
        assert all(set(result)==set(FIELDS) and all(math.isfinite(value) for value in result.values())
                   for result in methods.values())
        by_scene[name]=methods

    def summarize(cohort):
        table={}
        for method in METHODS:
            rows=[by_scene[c['name']][method] for c in cohort if method in by_scene[c['name']]]
            table[method]=dict(n=len(rows),mean={f:mean(row[f] for row in rows) for f in FIELDS})
        return table

    return dict(effect='mbcam48', scene_count=60, views=180, references=references,
                aggregation='Equal weight per scene after averaging seeds and views',
                all_available=summarize(cases), matched_30=summarize([c for c in cases if c['group']=='five']),
                scene_means=by_scene)


def patch_table(original, totals):
    output=[]
    replacements={}
    for line in original.splitlines():
        if line.startswith('**Table 1.'):
            caption=('Motion blur covers 30 scenes for the pinhole baselines and 60 for Ours.')
            line=line.replace('Motion blur uses bicycle only.',caption)
        elif line.startswith('> 纯运动模糊使用'):
            continue
        elif line.startswith('| '):
            cells=[x.strip() for x in line.strip('|').split('|')]
            if len(cells)==9 and cells[0].strip('*') in METHODS:
                name=cells[0].strip('*')
                result=totals['all_available'][name]['mean']
                cells[5:]=[f'{result[k]:.{2 if k=="psnr" else 3}f}' for k in FIELDS]
                replacements[name]=cells[5:]
                line='| '+' | '.join(cells)+' |'
        if '128 快门样本；' in line:
            line=line.replace('128 快门样本；','至少 128 快门样本；').replace('补 truck 固定视角后按场景分别汇报。','')
        output.append(line)
        if line.startswith('> 3DGS 与 GPS 为针孔基线'):
            output.append('> 纯运动模糊使用 60 个真实场景，各取三个视角。3DGS 与 GPS 覆盖共同的 30 个场景，'
                'Ours 覆盖 60 个场景。光圈为零，相机横移在场景中值深度处对应 48 像素。'
                '[逐场景及共同 30 例均值](../results/motion_blur/mbcam48_means.json)。')
    assert set(replacements)==set(METHODS)
    updated='\n'.join(output)+'\n'
    assert 'Motion blur covers 30 scenes' in updated
    assert original.split('<!-- pagebreak -->',1)[1] == updated.split('<!-- pagebreak -->',1)[1]
    return updated, replacements


def publish(totals, review_dir, deploy):
    source=PROJECT/'docs/experiment_supplement_plan.md'
    pdf=source.with_suffix('.pdf')
    updated,replacements=patch_table(source.read_text(encoding='utf-8'),totals)
    staging=review_dir/'mbcam48_review.md'
    staging.write_text(updated,encoding='utf-8')
    staged_pdf=review_dir/'mbcam48_review.pdf'
    pdf_builder.SOURCE,pdf_builder.OUTPUT=staging,staged_pdf
    os.environ.setdefault('PLAN_FONT_REGULAR', 'C:/Windows/Fonts/msyh.ttc'); os.environ.setdefault('PLAN_FONT_BOLD', 'C:/Windows/Fonts/msyhbd.ttc')
    pdf_builder.build()
    before,after=PdfReader(pdf),PdfReader(staged_pdf)
    assert len(before.pages)==len(after.pages)==2
    assert before.pages[1].extract_text()==after.pages[1].extract_text()
    first=after.pages[0].extract_text()
    for row in replacements.values():
        assert all(value in first for value in row)
    assert '30 scenes' in first and '60 for Ours' in first
    rendered=pypdfium2.PdfDocument(str(staged_pdf))
    rendered[0].render(scale=1.3).to_pil().save(review_dir/'table_review.png')
    rendered.close()
    if deploy:
        out=HERE/'mbcam48_means.json'
        temp=out.with_suffix('.json.part')
        temp.write_text(json.dumps(totals,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        temp.replace(out)
        staging.replace(source)
        staged_pdf.replace(pdf)
        assert read(out)==json.loads(json.dumps(totals))
        print('Published the 60-scene mbcam48 results to Table 1.',flush=True)


if __name__ == '__main__':
    publish(collect(),HERE,deploy=True)

