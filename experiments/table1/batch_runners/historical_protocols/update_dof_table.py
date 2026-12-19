"""[Tables 1-2, early-cohort protocol] Write the five-method ten-scene means into the existing Table 1."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from pypdf import PdfReader

ROOT=Path(os.environ.get('SCPS_PROJECT_WIN', 'C:/Users/rex/Desktop/CG/Graphics'))
RUN=Path(__file__).resolve().parents[1]
STAGE=RUN/'table-review'
MD=ROOT/'docs/experiment_supplement_plan.md'
PDF=MD.with_suffix('.pdf')
KEYS=('psnr','ssim','lpips','flip')
METHODS={'3DGS':'3DGS','GPS':'GPS','DOF-GS':'Official DOF-GS',
         'DoF-Gaussian':'Official DoF-Gaussian','Ours':'Ours'}


def render():
    stage=RUN/'publication'
    result=json.loads((stage/'ten_scene_means.json').read_bytes())
    methods={r['method']:r['mean'] for r in result['methods']}
    assert result['scene_count']==10 and set(methods)==set(METHODS.values())
    old=MD.read_text(encoding='utf-8')
    expected={}
    out=[]
    for line in old.splitlines():
        if line.startswith('**表 1.') or line.startswith('**Table 1.'):
            line=('**Table 1. Full-image quality comparison.** The dof16 columns give equal-weight '
                  'means over 10 real scenes, with three fixed views per scene.')
        elif line.startswith('| '):
            cells=[cell.strip() for cell in line.strip('|').split('|')]
            method=cells[0].strip('*')
            if method in METHODS and len(cells)==9:
                values=methods[METHODS[method]]
                cells[1:5]=[f'{values[k]:.{2 if k=="psnr" else 3}f}' for k in KEYS]
                expected[method]=cells[1:]
                line='| '+' | '.join(cells)+' |'
        elif line.startswith('> 3DGS / GPS 的针孔对照及已有运动模糊数值'):
            line=('> 3DGS 与 GPS 使用针孔渲染，和其余三个方法使用同一组相机与 256 样本薄透镜参考。'
                  '真实场景的 GPS 与 Ours 每个视角均以三个种子各累积 64 帧。运动模糊栏沿用 bicycle 三视角的数据。'
                  '完整指标见[十场景景深结果](../results/dof16/ten_scene_means.json)。')
        elif line.startswith('固定输出宽 1920、2×2'):
            line=line.replace('固定输出宽 1920、2×2 内部超采样；',
                              '固定输出宽 1920。3DGS 在输出尺寸渲染，GPS 与三种景深方法用 2×2 内部超采样。',1)
        elif line.startswith('景深三方法对比'):
            line=line.replace('景深三方法对比','景深五方法对比',1)
        elif line.startswith('真实场景完成三种方法后'):
            line=('真实场景的[对比图](../results/dof16/real_scene_comparisons/)每行使用一个固定视角。'
                  '各列依次为 3DGS、GPS、DOF-GS、DoF-Gaussian、Ours 和薄透镜参考。'
                  '[物品对比图](../results/dof16/blender_qualitative/method_comparison/01_methods_dof16.png)'
                  '同图展示七个物品的主视角及局部裁剪。[七物品平均指标](../results/dof16/seven_object_means.json)。')
        out.append(line)
    assert set(expected)==set(METHODS)
    edited='\n'.join(out)+'\n'
    assert old.split('<!-- pagebreak -->',1)[1]==edited.split('<!-- pagebreak -->',1)[1]
    STAGE.mkdir(exist_ok=True)
    md,pdf=STAGE/MD.name,STAGE/PDF.name
    md.write_text(edited,encoding='utf-8')
    spec=importlib.util.spec_from_file_location('plan',ROOT/'scripts/build_experiment_plan_pdf.py')
    plan=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    plan.SOURCE,plan.OUTPUT=md,pdf
    os.environ.setdefault('PLAN_FONT_REGULAR','C:/Windows/Fonts/msyh.ttc')
    os.environ.setdefault('PLAN_FONT_BOLD','C:/Windows/Fonts/msyhbd.ttc')
    plan.build()
    prior,result=PdfReader(PDF),PdfReader(pdf)
    assert len(prior.pages)==len(result.pages)==2
    assert prior.pages[1].extract_text()==result.pages[1].extract_text()
    text=' '.join(result.pages[0].extract_text().split())
    for method,vals in expected.items():
        assert f"{method} {' '.join(vals)}" in text, method
    subprocess.run(['pdftoppm','-r','125','-png',str(pdf),str(STAGE/'page')],check=True)


def publish():
    for target in (MD,PDF):
        stage=target.with_suffix(target.suffix+'.part')
        source=(STAGE/target.name).read_bytes()
        stage.write_bytes(source)
        stage.replace(target)
        assert target.read_bytes()==source


if __name__=='__main__':
    publish() if '--publish' in sys.argv else render()
