"""[Tables 1-3, publishing] Publish the experiment tables after all validation gates pass."""
import os
import re
import sys

import pypdfium2
from pypdf import PdfReader

from aggregate import HERE, METHODS, MODES, VARIANTS, METRICS, SAMPLING, PROJECT, RESULTS, read, save

sys.path.insert(0, str(PROJECT / 'scripts'))
import build_experiment_plan_pdf as pdf_builder


def publish(data, review_dir, deploy):
    methods, sampling, gpu = (data[k] for k in ('methods', 'sampling', 'gpu'))
    destination = PROJECT / 'docs/experiment_supplement_plan.md'
    source = destination.read_text(encoding='utf-8')
    changed = {}
    lines = []
    for line in source.splitlines():
        if line.startswith('**2026-12-04'):
            line = re.sub(r'，2026-[0-9-]+[^。]*。', '，2026-12-12 新批次实验。', line, count=1)
        elif line.startswith('**Table 1.'):
            line = ('**Table 1. Full-image quality comparison.** '
                    'DoF means cover 167 cases for 3DGS and GPS and 177 for the other methods. '
                    'Motion blur uses bicycle only.')
        elif line.startswith('> 3DGS 与 GPS'):
            line = ('> 3DGS 与 GPS 为针孔基线。景深参考使用 256 个薄透镜样本。90 个真实场景和 87 个物品纳入景深均值，'
                    '其中 10 个真实场景已测后三种方法。五种方法共同覆盖 167 例。'
                    '[分组结果与共同样例均值](../results/dof16/extension_experiment/final_means.json)。')
        elif line.startswith('景深按样例等权汇总'):
            line = ('景深均值按种子、视角、样例依次等权汇总。真实场景使用三个视角，物品使用一个视角。'
                    '[本批 60 个样例与相机](../results/dof16/extension_experiment/cases.json)。')
        elif line.startswith('**Table 2.'):
            line = ('**Table 2. Sampling ablation and joint DoF and motion blur.** '
                    'Each row is averaged over 65 cases.')
        elif line.startswith('> 本次结果为 stump') or line.startswith('> 本次采样均值来自'):
            line = ('> 本次采样均值来自 35 个真实场景和 30 个物品。真实场景每个三个视角、三个种子，物品每个一个视角、种子 17。'
                    '新增样例按固定焦点区域裁剪。S4 使用三维 Sobol 联合参考，半数样本与全数样本的参考图对照须达到 40 dB PSNR。')
        elif line.startswith('**Table 3.'):
            line = ('**Table 3. GPU output consistency and resource usage.** '
                    'Output metrics are case-weighted means over 65 cases and 135 views.')
        elif line.startswith('> 本轮使用 RTX 3060') or line.startswith('> GPU 样例使用 RTX 3060'):
            line = ('> GPU 样例使用 RTX 3060、64 帧、种子 17 和 `ld_fixed_jitter`。'
                    '逐视角统计差异像素数、最大绝对像素差、PFM 逐字节一致率，再对视角和样例依次等权平均。'
                    '总体最大绝对差保存在汇总 JSON 中。')
        elif line.startswith('> 表中资源为 splat kernel'):
            line = ('> 表中资源为同一编译版本的 splat kernel 每线程用量，经 CUDA 运行时与 ptxas 交叉核对。'
                    'G1 同时合并预处理的模式分支。'
                    '[逐组汇总](../results/dof16/extension_experiment/final_means.json)。')
        elif line.startswith('| '):
            cells = [x.strip() for x in line.strip('|').split('|')]
            method = cells[0].strip('*')
            variant = method.split(':', 1)[0]
            if len(cells)==9 and method in METHODS:
                values = methods['all_available'][method]['mean']
                cells[1:5] = [f'{values[k]:.{2 if k=="psnr" else 3}f}' for k in METRICS]
                changed[method] = cells[1:5]
            elif variant in MODES:
                values = sampling['all_available'][variant]
                cells[2:] = [f'{values[k]:.{d}f}' for k,d in zip(SAMPLING,(2,2,3,3,3,4))]
                changed[variant] = cells[2:]
            elif cells[0]=='GPU variant':
                cells[3:] = ['Mean differing<br>pixels per view ↓', 'Mean view max.<br>absolute difference ↓',
                             'Mean byte-identical<br>PFMs ↑']
            elif variant in VARIANTS:
                values = gpu['all_available'][variant]
                cells[1:3] = [str(values['splat'][k]) for k in ('registers_per_thread','local_bytes_per_thread')]
                if variant != 'G0':
                    cells[3:] = [f"{values['mean_differing_pixels']:.4f}", f"{values['mean_view_max']:.7g}",
                                 f"{values['byte_match_rate']:.2%}"]
                changed[variant] = cells[1:]
            line = '| '+' | '.join(cells)+' |'
        lines.append(line)
    assert set(changed)==set((*METHODS,*MODES,*VARIANTS))
    staging = destination.with_name('.experiment_supplement_plan_review.md')
    staging.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    pdf_out = review_dir / 'experiment_supplement_plan_review.pdf'
    pdf_builder.SOURCE, pdf_builder.OUTPUT = staging, pdf_out
    os.environ.setdefault('PLAN_FONT_REGULAR', 'C:/Windows/Fonts/msyh.ttc'); os.environ.setdefault('PLAN_FONT_BOLD', 'C:/Windows/Fonts/msyhbd.ttc')
    pdf_builder.build()
    extracted = '\n'.join(page.extract_text() for page in PdfReader(pdf_out).pages)
    for cells in changed.values():
        assert all(v in extracted for v in cells)
    shown = pypdfium2.PdfDocument(str(pdf_out))
    assert len(shown)==2
    for i in range(len(shown)):
        shown[i].render(scale=1.3).to_pil().save(review_dir / f'table_review_{i+1}.png')
    shown.close()
    if deploy:
        staging.replace(destination)
        pdf_out.replace(destination.with_suffix('.pdf'))
        save(RESULTS / 'all_case_means.json', methods)
        print('Published Table 1, Table 2, and Table 3.', flush=True)
    else:
        staging.unlink()


if __name__=='__main__':
    publish(read(HERE / 'final_means.json'), HERE, deploy=True)


