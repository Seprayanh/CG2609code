#!/usr/bin/env python3
"""[Table 3, GPU ablation] Build isolated G1/G2 GPU ablation binary (gps_headless_ablation) against an existing Graphics build.

Compatible with both Graphics main (a77c000, patches 0001-0005) and pre-merge cbccd83 (patches 0001-0010),
because all transformations match pure C++/CUDA AST anchors rather than comment line numbers.

Prerequisites:
  1. Build stock gps_headless first (`bash scripts/apply_patches.sh --force && bash scripts/build_gps.sh` in `conda activate gps`).
  2. Run in `conda activate gps`:
       python build_ablation.py --graphics-dir /path/to/Graphics --out-dir ./build_ablation
"""
import argparse
import difflib
from pathlib import Path
import re
import shlex
import subprocess

REL = 'src/core/rendering/passes/gaussian_point_splatting.cu'

def replace_once(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f'Expected one match: {old!r}, got {text.count(old)}')
    return text.replace(old,new,1)

def extract(text,name):
    start=text.index(f'__global__ void {name}(')
    left=text.index('(',start)
    right=text.index('\n) {',left)
    parameters=text[left+1:right]
    depth=1
    first=right+4
    pos=first
    while depth:
        depth+=(text[pos]=='{')-(text[pos]=='}')
        pos+=1
    body=text[first:pos-1]
    tokens=re.sub(r'//[^\n]*','',parameters)
    args=', '.join(re.search(r'(\w+)\s*$',arg)[1] for arg in tokens.split(','))
    return parameters,body,args

def declarations(params,body,name,template='',suffix=''):
    return f'{template}__device__ __forceinline__ void {name}({params}{suffix}\n) {{{body}}}\n'

def make_source(source: Path):
    stock=source.read_text(encoding='utf-8')
    text=stock
    header='''
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Experiment-only switch. The standard dispatcher and kernels stay the default.
static int gpuAblationMode() {
    const char* mode = std::getenv("GPS_GPU_ABLATION");
    if (mode && std::strcmp(mode, "G1") == 0) return 1;
    if (mode && std::strcmp(mode, "G2") == 0) return 2;
    return 0;
}

template<typename Kernel>
static void logAblationResources(const char* label, Kernel kernel) {
    cudaFuncAttributes info{};
    cudaError_t status = cudaFuncGetAttributes(&info, kernel);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    std::fprintf(stderr, "GPU_ABLATION %s registers=%d local_bytes=%zu shared_bytes=%zu\\n",
        label, info.numRegs, info.localSizeBytes, info.sharedSizeBytes);
}
'''
    text=replace_once(text,'#include <stdexcept>','#include <stdexcept>\n'+header)

    pre_params,pre_body,pre_args=extract(stock,'preprocessGaussiansKernel')
    pre_helper=declarations(pre_params,pre_body,'gpuAblationPreprocess','template<bool INTERLEAVED>\n')
    pre_single=f'''
{pre_helper}
__global__ void gpuAblationPreprocessUnified({pre_params}
) {{
    if (camFx.interleaved) gpuAblationPreprocess<true>({pre_args});
    else gpuAblationPreprocess<false>({pre_args});
}}

'''
    text=replace_once(text,'static void launch_preprocessKernel(',pre_single+'static void launch_preprocessKernel(')
    text=replace_once(text,'auto kernel = interleaved ? preprocessGaussiansKernel<true> : preprocessGaussiansKernel<false>;', '''
    auto kernel = interleaved ? preprocessGaussiansKernel<true> : preprocessGaussiansKernel<false>;
    if (gpuAblationMode() == 1) kernel = gpuAblationPreprocessUnified;
    static bool resource_logged = false;
    if (!resource_logged) {
        logAblationResources("preprocess", kernel);
        resource_logged = true;
    }
'''.strip())

    plain_params,plain_body,plain_args=extract(stock,'splatGaussianPointsKernel')
    il_params,il_body,il_args=extract(stock,'splatGaussianPointsKernelInterleaved')
    local_shared='__shared__ uint32_t s_stage[GPSDOF_COMPACT_MAX_BLOCK * GpsDof::CompactStage<MOTION>::STRIDE];'
    il_body=replace_once(il_body,local_shared,'// Unified kernel supplies the shared staging buffer.')
    plain=declarations(plain_params,plain_body,'gpuAblationSplatPlain')
    inter=declarations(il_params,il_body,'gpuAblationSplatInterleaved',
                       'template<int R, bool MOTION, bool COMPACT>\n',', uint32_t* s_stage')
    branches=[]
    for order in (2,4):
        branches.append(f'''
    if (camFx.R == {order}) {{
        if (camFx.compaction) {{
            if (motion) gpuAblationSplatInterleaved<{order}, true, true>({il_args}, stage);
            else gpuAblationSplatInterleaved<{order}, false, true>({il_args}, stage);
        }} else {{
            if (motion) gpuAblationSplatInterleaved<{order}, true, false>({il_args}, stage);
            else gpuAblationSplatInterleaved<{order}, false, false>({il_args}, stage);
        }}
        return;
    }}
''')
    unified=f'''
{plain}
{inter}
__global__ void gpuAblationSplatUnified({il_params}
) {{
    if (!camFx.interleaved) {{
        gpuAblationSplatPlain({plain_args});
        return;
    }}
    __shared__ uint32_t stage[GPSDOF_COMPACT_MAX_BLOCK * GpsDof::CompactStage<true>::STRIDE];
    const bool motion = camFx.camera_motion_enabled || camFx.object_motion_enabled;
    {''.join(branches)}
    if (motion) gpuAblationSplatInterleaved<1, true, false>({il_args}, stage);
    else gpuAblationSplatInterleaved<1, false, false>({il_args}, stage);
}}

'''
    text=replace_once(text,'static void launch_splatPointsKernel(',unified+'static void launch_splatPointsKernel(')

    text=replace_once(text,'template<int R, bool MOTION, bool DOF>\n__device__ __forceinline__ void splatGaussianPointInterleavedCompact(',
                      'template<int R, bool MOTION, bool DOF, bool EARLY_CLASS_TEST = true>\n'
                      '__device__ __forceinline__ void splatGaussianPointInterleavedCompact(')
    begin=text.index('\n#pragma unroll (CLASS_TEST_UNROLL)',text.index('auto draw = [&](uint32_t& accepted)'))
    end=text.index('\n\t\treturn q0;',begin)
    classify=text[begin:end]
    text=text[:begin]+'''
        if constexpr (EARLY_CLASS_TEST) {'''+classify+'''
        } else {
            // Retain every (draw,class) pair from each valid lane. The consumer
            // applies the same class predicate after computing the splat.
            accepted = (1u << N) - 1u;
        }
'''.rstrip()+text[end:]
    needle='ext, conic, GpsDof::stage_float(st[ST::OPACITY]), up_width, up_height, x, y, z_s)) continue;'
    text=replace_once(text,needle,needle+'''
            if constexpr (!EARLY_CLASS_TEST) {
                int checked_class = s;
                // Keep the late predicate dependent on the successful splat.
                asm volatile("" : "+r"(checked_class) : "r"(x), "r"(y));
                if (!GpsDof::class_hit<R, MOTION, DOF>(c_interleaveSamples.lens_px_x[checked_class],
                    c_interleaveSamples.lens_px_y[checked_class], c_interleaveSamples.shutter[checked_class], checked_class,
                    q0, g_s, motion_s, z_open_s, dz_s, inv_zf, g_max)) continue;
            }
'''.rstrip())
    text=replace_once(text,'template<int R, bool MOTION, bool COMPACT>\n__global__ void splatGaussianPointsKernelInterleaved(',
                      'template<int R, bool MOTION, bool COMPACT, bool EARLY_CLASS_TEST = true>\n'
                      '__global__ void splatGaussianPointsKernelInterleaved(')
    mark='#define GPSDOF_SPLAT_ILC(DD) splatGaussianPointInterleavedCompact<R, MOTION, DD>'
    # The original global kernel occurs before the independent G1 inline body.
    offset=text.index(mark)
    text=text[:offset]+text[offset:].replace(mark,mark[:-1]+', EARLY_CLASS_TEST>',1)
    text=replace_once(text,'int blockSize = suggestBlockSize(kernel);\n\tif (compact) {', '''
    const int gpu_ablation = gpuAblationMode();
    if (gpu_ablation == 1) kernel = gpuAblationSplatUnified;
    if (gpu_ablation == 2) {
        if (!compact || camFx.R != 2 || !camFx.dof_enabled || camFx.camera_motion_enabled || camFx.object_motion_enabled)
            throw std::runtime_error("G2 requires compacted R=2 DoF-only rendering");
        kernel = splatGaussianPointsKernelInterleaved<2, false, true, false>;
    }
    static bool resource_logged = false;
    if (!resource_logged) {
        logAblationResources("splat", kernel);
        resource_logged = true;
    }
    int blockSize = suggestBlockSize(kernel);
    if (compact) {'''.strip())
    return stock,text



def run(args, logfile, cwd, mode='w'):
    with logfile.open(mode, encoding='utf-8') as stream:
        stream.write(shlex.join(map(str, args)) + '\n')
        stream.flush()
        subprocess.run(args, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--graphics-dir', type=Path, default=here.parents[1] / 'Graphics',
                        help='Path to Graphics repository where build/gps/build/gps_headless was built')
    parser.add_argument('--out-dir', type=Path, default=here / 'build_ablation',
                        help='Output directory for gps_headless_ablation, patched .cu, patch diff, and ptxas.log')
    args = parser.parse_args()

    gps_dir = args.graphics_dir.resolve() / 'build/gps'
    build_dir = gps_dir / 'build'
    source = gps_dir / REL
    if not source.is_file() or not (build_dir / 'build.ninja').is_file():
        raise FileNotFoundError(
            f'Stock GPS build not found under {build_dir}. '
            f'Please build stock gps_headless in {args.graphics_dir} first.'
        )

    work = args.out_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    stock, text = make_source(source)
    alternate = work / 'gaussian_point_splatting.cu'
    alternate.write_text(text, encoding='utf-8')
    diff = difflib.unified_diff(stock.splitlines(True), text.splitlines(True), 'a/' + REL, 'b/' + REL)
    (work / 'gpu_ablation.patch').write_text(''.join(diff), encoding='utf-8')

    commands = subprocess.check_output(['ninja', '-t', 'commands', 'gps_headless'], cwd=build_dir, text=True).splitlines()
    old_obj = 'CMakeFiles/gps_headless.dir/' + REL + '.o'
    old_link = 'CMakeFiles/gps_headless.dir/cmake_device_link.o'
    new_obj = work / 'gaussian_point_splatting.cu.o'
    new_link = work / 'cmake_device_link.o'
    output = work / 'gps_headless_ablation'

    compile_cmd = shlex.split(next(line for line in commands if line.endswith(f'-o {old_obj}')))
    compile_cmd = [
        str(alternate) if Path(arg).resolve() == source.resolve() or arg == str(source)
        else str(new_obj) if arg == old_obj
        else str(new_obj) + '.d' if arg == old_obj + '.d'
        else arg
        for arg in compile_cmd
    ]
    compile_cmd.insert(1, '-I' + str(source.parent))
    run(compile_cmd, work / 'ptxas.log', cwd=build_dir)

    device_link = shlex.split(next(line for line in commands if f'-o {old_link}' in line and '-dlink ' in line))
    device_link = [str(new_obj) if arg == old_obj else str(new_link) if arg == old_link else arg for arg in device_link]
    run(device_link, work / 'link.log', cwd=build_dir)

    cmd = shlex.split(next(line for line in commands if ' -o gps_headless ' in line and line.startswith(': &&')))
    assert cmd[:2] == [':', '&&'] and cmd[-2:] == ['&&', ':']
    values = {old_obj: str(new_obj), old_link: str(new_link), 'gps_headless': str(output)}
    run([values.get(arg, arg) for arg in cmd[2:-2]], work / 'link.log', cwd=build_dir, mode='a')
    print(f'[OK] Built gps_headless_ablation -> {output}', flush=True)
    print(f'[OK] Compiler register/local-memory log -> {work / "ptxas.log"}', flush=True)


if __name__ == '__main__':
    main()
