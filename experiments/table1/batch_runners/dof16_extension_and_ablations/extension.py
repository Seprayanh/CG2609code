"""[Tables 1-3, balanced extension cohort] Run the extension experiments and preserve the scored results and comparison images."""
import argparse
from contextlib import contextmanager
import fcntl
import importlib.util
from pathlib import Path
import sys
import traceback

import torch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
MODELS = RESULTS.parents[1] / 'data/models'
sys.path.insert(0, str(RESULTS / 'next_cohort_protocol'))
import run_cohort as cohort

WORK = HERE / 'run'
POINT = Path('point_cloud/iteration_30000/point_cloud.ply')
read, save = cohort.read, cohort.save
HISTORICAL = {
    'gpu': ('11_gpu_ablation_five_scenes_2026-12-10', 'run_gpu_ablation'),
    'sampling': ('08_sampling_joint_five_real_scenes_2026-12-10', 'score_sampling'),
}


def import_historical(name):
    folder, script = HISTORICAL[name]
    path = cohort.RUNS / folder / 'protocol' / (script + '.py')
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(script, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compact_case(root, keep_sampling_inputs):
    for path in root.rglob('*.pfm'):
        if keep_sampling_inputs:
            if path.parent == root / 'reference':
                continue
        path.unlink()


def run_methods(case):
    root = WORK / case['kind'] / case['name']
    if not (root / 'sampling_mean.json').exists():
        cohort.run_scene(case, WORK, compact_output=True)
        compact_case(root, keep_sampling_inputs=True)


def run_phase(cases, phase):
    failures = []
    for case in cases:
        name = case['name']
        print(f'[{phase.__name__}] {case["kind"]}/{name}', flush=True)
        try:
            phase(case)
        except Exception:
            failures.append(name)
            with (HERE / 'failures.log').open('a', encoding='utf8') as log:
                log.write(f'{phase.__name__} {name}\n{traceback.format_exc()}\n')
            traceback.print_exc()
        finally:
            torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(f'{phase.__name__} incomplete: {failures}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--phase', choices=['methods', 'sampling', 'gpu', 'all'], default='all')
    cli.add_argument('--scene', action='append')
    args = cli.parse_args()
    with (HERE / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from select_cases import plan
        torch.set_num_threads(2)
        cases = plan()
        active = cases if not args.scene else [c for c in cases if c['name'] in args.scene]
        if args.phase in ('methods', 'all'):
            run_phase(active, run_methods)
            cohort.publish(cases, WORK)
        if args.phase in ('sampling', 'gpu', 'all'):
            from ablations import run_sampling, run_gpu
            if args.phase in ('sampling', 'all'):
                run_phase(active, run_sampling)
            if args.phase in ('gpu', 'all'):
                run_phase(active, run_gpu)
        if args.phase == 'all' and not args.scene:
            from aggregate import aggregate_all
            aggregate_all(cases)


if __name__ == '__main__':
    main()


