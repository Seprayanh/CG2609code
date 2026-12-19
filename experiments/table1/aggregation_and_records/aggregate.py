"""[Tables 1-3, aggregation] Aggregate completed extension results and prepare the experiment tables."""
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent
PROJECT = RESULTS.parents[1]
WORK = HERE / 'run'
METRICS = ('psnr', 'ssim', 'lpips', 'flip')
SAMPLING = ('psnr_at_16', 'psnr_at_64', 'ssim_at_64', 'lpips_at_64', 'flip_at_64', 'crop_rmse_at_64')
METHODS = ('3DGS', 'GPS', 'DOF-GS', 'DoF-Gaussian', 'Ours')
MODES = ('S1', 'S2', 'S3', 'S4')
VARIANTS = ('G0', 'G1', 'G2', 'G3')


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    staging = path.with_suffix('.json.part')
    staging.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    staging.replace(path)


def metric_mean(rows, keys):
    result = {key: mean(row[key] for row in rows) for key in keys}
    assert all(math.isfinite(value) for value in result.values())
    return result


def method_table(cases):
    index = {}
    for group, path in (('real_scenes', 'scene_means.json'), ('objects', 'object_scene_means.json')):
        for row in read(RESULTS / path)['records']:
            key = (group, row['scene'], row['method'].removeprefix('Official '))
            assert key not in index
            index[key] = row['mean']
    for path in (RESULTS / 'next_cohort_scene_means').glob('*/*/*_scene_mean.json'):
        row = read(path)
        key = (path.parents[1].name, row['scene'], row['method'].removeprefix('Official '))
        assert path.parent.name == row['scene'] and key not in index and row['effect'] == 'dof16'
        index[key] = row['mean']
    added = {(c['kind'], c['name']) for c in cases}
    all_cases = {(g,s) for g,s,_ in index}
    common = {row for row in all_cases if all((*row, method) in index for method in METHODS)}
    assert len(index) == 865 and len(all_cases) == 177 and len(common) == 167 and added <= common

    def cohort_means(keys):
        output = {}
        for method in METHODS:
            rows = [index[(*row, method)] for row in sorted(keys) if (*row, method) in index]
            output[method] = dict(n=len(rows), mean=metric_mean(rows, METRICS))
        return output

    return dict(effect='dof16', aggregation='Equal weight per case after seed and view averaging',
        all_available=cohort_means(all_cases), matched=cohort_means(common), extension=cohort_means(added),
        real_scenes=cohort_means({row for row in all_cases if row[0]=='real_scenes'}),
        objects=cohort_means({row for row in all_cases if row[0]=='objects'}), cases=sorted(all_cases),
        missing={row[1]:[m for m in METHODS if (*row,m) not in index] for row in sorted(all_cases-common)})


def item_root(case):
    return WORK / case['kind'] / case['name']


def sampling_table(cases):
    old = read(RESULTS / 'sampling_ablation_s1_s4/per_scene_means.json')
    new = {}
    for case in cases:
        item = read(item_root(case) / 'sampling_mean.json')
        assert item['scene'] == case['name'] and item['view_count'] == len(case['views'])
        assert item['scene'] not in new and item['scene'] not in old
        new[item['scene']] = item['methods']
    all_rows = old | new

    def subset(selected):
        return {mode:metric_mean([all_rows[s][mode]['mean'] for s in selected], SAMPLING) for mode in MODES}

    return dict(n=len(all_rows), old_cases=list(old), extension_cases=list(new), all_available=subset(all_rows),
                extension=subset(new), real_scenes=subset([*old, *(c['name'] for c in cases if c['kind']=='real_scenes')]),
                objects=subset([c['name'] for c in cases if c['kind']=='objects']))


def gpu_table(cases):
    source = RESULTS / 'gpu_ablation_g0_g3'
    old = read(source / 'summary.json')
    historical = read(source / 'per_view.json')
    records = {(scene, variant):[r for r in historical if r['scene']==scene and r['variant']==variant]
               for scene in old['scenes'] for variant in VARIANTS}
    new = set()
    for case in cases:
        root = item_root(case)
        item = read(root / 'gpu_mean.json')
        assert item['binary_sha256'] == old['binary_sha256'] and item['scene'] == case['name']
        rows = read(root / 'gpu_ablation/comparison.json')
        new.add(case['name'])
        for variant in VARIANTS:
            assert item['variants'][variant]['resources'] == old['resources'][variant]
            assert len(rows[variant]) == len(case['views']) and (case['name'], variant) not in records
            records[case['name'], variant] = rows[variant]

    def subset(scenes):
        output = {}
        for variant in VARIANTS:
            grouped = [records[scene, variant] for scene in scenes]
            rows = [row for group in grouped for row in group]
            output[variant] = dict(old['resources'][variant], cases=len(grouped), views=len(rows),
                mean_differing_pixels=mean(mean(r['differing_pixels'] for r in group) for group in grouped),
                mean_view_max=mean(mean(r['max_absolute_pixel_difference'] for r in group) for group in grouped),
                byte_match_rate=mean(mean(r['pfm_byte_identical'] for r in group) for group in grouped),
                differing_pixels_total=sum(r['differing_pixels'] for r in rows),
                global_max_absolute_pixel_difference=max(r['max_absolute_pixel_difference'] for r in rows))
            if all('gpu_ms_median' in row for row in rows):
                output[variant]['mean_of_view_median_gpu_ms'] = mean(
                    mean(r['gpu_ms_median'] for r in group) for group in grouped)
        return output

    return dict(binary_sha256=old['binary_sha256'], old_cases=old['scenes'], extension_cases=sorted(new),
                all_available=subset(sorted(new | set(old['scenes']))), extension=subset(sorted(new)),
                real_scenes=subset(old['scenes']+[c['name'] for c in cases if c['kind']=='real_scenes']),
                objects=subset([c['name'] for c in cases if c['kind']=='objects']))


def aggregate_all(cases):
    assert len(cases)==60
    result = dict(methods=method_table(cases), sampling=sampling_table(cases), gpu=gpu_table(cases))
    save(HERE / 'final_means.json', result)
    print('All three experiment tables have verified means.', flush=True)


if __name__ == '__main__':
    aggregate_all(read(HERE / 'cases.json'))


