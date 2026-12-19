"""[Tables 1-2, early-cohort protocol] Score a paired Ours re-run and make the four-column DoF comparison."""

import os
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FIELDS = ('psnr', 'ssim', 'lpips', 'flip')


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def hash_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_gps(report, job):
    expected = dict(camera_index=job['camera_index'], frames=64, supersampling_factor=2,
                    samples_per_pixel=1, method='interleaved', interleave=2,
                    frame_sampler='ld_fixed_jitter', compacted_kernel=True, run_seed=job['seed'])
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Unexpected GPS settings for {job["name"]}')
    effects = report['effects']
    if (not effects['dof_enabled'] or effects['camera_motion_blur'] or effects['object_motion']
            or effects['coc_max_px'] != 0 or not effects['scale_alpha_cutoff']):
        raise ValueError(f'Unexpected GPS effects for {job["name"]}')
    for tag in ('aperture_radius', 'focus_distance'):
        if not math.isclose(effects[tag], job['dof'][tag], rel_tol=1e-6):
            raise ValueError(f'{tag} differs from frozen shared configuration')


def prepare(run, first, second, jobs):
    if any((p / 'jobs_dof16.json').read_bytes() != (run / 'jobs_dof16.json').read_bytes() for p in (first, second)):
        raise ValueError('Lens manifest differs from an official baseline run')
    crops = {}
    with (second / 'metrics_crops.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            crops.setdefault(row['sample'], []).append(dict(name=row['crop'], rect=list(map(int, row['rect'].split(',')))))
    pairs, sources = [], {}
    for job in jobs:
        name = job['name'].split('_ours_')[0]
        local = run / 'samples' / name
        local.mkdir(parents=True, exist_ok=True)
        ref = local / 'reference.pfm'
        if name not in sources:
            source = first / 'samples' / name
            for suffix in ('pfm', 'png'):
                filename = f'reference.{suffix}'
                if not (local / filename).exists():
                    shutil.copyfile(source / filename, local / filename)
            shutil.copyfile(source / 'reference_config.json', local / 'reference_config.json')
            digest = hash_file(ref)
            for baseline in (first, second):
                if hash_file(baseline / 'samples' / name / 'reference.pfm') != digest:
                    raise ValueError(f'Reference differs from baseline for {name}')
            sources[name] = {'first_run': str(source / 'reference.pfm'), 'sha256': digest}
        test = run / 'gps' / (job['name'] + '.pfm')
        config = read_json(test.with_suffix('.json'))
        verify_gps(config, job)
        if not test.is_file() or not test.with_suffix('.png').is_file():
            raise FileNotFoundError(test)
        pairs.append(dict(test=str(test), ref=str(ref), crops=crops.get(name, []),
                          meta=dict(sample=name, camera=f'c{job["camera_index"]:03}', seed=job['seed'],
                                    frames=64, effect='dof16', method='Ours')))
    write_json(run / 'protocol/reference_provenance.json', sources)
    write_json(run / 'metrics_manifest.json', {'pairs': pairs})
    return pairs


def score(run, pairs, metrics, io, seeds):
    crops = []
    rows = metrics.evaluate_manifest(run / 'metrics_manifest.json', crop_rows=crops)
    if len(rows) != len(pairs) or any(not math.isfinite(r[f]) for r in rows for f in FIELDS):
        raise ValueError('Missing or invalid metrics for one or more view/seed pairs')
    metrics.write_csv(rows, run / 'metrics.csv')
    metrics.write_csv(crops, run / 'metrics_crops.csv')
    manifest, by_view = [], []
    for row, pair in zip(rows, pairs):
        sample = run / 'samples' / row['sample']
        seed_dir = sample / f'seed_{row["seed"]}'
        seed_dir.mkdir(exist_ok=True)
        test, ref = map(Path, (pair['test'], pair['ref']))
        pred, target = map(io.read_pfm, (test, ref))
        if any(im.shape != (1276, 1920, 3) or not np.isfinite(im).all() for im in (pred, target)):
            raise ValueError(f'Invalid PFM for {test}')
        error = np.abs(np.clip(pred, 0, 1) - np.clip(target, 0, 1)).mean(axis=2)
        io.write_pfm(seed_dir / 'absolute_rgb_error.pfm', error)
        io.write_png(seed_dir / 'absolute_rgb_error.png', error / 0.2)
        for crop in pair['crops']:
            x0, y0, x1, y1 = crop['rect']
            destination = seed_dir / crop['name']
            destination.mkdir(exist_ok=True)
            io.write_png(destination / 'ours.png', pred[y0:y1, x0:x1])
            io.write_png(destination / 'reference.png', target[y0:y1, x0:x1])
            io.write_png(destination / 'absolute_rgb_error.png', error[y0:y1, x0:x1] / 0.2)
        write_json(seed_dir / 'metrics.json', row)
        manifest.append(dict(sample=row['sample'], seed=row['seed'], status='passed',
                             render=str(test.relative_to(run)), reference=str(ref.relative_to(run)),
                             log=str(test.with_suffix('.json').relative_to(run)),
                             figures_and_scores=str(seed_dir.relative_to(run))))
        print(test.stem, {f: row[f] for f in FIELDS}, flush=True)
    write_json(run / 'sample_manifest.json', manifest)

    for view in sorted({row['camera'] for row in rows}):
        group = [row for row in rows if row['camera'] == view]
        by_view.append(dict(camera=view, seeds=len(group), **{f: mean(row[f] for row in group) for f in FIELDS},
                            **{f'{f}_sd': stdev(row[f] for row in group) for f in FIELDS}))
    metrics.write_csv(by_view, run / 'metrics_by_view.csv')
    by_seed = {seed: {f: mean(row[f] for row in rows if row['seed'] == seed) for f in FIELDS} for seed in seeds}
    return {'method': 'Ours', 'effect': 'dof16', 'frames': 64, 'mean': {f: mean(row[f] for row in rows) for f in FIELDS},
            'sd_of_three_seed_means': {f: stdev(group[f] for group in by_seed.values()) for f in FIELDS},
            'mean_by_seed_over_views': by_seed, 'by_view': by_view}


def comparison(run, first, second, figure_seed):
    width, height, label_w, margin, gap, top = 488, 324, 87, 24, 14, 64
    left = margin + label_w
    canvas = Image.new('RGB', (left + 4 * width + 3 * gap + margin, top + 3 * height + 2 * gap + margin), 'white')
    draw = ImageDraw.Draw(canvas)
    bold = ImageFont.truetype(os.path.join(os.environ.get('SCPS_FONT_DIR', '/mnt/c/Windows/Fonts'), 'arialbd.ttf'), 22)
    small = ImageFont.truetype(os.path.join(os.environ.get('SCPS_FONT_DIR', '/mnt/c/Windows/Fonts'), 'arial.ttf'), 15)
    columns = ('Official DOF-GS', 'Official DoF-Gaussian', 'Ours · 64 frames', 'Thin-lens reference · 256 samples')
    for i, label in enumerate(columns):
        draw.text((left + i * (width + gap) + width / 2, 39), label, font=bold, fill='#18242f', anchor='mm')
    for i, view in enumerate((0, 50, 100)):
        camera, y = f'c{view:03}', top + i * (height + gap)
        sample = f'bicycle_{camera}_dof16'
        draw.text((margin, y + height / 2 - 22), camera, font=bold, fill='#18242f')
        draw.text((margin, y + height / 2 + 6), 'bicycle', font=small, fill='#46535c')
        draw.text((margin, y + height / 2 + 24), 'dof16', font=small, fill='#46535c')
        sources = (first / 'samples' / sample / 'official_dofgs.png',
                   second / 'samples' / sample / 'official_dof_gaussian.png',
                   run / 'gps' / f'{sample}_ours_s{figure_seed}_f64.png',
                   run / 'samples' / sample / 'reference.png')
        for column, path in enumerate(sources):
            with Image.open(path) as source:
                if source.size != (1920, 1276):
                    raise ValueError(f'Unexpected size for figure source {path}')
                canvas.paste(source.resize((width, height), Image.Resampling.LANCZOS), (left + column * (width + gap), y))
    canvas.save(run / 'bicycle_dof16_comparison_4cols.png')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('project', 'run', 'first', 'second'):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    sys.path.insert(0, str(a.project))
    from eval import metrics
    from reference import image_io

    choices = read_json(a.run / 'protocol/choices.json')
    jobs = read_json(a.run / 'jobs_gps.json')['jobs']
    expected = [(v, s) for v in choices['fixed_views'] for s in choices['independent_seeds']]
    if [(j['camera_index'], j['seed']) for j in jobs] != expected:
        raise ValueError('Run lacks the pre-registered paired view/seed list')
    pairs = prepare(a.run, a.first, a.second, jobs)
    summary = score(a.run, pairs, metrics, image_io, choices['independent_seeds'])
    summary['comparison_figure_seed'] = choices['comparison_figure_seed']
    write_json(a.run / 'summary.json', summary)
    with (a.second / 'table1_bicycle.csv').open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        table = list(reader)
        fieldnames = reader.fieldnames
    ours, = [row for row in table if row['Method'] == 'Ours']
    for key in FIELDS:
        ours[f'DoF {key.upper()}'] = summary['mean'][key]
    with (a.run / 'table1_bicycle.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames)
        writer.writeheader()
        writer.writerows(table)
    comparison(a.run, a.first, a.second, choices['comparison_figure_seed'])


if __name__ == '__main__':
    main()
