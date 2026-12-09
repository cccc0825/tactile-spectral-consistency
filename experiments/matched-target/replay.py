#!/usr/bin/env python3
"""Replay paired recognition and spectral diagnostics from compact public evidence."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KEY = ['dataset', 'split', 'panel_role', 'target_speed_mm_s']
METRICS = ['spatial_js_nats', 'corrected_js_nats', 'delta_js_nats',
           'spatial_recall_pct', 'corrected_recall_pct', 'delta_recall_pp']
EXPECTED = {
    ('cluster', 'repeat0', '20'): (118,1416,944),
    ('cluster', 'repeat0', '60'): (118,1416,944),
    ('cluster', 'repeat1', '20'): (118,1416,944),
    ('cluster', 'repeat1', '60'): (118,1416,944),
    ('external', 'external40', '40'): (12,2354,1196),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, data):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def agree(actual, expected, name):
    require(math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12),
            f'{name}: {actual!r} differs from {expected!r}')


def js(p, q):
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    def kl(a):
        nz = a > 0
        return (a[nz] * np.log(a[nz] / m[nz])).sum()
    return float((kl(p) + kl(q)) / 2)


def key(row):
    return (row['dataset'], row['split'], row['target_speed_mm_s'])


def replay(out):
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        digest, filename = line.split('  ', 1)
        require(hashlib.sha256((HERE/filename).read_bytes()).hexdigest() == digest,
                f'Changed release file: {filename}')
    data = HERE/'data'
    original = rows(data/'per_specimen.csv')
    memberships = json.loads((data/'membership.json').read_text())
    with gzip.open(data/'paired_predictions.csv.gz', 'rt', newline='') as f:
        pred = list(csv.DictReader(f))
    cells, target_ids = defaultdict(list), defaultdict(set)
    for r in pred:
        panel, index = key(r), int(r['index'])
        require(index not in target_ids[panel], f'Duplicate prediction {panel}/{index}')
        target_ids[panel].add(index)
        cells[(*panel,r['specimen'])].append(r)
    require(set(target_ids) == set(EXPECTED), 'Panel identities differ')
    for panel, counts in EXPECTED.items():
        dataset, split, speed = panel
        m = memberships[f'{dataset}/{split}']
        source = set(m['source_indices'])
        require(len(source) == len(m['source_indices']) == counts[1], 'Incorrect source count')
        require(set(m['target_indices_by_speed'][speed]) == target_ids[panel] and
                len(target_ids[panel]) == counts[2] and not source & target_ids[panel],
                f'Speed-only targets or source separation differ: {panel}')
    rebuilt, grouped = [], defaultdict(list)
    with np.load(data/'spectral_means.npz', allow_pickle=False) as bundle:
        vec = {k: bundle[k] for k in bundle.files}
    require(len(original) == 484 and len(pred) == 4972, 'Coverage differs')
    for a in vec.values():
        require(a.shape == (484,128) and np.isfinite(a).all() and (a>=0).all()
                and np.allclose(a.sum(axis=1),1,atol=1e-13,rtol=0), 'Malformed spectral mean')
    seen = set()
    for i,r in enumerate(original):
        k = (*key(r),r['specimen'])
        require(k in cells and k not in seen and len(cells[k]) == int(r['target_acquisitions']),
                f'Target specimen grouping differs: {k}')
        seen.add(k)
        v = dict(r)
        for method in ('spatial','corrected'):
            v[method+'_js_nats'] = js(vec['source_'+method][i],vec['target_'+method][i])
            v[method+'_recall_pct'] = float(np.mean(
                [t[method+'_prediction'] == r['specimen'] for t in cells[k]]) * 100)
        v['delta_js_nats'] = v['corrected_js_nats'] - v['spatial_js_nats']
        v['delta_recall_pp'] = v['corrected_recall_pct'] - v['spatial_recall_pct']
        for metric in METRICS:
            agree(v[metric], r[metric], f'{k}/{metric}')
        rebuilt.append(v)
        grouped[key(r)].append(v)
    require(seen == set(cells), 'Extra prediction cells')
    expected = rows(data/'summary.csv')
    require(len(expected) == 5 and {key(r) for r in expected} == set(EXPECTED),
            'Missing or duplicated summaries')
    summaries = []
    for ref in expected:
        k = key(ref)
        rr = grouped[k]
        role = 'correlated_sensitivity' if k[1] == 'repeat1' else 'primary_descriptive'
        require(ref['panel_role'] == role and all(r['panel_role'] == role for r in rr),
                f'Panel role differs: {k}')
        s = {n: ref[n] for n in KEY}
        s.update(specimens=len(rr), source_acquisitions=sum(int(r['source_acquisitions']) for r in rr),
                 target_acquisitions=sum(int(r['target_acquisitions']) for r in rr))
        counts = ['specimens','source_acquisitions','target_acquisitions']
        require(tuple(s[n] for n in counts) == EXPECTED[k], f'Unexpected panel counts: {k}')
        for n in counts:
            require(s[n] == int(ref[n]), f'Count differs: {k}/{n}')
        for metric in METRICS:
            s[metric] = float(np.mean([r[metric] for r in rr]))
            agree(s[metric], ref[metric], f'{k}/{metric}')
        summaries.append(s)
    scores = json.loads((data/'score_checks.json').read_text())
    references = {(r['dataset'],r['split'],r['method']):r for r in rows(data/'reference_scores.csv')}
    require(len(scores) == len(references) == 6, 'Missing reference scores')
    for r in scores:
        method = r['method']
        ref = references[r['dataset'],r['split'],method]
        pool = defaultdict(list)
        for p in pred:
            if (p['dataset'],p['split']) == (r['dataset'],r['split']):
                pool[p['specimen']].append(p[method+'_prediction'] == p['specimen'])
        actual = float(np.mean([np.mean(hits) for hits in pool.values()]))
        for expected_value in [r['stored'],r['recomputed'],ref['macro_accuracy']]:
            agree(actual,expected_value,f"{r['dataset']}/{r['split']}/{method}")
        require(sum(map(len,pool.values())) == int(ref['episodes']), 'Pooled episode count differs')
    if out:
        out.mkdir(parents=True,exist_ok=False)
        write_rows(out/'per_specimen.csv',rebuilt)
        write_rows(out/'summary.csv',summaries)
    print('Verified SHA-256 manifest, 4,972 paired prediction rows, 484 specimen-condition rows, '
          'five panels and six pooled recognition scores (absolute tolerance 1e-12).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='Optional new folder for regenerated CSVs')
    replay(parser.parse_args().out)
