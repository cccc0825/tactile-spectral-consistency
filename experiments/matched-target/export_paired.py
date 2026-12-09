#!/usr/bin/env python3
"""Extract the compact target pairs from the six original prediction files."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def export(root, out):
    if out.exists():
        raise FileExistsError(out)
    historical = json.loads((HERE/'provenance/historical_inputs.json').read_text())
    result = io.StringIO(newline='')
    write = csv.writer(result)
    write.writerow(['dataset','split','index','specimen','target_speed_mm_s',
                    'spatial_prediction','corrected_prediction'])
    for dataset, split in [('cluster','repeat0'),('cluster','repeat1'),('external','external40')]:
        predictions = []
        for method in ['spatial','corrected']:
            path = Path('research_v2/experiments/calibration')/dataset/f'{split}_{method}_predictions.csv'
            raw = (root/path).read_bytes()
            if hashlib.sha256(raw).hexdigest() != historical['outputs/'+path.as_posix()]:
                raise ValueError(f'Prediction source differs from archived file: {path}')
            predictions.append([r for r in csv.DictReader(io.StringIO(raw.decode())) if r['domain']=='speed'])
        for a,b in zip(*predictions,strict=True):
            if any(a[k] != b[k] for k in ['index','texture','speed','acquisition_id','domain']):
                raise ValueError(f'{dataset}/{split}: unpaired acquisitions')
            write.writerow([dataset,split,a['index'],a['texture'],a['speed'],a['prediction'],b['prediction']])
    out.write_bytes(gzip.compress(result.getvalue().encode(),mtime=0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outputs',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args = ap.parse_args()
    export(args.outputs,args.out)
