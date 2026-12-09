#!/usr/bin/env python3
"""Frozen-parameter, post-review descriptive diagnostic. Never fits or predicts."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['OMP_NUM_THREADS'] = '2'
import sys
sys.dont_write_bytecode = True
import argparse, contextlib, csv, datetime, hashlib, importlib.util, json
import platform, resource, time, traceback
from pathlib import Path
import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = None
PROTOCOL = HERE / 'PROTOCOL.md'
PROTOCOL_SHA = '323d4c2e35fbf106ead4ca0c5c3a0ac8418dc9173d78c0eba109516e6403ef2e'
SOURCE = None
SCORES = None

def logical_name(path):
    if path.is_relative_to(ROOT):
        return 'outputs/' + str(path.relative_to(ROOT))
    if path.is_relative_to(HERE):
        return 'release/' + str(path.relative_to(HERE))
    return 'user_supplied/' + path.name

def bound_hash(mapping, path):
    if str(path) in mapping:
        return mapping[str(path)]
    suffix = '/outputs/' + path.relative_to(ROOT).as_posix()
    matches = [v for k, v in mapping.items() if k.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f'Missing or ambiguous original hash for {path.name}')
    return matches[0]

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def read_csv(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def save_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def normalize(a):
    a = np.asarray(a, dtype=float)
    assert np.isfinite(a).all() and (a >= 0).all()
    total = a.sum(axis=-1, keepdims=True)
    assert (total > 0).all()
    return a / total

def js(p, q):
    p, q = normalize(p), normalize(q)
    m = (p + q) / 2
    term = lambda a: np.sum(a[a > 0] * np.log(a[a > 0] / m[a > 0]))
    value = float((term(p) + term(q)) / 2)
    assert -1e-13 <= value <= np.log(2) + 1e-13
    return value

def execute(out):
    assert sha(PROTOCOL) == PROTOCOL_SHA, 'Frozen protocol changed'
    config = [
        ('cluster', 'repeat0', [20, 60], 118, 1416, 944),
        ('cluster', 'repeat1', [20, 60], 118, 1416, 944),
        ('external', 'external40', [40], 12, 2354, 1196),
    ]
    paths = [PROTOCOL, Path(__file__), SOURCE, SCORES]
    psd_paths = {
        'cluster': ROOT / 'research/data/processed/all_psd.npz',
        'external': ROOT / 'research_v2/data/external/processed/psd.npz',
    }
    paths += list(psd_paths.values())
    for dataset, split, *_ in config:
        folder = ROOT / 'research_v2/experiments/calibration' / dataset
        paths += [folder / n for n in ['freeze.json', 'evaluation_complete.json', 'input_hashes.json']]
        paths += [folder / (split + suffix) for suffix in [
            '_split.json', '_corrected_selection.json', '_spatial_selection.json',
            '_spatial_predictions.csv', '_corrected_predictions.csv']]
    paths = sorted(set(paths))
    input_hashes = {str(p): sha(p) for p in paths}
    save_json(out / 'input_hashes.json', {logical_name(Path(k)): v for k,v in input_hashes.items()})
    print('All consumed inputs hashed before computation', len(paths), flush=True)
    spec = importlib.util.spec_from_file_location('frozen_response_calibration', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def forbid_fit(*args, **kwargs):
        raise AssertionError('Any model fitting is forbidden by this protocol')
    module.ResponseCalibration.fit = forbid_fit
    module.features_for_split = forbid_fit
    checks = []
    def check(ok, detail):
        if not ok:
            raise AssertionError(detail)
        checks.append(detail)
    check(abs(js([.2,.8],[.2,.8])) < 1e-15, 'JS equal inputs = 0')
    check(abs(js([1.,0.],[0.,1.]) - np.log(2)) < 1e-15, 'JS disjoint inputs = log(2)')
    check(abs(js([.2,.8],[.4,.6])-js([.4,.6],[.2,.8])) < 1e-15, 'JS symmetry')
    rows, summaries, membership, score_checks = [], [], {}, []
    vectors = {k: [] for k in ['source_spatial','target_spatial','source_corrected','target_corrected']}
    old_scores = read_csv(SCORES)
    for dataset, split, speeds, n_classes, source_n, target_n in config:
        print('Processing', dataset, split, flush=True)
        folder = ROOT / 'research_v2/experiments/calibration' / dataset
        freeze = read_json(folder / 'freeze.json')
        complete = read_json(folder / 'evaluation_complete.json')
        check(input_hashes[str(folder / 'freeze.json')] == complete['selection_freeze_sha256'],
              f'{dataset} evaluation binds selection freeze')
        source_hashes = read_json(folder / 'input_hashes.json')
        for p in [SOURCE, psd_paths[dataset]]:
            check(input_hashes[str(p)] == bound_hash(freeze['inputs'],p) == bound_hash(source_hashes,p),
                  f'{dataset} original hash {p.name}')
        for suffix in ['_split.json', '_corrected_selection.json', '_spatial_selection.json']:
            p = folder / (split + suffix)
            check(input_hashes[str(p)] == freeze['files'][p.name], f'{dataset}/{p.name} frozen')
        rec = read_json(folder / (split + '_corrected_selection.json'))
        spatial_selection = read_json(folder / (split + '_spatial_selection.json'))
        check(rec['settings'] == spatial_selection['settings'], f'{dataset}/{split} shared feature settings')
        split_record = read_json(folder / (split + '_split.json'))
        train = np.asarray(split_record['train_indices'], dtype=int)
        test = np.asarray(split_record['test_indices'], dtype=int)
        check(len(train) == source_n == rec['source_acquisitions'] == rec['source_fit_diagnostics']['source_n'],
              f'{dataset}/{split} source count {source_n}')
        check(len(np.unique(train)) == len(train) and len(np.unique(test)) == len(test),
              f'{dataset}/{split} unique indices')
        check(len(np.intersect1d(train, test)) == 0, f'{dataset}/{split} no source-target overlap')
        with np.load(psd_paths[dataset], allow_pickle=False) as a:
            p, frequency, labels = a['psd'], a['frequency'], a['labels']
        if dataset == 'cluster':
            p = p[:,0,:]
            y, direction, v, force, repeat = labels.T
            expected_source = np.flatnonzero(np.isin(v,[30,40,50]) & np.isin(direction,[0,90,180,270]) & (force==500) & (repeat==int(split[-1])))
            expected_test = np.setdiff1d(np.arange(len(y)), expected_source)
        else:
            y, v, trial = labels.T
            expected_source = np.flatnonzero(np.isin(v,[30,35]))
            expected_test = np.flatnonzero(v == 40)
        check(np.array_equal(train,expected_source), f'{dataset}/{split} exact source label rule')
        check(np.array_equal(test,expected_test), f'{dataset}/{split} exact target label rule')
        classes = np.unique(y[train])
        check(len(classes) == n_classes, f'{dataset}/{split} all {n_classes} specimens')
        source_speeds = np.unique(v[train])
        check(source_speeds.tolist() == rec['source_fit_diagnostics']['source_speeds'],
              f'{dataset}/{split} frozen source speeds')
        preds = {}
        for method in ['spatial','corrected']:
            path = folder / f'{split}_{method}_predictions.csv'
            data = read_csv(path)
            ep = [r for r in complete['records'] if r['file'] == path.name]
            check(len(ep)==1 and ep[0]['sha256']==input_hashes[str(path)] and ep[0]['rows']==len(data),
                  f'{dataset}/{split}/{method} evaluation hash and rows')
            check([int(r['index']) for r in data] == test.tolist(), f'{dataset}/{split}/{method} full index coverage')
            for r in data:
                i = int(r['index'])
                assert int(r['texture']) == y[i] and int(r['speed']) == v[i]
                assert r['acquisition_id'] == '_'.join(map(str,labels[i]))
                assert int(r['correct']) == (int(r['prediction']) == int(r['texture']))
                if dataset == 'cluster':
                    bits = [('speed',v[i] not in [30,40,50]),('direction',direction[i] not in [0,90,180,270]),('load',force[i]!=500)]
                    assert r['domain'] == ('_'.join(n for n,b in bits if b) or 'id')
                else:
                    assert r['domain'] == 'speed'
            checks.append(f'{dataset}/{split}/{method} all prediction labels/IDs/correct flags/domains verified')
            preds[method] = {int(r['index']): r for r in data}
        check(all(all(preds['spatial'][i][k]==preds['corrected'][i][k] for k in ['index','acquisition_id','texture','speed','domain']) for i in test),
              f'{dataset}/{split} paired metadata equal')
        # Original final theta only. No source refit or classifier calls.
        kw = {k: rec['settings'][k] for k in ['lo','hi','ref']}
        z = module.log_masses(p,frequency,v,**kw)
        model = module.ResponseCalibration(**kw,support=rec['settings']['support'],lam=.01)
        model.theta = np.asarray(rec['source_fit_diagnostics']['theta'],dtype=float)
        before = model.theta.copy()
        zc = model.transform(z,v)
        check(np.array_equal(before,model.theta), f'{dataset}/{split} theta unchanged by transform')
        probs = {'spatial':normalize(np.exp(z)), 'corrected':normalize(np.exp(zc))}
        for name, a in probs.items():
            check(a.shape==(len(y),128) and np.isfinite(a).all() and np.allclose(a.sum(1),1,atol=1e-14,rtol=0),
                  f'{dataset}/{split}/{name} finite unit-mass spectra')
        membership[f'{dataset}/{split}'] = {'source_indices':train.tolist(),'target_indices_by_speed':{}}
        group_rows = []
        for speed in speeds:
            targets = np.array([i for i in test if preds['spatial'][i]['domain']=='speed' and int(v[i])==speed],dtype=int)
            if dataset=='cluster':
                expected = np.flatnonzero((v==speed)&np.isin(direction,[0,90,180,270])&(force==500))
            else:
                expected = expected_test
            check(np.array_equal(targets,expected) and len(targets)==target_n,
                  f'{dataset}/{split}/{speed} exact target group {target_n}')
            check(np.array_equal(np.unique(y[targets]),classes), f'{dataset}/{split}/{speed} all specimens present')
            membership[f'{dataset}/{split}']['target_indices_by_speed'][str(speed)] = targets.tolist()
            panel = []
            for c in classes:
                src = train[y[train]==c]
                tgt = targets[y[targets]==c]
                row = {'dataset':dataset,'split':split,'panel_role':'correlated_sensitivity' if split=='repeat1' else 'primary_descriptive',
                       'target_speed_mm_s':speed,'specimen':int(c),'source_acquisitions':len(src),'target_acquisitions':len(tgt)}
                for method in ['spatial','corrected']:
                    cells = []
                    for sv in source_speeds:
                        ind = src[v[src]==sv]
                        assert len(ind)>0
                        cells.append(normalize(probs[method][ind].mean(0)))
                    anchor = np.mean(cells,axis=0)
                    target = normalize(probs[method][tgt].mean(0))
                    vectors['source_'+method].append(anchor)
                    vectors['target_'+method].append(target)
                    row[method+'_js_nats'] = js(anchor,target)
                    row[method+'_recall_pct'] = float(np.mean([int(preds[method][i]['correct']) for i in tgt])*100)
                row['delta_js_nats'] = row['corrected_js_nats']-row['spatial_js_nats']
                row['delta_recall_pp'] = row['corrected_recall_pct']-row['spatial_recall_pct']
                rows.append(row);panel.append(row);group_rows.append(row)
            summary = {k:panel[0][k] for k in ['dataset','split','panel_role','target_speed_mm_s']}
            summary.update(specimens=len(panel),source_acquisitions=len(train),target_acquisitions=len(targets))
            for key in ['spatial_js_nats','corrected_js_nats','delta_js_nats','spatial_recall_pct','corrected_recall_pct','delta_recall_pp']:
                summary[key] = float(np.mean([r[key] for r in panel]))
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
        # Existing main target score pooled across these speeds must be identical.
        for method in ['spatial','corrected']:
            target_all = [i for i in test if preds[method][i]['domain']=='speed']
            measured = float(np.mean([np.mean([int(preds[method][i]['correct']) for i in target_all if y[i]==c]) for c in classes]))
            original = [r for r in old_scores if r['dataset']==dataset and r['split']==split and r['method']==method and r['domain']=='speed']
            check(len(original)==1 and abs(measured-float(original[0]['macro_accuracy']))<1e-14,
                  f'{dataset}/{split}/{method} stored macro recall reproduced')
            check(int(original[0]['episodes'])==len(target_all), f'{dataset}/{split}/{method} stored score episode count')
            score_checks.append({'dataset':dataset,'split':split,'method':method,'stored':float(original[0]['macro_accuracy']),'recomputed':measured})
    save_csv(out/'per_specimen.csv',rows)
    save_csv(out/'summary.csv',summaries)
    np.savez_compressed(out/'spectral_means.npz',**{k:np.asarray(v) for k,v in vectors.items()})
    save_json(out/'membership.json',membership)
    save_json(out/'score_checks.json',score_checks)
    check(len(rows)==484 and len(summaries)==5,'All five planned panels and 484 specimen-condition rows retained')
    for p in paths:
        check(input_hashes[str(p)]==sha(p),'Input unchanged '+logical_name(p))
    save_json(out/'checks.json',{'status':'passed','checks':checks,'count':len(checks)})
    save_json(out/'summary.json',{'scope':'post-review exploratory reanalysis of frozen parameters and predictions; no model fitting, new prediction or independent confirmation',
        'js_definition':'equal two-distribution JS of equal-source-speed reference and same-specimen target mean, nats',
        'normalization':'per-record exponentiated feature normalized before cell averaging, as defined in PROTOCOL.md',
        'not_established':['physical mechanism','general sign-switch boundary','equivalence or harm','new-instance/session generalization'],
        'panels':summaries,'specimen_rows':len(rows),'all_checks_passed':True})

def main():
    global ROOT, SOURCE, SCORES
    ap = argparse.ArgumentParser(description="Rebuild specimen centroids and matched target tables from a completed study")
    ap.add_argument('--outputs', type=Path, required=True, help="Completed study outputs directory")
    ap.add_argument('--out', type=Path, required=True, help="New destination directory")
    ap.add_argument('--scores', type=Path, help="Existing speed-domain score table for agreement checks")
    args = ap.parse_args()
    ROOT = args.outputs.resolve()
    SOURCE = ROOT / 'research_v2/experiments/response_calibration.py'
    auto_scores = ROOT / 'research_v2/analysis/scores.csv'
    SCORES = (args.scores or (auto_scores if auto_scores.exists() else HERE / 'data/reference_scores.csv')).resolve()
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    start=time.monotonic();cpu=time.process_time()
    manifest={'status':'running','started_utc':now(),'command':'rebuild.py --outputs STUDY/outputs --out NEW_DIR','python':sys.version,
              'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),
              'protocol_sha256':PROTOCOL_SHA,'script_sha256':sha(__file__),'new_training':False,'new_predictions':False}
    save_json(out/'manifest.json',manifest)
    rc=0
    with (out/'run.log').open('w',buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            execute(out)
            manifest['status']='complete_pending_independent_review'
        except BaseException as exc:
            rc=1;manifest.update(status='failed',error=repr(exc));traceback.print_exc()
        finally:
            manifest.update(ended_utc=now(),exit_code=rc,wall_seconds=time.monotonic()-start,
                            cpu_seconds=time.process_time()-cpu,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            save_json(out/'manifest.json',manifest)
    if rc==0:
        save_json(out/'output_hashes.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(manifest,indent=2))
    return rc

if __name__=='__main__':
    raise SystemExit(main())
