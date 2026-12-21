#!/usr/bin/env python3
"""exp_077_myod1_linear: G1B MYOD1 zero-clamp linear comparator (pivot_brief.md).
"""

import os

# Tiny OLS: one BLAS/OpenMP thread and one CPU, set before numeric imports.
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})

import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib.metadata import version  # noqa: E402
from pathlib import Path  # noqa: E402

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402

START = time.perf_counter()
STARTED = datetime.now(timezone.utc).isoformat()
EXP = 'exp_077_myod1_linear'
PREREG = 'fc8fa6184d3bb0cd1f8251f2c08f58dd655382a6'
BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path('<DATA_ROOT>')
INPUT = ROOT / 'data' / 'MuSC_scsn_RNA.h5ad'
EXPECTED_OUT = ROOT / 'data' / 'runs' / 'iteration_077' / 'experiments' / 'batch_077'
REGULATOR, PRIMARY, SECONDARY = 'MYOD1', 'MYOG', ('MYMK', 'MYMX')
STATES = ('Quiescent MuSC', 'Early Primed MuSC', 'Late Primed MuSC', 'Diff.MuSC')
META = {'sample': 'sample', 'tech': 'tech', 'state': 'Annotation'}
SEEDS = tuple(range(123, 142))  # 19 references, inclusive
MIN_CELLS, MIN_POS_LABELS, MIN_FOLDS = 20, 2, 5
MIN_MEDIAN_R, MIN_JOINT = 0.01, 0.75
SKLEARN_PIN = '1.7.2'


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def num(x):
    """JSON-safe float; nonfinite or absent becomes None (never zero)."""
    return None if x is None or not np.isfinite(x) else float(x)


def write_json(path, value):
    staged = path.with_suffix(path.suffix + '.tmp')
    with staged.open('w') as handle:
        json.dump(value, handle, indent=1, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staged, path)


def require_nas(path):
    mounts = [line.split() for line in Path('/proc/self/mounts').read_text().splitlines()]
    live = any(m[1] == str(NAS) and m[2] in ('cifs', 'smb3') for m in mounts)
    if not (live and path.is_relative_to(NAS)):
        raise RuntimeError(f'REFUSED: {path} is not on the live CIFS mount {NAS}')


def output_dir():
    out = (BATCH / 'run').resolve(strict=True)
    require_nas(out)
    if not out.is_dir() or out != EXPECTED_OUT.resolve(strict=True):
        raise RuntimeError(f'REFUSED: {BATCH / "run"} must resolve to {EXPECTED_OUT}')
    stale = [n for n in ('results.json', 'details.json') if (out / n).exists()]
    if stale:
        raise RuntimeError(f'REFUSED: prior artifacts present in {out}: {stale}')
    return out


def read_columns(node, idx):
    """Read only the requested feature columns from a sparse or dense h5ad matrix."""
    order = np.argsort(idx)
    cols = np.asarray(idx)[order]
    if isinstance(node, h5py.Group):
        block = ad.io.sparse_dataset(node)[:, cols]
        block = block.toarray()
    else:
        block = node[:, cols]
    out = np.empty_like(np.asarray(block, dtype=np.float64))
    out[:, order] = block
    return out


def qualify_matrices(f, n_obs):
    """X first, raw.X second, each on its own gene axis (brief INPUT)."""
    records = []
    for name, mkey, vkey in (('X', 'X', 'var'), ('raw.X', 'raw/X', 'raw/var')):
        rec = {'matrix': name}
        records.append(rec)
        if mkey not in f or vkey not in f:
            rec['status'] = 'absent'
            continue
        names = pd.Index(ad.io.read_elem(f[vkey]).index.astype(str))
        node = f[mkey]
        shape = tuple(int(s) for s in (node.attrs['shape'] if isinstance(node, h5py.Group) else node.shape))
        rec.update(shape=list(shape), storage='sparse:' + str(node.attrs.get('encoding-type'))
                   if isinstance(node, h5py.Group) else 'dense')
        if shape != (n_obs, len(names)):
            rec['status'] = 'axis_mismatch'
            continue
        counts = {g: int((names == g).sum()) for g in (REGULATOR, PRIMARY)}
        rec['feature_counts'] = counts
        if any(c != 1 for c in counts.values()):
            rec['status'] = 'required_feature_absent_or_duplicate'
            continue
        block = read_columns(node, [names.get_loc(REGULATOR), names.get_loc(PRIMARY)])
        finite = bool(np.isfinite(block).all())
        nonneg = finite and bool((block >= 0).all())
        nonint = finite and bool(((block > 0) & (block != np.round(block))).any())
        rec.update(finite=finite, nonnegative=nonneg, noninteger_positive_value=nonint)
        if finite and nonneg and nonint:
            rec['status'] = 'selected'
            return name, node, names, block, records
        rec['status'] = 'incompatible'
    return None, None, None, None, records


def optional_targets(node, names):
    status, values = {}, {}
    for gene in SECONDARY:
        count = int((names == gene).sum())
        if count != 1:
            status[gene] = 'absent' if count == 0 else 'duplicate'
            continue
        col = read_columns(node, [names.get_loc(gene)])[:, 0]
        if not (np.isfinite(col).all() and (col >= 0).all()):
            status[gene] = 'invalid'
            continue
        status[gene], values[gene] = 'available', col
    return status, values


def retain_cells(obs):
    attrition = [{'step': 'all cells', 'cells': int(len(obs))}]
    keep = np.ones(len(obs), bool)
    for role, col in META.items():
        values = obs[col]
        keep &= values.notna().to_numpy() & (values.astype(str).str.strip() != '').to_numpy()
        attrition.append({'step': f'nonmissing nonblank {col}', 'cells': int(keep.sum())})
    keep &= obs[META['state']].astype(str).isin(STATES).to_numpy()
    attrition.append({'step': 'Annotation in the four design states', 'cells': int(keep.sum())})
    return keep, attrition


def choose_tech(meta):
    rows = []
    for tech, d in meta.groupby('tech', sort=True):
        diff = d[d['state'] == 'Diff.MuSC']
        rows.append({'tech': tech, 'diff_samples': int(diff['sample'].nunique()),
                     'diff_cells': int(len(diff)), 'cells': int(len(d)),
                     'samples': int(d['sample'].nunique())})
    rows.sort(key=lambda r: (-r['diff_samples'], -r['diff_cells'], -r['cells'], r['tech']))
    return rows


def block_shuffle(sample, state, x, seed):
    """Permute MYOD1 within sample x state blocks: sorted keys, original row order."""
    rng, xs = np.random.default_rng(seed), x.copy()
    keys = pd.DataFrame({'s': sample, 't': state})
    for _, idx in sorted(keys.groupby(['s', 't'], sort=True).indices.items()):
        xs[idx] = rng.permutation(x[idx])
    return xs


def evaluate(st, y, x_fit, folds):
    """Leave-one-sample-label-out weighted OLS for M0 (state) and M1 (state + MYOD1)."""
    sample, Z, x = st['sample'], st['Z'], st['x']
    records = []
    for s in folds:
        te = sample == s
        tr = ~te
        tr_samples = sample[tr]
        counts = pd.Series(tr_samples).value_counts()
        w = 1.0 / counts.reindex(tr_samples).to_numpy(dtype=np.float64)
        pos_x = int(pd.Series(x_fit[tr] > 0).groupby(tr_samples).any().sum())
        pos_y = int(pd.Series(y[tr] > 0).groupby(tr_samples).any().sum())
        design = np.column_stack([np.ones(tr.sum()), Z[tr], x_fit[tr]])
        rank = int(np.linalg.matrix_rank(design))
        rec = {'sample': s, 'held_out_cells': int(te.sum()), 'training_cells': int(tr.sum()),
               'training_samples': int(len(counts)),
               'training_samples_below_20_cells': int((counts < MIN_CELLS).sum()),
               'training_sample_total_weight': 1.0,
               'positive_training_labels_MYOD1': pos_x, 'positive_training_labels_target': pos_y,
               'training_design_rank': rank}
        reasons = []
        if te.sum() < MIN_CELLS:
            reasons.append('fewer_than_20_held_out_cells')
        if set(st['state'][tr]) != set(STATES):
            reasons.append('training_lacks_a_state')
        if pos_x < MIN_POS_LABELS:
            reasons.append('fewer_than_2_positive_MYOD1_training_labels')
        if pos_y < MIN_POS_LABELS:
            reasons.append('fewer_than_2_positive_target_training_labels')
        if rank < design.shape[1]:
            reasons.append('training_design_rank_deficient')
        if reasons:
            records.append({**rec, 'status': 'excluded', 'reasons': reasons})
            continue
        m0 = LinearRegression().fit(Z[tr], y[tr], sample_weight=w)
        m1 = LinearRegression().fit(np.column_stack([Z[tr], x_fit[tr]]), y[tr], sample_weight=w)
        p0 = m0.predict(Z[te])
        p1 = m1.predict(np.column_stack([Z[te], x[te]]))  # observed held-out MYOD1
        pz = m1.predict(np.column_stack([Z[te], np.zeros(te.sum())]))
        if not (np.isfinite(p0).all() and np.isfinite(p1).all() and np.isfinite(pz).all()):
            records.append({**rec, 'status': 'excluded', 'reasons': ['nonfinite_prediction']})
            continue
        mse0 = float(np.mean((y[te] - p0) ** 2))  # unweighted over held-out cells
        mse1 = float(np.mean((y[te] - p1) ** 2))
        if mse0 == 0:
            records.append({**rec, 'status': 'excluded', 'reasons': ['zero_held_out_M0_MSE']})
            continue
        beta = float(m1.coef_[-1])
        records.append({**rec, 'status': 'eligible', 'mse_M0': mse0, 'mse_M1': mse1,
                        'A': mse0 - mse1, 'R': (mse0 - mse1) / mse0,
                        'D': float(np.mean(pz - p1)), 'D_algebraic': -beta * float(np.mean(x[te])),
                        'beta_MYOD1': beta,
                        'held_out_mean_MYOD1': float(np.mean(x[te])),
                        'held_out_mean_target': float(np.mean(y[te])),
                        'held_out_mean_pred_M0': float(np.mean(p0)),
                        'held_out_mean_pred_M1': float(np.mean(p1)),
                        'held_out_mean_pred_zero_clamp': float(np.mean(pz)),
                        'held_out_min_pred_zero_clamp': float(np.min(pz)),
                        'held_out_detection_MYOD1': float(np.mean(x[te] > 0)),
                        'held_out_detection_target': float(np.mean(y[te] > 0))})
    return records


def summarize(records):
    ok = [r for r in records if r['status'] == 'eligible']
    out = {'eligible_folds': len(ok), 'excluded_folds': len(records) - len(ok),
           'eligible_samples': [r['sample'] for r in ok]}
    if not ok:
        return out
    arr = {k: np.array([r[k] for r in ok]) for k in ('A', 'R', 'D', 'beta_MYOD1', 'mse_M0', 'mse_M1')}
    for k, v in arr.items():
        out[k] = {'median': num(np.median(v)), 'min': num(v.min()), 'max': num(v.max())}
    out['fraction_R_pos_and_D_neg'] = num(np.mean((arr['R'] > 0) & (arr['D'] < 0)))
    out['fraction_D_neg'] = num(np.mean(arr['D'] < 0))
    out['fraction_beta_pos'] = num(np.mean(arr['beta_MYOD1'] > 0))
    out['negative_predicted_zero_clamp_folds'] = int(sum(r['held_out_min_pred_zero_clamp'] < 0 for r in ok))
    return out


def classify(summary, ref):
    if summary['eligible_folds'] < MIN_FOLDS:
        return 'UNINTERPRETABLE', 'fewer than five eligible primary folds'
    if ref['status'] != 'complete':
        return 'UNINTERPRETABLE', 'reference comparison incomplete: ' + ref['status']
    med, joint, dneg = summary['R']['median'], summary['fraction_R_pos_and_D_neg'], summary['fraction_D_neg']
    beats = med > max(ref['medians'])
    if med >= MIN_MEDIAN_R and joint >= MIN_JOINT and beats:
        return 'POSITIVE', 'median R >= 0.01, joint fraction >= 0.75, median R > all 19 reference medians'
    if med < MIN_MEDIAN_R or dneg <= 0.5:
        return 'NEGATIVE', 'median R < 0.01 or fraction of strictly negative D <= 0.5'
    return 'INCONCLUSIVE', 'evaluable; neither POSITIVE nor NEGATIVE criteria met'


def analyse(st, targets, details_key, details, errors):
    """Fit all targets, the 19 primary references and the decision for one stratum."""
    folds = sorted(set(st['sample']))
    res = {'cells': int(len(st['sample'])), 'samples': len(folds),
           'state_cells': {s: int((st['state'] == s).sum()) for s in STATES},
           'detection_MYOD1': num(np.mean(st['x'] > 0)), 'targets': {}}
    det = details[details_key] = {'folds': {}, 'reference_folds': {}}
    for gene, y in targets.items():
        try:
            recs = evaluate(st, y, st['x'], folds)
            det['folds'][gene] = recs
            res['targets'][gene] = {'detection': num(np.mean(y > 0)), **summarize(recs)}
        except Exception as exc:  # a secondary failure must not erase the primary
            if gene == PRIMARY:
                raise
            res['targets'][gene] = {'status': 'technical_failure'}
            errors.append({'stage': f'{details_key}:{gene}', 'error': f'{type(exc).__name__}: {exc}',
                           'traceback': traceback.format_exc()})
    prim = res['targets'][PRIMARY]
    ref = {'seeds': list(SEEDS), 'status': 'not_run: fewer than five eligible primary folds', 'medians': []}
    if prim['eligible_folds'] >= MIN_FOLDS:
        ref['status'] = 'complete'
        for seed in SEEDS:
            xs = block_shuffle(st['sample'], st['state'], st['x'], seed)
            recs = evaluate(st, targets[PRIMARY], xs, prim['eligible_samples'])
            det['reference_folds'][str(seed)] = [{k: r.get(k) for k in ('sample', 'status', 'reasons', 'R', 'D',
                                                                       'beta_MYOD1')} for r in recs]
            if any(r['status'] != 'eligible' for r in recs):
                ref.update(status=f'unassessable: seed {seed} invalidated a primary fold', medians=[])
                break
            ref['medians'].append(float(np.median([r['R'] for r in recs])))
        if ref['status'] == 'complete':
            ref['max_median_R'] = max(ref['medians'])
            ref['real_median_R_exceeds_all'] = prim['R']['median'] > ref['max_median_R']
    res['reference'] = ref
    res['classification'], res['classification_reason'] = classify(prim, ref)
    return res


def main():
    out = output_dir()  # before any read or write
    inp = INPUT.resolve(strict=True)
    require_nas(inp)
    limit = 70 * 1024 ** 3  # owner memory cap; LocalAdapter sets no RLIMIT_AS
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, tuple(min(v, limit) if v != resource.RLIM_INFINITY else limit
                                                for v in (soft, hard)))
    errors, details = [], {}
    report = {
        'status': 'running', 'classification': None, 'errors': errors,
        'method': 'leave-one-sample-label-out weighted ordinary least squares (sklearn LinearRegression, '
                  'sample_weight = 1/training cells in sample); M0 = state indicators, M1 = M0 + observed MYOD1; '
                  'zero-clamp change = M1 fitted association evaluated at MYOD1 = 0',
        'parameters': {'regulator': REGULATOR, 'intervention': {REGULATOR: 0}, 'primary_target': PRIMARY,
                       'secondary_descriptive': list(SECONDARY), 'states': list(STATES),
                       'reference_state': STATES[0], 'metadata_columns': META,
                       'min_held_out_cells': MIN_CELLS, 'min_positive_training_labels': MIN_POS_LABELS,
                       'min_primary_folds': MIN_FOLDS, 'min_median_R': MIN_MEDIAN_R,
                       'min_joint_fraction': MIN_JOINT, 'reference_seeds': [SEEDS[0], SEEDS[-1]],
                       'reference_rng': 'numpy.random.default_rng', 'runs': 1,
                       'clamp_only_downstream_change': 0.0},
        'interpretation_limits': [
            'Predicted change is a fitted within-state association at MYOD1 = 0, not an observed knockout outcome.',
            'Held-out evaluation of unperturbed cells tests expression prediction only.',
            'Sample label is a donor proxy; overlapping training folds give no population p-value or CI.',
            'Beating within sample x state block shuffles does not establish MYOD1 specificity.',
            'Deposited state labels can reflect marker expression; no direct regulatory effect is identified.',
        ],
        'provenance': {'preregistration_commit': PREREG, 'script_sha256': sha256(__file__),
                       'pivot_brief_sha256': sha256(BATCH / 'pivot_brief.md'),
                       'pivot_design_sha256': sha256(BATCH / 'pivot_design.yaml'),
                       'input': str(inp), 'input_sha256': sha256(inp), 'output_dir': str(out),
                       'details_path': str(out / 'details.json')},
        'environment': {'python': platform.python_version(), 'python_executable': sys.executable,
                        **{p: version(p) for p in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'anndata',
                                                   'h5py')},
                        'platform': platform.platform(), 'gpu': 'none (not used)', 'cuda': 'not used',
                        'cpu_affinity': sorted(os.sched_getaffinity(0)),
                        'blas_threads': os.environ['OPENBLAS_NUM_THREADS'],
                        'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
                        'cwd': os.getcwd(), 'command': [sys.executable, *sys.argv], 'started_utc': STARTED},
    }

    def finish(status):
        report['status'] = status
        report['environment'].update(elapsed_seconds=time.perf_counter() - START, finished_utc=utc(),
                                     peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if details:
            write_json(out / 'details.json', details)
            report['provenance']['details_sha256'] = sha256(out / 'details.json')
        write_json(out / 'results.json', {EXP: report})

    def unevaluable(reason):
        report.update(classification='UNINTERPRETABLE', classification_reason=reason)
        finish('completed')
        return 0  # valid unevaluable scientific branch, not a technical failure

    write_json(out / 'results.json', {EXP: report})
    try:
        if report['environment']['scikit-learn'] != SKLEARN_PIN:
            raise RuntimeError(f'scikit-learn {SKLEARN_PIN} required by design')
        with h5py.File(inp, 'r') as f:
            obs = ad.io.read_elem(f['obs'])
            name, node, names, block, matrices = qualify_matrices(f, len(obs))
            details['matrix_qualification'] = matrices
            report['matrix'] = {'selected': name, 'qualification': [{k: r.get(k) for k in ('matrix', 'status')}
                                                                    for r in matrices]}
            if name is None:
                return unevaluable('no compatible matrix with exactly one MYOD1 and MYOG')
            opt_status, opt_values = optional_targets(node, names)
            report['matrix']['optional_targets'] = opt_status
        absent = [c for c in META.values() if c not in obs.columns]
        if absent:
            return unevaluable(f'missing required metadata columns: {absent}')
        keep, attrition = retain_cells(obs)
        report['attrition'] = attrition
        meta = pd.DataFrame({k: obs[c].astype(str).to_numpy()[keep] for k, c in META.items()})
        if meta.empty:
            return unevaluable('no cells retained after metadata filters')
        techs = choose_tech(meta)
        details['technology_ranking'] = techs
        tech = techs[0]['tech']
        in_tech = meta['tech'].to_numpy() == tech
        rows = np.flatnonzero(keep)[in_tech]  # original row order preserved
        sample = meta['sample'].to_numpy()[in_tech]
        state = meta['state'].to_numpy()[in_tech]
        Z = np.column_stack([(state == s).astype(np.float64) for s in STATES[1:]])
        st = {'sample': sample, 'state': state, 'Z': Z, 'x': block[rows, 0]}
        targets = {PRIMARY: block[rows, 1], **{g: v[rows] for g, v in opt_values.items()}}
        sample_cells = pd.Series(sample).value_counts().sort_index()
        details['stratum_sample_state_cells'] = (pd.crosstab(sample, state).reindex(columns=list(STATES),
                                                 fill_value=0).astype(int).to_dict(orient='index'))
        report['stratum'] = {'tech': tech, 'technologies_considered': len(techs), 'cells': int(len(rows)),
                             'samples': int(len(sample_cells)),
                             'samples_with_at_least_20_cells': int((sample_cells >= MIN_CELLS).sum()),
                             'diff_samples': techs[0]['diff_samples'], 'diff_cells': techs[0]['diff_cells']}
        if 'age_pop' in obs.columns:
            ages = obs['age_pop'].astype(str).to_numpy()[rows]
            report['stratum']['age_pop'] = {
                'cells': {k: int(v) for k, v in pd.Series(ages).value_counts().sort_index().items()},
                'samples': {k: int(v) for k, v in pd.DataFrame({'a': ages, 's': sample})
                            .drop_duplicates().groupby('a')['s'].size().sort_index().items()}}
        else:
            report['stratum']['age_pop'] = 'unavailable'

        report['primary'] = analyse(st, targets, 'primary', details, errors)
        report['classification'] = report['primary']['classification']
        report['classification_reason'] = report['primary']['classification_reason']

        try:  # leverage sensitivity: never overwrites the primary result
            diff = pd.DataFrame({'s': sample[state == 'Diff.MuSC']})
            if diff.empty:
                report['sensitivity'] = {'status': 'unavailable: no Diff.MuSC cells in stratum'}
            else:
                rank = (diff['s'].value_counts().rename('diff').to_frame()
                        .join(sample_cells.rename('cells')).reset_index(names='sample')
                        .sort_values(['diff', 'cells', 'sample'], ascending=[False, False, True]))
                dropped = rank.iloc[0]
                kept = sample != dropped['sample']
                st2 = {k: v[kept] for k, v in st.items()}
                sens = analyse(st2, {g: v[kept] for g, v in targets.items()}, 'sensitivity', details, errors)
                report['sensitivity'] = {'status': 'run', 'excluded_sample': dropped['sample'],
                                         'excluded_diff_cells': int(dropped['diff']),
                                         'excluded_cells': int(dropped['cells']), **sens}
        except Exception as exc:
            report['sensitivity'] = {'status': 'technical_failure'}
            errors.append({'stage': 'sensitivity', 'error': f'{type(exc).__name__}: {exc}',
                           'traceback': traceback.format_exc()})
        sens_class = report['sensitivity'].get('classification')
        report['recommendation_permitted'] = report['classification'] == 'POSITIVE' and sens_class == 'POSITIVE'
        report['recommendation_note'] = ('only concordant primary and sensitivity POSITIVE permits recommending '
                                         'the comparator; a changed or unevaluable sensitivity limits robustness')
        finish('completed_with_technical_errors' if errors else 'completed')
    except Exception as exc:
        errors.append({'stage': 'main', 'error': f'{type(exc).__name__}: {exc}',
                       'traceback': traceback.format_exc()})
        report['classification'] = None  # a technical failure is not a scientific finding
        finish('failed')
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
