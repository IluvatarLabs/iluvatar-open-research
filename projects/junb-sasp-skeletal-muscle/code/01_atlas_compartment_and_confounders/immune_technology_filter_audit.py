#!/usr/bin/env python3
"""batch_081: sample composition and statistic identity behind three manuscript labels.

Implements experiments/batch_081/brief.md and design.yaml as frozen.

exp_081_immune (pinned data/Immune_scsn_RNA.h5ad):
  A census of every sample by technology code (no barcodes are written);
  B deterministic reconstruction of the archived batch_059 calculation
     (run_immune_tfsasp.py 73-74, 204-220, 333-352, 877-907), gated on the
     archived snrna_only_results.csv rows;
  C observation-first code-1 sensitivity re-estimate (Holm over three TFs,
     approximate Fisher-z intervals), reported only if the B gate passes.
exp_081_labels: finite, hash-verified lookups of archived values; nothing is regenerated.

Technology codes stay numeric. The physical names are the project convention
only (0 = scRNA-seq, 1 = snRNA-seq: batch_007/run_qc.py 70-75, batch_059 script
line 18); no independent codebook was located (sources.md).
"""

import hashlib
import importlib.util
import io
import json
import os
import platform
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from decimal import Decimal
from importlib import metadata
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = '<DATA_ROOT>'
REGISTRATION = '4303476428fd0604abc4eeecbf1d13eac12d0515'
DESIGN_SHA256 = '9558f640181a6e8efdc2b4daf8be6a3da008e689d4b7093fc31026d4758e41c4'
BRIEF_SHA256 = 'baab944b927c11f26f16124e6388aa36cbdfe74f62f1bb61726e49c97920cc2b'
MANIFEST_SHA256 = '3cadc5a11d84c67a96820c55d11d443128ac4261bc1ac9324a126b78c3455348'
IMMUNE, LABELS = 'exp_081_immune', 'exp_081_labels'
H5AD = 'data/Immune_scsn_RNA.h5ad'
ARCHIVE_CSV = 'experiments/batch_059/snrna_only_results.csv'
# run_immune_tfsasp.py 73-74. The panel order fixes the per-observation reduction order of the score.
ARCHIVE_SASP12 = ['CXCL1', 'CXCL2', 'CXCL3', 'CXCL8', 'IL1B', 'CCL2', 'CCL20',
                  'CXCL6', 'PLAU', 'PLAUR', 'TIMP1', 'MMP1']
EXPECTED_OBS, EXPECTED_SAMPLES, ARCHIVED_N = 13773, 19, 12   # brief.md "EFFECTIVE N" and UNINTERPRETABLE
DONOR_LIKE = re.compile(r'donor|individual|patient|subject|person', re.I)
CODE_CONVENTION = ('Numeric technology codes are reported as stored. Project convention only: 0 = scRNA-seq, '
                   '1 = snRNA-seq (experiments/batch_007/run_qc.py 70-75; run_immune_tfsasp.py line 18). '
                   'No independent codebook for this H5AD was located (experiments/batch_081/sources.md).')


class TechnicalFailure(Exception):
    """Input, uniqueness or numerical failure: recorded visibly, never converted to a result."""


def require(condition, message):
    if not condition:
        raise TechnicalFailure(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 23), b''):
            h.update(chunk)
    return h.hexdigest()


def on_nas(path):
    """Resolve path; refuse unless its effective mount is the live CIFS NAS (batch_080 run.py convention)."""
    real = path.resolve(strict=True)
    mounts = [line.split()[1:3] for line in Path('/proc/self/mounts').read_text().splitlines()]
    # Longest containing mount point; for one point the last entry is live (autofs, then cifs).
    point, fstype = sorted((m for m in mounts if real.is_relative_to(m[0])), key=lambda m: len(m[0]))[-1]
    if point != NAS or fstype not in ('cifs', 'smb3'):
        raise RuntimeError(f'REFUSED: {real} is on {point} ({fstype}), not the CIFS mount {NAS}')
    return real


def jsonable(x):
    """Strict JSON: numpy scalars to Python, Decimal to its exact string, non-finite floats to null."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, Decimal):
        return str(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def atomic_write(path, data):
    """Stage beside the target, fsync, rename, then confirm the published bytes."""
    staged = path.with_name(f'.{path.name}.tmp')
    with staged.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staged, path)
    require(path.read_bytes() == data, f'published {path} differs from the staged bytes')
    return sha256_bytes(data)


def read_table(data):
    """CSV as strings, so stored values are copied exactly and 'NA' stays a label, not a missing value."""
    return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)


def one_row(table, source, **keys):
    """The unique row matching all keys; zero or duplicate rows invalidate the lookup."""
    mask = np.ones(len(table), dtype=bool)
    for column, value in keys.items():
        mask &= (table[column] == value).to_numpy()
    hits = np.flatnonzero(mask)
    require(len(hits) == 1, f'{source}: {len(hits)} rows match {keys}')
    return {'file_line': int(hits[0]) + 2, **table.iloc[hits[0]].to_dict()}  # +2: header and 1-based


def source_lines(text, pattern):
    return [{'line': i, 'text': s.strip()} for i, s in enumerate(text.splitlines(), 1) if re.search(pattern, s)]


# ---------------------------------------------------------------- inputs

def verify_inputs():
    """Hash every manifest entry (streamed). Any mismatch refuses the run (brief.md, Execution constraints)."""
    manifest = (BATCH / 'source_sha256.txt').read_bytes()
    require(sha256_bytes(manifest) == MANIFEST_SHA256, 'source_sha256.txt differs from the registered manifest')
    receipts, data = {}, {}
    for line in manifest.decode().splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        path = (ROOT / rel).resolve(strict=True)
        digest = sha256_file(path)
        receipts[rel] = {'resolved': str(path), 'bytes': path.stat().st_size, 'sha256': digest,
                         'expected_sha256': expected, 'match': digest == expected}
        if rel != H5AD:  # small tables are read once here, from the bytes that were hashed
            raw = path.read_bytes()
            require(sha256_bytes(raw) == expected, f'{rel} changed between hashing and reading')
            data[rel] = raw
    bad = [rel for rel, r in receipts.items() if not r['match']]
    return receipts, data, bad


# ---------------------------------------------------------------- exp_081_immune

def fisher_z_ci(rho, n):
    """Archived approximate interval (run_immune_tfsasp.py 118-131): z = atanh(rho), se = 1/sqrt(N-3)."""
    if n < 4 or abs(rho) >= 1.0:
        return 'UNAVAILABLE'
    z, se, crit = np.arctanh(rho), 1.0 / np.sqrt(n - 3), norm.ppf(1 - 0.05 / 2)
    return [float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se))]


def correlate(x, y, min_pairs):
    """scipy.stats.spearmanr with defaults; constant, nonfinite or too-short vectors are unestimable, never 0."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    out = {'n_samples': n, 'rho': None, 'p_two_sided_asymptotic': None, 'ci95_fisher_z_approximate': 'UNAVAILABLE'}
    if n < min_pairs:
        return {**out, 'status': f'unestimable: N < {min_pairs}'}
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return {**out, 'status': 'unestimable: nonfinite sample mean'}
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {**out, 'status': 'unestimable: constant sample-mean vector'}
    rho, p = stats.spearmanr(x, y)
    rho, p = float(rho), float(p)
    require(np.isfinite(rho) and np.isfinite(p), f'spearmanr returned rho={rho}, p={p}')
    return {**out, 'status': 'estimated', 'rho': rho, 'p_two_sided_asymptotic': p,
            'ci95_fisher_z_approximate': fisher_z_ci(rho, n)}


def read_obs(path):
    adata = ad.read_h5ad(path, backed='r')
    try:
        return adata.obs.copy(), pd.Index(adata.var_names), str(adata.X.dtype), adata.n_obs
    finally:
        adata.file.close()


def read_expression(path, genes, var_names):
    """Materialize only the requested columns, gene-keyed, in the stored dtype, from X (no raw, no layers)."""
    pos = {}
    for g in genes:
        hits = np.flatnonzero(var_names == g)
        require(len(hits) == 1, f'gene {g} matches {len(hits)} var_names')
        pos[g] = int(hits[0])
    order = sorted(set(pos.values()))
    require(len(order) == len(genes), 'requested genes do not map to distinct columns')
    adata = ad.read_h5ad(path, backed='r')
    try:
        block = adata.X[:, order].toarray()  # dense, C order, stored dtype
        stored = str(adata.X.dtype)
    finally:
        adata.file.close()
    column = {g: order.index(pos[g]) for g in genes}
    return block, column, {g: pos[g] for g in genes}, stored


def census(obs, spec):
    """Arm A: every original sample, by stored technology code (H5AD order is the row index)."""
    min_obs, selected = spec['min_observations_per_sample'], spec['selected_code']
    sample, tech = obs['sample'].to_numpy(), obs['tech'].to_numpy()
    identity = [c for c in obs.columns if DONOR_LIKE.search(c)]
    rows, index = [], {}
    for s in np.unique(sample):
        idx = np.flatnonzero(sample == s)
        t = tech[idx]
        n0, n1 = int((t == 0).sum()), int((t == 1).sum())
        rows.append({
            'sample': s.item(), 'n_all': int(len(idx)), 'n_code1': n1, 'n_code0': n0,
            'n_other_or_missing': int(len(idx)) - n0 - n1,
            'first_row_index': int(idx[0]), 'first_code': t[0].item(),
            'archived_included': bool(len(idx) >= min_obs and t[0] == selected),  # script 337, 348, 877
            'literal_included': bool(n1 >= min_obs),
            'age_pop_values': sorted(np.unique(obs['age_pop'].to_numpy()[idx]).tolist()),
            'country_values': sorted(np.unique(obs['Country'].to_numpy()[idx]).tolist()),
            'orig_ident_values': sorted(np.unique(obs['orig.ident'].to_numpy()[idx]).tolist()),
            **{f'{c}_values': sorted(np.unique(obs[c].to_numpy()[idx]).tolist()) for c in identity},
        })
        index[s.item()] = idx
    return rows, index, identity


def validity_problems(obs, n_obs, spec):
    """Registered UNINTERPRETABLE conditions on the immune object (brief.md)."""
    problems = []
    if n_obs != EXPECTED_OBS:
        problems.append(f'{n_obs} observations, expected {EXPECTED_OBS}')
    for c in ('sample', 'tech'):
        if c not in obs.columns:
            problems.append(f'obs.{c} missing')
        elif obs[c].isna().any():
            problems.append(f'obs.{c} has {int(obs[c].isna().sum())} missing values')
    if 'tech' in obs.columns:
        if not pd.api.types.is_integer_dtype(obs['tech']):
            problems.append(f'obs.tech dtype {obs["tech"].dtype} is not integer')
        bad = sorted(set(pd.unique(obs['tech'].dropna())) - set(spec['codes']))
        if bad:
            problems.append(f'obs.tech codes outside {spec["codes"]}: {bad}')
    if 'sample' in obs.columns and obs['sample'].nunique() != EXPECTED_SAMPLES:
        problems.append(f'{obs["sample"].nunique()} samples, expected {EXPECTED_SAMPLES}')
    return problems


def cross_tab(obs, history):
    """File totals by code x age_pop, beside the batch_007 counts (historical context; no gate)."""
    table = pd.crosstab(obs['tech'], obs['age_pop'])
    observed = {int(c): {int(a): int(table.loc[c, a]) for a in table.columns} for c in table.index}
    hist = json.loads(history)['Immune']['tech_balance']
    # batch_007/run_qc.py 60-75: tech 0=scRNA, 1=snRNA; age_pop 0=old_pop, 1=young_pop.
    previous = {code: {0: hist[name]['old_n'], 1: hist[name]['young_n']}
                for code, name in ((0, 'scRNA'), (1, 'snRNA'))}
    return {'code_by_age_pop': observed, 'batch_007_counts': previous, 'equal_to_batch_007': observed == previous,
            'note': 'batch_007 counts predate the hash pin; context only.'}


def sample_means(score, tfs, idx):
    """Archive arithmetic: float(vector[ascending row indices].mean()) (run_immune_tfsasp.py 344, 351)."""
    return float(score[idx].mean()), {tf: float(v[idx].mean()) for tf, v in tfs.items()}


def table_rows(samples, means, census_by_sample):
    return [{'sample': s, 'n_all': census_by_sample[s]['n_all'], 'n_code0': census_by_sample[s]['n_code0'],
             'n_code1': census_by_sample[s]['n_code1'], 'sasp12_mean': means[s][0],
             **{f'{tf}_mean': v for tf, v in means[s][1].items()}} for s in samples]


def arm_b(spec, rows, index, score, tfs, archive_csv):
    """Historical reconstruction and the registered archival gate."""
    by = {r['sample']: r for r in rows}
    chosen = [r['sample'] for r in rows if r['archived_included']]
    means = {s: sample_means(score, tfs, index[s]) for s in chosen}
    archived = read_table(archive_csv)
    result, checks = {}, []
    for tf in spec['factors']:
        res = correlate([means[s][1][tf] for s in chosen], [means[s][0] for s in chosen], spec['min_pairs'])
        try:
            row = one_row(archived, ARCHIVE_CSV, TF=tf)
            ok_n = row['N_snRNA'] == str(ARCHIVED_N)
            ok_rho = res['rho'] is not None and f'{res["rho"]:.4f}' == f'{float(row["snRNA_rho"]):.4f}'
            ok_p = res['rho'] is not None and \
                f'{res["p_two_sided_asymptotic"]:.2e}' == f'{float(row["snRNA_p"]):.2e}'
            res['archived'] = {'file_line': row['file_line'], 'N': row['N_snRNA'], 'rho': row['snRNA_rho'],
                               'p': row['snRNA_p'], 'match_N': ok_n, 'match_rho_4dp': ok_rho, 'match_p_3sf': ok_p}
            checks.append(ok_n and ok_rho and ok_p)
        except TechnicalFailure as exc:
            res['archived'] = {'error': str(exc)}
            checks.append(False)
        result[tf] = res
    gate = len(chosen) == ARCHIVED_N and all(checks)
    return {'samples': chosen, 'n_samples': len(chosen),
            'observations_in_means': sum(by[s]['n_all'] for s in chosen),
            'code0_observations_in_means': sum(by[s]['n_code0'] for s in chosen),
            'per_sample': table_rows(chosen, means, by), 'correlations': result,
            'gate': {'passed': gate, 'rule': f'N={ARCHIVED_N} and each keyed rho at 4 dp and p at 3 sf equals '
                                             f'{ARCHIVE_CSV}'},
            'context': 'Archival raw p-values and approximate intervals; unadjusted Spearman on sample means.'}, means


def arm_c(spec, rows, index, tech, score, tfs, b_means):
    """Literal code-1: filter observations, then aggregate and threshold over all samples."""
    by = {r['sample']: r for r in rows}
    selected, min_obs = spec['selected_code'], spec['min_observations_per_sample']
    kept = {s: idx[tech[idx] == selected] for s, idx in index.items()}
    chosen = [s for s in sorted(kept) if len(kept[s]) >= min_obs]
    means = {s: sample_means(score, tfs, kept[s]) for s in chosen}
    result = {tf: correlate([means[s][1][tf] for s in chosen], [means[s][0] for s in chosen], spec['min_pairs'])
              for tf in spec['factors']}
    # Holm over the fixed family of three; an undefined comparison keeps m = 3 (entered as p = 1, ranked
    # last, so it cannot lower another adjustment) and its p-value is not reported.
    raw = [result[tf]['p_two_sided_asymptotic'] for tf in spec['factors']]
    adjusted = multipletests([1.0 if p is None else p for p in raw], method='holm')[1]
    for tf, p, a in zip(spec['factors'], raw, adjusted):
        result[tf]['p_holm_family3'] = None if p is None else float(a)
    shared = [s for s in chosen if s in b_means]
    agreement = []
    for s in shared:
        diffs = [abs(means[s][0] - b_means[s][0])] + [abs(means[s][1][tf] - b_means[s][1][tf]) for tf in spec['factors']]
        agreement.append({'sample': s, 'n_code0': by[s]['n_code0'], 'max_abs_mean_difference': max(diffs),
                          'means_identical': max(diffs) == 0.0})
    return {'samples': chosen, 'n_samples': len(chosen),
            'code1_observations_in_means': sum(len(kept[s]) for s in chosen),
            'per_sample': [{**r, 'n_kept_code1': int(len(kept[r['sample']]))}
                           for r in table_rows(chosen, means, by)],
            'correlations': result, 'shared_sample_mean_agreement': agreement,
            'label': 'Sensitivity re-estimate on the same file; not independent replication. Asymptotic SciPy '
                     'p-values and approximate intervals do not decide purity.'}


def run_immune(design, data, out):
    spec = next(e for e in design['experiments'] if e['id'] == IMMUNE)
    require(spec['sasp_genes'] == ARCHIVE_SASP12, 'design SASP panel differs from the archived panel order')
    require(spec['matrix'] == 'X' and sorted(spec['codes']) == [0, 1], 'design matrix/codes differ from the brief')
    result = {'status': 'running', 'code_convention': CODE_CONVENTION}
    path = (ROOT / H5AD).resolve(strict=True)
    obs, var_names, x_dtype, n_obs = read_obs(path)
    result['object'] = {'n_obs': n_obs, 'obs_columns': list(obs.columns), 'X_dtype': x_dtype,
                        'sample_dtype': str(obs['sample'].dtype) if 'sample' in obs else None,
                        'tech_dtype': str(obs['tech'].dtype) if 'tech' in obs else None,
                        'tech_code_counts': {str(k): int(v) for k, v in obs['tech'].value_counts(dropna=False)
                                             .sort_index().items()} if 'tech' in obs else None}
    problems = validity_problems(obs, n_obs, spec)
    rows, index, identity = census(obs, spec)
    archived = [r for r in rows if r['archived_included']]
    literal = [r for r in rows if r['literal_included']]
    a_ids, l_ids = {r['sample'] for r in archived}, {r['sample'] for r in literal}
    result['A_census'] = {
        'per_sample': rows, 'n_samples': len(rows), 'n_observations': int(sum(r['n_all'] for r in rows)),
        'donor_like_fields': identity or 'none found (searched obs names for donor/individual/patient/subject/person)',
        'sample_equals_donor': 'archived convention (script line 15); unverified',
        'orig_ident_note': 'Seurat identity field, reported per sample; not established as a donor identifier.',
        'mixed_age_pop_samples': [r['sample'] for r in rows if len(r['age_pop_values']) > 1],
        'file_totals': lookup(lambda: cross_tab(obs, data['experiments/batch_007/results.json'])),
        'overlap': {'archived': sorted(a_ids), 'literal': sorted(l_ids), 'intersection': sorted(a_ids & l_ids),
                    'archived_only': sorted(a_ids - l_ids), 'literal_only': sorted(l_ids - a_ids)},
        'archived_samples_with_code0': [r['sample'] for r in archived if r['n_code0'] >= 1],
        'archived_summed_observations': int(sum(r['n_all'] for r in archived)),
        'archived_summed_code0_observations': int(sum(r['n_code0'] for r in archived)),
        'literal_summed_code1_observations': int(sum(r['n_code1'] for r in literal)),
    }
    csv_path = out / f'{IMMUNE}_census.csv'
    frame = pd.DataFrame([{k: ';'.join(map(str, v)) if isinstance(v, list) else v for k, v in r.items()} for r in rows])
    result['A_census']['csv'] = {'path': str(csv_path),
                                 'sha256': atomic_write(csv_path, frame.to_csv(index=False).encode())}
    if problems:
        result.update(status='completed', classification='UNINTERPRETABLE', problems=problems,
                      decision='Registered invalidity condition; census counts reported, arms B and C not run.')
        return result

    try:
        genes = spec['sasp_genes'] + spec['factors']
        block, column, positions, stored = read_expression(path, genes, var_names)
        require(block.shape[0] == n_obs, 'expression rows differ from obs rows')
        sasp = np.ascontiguousarray(block[:, [column[g] for g in spec['sasp_genes']]])
        score = sasp.mean(axis=1)  # run_immune_tfsasp.py 214-217: dense row mean over the 12-gene panel
        tfs = {tf: np.ascontiguousarray(block[:, column[tf]]) for tf in spec['factors']}
        result['expression'] = {'matrix': 'X (no raw, no layers, no normalization)', 'stored_dtype': stored,
                                'score_dtype': str(score.dtype), 'var_positions': positions,
                                'nonfinite_values': int((~np.isfinite(block)).sum())}
        b, b_means = arm_b(spec, rows, index, score, tfs, data[ARCHIVE_CSV])
        result['B_reconstruction'] = b
    except Exception as exc:
        result.update(status='technical_failure', classification='UNINTERPRETABLE',
                      error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc(),
                      decision='Census reported; arms B and C failed technically and carry no result.')
        return result

    if not b['gate']['passed']:
        b['quarantined'] = 'Gate failed: values shown only as gate diagnostics; no scientific interpretation.'
        result.update(status='completed', classification='UNINTERPRETABLE_ARCHIVAL_GATE_FAILED',
                      C_literal_code1='not reported: archival gate failed (brief.md IF WRONG)',
                      decision='Census reported independently; numerical attribution of B and C quarantined.')
        return result

    status = 'completed'
    try:
        c = arm_c(spec, rows, index, obs['tech'].to_numpy(), score, tfs, b_means)
        result['C_literal_code1'] = c
        # POSITIVE-pattern consistency: every archived sample is in the literal set, and pure samples give
        # identical means under both arms (same observations, same arithmetic).
        result['consistency_checks'] = {
            'archived_subset_of_literal': a_ids <= l_ids,
            'pure_shared_samples_identical_means': all(x['means_identical'] for x in c['shared_sample_mean_agreement']
                                                       if x['n_code0'] == 0)}
    except Exception as exc:
        status = 'partial_failure'
        result['C_literal_code1'] = {'status': 'technical_failure', 'error': f'{type(exc).__name__}: {exc}',
                                     'traceback': traceback.format_exc()}
    mixed = result['A_census']['archived_samples_with_code0']
    result.update(status=status, classification='H081_REFUTED' if mixed else 'H081_SUPPORTED',
                  decision=(f'{len(mixed)} of {ARCHIVED_N} archived samples include code-0 observations; '
                            'technology-pure wording is not supported.' if mixed else
                            f'All {ARCHIVED_N} archived samples contain only code-1 observations.'))
    return result


# ---------------------------------------------------------------- exp_081_labels

def lookup(fn):
    try:
        return {'status': 'ok', **fn()}
    except Exception as exc:
        return {'status': 'invalid', 'error': f'{type(exc).__name__}: {exc}'}


def musc_rank(data):
    src = 'experiments/batch_060/musc_partial.csv'
    t = read_table(data[src])
    require(len(t) == 6 and t['TF'].is_unique, f'{src}: expected six unique TFs, found {len(t)} rows')
    require(set(t['N']) == {'23'}, f'{src}: N values {sorted(set(t["N"]))}')
    # Competition rank at the stored 4-dp precision: equal stored values share the better rank.
    rank = t['partial_rho'].astype(float).rank(method='min', ascending=False).astype(int)
    rows = sorted(({'tf': r['TF'], 'n': int(r['N']), 'adjusted': r['partial_rho'], 'p_adjusted': r['p_partial'],
                    'paired_unadjusted': r['raw_rho'], 'p_unadjusted': r['p_raw'], 'rank_by_adjusted': int(k),
                    'file_line': i + 2} for (i, r), k in zip(t.iterrows(), rank)),
                  key=lambda r: (r['rank_by_adjusted'], r['tf']))
    junb = next(r['rank_by_adjusted'] for r in rows if r['tf'] == 'JUNB')
    canonical = one_row(read_table(data['experiments/batch_050/canonical_tf_sasp_table_final.csv']),
                        'batch_050 canonical', dataset='HLMA', compartment='MuSC', tf='JUNB')
    return {'source': src, 'rows': rows, 'factors_ranked_above_JUNB': [r['tf'] for r in rows if r['rank_by_adjusted'] < junb],
            'JUNB_rank': junb, 'JUNB_canonical_screen': {k: canonical[k] for k in
                                                        ('file_line', 'n_donors', 'rho', 'p_value', 'ci_95_low', 'ci_95_high')},
            'note': 'Archived lookup; the producer and runtime method of this table are not established. '
                    'The canonical estimate is a separate screen, not the raw member of the adjusted contrast.'}


def fap_row(data):
    src = 'experiments/batch_060/i2_partial_correlations.csv'
    r = one_row(read_table(data[src]), src, TF='CEBPB', compartment='FAP')
    diff = Decimal(r['partial_rho']) - Decimal(r['raw_rho'])
    canonical = one_row(read_table(data['experiments/batch_050/canonical_tf_sasp_table_final.csv']),
                        'batch_050 canonical', dataset='HLMA', compartment='FAP', tf='CEBPB')
    return {'source': src, 'file_line': r['file_line'], 'n': r['N'], 'paired_unadjusted': r['raw_rho'],
            'p_unadjusted': r['p_raw'], 'adjusted': r['partial_rho'], 'p_adjusted': r['p_partial'],
            'within_060_difference': diff, 'stored_delta': r['delta'],
            'difference_equals_stored_delta': diff == Decimal(r['delta']),
            'canonical_screen': {k: canonical[k] for k in ('file_line', 'n_donors', 'rho', 'p_value', 'note')}}


def growth_factor(data):
    src = 'experiments/batch_030/results.json'
    part = json.loads(data[src])['part_a_correlation']
    act, ctrl = part['fap_gf_vs_musc_activation'], part['fap_gf_vs_musc_inflammation']
    code = data['experiments/batch_030/run_batch030.py'].decode()
    n_keys = [k for k in ctrl if k == 'n' or k.startswith('n_')]
    return {'source': src,
            'activation': {k: act[k] for k in ('pearson_rho', 'pearson_p', 'spearman_rho', 'spearman_p',
                                               'n_matched_donors')},
            'control_inflammation': {'pearson_rho': ctrl['pearson_rho'], 'pearson_p': ctrl['pearson_p'],
                                     'n': {k: ctrl[k] for k in n_keys} if n_keys else 'not archived'},
            'producer_lines': source_lines(code, r'pearsonr\(|spearmanr\(|dropna\(subset|pearson_rho'),
            'identity': "The field named pearson_rho is a Pearson r if its producer line calls scipy pearsonr."}


def adjusted_method(data):
    code = data['experiments/batch_060/run_i2_partial.py'].decode()
    calls = source_lines(code, r'partial_corr\(|compute_partial_correlation_\w+\(')
    pg_calls = [c for c in calls if 'pg.partial_corr(' in c['text']]
    try:  # read the installed source as text; importing the package is unnecessary
        spec = importlib.util.find_spec('pingouin')
        text = (Path(spec.submodule_search_locations[0]) / 'correlation.py').read_text()
        signature = re.search(r'def partial_corr\((.*?)\):', text, re.S).group(1)
        installed = {'version': metadata.version('pingouin'),
                     'partial_corr_method_default': re.search(r'method\s*=\s*["\'](\w+)["\']', signature).group(1)}
    except Exception as exc:
        installed = {'unavailable': f'{type(exc).__name__}: {exc}'}
    return {'archived_method_field': json.loads(data['experiments/batch_060/results.json'])['method'],
            'call_lines': calls, 'pingouin_call_has_method_argument': any('method=' in c['text'] for c in pg_calls),
            'installed_pingouin_now': installed,
            'note': 'The executed path (pingouin or rank-residualization fallback) is not archived; the installed '
                    'package does not identify the original runtime. Use "adjusted correlation".'}


def run_labels(data):
    parts = {'musc_adjusted_rank': lookup(lambda: musc_rank(data)), 'fap_cebpb': lookup(lambda: fap_row(data)),
             'growth_factor': lookup(lambda: growth_factor(data)),
             'adjusted_estimator': lookup(lambda: adjusted_method(data))}
    failed = [k for k, v in parts.items() if v['status'] != 'ok']
    return {'status': 'completed' if not failed else 'partial_failure', 'invalid_lookups': failed,
            'sampling': 'finite source lookup; values copied from hash-verified files, no regeneration', **parts}


# ---------------------------------------------------------------- main

def versions():
    names = ['anndata', 'h5py', 'numpy', 'pandas', 'scipy', 'statsmodels', 'PyYAML']
    return {n: metadata.version(n) for n in names}


def main():
    started, clock = utc(), time.perf_counter()
    on_nas(ROOT / 'data' / 'runs' / 'iteration_081')
    out = on_nas(BATCH / 'run')
    if not out.is_dir():
        raise RuntimeError(f'REFUSED: {out} is not a directory')
    design_bytes, brief_bytes = (BATCH / 'design.yaml').read_bytes(), (BATCH / 'brief.md').read_bytes()
    require(sha256_bytes(design_bytes) == DESIGN_SHA256, 'design.yaml differs from the registered design')
    require(sha256_bytes(brief_bytes) == BRIEF_SHA256, 'brief.md differs from the registered brief')
    design = yaml.safe_load(design_bytes)
    require([e['id'] for e in design['experiments']] == [IMMUNE, LABELS], 'registered experiment ids differ')
    receipts, data, bad = verify_inputs()

    errors, results = [], {}
    if bad:
        status = 'refused_input_hash_mismatch'
        for exp in (IMMUNE, LABELS):
            results[exp] = {'status': 'not_run', 'reason': f'input hash mismatch: {bad}'}
    else:
        for exp, job in ((IMMUNE, lambda: run_immune(design, data, out)), (LABELS, lambda: run_labels(data))):
            try:
                results[exp] = job()
            except Exception as exc:  # isolated: the other experiment still publishes
                results[exp] = {'status': 'technical_failure', 'error': f'{type(exc).__name__}: {exc}'}
                errors.append({'experiment': exp, 'error': results[exp]['error'], 'traceback': traceback.format_exc()})
            if exp == IMMUNE:
                checkpoint = {'status': 'incomplete', **results, 'errors': errors}
                atomic_write(out / 'results.json', json.dumps(jsonable(checkpoint), allow_nan=False).encode())
        status = 'completed' if all(r['status'] == 'completed' for r in results.values()) else 'partial_failure'

    report = {
        'iteration': design['iteration'], 'batch': design['batch'], 'hypothesis': design['hypothesis'],
        'status': status, 'seeds': [], 'runs': 1, 'inputs': receipts, **results, 'errors': errors,
        'interpretation_limits': [
            'Deterministic enumerations: the significance criterion is not applicable (AGENTS.md line 73).',
            'The immune values are unadjusted Spearman coefficients on sample means, not partial correlations.',
            'Units are H5AD sample labels; sample = donor is the archived convention, unverified.',
            'Arm C shares the data of arm B; it is a sensitivity re-estimate, never independent replication.',
            'Fisher-z intervals and SciPy p-values are approximate; they do not decide purity or causal evidence.',
            'Physical modality names for codes 0/1 are the project convention, not an independent codebook.',
            'Lookups copy archived values; they do not establish how those tables were produced.'],
        'provenance': {'registration_commit': REGISTRATION, 'script_sha256': sha256_file(Path(__file__)),
                       'design_sha256': DESIGN_SHA256, 'brief_sha256': BRIEF_SHA256,
                       'manifest_sha256': MANIFEST_SHA256, 'results_path': str(out / 'results.json'),
                       'archived_script_executed': False},
        'environment': {'python': platform.python_version(), 'executable': sys.executable,
                        'platform': platform.platform(), 'packages': versions(), 'gpu': 'not used',
                        'network': 'not used', 'command': [sys.executable, *sys.argv], 'cwd': os.getcwd(),
                        'started_utc': started, 'finished_utc': utc(),
                        'elapsed_seconds': time.perf_counter() - clock},
    }
    payload = (json.dumps(jsonable(report), indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    digest = atomic_write(out / 'results.json', payload)
    print(json.dumps({'status': status, 'results': str(out / 'results.json'), 'sha256': digest,
                      IMMUNE: results[IMMUNE].get('classification', results[IMMUNE]['status']),
                      LABELS: results[LABELS]['status']}))
    return 0 if status == 'completed' else (2 if bad else 1)


if __name__ == '__main__':
    sys.exit(main())
