#!/usr/bin/env python3
"""batch_082: technology composition of every sample label, and a one-variable sensitivity.

Implements experiments/batch_082/brief.md and design.yaml as registered.

For each pinned H5AD (Vascular, FAP, MuSC) and its record (exp_082_vascular, exp_082_fap, exp_082_musc):
  census every observation, by decoded sample and technology label, in file order (independent arm:
              its validity never depends on the numerical gate; brief.md DECISION RULE);
  historical reconstruction of the producer that wrote the archived table, gated against the April stdout
              (joint_execution.txt / musc_execution.txt) and the archived CSV rows (N exact, coefficients
              within 0.000050000001; design.yaml historical_gate);
  sensitivity only when that compartment's gate passes: the technology covariate is replaced by the
              snRNA fraction; samples, responses, scoring, other covariates and estimator stay fixed.

Producers (brief.md "Reconstruction and one-variable sensitivity"):
  Vascular, FAP batch_060/run_i2_partial.py lines 262-383 (aggregation) and 203-237 (the rank-residual
                 fallback; the April log prints "pingouin error: 'p-val'" before every factor, so the
                 pingouin branch produced nothing and is not called here).
  MuSC the separate heredoc in musc_execution.txt (sklearn LinearRegression on unranked
                 sample-level signals, Spearman on residuals).
The archived code is never imported or executed (it writes into batch_060).

Expression comes from X only (no raw, no layers), 18 columns read in bounded row blocks in the stored
dtype: CSR via anndata.io.sparse_dataset row slices, contiguous dense via h5py hyperslabs.
Deterministic; no seed. No significance test or population inference is added; p-values are reproduced
only as nominal historical diagnostics.
"""

import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path('<REPO_ROOT>')   # explicit root, as in batch_060 line 48
BATCH = ROOT / 'experiments' / 'batch_082'
NAS = '<DATA_ROOT>'
REGISTRATION = '52bcc646a1865f737aa32ab76e694f6f09bc3f06'
BRIEF_SHA256 = 'd46e26edfdb748b057b95971fbd73e8980e39dd126267bbe443934252c24bc4d'
DESIGN_SHA256 = 'beaad1719a8ca78e985efce60a9964f5772668479fe4a65156d91aa28e554a5f'
MANIFEST_SHA256 = 'bb459c942d955ac73d20b7147257e4ae0a5a40d9bc84e8ed4e201356a4121f2c'
JOINT_CSV = 'experiments/batch_060/i2_partial_correlations.csv'
MUSC_CSV = 'experiments/batch_060/musc_partial.csv'
TOL = 0.000050000001  # design.yaml historical_gate: half the 4-dp print unit plus 1e-12
RECORDS = {'Vascular': 'exp_082_vascular', 'FAP': 'exp_082_fap', 'MuSC': 'exp_082_musc'}
SASP12 = ['CCL2', 'CCL7', 'CCL20', 'CXCL1', 'CXCL2', 'CXCL3', 'CXCL8', 'IL6',
          'MMP1', 'MMP3', 'SERPINE1', 'PLAU']               # run_i2_partial.py 54-55 and musc heredoc (same order)
TF_LIST = ['JUNB', 'CDKN1A', 'CEBPB', 'KLF10', 'EGR1', 'FOS']  # run_i2_partial.py 58 and musc heredoc
UNKNOWN_LIKE = re.compile(r'^\s*(unknown|unk|na|n/a|nan|none|null|-|)\s*$', re.I)
SPARSE_BLOCK_ROWS = 4096          # bounded CSR row slices (no published standard; memory bound only)
DENSE_BLOCK_BYTES = 256 << 20     # bounded dense hyperslabs (no published standard; memory bound only)

# Printed observables of the April runs, copied from the hash-pinned excerpts.
# joint_execution.txt "Loading <file>" blocks: shape, detected columns, donors, age range, sex/tech values and
# the printed encoding dicts (run_i2_partial.py 303 and 322 zip the characters of the sorted unique labels).
TECH_ENC = {'s': 's', 'c': 'n', 'R': 'R', 'N': 'N', 'A': 'A'}
SEX_ENC = {'F': 'M', 'e': 'a', 'm': 'l', 'a': 'e'}
JOINT_APRIL = {
    'Vascular': {'shape': [28160, 48355],
                 'columns': {'donor_col': 'sample', 'age_col': 'age', 'sex_col': 'Sex', 'tech_col': 'tech'},
                 'donors_before': 23, 'donors_after': 23, 'age_range': ['15', '99'], 'sex_values': [0.0, 1.0],
                 'tech_values': [0.0, 1.0], 'sex_encoding': SEX_ENC, 'tech_encoding': TECH_ENC},
    'FAP': {'shape': [40389, 37841],
            'columns': {'donor_col': 'sample', 'age_col': 'age', 'sex_col': 'Sex', 'tech_col': 'tech'},
            'donors_before': 22, 'donors_after': 22, 'age_range': ['15', '92'], 'sex_values': [0.0, 1.0],
            'tech_values': [0.0, 1.0], 'sex_encoding': SEX_ENC, 'tech_encoding': TECH_ENC},
    'MuSC': {'shape': [9559, 48355], 'columns': {'donor_col': 'sample', 'age_col': 'age', 'tech_col': 'tech'},
             'donors_before': 23, 'donors_after': 23, 'age_range': ['15', '99'], 'sex_values': [-1.0],
             'tech_values': [0.0, 1.0], 'tech_encoding': TECH_ENC},
}
# musc_execution.txt successful output: "N donors: 23" and the five printed head rows.
MUSC_APRIL = {'n_donors': 23, 'head': [['OM1', 82, 0, 0], ['OM2', 79, 0, 0], ['OM3', 84, 1, 0],
                                       ['OM4', 79, 1, 0], ['OM5', 82, 1, 1]]}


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


def failure(exc):
    return {'status': 'technical_failure', 'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()}


def on_nas(path):
    """Resolve path; refuse unless its effective mount is the live CIFS NAS (batch_081 run.py 94-102)."""
    real = path.resolve(strict=True)
    mounts = [line.split()[1:3] for line in Path('/proc/self/mounts').read_text().splitlines()]
    # Longest containing mount point; for one point the last entry is live (autofs, then cifs).
    point, fstype = sorted((m for m in mounts if real.is_relative_to(m[0])), key=lambda m: len(m[0]))[-1]
    if point != NAS or fstype not in ('cifs', 'smb3'):
        raise RuntimeError(f'REFUSED: {real} is on {point} ({fstype}), not the CIFS mount {NAS}')
    return real


def jsonable(x):
    """Strict JSON: numpy scalars to Python, non-finite floats to null, tuples to lists."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def atomic_write(path, data):
    """Stage beside the target, fsync, rename, then confirm the published bytes (batch_081 run.py 120-129)."""
    staged = path.with_name(f'.{path.name}.tmp')
    with staged.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staged, path)
    require(path.read_bytes() == data, f'published {path} differs from the staged bytes')
    return sha256_bytes(data)


def read_table(data):
    """CSV as strings, so stored values are compared exactly as archived."""
    return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)


def one_row(table, source, **keys):
    """The unique row matching all keys; zero or duplicate rows invalidate the lookup."""
    mask = np.ones(len(table), dtype=bool)
    for column, value in keys.items():
        mask &= (table[column] == value).to_numpy()
    hits = np.flatnonzero(mask)
    require(len(hits) == 1, f'{source}: {len(hits)} rows match {keys}')
    return {'file_line': int(hits[0]) + 2, **table.iloc[hits[0]].to_dict()}  # +2: header and 1-based


def ordered_hash(series):
    """SHA-256 of the decoded values in file order, one per line, '<NA>' for missing."""
    values = ['<NA>' if pd.isna(v) else str(v) for v in series.tolist()]
    return sha256_bytes('\n'.join(values).encode())


# ---------------------------------------------------------------- inputs

def verify_manifest():
    """Hash every manifest entry. Any mismatch refuses the numerical arms (they depend on these sources)."""
    manifest = (BATCH / 'source_sha256.txt').read_bytes()
    require(sha256_bytes(manifest) == MANIFEST_SHA256, 'source_sha256.txt differs from the registered manifest')
    receipts, data = {}, {}
    for line in manifest.decode().splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        raw = (ROOT / rel).resolve(strict=True).read_bytes()
        digest = sha256_bytes(raw)
        receipts[rel] = {'bytes': len(raw), 'sha256': digest, 'expected_sha256': expected, 'match': digest == expected}
        data[rel] = raw
    return receipts, data, [rel for rel, r in receipts.items() if not r['match']]


def fingerprint(rel):
    """Present-file identity. No April input hash exists, so byte identity with April stays UNVERIFIED."""
    real = on_nas(ROOT / rel)
    before = real.stat()
    digest = sha256_file(real)
    after = real.stat()
    with h5py.File(real, 'r') as h:
        x = h['X']
        enc = x.attrs.get('encoding-type', 'unknown')
        if isinstance(x, h5py.Dataset):
            layout = {'shape': list(x.shape), 'dtype': str(x.dtype), 'chunks': x.chunks, 'compression': x.compression}
        else:
            layout = {'shape': [int(v) for v in x.attrs['shape']],
                      **{k: {'shape': list(x[k].shape), 'dtype': str(x[k].dtype)} for k in x}}
    return {'path': rel, 'resolved': str(real), 'bytes': before.st_size,
            'mtime_utc': datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(), 'sha256': digest,
            'unchanged_during_hash': (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            'X': {'encoding': str(enc), **layout},
            'april_byte_identity': 'UNVERIFIED: no April input hash exists (brief.md Design Review); present file '
                                   'pinned by this sha256'}


def read_obs_var(path):
    """Decoded obs and var names through anndata's element reader (the reader read_h5ad uses)."""
    with h5py.File(path, 'r') as h:
        obs = ad.io.read_elem(h['obs'])
        var_names = pd.Index(ad.io.read_elem(h['var']).index)
    return obs, var_names


def read_columns(path, genes, var_names):
    """X columns for `genes`, in that order, stored dtype, row blocks of bounded size."""
    pos = {}
    for g in genes:
        hits = np.flatnonzero(var_names == g)
        require(len(hits) == 1, f'gene {g} matches {len(hits)} var_names')
        pos[g] = int(hits[0])
    cols = np.array([pos[g] for g in genes])
    require(len(set(cols.tolist())) == len(genes), 'requested genes do not map to distinct columns')
    with h5py.File(path, 'r') as h:
        x = h['X']
        enc = x.attrs.get('encoding-type')
        if enc == 'csr_matrix':
            ds = ad.io.sparse_dataset(x)
            n, dtype = int(ds.shape[0]), ds.dtype
            block = np.empty((n, len(genes)), dtype=dtype)
            for r0 in range(0, n, SPARSE_BLOCK_ROWS):
                r1 = min(n, r0 + SPARSE_BLOCK_ROWS)
                block[r0:r1] = ds[r0:r1][:, cols].toarray()
            method = f'anndata.io.sparse_dataset CSR row slices of {SPARSE_BLOCK_ROWS} rows'
        elif enc == 'array' and isinstance(x, h5py.Dataset):
            n, dtype = int(x.shape[0]), x.dtype
            lo, hi = int(cols.min()), int(cols.max()) + 1
            rows = max(1, DENSE_BLOCK_BYTES // ((hi - lo) * dtype.itemsize))
            block = np.empty((n, len(genes)), dtype=dtype)
            for r0 in range(0, n, rows):
                r1 = min(n, r0 + rows)
                block[r0:r1] = x[r0:r1, lo:hi][:, cols - lo]
            method = f'h5py dense hyperslab rows of {rows} x columns [{lo}, {hi})'
        else:
            raise TechnicalFailure(f'X encoding {enc!r} is neither csr_matrix nor dense array')
    nonfinite = {g: int((~np.isfinite(block[:, j])).sum()) for j, g in enumerate(genes)}
    return block, {'var_positions': pos, 'stored_dtype': str(dtype), 'read': method, 'nonfinite_values': nonfinite,
                   'matrix': 'X (no raw, no layers, no normalization)'}


# ---------------------------------------------------------------- census

def distinct(series, idx):
    vals = series.iloc[idx]
    present = vals.dropna().tolist()
    uniq = sorted(set(present), key=str)
    return {'values': uniq, 'n_missing': int(vals.isna().sum()),
            'n_unknown_like': int(sum(bool(UNKNOWN_LIKE.match(str(v))) for v in present)),
            'conflict': len(uniq) > 1}


def census(obs, n_obs, sex_col, labels):
    """Every observation by decoded sample and technology label; no threshold, weight or pooling."""
    problems = [f'obs.{c} missing' for c in ('sample', 'tech') if c not in obs.columns]
    if problems:
        return {'valid': False, 'classification': 'UNINTERPRETABLE', 'problems': problems}
    s, t = obs['sample'], obs['tech']
    for name, col in (('sample', s), ('tech', t)):
        if not isinstance(col.dtype, pd.CategoricalDtype):
            problems.append(f'obs.{name} dtype {col.dtype} is not the registered categorical encoding')
    if problems:
        return {'valid': False, 'classification': 'UNINTERPRETABLE', 'problems': problems}
    s_cats, t_cats = [str(c) for c in s.cat.categories], [str(c) for c in t.cat.categories]
    s_codes, t_codes = s.cat.codes.to_numpy(), t.cat.codes.to_numpy()
    if len(set(s_cats)) != len(s_cats):
        problems.append('repeated sample category labels')
    if sorted(t_cats) != sorted(labels):
        problems.append(f'technology categories {t_cats} differ from the registered pair {labels}')
    n_missing_sample, n_missing_tech = int((s_codes < 0).sum()), int((t_codes < 0).sum())
    if n_missing_sample:
        problems.append(f'{n_missing_sample} observations have no decodable sample label')
    if n_missing_tech:
        problems.append(f'{n_missing_tech} observations have no decodable technology label')
    code = {lab: (t_cats.index(lab) if lab in t_cats else None) for lab in labels}
    age = obs['age'] if 'age' in obs.columns else None
    sex = obs[sex_col] if sex_col in obs.columns else None
    if age is None:
        problems_meta = ['obs.age missing']
    else:
        problems_meta = []
    if sex is None:
        problems_meta.append(f'obs.{sex_col} missing')
    rows = []
    for k, label in enumerate(s_cats):
        idx = np.flatnonzero(s_codes == k)
        tc = t_codes[idx]
        n_sc = int((tc == code['scRNA']).sum()) if code['scRNA'] is not None else 0
        n_sn = int((tc == code['snRNA']).sum()) if code['snRNA'] is not None else 0
        total = int(len(idx))
        first = None if total == 0 else ('<NA>' if tc[0] < 0 else t_cats[tc[0]])
        rows.append({
            'sample': label, 'category_code': k, 'n_scRNA': n_sc, 'n_snRNA': n_sn,
            'n_other_or_missing_tech': total - n_sc - n_sn, 'n_total': total,
            'first_row_index': int(idx[0]) if total else None, 'first_technology': first,
            'first_technology_code': int(tc[0]) if total else None,
            'snRNA_fraction': n_sn / total if total else None,
            'mixed': n_sc > 0 and n_sn > 0,
            'n_differ_from_first': int((tc != tc[0]).sum()) if total else 0,
            'age': distinct(age, idx) if age is not None else 'field missing',
            'sex': distinct(sex, idx) if sex is not None else 'field missing',
        })
    total_sum = sum(r['n_total'] for r in rows)
    if total_sum != n_obs:
        problems.append(f'per-sample totals sum to {total_sum}, not the {n_obs} observations')
    nonempty = [r for r in rows if r['n_total']]
    mixed = [r['sample'] for r in nonempty if r['mixed']]
    out = {
        'sample_categories': s_cats, 'technology_codebook': {str(i): c for i, c in enumerate(t_cats)},
        'per_sample': rows,
        'file_totals': {
            'n_observations': n_obs, 'sum_of_sample_totals': total_sum,
            'n_scRNA': int(sum(r['n_scRNA'] for r in rows)), 'n_snRNA': int(sum(r['n_snRNA'] for r in rows)),
            'n_missing_sample': n_missing_sample, 'n_missing_tech': n_missing_tech,
            'n_sample_levels': len(s_cats), 'n_nonempty_samples': len(nonempty),
            'n_mixed_samples': len(mixed), 'n_pure_samples': len(nonempty) - len(mixed),
            'n_observations_differing_from_sample_first_label': int(sum(r['n_differ_from_first'] for r in rows)),
        },
        'mixed_samples': mixed,
        'empty_levels': {
            'sample': [r['sample'] for r in rows if r['n_total'] == 0],
            'tech': [c for i, c in enumerate(t_cats) if not (t_codes == i).any()],
            **({sex_col: [str(c) for i, c in enumerate(sex.cat.categories) if not (sex.cat.codes.to_numpy() == i).any()]}
               if sex is not None and isinstance(sex.dtype, pd.CategoricalDtype) else {}),
            **({'age': [str(c) for i, c in enumerate(age.cat.categories) if not (age.cat.codes.to_numpy() == i).any()]}
               if age is not None and isinstance(age.dtype, pd.CategoricalDtype) else {}),
        },
        'metadata': {
            'age_dtype': str(age.dtype) if age is not None else None,
            'sex_field': sex_col, 'sex_dtype': str(sex.dtype) if sex is not None else None,
            'sex_categories': [str(c) for c in sex.cat.categories]
            if sex is not None and isinstance(sex.dtype, pd.CategoricalDtype) else None,
            'samples_with_age_conflict': [r['sample'] for r in rows if isinstance(r['age'], dict) and r['age']['conflict']],
            'samples_with_sex_conflict': [r['sample'] for r in rows if isinstance(r['sex'], dict) and r['sex']['conflict']],
            'n_age_missing': int(age.isna().sum()) if age is not None else None,
            'n_sex_missing': int(sex.isna().sum()) if sex is not None else None,
            'problems': problems_meta,
            'note': 'Conflicting, missing or unknown metadata are reported here, never dropped; they do not '
                    'invalidate the composition census (brief.md UNINTERPRETABLE lists sample/tech only).',
        },
        'ordered_value_sha256': {c: ordered_hash(obs[c]) for c in ('sample', 'tech', 'age', sex_col) if c in obs.columns},
        'problems': problems,
    }
    if problems:
        out.update(valid=False, classification='UNINTERPRETABLE',
                   decision='Registered invalidity condition: composition attribution fails for this file.')
    else:
        out.update(valid=True, classification='H082A_REFUTED' if mixed else 'H082A_SUPPORTED',
                   decision=(f'{len(mixed)} of {len(nonempty)} sample labels carry both technology labels; '
                             'H082A (zero mixed samples) is refuted in the present file.' if mixed else
                             f'All {len(nonempty)} sample labels carry one technology label; H082A holds in the '
                             'present file.'),
                   scope='Describes the present (sha256-pinned) file, not the recorded April input.')
    return out


# ---------------------------------------------------------------- joint producer (run_i2_partial.py)

def extract_donor_metadata(obs):
    """run_i2_partial.py 87-127, verbatim logic."""
    result = {}
    for col in ['sample', 'DonorID', 'donor_id', 'SampleID']:
        if col in obs.columns:
            result['donor_col'] = col
            break
    for col in ['age', 'Age', 'age_val', 'AgeYears']:
        if col in obs.columns:
            result['age_col'] = col
            break
    if 'age_col' not in result and 'age_pop' in obs.columns:
        result['age_col'] = 'age_pop'
    for col in ['sex', 'Sex', 'sex_val', 'Gender']:
        if col in obs.columns:
            result['sex_col'] = col
            break
    for col in ['tech', 'Tech', 'Tech_RNA', 'technology']:
        if col in obs.columns:
            result['tech_col'] = col
            break
    return result


def extract_age_numeric(obs, age_col):
    """run_i2_partial.py 130-168, verbatim logic (string ages: float(), else '_' parts within 10-110)."""
    if age_col not in obs.columns:
        return pd.Series([np.nan] * len(obs), index=obs.index)
    col_data = obs[age_col]
    if pd.api.types.is_numeric_dtype(col_data):
        return col_data.astype(float)

    def extract_number(x):
        try:
            return float(x)
        except Exception:
            parts = str(x).split('_')
            for p in parts:
                try:
                    num = float(p)
                    if 10 <= num <= 110:
                        return num
                except Exception:
                    continue
            return np.nan

    result = col_data.apply(extract_number)
    return pd.to_numeric(result, errors='coerce')


def binary_code(data, sort_strings):
    """run_i2_partial.py 288-301 (sex, unsorted) and 310-320 (tech, sorted): category codes as float."""
    if hasattr(data, 'cat') and data.dtype.name == 'category':
        return data.cat.codes.replace(-1, -1).astype(float), {str(i): str(c) for i, c in enumerate(data.cat.categories)}
    unique = data.dropna().unique()
    mapping = {v: float(i) for i, v in enumerate(sorted(unique) if sort_strings else unique)}
    return data.map(mapping).fillna(-1), {str(int(v)): str(k) for k, v in mapping.items()}


def joint_donor_table(obs, score=None, tfs=None):
    """run_i2_partial.py 262-383 (aggregation and printed observables). score/tfs None: metadata only."""
    obs = obs.copy()
    col_map = extract_donor_metadata(obs)
    donor_col = col_map.get('donor_col')
    require(donor_col is not None, 'no donor column found')
    age_col = col_map.get('age_col')
    obs['age_numeric'] = extract_age_numeric(obs, age_col) if age_col else np.nan
    printed, codebook = {'columns': col_map}, {}
    for key, sort_strings in (('sex', False), ('tech', True)):
        col = col_map.get(f'{key}_col')
        if col:
            obs[f'{key}_binary'], codebook[key] = binary_code(obs[col], sort_strings)
            try:  # the April print expression, kept as an identity check of the sorted unique labels
                printed[f'{key}_encoding'] = dict(zip(*np.unique(obs[col].dropna(), return_index=False)))
            except Exception as exc:
                printed[f'{key}_encoding'] = f'{type(exc).__name__}: {exc}'
        else:
            obs[f'{key}_binary'] = pd.Series([-1.0] * len(obs), index=obs.index)
            codebook[key] = 'field not detected: constant -1 (script line 305/324)'
    agg = {}
    if score is not None:
        obs['SASP12'] = score
        agg['SASP12'] = 'mean'
    agg.update({'age_numeric': 'first', 'sex_binary': 'first', 'tech_binary': 'first'})
    for tf in (TF_LIST if tfs is not None else []):
        obs[f'TF_{tf}'] = tfs[tf]
        agg[f'TF_{tf}'] = 'mean'
    # observed=False is the pandas default in the April run (its FutureWarning) and here; explicit for clarity.
    donor_df = obs.groupby(donor_col, observed=False).agg(agg).reset_index().rename(columns={donor_col: 'donor_id'})
    for col in ['age_numeric', 'sex_binary', 'tech_binary']:
        donor_df[col] = pd.to_numeric(donor_df[col], errors='coerce')
    counts = obs.groupby(donor_col, observed=False).size().reset_index()
    counts.columns = ['donor_id', 'n_cells']
    n_rows = len(donor_df)
    donor_df = donor_df.merge(counts, on='donor_id')
    require(len(donor_df) == n_rows and donor_df['donor_id'].is_unique, 'donor/cell-count join is not one-to-one')
    printed['donors_before'] = len(donor_df)
    donor_df = donor_df.dropna(subset=['age_numeric'])
    printed['donors_after'] = len(donor_df)
    require(len(donor_df) > 0, 'no donors remain after the age filter')
    printed['age_range'] = [f"{float(donor_df['age_numeric'].min()):.0f}", f"{float(donor_df['age_numeric'].max()):.0f}"]
    printed['sex_values'] = [float(v) for v in sorted(donor_df['sex_binary'].unique())]
    printed['tech_values'] = [float(v) for v in sorted(donor_df['tech_binary'].unique())]
    return donor_df.reset_index(drop=True), printed, codebook


def residual_partial(x, y, covariates):
    """run_i2_partial.py 203-237 arithmetic (the executed fallback), plus identification diagnostics."""
    n = len(x)
    if n < 5:
        return np.nan, np.nan, {'status': 'N < 5'}
    x_rank = stats.rankdata(x)          # average ranks for ties (scipy default, as archived)
    y_rank = stats.rankdata(y)
    covar_mat = np.column_stack(covariates + [np.ones(n)])
    coef_x, _, rank, sv = np.linalg.lstsq(covar_mat, x_rank, rcond=None)
    x_resid = x_rank - covar_mat @ coef_x
    coef_y, _, _, _ = np.linalg.lstsq(covar_mat, y_rank, rcond=None)
    y_resid = y_rank - covar_mat @ coef_y
    rho, p = stats.spearmanr(x_resid, y_resid)
    return float(rho), float(p), {
        'design': 'columns [age, sex, technology, intercept]; responses average-ranked; numpy lstsq rcond=None',
        'design_columns': int(covar_mat.shape[1]), 'design_rank': int(rank), 'full_rank': int(rank) == covar_mat.shape[1],
        'singular_values': sv, 'condition_number': float(sv[0] / sv[-1]) if sv[-1] > 0 else float('inf'),
        'tf_residual_sd': float(np.std(x_resid)), 'sasp_residual_sd': float(np.std(y_resid)),
        'tf_residual_constant': bool(np.ptp(x_resid) == 0), 'sasp_residual_constant': bool(np.ptp(y_resid) == 0),
        'tf_residual_distinct': int(len(np.unique(x_resid))), 'sasp_residual_distinct': int(len(np.unique(y_resid)))}


def joint_estimates(donor_df, tech=None):
    """run_i2_partial.py 401-464. The validity mask always uses the historical columns, so a substituted
    technology covariate keeps exactly the historical samples."""
    tech_cov = donor_df['tech_binary'].values if tech is None else np.asarray(tech, dtype=float)
    out = {}
    for tf in TF_LIST:
        tf_vals, sasp = donor_df[f'TF_{tf}'].values, donor_df['SASP12'].values
        age, sex, tech_hist = donor_df['age_numeric'].values, donor_df['sex_binary'].values, donor_df['tech_binary'].values
        mask = ~(np.isnan(tf_vals) | np.isnan(sasp) | np.isnan(age) | (sex < 0) | (tech_hist < 0))
        if mask.sum() < 5:
            out[tf] = {'status': 'skipped: <5 valid donors (script line 417)', 'N': int(mask.sum())}
            continue
        rho_raw, p_raw = stats.spearmanr(tf_vals[mask], sasp[mask])
        partial, p_partial, diag = residual_partial(tf_vals[mask], sasp[mask], [age[mask], sex[mask], tech_cov[mask]])
        out[tf] = {'status': 'estimated', 'N': int(mask.sum()), 'raw_rho': float(rho_raw), 'p_raw': float(p_raw),
                   'partial_rho': partial, 'p_partial': p_partial, 'delta': partial - float(rho_raw),
                   'samples': [str(v) for v in donor_df['donor_id'].values[mask]],
                   'technology_covariate': tech_cov[mask], 'diagnostics': diag}
    return out


# ---------------------------------------------------------------- MuSC producer (musc_execution.txt)

def residualize(x, covs):
    """musc_execution.txt residualize(): sklearn LinearRegression with intercept on unranked values."""
    lr = LinearRegression()
    x = np.array(x).reshape(-1, 1)
    lr.fit(covs, x)
    resid = x.flatten() - lr.predict(covs).flatten()
    return resid, {'rank': int(lr.rank_), 'singular_values_centered': lr.singular_,
                   'residual_sd': float(np.std(resid)), 'residual_constant': bool(np.ptp(resid) == 0),
                   'residual_distinct': int(len(np.unique(resid)))}


def musc_donor_table(obs, cols):
    obs = obs.copy()
    for g in SASP12 + TF_LIST:
        obs[g] = cols[g]
    donor_agg = obs.groupby('sample', observed=False).agg({
        'age': 'first', 'gender': 'first', 'tech': 'first', **{g: 'mean' for g in SASP12 + TF_LIST}}).reset_index()
    donor_agg['SASP12'] = donor_agg[SASP12].mean(axis=1)   # genes averaged by sample first, then across genes
    donor_agg['sex_bin'] = (donor_agg['gender'] == 'Male').astype(int)
    donor_agg['tech_bin'] = (donor_agg['tech'] == 'snRNA').astype(int)
    return donor_agg


def musc_estimates(donor_agg, tech=None):
    out = {}
    for tf in TF_LIST:
        tf_vals, sasp = donor_agg[tf].values, donor_agg['SASP12'].values
        age = donor_agg['age'].values.astype(float)
        sex = donor_agg['sex_bin'].values.astype(float)
        tech_vals = donor_agg['tech_bin'].values.astype(float) if tech is None else np.asarray(tech, dtype=float)
        rho_raw, p_raw = stats.spearmanr(tf_vals, sasp)
        covs = np.column_stack([age, sex, tech_vals])
        tf_res, dx = residualize(tf_vals, covs)
        sas_res, dy = residualize(sasp, covs)
        rho, p = stats.spearmanr(tf_res, sas_res)
        out[tf] = {'status': 'estimated', 'N': len(donor_agg), 'raw_rho': float(rho_raw), 'p_raw': float(p_raw),
                   'partial_rho': float(rho), 'p_partial': float(p), 'delta': float(rho) - float(rho_raw),
                   'samples': [str(v) for v in donor_agg['sample'].values], 'technology_covariate': tech_vals,
                   'diagnostics': {'design': 'covariates [age, sex_bin, technology] + intercept; unranked responses; '
                                             'sklearn LinearRegression', 'design_columns_with_intercept': 4,
                                   'tf_fit': dx, 'sasp_fit': dy}}
    return out


# ---------------------------------------------------------------- gate and sensitivity

def compare_printed(observed, april):
    return {k: {'observed': observed.get(k), 'april': v, 'match': jsonable(observed.get(k)) == jsonable(v)}
            for k, v in april.items()}


def archive_gate(estimates, table, source, keys, n_expected_rows):
    """design.yaml historical_gate for the six keyed rows; discrepancies recorded even on failure."""
    key_cols = list(keys('JUNB'))
    per, ok = {}, []
    unique = len(table) == n_expected_rows and not table.duplicated(subset=key_cols).any()
    for tf in TF_LIST:
        r = estimates.get(tf, {})
        try:
            row = one_row(table, source, **keys(tf))
        except TechnicalFailure as exc:
            per[tf] = {'error': str(exc)}
            ok.append(False)
            continue
        if r.get('status') != 'estimated':
            per[tf] = {'archived_row': row, 'error': f'not estimated: {r.get("status")}'}
            ok.append(False)
            continue
        d_raw, d_par = r['raw_rho'] - float(row['raw_rho']), r['partial_rho'] - float(row['partial_rho'])
        checks = {'N_exact': r['N'] == int(row['N']), 'raw_within_tol': bool(abs(d_raw) <= TOL),
                  'partial_within_tol': bool(abs(d_par) <= TOL)}
        per[tf] = {'archived_row': row, 'reconstructed': {k: r[k] for k in ('N', 'raw_rho', 'partial_rho', 'p_raw',
                                                                             'p_partial')},
                   'raw_minus_archived': d_raw, 'partial_minus_archived': d_par,
                   'p_raw_relative_difference': (r['p_raw'] - float(row['p_raw'])) / float(row['p_raw'])
                   if float(row['p_raw']) else None,
                   'p_partial_relative_difference': (r['p_partial'] - float(row['p_partial'])) / float(row['p_partial'])
                   if float(row['p_partial']) else None,
                   'checks': checks, 'passed': all(checks.values())}
        ok.append(per[tf]['passed'])
    return {'unique_keyed_rows': bool(unique), 'per_factor': per, 'all_factors_pass': bool(unique and all(ok)),
            'p_values_note': 'p-value differences are diagnostics, not gate terms (design.yaml historical_gate).'}


def factor_ranks(values):
    """Competition rank of the six factors by adjusted coefficient, descending; equal values share a rank."""
    arr = np.array([values[tf] for tf in TF_LIST], dtype=float)
    if not np.isfinite(arr).all():
        return 'unavailable: non-finite coefficient'
    return dict(zip(TF_LIST, stats.rankdata(-arr, method='min').astype(int).tolist()))


def sensitivity(hist, refit, fraction_of):
    """Fractional refit beside the full-precision historical coefficients (brief: report all six)."""
    rows, problems = {}, []
    for tf in TF_LIST:
        h, f = hist[tf], refit[tf]
        rho = f.get('partial_rho', np.nan)
        if f.get('status') != 'estimated' or not np.isfinite(rho):
            problems.append(f'{tf}: fractional coefficient undefined')
        diag = f.get('diagnostics', {})
        fits = [diag] if 'full_rank' in diag else [diag.get('tf_fit', {}), diag.get('sasp_fit', {})]
        if not all(d.get('full_rank', d.get('rank') == 3) for d in fits):   # MuSC: rank of 3 centred covariates
            problems.append(f'{tf}: technology-substituted design is rank deficient')
        if any(v for d in fits for k, v in d.items() if k.endswith('residual_constant')):
            problems.append(f'{tf}: constant residuals; Spearman undefined')
        rows[tf] = {'historical_partial_rho': h['partial_rho'], 'fractional_partial_rho': rho,
                    'fractional_minus_historical': rho - h['partial_rho'],
                    'raw_rho_unchanged': h['raw_rho'],
                    'samples_identical': h['samples'] == f.get('samples'), 'diagnostics': diag}
    samples = hist[TF_LIST[0]]['samples']
    code = np.asarray(hist[TF_LIST[0]]['technology_covariate'], dtype=float)
    frac = np.array([fraction_of[s] for s in samples], dtype=float)
    pure = bool(np.isin(frac, (0.0, 1.0)).all())
    affine = bool(np.array_equal(frac, code) or np.array_equal(frac, 1.0 - code))
    diffs = np.array([rows[tf]['fractional_minus_historical'] for tf in TF_LIST], dtype=float)
    hist_rank = factor_ranks({tf: hist[tf]['partial_rho'] for tf in TF_LIST})
    frac_rank = factor_ranks({tf: refit[tf]['partial_rho'] for tf in TF_LIST})
    return {
        'status': 'reported' if not problems else 'reported_with_identification_problems',
        'identification_problems': problems, 'per_factor': rows,
        'ranks_by_adjusted_coefficient': {'historical': hist_rank, 'fractional': frac_rank,
                                          'changed': hist_rank != frac_rank},
        'max_abs_change': float(np.max(np.abs(diffs))) if np.isfinite(diffs).all() else None,
        'coding_identity': {
            'all_contributing_samples_pure': pure, 'fraction_is_affine_relabel_of_historical_code': affine,
            'coefficients_bitwise_equal': bool((diffs == 0).all()),
            'note': ('Identity verified: every contributing sample is pure and the fraction equals the historical '
                     'code or its complement, so with an intercept the two designs span the same column space; '
                     'any non-zero change is floating-point only.') if affine else
                    'Identity not established: the fraction is not an affine relabel of the historical code on '
                    'these samples, so the coefficients are a different adjustment.'},
        'label': 'Exact descriptive change on fixed data; no significance test, population effect, causal '
                 'technology effect or cross-compartment independence is claimed.'}


def contributing_census(samples, code, census_rows, literal_of_code):
    """Compare each contributing sample's first-label indicator with its measured snRNA fraction."""
    by = {r['sample']: r for r in census_rows}
    rows, joined = [], all(s in by for s in samples)
    require(joined, f'historical samples absent from the census: {[s for s in samples if s not in by]}')
    for s, c in zip(samples, code):
        r = by[s]
        indicator = literal_of_code(c)
        rows.append({'sample': s, 'historical_code': c, 'first_label_snRNA_indicator': indicator,
                     'snRNA_fraction': r['snRNA_fraction'], 'n_scRNA': r['n_scRNA'], 'n_snRNA': r['n_snRNA'],
                     'n_total': r['n_total'], 'indicator_differs_from_fraction': r['snRNA_fraction'] != indicator})
    differ = [r['sample'] for r in rows if r['indicator_differs_from_fraction']]
    return {'per_sample': rows, 'n_contributing': len(rows), 'n_indicator_differs_from_fraction': len(differ),
            'samples_indicator_differs': differ}


# ---------------------------------------------------------------- per compartment

def run_compartment(name, spec, design, data, manifest_ok):
    rec = {'compartment': name, 'input': spec['input'], 'estimator': spec['estimator'],
           'registered': {k: spec[k] for k in ('observations', 'variables', 'samples', 'sex')},
           'conclusion_scope': {'census': 'present sha256-pinned file',
                                'historical': 'reproduced fit on the present file, gated against the recorded '
                                              'April output',
                                'archived_values': 'recorded original April run (CSV and stdout excerpts)'}}
    caught = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            rec['source'] = fingerprint(spec['input'])
        except Exception as exc:
            rec['source'] = failure(exc)
        path = (ROOT / spec['input']).resolve()

        try:
            obs, var_names = read_obs_var(path)
            rec['object'] = {'n_obs': len(obs), 'n_vars': len(var_names), 'obs_columns': list(obs.columns),
                             'var_names_unique': bool(var_names.is_unique)}
        except Exception as exc:
            rec['object'] = failure(exc)
            obs = None
        try:
            require(obs is not None, 'H5AD metadata could not be read')
            rec['census'] = census(obs, len(obs), spec['sex'], design['technology_labels'])
        except Exception as exc:
            rec['census'] = {**failure(exc), 'valid': False, 'classification': 'UNINTERPRETABLE'}

        if obs is None:
            rec['historical'] = {'status': 'not_run', 'reason': 'H5AD metadata could not be read'}
        elif not manifest_ok:
            rec['historical'] = {'status': 'not_run', 'reason': 'archived source hash mismatch (source_sha256.txt)'}
        else:
            rec['historical'], fraction_of, hist, donors = historical(name, spec, obs, var_names, path, data, rec)
            gate = rec['historical'].get('gate', {})
            if rec['historical'].get('status') == 'technical_failure':
                rec['sensitivity'] = {'status': 'not_run', 'reason': 'historical reconstruction failed technically'}
            elif not rec['census'].get('valid') or fraction_of is None:
                rec['sensitivity'] = {'status': 'not_run', 'reason': 'census unavailable: no measured fractions'}
            elif not gate.get('passed'):
                rec['historical']['quarantined'] = ('Gate failed: reconstructed values are gate diagnostics only; '
                                                    'no scientific interpretation.')
                rec['sensitivity'] = {'status': 'withheld', 'reason': 'historical gate failed (brief.md: failure '
                                                                      'withholds the fractional refit)'}
            else:
                try:
                    fractions = [fraction_of[s] for s in (donors['donor_id'] if name != 'MuSC' else donors['sample'])
                                 .astype(str)]
                    refit = joint_estimates(donors, fractions) if name != 'MuSC' else musc_estimates(donors, fractions)
                    rec['sensitivity'] = sensitivity(hist, refit, fraction_of)
                except Exception as exc:
                    rec['sensitivity'] = failure(exc)
    rec['warnings'] = sorted({f'{w.category.__name__}: {w.message}' for w in caught})
    c, h, s = rec['census'], rec.get('historical', {}), rec.get('sensitivity', {})
    rec['arm_status'] = {
        'census': 'technical_failure' if c.get('status') == 'technical_failure' else ('valid' if c.get('valid') else 'uninterpretable'),
        'historical': h.get('status') if h.get('status') in ('technical_failure', 'not_run') else
        ('gate_passed' if h.get('gate', {}).get('passed') else 'gate_failed'),
        'sensitivity': s.get('status', 'not_run')}
    failed = [k for k, v in rec['arm_status'].items() if v == 'technical_failure']
    if rec['source'].get('status') == 'technical_failure':
        failed.append('source_fingerprint')
    rec['technical_failures'] = failed
    rec['status'] = 'completed' if not failed else 'partial_failure'
    return rec


def historical(name, spec, obs, var_names, path, data, rec):
    """Reconstruct the producer, gate it, and return what the sensitivity needs."""
    out = {'status': 'running'}
    try:
        genes = SASP12 + TF_LIST
        block, meta = read_columns(path, genes, var_names)
        require(block.shape[0] == len(obs), 'expression rows differ from obs rows')
        out['expression'] = meta
        require(not any(meta['nonfinite_values'].values()), f'non-finite expression values: {meta["nonfinite_values"]}')
        census_rows = rec['census'].get('per_sample')   # None when the census arm failed; gate still runs
        fraction_of = None if census_rows is None else \
            {r['sample']: r['snRNA_fraction'] for r in census_rows if r['n_total']}
        shape = [rec['object']['n_obs'], rec['object']['n_vars']]
        shape_ok = shape == JOINT_APRIL[name]['shape'] == [spec['observations'], spec['variables']]

        if name == 'MuSC':
            cols = {g: np.ascontiguousarray(block[:, j]) for j, g in enumerate(genes)}
            donors = musc_donor_table(obs, cols)
            hist = musc_estimates(donors)
            head = [[str(r['sample']), r['age'], r['sex_bin'], r['tech_bin']]
                    for _, r in donors[['sample', 'age', 'sex_bin', 'tech_bin']].head().iterrows()]
            _, joint_meta, _ = joint_donor_table(obs)        # the joint producer's MuSC metadata path (skipped rows)
            printed = compare_printed({**joint_meta, 'shape': shape}, JOINT_APRIL[name])
            finite = bool(np.isfinite(donors[['age', 'SASP12', *TF_LIST]].to_numpy(dtype=float)).all()
                          and donors['gender'].notna().all() and donors['tech'].notna().all())
            table = read_table(data[MUSC_CSV])
            archive = archive_gate(hist, table, MUSC_CSV, lambda tf: {'TF': tf}, 6)
            checks = {
                'dimensions_match_april_and_design': shape_ok,
                'n_donors_match_april': len(donors) == MUSC_APRIL['n_donors'] == spec['samples'],
                'printed_head_rows_match': jsonable(head) == MUSC_APRIL['head'],
                'joint_producer_observables_match': all(v['match'] for v in printed.values()),
                'finite_inputs_no_unused_levels': finite,
                'archived_rows': archive['all_factors_pass']}
            literal = lambda c: float(c)                   # tech_bin is already the literal snRNA indicator
            per_sample = donors[['sample', 'age', 'gender', 'tech', 'sex_bin', 'tech_bin', 'SASP12', *SASP12, *TF_LIST]]
            out.update(codebook={'sex': "gender == 'Male' -> 1, else 0", 'technology': "tech == 'snRNA' -> 1, else 0",
                                 'aggregation': "groupby('sample').first for age/gender/tech; gene means by sample, "
                                                'then the SASP12 mean across the 12 gene means'},
                       musc_printed_head={'observed': head, 'april': MUSC_APRIL['head']},
                       joint_producer_on_musc={'printed': printed,
                                               'sex_column_detected': joint_meta['columns'].get('sex_col'),
                                               'note': 'The April joint run skipped every MuSC factor because no '
                                                       'sex column was detected (all sex codes -1).'})
            samples, code = hist[TF_LIST[0]]['samples'], list(donors['tech_bin'].astype(float))
        else:
            # April selected columns from a loaded dense ndarray (column-major view)
            # or converted a selected CSR matrix to a row-major dense array.
            panel = block[:, :len(SASP12)]
            panel = np.asfortranarray(panel) if rec['source']['X']['encoding'] == 'array' else np.ascontiguousarray(panel)
            score = panel.mean(axis=1)
            tfs = {tf: np.ascontiguousarray(block[:, len(SASP12) + i]) for i, tf in enumerate(TF_LIST)}
            donors, joint_meta, codebook = joint_donor_table(obs, score, tfs)
            hist = joint_estimates(donors)
            printed = compare_printed({**joint_meta, 'shape': shape}, JOINT_APRIL[name])
            table = read_table(data[JOINT_CSV])
            archive = archive_gate(hist, table, JOINT_CSV, lambda tf: {'TF': tf, 'compartment': name}, 12)
            used = hist[TF_LIST[0]].get('samples', [])
            checks = {
                'dimensions_match_april_and_design': shape_ok,
                'printed_observables_match': all(v['match'] for v in printed.values()),
                'n_donors_match_design': len(donors) == spec['samples'],
                'archived_rows': archive['all_factors_pass']}
            tech_codes = codebook['tech']
            literal = lambda c: 1.0 if tech_codes.get(str(int(c))) == 'snRNA' else 0.0
            per_sample = donors
            out.update(codebook={**codebook, 'note': 'Joint estimator uses category codes in category order '
                                                     '(run_i2_partial.py 311-313).'},
                       printed_observables=printed, score_dtype=str(score.dtype),
                       pingouin='not called: the April log shows the pingouin branch raised KeyError p-val for '
                                'every factor, so the residualization fallback produced the archived values')
            samples = used
            code = [float(v) for v in hist[TF_LIST[0]].get('technology_covariate', [])]
        out['per_sample'] = per_sample.to_dict(orient='records')
        out['estimates'] = hist
        out['archive_comparison'] = archive
        out['contributing_samples'] = 'unavailable: census failed' if census_rows is None else \
            contributing_census(samples, code, census_rows, literal)
        conflicts = {k: [s for s in samples if s in rec['census'].get('metadata', {}).get(k, [])]
                     for k in ('samples_with_age_conflict', 'samples_with_sex_conflict')}
        out['metadata_conflicts_in_contributing_samples'] = {
            **conflicts, 'handling': 'Historical first-row covariate retained for reconstruction; interpretation '
                                     'is qualified for these samples (brief.md).'}
        out['gate'] = {'checks': checks, 'passed': bool(all(checks.values())),
                       'rule': design_rule()}
        out['status'] = 'completed'
        return out, fraction_of, hist, donors
    except Exception as exc:
        out.update(failure(exc))
        return out, None, None, None


def design_rule():
    return ('unique keyed rows, expected dimensions and samples (design.yaml and April stdout), N exact and both '
            f'coefficients within {TOL} of the archived four-decimal values for every factor in the compartment')


# ---------------------------------------------------------------- main

def versions():
    names = ['anndata', 'h5py', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'PyYAML']
    return {n: metadata.version(n) for n in names}


def universal(records):
    valid = {n: r['census'] for n, r in records.items() if r['census'].get('valid')}
    refuted = [n for n, c in valid.items() if c['classification'] == 'H082A_REFUTED']
    if refuted:
        return {'classification': 'UNIVERSAL_PURITY_REFUTED', 'files_refuting': refuted,
                'statement': 'At least one valid present-file census contains a sample with both technology labels.'}
    if len(valid) == len(RECORDS):
        return {'classification': 'PURITY_SUPPORTED_IN_ALL_FILES', 'files_refuting': []}
    return {'classification': 'INCOMPLETE', 'files_refuting': [],
            'statement': f'Only {sorted(valid)} produced a valid census; no counterexample among them.'}


def main():
    started, clock = utc(), time.perf_counter()
    if Path(__file__).resolve() != BATCH / 'run.py':
        raise RuntimeError(f'REFUSED: script is {Path(__file__).resolve()}, expected {BATCH / "run.py"}')
    on_nas(ROOT / 'data')
    out = on_nas(BATCH / 'run')
    if not out.is_dir():
        raise RuntimeError(f'REFUSED: {out} is not a directory')
    design_bytes, brief_bytes = (BATCH / 'design.yaml').read_bytes(), (BATCH / 'brief.md').read_bytes()
    require(sha256_bytes(design_bytes) == DESIGN_SHA256, 'design.yaml differs from the registered design')
    require(sha256_bytes(brief_bytes) == BRIEF_SHA256, 'brief.md differs from the registered brief')
    design = yaml.safe_load(design_bytes)
    require(design['experiment_ids'] == list(RECORDS.values()), 'registered experiment ids differ')
    require(design['factors'] == TF_LIST and design['sasp_genes'] == SASP12, 'design gene lists differ from the producers')
    require(design['technology_labels'] == ['scRNA', 'snRNA'] and design['expression'] == 'X', 'design labels/matrix differ')
    require(sorted(design['files']) == sorted(RECORDS), 'design files differ from the three compartments')
    receipts, data, bad = verify_manifest()

    records = {}
    for name, exp in RECORDS.items():
        try:
            records[name] = run_compartment(name, design['files'][name], design, data, not bad)
        except Exception as exc:  # isolated: the other files still publish
            records[name] = {'compartment': name, 'census': {'valid': False}, **failure(exc)}
        checkpoint = {'status': 'incomplete', **{RECORDS[n]: r for n, r in records.items()}}
        atomic_write(out / 'results.json', json.dumps(jsonable(checkpoint), allow_nan=False).encode())

    statuses = [r.get('status') for r in records.values()]
    status = 'completed' if all(s == 'completed' for s in statuses) else 'partial_failure'
    report = {
        'iteration': design['iteration'], 'batch': design['batch'], 'hypothesis': design['hypothesis'],
        'status': status, 'seeds': [], 'runs': 1, 'archived_sources': receipts, 'archived_source_mismatches': bad,
        **{RECORDS[n]: r for n, r in records.items()},
        'H082A_universal': universal(records),
        'interpretation_limits': [
            'Census counts are exact enumerations of the present files; significance is not applicable.',
            'A failed coefficient gate never invalidates a valid census of the present file (brief.md).',
            'April input bytes are unverified: matching dimensions, samples and coefficients establish numerical '
            'compatibility, not byte identity.',
            'Sample labels are not verified people; compartments overlap and are never added as independent N.',
            'Fractional refits are same-data descriptive changes; archived and reproduced p-values are nominal.',
            'Matching coefficients do not establish control of unmeasured handling, tissue site or state composition.'],
        'provenance': {'registration_commit': REGISTRATION, 'script_sha256': sha256_file(Path(__file__)),
                       'design_sha256': DESIGN_SHA256, 'brief_sha256': BRIEF_SHA256,
                       'manifest_sha256': MANIFEST_SHA256, 'results_path': str(out / 'results.json'),
                       'archived_code_executed': False, 'pingouin_called': False},
        'environment': {'python': platform.python_version(), 'executable': sys.executable,
                        'platform': platform.platform(), 'packages': versions(), 'gpu': 'not used',
                        'network': 'not used', 'command': [sys.executable, *sys.argv], 'cwd': os.getcwd(),
                        'started_utc': started, 'finished_utc': utc(),
                        'elapsed_seconds': time.perf_counter() - clock},
    }
    payload = (json.dumps(jsonable(report), indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    digest = atomic_write(out / 'results.json', payload)
    print(json.dumps({'status': status, 'results': str(out / 'results.json'), 'sha256': digest,
                      'H082A_universal': report['H082A_universal']['classification'],
                      **{RECORDS[n]: r.get('arm_status', r.get('status')) for n, r in records.items()}}))
    return 0 if status == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
