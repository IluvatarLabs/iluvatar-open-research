#!/usr/bin/env python3
"""batch_083: older vascular reconstruction and the per-gene Table S1.

Implements experiments/batch_083/brief.md and design.yaml as registered.

exp_083_older_vascular data/Vascular_scsn_RNA.h5ad
  reconstruction experiments/batch_036/run_t1.py lines 18 and 28-123: rows annotated CapEC/VenEC/ArtEC, sample
                  labels starting OM or P in order of first appearance, at least 10 rows per label, per-gene means of
                  the stored X as np.mean of an (n, 1) array (lines 65-69), SASP = running Python-float sum over the
                  present panel genes in panel order, divided by their number when >= 3 (lines 94-108), scipy
                  Spearman across labels (line 123). The archived script is never imported or executed.
  archive gate label set equal to the t1_results.json 'old' donors and |rho - archived| <= 1e-10.
  census scRNA/snRNA rows per older label, computed whether or not the gate passes (present-file scope).
  H083A gate passed: >= 1 contributing scRNA row refutes all-nuclear purity; zero, with every contributing
                  row labelled scRNA or snRNA, supports it on these files; anything else is UNINTERPRETABLE.
  strict gate passed only: tech == snRNA before the same 10-row threshold; Spearman on the original labels,
                  on the strict labels with all rows, and on the strict labels with nuclear rows only.
exp_083_per_gene 36 slots (12 transcripts x 3 cohorts): Spearman of JUNB with each transcript over observations
                  (descriptive) and over unweighted float64 sample means, with an approximate Fisher-z interval for
                  the sample-level rho. Every slot carries a number or an explicit reason.
"""

import os

THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
os.environ.update({v: '2' for v in THREAD_VARS})                    # design.yaml compute.cpu: 2, before numpy
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib import metadata  # noqa: E402
from pathlib import Path  # noqa: E402

import anndata as ad  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'experiments' / 'batch_083'
NAS = '<DATA_ROOT>'
REGISTRATION = '3332d6791467bf333e42c3f07bb0f16fa66a2a9b'
BRIEF_SHA256 = 'b1e33d8f6aa33d5e948afeb98d749fd4bffbc014e51f3c1fe3670c70660124fb'
DESIGN_SHA256 = 'e68d514d040f324a6710558615eb39597815c027f53596a6384b08dbf16d2a8d'
MANIFEST_SHA256 = '6d667b0673fc9df87f63bdd4a974727f722ed6e3f53dec1ddfdfb82e23a1c096'
OLDER, PER_GENE = 'exp_083_older_vascular', 'exp_083_per_gene'
ARCHIVE_SCRIPT = 'experiments/batch_036/run_t1.py'
ANNOTATION, SAMPLE, TECH = 'Annotation', 'sample', 'tech'       # run_t1.py lines 28, 36, 49
TECH_LABELS = ('scRNA', 'snRNA')        # stored obs.tech categories (pinned header; batch_082 technology_labels)
MIN_N = 5                               # brief.md: estimates and intervals need N >= 5 (design s1.min_labels)
Z95 = 1.96                              # brief.md interval rule
BLOCK_ROWS = 4096                       # bounded CSR row slices; no published standard, memory bound only
INTERVAL = ('approximate: tanh(atanh(rho) +/- 1.96/sqrt(N - 3)) over sample means, i.e. the Pearson Fisher-z '
            'standard error applied to Spearman rho, for finite rho with N >= 5 and |rho| < 1 (registered '
            'approximation, brief.md); no exact Spearman interval is claimed')
# Cohort files, citations and stored obs fields (field names read from the pinned H5AD headers).
COHORTS = {
    'lai': {'file': 'data/Vascular_scsn_RNA.h5ad', 'literature': 'lit_doi_10.1038_s41586-024-07348-6',
            'label': 'Lai 2024 endothelium (CapEC, VenEC, ArtEC; all ages)', 'level2': 'Annotation',
            'modality': 'tech', 'chemistry': None,
            'modality_note': 'stored scRNA / snRNA labels; the brief treats snRNA rows as nuclear observations'},
    'kedlian_endothelial': {
        'file': 'data/NA_Endothelium_SMC.h5ad', 'literature': 'lit_doi_10.1038_s43587-024-00613-3',
        'label': 'Kedlian 2024 endothelium (cell_type contains "endothelial")', 'level2': 'annotation_level2',
        'modality': 'suspension_type', 'chemistry': 'assay',
        'modality_note': 'CELLxGENE schema field suspension_type (cell / nucleus)'},
    'kedlian_fibroblast': {
        'file': 'data/SKM_fibroblasts_Schwann_human_2023-06-22.h5ad',
        'literature': 'lit_doi_10.1038_s43587-024-00613-3',
        'label': 'Kedlian 2024 fibroblasts (annotation_level1 = FB)', 'level2': 'annotation_level2',
        'modality': 'batch', 'chemistry': '10X_version',
        'modality_note': ('no suspension_type field; batch is the only stored field whose values name cells or '
                          'nuclei and no repository source defines it, so its values are reported as stored, not '
                          'as a verified physical modality')},
}
CHEMISTRY_NOTE = 'library chemistry label; it does not identify cells versus nuclei (brief.md)'


class TechnicalFailure(Exception):
    """Input, identity or numerical failure: recorded visibly, never converted to a result."""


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
    """Resolve path; refuse unless its effective mount is the live CIFS NAS (batch_082 run.py 126-134)."""
    real = path.resolve(strict=True)
    mounts = [line.split()[1:3] for line in Path('/proc/self/mounts').read_text().splitlines()]
    # Longest containing mount point; for one point the last entry is live (autofs, then cifs).
    point, fstype = sorted((m for m in mounts if real.is_relative_to(m[0])), key=lambda m: len(m[0]))[-1]
    if point != NAS or fstype not in ('cifs', 'smb3'):
        raise RuntimeError(f'REFUSED: {real} is on {point} ({fstype}), not the CIFS mount {NAS}')
    return real


def jsonable(x):
    """Strict JSON: numpy values to Python, non-finite floats to null, tuples to lists."""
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


def dumps(obj):
    return (json.dumps(jsonable(obj), indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()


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


def as_labels(values):
    s = pd.Series(values).astype(object)
    return s.where(s.notna(), '<missing>').astype(str)


def tally(values):
    return {k: int(v) for k, v in sorted(as_labels(values).value_counts().items())}


def tally_by(groups, values):
    frame = pd.DataFrame({'g': as_labels(groups).to_numpy(), 'v': as_labels(values).to_numpy()})
    return {g: tally(sub['v']) for g, sub in frame.groupby('g', sort=True)}


def unassessable(reasons):
    return {'status': 'unassessable', 'rho': None, 'reasons': list(reasons)}


def spearman(x, y, names, interval):
    """Spearman rho with field-specific degeneracy; the approximate interval only where the registered rule applies."""
    x, y = np.asarray(x), np.asarray(y)
    n, fields, reasons = int(len(x)), {}, []
    for name, v in zip(names, (x, y)):
        finite = np.isfinite(v)
        fields[name] = {'n_nonfinite': int((~finite).sum()), 'n_distinct': int(np.unique(v[finite]).size)}
        if fields[name]['n_nonfinite']:
            reasons.append(f'{name}: {fields[name]["n_nonfinite"]} non-finite values')
        elif fields[name]['n_distinct'] < 2:
            reasons.append(f'{name}: constant vector')
    if n < MIN_N:
        reasons.insert(0, f'N = {n} < {MIN_N}')
    out = {'N': n, 'field_degeneracy': fields}
    if not reasons:
        rho = float(stats.spearmanr(x, y).statistic)
        if not np.isfinite(rho):
            reasons.append('Spearman rho is not finite')
    if reasons:
        return {**out, **unassessable(reasons)}
    out.update(status='estimated', rho=rho)
    if not interval:
        out['interval'] = 'none: descriptive observation-level estimate (no interval or p-value)'
    elif abs(rho) < 1:
        z, half = np.arctanh(rho), Z95 / np.sqrt(n - 3)
        out.update(ci95=[float(np.tanh(z - half)), float(np.tanh(z + half))], interval=INTERVAL)
    else:
        out.update(ci95=None, interval='none: |rho| = 1 is an exact endpoint; the registered rule gives no interval')
    return out


def ties(labels, values):
    groups = {}
    for label, v in zip(labels, values):
        groups.setdefault(float(v), []).append(label)
    return [g for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------- inputs

def receipt_ok(receipts, rel):
    r = receipts.get(rel)
    return bool(r and r['match'] and r['unchanged_during_hash'])


def verify_manifest():
    """Hash every inputs.sha256 entry; a mismatch fails every computation that depends on that entry."""
    manifest = (BATCH / 'inputs.sha256').read_bytes()
    require(sha256_bytes(manifest) == MANIFEST_SHA256, 'inputs.sha256 differs from the registered manifest')
    receipts = {}
    for line in manifest.decode().splitlines():
        if not line.strip():
            continue
        expected, rel = line.split(maxsplit=1)
        real = on_nas(ROOT / rel) if rel.startswith('data/') else (ROOT / rel).resolve(strict=True)
        before = real.stat()
        digest = sha256_file(real)
        after = real.stat()
        receipts[rel] = {'resolved': str(real), 'bytes': before.st_size, 'sha256': digest, 'expected_sha256': expected,
                         'match': digest == expected,
                         'unchanged_during_hash': (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)}
    return receipts


def read_subset(rel, obs_cols, genes):
    """Fixed obs columns and the X columns of `genes` in the stored dtype (CSR row slices); nothing else is read."""
    path = on_nas(ROOT / rel)
    with h5py.File(path, 'r') as h:
        x = h['X']
        require(x.attrs.get('encoding-type') == 'csr_matrix', f'{rel}: X is not a CSR matrix')
        n_obs, n_vars = (int(v) for v in x.attrs['shape'])
        obs = {}
        for c in obs_cols:
            obs[c] = pd.Series(ad.io.read_elem(h['obs'][c]))
            require(len(obs[c]) == n_obs, f'{rel}: obs.{c} has {len(obs[c])} rows, X has {n_obs}')
        var = h['var']
        index = pd.Series(ad.io.read_elem(var[var.attrs['_index']])).astype(str)
        require(len(index) == n_vars, f'{rel}: var index has {len(index)} entries, X has {n_vars} columns')
        ensembl = index.str.fullmatch(r'ENSG\d{11}(\.\d+)?')
        if ensembl.all():                    # brief.md: SYMBOL when the indexed features are Ensembl
            require('SYMBOL' in var, f'{rel}: Ensembl var index without a SYMBOL column')
            names, rule = pd.Series(ad.io.read_elem(var['SYMBOL'])).astype(object), 'var.SYMBOL (var index is Ensembl)'
        else:
            names, rule = index, f'var index as gene symbols ({int(ensembl.sum())} of {n_vars} entries Ensembl-form)'
        mapping = {}
        for g in genes:
            hits = np.flatnonzero((names == g).to_numpy(dtype=bool))
            mapping[g] = {'status': 'mapped' if len(hits) == 1 else ('missing' if len(hits) == 0 else 'nonunique'),
                          'var_positions': hits.tolist(), 'var_index': index.iloc[hits].tolist()}
        mapped = [g for g in genes if mapping[g]['status'] == 'mapped']
        cols = np.array([mapping[g]['var_positions'][0] for g in mapped], dtype=np.int64)
        ds = ad.io.sparse_dataset(x)
        block = np.empty((n_obs, len(mapped)), dtype=ds.dtype)
        for r0 in range(0, n_obs, BLOCK_ROWS):
            r1 = min(n_obs, r0 + BLOCK_ROWS)
            block[r0:r1] = ds[r0:r1][:, cols].toarray()
        obs_columns = [str(c) for c in h['obs'].attrs['column-order']]
    expr = {g: np.ascontiguousarray(block[:, j]) for j, g in enumerate(mapped)}
    meta = {'file': rel, 'resolved': str(path), 'n_obs': n_obs, 'n_vars': n_vars, 'obs_columns_in_file': obs_columns,
            'obs_columns_read': obs_cols, 'X': {'encoding': 'csr_matrix', 'stored_dtype': str(block.dtype)},
            'read': f'X only (no raw, layers or normalization); anndata.io.sparse_dataset CSR row slices of {BLOCK_ROWS}',
            'feature_rule': rule, 'genes': mapping,
            'nonfinite_values': {g: int((~np.isfinite(v)).sum()) for g, v in expr.items()}}
    return obs, expr, meta


# ---------------------------------------------------------------- exp_083_older_vascular

def label_table(labels, rows, expr, present, panel):
    """run_t1.py 54-77 and 94-108 for the given labels and row sets, in label order."""
    table = []
    for d in labels:
        idx = rows[d]
        means = {g: np.mean(np.ascontiguousarray(expr[g][idx]).reshape(-1, 1)) for g in ['JUNB', *present]}
        sasp_expr, n_genes = 0.0, 0
        for gene in panel:                   # lines 98-105: Python-float start, panel order, stored-dtype means
            if gene in means:
                sasp_expr += means[gene]
                n_genes += 1
        if n_genes >= 3:
            sasp_expr /= n_genes
        table.append({'label': d, 'n_rows': int(len(idx)), 'JUNB': means['JUNB'], 'SASP': sasp_expr,
                      'gene_means': {g: means[g] for g in present}})
    return table


def correlate(table):
    labels = [r['label'] for r in table]
    junb, sasp = np.array([r['JUNB'] for r in table]), np.array([r['SASP'] for r in table])
    out = spearman(junb, sasp, ('JUNB', 'SASP'), interval=True)
    out.update(labels=labels, tied_labels={'JUNB': ties(labels, junb), 'SASP': ties(labels, sasp)},
               value_dtypes={'JUNB': str(junb.dtype), 'SASP': str(sasp.dtype)}, per_label=table)
    return out


def older_arm(design, receipts, loaded):
    spec = design['older']
    panel, minimum = spec['panel'], spec['minimum_observations']
    rec = {'hypothesis': design['hypothesis'], 'input': spec['file'], 'archive': spec['archive'],
           'producer': f'{ARCHIVE_SCRIPT}, reimplemented (never imported or executed)'}
    try:
        bad = [r for r in (spec['file'], ARCHIVE_SCRIPT, spec['archive']) if not receipt_ok(receipts, r)]
        require(not bad, f'sha256 differs from inputs.sha256 (or changed while hashed) for {bad}')
        data = loaded[spec['file']]
        if isinstance(data, dict):
            raise TechnicalFailure(f'{spec["file"]} was not read: {data["error"]}')
        obs, expr, meta = data
        status = {g: meta['genes'][g]['status'] for g in ['JUNB', *panel]}
        present = [g for g in panel if status[g] == 'mapped']
        problems = [f'{g}: {s} in {meta["feature_rule"]}' for g, s in status.items()
                    if s == 'nonunique' or (g == 'JUNB' and s != 'mapped')]
        rec['panel'] = {'source': 'run_t1.py line 18 literal list', 'genes': panel, 'present': present,
                        'absent': [g for g in panel if status[g] == 'missing'],
                        'nonunique': [g for g in panel if status[g] == 'nonunique'],
                        'feature_rule': meta['feature_rule'], 'mapping': {g: meta['genes'][g] for g in ['JUNB', *panel]}}

        vrows = np.flatnonzero(obs[ANNOTATION].isin(spec['annotations']).to_numpy(dtype=bool))
        sample = obs[SAMPLE].iloc[vrows]
        n_missing = int(sample.isna().sum())
        if n_missing:
            problems.append(f'{n_missing} rows annotated {spec["annotations"]} have no sample label')
        labels = [str(v) for v in sample.unique() if not pd.isna(v)]                   # line 36: first appearance
        old = [d for d in labels if d.startswith(tuple(spec['sample_prefixes']))]   # line 41
        svals, tvals = sample.astype(object).to_numpy(), obs[TECH].iloc[vrows].astype(object).to_numpy()
        rows = {d: vrows[svals == d] for d in old}
        techs = {d: tvals[svals == d] for d in old}
        eligible = [d for d in old if len(rows[d]) >= minimum]                        # lines 62-63
        rec['group_identity'] = {
            'field': SAMPLE, 'unit': 'recorded sample identifier within this file; not verified as one independent '
                                    'person (brief.md UNIT OF ANALYSIS)',
            'annotation_field': ANNOTATION, 'annotations': spec['annotations'],
            'annotation_counts_all_rows': tally(obs[ANNOTATION]), 'n_file_observations': meta['n_obs'],
            'n_selected_rows': int(len(vrows)), 'n_selected_rows_without_sample': n_missing,
            'labels_in_appearance_order': labels, 'older_labels': old, 'minimum_observations': minimum,
            'eligible_labels': eligible,
            'ineligible_older_labels': {d: int(len(rows[d])) for d in old if d not in eligible}}

        census = []
        for d in old:
            t = techs[d]
            n_sc, n_sn = int((t == 'scRNA').sum()), int((t == 'snRNA').sum())
            census.append({'label': d, 'eligible': d in eligible, 'n_total': int(len(t)), 'n_scRNA': n_sc,
                           'n_snRNA': n_sn, 'n_other_or_missing_tech': int(len(t)) - n_sc - n_sn})
        contributing = [r for r in census if r['eligible']]
        totals = {k: sum(r[k] for r in contributing) for k in ('n_total', 'n_scRNA', 'n_snRNA', 'n_other_or_missing_tech')}
        observed = sorted({str(v) for d in eligible for v in techs[d] if not pd.isna(v)})
        tech_complete = set(observed) <= set(TECH_LABELS) and totals['n_other_or_missing_tech'] == 0
        rec['census'] = {
            'scope': 'present sha256-pinned file; valid whether or not the archive gate passes',
            'technology_field': TECH, 'technology_labels_in_contributing_rows': observed,
            'technology_assignment_complete': tech_complete, 'per_label': census, 'contributing_totals': totals,
            'labels_with_scRNA_rows': [r['label'] for r in contributing if r['n_scRNA']],
            'selected_rows_by_technology': tally(tvals)}

        if status['JUNB'] == 'mapped':
            original = correlate(label_table(eligible, rows, expr, present, panel))
        else:
            original = {**unassessable(['JUNB is not uniquely mapped']), 'labels': eligible}
        rec['correlations'] = {'original': original}
        rec['reconstruction'] = {
            'correlation': 'correlations.original (all rows, all eligible labels)',
            'means': f'np.mean of the stored {meta["X"]["stored_dtype"]} (n, 1) column per label and gene',
            'sasp': 'Python-float running sum in panel order, divided by the count of present genes when >= 3; '
                    'the result type follows NumPy promotion in this environment (value_dtypes); '
                    't1_results.json records no environment for the archived run',
            'unused_from_producer': 'CDKN1A means, young/all cohorts, p-values and F088 comparison (not registered)'}

        archived = json.loads((ROOT / spec['archive']).read_bytes())['old']
        rho, tol = original.get('rho'), spec['max_abs_rho_discrepancy']
        diff = None if rho is None else rho - archived['rho']
        checks = {'observation_metadata_and_gene_identity_valid': not problems,
                  'label_set_equal_to_archive': len(eligible) == len(set(archived['donors'])) and
                  set(eligible) == set(archived['donors']),
                  'n_equal_to_archive': len(eligible) == archived['n_donors'],
                  'rho_within_tolerance': diff is not None and abs(diff) <= tol}
        gate = {'archived': {k: archived[k] for k in ('n_donors', 'rho', 'donors')},
                'reconstructed': {'n_labels': len(eligible), 'rho': rho, 'labels': eligible},
                'rho_minus_archived': diff, 'tolerance': tol, 'label_order_equal': eligible == archived['donors'],
                'labels_missing_from_reconstruction': sorted(set(archived['donors']) - set(eligible)),
                'labels_added_in_reconstruction': sorted(set(eligible) - set(archived['donors'])),
                'checks': checks, 'passed': all(checks.values()),
                'scope': 'numerical agreement with the archived output; byte identity of the archived input is '
                         'UNVERIFIED (brief.md WHY NOT); archive stores no per-label ranks'}
        rec['archive_gate'] = gate

        if not gate['passed']:
            cls = 'UNINTERPRETABLE'
            why = ('Archive gate failed: the archive-linked purity claim and the strict interpretation are withheld; '
                   'present-file counts are reported under census.')
        elif not tech_complete:
            cls = 'UNINTERPRETABLE'
            why = (f'Technology assignment incomplete or unresolved among contributing rows: labels {observed}, '
                   f'{totals["n_other_or_missing_tech"]} rows without scRNA/snRNA.')
        elif totals['n_scRNA'] >= 1:
            cls = 'H083A_REFUTED'
            why = (f'{totals["n_scRNA"]} of {totals["n_total"]} contributing rows are scRNA, in '
                   f'{len(rec["census"]["labels_with_scRNA_rows"])} of {len(eligible)} labels.')
        else:
            cls = 'H083A_SUPPORTED'
            why = f'All {totals["n_total"]} contributing rows are snRNA in these files.'
        rec['H083A'] = {'classification': cls, 'statement': why, 'minimum_relevant_count': 1,
                        'scope': 'present sha256-pinned file, reconstructed against the archived output'}

        if gate['passed'] and tech_complete:
            nuclear = {d: rows[d][techs[d] == spec['strict_modality']] for d in old}
            retained = [d for d in old if len(nuclear[d]) >= minimum]
            rec['strict'] = {
                'status': 'reported', 'filter': f'{TECH} == {spec["strict_modality"]} before the >= {minimum} row threshold',
                'retained_labels': retained, 'n_retained': len(retained),
                'n_nuclear_rows_by_label': {d: int(len(nuclear[d])) for d in old},
                'excluded_eligible_labels': [{'label': d, 'n_snRNA': int(len(nuclear[d])), 'n_total': int(len(rows[d]))}
                                             for d in eligible if d not in retained]}
            rec['strict']['n_excluded'] = len(rec['strict']['excluded_eligible_labels'])
            if status['JUNB'] == 'mapped':
                rec['correlations']['all_rows_on_strict_labels'] = correlate(label_table(retained, rows, expr, present, panel))
                rec['correlations']['nuclear_rows_on_strict_labels'] = correlate(
                    label_table(retained, nuclear, expr, present, panel))
            r = {k: v.get('rho') for k, v in rec['correlations'].items()}
            delta = (lambda a, b: None if r.get(a) is None or r.get(b) is None else r[a] - r[b])
            rec['strict']['descriptive_differences'] = {
                'strict_labels_all_rows_minus_original': delta('all_rows_on_strict_labels', 'original'),
                'nuclear_rows_minus_all_rows_on_strict_labels': delta('nuclear_rows_on_strict_labels',
                                                                      'all_rows_on_strict_labels'),
                'note': 'descriptive; membership and within-label expression changes do not identify causal '
                        'contributions; no inferential test (brief.md MEASUREMENT)'}
        else:
            rec['strict'] = {'status': 'withheld', 'reason': 'archive reconstruction or complete technology assignment failed'}
        rec['violations'] = problems + [f'archive gate check failed: {k}' for k, v in checks.items() if not v] + (
            [] if tech_complete else ['technology assignment incomplete or unresolved among contributing rows'])
        rec['status'] = 'completed'
    except Exception as exc:
        rec.update(failure(exc))
    return rec


# ---------------------------------------------------------------- exp_083_per_gene

def s1_cohort(cid, spec, panel, receipts, loaded):
    info = COHORTS[cid]
    require(receipt_ok(receipts, info['file']), f'{info["file"]}: sha256 differs from inputs.sha256')
    data = loaded[info['file']]
    if isinstance(data, dict):
        raise TechnicalFailure(f'{info["file"]} was not read: {data["error"]}')
    obs, expr, meta = data
    ann = obs[spec['annotation']]
    if 'include' in spec:
        keep = ann.isin(spec['include'])
    elif 'contains_case_insensitive' in spec:
        keep = ann.astype('string').str.contains(spec['contains_case_insensitive'], case=False, regex=False, na=False)
    else:
        keep = ann.astype(object) == spec['equals']
    idx = np.flatnonzero(keep.to_numpy(dtype=bool))
    group = obs[spec['group']].iloc[idx].astype(object)
    codes, labels = pd.factorize(group, sort=True)
    labels, valid = [str(v) for v in labels], codes >= 0
    counts = np.bincount(codes[valid], minlength=len(labels))
    gfield = obs[spec['group']]
    empty = ([str(c) for c in gfield.cat.categories if str(c) not in set(labels)]
             if isinstance(gfield.dtype, pd.CategoricalDtype) else [])
    genes = ['JUNB', *panel]
    means = {}
    if valid.all():
        for g in genes:
            if meta['genes'][g]['status'] == 'mapped':
                means[g] = np.bincount(codes, weights=expr[g][idx].astype(np.float64), minlength=len(labels)) / counts
    rec = {
        'description': info['label'], 'literature': info['literature'],
        'provenance': {'sha256': receipts[info['file']]['sha256'], **{k: meta[k] for k in (
            'file', 'resolved', 'n_obs', 'n_vars', 'X', 'read', 'feature_rule', 'obs_columns_in_file')}},
        'inclusion_mask': {'field': spec['annotation'],
                           'rule': {k: v for k, v in spec.items() if k not in ('group', 'annotation')},
                           'n_file_observations': meta['n_obs'], 'n_retained': int(len(idx)),
                           'field_counts_all_rows': tally(ann),
                           'retained_level2_counts': {'field': info['level2'], 'counts': tally(obs[info['level2']].iloc[idx])}},
        'group_field': spec['group'], 'n_samples': len(labels), 'n_retained_without_group_label': int((~valid).sum()),
        'eligible_observations_by_sample': dict(zip(labels, counts.tolist())), 'empty_group_levels': empty,
        'modality': {'field': info['modality'], 'note': info['modality_note'],
                     'counts_by_sample': tally_by(group, obs[info['modality']].iloc[idx]),
                     'totals': tally(obs[info['modality']].iloc[idx])},
        'chemistry': ({'field': info['chemistry'], 'note': CHEMISTRY_NOTE,
                       'counts_by_sample': tally_by(group, obs[info['chemistry']].iloc[idx])}
                      if info['chemistry'] else {'field': None, 'note': 'no chemistry field among the stored obs columns'}),
        'genes': {g: meta['genes'][g] for g in genes},
        'nonfinite_values': {g: meta['nonfinite_values'][g] for g in genes if g in meta['nonfinite_values']},
        'sample_means': {g: dict(zip(labels, v.tolist())) for g, v in means.items()},
        'shared_donors_note': ('the two Kedlian compartments share donors; they are not additional replication'
                               if cid.startswith('kedlian') else None)}
    rec['violations'] = ([f'{g}: nonunique mapping' for g in genes if meta['genes'][g]['status'] == 'nonunique'] +
                         [f'{int((~valid).sum())} retained rows lack a {spec["group"]} label'] * int(not valid.all()) +
                         [f'{g}: {n} non-finite stored values' for g, n in rec['nonfinite_values'].items() if n])
    slots = []
    for gene in panel:
        slot = {'key': f'{cid}|{gene}', 'cohort': cid, 'gene': gene, 'group_field': spec['group'],
                'n_observations': int(len(idx)), 'n_samples': len(labels)}
        unmapped = [f'{g}: {meta["genes"][g]["status"]} in {meta["feature_rule"]}' for g in ('JUNB', gene)
                    if meta['genes'][g]['status'] != 'mapped']
        if unmapped:
            slot['observation_level'] = slot['sample_level'] = unassessable(unmapped)
        else:
            slot['observation_level'] = spearman(expr['JUNB'][idx], expr[gene][idx], ('JUNB', gene), interval=False)
            slot['sample_level'] = (spearman(means['JUNB'], means[gene], ('JUNB', gene), interval=True) if means else
                                    unassessable([f'{int((~valid).sum())} retained rows lack a {spec["group"]} label']))
        slots.append(slot)
    rec['status'] = 'completed'
    return rec, slots


def per_gene_arm(design, receipts, loaded):
    s1 = design['s1']
    panel = s1['panel']
    rec = {'panel': panel, 'interval_method': INTERVAL,
           'estimands': {'observation_level': 'Spearman rho over every retained observation (stored X values); '
                                              'descriptive, no interval or p-value',
                         'sample_level': 'Spearman rho over unweighted per-sample means (float64 sums of stored '
                                         'values), one mean per label with >= 1 retained observation'},
           'scope': 'individual genes, not a composite; 36 prespecified slots that are not independent tests; '
                    'cohorts are not pooled and their differences are not interpreted as biology',
           'cohorts': {}, 'slots': []}
    try:
        for cid in COHORTS:
            try:
                cohort, slots = s1_cohort(cid, s1[cid], panel, receipts, loaded)
            except Exception as exc:
                cohort = failure(exc)
                why = unassessable([f'cohort not computed: {cohort["error"]}'])
                slots = [{'key': f'{cid}|{g}', 'cohort': cid, 'gene': g, 'group_field': s1[cid]['group'],
                          'n_observations': None, 'n_samples': None, 'observation_level': why, 'sample_level': why}
                         for g in panel]
            rec['cohorts'][cid] = cohort
            rec['slots'].extend(slots)
        keys = [s['key'] for s in rec['slots']]
        require(len(keys) == s1['rows'] and len(set(keys)) == len(keys),
                f'{len(keys)} slots with {len(set(keys))} unique keys; registered {s1["rows"]}')
        rec['n_slots'] = len(keys)
        rec['n_estimated'] = {lv: sum(s[lv]['status'] == 'estimated' for s in rec['slots'])
                              for lv in ('observation_level', 'sample_level')}
        rec['technical_failures'] = [c for c, v in rec['cohorts'].items() if v.get('status') == 'technical_failure']
        rec['violations'] = [f'{c}: {v}' for c, r in rec['cohorts'].items() for v in r.get('violations', [])]
        rec['status'] = 'partial_failure' if rec['technical_failures'] else 'completed'
    except Exception as exc:
        rec.update(failure(exc))
    return rec


def s1_csv(slots):
    def f3(v):
        return '' if v is None else f'{v:.3f}'

    def count(v):
        return '' if v is None else str(v)
    rows = []
    for s in slots:
        o, m = s['observation_level'], s['sample_level']
        ci = m.get('ci95')
        why = list(o['reasons']) if o is m else (
            [f'observations: {r}' for r in o.get('reasons', [])] + [f'sample means: {r}' for r in m.get('reasons', [])])
        if m.get('status') == 'estimated' and ci is None:
            why.append('sample means: no interval, |rho| = 1')
        rows.append({'Slot': s['key'], 'Cohort': COHORTS[s['cohort']]['label'], 'Sample field': s['group_field'],
                     'Gene': s['gene'], 'Observations (n)': count(s['n_observations']),
                     'Spearman rho, observations (descriptive)': f3(o.get('rho')),
                     'Sample means (n)': count(s['n_samples']), 'Spearman rho, sample means': f3(m.get('rho')),
                     '95% CI lower, approximate Fisher z': f3(ci[0] if ci else None),
                     '95% CI upper, approximate Fisher z': f3(ci[1] if ci else None),
                     'Not assessable': '; '.join(why)})
    return pd.DataFrame(rows).to_csv(index=False, lineterminator='\n').encode()


# ---------------------------------------------------------------- main

def run_arm(fn, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            rec = fn(*args)
        except Exception as exc:
            rec = failure(exc)
    rec['warnings'] = sorted({f'{w.category.__name__}: {w.message}' for w in caught})
    return rec


def main():
    started, clock = utc(), time.perf_counter()
    on_nas(ROOT / 'data')
    out = on_nas(BATCH / 'run')
    if not out.is_dir():
        raise RuntimeError(f'REFUSED: {out} is not a directory')
    brief, design_bytes = (BATCH / 'brief.md').read_bytes(), (BATCH / 'design.yaml').read_bytes()
    require(sha256_bytes(brief) == BRIEF_SHA256, 'brief.md differs from the registered brief')
    require(sha256_bytes(design_bytes) == DESIGN_SHA256, 'design.yaml differs from the registered design')
    design = yaml.safe_load(design_bytes)
    older, s1 = design['older'], design['s1']
    require(design['experiment_ids'] == [OLDER, PER_GENE], 'registered experiment ids differ')
    require(older['file'] == COHORTS['lai']['file'] and set(COHORTS) <= set(s1), 'design cohorts differ')
    require(s1['rows'] == len(COHORTS) * len(s1['panel']) and s1['min_labels'] == MIN_N, 'design S1 size differs')
    literal = 'SASP12 = [' + ', '.join(f'"{g}"' for g in older['panel']) + ']'
    require(literal.encode() in (ROOT / ARCHIVE_SCRIPT).read_bytes(), 'design older panel differs from run_t1.py line 18')
    receipts = verify_manifest()

    need = {}
    for cid, info in COHORTS.items():
        cols, genes = need.setdefault(info['file'], (set(), set()))
        cols.update(c for c in (s1[cid]['annotation'], s1[cid]['group'], info['level2'], info['modality'],
                                info['chemistry']) if c)
        genes.update(['JUNB', *s1['panel']])
    need[older['file']][0].update([ANNOTATION, SAMPLE, TECH])
    need[older['file']][1].update(older['panel'])
    loaded = {}
    for rel, (cols, genes) in need.items():
        try:
            require(receipt_ok(receipts, rel), f'{rel}: sha256 differs from inputs.sha256 or changed while hashed')
            loaded[rel] = read_subset(rel, sorted(cols), sorted(genes))
        except Exception as exc:
            loaded[rel] = failure(exc)

    report = {'iteration': design['iteration'], 'hypothesis': design['hypothesis'],
              'experiment_ids': design['experiment_ids'], 'status': 'incomplete', 'seeds': [], 'runs': 1,
              'inputs': receipts, 'input_reads': {rel: v[2] if isinstance(v, tuple) else v for rel, v in loaded.items()}}
    report[OLDER] = run_arm(older_arm, design, receipts, loaded)
    atomic_write(out / 'results.json', dumps(report))          # persisted per arm (experiment-execution section 5)
    report[PER_GENE] = run_arm(per_gene_arm, design, receipts, loaded)
    table = out / 'Supplementary_Table_S1.csv'
    if report[PER_GENE].get('n_slots') == s1['rows']:
        report['supplementary_table_s1'] = {
            'path': str(table), 'sha256': atomic_write(table, s1_csv(report[PER_GENE]['slots'])), 'rows': s1['rows'],
            'precision': 'rho and interval endpoints rounded to 3 decimals; full precision in results.json'}
    else:
        report['supplementary_table_s1'] = {'status': 'not_written', 'reason': 'per-gene arm did not produce the '
                                                                               'registered 36 slots'}
    failed = [k for k in (OLDER, PER_GENE) if report[k].get('status') != 'completed']
    status = 'completed' if not failed and 'sha256' in report['supplementary_table_s1'] else 'partial_failure'
    report.update(status=status, failed_arms=failed, interpretation_limits=[
        'One deterministic run; no seed, no p-values, no inferential direction test.',
        'Approximate Fisher-z intervals apply the Pearson standard error to Spearman rho over sample means; '
        'observation-level rho is descriptive.',
        'The archive gate establishes numerical agreement with the archived labels and rho, not byte identity of '
        'the archived input.',
        'Sample labels are recorded identifiers, not verified independent people; masks, genes and the two '
        'Kedlian compartments overlap and are not independent replication.',
        'Differences between the older correlations are descriptive; they do not identify causal contributions of '
        'membership, technology or expression.'],
        provenance={'registration_commit': REGISTRATION, 'script_sha256': sha256_file(Path(__file__)),
                    'brief_sha256': BRIEF_SHA256, 'design_sha256': DESIGN_SHA256, 'manifest_sha256': MANIFEST_SHA256,
                    'results_path': str(out / 'results.json'), 'archived_code_executed': False},
        environment={'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(),
                     'packages': {n: metadata.version(n) for n in ('anndata', 'h5py', 'numpy', 'pandas', 'scipy',
                                                                   'PyYAML')},
                     'cpu_affinity': sorted(os.sched_getaffinity(0)), 'thread_env': {v: os.environ[v] for v in THREAD_VARS},
                     'peak_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2,
                     'gpu': 'not used', 'network': 'not used', 'command': [sys.executable, *sys.argv],
                     'cwd': os.getcwd(), 'started_utc': started, 'finished_utc': utc(),
                     'elapsed_seconds': time.perf_counter() - clock})
    digest = atomic_write(out / 'results.json', dumps(report))
    older_rec, gene_rec = report[OLDER], report[PER_GENE]
    print(json.dumps({'status': status, 'results': str(out / 'results.json'), 'sha256': digest,
                      'failed_arms': failed, 'H083A': older_rec.get('H083A', {}).get('classification'),
                      'archive_gate_passed': older_rec.get('archive_gate', {}).get('passed'),
                      'S1_estimated': gene_rec.get('n_estimated'), 'S1_table': report['supplementary_table_s1']}))
    return 0 if status == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
