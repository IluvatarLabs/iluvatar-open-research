#!/usr/bin/env python3
"""exp_152_overload_programs (H152A, iteration 152): GSE195707 four-regimen RNA interactions.

Interaction per score: (D+Q MOV - vehicle MOV) - (D+Q sham - vehicle sham), Welch linear
contrast with Satterthwaite df. Score: unweighted mean log2(1 + CPM) over the group-blind
expressed members (>= 1 CPM in >= 5 of 20 libraries).
"""
import csv
import datetime
import gzip
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

NAS = Path('<DATA_ROOT>')
LEDGER_REL = 'storage/production'            # relative to this script; symlinks to the NAS run directory
OUTPUT_REL = 'experiments/batch_152/results.json'
SOURCES_REL = 'storage/sources'
SHA256 = {  # design.yaml sha256 block
    'counts.txt.gz': '41e4927e2f86c30999d113ab7b0416938aafc570822ebbdb86c15dcb3039b80e',
    'metadata.gz': 'e57e6a13c1d4724b1edde0de1be63f74b6d197760184ea9a964cea2adb2c7f1a',
    'hallmark.gmt': 'a3068abd9d5cba5c4415109dbe5233de27e5e51b027ad7d1e8451251ce67491f',
    'reactome.gmt': '1b0ced661fa12a2400379a8c0c1247349414bf9b9b88f983e2f4ff795bc5c9ec',
}
# endpoint -> (gmt file, set name, registered distinct members, registered exact matches); Mouse MSigDB 2026.2
SETS = {'growth': ('hallmark.gmt', 'HALLMARK_MTORC1_SIGNALING', 199, 194),
        'matrix': ('reactome.gmt', 'REACTOME_COLLAGEN_FORMATION', 75, 73)}
ARMS = {'SO': ('Senolytic', 'Overload'), 'VO': ('Vehicle', 'Overload'),
        'SS': ('Senolytic', 'Sham'), 'VS': ('Vehicle', 'Sham')}
N_PER_ARM, N_LIBRARIES = 5, 20
REGISTERED_ROWS, REGISTERED_DISTINCT = 22660, 22640  # sources.md, identifier-level inspection
MARGIN_RATIO = 1.20
MARGIN = math.log2(MARGIN_RATIO)
CPM_FLOOR, MIN_LIBRARIES, MIN_SYMBOL_FRACTION, MIN_EXPRESSED = 1.0, 5, 0.50, 2
ALPHA, FAMILY = 0.05, 2
SIMULTANEOUS = 1 - ALPHA / FAMILY            # two-sided 97.5% per interaction (Bonferroni over growth, matrix)
MARKERS = ['Igf1', 'Ddit4', 'Mmp14', 'Col1a1', 'Col1a2', 'Col3a1']
COLLAGEN = ['Col1a1', 'Col1a2', 'Col3a1']
INTERACTION = {'SO': 1.0, 'VO': -1.0, 'SS': -1.0, 'VS': 1.0}
SECONDARY = {  # conventional 95% (treatment) or descriptive (surgery) contrasts
    'treatment_within_overload': ('D+Q MOV - vehicle MOV; conventional 95% interval', {'SO': 1.0, 'VO': -1.0}),
    'treatment_within_sham': ('D+Q sham - vehicle sham; conventional 95% interval', {'SS': 1.0, 'VS': -1.0}),
    'overload_minus_sham_vehicle': ('vehicle MOV - vehicle sham; descriptive', {'VO': 1.0, 'VS': -1.0}),
    'overload_minus_sham_dq': ('D+Q MOV - D+Q sham; descriptive', {'SO': 1.0, 'SS': -1.0}),
}
SIDE_KEY = ('AT_OR_ABOVE: lower limit >= log2(1.2); BELOW: upper limit < log2(1.2); SPANS: neither; '
            'null: no interval (endpoint invalid or zero SE).')


class InputError(Exception):
    """A registered input or identity check failed; nothing downstream is scored."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- inputs

def read_metadata(path):
    """GEO series-matrix !Sample_ rows -> one record per GSM (quoted, tab-separated)."""
    fields = {}
    with gzip.open(path, 'rt', encoding='utf-8', newline=None) as fh:
        for row in csv.reader(fh, delimiter='\t'):
            if row and row[0].startswith('!Sample_'):
                fields.setdefault(row[0], []).append(row[1:])
    for key in ('!Sample_geo_accession', '!Sample_description', '!Sample_title', '!Sample_characteristics_ch1'):
        if key not in fields:
            raise InputError(f'metadata lacks {key}')
    gsms = fields['!Sample_geo_accession'][0]
    samples = []
    for i, gsm in enumerate(gsms):
        chars = {}
        for line in fields['!Sample_characteristics_ch1']:
            k, _, v = line[i].partition(': ')
            chars[k] = v
        samples.append({'gsm': gsm, 'code': fields['!Sample_description'][0][i],
                        'title': fields['!Sample_title'][0][i], 'characteristics': chars})
    return samples


def check_identity(samples, header):
    """Exact Sample_description join; labels, tissue, age, arm sizes. Raises InputError on any failure."""
    errors = []
    gsms, codes = [s['gsm'] for s in samples], [s['code'] for s in samples]
    cols = header[1:]
    if header[0] != 'gene_name':
        errors.append(f'first header field {header[0]!r} is not gene_name')
    if len(samples) != N_LIBRARIES or len(set(gsms)) != N_LIBRARIES or len(set(codes)) != N_LIBRARIES:
        errors.append(f'{len(samples)} metadata samples, {len(set(gsms))} unique GSMs, {len(set(codes))} unique codes')
    if len(cols) != N_LIBRARIES or len(set(cols)) != len(cols):
        errors.append(f'{len(cols)} count columns, {len(set(cols))} unique')
    if set(cols) != set(codes):
        errors.append(f'count columns without metadata: {sorted(set(cols) - set(codes))}; '
                      f'metadata codes without column: {sorted(set(codes) - set(cols))}')
    by_arm = {a: [] for a in ARMS}
    for s in samples:
        c = s['characteristics']
        arm = next((a for a, (t, g) in ARMS.items() if c.get('treatment') == t and c.get('surgery') == g), None)
        s['arm'] = arm
        if arm is None:
            errors.append(f"{s['gsm']}: unrecognised treatment/surgery {c}")
            continue
        t, g = ARMS[arm]
        if t not in s['title'] or g not in s['title']:
            errors.append(f"{s['gsm']}: title {s['title']!r} disagrees with characteristics {t}/{g}")
        if c.get('tissue') != 'Plantaris Muscle' or c.get('age') != '2 years':
            errors.append(f"{s['gsm']}: tissue/age {c.get('tissue')!r}/{c.get('age')!r}")
        by_arm[arm].append(s['code'])
    if any(len(v) != N_PER_ARM for v in by_arm.values()):
        errors.append(f'arm sizes {({a: len(v) for a, v in by_arm.items()})} differ from {N_PER_ARM} per arm')
    if errors:
        raise InputError('sample identity: ' + ' | '.join(errors))
    return {a: sorted(v) for a, v in by_arm.items()}


def read_counts(path):
    """Header read first; rows as strings, then numeric. Universal newlines strip the CRLF endings."""
    with gzip.open(path, 'rt', encoding='utf-8', newline=None) as fh:
        header = fh.readline().rstrip('\n').split('\t')
        raw = pd.read_csv(fh, sep='\t', header=None, dtype=str, na_filter=False)
    if raw.shape[1] != len(header):
        raise InputError(f'{raw.shape[1]} data fields per row vs {len(header)} header fields')
    names = raw[0].fillna('')
    values = raw.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    values.columns = header[1:]
    return header, names, values


def read_set(path, name):
    with open(path, encoding='utf-8') as fh:
        rows = [line.rstrip('\n').split('\t') for line in fh if line.split('\t', 1)[0] == name]
    if len(rows) != 1:
        raise InputError(f'{name}: {len(rows)} rows in {path.name}')
    return list(dict.fromkeys(m for m in rows[0][2:] if m))


# ---------------------------------------------------------------- statistics

def summary(v):
    v = np.asarray(v, float)
    return {'n': int(v.size), 'mean': float(v.mean()), 'sd': float(v.std(ddof=1)),
            'min': float(v.min()), 'max': float(v.max())}


def contrast(arms, coef, levels):
    """Welch linear contrast of independent arm means; Satterthwaite df. arms: arm -> values."""
    n = {a: len(arms[a]) for a in coef}
    var = {a: float(np.var(arms[a], ddof=1)) for a in coef}
    terms = {a: c * c * var[a] / n[a] for a, c in coef.items()}
    est = float(sum(c * np.mean(arms[a]) for a, c in coef.items()))
    se = math.sqrt(sum(terms.values()))
    out = {'coefficients': coef, 'arm_n': n, 'estimate': est, 'se': se, 'variance_terms': terms,
           'zero_variance_arms': [a for a in coef if var[a] == 0], 'df': None, 'intervals': None}
    if se == 0:
        out['zero_se'] = 'contrast SE is zero: no interval or test; point difference retained'
        return out
    out['df'] = sum(terms.values()) ** 2 / sum(t * t / (n[a] - 1) for a, t in terms.items())
    out['intervals'] = {}
    for level in levels:
        half = float(stats.t.ppf(0.5 + level / 2, out['df'])) * se
        out['intervals'][f'{level:g}'] = {'lower': est - half, 'upper': est + half, 'half_width': half}
    return out


def side(c):
    iv = None if c is None or c['intervals'] is None else c['intervals'][f'{SIMULTANEOUS:g}']
    if iv is None:
        return None
    return 'AT_OR_ABOVE' if iv['lower'] >= MARGIN else 'BELOW' if iv['upper'] < MARGIN else 'SPANS'


def holm(p):
    """Holm step-down at ALPHA; reject iff adjusted p <= ALPHA (boundary inclusive)."""
    adj, running, steps = {}, 0.0, []
    for i, k in enumerate(sorted(p, key=lambda k: (p[k], k))):
        threshold = ALPHA / (len(p) - i)
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        adj[k] = running
        steps.append({'endpoint': k, 'p': p[k], 'threshold': threshold})
    return {'p_adjusted': adj, 'reject': {k: adj[k] <= ALPHA for k in p}, 'steps': steps}


def evaluate(scores):
    """Both interactions and the registered finite and population branches. scores: endpoint -> arms or None."""
    inter = {}
    for ep, arms in scores.items():
        if arms is None:
            inter[ep] = None
            continue
        c = contrast(arms, INTERACTION, (SIMULTANEOUS, 0.95))
        c['p_one_sided_vs_margin'] = None
        if c['se'] > 0:  # growth: H1 interaction > m; matrix: H1 interaction < m
            t = (c['estimate'] - MARGIN) / c['se']
            c['t_vs_margin'] = t
            c['p_one_sided_vs_margin'] = float(stats.t.sf(t, c['df']) if ep == 'growth' else stats.t.cdf(t, c['df']))
        c['side_simultaneous'] = side(c)
        inter[ep] = c
    g, m = inter['growth'], inter['matrix']
    crit = {'growth_at_or_above_margin': None if g is None else g['estimate'] >= MARGIN,
            'matrix_below_margin': None if m is None else m['estimate'] < MARGIN}
    if g is None or m is None:
        finite = 'UNSCORED_ENDPOINT_INVALID'
    else:
        finite = 'MET' if all(crit.values()) else 'NOT_MET'
    misses = {}
    if g is not None and not crit['growth_at_or_above_margin']:
        misses['growth_shortfall'] = g['estimate'] - MARGIN
    if m is not None and not crit['matrix_below_margin']:
        misses['matrix_excess'] = m['estimate'] - MARGIN
    gs, ms = side(g), side(m)
    if g is None or m is None:
        pop = 'UNSCORED_ENDPOINT_INVALID'
    elif gs is None or ms is None:
        pop = 'UNAVAILABLE_ZERO_SE'
    elif gs == 'AT_OR_ABOVE' and ms == 'BELOW':
        pop = 'SAMPLING_SUPPORT'
    elif gs == 'BELOW' or ms == 'AT_OR_ABOVE':
        pop = 'EXCLUDED_UNDER_MODEL'
    else:
        pop = 'UNRESOLVED'
    p = {ep: c['p_one_sided_vs_margin'] for ep, c in inter.items() if c and c['p_one_sided_vs_margin'] is not None}
    return {'interactions': inter,
            'finite': {'label': finite, 'criteria': crit, 'misses': misses},
            'population': {'label': pop, 'sides': {'growth': gs, 'matrix': ms}},
            'holm_boundary_tests': holm(p) if len(p) == FAMILY else None}


def branch(ev):
    return {'finite': ev['finite']['label'], 'population': ev['population']['label'],
            'growth_criterion': ev['finite']['criteria']['growth_at_or_above_margin'],
            'matrix_criterion': ev['finite']['criteria']['matrix_below_margin'],
            'growth_side': ev['population']['sides']['growth'], 'matrix_side': ev['population']['sides']['matrix']}


# ---------------------------------------------------------------- pipeline helpers

def panel_scores(values, genes, by_arm):
    """Per-library unweighted mean log2(1 + value) over genes, and arm -> list (codes sorted)."""
    lib = np.log2(1 + values.loc[genes]).mean(axis=0)
    return lib, {a: [float(lib[c]) for c in codes] for a, codes in by_arm.items()}


def arm_record(lib, by_arm, meta):
    return {a: {'libraries': [{'code': c, 'gsm': meta[c]['gsm'], 'score': float(lib[c])} for c in codes],
                **summary([lib[c] for c in codes])} for a, codes in by_arm.items()}


def spec_eval(name, values, panels, by_arm, meta):
    scores, lib, arms = {}, {}, {}
    for ep, genes in panels.items():
        if genes is None:
            scores[ep] = lib[ep] = arms[ep] = None
            continue
        lib[ep], scores[ep] = panel_scores(values, genes, by_arm)
        arms[ep] = arm_record(lib[ep], by_arm, meta)
    ev = evaluate(scores)
    return {'specification': name, 'genes_n': {ep: None if g is None else len(g) for ep, g in panels.items()},
            'arm_data': arms, **ev}, scores, lib


def compare(primary, alt):
    a, b = branch(primary), branch(alt)
    diff = sorted(k for k in a if a[k] != b[k])
    return {'branches': b, 'differs_from_primary': diff,
            'finite_specification_dependent': a['finite'] != b['finite'],
            'population_specification_dependent': a['population'] != b['population']}


def omissions(scores, by_arm, full):
    """Delete each library from both scores; fixed panels and CPM. Influence ranges, not intervals."""
    ref, records = branch(full), []
    for arm, codes in by_arm.items():
        for i, code in enumerate(codes):
            s = {ep: None if v is None else {**v, arm: v[arm][:i] + v[arm][i + 1:]} for ep, v in scores.items()}
            ev = evaluate(s)
            b = branch(ev)
            rec = {'deleted_code': code, 'arm': arm, **b,
                   'changed': sorted(k for k in ref if ref[k] != b[k])}
            for ep, c in ev['interactions'].items():
                rec[ep] = None if c is None else {
                    'estimate': c['estimate'], 'df': c['df'],
                    'simultaneous': None if c['intervals'] is None else c['intervals'][f'{SIMULTANEOUS:g}']}
            records.append(rec)
    ranges = {}
    for ep in scores:
        rs = [r[ep] for r in records if r[ep] is not None]
        if rs:
            ivs = [r['simultaneous'] for r in rs if r['simultaneous']]
            ranges[ep] = {'estimate_min': min(r['estimate'] for r in rs),
                          'estimate_max': max(r['estimate'] for r in rs),
                          'lower_min': min(v['lower'] for v in ivs) if ivs else None,
                          'upper_max': max(v['upper'] for v in ivs) if ivs else None}
    return {'n_deletions': len(records), 'ranges': ranges,
            'influential_omissions': [r['deleted_code'] for r in records if r['changed']],
            'all_branches_unchanged': not any(r['changed'] for r in records), 'records': records}


def gene_contrasts(logv, genes, by_arm):
    out = {}
    for gene in genes:
        arms = {a: logv.loc[gene, codes].to_numpy(float) for a, codes in by_arm.items()}
        out[gene] = {'interaction': float(sum(c * arms[a].mean() for a, c in INTERACTION.items())),
                     **{k: float(sum(c * arms[a].mean() for a, c in coef.items()))
                        for k, (_, coef) in SECONDARY.items()},
                     'arm_means': {a: float(v.mean()) for a, v in arms.items()}}
    return out


def run_secondary(failures, name, fn):
    try:
        return fn()
    except Exception as exc:  # recorded, never silent: status becomes secondary_failed
        failures.append({'analysis': name, 'error': repr(exc), 'traceback': traceback.format_exc()})
        return {'failed': True, 'error': repr(exc)}


# ---------------------------------------------------------------- analysis

def analyze(paths, failures):
    qc, warnings = {}, []
    samples = read_metadata(paths['metadata.gz'])
    header, names, values = read_counts(paths['counts.txt.gz'])
    qc['count_header'] = header
    by_arm = check_identity(samples, header)
    meta = {s['code']: s for s in samples}

    finite = np.isfinite(values.to_numpy(float))
    invalid = ~finite | (values.to_numpy(float) < 0)
    qc['invalid_cells'] = int(invalid.sum())
    if invalid.any():
        rows, cols = np.nonzero(invalid)
        raise InputError(f'{invalid.sum()} nonnumeric, nonfinite or negative count cells; first: '
                         + str([(names.iloc[r], values.columns[c]) for r, c in zip(rows[:10], cols[:10])]))
    totals = values.sum(axis=0)
    if (totals <= 0).any():
        raise InputError(f'nonpositive library totals: {totals[totals <= 0].to_dict()}')
    dup_cols = values.T.duplicated(keep=False)
    if dup_cols.any():
        raise InputError(f'identical count vectors (same-library duplication): {list(dup_cols[dup_cols].index)}')
    v = values.to_numpy(float)
    unnamed = names == ''
    named = names[~unnamed]
    dup = named[named.duplicated(keep=False)]
    qc.update({
        'rows': int(len(names)), 'registered_rows': REGISTERED_ROWS,
        'unnamed_rows': int(unnamed.sum()), 'distinct_named_symbols': int(named.nunique()),
        'registered_distinct_symbols': REGISTERED_DISTINCT,
        'duplicate_symbols': {k: int(n) for k, n in dup.value_counts().sort_index().items()},
        'non_integer_cells': int((v != np.round(v)).sum()),
        'note_fractional': 'Partek E/M estimated counts may be fractional; never rounded',
    })
    if qc['rows'] != REGISTERED_ROWS or qc['distinct_named_symbols'] != REGISTERED_DISTINCT:
        warnings.append('row or distinct-symbol count differs from the registered identifier inspection')

    collapsed = values[~unnamed.to_numpy()].groupby(named, sort=True).sum()   # duplicate symbols summed
    cpm = collapsed.div(totals, axis=1) * 1e6                                # denominator: every deposited row
    passes = (cpm >= CPM_FLOOR).sum(axis=1)                                  # group-blind: no arm labels used
    logcpm = np.log2(1 + cpm)
    libraries = [{'code': c, 'gsm': meta[c]['gsm'], 'title': meta[c]['title'], 'arm': meta[c]['arm'],
                  'treatment': ARMS[meta[c]['arm']][0], 'surgery': ARMS[meta[c]['arm']][1],
                  'library_total': float(totals[c]),
                  'unnamed_row_total': float(values.loc[unnamed.to_numpy(), c].sum()),
                  'detected_symbols': int((collapsed[c] > 0).sum())} for c in header[1:]]

    sets, primary_panels, mapped_panels = {}, {}, {}
    for ep, (fname, set_name, n_members, n_mapped) in SETS.items():
        members = read_set(paths[fname], set_name)
        matched = [g for g in members if g in collapsed.index]
        eligible = [g for g in matched if passes[g] >= MIN_LIBRARIES]
        coverage = len(matched) / len(members)
        errors = []
        if len(members) != n_members:
            errors.append(f'{len(members)} distinct members vs registered {n_members}')
        if coverage < MIN_SYMBOL_FRACTION:
            errors.append(f'exact symbol coverage {coverage:.3f} < {MIN_SYMBOL_FRACTION}')
        if len(eligible) < MIN_EXPRESSED:
            errors.append(f'{len(eligible)} eligible expressed members < {MIN_EXPRESSED}')
        if len(matched) != n_mapped:
            warnings.append(f'{ep}: {len(matched)} exact matches vs registered {n_mapped}')
        sets[ep] = {'set': set_name, 'release': 'Mouse MSigDB 2026.2', 'members': members,
                    'members_n': len(members), 'mapped': matched, 'mapped_n': len(matched), 'coverage': coverage, 'registered_mapped_n': n_mapped,
                    'identifier_mismatches': [g for g in members if g not in collapsed.index],
                    'matched_all_zero': [g for g in matched if (collapsed.loc[g] == 0).all()],
                    'matched_below_expression_filter': [g for g in matched if passes[g] < MIN_LIBRARIES],
                    'eligible': eligible, 'eligible_n': len(eligible),
                    'libraries_at_or_above_1_cpm': {g: int(passes[g]) for g in matched},
                    'valid': not errors, 'errors': errors}
        primary_panels[ep] = eligible if not errors else None
        all_ok = coverage >= MIN_SYMBOL_FRACTION and len(matched) >= MIN_EXPRESSED and len(members) == n_members
        mapped_panels[ep] = matched if all_ok else None
    overlap = {k: sorted(set(sets['growth'][k]) & set(sets['matrix'][k])) for k in ('members', 'mapped', 'eligible')}

    primary, scores, lib = spec_eval('primary: CPM, expressed members', cpm, primary_panels, by_arm, meta)
    for rec in libraries:
        rec['scores'] = {'primary': {ep: None if lib[ep] is None else float(lib[ep][rec['code']]) for ep in SETS}}

    def secondary_contrasts():
        return {ep: None if scores[ep] is None else {
            k: {'definition': d, **contrast(scores[ep], coef, (0.95,))} for k, (d, coef) in SECONDARY.items()}
            for ep in SETS}

    def components():
        out = {}
        for ep, genes in primary_panels.items():
            if genes is None:
                out[ep] = None
                continue
            gc = gene_contrasts(logcpm, genes, by_arm)
            vals = np.array([r['interaction'] for r in gc.values()])
            for r in gc.values():
                r['contribution_to_score_interaction'] = r['interaction'] / len(genes)
            out[ep] = {'genes': gc, 'n': len(genes), 'positive': int((vals > 0).sum()),
                       'negative': int((vals < 0).sum()), 'zero': int((vals == 0).sum()),
                       'at_or_above_margin': int((vals >= MARGIN).sum()),
                       'median_interaction': float(np.median(vals)),
                       'sum_contributions_equals_score_interaction':
                           bool(np.isclose(vals.mean(), primary['interactions'][ep]['estimate'], atol=1e-12))}
        return out

    def markers():
        out = {}
        for gene in MARKERS:
            if gene not in collapsed.index:
                out[gene] = 'UNMEASURED: no exact-symbol row'
                continue
            out[gene] = {**gene_contrasts(logcpm, [gene], by_arm)[gene],
                         'per_library_log2_1p_cpm': {c: float(logcpm.loc[gene, c]) for c in header[1:]},
                         'libraries_at_or_above_1_cpm': int(passes[gene]),
                         'in_mapped_sets': [ep for ep in SETS if gene in sets[ep]['mapped']],
                         'in_primary_panels': [ep for ep in SETS if gene in sets[ep]['eligible']]}
        hits = [g for g in COLLAGEN if isinstance(out[g], dict) and out[g]['interaction'] >= MARGIN]
        return {'markers': out, 'collagen_interaction_at_or_above_margin': hits,
                'withhold_broad_bounded_fibrillar_collagen_claim': bool(hits),
                'unmeasured_collagen_markers': [g for g in COLLAGEN if not isinstance(out[g], dict)],
                'note': 'descriptive point differences of mean log2(1+CPM); no marker-level testing'}

    def median_ratio():
        ref = collapsed[(collapsed > 0).all(axis=1)]
        if ref.empty:
            raise InputError('no named symbol is positive in all libraries')
        logr = np.log(ref)
        raw_sf = np.exp(logr.sub(logr.mean(axis=1), axis=0).median(axis=0))
        sf = raw_sf / np.exp(np.log(raw_sf).mean())                       # geometric mean 1
        geo_total = float(np.exp(np.log(totals).mean()))
        normalized = collapsed.div(sf, axis=1) * 1e6 / geo_total
        res, _, mlib = spec_eval('median-ratio, primary expressed members', normalized, primary_panels, by_arm, meta)
        for rec in libraries:
            rec['scores']['median_ratio'] = {ep: None if mlib[ep] is None else float(mlib[ep][rec['code']])
                                             for ep in SETS}
        return {'reference_genes_n': int(len(ref)), 'size_factors_uncentered': raw_sf.to_dict(),
                'size_factors_centered': sf.to_dict(), 'geometric_mean_library_total': geo_total,
                **res, **compare(primary, res)}

    def all_mapped():
        res, _, alib = spec_eval('CPM, all exact-mapped members', cpm, mapped_panels, by_arm, meta)
        for rec in libraries:
            rec['scores']['all_mapped'] = {ep: None if alib[ep] is None else float(alib[ep][rec['code']])
                                           for ep in SETS}
        return {**res, **compare(primary, res)}

    sens = {'single_library_omission': run_secondary(failures, 'omissions', lambda: omissions(scores, by_arm, primary)),
            'median_ratio': run_secondary(failures, 'median_ratio', median_ratio),
            'all_mapped_cpm': run_secondary(failures, 'all_mapped', all_mapped)}
    alts = [sens[k] for k in ('median_ratio', 'all_mapped_cpm')]
    alts_ok = all(not a.get('failed') for a in alts)
    sens['specification_dependence'] = {
        'finite': None if not alts_ok else any(a['finite_specification_dependent'] for a in alts),
        'population': None if not alts_ok else any(a['population_specification_dependent'] for a in alts),
        'joint_rna_signature_prioritizable': None if not alts_ok else (
            primary['population']['label'] == 'SAMPLING_SUPPORT'
            and all(a['population']['label'] == 'SAMPLING_SUPPORT' for a in alts)),
        'rule': 'a branch that differs under either alternate specification is specification-dependent; only a '
                'primary SAMPLING_SUPPORT preserved under both can prioritize the joint RNA signature'}

    within = {}
    for ep, c in primary['interactions'].items():
        if c is not None:
            so_vo = float(np.mean(scores[ep]['SO']) - np.mean(scores[ep]['VO']))
            within[ep] = {'within_overload_difference': so_vo, 'within_overload_positive': so_vo > 0}
    primary['within_overload_sign'] = within
    primary['specification_dependent'] = sens['specification_dependence']

    return {
        'samples': libraries, 'arms': {a: {'treatment': t, 'surgery': s, 'codes': by_arm[a]} for a, (t, s) in ARMS.items()},
        'qc': qc, 'warnings': warnings, 'gene_sets': sets, 'set_overlap': overlap,
        'normalizations': {'library_totals': totals.to_dict(),
                           'cpm': 'collapsed-symbol count / sum of all deposited rows (incl. unnamed, duplicate) * 1e6',
                           'score': 'unweighted mean log2(1 + value) over the panel, measured zeros included'},
        'primary': primary,
        'secondary_contrasts': run_secondary(failures, 'secondary_contrasts', secondary_contrasts),
        'components': run_secondary(failures, 'components', components),
        'markers': run_secondary(failures, 'markers', markers),
        'sensitivities': sens,
    }


def main():
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    script = Path(__file__).resolve()
    base = script.parent
    if not os.environ.get('CLAUDE_PROJECT_DIR'):
        sys.exit('refusing to start: CLAUDE_PROJECT_DIR is unset')
    project = Path(os.environ['CLAUDE_PROJECT_DIR']).resolve()
    cifs_mounted = any(line.split()[4] == str(NAS) and ' - cifs ' in line
                       for line in Path('/proc/self/mountinfo').read_text().splitlines())
    if not cifs_mounted:
        sys.exit(f'production requires the CIFS mount at {NAS}')
    ledger = (base / LEDGER_REL).resolve(strict=True)
    if project != ledger or not ledger.is_relative_to(NAS):
        sys.exit(f'dispatch ledger {project} differs from the NAS production directory {ledger}')
    out = project / OUTPUT_REL
    if out.parent.resolve(strict=True) != out.parent or out.parent.stat().st_dev != NAS.stat().st_dev:
        sys.exit(f'output directory is outside the mounted production ledger: {out.parent}')
    src_dir = (base / SOURCES_REL).resolve(strict=True)
    if not src_dir.is_relative_to(NAS) or src_dir.stat().st_dev != NAS.stat().st_dev:
        sys.exit(f'inputs must reside on the mounted NAS: {src_dir}')

    paths = {n: src_dir / n for n in SHA256}
    inputs = {}
    for n, p in paths.items():
        observed = sha256(p) if p.is_file() else 'MISSING'
        inputs[n] = {'path': str(p), 'bytes': p.stat().st_size if p.is_file() else None,
                     'sha256_expected': SHA256[n], 'sha256_observed': observed, 'sha256_match': observed == SHA256[n]}
    failures, body, input_error = [], None, None
    if not all(i['sha256_match'] for i in inputs.values()):
        input_error = 'input SHA-256 mismatch; no input was parsed: ' + str(
            [n for n, i in inputs.items() if not i['sha256_match']])
    else:
        try:
            body = analyze(paths, failures)
        except Exception as exc:  # explicit: written to results.json, status input_invalid, nonzero exit
            input_error = f'{type(exc).__name__}: {exc}'
            failures.append({'analysis': 'inputs_and_primary', 'error': repr(exc), 'traceback': traceback.format_exc()})

    if body is None:
        status = 'input_invalid'
    elif not all(s['valid'] for s in body['gene_sets'].values()):
        status = 'endpoint_invalid'
    elif failures:
        status = 'secondary_failed'
    else:
        status = 'complete'
    results = {
        'experiment': 'exp_152_overload_programs', 'hypothesis': 'H152A', 'iteration': 152, 'status': status,
        'input_error': input_error, 'failures': failures,
        'registered': {'commit': 'ad8e038', 'pursuit': 'G3AY', 'dataset': 'GSE195707',
                       'interaction': '(D+Q MOV - vehicle MOV) - (D+Q sham - vehicle sham)',
                       'margin_ratio': MARGIN_RATIO, 'margin_log2': MARGIN, 'cpm_floor': CPM_FLOOR,
                       'min_libraries': MIN_LIBRARIES, 'min_symbol_fraction': MIN_SYMBOL_FRACTION,
                       'min_expressed_members': MIN_EXPRESSED, 'alpha': ALPHA, 'family_size': FAMILY,
                       'simultaneous_interval_confidence': SIMULTANEOUS, 'side_key': SIDE_KEY,
                       'decision_rule': 'finite MET: growth >= m and matrix < m. Population SAMPLING_SUPPORT: '
                                        'growth 97.5% lower >= m and matrix 97.5% upper < m; EXCLUDED_UNDER_MODEL: '
                                        'growth upper < m or matrix lower >= m; else UNRESOLVED. Holm is ancillary.'},
        'provenance': {
            'script': str(script), 'script_sha256': sha256(script),
            'registration_sha256': {n: sha256(base / n) if (base / n).is_file() else 'MISSING'
                                    for n in ('brief.md', 'design.yaml', 'sources.md')},
            'claude_project_dir': str(project), 'production_ledger_resolved': str(ledger), 'output': str(out),
            'nas_mount': str(NAS), 'nas_cifs_mounted': True, 'inputs': inputs,
            'environment': {'python': sys.version.split()[0], 'executable': sys.executable,
                            'platform': platform.platform(), 'numpy': np.__version__, 'pandas': pd.__version__,
                            'scipy': scipy.__version__, 'argv': sys.argv, 'cwd': os.getcwd(),
                            'started_utc': started,
                            'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()},
            'compute': {'provider': 'local', 'cpu': 1, 'gpu': None, 'stochastic': False, 'seeds': []},
        },
        **(body or {}),
        'notes': [
            'Unit: one released plantaris library per reported old mouse; libraries are joined to GSM metadata by '
            'exact Sample_description, never by column order or replicate suffix; no pairing across arms.',
            'Labels are certain only as deposited; cage, allocation, sham dosing day (GEO 7/14 vs paper 7/10) and '
            'RNA-to-histology animal links are unverified. The interaction compares the four recorded regimens.',
            'Intervals assume independent animals, comparable processing and approximately regular arm-score '
            'distributions; genes share each mouse context and never add N. Inference conditions on the '
            'group-blind expressed gene selection; the all-mapped sensitivity shows selection dependence.',
            'Scores are relative to sequenced tissue RNA (CPM or median-ratio); neither establishes absolute RNA per '
            'muscle, kinase activity, protein synthesis, collagen deposition, fibrosis or function.',
            'Omission results are influence ranges, not confidence intervals. Marker and component values are '
            'descriptive. No cross-iteration multiplicity control is claimed.',
        ],
    }

    def to_builtin(o):  # numpy scalars only; anything else fails loudly
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(f'unserialisable {type(o).__name__}')

    text = json.dumps({'exp_152_overload_programs': results}, indent=2, allow_nan=False, default=to_builtin) + '\n'
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix='.results.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    summary_line = {'results': str(out), 'status': status, 'input_error': input_error,
                    'failures': [f['analysis'] for f in failures]}
    if body:
        summary_line.update(finite=body['primary']['finite']['label'],
                            population=body['primary']['population']['label'])
    print(json.dumps(summary_line))
    return 0 if status == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
