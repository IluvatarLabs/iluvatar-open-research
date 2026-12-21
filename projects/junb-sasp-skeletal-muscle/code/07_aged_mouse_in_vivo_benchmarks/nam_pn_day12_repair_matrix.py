#!/usr/bin/env python3
"""exp_151_repair_matrix (H151A, iteration 151): Ancel Figure 5O/5K day-12 fibre size and matrix.

The dispatcher supplies the batch production directory on the mounted NAS.
"""
import datetime
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
from pathlib import Path
from statistics import fmean, stdev

import openpyxl
import scipy
from scipy import stats

NAS = Path('<DATA_ROOT>')
LEDGER_REL = 'data/runs/iteration_151/production'
OUTPUT_REL = 'experiments/batch_151/results.json'
SOURCE_REL = 'experiments/batch_130/storage/sources/ancel-supporting-values.xlsx'
SOURCE_SHA256 = 'af05ac278ce88dc2f688b01296590393237a8481423f911e448075e9bb31667d'
GROUPS = {'Y': 'Young Veh.', 'O': 'Aged Veh.', 'T': 'Aged NAM/PN'}  # columns A, B, C in this order
ALPHA, FAMILY = 0.05, 2
SIMULTANEOUS = 1 - ALPHA / FAMILY  # 0.975 two-sided per primary interval (Bonferroni over R and M)
MARGIN_PP = 5.0
ENDPOINTS = {
    'fibre': {'sheet': 'Fig5. O', 'counts': {'Y': 6, 'O': 7, 'T': 6},
              'measure': 'percent of regenerating fibres with minimum Feret diameter > 32 um (0-100 scale)'},
    'matrix': {'sheet': 'Fig5. K', 'counts': {'Y': 5, 'O': 7, 'T': 8},
               'measure': 'percent aniline-blue-positive area (0-100 scale)'},
}
# Only nonzero coefficients are listed: zero-weight arms are excluded from variance and df.
CONTRASTS = {
    'fibre': {
        'young_minus_aged_gap': ('Y - O: young-minus-aged vehicle reference gap', {'Y': 1.0, 'O': -1.0}),
        'R': ('T - (O + Y)/2: half-gap restoration margin (primary)', {'T': 1.0, 'O': -0.5, 'Y': -0.5}),
        'treated_minus_aged': ('T - O: raw aged treatment difference', {'T': 1.0, 'O': -1.0}),
    },
    'matrix': {
        'M': ('T - O: raw aged treatment difference (primary)', {'T': 1.0, 'O': -1.0}),
        'aged_minus_young_gap': ('O - Y: observed aged-minus-young vehicle gap', {'O': 1.0, 'Y': -1.0}),
    },
}
PRIMARY = {'fibre': ('R', 0.0), 'matrix': ('M', MARGIN_PP)}  # primary contrast and its boundary null
SIDE_KEY = ('UPPER_BELOW: interval excludes every value >= bound; LOWER_AT_OR_ABOVE: interval excludes '
            'every value < bound; SPANS: neither; null: no interval (zero SE).')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def percent_format(fmt):
    """True when an Excel number format scales by 100 (unquoted, unescaped %)."""
    return '%' in re.sub(r'"[^"]*"|\\.', '', fmt or '')


def read_endpoint(wb, spec):
    rec = {'sheet': spec['sheet'], 'measure': spec['measure'], 'expected_counts': spec['counts'],
           'valid': False, 'errors': [], 'warnings': [], 'header_row': None,
           'observations': {g: [] for g in GROUPS}}
    if spec['sheet'] not in wb.sheetnames:
        rec['errors'].append(f"sheet {spec['sheet']!r} absent; workbook sheets: {wb.sheetnames}")
        return rec
    ws = wb[spec['sheet']]
    header = list(GROUPS.values())
    rows = [r[0].row for r in ws.iter_rows(min_col=1, max_col=3)
            if [c.value.strip() if isinstance(c.value, str) else c.value for c in r] == header]
    if len(rows) != 1:
        rec['errors'].append(f'expected exactly one row with A:C headers {header}; found rows {rows}')
        return rec
    h = rec['header_row'] = rows[0]
    rec['headers_raw'] = [ws.cell(h, col).value for col in (1, 2, 3)]
    other = []
    for row in ws.iter_rows():
        for c in row:
            if c.value is None or (c.row == h and c.column <= 3):
                continue
            if c.column > 3 or c.row < h:
                other.append({'cell': c.coordinate, 'value': str(c.value)})
                continue
            v, fmt = c.value, c.number_format
            problem = (f'nonnumeric {type(v).__name__} {v!r}' if isinstance(v, bool) or not isinstance(v, (int, float))
                       else f'nonfinite {v!r}' if not math.isfinite(v)
                       else f'{v!r} outside 0-100' if not 0 <= v <= 100
                       else f'percentage number format {fmt!r} implies fractional storage' if percent_format(fmt)
                       else None)
            if problem:
                rec['errors'].append(f'{c.coordinate}: {problem}')
            else:
                rec['observations']['YOT'[c.column - 1]].append(
                    {'cell': c.coordinate, 'value_pp': float(v), 'number_format': fmt})
    rec['other_occupied_cells'] = other
    if other:
        rec['warnings'].append(f'{len(other)} occupied cells outside the A:C measurement block; not read as mice')
    rec['observed_counts'] = {g: len(o) for g, o in rec['observations'].items()}
    if rec['observed_counts'] != spec['counts']:
        rec['errors'].append(f"valid counts {rec['observed_counts']} differ from legend/design {spec['counts']}")
    rec['number_formats'] = sorted({o['number_format'] for obs in rec['observations'].values() for o in obs})
    rec['valid'] = not rec['errors']
    if rec['valid']:
        vals = values(rec)
        rec['groups'] = {g: {'label': GROUPS[g], 'n': len(v), 'mean_pp': fmean(v), 'sd_pp': stdev(v),
                             'min_pp': min(v), 'max_pp': max(v)} for g, v in vals.items()}
        sds = [s['sd_pp'] for s in rec['groups'].values()]
        at_most_1 = all(x <= 1 for v in vals.values() for x in v)
        rec['diagnostics'] = {'zero_sd_groups': [g for g, s in rec['groups'].items() if s['sd_pp'] == 0],
                              'sd_ratio_max_over_min': max(sds) / min(sds) if min(sds) > 0 else None,
                              'all_values_at_most_1': at_most_1}
        if at_most_1:
            rec['warnings'].append('every value <= 1 under a non-percent format: check fractional storage '
                                   'against the 0-100 contract')
    return rec


def values(rec):
    return {g: [o['value_pp'] for o in rec['observations'][g]] for g in GROUPS}


def contrast(vals, coef, null=None):
    """Welch-Satterthwaite linear contrast of independent arm means (one mouse per value)."""
    n = {g: len(vals[g]) for g in coef}
    var = {g: c * c * stdev(vals[g]) ** 2 / n[g] for g, c in coef.items()}
    est = sum(c * fmean(vals[g]) for g, c in coef.items())
    se = math.sqrt(sum(var.values()))
    out = {'coefficients': coef, 'arm_n': n, 'estimate_pp': est, 'se_pp': se,
           'variance_terms_pp2': var, 'welch_df': None, 'ci95_pp': None}
    if null is not None:
        out.update(boundary_null_pp=null, ci_simultaneous_pp=None, t_vs_null=None, p_two_sided_vs_null=None)
    if se == 0:
        out['zero_se'] = 'sampling SE is zero: no interval or test is defined; never counted as significance'
        return out
    df = sum(var.values()) ** 2 / sum(v * v / (n[g] - 1) for g, v in var.items())

    def ci(level):
        half = float(stats.t.ppf(0.5 + level / 2, df)) * se
        return [est - half, est + half]

    out['welch_df'], out['ci95_pp'] = df, ci(0.95)
    if null is not None:
        t_stat = (est - null) / se
        out.update(ci_simultaneous_pp=ci(SIMULTANEOUS), t_vs_null=t_stat,
                   p_two_sided_vs_null=float(2 * stats.t.sf(abs(t_stat), df)))
    return out


def analyze(ep, vals):
    primary, null = PRIMARY[ep]
    out = {}
    for name, (definition, coef) in CONTRASTS[ep].items():
        c = {'definition': definition, **contrast(vals, coef, null if name == primary else None)}
        if coef == {'T': 1.0, 'O': -1.0}:
            o = fmean(vals['O'])
            c['relative_to_aged_vehicle_percent'] = 100 * c['estimate_pp'] / o if o else None
        out[name] = c
    return out


def side(ci, bound):
    if ci is None:
        return None
    return 'LOWER_AT_OR_ABOVE' if ci[0] >= bound else 'UPPER_BELOW' if ci[1] < bound else 'SPANS'


def decisions(f, m):
    """Registered finite (sample) and population rules; f/m are endpoint analyses or None if invalid."""
    gap_pos = None if f is None else f['young_minus_aged_gap']['estimate_pp'] > 0
    fin = {'fibre_gap_positive': gap_pos,
           'R_at_or_above_0': f['R']['estimate_pp'] >= 0 if gap_pos else None,
           'M_below_5': None if m is None else m['M']['estimate_pp'] < MARGIN_PP}
    gap_ci = f['young_minus_aged_gap']['ci95_pp'] if gap_pos else None
    pop = {'fibre_gap_ci95_lower_above_0': None if gap_ci is None else gap_ci[0] > 0,
           'R_simultaneous_vs_0': side(f['R']['ci_simultaneous_pp'], 0.0) if gap_pos else None,
           'M_simultaneous_vs_5': None if m is None else side(m['M']['ci_simultaneous_pp'], MARGIN_PP)}
    failed, unmet = [], []
    if f is None or m is None:
        fl = pl = 'WITHHELD_ENDPOINT_INVALID'
    elif not gap_pos:
        fl = pl = 'UNINTERPRETABLE_NO_POSITIVE_FIBRE_GAP'
    else:
        failed = [k for k in ('R_at_or_above_0', 'M_below_5') if not fin[k]]
        fl = 'NOT_MET' if failed else 'MET'
        gq, rs, ms = pop['fibre_gap_ci95_lower_above_0'], pop['R_simultaneous_vs_0'], pop['M_simultaneous_vs_5']
        unmet = [k for k, ok in (('fibre_gap_ci95_lower_above_0', gq is True),
                                 ('R_simultaneous_lower_at_or_above_0', rs == 'LOWER_AT_OR_ABOVE'),
                                 ('M_simultaneous_upper_below_5', ms == 'UPPER_BELOW')) if not ok]
        if None in (gq, rs, ms):
            pl = 'WITHHELD_ZERO_SE'
        elif not unmet:
            pl = 'QUALIFIED'
        elif (gq and rs == 'UPPER_BELOW') or ms == 'LOWER_AT_OR_ABOVE':
            pl = 'MAGNITUDE_EXCLUDED_OR_HARM_COMPATIBLE'
        else:
            pl = 'INSUFFICIENT_PRECISION'
    return {'finite': {'label': fl, 'criteria': fin, 'failed': failed},
            'population': {'label': pl, 'criteria': pop, 'unmet': unmet,
                           'restoration_label_conditional_on_uncertain_gap':
                               None if not gap_pos else pop['fibre_gap_ci95_lower_above_0'] is not True}}


def leave_one_out(ep, obs, analyses, full):
    """Influence ranges (not confidence intervals): delete one contributing mouse at a time."""
    vals = {g: [o['value_pp'] for o in obs[g]] for g in GROUPS}
    primary = PRIMARY[ep][0]
    records, changed = [], []
    for g in GROUPS:
        for i, o in enumerate(obs[g]):
            a = analyze(ep, {**vals, g: vals[g][:i] + vals[g][i + 1:]})
            d = decisions(a if ep == 'fibre' else analyses.get('fibre'), a if ep == 'matrix' else analyses.get('matrix'))
            rec = {'deleted_group': g, 'cell': o['cell'], 'value_pp': o['value_pp'],
                   'estimates_pp': {k: c['estimate_pp'] for k, c in a.items() if g in c['coefficients']},
                   'primary_ci_simultaneous_pp': a[primary]['ci_simultaneous_pp'], 'decisions': d}
            if ep == 'fibre':
                rec['young_minus_aged_gap_ci95_pp'] = a['young_minus_aged_gap']['ci95_pp']
            records.append(rec)
            if g in CONTRASTS[ep][primary][1] and d != full:
                changed.append(o['cell'])
    ranges = {}
    for k in CONTRASTS[ep]:
        ests = [r['estimates_pp'][k] for r in records if k in r['estimates_pp']]
        ranges[k] = {'n_deletions': len(ests), 'full_estimate_pp': analyses[ep][k]['estimate_pp'],
                     'min_estimate_pp': min(ests), 'max_estimate_pp': max(ests)}
    out = {'estimate_ranges': ranges,
           'primary_decisions_and_criteria_unchanged_at_every_deletion': not changed,
           'deletions_changing_any_decision_or_criterion': changed,
           'records': records}
    if ep == 'fibre':
        out['fibre_gap_positive_at_every_deletion'] = all(
            r['decisions']['finite']['criteria']['fibre_gap_positive'] for r in records)
        out['fibre_gap_ci95_lower_above_0_at_every_deletion'] = all(
            r['decisions']['population']['criteria']['fibre_gap_ci95_lower_above_0'] is True for r in records)
    return out


def holm(p):
    adj, running = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        adj[k] = running
    return adj


def main():
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    script = Path(__file__).resolve()
    repo = script.parents[2]
    if not os.environ.get('CLAUDE_PROJECT_DIR'):
        sys.exit('refusing to start: CLAUDE_PROJECT_DIR is unset')
    project = Path(os.environ['CLAUDE_PROJECT_DIR']).resolve()
    cifs_mounted = any(line.split()[4] == str(NAS) and ' - cifs ' in line
                       for line in Path('/proc/self/mountinfo').read_text().splitlines())
    if not cifs_mounted:
        sys.exit(f'production requires the CIFS mount at {NAS}')
    ledger = (repo / LEDGER_REL).resolve(strict=True)
    if project != ledger or not ledger.is_relative_to(NAS):
        sys.exit(f'dispatch ledger {project} differs from the NAS production directory {ledger}')
    out = project / OUTPUT_REL
    if out.parent.resolve(strict=True) != out.parent or out.parent.stat().st_dev != NAS.stat().st_dev:
        sys.exit(f'output directory is outside the mounted production ledger: {out.parent}')
    src = (repo / SOURCE_REL).resolve(strict=True)
    if not src.is_relative_to(NAS) or src.stat().st_dev != NAS.stat().st_dev:
        sys.exit(f'input workbook must reside on the mounted NAS: {src}')
    digest = sha256(src)
    wb = openpyxl.load_workbook(src, data_only=False) if digest == SOURCE_SHA256 else None

    endpoints, analyses = {}, {}
    for ep, spec in ENDPOINTS.items():
        if wb is None:
            endpoints[ep] = {'sheet': spec['sheet'], 'valid': False, 'errors': [
                f'source SHA-256 {digest} does not match registered {SOURCE_SHA256}; workbook not read']}
        else:
            endpoints[ep] = read_endpoint(wb, spec)
        if endpoints[ep]['valid']:
            analyses[ep] = analyze(ep, values(endpoints[ep]))
    dec = decisions(analyses.get('fibre'), analyses.get('matrix'))

    restoration = None
    if 'fibre' in analyses:
        gap = analyses['fibre']['young_minus_aged_gap']
        restoration = ({'value': analyses['fibre']['treated_minus_aged']['estimate_pp'] / gap['estimate_pp'],
                        'unstable_gap_ci95_not_above_0': gap['ci95_pp'] is None or gap['ci95_pp'][0] <= 0,
                        'note': 'descriptive (T - O)/(Y - O); no inference depends on this ratio'}
                       if gap['estimate_pp'] > 0 else
                       {'value': None, 'reason': 'observed Y - O gap is not positive; restoration uninterpretable'})
    margin = None
    if 'matrix' in analyses:
        mgap = analyses['matrix']['aged_minus_young_gap']['estimate_pp']
        ci = analyses['matrix']['M']['ci_simultaneous_pp']
        margin = {'aged_minus_young_gap_pp': mgap, 'worsening_margin_pp': MARGIN_PP,
                  'margin_at_least_abs_observed_gap': MARGIN_PP >= abs(mgap),
                  'M_simultaneous_upper_pp': None if ci is None else ci[1],
                  'M_simultaneous_interval_vs_bound': {f'{b:+g}': side(ci, b) for b in (MARGIN_PP, 0.0, -MARGIN_PP)},
                  'key': SIDE_KEY + ' For M: +5 UPPER_BELOW = large worsening ruled out; +5 LOWER_AT_OR_ABOVE = '
                         'harm-compatible throughout; +0 UPPER_BELOW = any increase excluded; +0 LOWER_AT_OR_ABOVE = '
                         'increase indicated; -5 UPPER_BELOW = decrease of at least 5 pp supported; -5 '
                         'LOWER_AT_OR_ABOVE = decrease beyond 5 pp ruled out. No safety or no-meaningful-worsening '
                         'claim follows.'}

    p = {k: analyses[ep][k]['p_two_sided_vs_null'] for ep, k in (('fibre', 'R'), ('matrix', 'M')) if ep in analyses}
    complete = len(p) == FAMILY and None not in p.values()
    status = 'complete' if all(e['valid'] for e in endpoints.values()) else 'endpoint_invalid'
    results = {
        'experiment': 'exp_151_repair_matrix', 'hypothesis': 'H151A', 'iteration': 151, 'status': status,
        'registered': {'commit': '8aa2d0a', 'pursuit': 'G3AX', 'group_labels': GROUPS,
                       'expected_counts': {ep: s['counts'] for ep, s in ENDPOINTS.items()},
                       'fibre_threshold_um': 32, 'restoration_fraction_target': 0.5, 'worsening_margin_pp': MARGIN_PP,
                       'alpha': ALPHA, 'primary_family': ['R', 'M'], 'primary_interval_confidence': SIMULTANEOUS,
                       'ordinary_interval_confidence': 0.95, 'side_key': SIDE_KEY},
        'provenance': {
            'script': str(script), 'script_sha256': sha256(script),
            'registration_sha256': {n: sha256(script.parent / n) if (script.parent / n).is_file() else 'MISSING'
                                    for n in ('brief.md', 'design.yaml')},
            'repo_root': str(repo), 'claude_project_dir': str(project), 'output': str(out),
            'nas_mount': str(NAS), 'nas_is_mount': True,
            'production_ledger_resolved': str(ledger), 'production_ledger_exists': ledger.exists(),
            'source': {'path': SOURCE_REL, 'resolved': str(src), 'bytes': src.stat().st_size,
                       'sha256_expected': SOURCE_SHA256, 'sha256_observed': digest,
                       'sha256_match': digest == SOURCE_SHA256},
            'environment': {'python': sys.version.split()[0], 'executable': sys.executable,
                            'platform': platform.platform(), 'scipy': scipy.__version__,
                            'openpyxl': openpyxl.__version__, 'argv': sys.argv, 'cwd': os.getcwd(),
                            'started_utc': started},
            'compute': {'provider': 'local', 'cpu': 1, 'gpu': None, 'stochastic': False, 'seeds': []},
        },
        'endpoints': endpoints,
        'contrasts': {ep: analyses.get(ep) for ep in ENDPOINTS},
        'fibre_restoration_fraction': restoration,
        'matrix_margin_context': margin,
        'boundary_null_tests': {
            'nulls_pp': {'R': 0.0, 'M': MARGIN_PP}, 'p_two_sided_unadjusted': p,
            'p_holm': holm(p) if complete else None,
            'note': 'supplementary; Holm over the two-member primary family; withheld unless both p-values exist; '
                    'no project-wide error guarantee'},
        'decisions': dec,
        'leave_one_out': {ep: leave_one_out(ep, endpoints[ep]['observations'], analyses, dec)
                          if ep in analyses else None for ep in ENDPOINTS},
        'notes': [
            'Intervals condition on independent mice within and across arms and comparable young-reference '
            'processing; cage clustering, blinding, cage-to-animal linkage and across-panel animal IDs are unverified.',
            'Panels O and K have unequal counts and no shared key: no joint per-animal statistic; Bonferroni '
            'permits dependence between panels; cells, fibres and panels are never pooled into extra mice.',
            'A NOT_MET finite result alone does not refute the population hypothesis; no claim about human '
            'efficacy, force, collagen mass or same-animal change follows from these tissue fractions.',
            'Leave-one-out values are influence ranges, not confidence intervals.',
        ],
    }

    text = json.dumps({'exp_151_repair_matrix': results}, indent=2, allow_nan=False) + '\n'  # strict JSON; raises on NaN/inf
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
    print(json.dumps({'results': str(out), 'status': status, 'finite': dec['finite']['label'],
                      'population': dec['population']['label'],
                      'errors': {ep: e['errors'] for ep, e in endpoints.items() if e['errors']}}))
    return 0 if status == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())
