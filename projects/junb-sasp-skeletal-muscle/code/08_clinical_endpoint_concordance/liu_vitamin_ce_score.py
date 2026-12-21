"""H170A same-person chair / SMI / IL-6 response in the Liu and Chen V1 workbook: registered scoring only.

Protocol: experiments/batch_170/brief.md (MEASUREMENT, DECISION RULE, UNINTERPRETABLE, Locked numerical and
source definitions) and design.yaml. Published targets: design.yaml published_means, transcribed from Tables 2
and 3 of doi:10.1097/md.0000000000043976 (sources.md).

Interface: score(rows, design) -> JSON-serializable dict.
  rows list of {'id': str, 'group': 'AS' | 'PLA', 'chair': (Decimal pre, Decimal post),
                  'smi': (Decimal pre, Decimal post), 'il6': (Decimal pre, Decimal post)},
         already read, hashed and joined by the loader (sheet/header/ID-set/group agreement are its checks).
  design the parsed design.yaml.

score re-checks only what it can see in rows (types, finiteness, positivity, unique IDs, group labels, arm
counts) and raises before computing anything, because a structural failure precludes the primary outcome and
every derived contrast (brief.md). Every decision uses exact rationals (Fraction of the Decimal cell values);
floats in the output are display values. The only stochastic-free library call is the statsmodels Newcombe
interval. Coded IDs identify boundary, collision and omission diagnostics. Per-omission mean deviations can
reconstruct individual values from the already-public workbook. Keep the detailed result in the NAS stage.
"""
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import statistics

import statsmodels
from statsmodels.stats.proportion import confint_proportions_2indep

__all__ = ['score']

ARMS = ('AS', 'PLA')
OTHER = {'AS': 'PLA', 'PLA': 'AS'}
VARS = ('chair', 'smi', 'il6')
VISITS = ('pre', 'post')
RATES = ('chair', 'smi', 'il6', 'il6_10pct')

DEFINITIONS = {
    'chair': 'post five-rise time <= chair_ratio x baseline + roundoff (equality at the 90% boundary passes)',
    'smi': 'post SMI - baseline > roundoff (ties fail)',
    'il6': 'baseline IL-6 - post > roundoff (ties fail)',
    'il6_10pct': 'post IL-6 <= il6_sensitivity_ratio x baseline + roundoff (descriptive sensitivity only)',
    'joint': 'chair AND smi AND il6; joint_il6_10pct replaces il6 by il6_10pct',
    'difference': 'AS minus PLA fraction of labeled V1 records; exact rational, decided against +0.10 exactly',
    'interval': 'nominal two-sided Newcombe hybrid Wilson interval for the difference (statsmodels '
                'confint_proportions_2indep, independent groups, unadjusted); conditional on independent records '
                'representative of their labeled groups, which is unverified',
    'position': "'above' = lower limit > threshold, 'below' = upper limit < threshold, else 'contains'",
    'quartiles': 'statistics.quantiles(method="inclusive"), i.e. Hyndman-Fan type 7 (numpy default), exact Decimal',
    'tie': '|post - baseline| <= roundoff',
    'publication_match': '|mean - printed mean| <= published_tolerance + roundoff, for all six before/after means',
    'independence_product': 'product of the three component rates in one arm; descriptive reference, not a model',
}


def _q(x):
    """Exact rational. YAML floats go through their shortest repr (11.19 -> '11.19'), matching the print."""
    return Fraction(x) if isinstance(x, (Decimal, Fraction, int)) and not isinstance(x, bool) else Fraction(str(x))


def _exact(fr):
    return {'exact': f'{fr.numerator}/{fr.denominator}', 'value': float(fr)}


def _ratio(num, den):
    return {'count': num, 'n': den, 'rate': num / den if den else None,
            **({} if den else {'note': 'undefined: empty denominator'})}


def _position(lo, hi, t):
    return 'above' if lo > t else 'below' if hi < t else 'contains'


def _validate(rows, design):
    problems = []
    for k, r in enumerate(rows):
        where = f'row {k} (id {r.get("id")!r})'
        if not isinstance(r.get('id'), str) or not r['id']:
            problems.append(f'{where}: id is not a nonempty str')
        if r.get('group') not in ARMS:
            problems.append(f'{where}: group {r.get("group")!r} not in {ARMS}')
        for v in VARS:
            pair = r.get(v)
            if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
                problems.append(f'{where} {v}: expected a (pre, post) pair')
                continue
            for visit, x in zip(VISITS, pair):
                if not isinstance(x, Decimal) or not x.is_finite() or x <= 0:
                    problems.append(f'{where} {v} {visit}: not a finite positive Decimal')
    repeated = sorted(i for i, c in Counter(r.get('id') for r in rows).items() if c > 1)
    if repeated:
        problems.append(f'repeated IDs: {repeated}')
    counts = dict(Counter(r.get('group') for r in rows))
    if counts != dict(design['arms']):
        problems.append(f'arm counts {counts} != registered {dict(design["arms"])}')
    if tuple(design['outcomes']) != VARS:
        problems.append(f'registered outcomes {design["outcomes"]} != {VARS}')
    th = design['thresholds']
    if th['smi_direction'] != 'increase' or th['il6_direction'] != 'decrease':
        problems.append(f'registered directions {th["smi_direction"]}/{th["il6_direction"]} != increase/decrease')
    if int(design['hypothetical_arm_size']) < max(counts.values(), default=0):
        problems.append('hypothetical arm size smaller than an observed arm')
    if problems:
        raise ValueError('structural failure; no outcome or contrast is scored:\n' + '\n'.join(problems))


def _classify(r, chair_ratio, il6_ratio, tol):
    (c0, c1), (s0, s1), (i0, i1) = (tuple(Fraction(x) for x in r[v]) for v in VARS)
    return {
        'chair': c1 - chair_ratio * c0 <= tol,
        'smi': s1 - s0 > tol,
        'il6': i0 - i1 > tol,
        'il6_10pct': i1 - il6_ratio * i0 <= tol,
        'boundary': {'chair_90pct': abs(c1 - chair_ratio * c0) <= tol, 'smi_tie': abs(s1 - s0) <= tol,
                     'il6_tie': abs(i1 - i0) <= tol, 'il6_90pct': abs(i1 - il6_ratio * i0) <= tol},
    }


def _joint(f, il6_key='il6'):
    return f['chair'] and f['smi'] and f[il6_key]


def _describe(values):
    with localcontext() as ctx:
        ctx.prec = 60
        q1, med, q3 = statistics.quantiles(values, n=4, method='inclusive')
        return {'min': str(min(values)), 'q1': str(q1), 'median': str(med), 'q3': str(q3), 'max': str(max(values))}


def _characterize(rs, tol):
    out = {}
    for v in VARS:
        with localcontext() as ctx:
            ctx.prec = 60
            change = [r[v][1] - r[v][0] for r in rs]
        out[v] = {'baseline': _describe([r[v][0] for r in rs]), 'followup': _describe([r[v][1] for r in rs]),
                  'change_post_minus_pre': _describe(change),
                  'change_direction': {'increase': sum(Fraction(d) > tol for d in change),
                                       'decrease': sum(Fraction(d) < -tol for d in change),
                                       'tie': sum(abs(Fraction(d)) <= tol for d in change)}}
    return out


def _counts(rs, cls):
    f = [cls[r['id']] for r in rs]
    return {'n': len(f), **{c: sum(x[c] for x in f) for c in RATES},
            'joint': sum(_joint(x) for x in f), 'joint_il6_10pct': sum(_joint(x, 'il6_10pct') for x in f),
            'patterns': {('+'.join(c for c, b in zip(VARS, bits) if b) or 'none'):
                         sum(tuple(x[c] for c in VARS) == bits for x in f)
                         for bits in product((True, False), repeat=3)}}


def _means(rs):
    return {(v, visit): sum(Fraction(r[v][k]) for r in rs) / len(rs) for v in VARS for k, visit in enumerate(VISITS)}


def _against(means, targets, tol):
    dev = {(v, visit): means[(v, visit)] - _q(targets[v][k]) for v in VARS for k, visit in enumerate(VISITS)}
    worst = max(abs(d) for d in dev.values())
    return worst, {'deviation_from_printed': {f'{v}_{visit}': float(d) for (v, visit), d in dev.items()},
                   'max_abs_deviation': float(worst), 'matches_all_six': worst <= tol}


def _newcombe(x1, n1, x2, n2, iv, op):
    lo, hi = (float(b) for b in confint_proportions_2indep(
        x1, n1, x2, n2, method=iv['method'], compare=iv['compare'], alpha=float(iv['alpha'])))
    return {'level': 1 - float(iv['alpha']), 'interval': [lo, hi], 'lower_exceeds_0': lo > 0,
            'includes_0': lo <= 0 <= hi, 'position_vs_0': _position(lo, hi, 0.0),
            'position_vs_0.10': _position(lo, hi, float(op))}


def _classification(rd, ci, op):
    return {'difference': _exact(rd), 'finite_meets_0.10': rd >= op, 'finite_above_0': rd > 0,
            'interval_position_vs_0': ci['position_vs_0'], 'interval_position_vs_0.10': ci['position_vs_0.10']}


def score(rows, design):
    _validate(rows, design)
    iv = design['interval']
    if statsmodels.__version__ != str(iv['version']):
        raise RuntimeError(f'statsmodels {statsmodels.__version__} != registered {iv["version"]}')
    th = design['thresholds']
    tol, op = _q(th['roundoff']), _q(th['operating_difference'])
    chair_ratio, il6_ratio = _q(th['chair_ratio']), _q(th['il6_sensitivity_ratio'])
    match_tol = _q(design['published_tolerance']) + tol
    pub = design['published_means']

    by_arm = {a: [r for r in rows if r['group'] == a] for a in ARMS}
    cls = {r['id']: _classify(r, chair_ratio, il6_ratio, tol) for r in rows}
    cnt = {a: _counts(by_arm[a], cls) for a in ARMS}
    cA, cP = cnt['AS'], cnt['PLA']

    # Primary finite difference, decided exactly; one registered interval.
    rd = Fraction(cA['joint'], cA['n']) - Fraction(cP['joint'], cP['n'])
    ci = _newcombe(cA['joint'], cA['n'], cP['joint'], cP['n'], iv, op)
    rd10 = Fraction(cA['joint_il6_10pct'], cA['n']) - Fraction(cP['joint_il6_10pct'], cP['n'])

    # Per-arm components, eight patterns, chair stratum, independence product.
    arms, products = {}, {}
    for a in ARMS:
        c = cnt[a]
        products[a] = Fraction(c['chair'] * c['smi'] * c['il6'], c['n'] ** 3)
        arms[a] = {
            'n': c['n'],
            'component_rates': {k: _ratio(c[k], c['n']) for k in RATES},
            'joint': _ratio(c['joint'], c['n']),
            'joint_il6_10pct': _ratio(c['joint_il6_10pct'], c['n']),
            'eight_patterns': c['patterns'],
            'joint_among_chair_responders': _ratio(c['joint'], c['chair']),
            'chair_responders_failing_smi_or_il6': _ratio(c['chair'] - c['joint'], c['chair']),
            'independence_product': {'expected_joint_rate': _exact(products[a]),
                                     'observed_minus_product': _exact(Fraction(c['joint'], c['n']) - products[a])},
            'boundary_ids': {b: sorted(r['id'] for r in by_arm[a] if cls[r['id']]['boundary'][b])
                             for b in ('chair_90pct', 'smi_tie', 'il6_tie', 'il6_90pct')},
        }

    # Distinct IDs sharing the complete six-value profile (exact numeric equality, across both arms).
    profiles = {}
    for r in rows:
        profiles.setdefault(tuple(Fraction(x) for v in VARS for x in r[v]), []).append(
            {'id': r['id'], 'group': r['group']})
    collisions = [g for g in profiles.values() if len(g) > 1]

    # Full release means against print, and the label/visit orientation check on them.
    full = {a: _means(by_arm[a]) for a in ARMS}
    release = {a: {'means': {f'{v}_{visit}': float(m) for (v, visit), m in full[a].items()},
                   'against_own_print': _against(full[a], pub[a], match_tol)[1]} for a in ARMS}
    orientation = {}
    for a in ARMS:
        m, own, opp = full[a], pub[a], pub[OTHER[a]]
        arm_wins = {v: abs(m[(v, 'post')] - _q(own[v][1])) < abs(m[(v, 'post')] - _q(opp[v][1])) for v in VARS}
        visit_wins = {v: abs(m[(v, 'pre')] - _q(own[v][0])) < abs(m[(v, 'pre')] - _q(own[v][1])) for v in VARS}
        orientation[a] = {
            'followup_closer_to_own_than_opposite_arm': {'own_label_wins': arm_wins,
                                                        'passes': sum(arm_wins.values()) >= 2},
            'baseline_closer_to_own_baseline_than_own_followup': {'own_label_wins': visit_wins,
                                                                  'passes': sum(visit_wins.values()) >= 2}}
    oriented = all(c['passes'] for o in orientation.values() for c in o.values())

    # Hypothetical 30/30: every single PLA omission, AS fixed.
    as_match = _against(full['AS'], pub['AS'], match_tol)[1]['matches_all_six']
    pla, n_om = by_arm['PLA'], cP['n'] - 1
    omissions, exact = [], []
    for r in pla:
        responder = _joint(cls[r['id']])
        j = cP['joint'] - int(responder)
        rd_i = Fraction(cA['joint'], cA['n']) - Fraction(j, n_om)
        worst, fit = _against(_means([x for x in pla if x is not r]), pub['PLA'], match_tol)
        exact.append((rd_i, j, worst))
        omissions.append({'omitted_id': r['id'], 'omitted_joint_responder': responder, 'pla_joint': j,
                          'difference': float(rd_i), **fit})
    full_cls = _classification(rd, ci, op)
    extremes = []
    for value in sorted({min(e[0] for e in exact), max(e[0] for e in exact)}):
        j = next(e[1] for e in exact if e[0] == value)
        e_ci = _newcombe(cA['joint'], cA['n'], j, n_om, iv, op)
        e_cls = _classification(value, e_ci, op)
        extremes.append({'roles': [k for k, f in (('minimum', min), ('maximum', max))
                                   if value == f(e[0] for e in exact)],
                         'as_joint': cA['joint'], 'as_n': cA['n'], 'pla_joint': j, 'pla_n': n_om,
                         'omissions_attaining': sum(e[0] == value for e in exact), **e_cls, 'newcombe': e_ci,
                         'changes_vs_full_release': {k: e_cls[k] != full_cls[k] for k in e_cls if k != 'difference'}})
    pla_matching = [o['omitted_id'] for o in omissions if o['matches_all_six']]
    closest = min(e[2] for e in exact)
    common = pla_matching if as_match else []

    # Hypothetical 35/35: sharp bounds with every added joint status unknown.
    H = int(design['hypothetical_arm_size'])
    add = {a: H - cnt[a]['n'] for a in ARMS}
    lo35 = Fraction(cA['joint'], H) - Fraction(cP['joint'] + add['PLA'], H)
    hi35 = Fraction(cA['joint'] + add['AS'], H) - Fraction(cP['joint'], H)

    flags = {
        'six_value_collisions': collisions,
        'orientation_passes': oriented,
        'full_release_matches_print': {a: release[a]['against_own_print']['matches_all_six'] for a in ARMS},
        'publication_compatible_30_30_deletions': len(common),
    }
    return {
        'experiment': design['experiment'], 'hypothesis': design['hypothesis'],
        'statsmodels_version': statsmodels.__version__,
        'thresholds': {k: str(v) for k, v in th.items()}, 'published_tolerance': str(design['published_tolerance']),
        'definitions': DEFINITIONS,
        'validation': {'arm_counts': {a: cnt[a]['n'] for a in ARMS}, 'registered_arm_counts': dict(design['arms']),
                       'missing_or_invalid_required_values': 0,
                       'basis': 'score() raises before scoring on any absent, non-Decimal, nonfinite or nonpositive '
                                'value, repeated ID, unknown group or arm-count mismatch'},
        'characterization': {a: _characterize(by_arm[a], tol) for a in ARMS},
        'arms': arms,
        'primary': {'as_joint': cA['joint'], 'as_n': cA['n'], 'pla_joint': cP['joint'], 'pla_n': cP['n'],
                    **full_cls, 'newcombe': ci,
                    'h170a_in_v1': 'supported' if rd >= op else 'refuted',
                    'pattern': 'POSITIVE' if rd >= op else 'NEGATIVE'},
        'il6_10pct_sensitivity': {'difference': _exact(rd10), 'finite_meets_0.10': rd10 >= op,
                                  'role': 'descriptive; chair and SMI definitions fixed'},
        'independence_product_difference': _exact(products['AS'] - products['PLA']),
        'release_means': release,
        'orientation': orientation,
        'omissions_30_30': {
            'as_fixed_matches_all_six': as_match,
            'pla_full_set_matches_all_six': release['PLA']['against_own_print']['matches_all_six'],
            'omissions': omissions,
            'pla_omissions_matching_all_six': pla_matching,
            'common_deletions_matching_both_arms': len(common),
            'closest_pla_max_abs_deviation': float(closest),
            'closest_pla_omitted_ids': [o['omitted_id'] for o, e in zip(omissions, exact) if e[2] == closest],
            'difference_extremes': extremes,
            'basis': 'hypothetical; compatibility with printed means only, identifies no published roster',
        },
        'bounds_35_35': {'added': add, 'difference_range': [_exact(lo35), _exact(hi35)],
                         'position_vs_0': _position(lo35, hi35, 0), 'position_vs_0.10': _position(lo35, hi35, op),
                         'basis': 'sharp extrema if all V1 records are members and every added joint status is '
                                  'unknown; identification limits, not estimates'},
        'flags': flags,
        'interpretation_status': {
            'labeled_record_arithmetic': 'reportable as V1 file arithmetic on labeled records',
            'person_level_interval': ('withheld: distinct IDs share a complete six-value profile' if collisions
                                      else 'conditional on independent records representative of labeled groups '
                                           '(unverified)'),
            'arm_visit_identity': ('uninterpretable: label-orientation check failed; labels not recoded'
                                   if not oriented else 'own-label means closer in >= 2 of 3 variables in every '
                                                        'comparison'),
            'publication_matched_inference': ('barred: no 30/30 single-PLA deletion matches all six printed means '
                                              'in both arms' if not common
                                              else 'compatible deletion(s) exist; compatibility only'),
            'biology': 'records measure no matrix change or clinical adverse event; co-occurring changes may be '
                       'biologically independent',
        },
    }
