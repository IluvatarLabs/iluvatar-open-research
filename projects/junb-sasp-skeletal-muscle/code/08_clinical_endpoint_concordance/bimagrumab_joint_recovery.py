"""H169A dual mass/gait recovery in the reported NCT02333331 SPPB subgroup.

Protocol: experiments/batch_169/brief.md (MEASUREMENT, FULL-COHORT SENSITIVITY, DECISION RULE).
Source: Rooks et al. 2020 [doi:10.1001/jamanetworkopen.2020.20836], NCBI BioC full text.
Every contrast is bimagrumab (active) minus placebo. Retrospective, descriptive, deterministic.
"""
import pathlib
import re
import xml.etree.ElementTree as ET

from statsmodels.stats.proportion import confint_proportions_2indep

ALPHA = 0.05  # design.yaml alpha
THRESHOLDS = (0.0, 0.10)  # brief.md: direction, and the operational 10-point magnitude (no published clinical minimum)
FULL_ARMS = {'active': 113, 'placebo': 67}  # randomized arms; must equal the article's own statement below
ENDPOINTS = {  # each endpoint is a union of the four mutually exclusive cells
    'both': ('both',),
    'gait': ('gait_only', 'both'),
    'mass': ('mass_only', 'both'),
    'either': ('gait_only', 'mass_only', 'both'),
    'exactly_one': ('gait_only', 'mass_only'),
}
UNITS = {
    'count': 'participants',
    'proportion': 'count / n within one arm of the reported subgroup (0-1)',
    'risk_difference': 'active minus placebo proportion; x100 = percentage points',
    'ci95': 'two-sided nominal 95% Newcombe hybrid Wilson score interval (statsmodels '
            'confint_proportions_2indep, compare="diff", method="newcomb"), conditional on the reported subgroup',
    'position': "per threshold: 'above' = lower limit > threshold, 'below' = upper limit < threshold, "
                "else 'contains'",
}


def _rx(pattern):
    # Each space in the quoted source sentence matches any whitespace run (line breaks, NBSP).
    return re.compile(pattern.replace(' ', r'\s+'))


SUBGROUP = _rx(r'In a subgroup of the sample with baseline SPPB scores fewer than 9 points, '
               r'(\d+) of (\d+) participants \((\d+\.\d)%\) in the bimagrumab group and '
               r'(\d+) of (\d+) participants \((\d+\.\d)%\) in the placebo group '
               r'no longer met the criteria for sarcopenia at the end of the study\.')
CATEGORIES = _rx(r'\(improved gait speed: (\d+) participants; improved ASMI: (\d+) participants; '
                 r'or improved ASMI and gait speed: (\d+) participants\)\. More participants who received '
                 r'the placebo improved on gait speed \((\d+) participants\) compared with ASMI '
                 r'\((\d+) participants\) or both \((\d+) participants?\)\.')
RANDOMIZED = _rx(r'(\d+) randomized to bimagrumab and (\d+) randomized to placebo')


def _position(lo, hi):
    return {f'{t:.2f}': 'above' if lo > t else 'below' if hi < t else 'contains' for t in THRESHOLDS}


def measure(sources: pathlib.Path) -> dict:
    root = ET.parse(sources / 'community-bioc.xml').getroot()
    hits = [(doc, p.findtext('text')) for doc in root.iter('document') for p in doc.iter('passage')
            if SUBGROUP.match(p.findtext('text') or '')]
    if len(hits) != 1:
        raise ValueError(f'expected exactly one subgroup passage, found {len(hits)}')
    doc, text = hits[0]
    head = SUBGROUP.match(text)
    tail = list(CATEGORIES.finditer(text, head.end()))
    if len(tail) != 1:
        raise ValueError(f'expected one category sentence after the subgroup sentence, found {len(tail)}')
    randomized = [m for p in doc.iter('passage') for m in RANDOMIZED.finditer(p.findtext('text') or '')]
    if {tuple(map(int, m.groups())) for m in randomized} != {(FULL_ARMS['active'], FULL_ARMS['placebo'])}:
        raise ValueError(f'article randomization statements {[m.group(0) for m in randomized]} != {FULL_ARMS}')

    h, t = head.groups(), tail[0].groups()
    cells = {}
    for k, arm in enumerate(('active', 'placebo')):
        either, n, pct = int(h[3 * k]), int(h[3 * k + 1]), float(h[3 * k + 2])
        gait_only, mass_only, both = map(int, t[3 * k:3 * k + 3])
        # The three printed exclusive categories must sum to the printed union; the percentage is printed to
        # one decimal, so it may differ from 100*either/n by at most half its last digit.
        if (gait_only + mass_only + both != either or not either <= n <= FULL_ARMS[arm]
                or abs(100 * either / n - pct) > 0.05 + 1e-9):
            raise ValueError(f'{arm}: {gait_only}+{mass_only}+{both} vs {either}/{n} ({pct}%), '
                             f'{FULL_ARMS[arm]} randomized')
        cells[arm] = {'n': n, 'both': both, 'gait_only': gait_only, 'mass_only': mass_only, 'neither': n - either}

    endpoints = {}
    for name, keys in ENDPOINTS.items():
        x = {a: sum(c[k] for k in keys) for a, c in cells.items()}
        arms = {a: {'count': x[a], 'n': cells[a]['n'], 'proportion': x[a] / cells[a]['n']} for a in x}
        lo, hi = (float(v) for v in confint_proportions_2indep(
            x['active'], cells['active']['n'], x['placebo'], cells['placebo']['n'],
            compare='diff', method='newcomb', alpha=ALPHA))
        endpoints[name] = {'role': 'primary' if name == 'both' else 'secondary_descriptive', **arms,
                           'risk_difference': arms['active']['proportion'] - arms['placebo']['proportion'],
                           'ci95': [lo, hi], 'position': _position(lo, hi)}

    # Per arm, both - either = -exactly_one, so RD(both) - RD(either) = -RD(exactly_one): negate that Newcombe
    # interval and reverse its endpoints instead of combining intervals of overlapping endpoints.
    one = endpoints['exactly_one']
    bme = [-one['ci95'][1], -one['ci95'][0]]

    expected = {a: endpoints['gait'][a]['proportion'] * endpoints['mass'][a]['proportion'] for a in cells}

    unreported = {a: FULL_ARMS[a] - c['n'] for a, c in cells.items()}
    ba, bp = cells['active']['both'], cells['placebo']['both']
    full = [ba / FULL_ARMS['active'] - (bp + unreported['placebo']) / FULL_ARMS['placebo'],
            (ba + unreported['active']) / FULL_ARMS['active'] - bp / FULL_ARMS['placebo']]

    lo, hi = endpoints['both']['ci95']
    pattern = ('positive_lower_above_0.10' if lo > THRESHOLDS[1] else 'positive_sign_only' if lo > 0
               else 'negative_upper_at_or_below_0' if hi <= 0 else 'unresolved_includes_0')

    return {
        'units': UNITS,
        'source_document': doc.findtext('id'),
        'source_passage_offset': next(p.findtext('offset') for p in doc.iter('passage') if p.findtext('text') == text),
        'cells': cells,
        'endpoints': endpoints,
        'both_minus_either': {'definition': 'RD(both) - RD(either) = -RD(exactly_one)',
                              'estimate': -one['risk_difference'], 'ci95': bme, 'position': _position(*bme)},
        'independence': {
            'expected_both': expected,
            'expected_both_difference': expected['active'] - expected['placebo'],
            'observed_minus_expected': {a: endpoints['both'][a]['proportion'] - expected[a] for a in cells},
        },
        'full_cohort_both': {
            'randomized': FULL_ARMS, 'unreported': unreported, 'risk_difference_range': full,
            'position': _position(*full),
            'basis': 'sharp extrema if every randomized participant outside the printed table may take either '
                     'dual status; identification limits, not estimates of omitted outcomes',
        },
        'primary': {'endpoint': 'both', 'pattern': pattern},
    }
