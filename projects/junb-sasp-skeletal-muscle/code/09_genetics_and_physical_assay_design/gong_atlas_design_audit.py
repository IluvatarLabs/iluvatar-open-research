#!/usr/bin/env python3
"""exp_078_gong_design: pinned public-record reconciliation and exhaustive untied
donor-rank enumeration for Gong et al. (DOI 10.1111/acel.70485, HRA009010).
"""

import hashlib
import io
import itertools
import json
import math
import os
import platform
import re
import resource
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import lxml
import lxml.html
import numpy
import pandas as pd
import scipy
import yaml
from scipy.stats import mannwhitneyu

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = '<DATA_ROOT>'
EXP = 'exp_078_gong_design'
PREREG = 'd00a76e7c05a4993d00cdad266809e796b79d141'
PUBLISHED_OLD_AGES = [99, 101]  # brief.md: "Use the published older-group ages of 99–101."
LABEL = re.compile(r'(ADULT|OLD)\d+')  # brief.md: Table 1 membership follows its published labels
GROUPS = ('ADULT', 'OLD')  # source labels for the design's adult and older groups
# Two-tier Table 1 headers. Bounds: each SPPB component 0-4, total 0-12
# (Guralnik et al. 1994, J Gerontol 49:M85, doi:10.1093/geronj/49.2.M85).
SPPB = {'SPPB score / Total score': 12, 'SPPB score / Walk speed subscore': 4,
        'SPPB score / Chair stand subscore': 4, 'SPPB score / Balance subscore': 4}
DESIGN, RECEIPTS, COMPONENTS, ERRORS, CARRY = {}, {}, {}, [], {}


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def on_nas(path):
    """Resolve path; refuse unless its effective mount is the live CIFS NAS."""
    real = path.resolve(strict=True)
    mounts = [line.split()[1:3] for line in Path('/proc/self/mounts').read_text().splitlines()]
    # Longest containing mount point; for one point the last entry is live (autofs, then cifs).
    point, fstype = sorted((m for m in mounts if real.is_relative_to(m[0])), key=lambda m: len(m[0]))[-1]
    if point != NAS or fstype not in ('cifs', 'smb3'):
        raise RuntimeError(f'REFUSED: {real} is on {point} ({fstype}), not the CIFS mount {NAS}')
    return real


def load(key):
    spec = DESIGN['inputs'][key]
    path = on_nas(ROOT / spec['path'])
    data = path.read_bytes()
    RECEIPTS[key] = {'path': spec['path'], 'resolved': str(path), 'bytes': len(data),
                     'sha256': sha256(data), 'expected_sha256': spec['sha256']}
    if RECEIPTS[key]['sha256'] != spec['sha256']:
        raise ValueError(f'{key}: SHA-256 differs from the design.yaml pin')
    return data


def run(name, fn, *deps):
    """Run one named component; a failure is recorded and never hides the others."""
    missing = [d for d in deps if d not in CARRY]
    if missing:
        COMPONENTS[name] = {'status': 'unassessable', 'failed_dependencies': missing}
        return
    try:
        public, CARRY[name] = fn(*(CARRY[d] for d in deps))
        COMPONENTS[name] = {'status': 'completed', **public}
    except Exception as exc:
        COMPONENTS[name] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
        ERRORS.append({'component': name, 'traceback': traceback.format_exc()})


def strict_json(raw):
    def pairs(items):
        keys = [key for key, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError(f'duplicate JSON keys {sorted(k for k, n in Counter(keys).items() if n > 1)}')
        return dict(items)
    return json.loads(raw, object_pairs_hook=pairs)


def unique(values, what):
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f'{what} is not a list of strings')
    if len(set(values)) != len(values):
        raise ValueError(f'duplicate {what}')
    return set(values)


def integral(value, column, hi=None):
    """Return a non-negative integer cell or fail; the message never echoes the cell."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or number != int(number) or number < 0 or (hi is not None and number > hi):
        raise ValueError(f'invalid Table 1 value in column {column!r}')
    return int(number)


def span(values):
    if not values:
        raise ValueError('empty Table 1 group')
    return [min(values), max(values)]


def overlap(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return [lo, hi] if lo <= hi else None


def page(raw, db):
    """Records of one complete NGDC search page, with schema and identity checks."""
    doc = strict_json(raw)
    result, data = doc['result'], doc['result']['data']
    records = data['data']
    if doc['code'] != '200' or data['error'] is not None:
        raise ValueError(f'{db}: unsuccessful response')
    if result['start'] != 0 or not data['recordsTotal'] == data['recordsFiltered'] == len(records):
        raise ValueError(f'{db}: incomplete page (start {result["start"]}, total {data["recordsTotal"]}, '
                         f'filtered {data["recordsFiltered"]}, returned {len(records)})')
    if any(r['dbId'] != db or r['attrs']['Accession'] != r['id'] for r in records):
        raise ValueError(f'{db}: record identity fields disagree')
    return records


def article_table():
    doc = lxml.html.fromstring(load('article'))
    tables = doc.xpath('//section[@id=$id]//table', id=DESIGN['article_table'])
    if len(tables) != 1:
        raise ValueError(f'expected one table in {DESIGN["article_table"]}, found {len(tables)}')
    frame = pd.read_html(io.StringIO(lxml.html.tostring(tables[0], encoding='unicode', with_tail=False)))[0]
    frame.columns = [' / '.join(dict.fromkeys(str(level).strip() for level in col)) for col in frame.columns]
    absent = [c for c in ['Group', 'Age', *SPPB] if c not in frame.columns]
    if absent or frame.columns.duplicated().any():
        raise ValueError(f'Table 1 schema: missing {absent} or duplicate headers')
    labels = [str(label) for label in frame['Group']]
    unique(labels, 'Table 1 labels')
    matches = [LABEL.fullmatch(label) for label in labels]
    if not all(matches):
        raise ValueError('Table 1 label outside the published ADULTn/OLDn pattern')
    rows = [{'label': labels[i], 'group': matches[i][1], 'age': integral(frame.at[i, 'Age'], 'Age'),
             'sppb': [integral(frame.at[i, c], c, hi) for c, hi in SPPB.items()]} for i in range(len(frame))]
    ages = {g: span([r['age'] for r in rows if r['group'] == g]) for g in GROUPS}
    counts = [sum(r['group'] == g for r in rows) for g in GROUPS]
    return {'table_id': DESIGN['article_table'], 'rows': len(rows),
            'groups': {g: {'n': n, 'age_range': ages[g]} for g, n in zip(GROUPS, counts)},
            'age_range_overlap': overlap(*ages.values()),
            'counts_match_registered_full_layout': counts == DESIGN['adult_older_counts'][0],
            'old_age_range_matches_published': ages['OLD'] == PUBLISHED_OLD_AGES,
            'accession_mentions_in_article_text': doc.text_content().count(DESIGN['accession'])}, rows


def functional_ranges(rows):
    disagree = sum(r['sppb'][0] != sum(r['sppb'][1:]) for r in rows)
    if disagree:
        raise ValueError(f'SPPB total differs from its three subscores in {disagree} of {len(rows)} rows')
    totals = {g: span([r['sppb'][0] for r in rows if r['group'] == g]) for g in GROUPS}
    return {'sppb_sum_check': {'rows': len(rows), 'agreeing': len(rows)}, 'sppb_total_range': totals,
            'sppb_total_range_overlap': overlap(*totals.values()),
            'scope': 'published group ranges only; no causal or diagnostic claim'}, None


def hra():
    records = page(load('hra'), 'hra')
    if len(records) != 1 or records[0]['id'] != DESIGN['accession']:
        raise ValueError('archive search did not return exactly the registered accession')
    attrs = records[0]['attrs']
    samples = unique(attrs['bioSample Accession'], 'archive BioSample accessions')
    return {'record_id': records[0]['id'], 'bioproject': attrs['bioProject Accession'],
            'biosample_list_length': len(samples), 'attribute_keys': sorted(attrs)}, \
        {'project': attrs['bioProject Accession'], 'samples': samples}


def bioproject():
    records = page(load('bioproject'), 'bioproject')
    if len(records) != 1 or records[0]['id'] != DESIGN['project']:
        raise ValueError('BioProject search did not return exactly the registered project')
    attrs = records[0]['attrs']
    preview = unique(attrs['SamplesAcc'], 'BioProject SamplesAcc preview')
    return {'record_id': records[0]['id'], 'samples_preview_length': len(preview), 'more_flag': attrs.get('More'),
            'role': 'preview only; never used as catalog membership', 'attribute_keys': sorted(attrs)}, preview


def biosample():
    records = page(load('biosample'), 'biosample')
    ids = unique([r['id'] for r in records], 'BioSample accessions')
    names = [r['attrs']['SampleName'] for r in records]
    mismatch = sorted(r['id'] for r in records if r['attrs']['BioProject'] != DESIGN['project'])
    return {'records': len(records), 'role': 'complete returned page; catalog membership',
            'project_backlink_mismatches': mismatch,
            'catalog_description_counts': dict(Counter(r['description'] for r in records)),
            'sample_names': len(names), 'distinct_sample_names': len(set(names)),
            'attribute_keys': sorted(set().union(*(r['attrs'] for r in records)))}, \
        {'ids': ids, 'names': set(names), 'mismatch': mismatch}


def accession_reconciliation(archive, samples):
    only_archive, only_biosample = sorted(archive['samples'] - samples['ids']), sorted(samples['ids'] - archive['samples'])
    public = {'archive_list': len(archive['samples']), 'biosample_page': len(samples['ids']),
              'shared': len(archive['samples'] & samples['ids']),
              'only_in_archive': only_archive, 'only_in_biosample': only_biosample,
              'archive_project_is_registered': archive['project'] == DESIGN['project'],
              'biosample_backlinks_agree': not samples['mismatch']}
    agree = not only_archive and not only_biosample and public['archive_project_is_registered'] \
        and public['biosample_backlinks_agree']
    return public, agree


def preview_coverage(preview, samples):
    return {'numerator': len(preview & samples['ids']), 'numerator_source': 'BioProject SamplesAcc preview',
            'denominator': len(samples['ids']), 'denominator_source': 'complete BioSample page',
            'preview_not_in_biosample': sorted(preview - samples['ids'])}, None


def label_comparison(rows, samples):
    labels = {r['label'] for r in rows}
    return {'table_labels': len(labels), 'catalog_sample_names': len(samples['names']),
            'exact_literal_matches': len(labels & samples['names']),
            'method': 'exact string equality; no normalization, fuzzy matching, or inference from age, rank or row order',
            'note': 'any match is only a candidate pending documented molecular identity'}, None


def fraction(x):
    return {'exact': str(x), 'value': float(x)}


def layout(adult, older):
    """Exhaustive untied rank enumeration; U = older rank sum - older(older+1)/2."""
    if not all(isinstance(n, int) and n > 0 for n in (adult, older)):
        raise ValueError(f'invalid layout {adult}:{older}')
    n, top, total = adult + older, adult * older, math.comb(adult + older, older)
    counts = Counter(sum(c) - older * (older + 1) // 2 for c in itertools.combinations(range(1, n + 1), older))
    if sum(counts.values()) != total or min(counts) != 0 or max(counts) != top:
        raise ValueError(f'{adult}:{older}: enumeration disagrees with C({n},{older}) or the U range')
    if any(counts[u] != counts[top - u] for u in counts):
        raise ValueError(f'{adult}:{older}: U distribution is not symmetric')
    support = sorted(counts)
    below = dict(zip(support, itertools.accumulate(counts[u] for u in support)))  # count of U <= u
    p = {u: min(Fraction(1), Fraction(2 * min(below[u], total - below[u] + counts[u]), total)) for u in support}
    distinct = sorted(set(p.values()))
    one_sided = Fraction(counts[top], total)  # P(U >= adult*older), older ranks higher, fixed in advance
    crossing = {}
    for t in DESIGN['thresholds']:
        level = Fraction(str(t))
        if not 0 < level < 1:
            raise ValueError(f'invalid threshold {t}')
        hits = [u for u in support if p[u] <= level]
        crossing[str(t)] = {'u_values': hits, 'assignments': sum(counts[u] for u in hits), 'attainable': bool(hits)}
    # Independent check: SciPy's exact Mann-Whitney test on completely separated abstract ranks.
    high, low = list(range(adult + 1, n + 1)), list(range(1, adult + 1))
    lowest, rest = list(range(1, older + 1)), list(range(older + 1, n + 1))
    scipy_check = {}
    for key, x, y, alt, u, prob in [('older_highest_two_sided', high, low, 'two-sided', top, p[top]),
                                    ('older_lowest_two_sided', lowest, rest, 'two-sided', 0, p[0]),
                                    ('older_highest_greater', high, low, 'greater', top, one_sided)]:
        res = mannwhitneyu(x, y, alternative=alt, method='exact')
        scipy_check[key] = {'statistic': float(res.statistic), 'p': float(res.pvalue)}
        if res.statistic != u or not math.isclose(res.pvalue, float(prob), rel_tol=1e-12):
            raise ValueError(f'{adult}:{older} {key}: SciPy U={res.statistic}, p={res.pvalue} '
                             f'vs enumeration U={u}, p={float(prob)}')
    return {'adult': adult, 'older': older, 'assignments': sum(counts.values()), 'binomial_coefficient': total,
            'u_range': [0, top], 'u_symmetric': True, 'u_counts': {str(u): counts[u] for u in support},
            'min_two_sided_p': fraction(distinct[0]),
            'next_two_sided_p': fraction(distinct[1]) if len(distinct) > 1 else None,
            'thresholds': crossing,
            'smallest_one_sided_p': {**fraction(one_sided), 'direction':
                                     'older ranks higher, fixed in advance; identical for the opposite direction by symmetry'},
            'scipy_exact_check': scipy_check}, crossing


def decisions():
    status = {name: c['status'] for name, c in COMPONENTS.items()}
    nominal, familywise = (str(t) for t in DESIGN['thresholds'])  # brief: 0.05 nominal; 0.025 Bonferroni, two endpoints
    full, *losses = [f'rank_design_adult{a}_older{o}' for a, o in DESIGN['adult_older_counts']]

    def attainable(key, level):
        return CARRY[key][level]['attainable'] if status.get(key) == 'completed' else None

    loss = [attainable(k, nominal) for k in losses]
    article = COMPONENTS['article_table']
    return {
        'accession_reconciliation': 'withheld' if status['accession_reconciliation'] != 'completed'
        else 'supported at accession level' if CARRY['accession_reconciliation']
        else 'qualified: see set differences and project backlinks',
        'molecular_file_to_donor_group': 'unresolved by the inspected artifacts',
        'participant_row_crosswalk': 'unresolved by the inspected artifacts',
        'crosswalk_basis': 'a crosswalk needs a source explicitly linking molecular files or cells to samples and '
                           'participants; equal counts, similar ages, or exact label matches do not establish it',
        'access_class': 'not established by the inspected artifacts (attribute keys listed per component)',
        'nominal_feasible': attainable(full, nominal),
        'loss_tolerant': None if None in loss else all(loss),
        'multiplicity_feasible': attainable(full, familywise),
        'full_layout_matches_table1': article.get('counts_match_registered_full_layout')
        if article['status'] == 'completed' else None,
        'rank_scope': 'planned untied design under an exchangeable null; ties, missing donors or processing '
                      'strata in observed data need a different test; no molecular age effect is assessed',
    }


def publish(out, payload):
    data = (json.dumps(payload, indent=2, allow_nan=False) + '\n').encode()
    staged, final = out / '.results.json.tmp', out / 'results.json'
    with staged.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staged, final)
    if final.read_bytes() != data:
        raise RuntimeError(f'published {final} differs from the staged bytes')
    return sha256(data)


def main():
    started, clock = utc(), time.perf_counter()
    out = on_nas(BATCH / 'run')  # refuse to start unless output lies on the live CIFS NAS
    if not out.is_dir():
        raise RuntimeError(f'REFUSED: {out} is not a directory')
    design_bytes = (BATCH / 'design.yaml').read_bytes()
    DESIGN.update(yaml.safe_load(design_bytes))
    if DESIGN['experiments'][0]['id'] != EXP:
        raise RuntimeError('design.yaml does not register this experiment')

    run('article_table', article_table)
    run('functional_ranges', functional_ranges, 'article_table')
    run('hra', hra)
    run('bioproject', bioproject)
    run('biosample', biosample)
    run('accession_reconciliation', accession_reconciliation, 'hra', 'biosample')
    run('bioproject_preview_coverage', preview_coverage, 'bioproject', 'biosample')
    run('label_comparison', label_comparison, 'article_table', 'biosample')
    for a, o in DESIGN['adult_older_counts']:
        run(f'rank_design_adult{a}_older{o}', lambda: layout(a, o))

    report = {
        'experiment_id': EXP, 'iteration': DESIGN['iteration'], 'batch': DESIGN['batch'],
        'status': 'completed' if all(c['status'] == 'completed' for c in COMPONENTS.values()) else 'partial_failure',
        'method': DESIGN['experiments'][0]['method'], 'scope': DESIGN['scientific_data_scope'],
        'seeds': DESIGN['seeds'], 'runs': 1,
        'rank_definition': {'u': 'older-group rank sum minus older(older+1)/2 over ranks 1..N, no ties',
                            'two_sided': DESIGN['two_sided'], 'sensitivity': DESIGN['sensitivity']},
        'inputs': RECEIPTS, 'components': COMPONENTS, 'decisions': decisions(), 'errors': ERRORS,
        'interpretation_limits': [
            'Group summaries derive from the published Table 1 labels; no row-level value is published.',
            'Catalog descriptions are literal and are not mapped onto the paper groups.',
            'Rank results are design arithmetic on abstract ranks, not observations, biological p-values, power or CIs.',
            'A missing molecular link is an evidence limit, not zero biological signal.'],
        'provenance': {'preregistration_commit': PREREG, 'script_sha256': sha256(Path(__file__).read_bytes()),
                       'brief_sha256': sha256((BATCH / 'brief.md').read_bytes()),
                       'design_sha256': sha256(design_bytes), 'results_path': str(out / 'results.json')},
        'environment': {
            'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(),
            'packages_used': {'scipy': scipy.__version__, 'numpy': numpy.__version__, 'pandas': pd.__version__,
                              'lxml': lxml.__version__, 'pyyaml': yaml.__version__},
            'provider': DESIGN['provider'], 'registered_cpu': DESIGN['cpu'],
            'cpu_affinity': len(os.sched_getaffinity(0)), 'gpu': 'not used', 'cuda': 'not used',
            'command': [sys.executable, *sys.argv], 'cwd': os.getcwd(), 'started_utc': started,
            'finished_utc': utc(), 'elapsed_seconds': time.perf_counter() - clock,
            'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
    }
    digest = publish(out, {EXP: report})
    print(json.dumps({'status': report['status'], 'results': str(out / 'results.json'), 'sha256': digest,
                      'components': {name: c['status'] for name, c in COMPONENTS.items()}}))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
