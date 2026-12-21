#!/usr/bin/env python3
"""batch_085: country-specific approximate intervals for the endothelial JUNB comparison (exp_085_country_intervals).

Implements experiments/batch_085/brief.md and design.yaml as registered.

  historical the unique HLMA_Vascular / JUNB row of experiments/batch_051/f1_confound_analysis.csv (SHA-256 locked);
              within_China and within_Spain rho with their own n; interval calculated here as
              tanh(atanh(rho) +/- 1.96/sqrt(n - 3)) (Pearson-variance Fisher-z on Spearman rho, as batch_083 run.py
              lines 208-209). The CSV's ci_95_raw is the pooled interval and is not used.
  older matched_nuclei, matched_nuclei_China and matched_nuclei_Spain of experiments/batch_084/results.json
              (SHA-256 locked); rho, N, nuclei (snRNA rows) and ci95 carried forward without refitting.
  check before rounding: China lower > 0 and Spain lower <= 0 <= upper -> positive_pattern; any other valid
              combination -> reporting_discrepancy; any failed source or invalid entry -> uninterpretable.
"""

import csv
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'experiments' / 'batch_085'
NAS = '<DATA_ROOT>'
EXP = 'exp_085_country_intervals'
REGISTRATION = '822381118a54dfd3e91d300aa737c40e403a4c2b'
Z95 = 1.96                                             # brief.md MEASUREMENT
OLDER_EXP = 'exp_084_older_endothelium'
OLDER_COUNTRY = {'matched_nuclei': {'China': 7, 'Spain': 6},  # design.yaml older.fits; brief EFFECTIVE N
                 'matched_nuclei_China': {'China': 7}, 'matched_nuclei_Spain': {'Spain': 6}}
INTERVAL = ('approximate: tanh(atanh(rho) +/- 1.96/sqrt(n - 3)), the Pearson Fisher-z standard error applied to '
            'Spearman rho; coverage uncalibrated for small samples and ties')
SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


class Invalid(Exception):
    """Scientific input fails a registered validity condition: the comparison is uninterpretable."""


def require(cond, msg):
    if not cond:
        raise Invalid(msg)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def on_nas(path):
    """Resolve path; refuse unless its effective mount is the live CIFS NAS (as batch_083 run.py on_nas)."""
    real = path.resolve(strict=True)
    mounts = [line.split()[1:3] for line in Path('/proc/self/mounts').read_text().splitlines()]
    point, fstype = sorted((m for m in mounts if real.is_relative_to(m[0])), key=lambda m: len(m[0]))[-1]
    if point != NAS or fstype not in ('cifs', 'smb3'):
        raise SystemExit(f'REFUSED: {real} is on {point} ({fstype}), not the CIFS mount {NAS}')
    return real


def atomic_write(path, data):
    """Stage beside the target, fsync, rename, then confirm the published bytes."""
    staged = path.with_name(f'.{path.name}.tmp')
    with staged.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(staged, path)
    if path.read_bytes() != data:
        raise RuntimeError(f'published {path} differs from the staged bytes')
    return sha256(data)


def read_locked(rel, expected):
    path = (ROOT / rel).resolve(strict=True)
    data = path.read_bytes()
    digest = sha256(data)
    receipt = {'path': rel, 'resolved': str(path), 'bytes': len(data), 'sha256': digest,
               'expected_sha256': expected, 'match': digest == expected}
    require(receipt['match'], f'{rel} SHA-256 {digest} differs from the registered {expected}')
    return data, receipt


def finite_corr(x, what):
    require(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x), f'{what} is not finite')
    require(abs(x) < 1, f'{what} has |rho| >= 1')
    return float(x)


def ordered(lo, rho, hi, what):
    require(all(math.isfinite(v) for v in (lo, hi)), f'{what} interval is not finite')
    require(-1 < lo < rho < hi < 1, f'{what} interval [{lo}, {hi}] is not ordered around rho {rho}')


def historical(spec, data):
    rows = [r for r in csv.DictReader(io.StringIO(data.decode('utf-8')))
            if all(r.get(k) == v for k, v in spec['row'].items())]
    require(len(rows) == 1, f'{len(rows)} rows match {spec["row"]}; exactly one required')
    row = rows[0]
    require(sum(spec['countries'].values()) == spec['pooled_labels'] and int(row['n']) == spec['pooled_labels'],
            f'pooled n {row["n"]} differs from the registered {spec["pooled_labels"]} labels')
    out = {}
    for country, n_expected in spec['countries'].items():
        what = f'historical {country}'
        n_text, rho_text = row[f'within_{country}_n'], row[f'within_{country}_rho']
        require(n_text.strip().isdigit() and int(n_text) == n_expected,
                f'{what} n {n_text!r} differs from the registered {n_expected}')
        n = int(n_text)
        require(n > 3, f'{what} n {n} <= 3')
        rho = finite_corr(float(rho_text), f'{what} rho')
        z, half = math.atanh(rho), Z95 / math.sqrt(n - 3)
        lo, hi = math.tanh(z - half), math.tanh(z + half)
        ordered(lo, rho, hi, what)
        out[country] = {'source_columns': [f'within_{country}_rho', f'within_{country}_n'], 'rho': rho, 'n': n,
                        'ci95': [lo, hi], 'interval_origin': 'calculated', 'interval': INTERVAL,
                        'excludes_zero': lo > 0 or hi < 0}
    return row, out


def older(spec, data):
    report = json.loads(data)
    require(report.get('status') == 'completed', f'batch_084 status {report.get("status")!r} is not completed')
    fits = report.get(spec['experiment'], {}).get('fits')
    require(isinstance(fits, dict), f'{spec["experiment"]}.fits missing from batch_084 results')
    out = {}
    for name, n_expected in spec['fits'].items():
        f = fits.get(name)
        require(isinstance(f, dict), f'older fit {name} missing')
        require(f.get('status') == 'estimated' and not f.get('blockers'),
                f'older fit {name} status {f.get("status")!r}, blockers {f.get("blockers")}')
        require(f.get('N') == f.get('n_labels') == n_expected,
                f'older fit {name} N {f.get("N")} / n_labels {f.get("n_labels")} differs from registered {n_expected}')
        rows = f.get('contributing_rows', {})
        require(rows.get('scRNA') == 0 and isinstance(rows.get('snRNA'), int) and rows['snRNA'] > 0,
                f'older fit {name} is not nuclear-only: contributing rows {rows}')
        support = {c: v.get('n_labels') for c, v in f.get('country_support', {}).items()}
        require(support == OLDER_COUNTRY[name], f'older fit {name} country support {support} differs')
        rho = finite_corr(f.get('rho'), f'older {name} rho')
        ci = f.get('ci95')
        require(isinstance(ci, list) and len(ci) == 2 and all(isinstance(v, (int, float)) for v in ci),
                f'older fit {name} ci95 {ci!r} is not two numbers')
        ordered(float(ci[0]), rho, float(ci[1]), f'older {name}')
        out[name] = {'source_key': f'{spec["experiment"]}.fits.{name}', 'rho': rho, 'n': n_expected,
                     'nuclei': rows['snRNA'], 'country_support': support, 'ci95': [float(ci[0]), float(ci[1])],
                     'interval_origin': 'carried_forward', 'interval': f.get('interval'),
                     'excludes_zero': ci[0] > 0 or ci[1] < 0}
    return out


def records(hist_spec, hist, old_spec, old, decimals):
    label = {'China': 'Historical all-age China', 'Spain': 'Historical all-age Spain',
             'matched_nuclei': 'Age-confirmed older pooled, nuclei only',
             'matched_nuclei_China': 'Age-confirmed older China, nuclei only',
             'matched_nuclei_Spain': 'Age-confirmed older Spain, nuclei only'}
    out = []
    for key, rec, spec, src in [*((k, v, hist_spec, 'batch_051') for k, v in hist.items()),
                                *((k, v, old_spec, 'batch_084') for k, v in old.items())]:
        out.append({'record': key, 'label': label[key], 'source': src, 'source_path': spec['path'],
                    'source_sha256': spec['sha256'], **rec,
                    'display': {'rho': f'{rec["rho"]:.{decimals}f}',
                                'ci95': [f'{v:.{decimals}f}' for v in rec['ci95']]}})
    return out


def sign_check(hist):
    (c_lo, _), (s_lo, s_hi) = hist['China']['ci95'], hist['Spain']['ci95']
    china, spain = c_lo > 0, s_lo <= 0 <= s_hi
    return {'rule': 'historical China lower > 0 and Spain lower <= 0 <= upper (unrounded)',
            'china_lower_above_zero': china, 'spain_interval_includes_zero': spain,
            'classification': 'positive_pattern' if china and spain else 'reporting_discrepancy',
            'scope': 'retrospective reporting check; no hypothesis support, replication, country or age effect'}


def git(*args):
    p = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else f'UNAVAILABLE: {p.stderr.strip()}'


def main():
    started, clock = utc(), time.perf_counter()
    data_root = on_nas(ROOT / 'data')                    # refuse before any scientific work
    target = (BATCH / 'run').resolve()
    if not target.is_relative_to(data_root):
        raise SystemExit(f'REFUSED: {target} is not under {data_root}')
    target.mkdir(parents=True, exist_ok=True)
    out = on_nas(BATCH / 'run')
    design_bytes, brief_bytes = (BATCH / 'design.yaml').read_bytes(), (BATCH / 'brief.md').read_bytes()
    report = {'iteration': 85, 'experiment_ids': [EXP], 'status': 'incomplete', 'seeds': [], 'runs': 1,
              'provenance': {'registration_commit': REGISTRATION, 'head_at_run': git('rev-parse', 'HEAD'),
                             'script_sha256': SCRIPT_SHA256,
                             'script_git_status': git('status', '--porcelain', '--', 'experiments/batch_085/run.py')
                             or 'clean',
                             'registered_files_git_status': git('status', '--porcelain', '--',
                                                                'experiments/batch_085/brief.md',
                                                                'experiments/batch_085/design.yaml') or 'clean',
                             'sha256': {'brief.md': sha256(brief_bytes), 'design.yaml': sha256(design_bytes)},
                             'results_path': str(out / 'results.json')}}
    exp = {'status': 'incomplete'}
    report[EXP] = exp
    try:
        spec = yaml.safe_load(design_bytes)
        require(spec['experiment_id'] == EXP and spec['iteration'] == 85, 'design.yaml experiment id or iteration')
        hs, ospec = spec['historical'], spec['older']
        exp['inputs'] = {}
        hist_data, exp['inputs']['historical'] = read_locked(hs['path'], hs['sha256'])
        old_data, exp['inputs']['older'] = read_locked(ospec['path'], ospec['sha256'])
        row, hist = historical(hs, hist_data)
        exp['historical_row'] = {k: row[k] for k in ('dataset', 'tf', 'n', 'rho_raw', 'ci_95_raw')}
        exp['historical_row']['ci_95_raw_note'] = 'pooled interval; not a country-specific interval; not used'
        old = older(ospec, old_data)
        exp['records'] = records(hs, hist, ospec, old, spec['display_decimals'])
        exp['reporting_check'] = sign_check(hist)
        exp['status'] = report['status'] = 'completed'
    except Invalid as exc:
        exp['status'] = report['status'] = 'uninterpretable'
        exp['reporting_check'] = {'classification': 'uninterpretable', 'reason': str(exc)}
        report['error'] = {'type': 'Invalid', 'message': str(exc)}
    except Exception as exc:
        exp['status'] = report['status'] = 'technical_failure'
        exp['reporting_check'] = {'classification': 'uninterpretable', 'reason': f'{type(exc).__name__}: {exc}'}
        report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
    report.update(interpretation_limits=[
        'One deterministic run; no seed, tests, p-values, multiplicity, delta test, pooling or age effect.',
        'Pearson-variance Fisher-z applied to Spearman rho; coverage uncalibrated for small samples and ties.',
        'The five estimates overlap within one atlas and are not independent observations.',
        'Historical and older protocols differ in age, modality, panel, endothelial mask and observation floor.'],
        environment={'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(),
                     'packages': {'PyYAML': metadata.version('PyYAML')},
                     'cpu_affinity': sorted(os.sched_getaffinity(0)), 'gpu': 'not used', 'network': 'not used',
                     'command': [sys.executable, *sys.argv], 'cwd': os.getcwd(), 'started_utc': started,
                     'finished_utc': utc(), 'elapsed_seconds': time.perf_counter() - clock})
    data = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    digest = atomic_write(out / 'results.json', data)
    print(json.dumps({'status': report['status'], 'results': str(out / 'results.json'), 'sha256': digest,
                      'reporting_check': exp.get('reporting_check', {}).get('classification')}))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
