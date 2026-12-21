#!/usr/bin/env python3
"""batch_084: age-qualified endothelial JUNB versus the eleven-transcript SASP score (exp_084_older_endothelium).

Implements experiments/batch_084/brief.md and design.yaml as registered.

  frozen code experiments/batch_083/run.py is executed from bytes whose sha256 matches inputs.sha256; its
                  on_nas, read_subset, label_table, correlate (spearman, ties, Fisher-z interval), tally, receipts,
                  verify_manifest, atomic_write and dumps are reused unchanged, so means, dtype order, ties and
                  intervals are those of batch_083.
  sample audit every stored sample label, including labels with zero eligible rows: file age, age_pop, Country,
                  Sex, eligible CapEC/VenEC/ArtEC rows by tech, exact Table 1 Donor rows (MOESM3). Older-eligible =
                  one complete file age in 74-99, age_pop old_pop, one exact Table 1 row whose Age is in 74-99. No
                  label prefix is used. A label with older evidence or missing age evidence that is not eligible is
                  unresolved and blocks every fit it has enough rows to enter; a consistent young_pop label aged
                  15-46 with no Table 1 row is excluded and blocks nothing.
  fits A all_older (>= 10 eligible rows, all rows); B matched_all (>= 10 snRNA rows, all rows);
                  C matched_nuclei (B labels, snRNA rows); C within each stored Country. Spearman of JUNB against
                  the unweighted mean of the eleven gene means, one value per label.
  H084A all three C coefficients estimated and > 0: SUPPORTED; any estimated C coefficient <= 0: REFUTED;
                  otherwise INCONCLUSIVE.
  muscle Table 2 (MOESM4) scRNA-seq and snRNA-seq blocks only (reading stops at snATAC-seq): candidate
                  muscle sets per donor x observed modality. Catalogue membership only; no observation is assigned
                  to a muscle. Table 1 donor-level muscle is kept separately under donor_table.
"""

import hashlib
import os
import platform
import resource
import subprocess
import sys
import time
import types
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / 'experiments' / 'batch_084'
FROZEN = 'experiments/batch_083/run.py'
REGISTRATION = 'e073ab607ec86708a47ffe10a0e35410d00df3ef'
REGISTERED = {'brief.md': '4d3a354a05e388337e42f78dd5f3a9e1f02ca9f6f9b569516f2f840bbc9ad5ee',
              'design.yaml': 'b094910103bf2bc54d2e3ab2dc39588f3851ff619a4015b30b84b5afa0acdcdd',
              'inputs.sha256': 'b9c6e8f7a2b534d899373a8920d87f76f5da5099f14ea0ce47c689fbffae837f'}
EXP = 'exp_084_older_endothelium'
AGE, AGE_POP, SEX, ORIG = 'age', 'age_pop', 'Sex', 'orig.ident'          # verified H5AD obs header
T1_COLUMNS = ('Donor', 'Sex', 'Age', 'Muscle', 'Cohort', 'Data')         # MOESM3 header row
T2_COLUMNS = ('Donor', 'Sample', 'Technical replicate', 'Muscle')        # MOESM4 block header rows
T2_BLOCKS = {'scRNA-seq': 'scRNA', 'snRNA-seq': 'snRNA'}                 # block titles -> stored tech labels
ATTRIBUTION = ('Table 2 catalogue membership: muscles listed for a donor x modality. The H5AD has no muscle field; '
               'neither Country nor orig.ident assigns an observation to a muscle.')
SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def preflight():
    """Refuse unless the registration matches; then execute the frozen 083 runner from its verified bytes."""
    data = {n: (BATCH / n).read_bytes() for n in REGISTERED}
    for name, digest in REGISTERED.items():
        if sha256(data[name]) != digest:
            raise SystemExit(f'REFUSED: experiments/batch_084/{name} differs from registration {REGISTRATION[:7]}')
    manifest = {rel: h for h, rel in (ln.split(maxsplit=1) for ln in data['inputs.sha256'].decode().splitlines()
                                      if ln.strip())}
    src = (ROOT / FROZEN).read_bytes()
    if sha256(src) != manifest.get(FROZEN):
        raise SystemExit(f'REFUSED: {FROZEN} differs from inputs.sha256')
    mod = types.ModuleType('batch_083_run')
    mod.__file__ = str(ROOT / FROZEN)                  # its ROOT resolves to this repository
    exec(compile(src, mod.__file__, 'exec'), mod.__dict__)   # pins 2 threads and CPU affinity before numpy
    mod.BATCH, mod.MANIFEST_SHA256 = BATCH, REGISTERED['inputs.sha256']   # verify_manifest reads the 084 manifest
    return mod, data['design.yaml']


m, DESIGN_BYTES = preflight()
np, pd = m.np, m.pd
import openpyxl  # noqa: E402


# ---------------------------------------------------------------- source tables

def sheet_rows(rel, title):
    path = m.on_nas(ROOT / rel)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        m.require(wb.sheetnames == [title], f'{rel}: sheets {wb.sheetnames}, expected [{title!r}]')
        return [list(r) for r in wb[title].iter_rows(values_only=True)]
    finally:
        wb.close()


def blank(row):
    return all(v is None or (isinstance(v, str) and not v.strip()) for v in row)


def columns(row, names, rel):
    found = {v: j for j, v in enumerate(row) if isinstance(v, str)}
    m.require(all(n in found for n in names), f'{rel}: header {row} lacks one of {names}')
    return {n: found[n] for n in names}


def read_table1(rel):
    rows = sheet_rows(rel, 'Supplementary Table 1')
    head = next((i for i, r in enumerate(rows) if r and r[0] == 'Donor'), None)
    m.require(head is not None, f'{rel}: no Donor header row')
    cols = columns(rows[head], T1_COLUMNS, rel)
    t1 = [{k: r[j] for k, j in cols.items()} for r in rows[head + 1:] if not blank(r)]
    m.require(t1 and all(isinstance(r['Donor'], str) and r['Donor'] for r in t1), f'{rel}: a row lacks a Donor string')
    return t1


def read_table2(rel):
    """scRNA-seq and snRNA-seq library rows; stops at the snATAC-seq block title."""
    blocks, current, cols, stopped = {}, None, None, False
    for r in sheet_rows(rel, 'Supplementary Table 2'):
        title = r[0] if r and all(v is None for v in r[1:]) else None
        if title == 'snATAC-seq':
            stopped = True
            break
        if title in T2_BLOCKS:
            m.require(T2_BLOCKS[title] not in blocks, f'{rel}: duplicate {title} block')
            current, cols = T2_BLOCKS[title], None
            blocks[current] = []
        elif current is not None and not blank(r):
            if cols is None:
                cols = columns(r, T2_COLUMNS, rel)
            else:
                blocks[current].append({k: r[j] for k, j in cols.items()})
    m.require(stopped and set(blocks) == set(T2_BLOCKS.values()) and all(blocks.values()),
              f'{rel}: expected non-empty scRNA-seq and snRNA-seq blocks before snATAC-seq; got {sorted(blocks)}')
    return blocks


# ---------------------------------------------------------------- sample audit

def numeric(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and bool(np.isfinite(v))


def bin_of(v, spec):
    if not numeric(v):
        return None
    for name in ('older', 'younger'):
        lo, hi = spec['age'][f'{name}_years_inclusive']
        if lo <= v <= hi:
            return name
    return 'outside_both'


def single(values):
    """The stored value when every row carries the same non-missing value, else None."""
    t = m.tally(values)
    return next(iter(t)) if len(t) == 1 and '<missing>' not in t else None


def audit(spec, obs, t1):
    old_cat, young_cat = spec['age']['older_category'], spec['age']['younger_category']
    pop_bin = {old_cat: 'older', young_cat: 'younger'}
    sample = obs[spec['group']].astype(object).to_numpy()
    known = ~pd.isna(sample)
    selected = obs[m.ANNOTATION].isin(spec['annotations']).to_numpy(dtype=bool)
    tech = obs[spec['technology_field']].astype(object).to_numpy()
    age = obs[AGE].to_numpy(dtype=np.float64)
    col = {c: obs[c].astype(object).to_numpy() for c in (AGE_POP, spec['country_field'], SEX, ORIG)}
    order = [str(v) for v in pd.unique(sample[selected & known])]          # batch_083 order: first selected row
    order += [str(v) for v in pd.unique(sample[known]) if str(v) not in order]
    field = obs[spec['group']]
    if isinstance(field.dtype, pd.CategoricalDtype):
        order += [str(c) for c in field.cat.categories if str(c) not in order]
    by_donor = {}
    for r in t1:
        by_donor.setdefault(r['Donor'], []).append(r)

    labels, rows = {}, {}
    for lab in order:
        here = sample == lab
        rows[lab] = np.flatnonzero(here & selected)
        ages = age[here]
        distinct = sorted(set(ages[np.isfinite(ages)].tolist()))
        file_age = distinct[0] if len(distinct) == 1 and np.isfinite(ages).all() else None
        pops = m.tally(col[AGE_POP][here])
        pop, country, sex = single(col[AGE_POP][here]), single(col[spec['country_field']][here]), single(col[SEX][here])
        t = m.tally(tech[rows[lab]])
        n_sc, n_sn = t.get('scRNA', 0), t.get('snRNA', 0)
        matches = by_donor.get(lab, [])
        t_age = matches[0]['Age'] if len(matches) == 1 else None
        checks = {'one_complete_file_age': file_age is not None,
                  'file_age_74_99': bin_of(file_age, spec) == 'older',
                  'age_pop_old_pop': pop == old_cat,
                  'one_exact_table1_donor': len(matches) == 1,
                  'table1_age_74_99': bin_of(t_age, spec) == 'older'}
        older_evidence = (old_cat in pops or any(bin_of(a, spec) == 'older' for a in distinct)
                          or any(bin_of(r['Age'], spec) == 'older' for r in matches))
        if not here.any():
            status = 'no_file_rows'
        elif all(checks.values()):
            status = 'older_eligible'
        elif (not older_evidence and pop == young_cat and bin_of(file_age, spec) == 'younger'
              and (not matches or (len(matches) == 1 and bin_of(t_age, spec) == 'younger'))):
            status = 'younger_excluded'
        elif older_evidence or file_age is None or pop is None:
            status = 'unresolved_possible_older'
        else:
            status = 'excluded_not_older_inconsistent'
        bins = {'file_age': bin_of(file_age, spec), 'age_pop': pop_bin.get(pop, None if pop is None else 'unrecognised'),
                'table1_age': bin_of(t_age, spec)}
        diff = file_age - t_age if file_age is not None and numeric(t_age) else None
        sex_check = ('unavailable' if sex is None or len(matches) != 1 or not isinstance(matches[0]['Sex'], str)
                     else 'agree' if sex == matches[0]['Sex'] else 'differ')
        labels[lab] = {
            'status': status, 'checks': checks, 'n_file_rows': int(here.sum()),
            'file_age_values': distinct, 'file_age_n_missing': int((~np.isfinite(ages)).sum()), 'file_age': file_age,
            'age_pop': pops, 'Country': m.tally(col[spec['country_field']][here]), 'country': country,
            'Sex': m.tally(col[SEX][here]),
            'eligible_rows': {'total': int(len(rows[lab])), 'scRNA': n_sc, 'snRNA': n_sn,
                              'other_or_missing': int(len(rows[lab])) - n_sc - n_sn},
            'orig_ident_on_eligible_rows': sorted({str(v) for v in col[ORIG][rows[lab]] if not pd.isna(v)}),
            'table1_rows': [{k: r[k] for k in ('Age', 'Sex', 'Muscle', 'Cohort', 'Data')} for r in matches],
            'age_bins': bins, 'age_bins_consistent': len({b for b in bins.values() if b}) == 1
                                                       and not {'outside_both', 'unrecognised'} & set(bins.values()),
            'file_age_minus_table1_age': diff, 'sex_vs_table1': sex_check,
            'identity_review_required': status == 'older_eligible' and (diff != 0 or sex_check != 'agree')}

    def where(pred):
        return [lab for lab in order if pred(labels[lab])]
    n_unlabelled = int((selected & ~known).sum())
    by_status = {}
    for a in labels.values():
        s = by_status.setdefault(a['status'], {'labels': 0, 'scRNA': 0, 'snRNA': 0, 'other_or_missing': 0})
        s['labels'] += 1
        for k in ('scRNA', 'snRNA', 'other_or_missing'):
            s[k] += a['eligible_rows'][k]
    rec = {
        'scope': 'every stored sample label, including labels with zero eligible rows',
        'annotations': spec['annotations'], 'annotation_counts_all_rows': m.tally(obs[m.ANNOTATION]),
        'n_file_observations': int(len(sample)), 'n_selected_rows': int(selected.sum()),
        'n_selected_rows_without_sample': n_unlabelled,
        'by_status': {s: where(lambda a, s=s: a['status'] == s) for s in sorted(by_status)},
        'labels_without_table1_row': where(lambda a: a['n_file_rows'] and not a['table1_rows']),
        'labels_with_multiple_table1_rows': where(lambda a: len(a['table1_rows']) > 1),
        'table1_donors_without_file_label': sorted(set(by_donor) - set(order)),
        'age_differences_vs_table1': {lab: a['file_age_minus_table1_age'] for lab, a in labels.items()
                                      if a['file_age_minus_table1_age'] not in (None, 0)},
        'sex_disagreements_vs_table1': where(lambda a: a['sex_vs_table1'] == 'differ'),
        'internal_or_cross_bin_inconsistencies': where(lambda a: a['n_file_rows'] and not a['age_bins_consistent']),
        'identity_review_required': where(lambda a: a['identity_review_required']),
        'reconciliation': {
            'selected_rows_by_age_pop_and_tech': m.tally_by(col[AGE_POP][selected], tech[selected]),
            'selected_rows_by_audit_status_and_tech': by_status,
            'per_label_rows_sum_to_selected_rows_with_sample':
                sum(a['eligible_rows']['total'] for a in labels.values()) == int((selected & known).sum())},
        'labels': labels}
    return rec, order, rows, tech


# ---------------------------------------------------------------- fits and decision

def direction(fit):
    if fit.get('status') != 'estimated':
        return 'not assessable'
    if fit.get('ci95') is None:
        return 'exact endpoint |rho| = 1; no interval'
    lo, hi = fit['ci95']
    return ('approximate interval excludes zero (positive)' if lo > 0 else
            'approximate interval excludes zero (negative)' if hi < 0 else
            'approximate interval spans zero: population direction INCONCLUSIVE')


def fits(spec, aud, order, rows, tech, expr):
    labels, minimum, panel = aud['labels'], spec['minimum_rows'], spec['panel']
    older = [lab for lab in order if labels[lab]['status'] == 'older_eligible']
    nuclear = {lab: rows[lab][tech[rows[lab]] == 'snRNA'] for lab in older}
    a_set = [lab for lab in older if len(rows[lab]) >= minimum]
    b_set = [lab for lab in older if len(nuclear[lab]) >= minimum]
    defs = {'all_older': (a_set, rows, None), 'matched_all': (b_set, rows, None), 'matched_nuclei': (b_set, nuclear, None)}
    defs.update({f'matched_nuclei_{c}': ([lab for lab in b_set if labels[lab]['country'] == c], nuclear, c)
                 for c in spec['countries']})
    m.require(list(defs) == spec['fits'], f'fit names {list(defs)} differ from design.yaml {spec["fits"]}')
    common = ([f'{aud["n_selected_rows_without_sample"]} selected rows have no sample label']
              if aud['n_selected_rows_without_sample'] else [])

    out = {}
    for name, (members, rowsets, country) in defs.items():
        def in_country(lab):
            return country is None or labels[lab]['country'] in (country, None)

        def could_enter(lab):
            e = labels[lab]['eligible_rows']
            n = e['total'] if name == 'all_older' else e['snRNA'] + e['other_or_missing']
            return n >= minimum and in_country(lab)
        blockers = list(common)
        unresolved = [lab for lab in order if labels[lab]['status'] == 'unresolved_possible_older' and could_enter(lab)]
        if unresolved:
            blockers.append(f'older membership unresolved for {unresolved}, each with enough rows to enter this fit')
        untyped = [lab for lab in members if rowsets is rows and labels[lab]['eligible_rows']['other_or_missing']]
        if untyped:
            blockers.append(f'contributing rows without scRNA/snRNA technology in {untyped}')
        if name != 'all_older':
            edge = [lab for lab in older if in_country(lab) and labels[lab]['eligible_rows']['snRNA'] < minimum
                    <= labels[lab]['eligible_rows']['snRNA'] + labels[lab]['eligible_rows']['other_or_missing']]
            if edge:
                blockers.append(f'nuclear membership depends on rows without technology for {edge}')
        if country is not None:
            ungeo = [lab for lab in b_set if labels[lab]['country'] is None]
            if ungeo:
                blockers.append(f'stored Country not single-valued for nuclear labels {ungeo}')
        techs = {lab: {t: int((tech[rowsets[lab]] == t).sum()) for t in m.TECH_LABELS} for lab in members}
        support = {}
        for lab in members:
            s = support.setdefault(labels[lab]['country'] or '<unassigned>', {'labels': [], 'file_ages': [], 't1': []})
            s['labels'].append(lab)
            s['file_ages'].append(labels[lab]['file_age'])
            s['t1'].append(labels[lab]['table1_rows'][0]['Age'])
        rec = {'n_labels': len(members), 'labels': members, 'contributing_technology': techs,
               'contributing_rows': {t: sum(v[t] for v in techs.values()) for t in m.TECH_LABELS},
               'country_support': {c: {'n_labels': len(s['labels']), 'labels': s['labels'],
                                       'file_age_range': [min(s['file_ages']), max(s['file_ages'])],
                                       'table1_age_range': [min(s['t1']), max(s['t1'])]}
                                   for c, s in sorted(support.items())},
               'blockers': blockers}
        rec.update(m.unassessable(blockers) if blockers else
                   m.correlate(m.label_table(members, rowsets, expr, panel, panel)))
        rec['population_direction'] = direction(rec)
        if len(members) > 3:
            rec['abs_rho_needed_for_interval_to_exclude_zero'] = float(np.tanh(m.Z95 / np.sqrt(len(members) - 3)))
        out[name] = rec
    return out


def decide(spec, fit):
    keys = ['matched_nuclei', *[f'matched_nuclei_{c}' for c in spec['countries']]]
    est = {k: fit[k]['rho'] for k in keys if fit[k].get('status') == 'estimated'}
    nonpositive = [k for k, r in est.items() if r <= 0]
    if nonpositive:
        cls, why = 'REFUTED', f'assessable nonpositive coefficient(s): {nonpositive}'
    elif len(est) == len(keys):
        cls, why = 'SUPPORTED', 'pooled and both country nuclear coefficients are finite and > 0'
    else:
        cls, why = 'INCONCLUSIVE', f'not assessable: {[k for k in keys if k not in est]}; no assessable counterexample'
    return {'classification': cls, 'statement': why, 'coefficients': {k: fit[k].get('rho') for k in keys},
            'geographical_discordance': est.get('matched_nuclei', 0) > 0 and any(est.get(k, 1) <= 0 for k in keys[1:]),
            'scope': 'finite sign pattern for these labels in this file; a population direction is INCONCLUSIVE '
                     'wherever its approximate interval spans zero; not replication, not an age or country effect'}


def core(spec, receipts):
    bad = [spec[k] for k in ('expression', 'donor_table') if not m.receipt_ok(receipts, spec[k])]
    m.require(not bad, f'sha256 differs from inputs.sha256 (or changed while hashed) for {bad}')
    genes = [spec['target'], *spec['panel']]
    obs_cols = [m.ANNOTATION, spec['group'], spec['technology_field'], AGE, AGE_POP, SEX, spec['country_field'], ORIG]
    obs, expr, meta = m.read_subset(spec['expression'], obs_cols, genes)
    rec = {'hypothesis': spec['hypothesis'], 'input_read': meta,
           'unit': 'one equally weighted sample label matching one Table 1 Donor exactly; documentary linkage, '
                   'no genotype or physical identity check'}
    unmapped = {g: meta['genes'][g]['status'] for g in genes if meta['genes'][g]['status'] != 'mapped'}
    m.require(not unmapped, f'genes not uniquely mapped in {meta["feature_rule"]}: {unmapped}')
    t1 = read_table1(spec['donor_table'])
    aud, order, rows, tech = audit(spec, obs, t1)
    rec['sample_audit'] = aud
    rec['donor_table'] = {'source': spec['donor_table'], 'note': 'Table 1 donor-level muscle as published',
                          'rows': [{**r, 'file_label': r['Donor'] in aud['labels']} for r in t1]}
    rec['fits'] = fits(spec, aud, order, rows, tech, expr)
    rec['H084A'] = decide(spec, rec['fits'])
    rec['status'] = 'completed'
    return rec


def muscle_inventory(spec, receipts, core_rec):
    m.require(core_rec.get('status') == 'completed', 'sample audit and fits unavailable')
    m.require(m.receipt_ok(receipts, spec['library_table']), f'{spec["library_table"]}: sha256 differs')
    blocks = read_table2(spec['library_table'])
    sets, incomplete = {}, {}
    for t, lib in blocks.items():
        for r in lib:
            if isinstance(r['Donor'], str) and isinstance(r['Muscle'], str):
                sets.setdefault((t, r['Donor']), set()).add(r['Muscle'])
            else:
                incomplete[t] = incomplete.get(t, 0) + 1
    labels = core_rec['sample_audit']['labels']
    per_label = {lab: {t: {'eligible_rows': a['eligible_rows'][t], 'library_muscles': sorted(sets.get((t, lab), ())),
                           'possibility': ('empty', 'single', 'multiple')[min(len(sets.get((t, lab), ())), 2)]}
                       for t in m.TECH_LABELS} for lab, a in labels.items()}
    support = {}
    for name, f in core_rec['fits'].items():
        groups = {}
        for lab, techs in f['contributing_technology'].items():
            key = '; '.join(f'{t}: ' + (' | '.join(per_label[lab][t]['library_muscles']) or 'none listed')
                            for t, n in techs.items() if n)
            groups.setdefault((labels[lab]['country'] or '<unassigned>', key), []).append(lab)
        support[name] = [{'country': c, 'library_muscles': k, 'n_labels': len(v), 'labels': v}
                         for (c, k), v in sorted(groups.items())]
    return {'attribution': ATTRIBUTION, 'source': spec['library_table'],
            'library_rows_read': {t: len(v) for t, v in blocks.items()}, 'rows_without_donor_or_muscle': incomplete,
            'table2_donors_without_file_label': {t: sorted({d for (b, d) in sets if b == t} - set(labels))
                                                 for t in m.TECH_LABELS},
            'per_label': per_label, 'support_by_fit': support, 'status': 'completed'}


# ---------------------------------------------------------------- main

def load_design():
    spec = m.yaml.safe_load(DESIGN_BYTES)
    m.require(spec['experiment_id'] == EXP and spec['iteration'] == 84, 'design.yaml experiment id or iteration differs')
    m.require(spec['target'] == 'JUNB' and spec['group'] == m.SAMPLE and spec['technology_field'] == m.TECH
              and spec['technology_levels'] == list(m.TECH_LABELS) and spec['minimum_labels'] == m.MIN_N
              and len(set(spec['panel'])) == len(spec['panel']) == 11,
              'design.yaml differs from the frozen batch_083 arithmetic (JUNB, sample, tech, N >= 5, 11 genes)')
    return spec


def git(*args):
    p = subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else f'UNAVAILABLE: {p.stderr.strip()}'


def main():
    started, clock = m.utc(), time.perf_counter()
    data = m.on_nas(ROOT / 'data')
    target = (BATCH / 'run').resolve()
    m.require(target.is_relative_to(data), f'REFUSED: {target} is not under {data}')
    target.mkdir(parents=True, exist_ok=True)
    out = m.on_nas(BATCH / 'run')
    report = {'iteration': 84, 'experiment_ids': [EXP], 'status': 'incomplete', 'seeds': [], 'runs': 1,
              'provenance': {'registration_commit': REGISTRATION, 'head_at_run': git('rev-parse', 'HEAD'),
                             'script_sha256': SCRIPT_SHA256,
                             'script_git_status': git('status', '--porcelain', '--', 'experiments/batch_084/run.py')
                             or 'clean', 'registered_sha256': REGISTERED, 'frozen_code': FROZEN,
                             'results_path': str(out / 'results.json')}}
    try:
        spec = load_design()
        report['hypothesis'] = spec['hypothesis']
        report['inputs'] = receipts = m.verify_manifest()
        report[EXP] = m.run_arm(core, spec, receipts)
        m.atomic_write(out / 'results.json', m.dumps(report))      # decision-bearing arm persisted first
        report[EXP]['muscle_inventory'] = m.run_arm(muscle_inventory, spec, receipts, report[EXP])
    except Exception as exc:
        report['error'] = m.failure(exc)
    rec = report.get(EXP, {})
    ok = [rec.get('status') == 'completed', rec.get('muscle_inventory', {}).get('status') == 'completed']
    status = 'completed' if all(ok) else 'partial_failure' if any(ok) else 'technical_failure'
    report.update(status=status, interpretation_limits=[
        'One deterministic run; no seed, tests, p-values or multiplicity family.',
        'Approximate Fisher-z intervals apply the Pearson standard error to Spearman rho over label means; '
        'coverage with few labels and ties is uncalibrated.',
        'Sample labels are documentary donor identifiers; fits share labels and are not independent replication.',
        'Country is recruitment geography; muscle sets are catalogue membership, not observation-level attribution.'],
        environment={'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(),
                     'packages': {n: metadata.version(n) for n in ('anndata', 'h5py', 'numpy', 'pandas', 'scipy',
                                                                   'PyYAML', 'openpyxl')},
                     'cpu_affinity': sorted(os.sched_getaffinity(0)),
                     'thread_env': {v: os.environ[v] for v in m.THREAD_VARS},
                     'peak_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2,
                     'gpu': 'not used', 'network': 'not used', 'command': [sys.executable, *sys.argv],
                     'cwd': os.getcwd(), 'started_utc': started, 'finished_utc': m.utc(),
                     'elapsed_seconds': time.perf_counter() - clock})
    digest = m.atomic_write(out / 'results.json', m.dumps(report))
    f = rec.get('fits', {})
    print(m.json.dumps(m.jsonable({
        'status': status, 'results': str(out / 'results.json'), 'sha256': digest,
        'H084A': rec.get('H084A', {}).get('classification'),
        'fits': {k: {'N': v.get('N', v.get('n_labels')), 'rho': v.get('rho'), 'status': v.get('status')}
                 for k, v in f.items()}})))
    return 0 if status == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
