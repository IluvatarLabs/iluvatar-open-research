#!/usr/bin/env python3
"""batch_080: JUNB skeletal-muscle expression vs left-hand grip, single-causal-variant coloc.

Implements experiments/batch_080/brief.md and design.yaml as registered.
One experiment, exp_080_junb_grip: quantitative-trait approximate Bayes factors
(Broad pyqtl qtl.coloc 0.1.10, approx_bf_estimates + combine_abf, sdY = 1) for
eQTL Catalogue release-7 QTD000281 (ENSG00000171223) and GCST90014019 (harmonised,
GRCh38), at two windows about the JUNB start and three p12 priors.
"""

import gzip
import hashlib
import io
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
import yaml

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = '<DATA_ROOT>'
EXP = 'exp_080_junb_grip'
PREREG = '76a0620bba5fbb31bbe60bb6a2046a8d3a520cc8'
DESIGN_SHA256 = 'f427b66e926c36b217564ad79d6a906c64975e005b3fc966774f8b89839a39ca'  # design.yaml at PREREG
FETCH = (11790000, 13795000)  # sources.md: pysam fetched 19:11790000-13795000, 1-based inclusive
ACGT = {'A', 'C', 'G', 'T'}
PALINDROMES = {('A', 'T'), ('C', 'G')}
Z95 = 1.96  # brief.md: beta ± 1.96 SE, marginal unadjusted description
HYPOTHESES = ['pp_h0_abf', 'pp_h1_abf', 'pp_h2_abf', 'pp_h3_abf', 'pp_h4_abf']
# Fields each frozen extract must carry (eQTL Catalogue Columns.md; GWAS-SSF header of the region file).
EQTL_FIELDS = ['molecular_trait_id', 'gene_id', 'chromosome', 'position', 'ref', 'alt',
               'beta', 'se', 'pvalue', 'an']
GWAS_FIELDS = ['chromosome', 'base_pair_location', 'effect_allele', 'other_allele',
               'beta', 'standard_error', 'p_value', 'hm_code']


class TechnicalFailure(Exception):
    """Input, mapping, or numerical failure: no substantive decision, no posterior."""


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise TechnicalFailure(message)


def on_nas(path):
    """Resolve path; refuse unless its effective mount is the live CIFS NAS."""
    real = path.resolve(strict=True)
    mounts = [line.split()[1:3] for line in Path('/proc/self/mounts').read_text().splitlines()]
    # Longest containing mount point; for one point the last entry is live (autofs, then cifs).
    point, fstype = sorted((m for m in mounts if real.is_relative_to(m[0])), key=lambda m: len(m[0]))[-1]
    if point != NAS or fstype not in ('cifs', 'smb3'):
        raise RuntimeError(f'REFUSED: {real} is on {point} ({fstype}), not the CIFS mount {NAS}')
    return real


# ---------------------------------------------------------------- inputs and provenance

def load_inputs(design):
    """Read every pinned input once from the NAS and verify SHA-256 before any scientific work."""
    data, receipts = {}, {}
    for key, spec in design['input_hashes'].items():
        path = on_nas(ROOT / spec['path'])
        raw = path.read_bytes()
        receipts[key] = {'path': spec['path'], 'resolved': str(path), 'bytes': len(raw),
                         'sha256': sha256(raw), 'expected_sha256': spec['sha256']}
        require(receipts[key]['sha256'] == spec['sha256'], f'SHA-256 mismatch for {key}: {path}')
        data[key] = raw
    return data, receipts


def import_coloc(wheel_path):
    """Import qtl.coloc from the hash-verified pure-Python wheel (zipimport), not any installed copy."""
    sys.path.insert(0, str(wheel_path))
    import qtl
    import qtl.coloc
    require(Path(qtl.coloc.__file__).as_posix().startswith(Path(wheel_path).as_posix()),
            f'qtl.coloc loaded from {qtl.coloc.__file__}, not the pinned wheel')
    require(qtl.__version__ == '0.1.10', f'qtl version {qtl.__version__} is not 0.1.10')
    return qtl, qtl.coloc


def check_metadata(design, data):
    """Confirm gene anchor, release-7 dataset row, GWAS study metadata and grip scale document."""
    gene = json.loads(data['gene_anchor'])
    require(gene.get('id') == design['gene_id'] and str(gene.get('seq_region_name')) == design['chromosome']
            and gene.get('start') == design['tss'] and gene.get('strand') == 1
            and gene.get('assembly_name') == 'GRCh38', f'Ensembl anchor disagrees with design: {gene}')

    r7 = pd.read_csv(io.BytesIO(data['eqtl_metadata']), sep='\t', dtype=str, keep_default_na=False)
    row = r7[r7['dataset_id'] == 'QTD000281']
    require(len(row) == 1, f'release-7 metadata has {len(row)} QTD000281 rows')
    row = row.iloc[0].to_dict()
    require(row['study_id'] == 'QTS000015' and row['study_label'] == 'GTEx' and row['quant_method'] == 'ge'
            and row['tissue_id'] == 'UBERON_0001134'
            and int(row['sample_size']) == design['source_sample_sizes']['expression'],
            f'QTD000281 release-7 row disagrees with design: {row}')

    meta = yaml.safe_load(data['gwas_metadata'])
    gwas_n = sum(int(s['sample_size']) for s in meta['samples'])
    require(meta['gwas_id'] == 'GCST90014019' and meta['genome_assembly'] == 'GRCh38'
            and meta['coordinate_system'] == '1-based' and meta['is_harmonised'] is True
            and gwas_n == design['source_sample_sizes']['grip'],
            f'GCST90014019 metadata disagrees with design: {meta}')

    # sdY = 1 rests on rank-based inverse normal transformation of grip (preprint methods L82).
    l82 = [ln for ln in data['grip_scale'].decode().splitlines() if ln.startswith('L82:')]
    require(len(l82) == 1 and 'rank-inverse based normal transformation' in l82[0],
            'grip-scale excerpt L82 does not state rank-inverse normal transformation')
    require(design['phenotype_sd'] == {'expression': 1, 'grip': 1}, 'design phenotype SDs are not both 1')
    return {
        'ensembl_anchor': {k: gene[k] for k in ('id', 'seq_region_name', 'start', 'end', 'strand', 'assembly_name', 'version')},
        'eqtl_release7_row': row,
        'gwas_metadata': {'gwas_id': meta['gwas_id'], 'trait': meta['trait_description'],
                          'samples': meta['samples'], 'genome_assembly': meta['genome_assembly'],
                          'coordinate_system': meta['coordinate_system'], 'is_harmonised': meta['is_harmonised'],
                          'harmonisation_reference': meta.get('harmonisation_reference')},
        'grip_scale_evidence': l82[0][:400],
    }


def read_extract(raw, fields, name):
    """Parse a frozen gzip TSV as strings so 'NA' and malformed values stay visible as failures."""
    df = pd.read_csv(io.BytesIO(gzip.decompress(raw)), sep='\t', dtype=str, keep_default_na=False)
    missing = [f for f in fields if f not in df.columns]
    require(not missing, f'{name} extract lacks expected fields {missing}')
    return df


# ---------------------------------------------------------------- harmonization

def standardize(df, source, design):
    """Common columns; coded allele a1 is eQTL ALT or GWAS effect allele. Returns in-window scope rows."""
    if source == 'eqtl':
        cols = {'position': 'pos', 'alt': 'a1', 'ref': 'a2', 'beta': 'beta', 'se': 'se', 'pvalue': 'p'}
    else:
        cols = {'base_pair_location': 'pos', 'effect_allele': 'a1', 'other_allele': 'a2',
                'beta': 'beta', 'standard_error': 'se', 'p_value': 'p'}
    out = df.rename(columns=cols)
    counts = {'source_rows': len(out)}
    pos = pd.to_numeric(out['pos'], errors='coerce')
    counts['raw_position_range'] = [int(pos.min()), int(pos.max())] if pos.notna().any() else None

    # Chromosome semantics: both sources use '19'; accept an optional 'chr' prefix, nothing else.
    chrom = out['chromosome'].str.replace(r'^chr', '', regex=True, case=False)
    keep = chrom == design['chromosome']
    counts['excluded_other_chromosome'] = int((~keep).sum())
    valid_pos = pos.notna() & (pos == np.floor(pos))
    counts['excluded_invalid_position'] = int((keep & ~valid_pos).sum())
    keep &= valid_pos
    out = out[keep].copy()
    out['pos'] = pos[keep].astype('int64')

    gene_info = None
    if source == 'eqtl':
        # gene expression: gene_id and molecular_trait_id must both equal the gene after optional version removal.
        g = out['gene_id'].str.replace(r'\.\d+$', '', regex=True) == design['gene_id']
        m = out['molecular_trait_id'].str.replace(r'\.\d+$', '', regex=True) == design['gene_id']
        require(not (g ^ m).any(), f'{int((g ^ m).sum())} rows match the gene on only one of gene_id / molecular_trait_id')
        out = out[g & m].copy()
        require(len(out) > 0, f'no {design["gene_id"]} rows in the eQTL extract')
        gene_info = {'gene_id_labels': sorted(out['gene_id'].unique()),
                     'molecular_trait_id_labels': sorted(out['molecular_trait_id'].unique()),
                     'gene_rows_on_chromosome': len(out)}
        out['an'] = pd.to_numeric(out['an'], errors='coerce')
    else:
        out['hm_code'] = pd.to_numeric(out['hm_code'], errors='coerce')

    lo, hi = design['tss'] - max(design['windows_bp']), design['tss'] + max(design['windows_bp'])
    require(FETCH[0] <= lo and hi <= FETCH[1], 'design window exceeds the frozen fetch region')
    in_window = out['pos'].between(lo, hi)  # inclusive bounds, 1-based GRCh38
    counts['rows_in_full_window'] = int(in_window.sum())
    out = out[in_window].copy()
    counts['unique_position_allele_keys_in_full_window'] = int(
        pd.Series([f'{p}:{":".join(sorted((x, y)))}' for p, x, y in zip(out['pos'], out['a1'], out['a2'])]).nunique())
    for c in ('beta', 'se', 'p'):
        out[c] = pd.to_numeric(out[c], errors='coerce')
    out['key'] = [f'{p}:{":".join(sorted((x, y)))}' for p, x, y in zip(out['pos'], out['a1'], out['a2'])]
    out['valid_numeric'] = (np.isfinite(out['beta']) & np.isfinite(out['se']) & (out['se'] > 0)
                            & np.isfinite(out['p']) & (out['p'] > 0) & (out['p'] <= 1))
    if gene_info:
        counts.update(gene_info)
    return out, counts


def multiallelic_positions(scope):
    """Positions with more than one distinct unordered allele pair (aliases of one pair do not count)."""
    pairs = pd.Series([tuple(sorted((x, y))) for x, y in zip(scope['a1'], scope['a2'])], index=scope.index)
    n = pairs.groupby(scope['pos']).nunique()
    return set(n[n > 1].index.tolist())


def quality_filter(scope, source, flagged, design, counts):
    """Apply the registered QC rules in order, counting each exclusion; collapse agreeing aliases."""
    df = scope
    steps = []
    if source == 'gwas':
        steps.append(('excluded_hm_code_not_10_11_12', df['hm_code'].isin(design['quality']['accepted_hm_codes'])))
    for name, rule in steps + [
        ('excluded_indel_or_multibase', lambda d: (d['a1'].str.len() == 1) & (d['a2'].str.len() == 1)),
        ('excluded_non_acgt_or_identical', lambda d: d['a1'].isin(ACGT) & d['a2'].isin(ACGT) & (d['a1'] != d['a2'])),
        ('excluded_palindromic', lambda d: ~pd.Series([tuple(sorted((x, y))) in PALINDROMES
                                                       for x, y in zip(d['a1'], d['a2'])], index=d.index)),
        ('excluded_invalid_beta_se_p', lambda d: d['valid_numeric']),
        ('excluded_multiallelic_position', lambda d: ~d['pos'].isin(flagged)),
    ]:
        mask = rule(df) if callable(rule) else rule.reindex(df.index)
        counts[name] = int((~mask).sum())
        df = df[mask]

    # Aliases: rows sharing a key are collapsed only if statistics agree after orienting to one allele.
    canon_allele = df['key'].str.split(':').str[2]  # alphabetically later allele of the sorted pair
    df = df.assign(beta_canon=np.where(df['a1'] == canon_allele, df['beta'], -df['beta']))
    groups = df.groupby('key', sort=False)
    sig_cols = ['beta_canon', 'se', 'p'] + (['a1'] if source == 'eqtl' else [])  # eQTL ALT must be unambiguous
    distinct = groups[sig_cols].nunique().max(axis=1)
    size = groups.size()
    conflicts = distinct[distinct > 1].index
    counts['duplicate_keys_collapsed'] = int(((size > 1) & (distinct == 1)).sum())
    counts['duplicate_rows_removed'] = int((size[(size > 1) & (distinct == 1)] - 1).sum())
    counts['conflicting_duplicate_keys_excluded'] = len(conflicts)
    counts['conflicting_duplicate_records'] = [
        {'key': k, 'rows': df.loc[df['key'] == k, ['a1', 'a2', 'beta', 'se', 'p']].to_dict('records')}
        for k in conflicts]
    df = df[~df['key'].isin(conflicts)].drop_duplicates('key').set_index('key')
    counts['eligible_unique_keys_full_window'] = len(df)
    return df


def join_sources(eqtl, gwas):
    """One sorted table of unique keys; grip beta oriented to eQTL ALT."""
    keys = eqtl.index.intersection(gwas.index)
    e, g = eqtl.loc[keys], gwas.loc[keys]
    require(e.index.equals(g.index), 'joined key order differs between sources')
    require((e['pos'] == g['pos']).all(), 'joined positions differ')
    require(((g['a1'] == e['a1']) | (g['a1'] == e['a2'])).all(), 'GWAS effect allele not in eQTL allele pair')
    flipped = (g['a1'] != e['a1']).to_numpy()
    table = pd.DataFrame({
        'position': e['pos'], 'ref': e['a2'], 'alt_coded': e['a1'],
        'beta_expr': e['beta'], 'se_expr': e['se'], 'p_expr': e['p'], 'eqtl_an': e['an'],
        'gwas_effect_allele': g['a1'], 'beta_grip_source': g['beta'],
        'beta_grip': np.where(flipped, -g['beta'], g['beta']), 'se_grip': g['se'], 'p_grip': g['p'],
        'hm_code': g['hm_code'], 'flipped': flipped,
    }, index=keys)
    table = table.sort_values(['position', 'alt_coded', 'ref'])
    require(table.index.is_unique, 'joined keys are not unique')
    return table


# ---------------------------------------------------------------- leads and fit

def ci(beta, se):
    return [float(beta - Z95 * se), float(beta + Z95 * se)]


def source_leads(scope, bounds, joined_keys, material_p):
    """All tied minimum-p rows before allele/matching/hm_code exclusions, with valid beta/SE/p."""
    # A reported zero can be numerical underflow. Keep it visible as a possible lost lead.
    valid_lead = (np.isfinite(scope['beta']) & np.isfinite(scope['se']) & (scope['se'] > 0)
                  & scope['p'].between(0, 1))
    rows = scope[valid_lead & scope['pos'].between(*bounds)]
    require(len(rows) > 0, f'no valid source rows in window {bounds}')
    pmin = rows['p'].min()
    tied = rows[rows['p'] == pmin].drop_duplicates('key')
    leads = [{'key': k, 'coded_allele': a1, 'other_allele': a2, 'beta_source_coded': float(b), 'se': float(s),
              'p': float(p), 'represented_in_joined': k in joined_keys}
             for k, a1, a2, b, s, p in zip(tied['key'], tied['a1'], tied['a2'], tied['beta'], tied['se'], tied['p'])]
    material = bool(pmin < material_p)
    return {'min_p': float(pmin), 'tied_leads': leads, 'material': material,
            'material_lead_missing': material and not all(x['represented_in_joined'] for x in leads)}


def shared_leads(table, trait):
    """All tied minimum-p joined keys for one trait; estimates coded to eQTL ALT."""
    pmin = table[f'p_{trait}'].min()
    tied = table[table[f'p_{trait}'] == pmin]
    return {'min_p': float(pmin), 'tied_leads': [
        {'key': k, 'coded_allele': r['alt_coded'],
         **{f'{t}_{f}': float(r[f'{f}_{t}']) for t in ('expr', 'grip') for f in ('beta', 'se', 'p')},
         'expr_ci95': ci(r['beta_expr'], r['se_expr']), 'grip_ci95': ci(r['beta_grip'], r['se_grip']),
         'grip_flipped': bool(r['flipped'])} for k, r in tied.iterrows()]}


def fit(coloc, table, design):
    """Quantitative ABFs (sdY=1) on the paired columns of one table, then combine_abf at each p12."""
    sdy = design['phenotype_sd']
    l1 = coloc.approx_bf_estimates(table['beta_expr'] / table['se_expr'], table['se_expr'] ** 2,
                                   type='quant', sdy=sdy['expression'])['lABF']
    l2 = coloc.approx_bf_estimates(table['beta_grip'] / table['se_grip'], table['se_grip'] ** 2,
                                   type='quant', sdy=sdy['grip'])['lABF']
    require(l1.index.equals(table.index) and l2.index.equals(table.index), 'lABF index differs from joined keys')
    require(np.isfinite(l1).all() and np.isfinite(l2).all(), 'non-finite log ABF')
    posteriors = {}
    for p12 in design['p12_grid']:
        pp = coloc.combine_abf(l1, l2, p1=design['p1'], p2=design['p2'], p12=p12)
        values = pp.reindex(HYPOTHESES).to_numpy(dtype=float)
        require(list(pp.index) == HYPOTHESES and np.isfinite(values).all()
                and (values >= 0).all() and (values <= 1 + 1e-12).all() and abs(values.sum() - 1) <= 1e-9,
                f'incomplete or invalid posterior at p12={p12}: {pp.to_dict()}')
        posteriors[repr(p12)] = {**{f'H{i}': float(v) for i, v in enumerate(values)},
                                 'H3_plus_H4': float(values[3] + values[4]), 'sum': float(values.sum())}
    return posteriors, l1, l2


def classify(windows, design):
    """Registered decision rule over all six window × prior specifications."""
    q = design['quality']
    if not all(w['quality_floors_pass'] for w in windows.values()):
        return ('quality_floor_not_met', 'no_substantive_decision', None,
                'A coverage floor failed in at least one window; no substantive decision.')
    specs = [pp for w in windows.values() for pp in w['posteriors'].values()]
    require(len(specs) == len(design['windows_bp']) * len(design['p12_grid']), 'missing specification')
    lead_missing = any(w['source_leads'][t]['material_lead_missing'] for w in windows.values() for t in ('expr', 'grip'))
    if all(s['H4'] >= q['min_strong_posterior'] for s in specs):
        branch = 'shared'
    elif all(s['H3'] >= q['min_strong_posterior'] for s in specs):
        branch = 'distinct'
    elif all(s['H3_plus_H4'] < q['low_information_joint_posterior'] for s in specs):
        return ('adequate_fit_insufficient_evidence', 'insufficient_joint_information', False,
                'H3+H4 < 0.50 at all six specifications: low joint information, no claim of biological absence.'
                + (' A material source lead (p<1e-5) is missing from the harmonized set.' if lead_missing else ''))
    else:
        return ('adequate_fit_insufficient_evidence', 'ambiguous_prior_or_window_sensitive', False,
                'No registered strong or low-information pattern holds across all six specifications.'
                + (' A material source lead (p<1e-5) is missing from the harmonized set.' if lead_missing else ''))
    if lead_missing:
        return ('adequate_fit_insufficient_evidence', f'{branch}_withheld_material_lead_missing', None,
                f'The {branch} rule is met but a material source lead (p<1e-5) is missing; strong conclusion withheld.')
    if branch == 'shared':
        return ('strong_model_support', 'shared', True,
                'H4 >= 0.80 at all six specifications: within the single-causal-variant model, strong support for one '
                'shared regional association (H080A met). Says nothing about the effect of changing JUNB.')
    return ('strong_model_support', 'distinct', False,
            'H3 >= 0.80 at all six specifications: within this model, strong support for distinct associations '
            '(H080A not met).')


def summary(values):
    v = values[np.isfinite(values)]
    return {'n_reported': int(len(v)), 'n_missing': int(len(values) - len(v)),
            **({'min': float(v.min()), 'median': float(np.median(v)), 'max': float(v.max())} if len(v) else {})}


def run_experiment(design, data, out):
    qtl, coloc = import_coloc(on_nas(ROOT / design['input_hashes']['wheel']['path']))
    result = {'status': 'running', 'method': 'qtl.coloc.approx_bf_estimates (quant, sdy=1) + combine_abf',
              'qtl_version': qtl.__version__}
    result['metadata'] = check_metadata(design, data)
    eqtl_raw = read_extract(data['eqtl'], EQTL_FIELDS, 'eQTL')
    gwas_raw = read_extract(data['gwas'], GWAS_FIELDS, 'GWAS')
    gwas_n_cols = [c for c in gwas_raw.columns if c.lower() in ('n', 'sample_size', 'n_total')]

    eqtl_scope, ce = standardize(eqtl_raw, 'eqtl', design)
    gwas_scope, cg = standardize(gwas_raw, 'gwas', design)
    # Either source can identify a multiallelic position before any allele-level exclusions.
    flag_e = multiallelic_positions(eqtl_scope)
    flag_g = multiallelic_positions(gwas_scope)
    flagged = flag_e | flag_g
    ce['multiallelic_positions_flagged'], cg['multiallelic_positions_flagged'] = len(flag_e), len(flag_g)
    eqtl = quality_filter(eqtl_scope, 'eqtl', flagged, design, ce)
    gwas = quality_filter(gwas_scope, 'gwas', flagged, design, cg)
    result['harmonization'] = {'eqtl': ce, 'gwas': cg, 'multiallelic_positions_union': len(flagged)}

    joined = join_sources(eqtl, gwas)
    joined_path = out / f'{EXP}.joined_full_window.tsv.gz'
    joined.to_csv(joined_path, sep='\t', index_label='key', compression='gzip')
    result['joined_table'] = {'path': str(joined_path), 'sha256': sha256(joined_path.read_bytes()),
                              'rows': len(joined)}

    q = design['quality']
    windows = {}
    for half in design['windows_bp']:
        bounds = (design['tss'] - half, design['tss'] + half)
        t = joined[joined['position'].between(*bounds)]
        ne, ng = int(eqtl['pos'].between(*bounds).sum()), int(gwas['pos'].between(*bounds).sum())
        nj = len(t)
        floors = {'min_common_variants': nj >= q['min_common_variants'],
                  # integer form of nj/n >= 0.5, exact at ties
                  'expr_fraction': ne > 0 and 2 * nj >= ne, 'grip_fraction': ng > 0 and 2 * nj >= ng}
        w = {'bounds_inclusive': list(bounds), 'eligible_expr': ne, 'eligible_grip': ng, 'joined': nj,
             'retention_expr': nj / ne if ne else None, 'retention_grip': nj / ng if ng else None,
             'floors': floors, 'quality_floors_pass': all(floors.values()),
             'grip_alleles_flipped': int(t['flipped'].sum()),
             'eqtl_an_half_joined': summary(t['eqtl_an'].to_numpy(dtype=float) / 2),
             'source_leads': {'expr': source_leads(eqtl_scope, bounds, set(t.index), q['material_lead_p']),
                              'grip': source_leads(gwas_scope, bounds, set(t.index), q['material_lead_p'])},
             'posteriors': {}}
        if nj:
            w['shared_leads'] = {'expr': shared_leads(t, 'expr'), 'grip': shared_leads(t, 'grip')}
        if w['quality_floors_pass']:
            w['posteriors'], _, _ = fit(coloc, t, design)
        windows[str(half)] = w
    result['windows'] = windows

    evidence, branch, h080a, text = classify(windows, design)
    result.update({
        'status': 'completed', 'evidence_class': evidence, 'branch': branch,
        'h080a_strong_shared_support_met': h080a, 'decision': text,
        'primary_p12': design['primary_p12'],
        'participants': {
            'expression': {'source': 'eQTL Catalogue r7 QTD000281 (GTEx v8 muscle, ge)',
                           'metadata_samples': design['source_sample_sizes']['expression'],
                           'per_variant_an_half': 'see windows.*.eqtl_an_half_joined'},
            'grip': {'source': 'GCST90014019 harmonised (UKB field 46)',
                     'metadata_participants': design['source_sample_sizes']['grip'],
                     'per_variant_n_columns': gwas_n_cols or None,
                     'effective_n_after_adjustment': '[UNMEASURED] not reported'},
            'note': 'One gene and one trait; rows, priors and windows do not add participants.'},
        'gating_rules': {
            'shared': 'H4 >= 0.80 at all 3 priors in both windows', 'distinct': 'H3 >= 0.80 throughout',
            'insufficient': 'H3+H4 < 0.50 at all six', 'otherwise': 'ambiguous/prior- or window-sensitive',
            'floors': '>= 100 joined unique keys and joined >= 50% of each source eligible keys, each window',
            'material_lead': 'withhold shared/distinct if any tied source minimum p < 1e-5 is not in the joined set',
            'posterior_validity': 'five finite values in [0,1] summing to 1 within 1e-9, else technical failure'},
    })
    return result


# ---------------------------------------------------------------- publish

def publish(out, payload):
    data = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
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
    brief_bytes = (BATCH / 'brief.md').read_bytes()
    design = yaml.safe_load(design_bytes)
    errors, receipts, packages = [], {}, {}
    try:
        require(sha256(design_bytes) == DESIGN_SHA256, 'design.yaml differs from the registered design')
        require(sha256(brief_bytes) == design['registered_brief_sha256'], 'brief.md differs from the registered brief')
        require([e['id'] for e in design['experiments']] == [EXP], 'registered experiment ids differ from this runner')
        require(design['primary_p12'] in design['p12_grid'], 'primary p12 not in grid')
        data, receipts = load_inputs(design)
        result = run_experiment(design, data, out)
        packages['qtl'] = result['qtl_version']
    except Exception as exc:  # any failure is technical: visible, no posterior, no decision
        result = {'status': 'technical_failure', 'evidence_class': 'technical_failure',
                  'branch': 'no_substantive_decision', 'h080a_strong_shared_support_met': None,
                  'decision': 'Technical failure; no posterior and no substantive decision.',
                  'error': f'{type(exc).__name__}: {exc}'}
        errors.append({'experiment': EXP, 'error': result['error'], 'traceback': traceback.format_exc()})

    report = {
        'iteration': design.get('iteration'), 'batch': design.get('batch'), 'status': result['status'],
        'seeds': [], 'runs': 1, 'inputs': receipts, EXP: result, 'errors': errors,
        'interpretation_limits': [
            'Posteriors are conditional on the single-causal-variant-per-trait model; LD, untyped variants or '
            'multiple causal effects can change the comparison.',
            'Bulk skeletal muscle cannot identify the responsible cell type; no result predicts the effect of changing JUNB.',
            'The expression and grip studies differ in processing and population; muscle-subset ancestry is unmeasured.',
            'Lead estimates and 95% intervals are marginal, unadjusted, selected-marker descriptions, not post-selection '
            'coverage or independent discoveries. No H4/(H3+H4) ratio is a decision quantity.',
            'H0 dominance is not a claim of biological absence. Coverage floors do not guarantee the causal allele was measured.',
            'Unblinded secondary analysis: eQTL minima were inspected before registration.'],
        'provenance': {'registration_commit': PREREG, 'script_sha256': sha256(Path(__file__).read_bytes()),
                       'brief_sha256': sha256(brief_bytes), 'design_sha256': sha256(design_bytes),
                       'results_path': str(out / 'results.json')},
        'environment': {
            'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(),
            'packages_used': {'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
                              'statsmodels': statsmodels.__version__, 'PyYAML': yaml.__version__, **packages},
            'gpu': 'not used', 'command': [sys.executable, *sys.argv], 'cwd': os.getcwd(),
            'started_utc': started, 'finished_utc': utc(), 'elapsed_seconds': time.perf_counter() - clock},
    }
    digest = publish(out, report)
    print(json.dumps({'status': report['status'], 'results': str(out / 'results.json'), 'sha256': digest,
                      'evidence_class': result['evidence_class'], 'branch': result['branch']}))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
