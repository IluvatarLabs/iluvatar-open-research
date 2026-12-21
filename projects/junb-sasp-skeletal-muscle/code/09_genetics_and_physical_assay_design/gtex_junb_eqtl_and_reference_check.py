#!/usr/bin/env python3
"""batch_079: bibliographic identifier census and a frozen GTEx v8 JUNB source check.
"""

import csv
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import traceback

import yaml
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = '<DATA_ROOT>'
PREREG = 'f4f4f4372cef9a2199e41e26eda9781cb8582fdf'
EDITIONS = ('original', 'proposed')
# brief.md: strip DOI URL/prefix, PMID prefix and exterior whitespace; DOI is case-insensitive.
DOI = re.compile(r'(?i)(?:\bdoi:\s*|https?://(?:dx\.)?doi\.org/)(10\.\S+)')
PMID = re.compile(r'\bPMID:\s*(\d+)\b')
DESIGN, RECEIPTS, ARMS, ERRORS = {}, {}, {}, []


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


def read_design(text):
    registration = yaml.safe_load(text)
    experiments = [item['id'] for item in registration['experiments']]
    if experiments != ['exp_079_reference_identity', 'exp_079_gtex_junb']:
        raise ValueError('The registered experiment identifiers differ from this runner.')
    DESIGN.update(registration, slots=registration['citation_slots'],
                  query=registration['variant_query'], receipt=registration['gtex_receipt_utc'])


def load(key):
    spec = DESIGN['inputs'][key]
    path = on_nas(ROOT / spec['path'])
    data = path.read_bytes()
    RECEIPTS[key] = {'path': spec['path'], 'resolved': str(path), 'bytes': len(data),
                     'sha256': sha256(data), 'expected_sha256': spec['sha256']}
    if RECEIPTS[key]['sha256'] != spec['sha256']:
        raise ValueError(f'{key}: SHA-256 differs from the design.yaml pin')
    return data


def strict_json(raw):
    """Parse JSON rejecting duplicate keys and NaN/Infinity literals."""
    def pairs(items):
        keys = [k for k, _ in items]
        if len(set(keys)) != len(keys):
            raise ValueError(f'duplicate JSON keys {sorted(k for k, n in Counter(keys).items() if n > 1)}')
        return dict(items)

    def bad_constant(name):
        raise ValueError(f'non-finite JSON literal {name}')
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant)


def arm(name, fn):
    """Run one arm; a failure is recorded with no counts and never hides the other arm."""
    try:
        ARMS[name] = fn()
    except Exception as exc:
        ARMS[name] = {'status': 'failed', 'decision': 'uninterpretable', 'error': f'{type(exc).__name__}: {exc}'}
        ERRORS.append({'arm': name, 'traceback': traceback.format_exc()})


# ---------------------------------------------------------------- reference identity

def norm_doi(value):
    """Case-insensitive DOI, terminal sentence full stop and exterior whitespace removed."""
    value = value.strip()
    return (value[:-1] if value.endswith('.') else value).lower()


def registry(key):
    """MED records of one complete Europe PMC return."""
    doc = strict_json(load(key))
    records = doc['resultList']['result']
    if doc['hitCount'] != len(records) or len(records) > doc['request']['pageSize']:
        raise ValueError(f'{key}: incomplete page (hitCount {doc["hitCount"]}, returned {len(records)}, '
                         f'pageSize {doc["request"]["pageSize"]})')
    if any(r['source'] != 'MED' or r['id'] != r['pmid'] or not r.get('doi') for r in records):
        raise ValueError(f'{key}: a record is not a MED work with matching id/pmid and a DOI')
    if len({r['pmid'] for r in records}) != len(records):
        raise ValueError(f'{key}: duplicate MED records')
    return {r['pmid']: {'pmid': r['pmid'], 'doi': norm_doi(r['doi']), 'title': r['title']} for r in records}


def ledger():
    """Human-selected intended paper per slot, cross-checked against the title-adjudication TSV."""
    rows = strict_json(load('targets'))
    slots = [r['ref'] for r in rows]
    if sorted(slots) != list(range(1, DESIGN['slots'] + 1)):
        raise ValueError('intended_titles.json does not hold each slot 1..27 exactly once')
    if any(not str(r['pmid']).isdigit() or not r['doi'] for r in rows):
        raise ValueError('intended_titles.json: a slot lacks an intended PMID or DOI')
    tsv = list(csv.DictReader(load('title_decisions').decode().splitlines(), delimiter='\t'))
    adjudicated = {int(r['row']): r['intended_pmid'] for r in tsv}
    intended = {r['ref']: {'pmid': str(r['pmid']), 'doi': norm_doi(r['doi']), 'title': r['title']} for r in rows}
    if len(tsv) != DESIGN['slots'] or adjudicated != {s: t['pmid'] for s, t in intended.items()}:
        raise ValueError('title_adjudication.tsv intended PMIDs disagree with intended_titles.json')
    return intended


def numbered(lines, edition):
    """Slot -> entry text; every nonblank line must be one numbered entry, slots exactly 1..N."""
    entries = {}
    for line in lines:
        if not line.strip():
            continue
        match = re.fullmatch(r'(\d+)\. (.+)', line.strip())
        if not match:
            raise ValueError(f'{edition}: unnumbered line in the reference block: {line[:60]!r}')
        slot = int(match[1])
        if slot in entries:
            raise ValueError(f'{edition}: duplicate slot {slot}')
        entries[slot] = match[2]
    if sorted(entries) != list(range(1, DESIGN['slots'] + 1)):
        raise ValueError(f'{edition}: slots are {sorted(entries)}, not 1..{DESIGN["slots"]}')
    return entries


def original_block(text):
    """The numbered list under the single '## References' heading, up to the next rule or heading."""
    lines = text.splitlines()
    heads = [i for i, line in enumerate(lines) if line.strip() == '## References']
    if len(heads) != 1:
        raise ValueError(f'original: expected one "## References" heading, found {len(heads)}')
    block = []
    for line in lines[heads[0] + 1:]:
        if line.strip() == '---' or line.startswith('#'):
            break
        block.append(line)
    return block


def classify(printed, lookup, intended_pmid):
    """Disposition of one printed identifier: absent, unresolved, correct or wrong."""
    if printed is None:
        return {'printed': None, 'disposition': 'absent'}
    record = lookup.get(printed)
    if record is None:
        return {'printed': printed, 'disposition': 'unresolved'}
    return {'printed': printed, 'resolved_pmid': record['pmid'], 'resolved_doi': record['doi'],
            'resolved_title': record['title'],
            'disposition': 'correct' if record['pmid'] == intended_pmid else 'wrong'}


def edition(name, entries, intended, by_doi, by_pmid):
    rows, invalid = [], []
    for slot, text in sorted(entries.items()):
        dois, pmids = DOI.findall(text), PMID.findall(text)
        # Each "doi"/"PMID" token must yield a parsed value, so a malformed ID is never read as absent.
        tokens = len(re.findall(r'(?i)\bdoi\b', text)), len(re.findall(r'\bPMID\b', text))
        if len(dois) > 1 or len(pmids) > 1 or tokens != (len(dois), len(pmids)):
            invalid.append({'slot': slot, 'reason': 'malformed, unparsed or repeated DOI/PMID field'})
            continue
        target = intended[slot]
        row = {'slot': slot, 'intended_pmid': target['pmid'], 'intended_doi': target['doi'],
               'doi': classify(norm_doi(dois[0]) if dois else None, by_doi, target['pmid']),
               'pmid': classify(pmids[0] if pmids else None, by_pmid, target['pmid'])}
        fields = (row['doi']['disposition'], row['pmid']['disposition'])
        row['any_wrong_supplied'] = 'wrong' in fields
        row['both_correct'] = fields == ('correct', 'correct')
        invalid += [{'slot': slot, 'reason': f'{f} {row[f]["printed"]} unresolved in the pinned registry'}
                    for f in ('doi', 'pmid') if row[f]['disposition'] == 'unresolved']
        rows.append(row)

    def slots(field, disposition):
        return [r['slot'] for r in rows if r[field]['disposition'] == disposition]
    summary = {
        'references': len(entries), 'rows_classified': len(rows), 'fields_possible': 2 * len(entries),
        'populated': {f: len(rows) - len(slots(f, 'absent')) for f in ('doi', 'pmid')},
        'correct': {f: slots(f, 'correct') for f in ('doi', 'pmid')},
        'wrong': {f: slots(f, 'wrong') for f in ('doi', 'pmid')},
        'absent': {f: slots(f, 'absent') for f in ('doi', 'pmid')},
        'unresolved': {f: slots(f, 'unresolved') for f in ('doi', 'pmid')},
        'rows_with_any_wrong_supplied': [r['slot'] for r in rows if r['any_wrong_supplied']],
        'rows_both_correct': [r['slot'] for r in rows if r['both_correct']],
        'correct_fields': sum(len(slots(f, 'correct')) for f in ('doi', 'pmid')),
    }
    return {'status': 'uninterpretable' if invalid else 'valid', 'invalid': invalid,
            'summary': summary, 'rows': rows}


def reference_identity():
    intended = ledger()
    doi_records, pmid_records = registry('doi_registry'), registry('pmid_registry')
    merged = dict(doi_records)
    for pmid, record in pmid_records.items():
        if pmid in merged and merged[pmid] != record:
            raise ValueError(f'MED {pmid} differs between the two registry returns')
        merged[pmid] = record
    # brief: DOIs join through both returns (corrected DOIs arrive via the PMID response); PMIDs via theirs.
    doi_index = defaultdict(set)
    for record in merged.values():
        doi_index[record['doi']].add(record['pmid'])
    by_doi = {doi: merged[next(iter(ids))] for doi, ids in doi_index.items() if len(ids) == 1}
    ambiguous_dois = sorted(doi for doi, ids in doi_index.items() if len(ids) > 1)
    # Each intended row must itself be one MED work whose DOI matches the ledger DOI.
    unmatched_intent = [s for s, t in intended.items()
                        if merged.get(t['pmid'], {}).get('doi') != t['doi'] or t['doi'] in ambiguous_dois]

    editions = {}
    for name, key in zip(EDITIONS, ('original', 'proposed')):
        try:
            text = load(key).decode()
            entries = numbered(original_block(text) if name == 'original' else text.splitlines(), name)
            editions[name] = edition(name, entries, intended, by_doi, pmid_records)
        except Exception as exc:
            editions[name] = {'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
            ERRORS.append({'arm': f'reference_identity/{name}', 'traceback': traceback.format_exc()})
        if editions[name]['status'] == 'valid' and (ambiguous_dois or unmatched_intent):
            editions[name]['status'] = 'uninterpretable'
            editions[name]['invalid'].append({'reason': 'ambiguous registry DOI or unmatched intended identity',
                                              'ambiguous_dois': ambiguous_dois, 'slots': unmatched_intent})

    def decide(name):
        e = editions[name]
        if e['status'] != 'valid':
            return 'uninterpretable'
        s = e['summary']
        if name == 'original':
            return 'correction need verified' if s['rows_with_any_wrong_supplied'] \
                else 'refuted: no wrong printed identifier under complete resolution'
        return 'identifier readiness supported' if len(s['rows_both_correct']) == DESIGN['slots'] \
            else 'blocked: wrong or missing field'
    decisions = {name: decide(name) for name in EDITIONS}
    if all(editions[n]['status'] == 'valid' for n in EDITIONS):
        a, b = (editions[n]['summary'] for n in EDITIONS)
        decisions['two_field_correction_difference'] = {
            'correct_fields': {'original': a['correct_fields'], 'proposed': b['correct_fields'],
                               'difference': b['correct_fields'] - a['correct_fields']},
            'rows_both_correct': {'original': len(a['rows_both_correct']),
                                  'proposed': len(b['rows_both_correct']),
                                  'difference': len(b['rows_both_correct']) - len(a['rows_both_correct'])},
            'slots_changed': [r['slot'] for r, q in zip(editions['original']['rows'], editions['proposed']['rows'])
                              if (r['doi']['disposition'], r['pmid']['disposition'])
                              != (q['doi']['disposition'], q['pmid']['disposition'])]}
    status = 'completed' if all(editions[n]['status'] == 'valid' for n in EDITIONS) else 'partial_failure'
    return {'status': status, 'decision': decisions, 'slots': DESIGN['slots'],
            'registry': {'doi_return_records': len(doi_records), 'pmid_return_records': len(pmid_records),
                         'distinct_med_records': len(merged), 'ambiguous_dois': ambiguous_dois,
                         'intended_slots_without_matching_record': unmatched_intent},
            'editions': editions}


# ---------------------------------------------------------------- GTEx JUNB census

def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def gtex_junb():
    query, problems = DESIGN['query'], []
    request = strict_json(load('gtex_request'))
    url = urlsplit(request['url'])
    params = parse_qs(url.query, strict_parsing=True)
    scoped = {k: params.get(k) == [query[k]] for k in ('gencodeId', 'tissueSiteDetailId', 'datasetId')}
    per_page = params.get('itemsPerPage', [None])
    if request['http'] != 200 or url.netloc != 'gtexportal.org' \
            or url.path != '/api/v2/association/singleTissueEqtl' or not all(scoped.values()) \
            or request['gene'] != query['gencodeId'] or params.get('page', ['0']) != ['0'] \
            or len(per_page) != 1 or not str(per_page[0]).isdigit():
        problems.append('request is not the registered HTTP-200 gtex_v8/Muscle_Skeletal/JUNB page-0 query')

    contract = strict_json(load('gtex_contract'))
    semantics = 'This service returns precomputed significant single tissue eQTLs.'
    names = {p['name'] for p in contract['parameters']}
    if semantics not in contract['description'] or \
            not {'gencodeId', 'tissueSiteDetailId', 'datasetId', 'page', 'itemsPerPage'} <= names:
        problems.append('endpoint contract lacks the documented significant-eQTL semantics or paging parameters')

    response = strict_json(load('gtex_response'))
    records, paging = response['data'], response['paging_info']
    if set(response) != {'data', 'paging_info'} or paging['numberOfPages'] not in ((1,) if records else (0, 1)) or paging['page'] != 0 \
            or paging['totalNumberOfItems'] != len(records) \
            or str(paging['maxItemsPerPage']) != str(per_page[0]) or len(records) > paging['maxItemsPerPage']:
        problems.append(f'incomplete or inconsistent paging {paging} for {len(records)} returned records')
    wrong_scope = [i for i, r in enumerate(records) if any(r.get(k) != v for k, v in query.items())]
    ids = [r.get('variantId') for r in records]
    bad_ids = [i for i, v in enumerate(ids) if not isinstance(v, str) or not v.strip()]
    duplicate_ids = sorted(v for v, n in Counter(ids).items() if n > 1 and isinstance(v, str))
    bad_values = [i for i, r in enumerate(records)
                  if not finite_number(r.get('pValue')) or not 0 < r['pValue'] <= 1 or not finite_number(r.get('nes'))]
    for what, found in (('wrongly scoped records', wrong_scope), ('empty variant IDs', bad_ids),
                        ('duplicate variant IDs', duplicate_ids), ('invalid pValue or nes', bad_values)):
        if found:
            problems.append(f'{what}: {found}')

    valid = not problems
    return {
        'status': 'completed' if valid else 'partial_failure',
        'decision': 'uninterpretable' if not valid else
        'blanket absence refuted for JUNB in GTEx v8 bulk skeletal muscle' if records else
        'narrow query null: zero records in a valid complete return',
        'problems': problems,
        'query': {'url': request['url'], 'http': request['http'], 'scope_matches': scoped,
                  'items_per_page': per_page[0]},
        'contract': {'operation': contract['operationId'], 'summary': contract['summary'],
                     'semantics': semantics if semantics in contract['description'] else None},
        'paging_info': paging,
        'qualifying_records': len(records) if valid else None,
        'records': [{k: r.get(k) for k in ('variantId', 'snpId', 'pValue', 'nes')} for r in records] if valid else None,
        'receipt_utc': DESIGN['receipt'],
        'unit': 'variant–gene association record as stored by the service; not a locus, donor or colocalization',
    }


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
    read_design(design_bytes.decode())

    arm('exp_079_reference_identity', reference_identity)
    arm('exp_079_gtex_junb', gtex_junb)

    report = {
        'iteration': DESIGN['iteration'], 'batch': DESIGN['batch'],
        'status': 'completed' if all(a['status'] == 'completed' for a in ARMS.values()) else 'partial_failure',
        'seeds': [], 'runs': 1, 'inputs': RECEIPTS, **ARMS, 'errors': ERRORS,
        'interpretation_limits': [
            'Each arm is classified independently; a failed arm does not borrow validity from the other.',
            'A matching identifier shows the intended paper is linked, not that the paper supports the sentence citing it.',
            'The proposed list and the intended-paper ledger share Europe PMC metadata; concordance is an editorial '
            'transcription check and cannot detect an erroneous human title adjudication.',
            'An absent optional original PMID is counted as missing, not as a wrong link.',
            'GTEx rows are precomputed significant variant–gene pairs from bulk tissue: not independent loci, donors, '
            'cell-type origin, kinase activity, age effects, trait colocalization or causal signals. Shared p-values '
            'or effect sizes do not identify one locus; no LD analysis or re-testing is performed.',
            'The GTEx receipt time is when the response was saved locally, not when samples were collected or analyzed.',
            'Source documents were inspected before registration; this is a verification, not a blinded discovery.'],
        'provenance': {'registration_commit': PREREG, 'script_sha256': sha256(Path(__file__).read_bytes()),
                       'brief_sha256': sha256((BATCH / 'brief.md').read_bytes()),
                       'design_sha256': sha256(design_bytes), 'results_path': str(out / 'results.json')},
        'environment': {
            'python': platform.python_version(), 'executable': sys.executable, 'platform': platform.platform(),
            'packages_used': {'PyYAML': yaml.__version__}, 'provider': DESIGN['provider'],
            'registered_cpu': DESIGN['cpu'], 'gpu': 'not used', 'command': [sys.executable, *sys.argv],
            'cwd': os.getcwd(), 'started_utc': started, 'finished_utc': utc(),
            'elapsed_seconds': time.perf_counter() - clock},
    }
    digest = publish(out, report)
    print(json.dumps({'status': report['status'], 'results': str(out / 'results.json'), 'sha256': digest,
                      'arms': {name: a['status'] for name, a in ARMS.items()}}))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    sys.exit(main())
