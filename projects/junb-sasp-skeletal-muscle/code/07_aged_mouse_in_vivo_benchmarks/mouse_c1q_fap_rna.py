#!/usr/bin/env python3
"""H114A, registered. One deterministic census of the six GSE309478 FAP culture libraries.

Outcome vocabulary, kept distinct as registered:
  pattern POSITIVE / NEGATIVE data contract verified, decision rule applied to both targets
  pattern UNINTERPRETABLE a registered qualification failed, including malformed or invalid
                                data; decision INCONCLUSIVE; nothing is measured
  pattern NOT_EVALUATED unreadable input, write or runtime failure; status "failed"
"""
import gzip
import hashlib
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import traceback
import zlib
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
REG = "82126c673c96192d38ff249f2350701ab76a5995"
OUTPUT = BATCH / "run/results.json"
SERIES, TAXON, ORGANISM = "GSE309478", "10090", "Mus musculus"
TARGETS = {"Col1a1": "12842", "Axin2": "12006"}  # design.yaml targets (NCBI Gene IDs)
GROUPS = {"treated": ("C1q1", "C1q2", "C1q3"), "vehicle": ("CONTROL1", "CONTROL2", "CONTROL3")}  # design.yaml groups
ARM = {label: arm for arm, labels in GROUPS.items() for label in labels}
# brief.md UNIT OF ANALYSIS: only the matching arm/replicate label links a count header to its GEO record.
# Deposited GEO titles and treatment characteristics (family.soft.gz). GEO library names (Sample 1-6) are not used.
TITLE = {"C1q1": "C1q_1", "C1q2": "C1q_2", "C1q3": "C1q_3",
         "CONTROL1": "Control 1", "CONTROL2": "Control 2", "CONTROL3": "Control 3"}
TREATMENT = {"treated": "C1q", "vehicle": "vehicle control"}
SUPPLEMENT = "GSE309478_Processed_data_FAP_control_C1q.txt.gz"  # the series' one processed table (sources.md)
HEADER = re.compile(r"featureCounts on (\S+): Counts")
GENE_ID = re.compile(r"[1-9][0-9]*")  # canonical NCBI Gene ID, so string equality is numeric equality
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
MISSING = {"", "NA", "N/A"}
RANK_RULE = ("100 x (rows strictly below + rows equal / 2) / N within one library column over all N released Gene IDs; "
             "'equal' counts every row with a numerically equal deposited value, the target row included.")


def mounted(path):
    """Same findmnt contract as batches 111-113, including under autofs."""
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(NAS):
        raise OSError(f"Outside NAS: {resolved}")
    mounts = subprocess.check_output(["findmnt", "-rnT", str(resolved), "-o", "TARGET,FSTYPE"], text=True)
    if f"{NAS} cifs" not in mounts.splitlines():
        raise OSError(f"Missing CIFS mount for {resolved}")
    return resolved


def save(exp):
    directory = mounted(OUTPUT.parent)
    fd, name = tempfile.mkstemp(dir=directory, prefix=".results.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as tmp:
            json.dump({"status": exp["status"], "exp_114_c1q": exp}, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(name, directory / OUTPUT.name)
    finally:
        Path(name).unlink(missing_ok=True)


def registered(name):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REG}:experiments/batch_114/{name}"])


def q(x):
    return None if x is None else {"exact": str(x), "value": float(x)}


def capture(errors, name, function, *args):
    """Isolate descriptive stages so an operational failure there cannot discard the primary."""
    try:
        return function(*args)
    except Exception as exc:
        errors[name] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        return None


def need(failures, ok, message):
    if not ok:
        failures.append(message)
    return bool(ok)


def lines(text):
    rows = text.split("\n")
    if rows[-1] == "":
        rows.pop()  # terminal newline
    return rows


def classify(raw):
    if raw in MISSING:
        return "missing", None
    try:
        d = Decimal(raw)
    except InvalidOperation:
        return "nonnumeric", None
    if not d.is_finite():
        return "nonfinite", None
    if not NUMBER.fullmatch(raw):
        return "nonnumeric", None  # Decimal() also accepts padding and digit underscores
    if d < 0:
        return "negative", None
    return ("zero" if d == 0 else "positive"), d


def scan(text, failures, exp):
    """Six-column header, full feature universe and every measurement cell, before any target is read."""
    rows = [line.split("\t") for line in lines(text)]
    header = rows[0] if rows else []
    labels = [m[1] if (m := HEADER.fullmatch(h)) else None for h in header[1:]]
    exp["matrix_qc"] = dict(header=header, columns=labels)
    if not need(failures, header[:1] == [""] and len(labels) == len(ARM) and set(labels) == set(ARM),
                f"Header must be a blank identifier field and one 'featureCounts on X: Counts' field per registered label; found {header}"):
        return None
    cells = {c: Counter() for c in labels}
    values = {c: [] for c in labels}
    ids, malformed, invalid = Counter(), [], []
    hits = {g: [] for g in TARGETS.values()}
    for line, row in enumerate(rows[1:], 2):
        if row[0] in hits:
            hits[row[0]].append(dict(line=line, fields=row))
        if len(row) != len(header):
            malformed.append(line)  # includes blank lines
            continue
        ids[row[0]] += 1
        if not GENE_ID.fullmatch(row[0]):
            invalid.append(line)
        for c, raw in zip(labels, row[1:]):
            kind, d = classify(raw)
            cells[c][kind] += 1
            if d is not None:
                values[c].append(d)
    n = len(rows) - 1
    duplicated = sorted(i for i, k in ids.items() if k > 1)
    need(failures, n > 0, "Matrix has no feature rows")
    need(failures, not malformed, f"{len(malformed)} malformed rows (field count differs from header); first lines {malformed[:20]}")
    need(failures, not invalid, f"{len(invalid)} rows with invalid Gene IDs; first lines {invalid[:20]}")
    need(failures, not duplicated, f"{len(duplicated)} Gene IDs on more than one row; first {duplicated[:20]}")
    audit = {}
    for c in labels:
        v, k = values[c], cells[c]
        bad = {kind: k[kind] for kind in ("missing", "nonnumeric", "nonfinite", "negative") if k[kind]}
        need(failures, not bad, f"{c}: invalid measurement cells {bad}")
        need(failures, len(set(v)) > 1, f"{c}: fewer than two distinct valid values (constant column)")
        positive = [d for d in v if d > 0]
        fractional = sum(d != d.to_integral_value() for d in v)
        audit[c] = dict(arm=ARM[c], valid=len(v), positive=k["positive"], zero=k["zero"], **bad,
                        zero_fraction=q(Fraction(k["zero"], n)) if n else None, fractional=fractional,
                        fractional_fraction=q(Fraction(fractional, n)) if n else None, distinct_values=len(set(v)),
                        min=q(min(v)) if v else None, max=q(max(v)) if v else None,
                        min_positive=q(min(positive)) if positive else None)
    for symbol, gid in TARGETS.items():
        need(failures, len(hits[gid]) == 1, f"{symbol} ({gid}): {len(hits[gid])} matrix rows")
    exp["matrix_qc"].update(
        feature_rows=n, malformed_rows=len(malformed), invalid_id_rows=len(invalid), duplicated_ids=len(duplicated),
        distinct_gene_ids=len(ids), target_rows={s: len(hits[g]) for s, g in TARGETS.items()}, libraries=audit,
        note="Released feature universe only; no exclusion, imputation or correction. Fractions are of all feature rows.")
    return labels, {c: sorted(values[c]) for c in labels}, hits, set(ids)


def mapping(text, ids, failures):
    """Each registered Gene ID to taxon and symbol, and each symbol back to one mouse Gene ID (NCBI gene_info)."""
    rows = lines(text)
    header = rows[0].split("\t") if rows else []
    if not need(failures, header[:3] == ["#tax_id", "GeneID", "Symbol"], f"gene_info header begins {header[:3]}"):
        return None
    by_id = {g: [] for g in TARGETS.values()}
    by_symbol = {s: [] for s in TARGETS}
    mouse, malformed = set(), 0
    for row in rows[1:]:
        f = row.split("\t", 3)
        if len(f) < 3:
            malformed += 1
            continue
        tax, gid, symbol = f[:3]
        if tax == TAXON:
            mouse.add(gid)
            if symbol in by_symbol:
                by_symbol[symbol].append(gid)
        if gid in by_id:
            by_id[gid].append([tax, symbol])
    need(failures, not malformed, f"gene_info: {malformed} rows with fewer than three fields")
    for symbol, gid in TARGETS.items():
        need(failures, by_id[gid] == [[TAXON, symbol]] and by_symbol[symbol] == [gid],
             f"{symbol}: Gene ID {gid} must map one-to-one to taxon {TAXON} symbol {symbol}; "
             f"ID rows {by_id[gid]}, mouse IDs for symbol {by_symbol[symbol]}")
    return dict(targets={s: dict(gene_id=g, gene_info_rows=by_id[g], mouse_ids_for_symbol=by_symbol[s])
                         for s, g in TARGETS.items()},
                matrix_ids=len(ids), matrix_ids_in_current_mouse_gene_info=len(ids & mouse),
                note="Descriptive coverage; IDs absent from the current NCBI file stay in the released universe.")


def soft(text):
    entities = []
    for line in lines(text):
        if line.startswith("^"):
            kind, _, ident = line[1:].partition(" = ")
            entities.append((kind, ident, {}))
        elif line.startswith("!") and entities:
            key, _, value = line[1:].partition(" = ")
            entities[-1][2].setdefault(key, []).append(value)
    return entities


def tsv(text, name, required, failures):
    rows = [r.split("\t") for r in lines(text)]
    header = rows[0] if rows else []
    need(failures, set(required) <= set(header), f"{name}: header lacks {sorted(set(required) - set(header))}")
    bad = [i for i, r in enumerate(rows[1:], 2) if len(r) != len(header)]
    need(failures, not bad, f"{name}: malformed lines {bad}")
    return [dict(zip(header, r)) for r in rows[1:] if len(r) == len(header)]


def join(texts, failures, exp):
    """GEO series -> GSM (title, treatment) -> BioSample/SRX -> ENA run -> runinfo, one-to-one; all failed gates recorded."""
    entities = soft(texts["family.soft.gz"])
    series = [e for e in entities if e[0] == "SERIES"]
    need(failures, len(series) == 1 and series[0][1] == SERIES, "SOFT must hold exactly one GSE309478 series record")
    s = series[0][2] if series else {}
    supplementary = s.get("Series_supplementary_file", [])
    need(failures, [u.rsplit("/", 1)[-1] for u in supplementary] == [SUPPLEMENT],
         f"Series must list exactly one processed table, {SUPPLEMENT}; found {supplementary}")
    need(failures, s.get("Series_platform_taxid") == [TAXON] and s.get("Series_sample_taxid") == [TAXON], "Series taxon")
    projects = [m[1] for v in s.get("Series_relation", []) if (m := re.fullmatch(r"BioProject: \S*/(PRJNA\d+)", v))]
    need(failures, len(projects) == 1, "Series must name exactly one BioProject")
    samples = [e for e in entities if e[0] == "SAMPLE"]
    geo = {ident: f for _, ident, f in samples}
    listed = s.get("Series_sample_id", [])
    need(failures, len(samples) == len(geo) == len(listed) == len(set(listed)) == len(ARM) and set(listed) == set(geo),
         "SOFT must hold six distinct GSM records matching the series list")
    by_title = {}
    for gsm, f in geo.items():
        by_title.setdefault(tuple(f.get("Sample_title", [])), []).append(gsm)
    ena = tsv(texts["ena.tsv"], "ena.tsv", ("run_accession", "sample_accession", "secondary_sample_accession",
                                            "library_name", "experiment_accession", "study_accession"), failures)
    runinfo = tsv(texts["runinfo.tsv"], "runinfo.tsv", ("run_accession", "library_name", "library_layout"), failures)
    need(failures, len(ena) == len(runinfo) == len(ARM), "ENA and runinfo must each list six runs")
    libraries = exp["libraries"] = {}
    for label, arm in ARM.items():
        rec = libraries[label] = dict(arm=arm, replicate_label=label)
        gsms = by_title.get((TITLE[label],), [])
        if not need(failures, len(gsms) == 1, f"{label}: {len(gsms)} GSM records titled {TITLE[label]!r}"):
            continue
        gsm = gsms[0]
        f, ch = geo[gsm], {}
        for v in f.get("Sample_characteristics_ch1", []):
            key, sep, value = v.partition(": ")
            if sep:
                ch.setdefault(key, []).append(value)
        rel = f.get("Sample_relation", [])
        biosample = [x for v in rel if v.startswith("BioSample: ") for x in re.findall(r"SAMN\d+", v)]
        srx = [x for v in rel if v.startswith("SRA: ") for x in re.findall(r"SRX\d+", v)]
        rec.update(gsm=gsm, title=f.get("Sample_title"), geo_library_name=f.get("Sample_description"),
                   treatment=ch.get("treatment"), cell_type=ch.get("cell type"), tissue=ch.get("tissue"),
                   genotype=ch.get("genotype"))
        need(failures, f.get("Sample_geo_accession") == [gsm] and f.get("Sample_series_id") == [SERIES], f"{label}: GSM accession/series")
        need(failures, ch.get("treatment") == [TREATMENT[arm]], f"{label}: treatment {ch.get('treatment')} is not {TREATMENT[arm]!r}")
        need(failures, f.get("Sample_taxid_ch1") == [TAXON] and f.get("Sample_organism_ch1") == [ORGANISM], f"{label}: GEO species")
        if not need(failures, len(biosample) == len(srx) == 1, f"{label}: GEO must name one BioSample and one SRA experiment"):
            continue
        runs = [r for r in ena if r.get("library_name") == gsm]
        if not need(failures, len(runs) == 1, f"{label}: {len(runs)} ENA runs carry {gsm}"):
            continue
        e = runs[0]
        rec.update(biosample=e.get("sample_accession"), srs=e.get("secondary_sample_accession"),
                   srx=e.get("experiment_accession"), srr=e.get("run_accession"), study=e.get("study_accession"))
        need(failures, biosample == [rec["biosample"]] and srx == [rec["srx"]], f"{label}: GEO BioSample/SRX differ from ENA")
        need(failures, projects == [rec["study"]], f"{label}: ENA study differs from the series BioProject")
        info = [r for r in runinfo if r.get("run_accession") == rec["srr"]]
        if need(failures, len(info) == 1 and info[0].get("library_name") == gsm, f"{label}: runinfo must hold one {rec['srr']} for {gsm}"):
            rec.update(layout=info[0].get("library_layout"), instrument=info[0].get("instrument_model"),
                       read_count=info[0].get("read_count"))
    for level in ("gsm", "biosample", "srs", "srx", "srr"):
        found = [r.get(level) for r in libraries.values()]
        need(failures, all(found) and len(set(found)) == len(ARM), f"Six distinct nonblank {level} accessions required")
    exp["provenance"] = dict(
        series_title=s.get("Series_title"), series_supplementary_files=supplementary, bioproject=projects,
        sample_fields={k: sorted({v for f in geo.values() for v in f.get(k, [])}) for k in (
            "Sample_source_name_ch1", "Sample_growth_protocol_ch1", "Sample_extract_protocol_ch1",
            "Sample_treatment_protocol_ch1", "Sample_data_processing")},
        join="matrix label to GEO title and treatment only; GEO library names are recorded, not used",
        independent_mice="unknown", pairing="none; all nine cross-arm label pairs, never by numeric suffix",
        field_conflicts="recorded as deposited (sources.md); not registered gates")


def measure(symbol, hit, labels, ordered):
    """brief.md MEASUREMENT for one target: exact per-library counts and percentile, and the extreme gap."""
    fields, lib = hit["fields"], {}
    for label, raw in zip(labels, fields[1:]):
        x, xs = classify(raw)[1], ordered[label]
        less, upto = bisect_left(xs, x), bisect_right(xs, x)
        equal = upto - less
        lib[label] = dict(raw=raw, value=x, less=less, equal=equal, above=len(xs) - upto, N=len(xs),
                          percentile=Fraction(100 * (2 * less + equal), 2 * len(xs)))  # 100 (less + equal/2) / N
    t = [lib[c]["percentile"] for c in GROUPS["treated"]]
    v = [lib[c]["percentile"] for c in GROUPS["vehicle"]]
    m = dict(libraries=lib, tmin=min(t), tmax=max(t), vmin=min(v), vmax=max(v))
    m["gap"] = gap = m["tmin"] - m["vmax"]
    ordering = ("separated" if gap > 0 else "tied_at_extreme" if gap == 0
                else "reversed" if m["tmax"] < m["vmin"] else "overlapping")
    out = dict(gene_id=TARGETS[symbol], line=hit["line"], raw_row=fields,
               libraries={c: dict(arm=ARM[c], raw=r["raw"], value=q(r["value"]), rows_below=r["less"],
                                  rows_equal_including_target=r["equal"], rows_above=r["above"], N=r["N"],
                                  percentile=q(r["percentile"])) for c, r in lib.items()},
               treated_minimum=q(m["tmin"]), treated_maximum=q(m["tmax"]), vehicle_minimum=q(m["vmin"]),
               vehicle_maximum=q(m["vmax"]), gap_min_treated_minus_max_vehicle=q(gap), gap_positive=gap > 0,
               ordering=ordering)
    return m, out


def tally(pairs, double_zero_as_tie):
    c = Counter("equal" if double_zero_as_tie and p["double_zero"] else p["result"] for p in pairs)
    return dict(treated_higher=c["treated_higher"], equal=c["equal"], vehicle_higher=c["vehicle_higher"])


def diagnostics(m):
    """Registered descriptive diagnostics; none changes the decision."""
    lib = m["libraries"]
    pairs = []
    for t in GROUPS["treated"]:
        for v in GROUPS["vehicle"]:
            d = lib[t]["percentile"] - lib[v]["percentile"]
            pairs.append(dict(treated=t, vehicle=v, difference=q(d),
                              result="treated_higher" if d > 0 else "equal" if d == 0 else "vehicle_higher",
                              double_zero=lib[t]["value"] == 0 == lib[v]["value"]))
    registered_tally = tally(pairs, False)
    if len(pairs) != 9 or (registered_tally["treated_higher"] == 9) != (m["gap"] > 0):
        raise RuntimeError("The nine-pair tally disagrees with the extreme gap")
    pct = {a: sum((lib[c]["percentile"] for c in cs), Fraction(0)) / len(cs) for a, cs in GROUPS.items()}
    raw = {a: sum((Fraction(lib[c]["value"]) for c in cs), Fraction(0)) / len(cs) for a, cs in GROUPS.items()}
    at = {k: [c for c in GROUPS[a] if lib[c]["percentile"] == m[k]]
          for k, a in (("tmin", "treated"), ("tmax", "treated"), ("vmin", "vehicle"), ("vmax", "vehicle"))}
    n = lib[GROUPS["vehicle"][0]]["N"]
    top = Fraction(100 * (2 * n - 1), 2 * n)
    return dict(
        labeled_pairs=pairs,
        pair_counts=dict(n=len(pairs), registered=registered_tally, double_zero_as_tie=tally(pairs, True),
                         double_zero_pairs=[f"{p['treated']}|{p['vehicle']}" for p in pairs if p["double_zero"]],
                         note="Nine between-group differences share libraries; not nine independent comparisons."),
        percentile_means=dict(treated=q(pct["treated"]), vehicle=q(pct["vehicle"]),
                              treated_minus_vehicle_points=q(pct["treated"] - pct["vehicle"])),
        deposited_scale_means=dict(treated=q(raw["treated"]), vehicle=q(raw["vehicle"]),
                                   treated_minus_vehicle=q(raw["treated"] - raw["vehicle"]),
                                   direction=("treated_higher" if raw["treated"] > raw["vehicle"] else "equal"
                                              if raw["treated"] == raw["vehicle"] else "vehicle_higher"),
                                   note="Deposited unit unverified; descriptive only."),
        extreme_contributors=dict(treated_minimum=at["tmin"], treated_maximum=at["tmax"],
                                  vehicle_minimum=at["vmin"], vehicle_maximum=at["vmax"],
                                  gap_setting_pairs=[f"{t}|{v}" for t in at["tmin"] for v in at["vmax"]],
                                  zero_target_libraries=[c for c, r in lib.items() if r["value"] == 0]),
        rank_ceiling=dict(vehicle_maximum_libraries={c: dict(rows_above=lib[c]["above"], rows_equal=lib[c]["equal"],
                                                             N=lib[c]["N"]) for c in at["vmax"]},
                          highest_attainable_percentile=q(top), vehicle_maximum_headroom_points=q(top - m["vmax"])),
        CONTROL3=dict(percentile=q(lib["CONTROL3"]["percentile"]), sets_vehicle_maximum="CONTROL3" in at["vmax"],
                      sets_vehicle_minimum="CONTROL3" in at["vmin"]))


def run(exp):
    design = registered("design.yaml").decode()
    for line in ("id: exp_114_c1q", "hypothesis: H114A", "accession: GSE309478",
                 "targets: {Col1a1: 12842, Axin2: 12006}",
                 "groups: {treated: [C1q1, C1q2, C1q3], vehicle: [CONTROL1, CONTROL2, CONTROL3]}",
                 'rank: "100 * (less + equal/2) / N; all common distinct released features"',
                 "gap: minimum treated percentile minus maximum vehicle percentile",
                 "positive: both gaps strictly positive"):
        if line not in design:
            raise RuntimeError(f"Script constants disagree with registered design.yaml: {line!r}")
    payload, audit = {}, exp["input_validation"]
    for line in registered("inputs.sha256").decode().splitlines():
        expected, rel = line.split(maxsplit=1)
        path = ROOT / rel
        data = mounted(path).read_bytes()  # an unavailable source is an operational failure
        digest = hashlib.sha256(data).hexdigest()
        audit[path.name] = dict(path=rel, resolved=str(path.resolve()), bytes=len(data), expected_sha256=expected,
                                sha256=digest, status="verified" if digest == expected else "mismatch")
        payload[path.name] = data
    failures = exp["qualification"]["failures"]
    failures += [f"Checksum mismatch: {n}" for n, r in audit.items() if r["status"] != "verified"]
    if failures:
        return  # registered UNINTERPRETABLE; unverified bytes are not parsed
    texts = {}
    for name, data in payload.items():
        try:
            texts[name] = (gzip.decompress(data) if name.endswith(".gz") else data).decode("utf-8")
        except (EOFError, zlib.error, gzip.BadGzipFile, UnicodeDecodeError) as exc:
            failures.append(f"Malformed {name}: not decodable text ({type(exc).__name__}: {exc})")
    if failures:
        return
    scanned = scan(texts["matrix.txt.gz"], failures, exp)
    exp["gene_mapping"] = mapping(texts["geneinfo.gz"], scanned[3] if scanned else set(), failures)
    join(texts, failures, exp)
    if failures:
        return
    labels, ordered, hits, _ = scanned
    measured = {}
    for symbol, gid in TARGETS.items():
        measured[symbol], exp["targets"][symbol] = measure(symbol, hits[gid][0], labels, ordered)
    gaps = {s: m["gap"] for s, m in measured.items()}
    positive = all(g > 0 for g in gaps.values())
    exp.update(pattern="POSITIVE" if positive else "NEGATIVE", decision="SUPPORTED" if positive else "REFUTED",
               non_positive_targets=[s for s, g in gaps.items() if g <= 0])
    for symbol, m in measured.items():
        exp["targets"][symbol]["diagnostics"] = capture(exp["errors"], f"{symbol} diagnostics", diagnostics, m)


def main():
    mounted(OUTPUT.parent)  # refuse to start without the NAS output mount; nothing can be written
    exp = dict(status="running", experiment="exp_114_c1q", hypothesis="H114A", pattern="NOT_EVALUATED",
               decision="NOT_EVALUATED", registration=REG, rank_rule=RANK_RULE,
               estimand=("Within-library percentile of Col1a1 (12842) and Axin2 (12006) in each of six labeled "
                         "GSE309478 columns (3 C1q, 3 vehicle); per gene, minimum treated minus maximum vehicle. "
                         "A census of the deposited release: no sampling interval, no animal-level inference."),
               input_validation={}, qualification=dict(failures=[]), targets={}, errors={},
               artifact=str(OUTPUT.resolve()),
               environment=dict(python=sys.version, platform=platform.platform(), host=socket.gethostname(),
                                command=shlex.join([sys.executable, *sys.argv]), cwd=os.getcwd(),
                                git_head=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                                        text=True).stdout.strip() or None,
                                packages="standard library only", compute="local CPU", gpu_used=None, cuda_used=None,
                                runs=1, seeds=[], randomness="none; deterministic census",
                                started_utc=datetime.now(timezone.utc).isoformat(),
                                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    try:
        run(exp)
        if exp["qualification"]["failures"]:
            exp.update(pattern="UNINTERPRETABLE", decision="INCONCLUSIVE", status="uninterpretable")
        else:
            exp["status"] = "partial" if exp["errors"] else "completed"
    except Exception as exc:
        exp["errors"]["driver"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        exp.update(status="failed", pattern="NOT_EVALUATED", decision="NOT_EVALUATED")
    exp["environment"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save(exp)
    print(json.dumps({k: exp[k] for k in ("status", "pattern", "decision")} | {"errors": sorted(exp["errors"])}))
    return int(exp["status"] not in ("completed", "uninterpretable") or bool(exp["errors"]))


if __name__ == "__main__":
    sys.exit(main())
