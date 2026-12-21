#!/usr/bin/env python3
"""H113A, registered. One deterministic census of the twelve GSE341601 gastrocnemius libraries.

Outcome vocabulary, kept distinct as registered:
  pattern POSITIVE / NEGATIVE verified primary data, decision rule applied
  pattern UNINTERPRETABLE a qualification gate failed (checksum, join, scale, primary row)
  pattern NOT_EVALUATED source unavailable or runtime failure; status "failed"
"""
import csv
import gzip
import hashlib
import io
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
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
REG = "ffd63011ae9d106197d667613377a32ea57756b5"
INPUT = ROOT / "data/runs/iteration_113/inputs"
OUTPUT = BATCH / "run/results.json"
SERIES = "GSE341601"
ARMS = {"Y": "Young", "A": "Aged", "T": "Aged_UA30"}  # design.yaml arms
# GEO title prefix, initiation age in months and treatment per arm (sources.md: 2 or 18.5 months; saline or UA-30).
EXPECTED = {"Y": ("Young", Decimal("2"), "saline"), "A": ("Aged", Decimal("18.5"), "saline"),
            "T": ("UA-30-treated aged", Decimal("18.5"), "UA-30")}
PER_ARM = 4
PRIMARY, SECONDARY = "Col1a1", "Myh3"
ANNOTATION = ["Track_id", "Gene_Name", "Locus", "Strand", "Gene_Type"]
MISSING = {"", "NA", "N/A"}
PARTITIONS = 34650  # 12! / (4!)^3


def mounted(path):
    """Same findmnt contract as batches 111-112, including under autofs."""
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
            json.dump({"status": exp["status"], "exp_113_gastro": exp}, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(name, directory / OUTPUT.name)
    finally:
        Path(name).unlink(missing_ok=True)


def registered(name):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REG}:experiments/batch_113/{name}"])


def q(x):
    return None if x is None else {"exact": str(x), "value": float(x)}


def capture(errors, name, function, *args):
    """Isolate descriptive stages so an operational failure there cannot discard the primary."""
    try:
        return function(*args)
    except Exception as exc:
        errors[name] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        return None


def classify(raw):
    s = raw.strip()
    if s in MISSING:
        return "missing", None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return "nonnumeric", None
    if not d.is_finite():
        return "nonfinite", None
    if d < 0:
        return "negative", None
    return ("zero" if d == 0 else "positive"), d


def scan(data):
    """Feature-universe characterization and sample-wise cell audit over every deposited row."""
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader)
        width, samples = len(header), header[len(ANNOTATION):]
        cells = {s: Counter() for s in samples}
        low, high = {}, {}
        types, names, tracks = Counter(), Counter(), Counter()
        rows = blank = 0
        malformed = []
        hits = {PRIMARY: [], SECONDARY: []}
        near = {PRIMARY: [], SECONDARY: []}
        for line, row in enumerate(reader, 2):
            if not row:
                blank += 1
                continue
            rows += 1
            name = row[1] if len(row) > 1 else None
            if name in hits:
                hits[name].append(dict(line=line, fields=row))
            for marker in near:
                if name is not None and name != marker and name.strip().casefold() == marker.casefold():
                    near[marker].append(dict(line=line, Gene_Name=name))
            if len(row) != width:
                malformed.append(line)
                continue
            tracks[row[0]] += 1
            names[name] += 1
            types[row[4]] += 1
            for s, raw in zip(samples, row[len(ANNOTATION):]):
                kind, d = classify(raw)
                cells[s][kind] += 1
                if d is not None:
                    low[s] = d if s not in low else min(low[s], d)
                    high[s] = d if s not in high else max(high[s], d)
    wellformed = rows - len(malformed)
    audit = {}
    for s, c in cells.items():
        invalid = c["nonnumeric"] + c["nonfinite"] + c["negative"]
        audit[s] = dict(positive=c["positive"], zero=c["zero"], missing=c["missing"], invalid=invalid,
                        nonnumeric=c["nonnumeric"], nonfinite=c["nonfinite"], negative=c["negative"],
                        valid=c["positive"] + c["zero"], min_valid=str(low[s]) if s in low else None,
                        max_valid=str(high[s]) if s in high else None)
    qc = dict(header=header, feature_rows=rows, wellformed_rows=wellformed, malformed_rows=len(malformed),
              malformed_lines_first20=malformed[:20], blank_lines=blank, gene_type_counts=dict(types.most_common()),
              distinct_gene_names=len(names), blank_gene_name_rows=names[""],
              gene_names_on_multiple_rows=sum(n > 1 for n in names.values()),
              track_ids_on_multiple_rows=sum(n > 1 for n in tracks.values()), sample_cell_audit=audit,
              exact_marker_rows={m: len(v) for m, v in hits.items()}, case_or_space_variant_rows=near,
              note="Deposited feature universe only; upstream row selection is possible and not reversed here.")
    return header, hits, qc


def soft(data):
    entities = []
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
            if line.startswith("^"):
                kind, _, ident = line[1:].partition(" = ")
                entities.append((kind, ident, {}))
            elif line.startswith("!") and entities:
                key, _, value = line[1:].partition(" = ")
                entities[-1][2].setdefault(key, []).append(value)
    return entities


def geo_sample(f):
    chars = {}
    for v in f.get("Sample_characteristics_ch1", []):
        key, sep, value = v.partition(": ")
        if sep:
            chars.setdefault(key, []).append(value)
    desc, rel = f.get("Sample_description", []), f.get("Sample_relation", [])
    return dict(
        accession=f.get("Sample_geo_accession", []), title=f.get("Sample_title", []), series=f.get("Sample_series_id", []),
        library=[v.removeprefix("Library name: ") for v in desc if v.startswith("Library name: ")],
        column=[m[1] for v in desc if (m := re.search(r"corresponding processed-matrix column: (\S+)$", v))],
        replicate=[m[1] for v in desc if (m := re.match(r"Independent biological replicate (\d+);", v))],
        source=f.get("Sample_source_name_ch1", []), organism=f.get("Sample_organism_ch1", []),
        taxid=f.get("Sample_taxid_ch1", []), characteristics=chars,
        biosample=[x for v in rel if v.startswith("BioSample: ") for x in re.findall(r"SAMN\d+", v)],
        srx=[x for v in rel if v.startswith("SRA: ") for x in re.findall(r"SRX\d+", v)])


def biosamples(data):
    root = ET.fromstring(data)
    out = {}
    for b in root.findall("BioSample"):
        ids, attributes = {}, {}
        for i in b.findall("Ids/Id"):
            ids.setdefault(i.get("db"), []).append(i.text)
        for a in b.findall("Attributes/Attribute"):
            attributes.setdefault(a.get("attribute_name"), []).append(a.text)
        organism = b.find("Description/Organism")
        out.setdefault(b.get("accession"), []).append(dict(
            ids=ids, title=b.findtext("Description/Title"), attributes=attributes,
            taxid=organism.get("taxonomy_id") if organism is not None else None,
            organism=b.findtext("Description/Organism/OrganismName")))
    return len(root.findall("BioSample")), out


def join(payload, header, failures, exp):
    """One-to-one GEO/BioSample/ENA/matrix-column chain; every failed gate is recorded, not just the first."""
    def need(ok, message):
        if not ok:
            failures.append(message)
        return bool(ok)

    entities = soft(payload["family.soft.gz"])
    series = [e for e in entities if e[0] == "SERIES"]
    need(len(series) == 1 and series[0][1] == SERIES, "SOFT must hold exactly one GSE341601 series record")
    sattr = series[0][2] if series else {}
    supplementary = sattr.get("Series_supplementary_file", [])
    need(len(supplementary) == 1 and supplementary[0].endswith("_gene_FPKM.tsv.gz"),
         "Scale: the series must list exactly one supplementary matrix, named as gene-level FPKM")
    sample_entities = [e for e in entities if e[0] == "SAMPLE"]
    geo = {e[1]: geo_sample(e[2]) for e in sample_entities}
    series_ids = sattr.get("Series_sample_id", [])
    need(len(sample_entities) == len(geo) == len(series_ids) == len(set(series_ids)) == 3 * PER_ARM
         and set(series_ids) == set(geo), "SOFT must hold twelve distinct GSM records matching the series list")
    need(header[:len(ANNOTATION)] == ANNOTATION, f"Matrix annotation columns must be {ANNOTATION}")
    samples = header[len(ANNOTATION):]
    need(len(samples) == len(set(samples)) == 3 * PER_ARM, "Matrix must hold twelve distinct sample columns")
    by_column = {}
    for gsm, g in geo.items():
        for column in g["column"]:
            by_column.setdefault(column, []).append(gsm)
    need(set(by_column) == set(samples) and all(len(v) == 1 for v in by_column.values())
         and all(len(g["column"]) == 1 for g in geo.values()), "GSM processed-column names must map one-to-one onto matrix columns")

    ena = list(csv.DictReader(io.StringIO(payload["ena.tsv"].decode("utf-8-sig")), delimiter="\t"))
    need(len(ena) == 3 * PER_ARM, "ENA must list twelve runs")
    for field in ("run_accession", "sample_accession", "secondary_sample_accession", "library_name", "experiment_accession"):
        need(all(r.get(field) for r in ena) and len({r.get(field) for r in ena}) == len(ena), f"ENA {field} values must be distinct and nonblank")
    studies = sorted({r.get("study_accession") for r in ena})
    need(len(studies) == 1, "ENA runs must share one study")
    n_bio, bio = biosamples(payload["biosamples.xml"])
    need(n_bio == len(bio) == 3 * PER_ARM, "BioSample XML must hold twelve distinct records")

    libraries = exp["libraries"] = {}
    arm_of = {v: k for k, v in ARMS.items()}
    for column in samples:
        rec = libraries[column] = dict(column=column)
        m = re.fullmatch(r"(Young|Aged_UA30|Aged)_([1-9]\d*)", column)
        if not need(m, f"{column}: not a registered arm column"):
            continue
        arm, n = arm_of[m[1]], m[2]
        rec.update(arm=arm, column_replicate=int(n))
        gsms = by_column.get(column, [])
        if not need(len(gsms) == 1, f"{column}: {len(gsms)} GSM records name this column"):
            continue
        gsm = gsms[0]
        g, ch = geo[gsm], geo[gsm]["characteristics"]
        prefix, age, treatment = EXPECTED[arm]
        ages = [Decimal(x) for v in ch.get("cell type", []) for x in re.findall(r"(\d+(?:\.\d+)?) months at treatment initiation", v)]
        treatments = ["UA-30" if "UA-30" in v else "saline" if v.startswith("saline") else "unrecognized" for v in ch.get("treatment", [])]
        rec["geo"] = dict(gsm=gsm, title=g["title"], library=g["library"], replicate=g["replicate"], tissue=ch.get("tissue"),
                          strain=ch.get("strain"), initiation_age_text=ch.get("cell type"), initiation_age_months=[str(a) for a in ages],
                          treatment=ch.get("treatment"), treatment_class=treatments)
        need(g["accession"] == [gsm] and g["series"] == [SERIES], f"{column}: GSM accession/series")
        need(g["library"] == [column], f"{column}: GEO library name differs from processed column")
        need(g["title"] == [f"{prefix} gastrocnemius muscle, biological replicate {n}"] and g["replicate"] == [n],
             f"{column}: GEO title/description arm or replicate disagrees with the column")
        need(g["source"] == ch.get("tissue") == ["gastrocnemius muscle"], f"{column}: tissue")
        need(ch.get("strain") == ["C57BL/6J"], f"{column}: strain")
        need(g["organism"] == ["Mus musculus"] and g["taxid"] == ["10090"], f"{column}: GEO species")
        need(ages == [age], f"{column}: initiation age is not the registered {age} months")
        need(treatments == [treatment], f"{column}: treatment is not registered {treatment}")
        runs = [r for r in ena if r.get("library_name") == gsm]
        if not need(len(runs) == 1, f"{column}: {len(runs)} ENA runs carry {gsm}"):
            continue
        e = runs[0]
        rec.update(gsm=gsm, biosample=e["sample_accession"], srs=e["secondary_sample_accession"],
                   srx=e["experiment_accession"], srr=e["run_accession"], study=e.get("study_accession"))
        need(g["biosample"] == [e["sample_accession"]], f"{column}: GEO BioSample link differs from ENA")
        need(g["srx"] == [e["experiment_accession"]], f"{column}: GEO SRA experiment link differs from ENA")
        records = bio.get(e["sample_accession"], [])
        if not need(len(records) == 1, f"{column}: {len(records)} BioSample XML records"):
            continue
        b = records[0]
        rec["biosample_xml"] = b
        need(b["ids"].get("BioSample") == [e["sample_accession"]] and b["ids"].get("GEO") == [gsm]
             and b["ids"].get("SRA") == [e["secondary_sample_accession"]], f"{column}: BioSample identifiers")
        need(g["title"] == [b["title"]], f"{column}: BioSample title differs from GEO")
        need(b["taxid"] == "10090" and b["organism"] == "Mus musculus", f"{column}: BioSample species")
        for key, value in (("tissue", ch.get("tissue")), ("strain", ch.get("strain")), ("cell type", ch.get("cell type")),
                           ("treatment", ch.get("treatment")), ("source_name", g["source"])):
            need(value and b["attributes"].get(key) == value, f"{column}: BioSample {key} differs from GEO")

    for level in ("gsm", "biosample", "srs", "srx", "srr"):
        need(len({r[level] for r in libraries.values() if level in r}) == 3 * PER_ARM, f"Twelve distinct {level} accessions required")
    counts = Counter(r.get("arm") for r in libraries.values())
    need(counts == Counter({a: PER_ARM for a in ARMS}), f"Arm counts must be four each; observed {dict(counts)}")
    sex = sorted({f"{k}={v}" for g in geo.values() for k, vs in g["characteristics"].items() if re.search(r"sex|gender", k, re.I) for v in vs}
                 | {f"{k}={v}" for rs in bio.values() for r in rs for k, vs in r["attributes"].items() if re.search(r"sex|gender", k, re.I) for v in vs})
    exp["provenance_audit"] = dict(
        series_supplementary_files=supplementary, ena_study=studies,
        sex_per_library=sex or "not assigned in GEO characteristics or BioSample attributes",
        replicate_suffixes="restart within each arm; not paired across arms; omissions enumerate arms independently",
        animal_to_library="unverified; the archives share submitted annotations",
        physiological_linkage="unmeasured; no library-level phenotype crosswalk is registered",
        published_DEG_filters="not applied to the fixed primary or secondary row")
    return {a: [c for c in samples if libraries[c].get("arm") == a] for a in ARMS}


def measure(symbol, header, hits, groups):
    """Return exact per-library values, or None with the unmeasurability reason."""
    rows = hits[symbol]
    report = dict(symbol_rule="exact case-sensitive Gene_Name", exact_rows=len(rows))
    if len(rows) != 1:
        return None, dict(report, status="unmeasurable", reason=f"{len(rows)} rows with Gene_Name {symbol}")
    line, fields = rows[0]["line"], rows[0]["fields"]
    if len(fields) != len(header):
        return None, dict(report, status="unmeasurable", reason=f"line {line} has {len(fields)} fields")
    report.update(line=line, **dict(zip(ANNOTATION, fields)))
    values, bad = {}, {}
    for column, raw in zip(header[len(ANNOTATION):], fields[len(ANNOTATION):]):
        kind, d = classify(raw)
        if d is None:
            bad[column] = kind
        else:
            values[column] = Fraction(d)
    arm = {c: a for a, cs in groups.items() for c in cs}
    report["per_library"] = [dict(column=c, arm=arm.get(c), fpkm_raw=r, fpkm=q(values.get(c)))
                             for c, r in zip(header[len(ANNOTATION):], fields[len(ANNOTATION):])]
    if bad:
        return None, dict(report, status="unmeasurable", reason=f"invalid or missing FPKM cells: {bad}")
    summary = {}
    for a, cs in groups.items():
        v = sorted(values[c] for c in cs)
        median = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
        summary[a] = dict(label=ARMS[a], n=len(v), mean=q(sum(v, Fraction(0)) / len(v)), median=q(median), min=q(v[0]), max=q(v[-1]))
    report.update(status="measured", arms=summary, contrasts=described(contrast(values, groups)))
    return values, report


def contrast(values, groups, omit=()):
    means = {}
    for a, cs in groups.items():
        kept = [values[c] for c in cs if c not in omit]
        means[a] = sum(kept, Fraction(0)) / len(kept)
    y, a, t = means["Y"], means["A"], means["T"]
    gain = abs(a - y) - abs(t - y)
    return dict(Y=y, A=a, T=t, A_minus_Y=a - y, T_minus_A=t - a, T_minus_Y=t - y, gain=gain,
                aged_below_young=a < y, treated_closer_to_young=gain > 0)


def described(c):
    return dict(A_minus_Y=q(c["A_minus_Y"]), T_minus_A=q(c["T_minus_A"]), T_minus_Y=q(c["T_minus_Y"]),
                abs_A_minus_Y=q(abs(c["A_minus_Y"])), abs_T_minus_Y=q(abs(c["T_minus_Y"])), distance_gain=q(c["gain"]),
                T_over_A=q(c["T"] / c["A"]) if c["A"] > 0 else None,
                T_over_A_status="defined" if c["A"] > 0 else "undefined_A_mean_zero",
                clause_A_below_Y=c["aged_below_young"], clause_T_closer_to_Y=c["treated_closer_to_young"],
                conjunction=c["aged_below_young"] and c["treated_closer_to_young"])


def omissions(values, groups):
    rows = []
    for y, a, t in product(groups["Y"], groups["A"], groups["T"]):
        c = contrast(values, groups, {y, a, t})
        rows.append((dict(omitted=dict(Y=y, A=a, T=t), **described(c)), c))
    if len(rows) != PER_ARM ** 3:
        raise RuntimeError(f"Expected 64 omissions, enumerated {len(rows)}")
    span = {k: dict(min=q(min(c[k] for _, c in rows)), max=q(max(c[k] for _, c in rows)))
            for k in ("A_minus_Y", "T_minus_A", "gain")}
    return dict(n=len(rows), conjunction_count=sum(r["conjunction"] for r, _ in rows),
                clause_A_below_Y_count=sum(r["clause_A_below_Y"] for r, _ in rows),
                clause_T_closer_count=sum(r["clause_T_closer_to_Y"] for r, _ in rows), ranges=span,
                note="Influence of single libraries on the same twelve; no new independent units.",
                subsets=[r for r, _ in rows])


def relabelings(values, observed):
    """Every ordered equal-size partition; with four per group, comparing sums equals comparing means."""
    columns = list(values)
    total = hits = 0
    for ys in combinations(columns, PER_ARM):
        rest = [c for c in columns if c not in ys]
        for as_ in combinations(rest, PER_ARM):
            ts = [c for c in rest if c not in as_]
            y, a, t = (sum((values[c] for c in g), Fraction(0)) for g in (ys, as_, ts))
            total += 1
            hits += a < y and abs(t - y) < abs(a - y)
    if total != PARTITIONS:
        raise RuntimeError(f"Expected {PARTITIONS} partitions, enumerated {total}")
    return dict(partitions=total, conjunction_count=hits, fraction=q(Fraction(hits, total)),
                observed_labeling_included=True, observed_labeling_satisfies=observed,
                note="Descriptive equal-weight label benchmark; not a randomization P value or interval; does not change the decision.")


def run(exp):
    design = registered("design.yaml").decode()
    for line in ("source: GSE341601", "units: FPKM", "primary: Col1a1", "descriptive: Myh3",
                 "arms: {Y: Young, A: Aged, T: Aged_UA30}", "replicates_per_arm: 4"):
        if line not in design:
            raise RuntimeError(f"Script constants disagree with registered design.yaml: {line!r}")
    mounted(INPUT)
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

    header, hits, exp["matrix_qc"] = scan(payload["expression.tsv.gz"])
    groups = join(payload, header, failures, exp)
    exp["groups"] = groups
    if failures:
        return
    values, exp["markers"][PRIMARY] = measure(PRIMARY, header, hits, groups)
    if values is None:
        failures.append(f"Primary {PRIMARY}: {exp['markers'][PRIMARY]['reason']}")
    else:
        c = exp["markers"][PRIMARY]["contrasts"]
        positive = c["conjunction"]
        exp.update(pattern="POSITIVE" if positive else "NEGATIVE", decision="SUPPORTED" if positive else "REFUTED",
                   failed_clauses=[k for k in ("clause_A_below_Y", "clause_T_closer_to_Y") if not c[k]])
    errors = exp["errors"]
    secondary = capture(errors, SECONDARY, measure, SECONDARY, header, hits, groups)
    if secondary is not None:
        second, exp["markers"][SECONDARY] = secondary
        exp["markers"][SECONDARY]["role"] = "descriptive tissue marker; never controls H113A"
        if second is not None:
            exp["markers"][SECONDARY]["omissions"] = capture(errors, f"{SECONDARY} omissions", omissions, second, groups)
    if values is not None:
        exp["markers"][PRIMARY]["omissions"] = capture(errors, f"{PRIMARY} omissions", omissions, values, groups)
        exp["markers"][PRIMARY]["relabelings"] = capture(errors, f"{PRIMARY} relabelings", relabelings, values,
                                                         exp["markers"][PRIMARY]["contrasts"]["conjunction"])


def main():
    mounted(OUTPUT.parent)  # refuse to start without the NAS output mount; nothing can be written
    exp = dict(status="running", hypothesis="H113A", pattern="NOT_EVALUATED", decision="NOT_EVALUATED",
               registration=REG, input_validation={}, qualification=dict(failures=[]), markers={}, errors={},
               artifact=str(OUTPUT.resolve()),
               estimand=("Arithmetic mean deposited FPKM per arm over twelve labeled libraries (4+4+4); "
                         "a census ordering with no sampling interval; not animal-level recovery."),
               environment=dict(python=sys.version, platform=platform.platform(), host=socket.gethostname(),
                                command=shlex.join([sys.executable, *sys.argv]), cwd=os.getcwd(),
                                git_head=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                                        text=True).stdout.strip() or None,
                                packages="standard library only", compute="local CPU", gpu_used=None, cuda_used=None,
                                runs=1, seeds=[], randomness="none; exhaustive deterministic enumeration",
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
