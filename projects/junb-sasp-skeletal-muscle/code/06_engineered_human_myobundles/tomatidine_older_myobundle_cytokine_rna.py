#!/usr/bin/env python3
"""H102A / exp_102_myobundle, registered (batch_102/brief.md, design.yaml, sources.md, inputs.sha256).

Question: in the GSE296683 release, is the older sedentary (OS) tomatidine-arm mean submitted FPKM lower than the OS
vehicle-arm mean for each of IL6, CXCL8 and CCL2 during electrical stimulation?

One deterministic pass over pinned public files; no seed, resampling or model. Standard library only: decimal keeps the
released FPKM strings exact (a float-parsing table reader would not), and csv, xml and html parsers cover the sources.

Primary (brief.md MEASUREMENT, DECISION RULE). RNA validity rests solely on family.soft.gz and expression.tsv.gz:
  12 unique complete GSM records; title, treatment and library labels agree on age/activity, day 21 and drug; every
  library is stimulated; four arms of three with OS control GSM8974607-09 and OS tomatidine GSM8974610-12; a bijection
  from library names to the expression headers after removing only '.genes.results'. Per target exactly one
  protein-coding row carries the approved symbol (alias IL8 only when CXCL8 is absent) and the same row carries the
  HGNC-linked Ensembl ID (a terminal version suffix is accepted); otherwise the identifiers are mixed and fail. The sign
  of sum(tomatidine) - sum(control) over the exact released decimals at equal N decides; zero is a tie. SUPPORTED when
  all three are negative, REFUTED when any is zero or positive, otherwise UNINTERPRETABLE with the specific failure.
Secondary: within-MP OS contrasts, nine simultaneous one-per-arm OS omissions, unstratified younger (YA) arm.
Sources: published protein, motion and DEG statements are references transcribed at registration, verified against
  the pinned article text (verbatim quotes) and image hashes; never computed or presented as measured here. RunInfo and
  BioSample are independent identity checks. A source failure suppresses only its own claims; failure of the protein
  sources suppresses only the cross-assay reading.
Exit status: 0 every section completed; 2 decision reached but another section did not complete; 1 no decision.
"""
import argparse
import csv
import decimal
import gzip
import hashlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
CANONICAL = BATCH / "run" / "results.json"
EXP = "exp_102_myobundle"
REGISTRATION = "a6e9d86f6b27fb53bf1402c87064c31a206cf2bd"
REGISTERED = {
    "inputs.sha256": "eff11f76886ee07a8500f27ff7fc6ec38ce1fe3926d227dbc9190e667938db53",
    "brief.md": "63b604b1be0b4c1ff2d4f99d9c688832b593a7c4c5488c82b2ae02c080f97526",
    "design.yaml": "407e407c69d58d8f6e5b57343a8bf91b472c9f2f02eb35a66b67ced94517cf24",
}
SOFT, TABLE, ARTICLE = "family.soft.gz", "expression.tsv.gz", "primary.html"
FIG1, FIG2, FIG3, RUNINFO, BIOSAMPLE = "fig1.jpg", "fig2.jpg", "fig3.jpg", "runinfo.csv", "biosamples.xml"
PRIMARY_INPUTS = (SOFT, TABLE)  # brief.md UNINTERPRETABLE: RNA validity is decided solely from these two
INPUT_ROLES = {SOFT: "primary: GEO family SOFT", TABLE: "primary: submitted FPKM table",
               ARTICLE: "source: published article", FIG3: "source: published protein figure",
               FIG1: "source: published motion figure", FIG2: "source: published DEG figure",
               RUNINFO: "source: SRA run table", BIOSAMPLE: "source: BioSample records"}

SERIES = "GSE296683"
GSMS = [f"GSM89746{i:02d}" for i in range(1, 13)]
ARMS = ("YA_control", "YA_tomatidine", "OS_control", "OS_tomatidine")
OS_CONTROL = ("GSM8974607", "GSM8974608", "GSM8974609")
OS_TREATED = ("GSM8974610", "GSM8974611", "GSM8974612")
EXPECTED_OS_MP = {"MP17": (2, 2), "MP20": (1, 1)}  # (control, tomatidine), brief.md EFFECTIVE N PER CELL
TARGETS = {"IL6": ("ENSG00000136244", None), "CXCL8": ("ENSG00000169429", "IL8"), "CCL2": ("ENSG00000108691", None)}
SUFFIX = ".genes.results"
TITLE = re.compile(r"(?P<age>YA|OS) myobudles, ?(?P<drug>control|tomatidine-treated), "  # 'myobudles' sic, as released
                   r"Day (?P<day>\d+) replicate (?P<rep>\d+)")
TREATMENT = re.compile(r"(?P<age>YA|OS) (?P<drug>control|treated) \( EStim\)")
LIBRARY = re.compile(r"(?P<prefix>\d+)-(?P<age>YA|OS)-Estim-(?P<tom>Tom-)?(?P<mp>MP\d+)-(?P<chip>Chip-\d+)")
DRUG = {"control": "control", "tomatidine-treated": "tomatidine", "treated": "tomatidine"}
ENSEMBL = re.compile(r"(ENSG\d{11})(?:\.\d+)?")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")  # a plain decimal; NA, nan, inf, '' are not
EXACT = decimal.Context(prec=100, traps=[decimal.Inexact, decimal.InvalidOperation, decimal.Overflow])
SUBJECT_FIELDS = ("Subject_ID", "Sex", "Disease", "Affection_Status", "Body_Site")  # SRA RunInfo person-level columns

UNIT = ("submitted FPKM as released (GSE296683_GE6461.genes.fpkm.tsv.gz); unweighted arm means; sample SD across "
        "chip-labelled libraries (chip dispersion, not donor variance); no renormalization, pseudo-count or count model")
RULE = ("SUPPORTED in this release when all three OS tomatidine-minus-control differences of exact decimal arm sums "
        "(equal N = 3) are strictly negative on complete valid primary data; REFUTED when any is zero (tie) or positive; "
        "otherwise UNINTERPRETABLE with the specific failure and no directional verdict (brief.md DECISION RULE)")
SCOPE = ("Finite census of one public release (GSE296683, submitted GE6461 FPKM). Units are chip-labelled RNA libraries, "
         "three per age/drug arm, not independently identified people; the cited isolation method supports one pooled "
         "stock per age cohort (sources.md). The three markers test one conjunction and are not replicates. Signs are "
         "descriptive: no population p value, confidence interval, donor variance or individual response is "
         "identifiable. Published protein, motion and DEG statements are source references, never measured here, and "
         "cannot be paired with libraries. A stock-lot-to-GSM key, a chip crosswalk to the motion and media "
         "experiments, or per-donor libraries would change these limits.")

# Published references (brief.md, sources.md). Quotes are verbatim from the pinned article; figure readings were made
# at registration and are tied to the pinned images by SHA-256 only (no pixel reading, no values from images).
PROTEIN = {  # OS fold decrease reported in the Results text, quote
    "IL6": ("1.6", "tomatidine treatment led to decreased IL-6 secretion of 2.7-fold in YA- and 1.6-fold in "
                   "OS-derived myobundles"),
    "CXCL8": ("2.9", "tomatidine inhibited the secretion of IL-8/CXCL8, with a greater reduction of 2.5-fold in the YA "
                     "group compared to a 2.9-fold reduction in the OS group (Figure 3G)"),
    "CCL2": ("1.6", "MCP-1/CCL2 secretion was reduced by 1.2- and 1.6-fold in YA- and OS-derived myobundles, "
                    "respectively, following tomatidine treatment"),
}
FIG3_LEGEND = ("The individual spots were normalized to positive controls. Fold changes given as mean ± SD from 3 pooled "
               "independent experiments is shown.")
FIG3_READING = ("Figure 3G reports lower OS tomatidine-versus-control secretion for IL-6, IL-8/CXCL8 and CCL2 (brief.md "
                "WHY); the signed fold-change display does not specify a log base, so only the direction is used "
                "(sources.md)")
MOTION = {  # arm as registered in sources.md: (mean µm, SD µm, quote)
    "YA_control": ("15", "2.8", "young active (YA)-derived myobundles showed average contraction displacement of "
                                "15 ± 2.8 μm"),
    "OS_control": ("8.7", "0.9", "old sedentary (OS)-derived myobundles exhibited an average displacement of "
                                 "8.7 ± 0.9 μm (Figure 1B)"),
    "YA_tomatidine": ("10.5", "1.3", "a significant reduction in contraction displacement (10.5 ± 1.3 μm) was observed "
                                     "in the younger cohort"),
    "OS_tomatidine": ("7.8", "0.6", "the older cohort did not show a significant difference in contraction compared to "
                                    "vehicle treated (7.8 ± 0.6 μm) (Figure 1B)"),
}
FIG1_LEGEND = ("Bar graph indicates displacement values (μm) in myobundles during E-Stim in the absence and presence of "
               "tomatidine (n=5). Data are presented as mean ± SD.")
FIG1_READING = ("In Fig. 1B the two middle bars labelled YA Tom and OS Ctrl sit just below 9 and just above 10 µm "
                "respectively. Both representations put the older treated mean below the older control mean; the bar "
                "bracket for OS Ctrl vs Tom is labelled ns. The printed magnitude is not a verified correction to the "
                "image. (sources.md)")
DEG_TEXT = ("treatment in OS-derived myobundles induced a significantly smaller number of DEGs, with only 12 increased "
            "and 2 decreased DEGs compared to ground controls (Figure 2B)")
FIG2_READING = ("Figure 2B labels the OS comparison as 21 up and 10 down; the Results text reports 12 up and two down. "
                "None of the three registered ligands is labelled in panel 2D. (brief.md)")
YA_RNA_TEXT = ("A marked 5-fold increase in IL-6 and 1.6-fold increase in IL-8/CXCL8 mRNA expression was observed in YA "
               "-derived samples following exercise-like electrical stimulation in the presence of tomatidine")
PARTICIPANTS = "who gave written informed consent to participate in this study (n = 5)"
READING = {"negative": "same direction: RNA and secreted protein both lower",
           "zero": "RNA tie (no difference) against lower secreted protein",
           "positive": "opposite direction: RNA higher, secreted protein lower"}


class Invalid(Exception):
    """A registered identity, completeness or validity check failed: the section is uninterpretable."""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def on_nas(path):
    real = path.resolve(strict=True)
    mount = subprocess.run(["findmnt", "-rnT", str(real), "-o", "TARGET,FSTYPE"], capture_output=True, text=True,
                           check=True).stdout.split()
    require(real.is_relative_to(NAS) and mount[-2:] == [str(NAS), "cifs"], f"mounted CIFS required for {real}: {mount}")
    return real


def save(path, result):
    directory = on_nas(path.parent)
    with tempfile.NamedTemporaryFile("w", dir=directory, encoding="utf-8", delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            json.dump({EXP: result}, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(staged, directory / path.name)
        finally:
            staged.unlink(missing_ok=True)


def sha256(blob):
    return hashlib.sha256(blob).hexdigest()


def sign(x):
    return "negative" if x < 0 else "positive" if x > 0 else "zero"


def varying(records):
    """Fields whose verbatim values differ across records: {field: sorted distinct values}."""
    fields = sorted({k for r in records for k in r})
    spread = {k: sorted({str(r.get(k, "<absent>")) for r in records}) for k in fields}
    return {k: v for k, v in spread.items() if len(v) > 1}


# ---------------------------------------------------------------- registration and inputs

def registration(records):
    """The three registration files must be byte-identical to their registered digests."""
    for name, expected in REGISTERED.items():
        records[name] = {"expected_sha256": expected, "sha256": sha256((BATCH / name).read_bytes())}
    changed = [name for name, r in records.items() if r["sha256"] != r["expected_sha256"]]
    require(not changed, f"registration files differ from {REGISTRATION}: {changed}")


def inputs(records, input_dir):
    """Each manifest entry read once from the NAS, hashed and parsed from those bytes; failures recorded per file."""
    entries = [line.split(None, 1) for line in (BATCH / "inputs.sha256").read_text().splitlines() if line.strip()]
    require(sorted(Path(p).name for _, p in entries) == sorted(INPUT_ROLES), "unexpected manifest input set")
    raw = {}
    for digest, manifest_path in entries:
        name = Path(manifest_path).name
        record = records[name] = {"manifest_path": manifest_path, "role": INPUT_ROLES[name], "expected_sha256": digest}
        try:
            real = on_nas(input_dir / name if input_dir else ROOT / manifest_path)
            record["resolved"] = str(real)
            blob = real.read_bytes()
            record["sha256"] = sha256(blob)
            if record["sha256"] != digest:
                record["status"] = "sha256_mismatch"
            else:
                record["status"] = "verified"
                raw[name] = blob
        except Exception as exc:
            record.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
        if record["status"] != "verified":
            print(f"{EXP} input {name}: {record['status']} {record.get('error', '')}", file=sys.stderr, flush=True)
    return raw


# ---------------------------------------------------------------- primary: GEO sample metadata

def soft_entities(blob):
    """[(kind, accession, {key: [verbatim values]})] in file order, read with universal newlines."""
    entities = []
    with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(blob)), encoding="utf-8", newline=None) as lines:
        for line in lines:
            line = line.rstrip("\n")
            if line.startswith("^"):
                kind, _, accession = line[1:].partition(" = ")
                entities.append((kind, accession, defaultdict(list)))
            elif line.startswith("!") and entities:
                key, _, value = line[1:].partition(" = ")
                entities[-1][2][key].append(value)
    return entities


def single(values, prefix, label, issues):
    found = [v[len(prefix):] for v in values if v.startswith(prefix)]
    if len(found) != 1:
        issues.append(f"{label}: {len(found)} entries, expected exactly one")
    return found[0] if len(found) == 1 else ""


def geo_samples(blob):
    entities = soft_entities(blob)
    issues = []
    series = [fields for kind, acc, fields in entities if kind == "SERIES"]
    if [acc for kind, acc, _ in entities if kind == "SERIES"] != [SERIES]:
        issues.append(f"expected one SERIES {SERIES}")
    elif series[0]["Series_sample_id"] != GSMS:
        issues.append(f"Series_sample_id {series[0]['Series_sample_id']}, registered {GSMS}")
    blocks = [(acc, fields) for kind, acc, fields in entities if kind == "SAMPLE"]
    if sorted(acc for acc, _ in blocks) != GSMS:
        issues.append(f"SAMPLE records {[acc for acc, _ in blocks]}: expected the 12 unique {GSMS[0]}-{GSMS[-1]}")
    samples = {}
    for acc, f in blocks:
        title = single(f["Sample_title"], "", f"{acc} Sample_title", issues)
        treatment = single(f["Sample_characteristics_ch1"], "treatment: ", f"{acc} treatment", issues)
        library = single(f["Sample_description"], "Library name: ", f"{acc} library name", issues)
        if single(f["Sample_geo_accession"], "", f"{acc} Sample_geo_accession", issues) != acc:
            issues.append(f"{acc}: Sample_geo_accession differs from the record accession")
        t, r, lib = TITLE.fullmatch(title), TREATMENT.fullmatch(treatment), LIBRARY.fullmatch(library)
        if not (t and r and lib):
            issues.append(f"{acc}: unparsed title {title!r}, treatment {treatment!r} or library {library!r}")
            continue
        ages = {t["age"], r["age"], lib["age"]}
        drugs = {DRUG[t["drug"]], DRUG[r["drug"]], "tomatidine" if lib["tom"] else "control"}
        if len(ages) != 1 or len(drugs) != 1 or t["day"] != "21":
            issues.append(f"{acc}: title {title!r}, treatment {treatment!r} and library {library!r} disagree on "
                          f"age/activity, drug or day 21")
            continue
        relations = " ".join(f["Sample_relation"])
        biosample, srx = re.search(r"biosample/(SAMN\d+)", relations), re.search(r"term=(SRX\d+)", relations)
        samples[acc] = {"arm": f"{t['age']}_{drugs.pop()}", "title": title, "treatment": treatment, "library": library,
                        "library_prefix": lib["prefix"], "mp": lib["mp"], "chip": lib["chip"], "replicate": t["rep"],
                        "characteristics": f["Sample_characteristics_ch1"],
                        "biosample": biosample[1] if biosample else None, "srx": srx[1] if srx else None}
    arms = {a: [g for g in GSMS if samples.get(g, {}).get("arm") == a] for a in ARMS}
    if any(len(v) != 3 for v in arms.values()) or len(samples) != 12:
        issues.append(f"arm allocation {arms}: expected four arms of three")
    if tuple(arms["OS_control"]) != OS_CONTROL or tuple(arms["OS_tomatidine"]) != OS_TREATED:
        issues.append(f"OS arms {arms['OS_control']} / {arms['OS_tomatidine']}, registered {OS_CONTROL} / {OS_TREATED}")
    libraries = [s["library"] for s in samples.values()]
    if len(set(libraries)) != len(libraries):
        issues.append(f"library names are not unique: {libraries}")
    if issues:
        raise Invalid(issues)
    characteristics = [dict(c.partition(": ")[::2] for c in s["characteristics"]) for s in samples.values()]
    return {"series": SERIES, "supplementary_files": series[0]["Series_supplementary_file"], "samples": samples,
            "arms": arms, "varying_characteristics": varying(characteristics),
            "stimulation": "EStim in all 12 treatment characteristics and Estim in all 12 library names",
            "unit_note": "one GSM = one submitted chip-labelled library; MP and Chip labels kept verbatim; neither a "
                         "label, a library prefix nor row order is a donor or cross-modality key (brief.md)"}


# ---------------------------------------------------------------- primary: FPKM table

def duplicates(counter):
    repeated = [k for k, c in counter.items() if c > 1]
    return {"ids": len(repeated), "extra_rows": sum(counter[k] - 1 for k in repeated), "examples": repeated[:5]}


def read_table(blob, library_gsm):
    """Full-table QC plus every row that could be a target. library_gsm maps GEO library name -> GSM."""
    data = gzip.decompress(blob)
    crlf = data.count(b"\r\n")
    endings = {"crlf": crlf, "lf_only": data.count(b"\n") - crlf, "cr_only": data.count(b"\r") - crlf}
    lines = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", newline=None)  # universal CRLF/LF newlines
    header = lines.readline().rstrip("\n").split("\t")
    names = [h[:-len(SUFFIX)] if h.endswith(SUFFIX) else None for h in header[3:]]
    if header[:3] != ["", "Gene", "Biotype"] or None in names or sorted(names) != sorted(library_gsm):
        raise Invalid([f"header {header}: expected '', 'Gene', 'Biotype' and a bijection onto the 12 GEO library "
                       f"names after removing only {SUFFIX!r}"])
    gsms = [library_gsm[n] for n in names]
    width = len(header)
    wanted_genes = set(TARGETS) | {alias for _, alias in TARGETS.values() if alias}
    wanted_ids = {ensembl for ensembl, _ in TARGETS.values()}
    finite, other = {g: [] for g in gsms}, {g: Counter() for g in gsms}
    raw_ids, base_ids, id_formats, ragged, candidates, rows = Counter(), Counter(), Counter(), [], [], 0
    for number, line in enumerate(lines, start=2):
        rows += 1
        fields = line.rstrip("\n").split("\t")
        if len(fields) != width:
            ragged.append(number)
            continue
        row_id, gene, biotype, *values = fields
        m = ENSEMBL.fullmatch(row_id)
        id_formats["ensembl_versioned" if m and m[0] != m[1] else "ensembl_unversioned" if m else "other"] += 1
        raw_ids[row_id] += 1
        if m:
            base_ids[m[1]] += 1
        for g, field in zip(gsms, values):
            if NUMBER.fullmatch(field):
                finite[g].append(Decimal(field))
            else:
                other[g][field] += 1
        if gene in wanted_genes or (m and m[1] in wanted_ids):
            candidates.append({"line": number, "id": row_id, "base_id": m[1] if m else None, "gene": gene,
                               "biotype": biotype, "values": dict(zip(gsms, values))})
    if ragged:
        raise Invalid([f"{len(ragged)} rows without {width} tab-separated fields, first at lines {ragged[:10]}"])
    libraries = {}
    for g, name in zip(gsms, names):
        values = finite[g]
        libraries[g] = {"library": name, "header": name + SUFFIX, "finite": len(values),
                        "missing_or_nonfinite": sum(other[g].values()), "nonnumeric_tokens": dict(other[g].most_common(5)),
                        "negative": sum(v < 0 for v in values), "zero": sum(v == 0 for v in values),
                        "min": float(min(values)) if values else None, "max": float(max(values)) if values else None,
                        "median": float(statistics.median(values)) if values else None}
    qc = {"line_endings": endings, "data_rows": rows, "columns": width,
          "id_column": "first, unnamed column (Ensembl gene ID); then Gene, Biotype, 12 libraries",
          "id_formats": dict(id_formats),
          "duplicate_ids": {"verbatim": duplicates(raw_ids), "version_stripped": duplicates(base_ids)},
          "libraries": libraries, "note": "unrelated missing or nonnumeric entries are counted, never filled"}
    return qc, candidates


def describe_rows(found):
    return [f"line {c['line']}: {c['id']!r} {c['gene']!r} {c['biotype']!r}" for c in found]


def match_targets(candidates):
    """One protein-coding row per target selected by both symbol and base Ensembl ID; returns (identity, values)."""
    issues, rows, values = [], {}, {}
    for symbol, (ensembl, alias) in TARGETS.items():
        label = alias if alias and not any(c["gene"] == symbol for c in candidates) else symbol
        named = [c for c in candidates if c["gene"] == label]
        eligible = [c for c in named if c["biotype"] == "protein_coding"]
        by_id = [c for c in candidates if c["base_id"] == ensembl]
        if len(eligible) == 1 and len(by_id) == 1 and eligible[0] is by_id[0]:
            row = eligible[0]
            rows[symbol] = {"matched_symbol": label, "alias_used": label != symbol, "hgnc_ensembl": ensembl,
                            "id_field": row["id"], "biotype": row["biotype"], "line": row["line"]}
            values[symbol] = row["values"]
        else:
            issues.append(f"{symbol}: protein-coding rows named {label!r} {describe_rows(eligible)}; all rows named "
                          f"{label!r} {describe_rows(named)}; rows with base ID {ensembl} {describe_rows(by_id)}; "
                          f"exactly one shared row required (mixed identifiers fail)")
    if issues:
        raise Invalid(issues)
    return rows, values


# ---------------------------------------------------------------- contrasts

def arm_values(symbol, gsms, ctx, issues):
    """[(gsm, library, released field, Decimal)]; a missing, nonnumeric or negative entry is recorded as an issue."""
    out = []
    for g in gsms:
        field = ctx["values"][symbol][g]
        value = Decimal(field) if NUMBER.fullmatch(field) else None
        if value is None or value < 0:
            issues.append(f"{symbol} {g} ({ctx['samples'][g]['library']}): missing, nonfinite or negative {field!r}")
        else:
            out.append((g, ctx["samples"][g]["library"], field, value))
    return out


def arm(observations, total):
    values = [v for *_, v in observations]
    return {"n": len(values),
            "libraries": [{"gsm": g, "library": lib, "fpkm_field": field, "fpkm": float(v)}
                          for g, lib, field, v in observations],
            "sum_exact": str(total), "mean": float(total) / len(values),
            "sample_sd": float(statistics.stdev(values)) if len(values) > 1 else None}


def contrast(control, treated):
    """Tomatidine minus control at equal N; the sign is that of the exact difference of the decimal arm sums."""
    require(len(control) == len(treated) > 0, f"equal nonzero arm sizes required, got {len(control)}, {len(treated)}")
    with decimal.localcontext(EXACT):
        sum_c, sum_t = sum(v for *_, v in control), sum(v for *_, v in treated)
        difference = sum_t - sum_c
    out = {"control": arm(control, sum_c), "tomatidine": arm(treated, sum_t),
           "tomatidine_minus_control_fpkm": float(difference) / len(control),
           "sum_difference_exact": str(difference), "sign": sign(difference)}
    if sum_c > 0:
        out["fold_ratio_tomatidine_over_control"] = float(sum_t / sum_c)
    else:
        out["fold_ratio_tomatidine_over_control"] = None
        out["fold_ratio_note"] = "control mean is 0: ratio undefined (literal zeros kept, no pseudo-count)"
    return out


def primary(ctx):
    issues = []
    observed = {s: (arm_values(s, OS_CONTROL, ctx, issues), arm_values(s, OS_TREATED, ctx, issues)) for s in TARGETS}
    if issues:
        raise Invalid(issues)
    ctx["os"] = observed
    return {"unit": UNIT, "contrast": "OS tomatidine (GSM8974610-12) minus OS control (GSM8974607-09)",
            "targets": {s: {"row": ctx["rows"][s], **contrast(*observed[s])} for s in TARGETS},
            "scope_of_inference": SCOPE}


def decision(result):
    if result["primary"]["status"] != "completed":
        blocking = {s: result[s].get("issues") or result[s].get("reason")
                    for s in ("geo_samples", "table_qc", "targets", "primary") if result[s]["status"] != "completed"}
        return {"status": "uninterpretable", "verdict": None, "blocking": blocking, "rule": RULE}
    signs = {s: v["sign"] for s, v in result["primary"]["targets"].items()}
    return {"verdict": "SUPPORTED" if all(v == "negative" for v in signs.values()) else "REFUTED", "signs": signs,
            "negative": [s for s, v in signs.items() if v == "negative"],
            "zero_ties": [s for s, v in signs.items() if v == "zero"],
            "positive": [s for s, v in signs.items() if v == "positive"], "rule": RULE}


def mp_blocks(ctx):
    samples = ctx["samples"]
    composition = {mp: (sum(samples[g]["mp"] == mp for g in OS_CONTROL), sum(samples[g]["mp"] == mp for g in OS_TREATED))
                   for mp in sorted({samples[g]["mp"] for g in OS_CONTROL + OS_TREATED})}
    if composition != EXPECTED_OS_MP:
        raise Invalid([f"OS MP composition {composition}, registered {EXPECTED_OS_MP}"])
    blocks = {}
    for mp in composition:
        def within(observations):
            return [o for o in observations if samples[o[0]]["mp"] == mp]
        blocks[mp] = {s: contrast(within(c), within(t)) for s, (c, t) in ctx["os"].items()}
    return {"note": "descriptive within-label contrasts (MP17 two chips per arm, MP20 one); the meaning of MP is "
                    "unknown and neither block estimates variance or changes the primary rule",
            "composition_control_tomatidine": composition, "blocks": blocks}


def omissions(ctx):
    out = {}
    for s, (control, treated) in ctx["os"].items():
        full = contrast(control, treated)["sign"]
        combos = []
        for dropped_c in control:
            for dropped_t in treated:
                r = contrast([o for o in control if o is not dropped_c], [o for o in treated if o is not dropped_t])
                combos.append({"omitted_control": dropped_c[0], "omitted_tomatidine": dropped_t[0],
                               "tomatidine_minus_control_fpkm": r["tomatidine_minus_control_fpkm"],
                               "sum_difference_exact": r["sum_difference_exact"], "sign": r["sign"]})
        require(len(combos) == 9, f"{s}: {len(combos)} omission combinations")
        changed = [f"{c['omitted_control']}+{c['omitted_tomatidine']}: {c['sign']}" for c in combos if c["sign"] != full]
        differences = [c["tomatidine_minus_control_fpkm"] for c in combos]
        out[s] = {"primary_sign": full, "min_difference_fpkm": min(differences), "max_difference_fpkm": max(differences),
                  "sign_stability": "unstable" if changed else "stable", "sign_changes": changed, "combinations": combos}
    return {"definition": "one OS control and one OS tomatidine library omitted simultaneously (3 x 3 = 9); 2 vs 2",
            "note": "sensitivity range, not a confidence interval; never replaces the primary all-library calculation",
            "targets": out}


def younger(ctx):
    issues = []
    yc, yt = ctx["arms"]["YA_control"], ctx["arms"]["YA_tomatidine"]
    observed = {s: (arm_values(s, yc, ctx, issues), arm_values(s, yt, ctx, issues)) for s in TARGETS}
    if issues:
        raise Invalid(issues)
    return {"note": "unstratified assay context only; the YA arms differ in MP composition; does not enter the "
                    "decision", "mp_composition": {a: dict(Counter(ctx["samples"][g]["mp"] for g in ctx["arms"][a]))
                                                   for a in ("YA_control", "YA_tomatidine")},
            "targets": {s: contrast(*observed[s]) for s in TARGETS}}


# ---------------------------------------------------------------- published sources (references, not measurements)

class VisibleText(HTMLParser):
    """Character data outside script and style elements."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def published(raw):
    text = None
    if ARTICLE in raw:
        parser = VisibleText()
        parser.feed(raw[ARTICLE].decode("utf-8"))
        parser.close()
        text = normalize("".join(parser.parts))
    claims = []

    def claim(files, quotes=(), **content):
        issues = [f"{f}: unavailable or failed SHA-256" for f in files if f not in raw]
        issues += [f"quote not found in {ARTICLE}: {q!r}" for q in quotes if text is not None and normalize(q) not in text]
        record = {"status": "unverified" if issues else "verified", "sources": list(files), **content}
        if quotes:
            record["quotes"] = list(quotes)
        if issues:
            record["issues"] = issues
        claims.append(record)
        return record

    protein = {s: claim((ARTICLE,), (quote,), direction="lower with tomatidine in OS",
                        reported_fold_decrease_OS=fold) for s, (fold, quote) in PROTEIN.items()}
    protein["figure_3G"] = claim((ARTICLE, FIG3), (FIG3_LEGEND,), registered_reading=FIG3_READING)
    arms = {a: claim((ARTICLE,), (quote,), mean_um=mean, sd_um=sd) for a, (mean, sd, quote) in MOTION.items()}
    figure_1b = claim((ARTICLE, FIG1), (FIG1_LEGEND,), registered_reading=FIG1_READING)
    os_c, os_t = arms["OS_control"], arms["OS_tomatidine"]
    text_direction = "unverified"
    if os_c["status"] == os_t["status"] == "verified":
        lower = Decimal(os_t["mean_um"]) < Decimal(os_c["mean_um"])
        text_direction = f"{'lower' if lower else 'not lower'} ({os_t['mean_um']} vs {os_c['mean_um']} µm)"
    motion = {"unit": "µm, day-21 peak displacement by DIC as published; not force, repair or an RNA-linked measure",
              "text": arms, "figure_1B": figure_1b,
              "OS_tomatidine_vs_control": {
                  "text": text_direction,
                  "figure_1B": "lower (registered reading)" if figure_1b["status"] == "verified" else "unverified",
                  "authors_label": "ns (Fig. 1B bracket, registered reading)" if figure_1b["status"] == "verified"
                  else "unverified"},
              "middle_arms": "text gives OS control 8.7 and YA tomatidine 10.5 µm; the registered Fig. 1B reading "
                             "places the bars labelled YA Tom and OS Ctrl just below 9 and just above 10 µm",
              "linkage": "n = 5 plotted chips per arm; no public crosswalk to the three sequenced libraries (sources.md)"}
    deg = {"text": claim((ARTICLE,), (DEG_TEXT,), up=12, down=2),
           "figure_2": claim((FIG2,), registered_reading=FIG2_READING),
           "note": "context only; independent of the FPKM sign computation (brief.md)"}
    section = {"kind": "published source references: transcribed and verified, never measured or recomputed here",
               "protein": protein,
               "protein_directions_verified": all(c["status"] == "verified" for c in protein.values()),
               "motion": motion, "differential_expression": deg,
               "young_arm_rna": claim((ARTICLE,), (YA_RNA_TEXT,), note="published YA RNA statement; context for the "
                                                                         "younger-arm section"),
               "participants": claim((ARTICLE,), (PARTICIPANTS,), note="no named donor allocation to arms")}
    verified = sum(c["status"] == "verified" for c in claims)
    section["status"] = "completed" if verified == len(claims) else "partial" if verified else "uninterpretable"
    section["claims_verified"] = f"{verified} of {len(claims)}"
    return section


def cross_assay(result):
    prim, pub = result["primary"], result["published_sources"]
    if prim["status"] != "completed":
        raise Invalid([f"depends on primary, which is {prim['status']}"])
    if not pub.get("protein_directions_verified"):
        problems = [i for c in pub.get("protein", {}).values() for i in c.get("issues", [])]
        raise Invalid([f"published OS protein directions not verified by the pinned article and Figure 3 "
                       f"(published_sources {pub['status']}): {problems or pub.get('reason')}"])
    omitted = result["omissions"]["targets"] if result["omissions"]["status"] == "completed" else {}
    per = {}
    for s in TARGETS:
        rna = prim["targets"][s]["sign"]
        per[s] = {"rna_sign": rna, "rna_difference_fpkm": prim["targets"][s]["tomatidine_minus_control_fpkm"],
                  "published_protein": "lower with tomatidine in OS", "reading": READING[rna],
                  "sign_stability_nine_omissions": omitted.get(s, {}).get("sign_stability", "unavailable")}
    return {"per_analyte": per, "all_three_same_direction": all(v["rna_sign"] == "negative" for v in per.values()),
            "note": "arm-summary direction only: secretion is pooled conditioned media from three experiments normalized "
                    "to array positive controls; no library, chip or donor pairing exists; published folds are direction "
                    "references, not measured concentrations; agreement does not show that transcripts determine "
                    "secretion or any individual response (brief.md WHY NOT, GOAL LINK)"}


# ---------------------------------------------------------------- independent identity sources

def runinfo(blob, samples):
    rows = list(csv.DictReader(io.StringIO(blob.decode("utf-8"), newline="")))
    by_gsm = defaultdict(list)
    for r in rows:
        by_gsm[r.get("SampleName")].append(r)
    issues = [f"runs for unregistered samples {sorted(set(by_gsm) - set(GSMS), key=str)}"] if set(by_gsm) - set(GSMS) else []
    runs = {}
    for g in GSMS:
        if not by_gsm.get(g):
            issues.append(f"{g}: no run")
        for r in by_gsm.get(g, []):
            if (r["Experiment"], r["BioSample"]) != (samples[g]["srx"], samples[g]["biosample"]):
                issues.append(f"{g}: RunInfo {r['Experiment']}/{r['BioSample']}, GEO {samples[g]['srx']}/"
                              f"{samples[g]['biosample']}")
        runs[g] = [{k: r[k] for k in ("Run", "Experiment", "Sample", "BioSample", "LibraryName", "LibraryLayout",
                                      "Model", "spots", "bases", "size_MB")} for r in by_gsm.get(g, [])]
    if issues:
        raise Invalid(issues)
    return {"runs": runs, "subject_fields": {f: sorted({r.get(f, "<absent column>") for r in rows})
                                             for f in SUBJECT_FIELDS},
            "varying_columns": sorted(varying(rows)),
            "note": "a run or BioSample accession labels a submission, not a contributing person (sources.md)"}


def biosample(blob, samples):
    root = ET.fromstring(blob)
    if root.tag != "BioSampleSet":
        raise Invalid([f"root element {root.tag!r}, expected 'BioSampleSet'"])
    records, issues = {}, []
    for node in root.findall("BioSample"):
        ids = {i.get("db"): i.text for i in node.iter("Id")}
        gsm = ids.get("GEO")
        record = {"accession": node.get("accession"), "sra": ids.get("SRA"),
                  "title": node.findtext("Description/Title"),
                  "attributes": {a.get("attribute_name"): a.text for a in node.iter("Attribute")}}
        if gsm in records or gsm not in samples:
            issues.append(f"BioSample {record['accession']}: GEO id {gsm!r} duplicated or not a registered GSM")
            continue
        records[gsm] = record
        expected = (samples[gsm]["biosample"], samples[gsm]["title"], samples[gsm]["treatment"])
        found = (record["accession"], record["title"], record["attributes"].get("treatment"))
        if found != expected:
            issues.append(f"{gsm}: BioSample {found}, GEO {expected}")
    issues += [f"{g}: no BioSample record" for g in GSMS if g not in records]
    if issues:
        raise Invalid(issues)
    return {"records": records, "varying_attributes": varying([r["attributes"] for r in records.values()]),
            "note": "attributes reported verbatim; none is read as a donor key"}


# ---------------------------------------------------------------- driver

def arguments(argv):
    parser = argparse.ArgumentParser(description="exp_102_myobundle (H102A); see the module docstring")
    parser.add_argument("--input-dir", type=Path, help="directory holding the manifest's files by name "
                                                       "(default: the manifest paths)")
    parser.add_argument("--output-dir", type=Path, help="existing NAS directory for results.json "
                                                        "(default: experiments/batch_102/run)")
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    output = args.output_dir / "results.json" if args.output_dir else CANONICAL
    if args.input_dir and output.parent.resolve() == CANONICAL.parent.resolve():
        print(f"{EXP}: an --input-dir run must write outside {CANONICAL.parent}", file=sys.stderr)
        return 1
    on_nas(output.parent)  # refuses before any input is read when the output is not on the mounted NAS
    result = {"status": "incomplete", "experiment": EXP, "hypothesis": "H102A", "pursuit": "G3P",
              "registration": {"commit": REGISTRATION, "files": {}},
              "script_sha256": sha256(Path(__file__).read_bytes()),
              "software": {"python": sys.version, "platform": platform.platform(), "modules": "standard library only"},
              "argv": [sys.executable, *sys.argv], "cwd": os.getcwd(), "gpu": "unused (CPU)",
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "replicates": "one deterministic pass over finite released files; no seed or resampling",
              "input_dir": str(args.input_dir.resolve()) if args.input_dir else None,
              "output": str(output), "resolved_output": str(output.parent.resolve() / output.name), "inputs": {}}
    try:
        registration(result["registration"]["files"])
        raw = inputs(result["inputs"], args.input_dir)
    except Exception as exc:
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        print(f"{EXP} registration or manifest failure: {result['reason']}", file=sys.stderr, flush=True)
        save(output, result)
        return 1

    ctx, sections = {}, []

    def need(name):
        if name not in raw:
            record = result["inputs"][name]
            raise Invalid([f"{name}: {record['status']} {record.get('error', '')}".strip()])
        return raw[name]

    def after(dependency, function, *args):
        if result[dependency]["status"] != "completed":
            raise Invalid([f"depends on {dependency}, which is {result[dependency]['status']}"])
        return function(*args)

    def run(name, role, function):
        sections.append(name)
        try:
            section = {"role": role, "status": "completed", **function()}
            json.dumps(section, allow_nan=False)  # a serialization defect fails this section, not the run
        except Invalid as exc:
            section = {"role": role, "status": "uninterpretable", "issues": exc.args[0]}
        except Exception as exc:
            section = {"role": role, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
        result[name] = section
        if section["status"] != "completed":
            print(f"{EXP} {name}: {section['status']}: {section.get('issues') or section.get('reason') or ''}",
                  file=sys.stderr, flush=True)
        save(output, result)

    def table_qc():
        geo = result["geo_samples"]
        ctx.update(samples=geo["samples"], arms=geo["arms"])
        qc, ctx["candidates"] = read_table(need(TABLE), {s["library"]: g for g, s in geo["samples"].items()})
        return qc

    def targets():
        ctx["rows"], ctx["values"] = match_targets(ctx["candidates"])
        return {"rows": ctx["rows"]}

    run("geo_samples", "primary", lambda: geo_samples(need(SOFT)))
    run("table_qc", "primary", lambda: after("geo_samples", table_qc))
    run("targets", "primary", lambda: after("table_qc", targets))
    run("primary", "primary", lambda: after("targets", primary, ctx))
    run("decision", "primary", lambda: decision(result))
    run("mp_blocks", "secondary", lambda: after("primary", mp_blocks, ctx))
    run("omissions", "secondary", lambda: after("primary", omissions, ctx))
    run("younger_arm", "secondary", lambda: after("targets", younger, ctx))
    run("published_sources", "source check", lambda: published(raw))
    run("cross_assay", "cross-assay", lambda: cross_assay(result))
    run("runinfo", "source check", lambda: after("geo_samples", runinfo, need(RUNINFO), ctx["samples"]))
    run("biosample", "source check", lambda: after("geo_samples", biosample, need(BIOSAMPLE), ctx["samples"]))

    groups = {"primary": "primary_integrity", "secondary": "secondary", "cross-assay": "cross_assay",
              "source check": "optional_sources"}
    failures = {g: [] for g in groups.values()}
    for name, record in result["inputs"].items():
        if record["status"] != "verified":
            failures["primary_integrity" if name in PRIMARY_INPUTS else "optional_sources"].append(
                f"input {name}: {record['status']}")
    for name in sections:
        if result[name]["status"] != "completed":
            failures[groups[result[name]["role"]]].append(f"{name}: {result[name]['status']}")
    result["failure_summary"] = failures
    statuses = {name: result[name]["status"] for name in sections}
    if result["decision"]["status"] != "completed":
        result["status"] = "failed"
    elif all(v == "completed" for v in statuses.values()):
        result["status"] = "completed"
    else:
        result["status"] = "partial"
    save(output, result)
    print(json.dumps({"experiment": EXP, "status": result["status"], "output": result["resolved_output"],
                      "verdict": result["decision"].get("verdict"), "sections": statuses}))
    return {"completed": 0, "partial": 2}.get(result["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
