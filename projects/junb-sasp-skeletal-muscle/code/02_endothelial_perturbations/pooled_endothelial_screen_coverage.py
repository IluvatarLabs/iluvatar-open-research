#!/usr/bin/env python3
r"""Registered batch 111: coverage of the fixed endothelial panel in the GSE210681 edgeR tables.

One deterministic census of 11 named promoter contrasts x 12 outcomes (brief.md EFFECTIVE N): no seed, test,
interval, imputation or panel P value. Each gzip table is hashed, then streamed once; only the row keys and the
requested cells of candidate rows are kept.
"""
import gzip
import hashlib
import json
import math
import os
import platform
import re
import resource
import shlex
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import yaml

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
REG = "7337bffe8a2c42563addc7ec7fb86db42c554589"
OUTPUT = BATCH / "run" / "results.json"  # design.yaml output
INPUT_DIR = ROOT / "data/runs/iteration_111/inputs"  # sources.md archived input records, download receipts included
INPUTS = {"family": "data/runs/iteration_111/inputs/family.gz", "fc": "data/runs/iteration_111/inputs/log2fcs.gz",
          "p": "data/runs/iteration_111/inputs/Pvalues.gz", "hgnc": "data/runs/iteration_110/inputs/hgnc.json"}
SERIES = "GSE210681"
KEY_FIELD = "genes"  # sources.md: an initial row-number field, then the genes field printed as symbol:Ensembl ID
# design.yaml reference and effect scale as GEO documents each table in the samples' data_processing (sources.md)
COMPARATOR = ("versus all cells with non-targeting or safe targeting guides", "edgeR", "lane number as a covariate")
SCALE = {"fc": "log2 fold changes", "p": "raw p.values"}
VERSION = re.compile(r"\.\d+$")  # brief.md: strip only a terminal dot followed by digits
NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
NAN, INF = re.compile(r"(?i:[+-]?nan)"), re.compile(r"(?i:[+-]?inf(?:inity)?)")
STATUS = {"finite": "qualified", "nonnumeric": "ambiguous"}  # every unavailable token kind is a definite miss
EXAMPLES = 20  # cap on listed lines or keys per structural issue; the counts are always complete
DEFINITIONS = {
    "table": "Header field 2 must be 'genes'; target labels start at field 3. Every data line needs the header's "
             "field count and a 'symbol:Ensembl' key with both parts nonempty (split at the last colon). Any "
             "violation, an empty table or undecodable content invalidates that whole table. Tokens are never trimmed.",
    "target": "A factor qualifies only as a header label identical to its name; an absent label is ineligible and a "
              "repeated label is ambiguous. Enhancer or near-match labels are never substituted.",
    "row": "Rows are identified by the frozen HGNC Ensembl ID after removing only a terminal '.digits'. One match "
           "identifies the row whatever its symbol (discrepancies reported); several matches are ambiguous; with no "
           "ID match, a row carrying an approved or previous HGNC symbol makes the gene ambiguous, otherwise absent.",
    "token": "finite = literal decimal number with a finite value; empty, NA, NaN and +-Inf/Infinity "
             "(case-insensitive) are unavailable; any other text is nonnumeric and locally ambiguous. No significance "
             "filter and no imputation.",
    "component": "qualified = uniquely identified row and label with a finite coefficient; missing = absent label, "
                 "absent row, unavailable token, or every candidate cell unavailable; ambiguous = otherwise.",
    "bounds": "lower = targets with twelve qualified components; upper = lower plus targets with no missing "
              "component (for a repeated label, in at least one of its columns). lower >= 1 supports H111A, "
              "upper = 0 refutes it, otherwise inconclusive. P values never enter the bounds.",
    "p_value": "Paired with a coefficient only when both tables uniquely identify the same literal row key under the "
               "same exact label; eligible = finite within [0, 1], otherwise out_of_range. fc_only = qualified "
               "coefficient without a paired eligible P; p_only = eligible P without a qualified coefficient.",
    "summaries": "Signs count qualified components; the mean is the arithmetic mean of all twelve and exists only for "
                 "a complete target; self_rna is the factor's own row under its own label and is descriptive only.",
    "unit": "One named promoter contrast of one primary screen in one immortalized aortic endothelial line; lanes, "
            "collections, cells and genes are not replicates. No panel P value, donor interval or efficacy ranking.",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mounted(path):
    """Archival analysis module."""
    path = Path(path).resolve()
    require(path.is_relative_to(NAS), f"Outside NAS: {path}")
    ancestor = next(p for p in (path, *path.parents) if p.exists())
    mounts = subprocess.check_output(["findmnt", "-rnT", str(ancestor), "-o", "TARGET,FSTYPE"], text=True)
    require(f"{NAS} cifs" in mounts.splitlines(), f"Mounted CIFS required at {path}")
    return path


def persist(report):
    with tempfile.NamedTemporaryFile("w", dir=mounted(OUTPUT.parent), delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with stage.open("w") as stream:
            json.dump(report, stream, allow_nan=False, indent=1)
            stream.write("\n")
        stage.replace(OUTPUT)
    finally:
        stage.unlink(missing_ok=True)


def classify(token):
    """brief.md: empty, NA, NaN and +-infinity are unavailable; other non-numeric text is locally ambiguous."""
    if token in ("", "NA"):
        return ("empty" if token == "" else "NA"), None
    if NAN.fullmatch(token):
        return "NaN", None
    if INF.fullmatch(token):
        return "infinite", None
    if NUMBER.fullmatch(token):
        value = float(token)
        return ("finite", value) if math.isfinite(value) else ("infinite", None)
    return "nonnumeric", None


def authenticate(info):
    """The four registered files must match their frozen digests; every manifest input is then hashed (inputs.sha256)."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    git("merge-base", "--is-ancestor", REG, "HEAD")
    info["runtime_head"] = git("rev-parse", "HEAD").decode().strip()
    files = info["registration_files"] = {}
    for name in ("brief.md", "design.yaml", "sources.md", "inputs.sha256"):
        data = (BATCH / name).read_bytes()
        files[name] = hashlib.sha256(data).hexdigest()
        require(data == git("show", f"{REG}:experiments/batch_111/{name}"), f"{name} differs from registration")
    design = yaml.safe_load((BATCH / "design.yaml").read_bytes())
    prior = yaml.safe_load(git("show", f"{REG}:experiments/batch_110/design.yaml"))
    for key in ("factors", "panel"):  # brief.md MEASUREMENT: the batch 110 factors and outcomes
        require(design[key] == prior[key], f"design.yaml {key} differ from batch 110")
    require(ROOT / design["output"] == OUTPUT, "design.yaml output differs from this script's output")
    lines = (BATCH / "inputs.sha256").read_text().splitlines()
    manifest = {name: sha for sha, name in (line.split(maxsplit=1) for line in lines)}
    require(len(manifest) == len(lines) and set(manifest) == set(INPUTS.values()), "inputs.sha256 lists other files")
    valid = {}
    for role, name in INPUTS.items():
        record = info["inputs"][role] = dict(file=name, expected_sha256=manifest[name])
        try:
            path = mounted(ROOT / name)
            record.update(resolved=str(path), bytes=path.stat().st_size, sha256=digest(path))
        except OSError as exc:
            if role != "p":
                raise
            record.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
            continue
        record["status"] = "verified" if record["sha256"] == manifest[name] else "mismatch"
        if record["status"] == "verified":
            valid[role] = path
    return design, valid


def receipt(role):
    """Archived download receipt of a registered file: [[HTTP status, URL], ...] (sources.md input records)."""
    path = INPUT_DIR / (Path(INPUTS[role]).name.removesuffix(".gz") + "_receipt.json")
    data = path.read_bytes()
    return dict(file=str(path.relative_to(ROOT)), sha256=hashlib.sha256(data).hexdigest(), record=json.loads(data))


def source_record(path):
    """Series identity, the release file behind each table and the reference and scale GEO documents for it."""
    lines = gzip.decompress(path.read_bytes()).decode("utf-8").splitlines()

    def values(prefix):
        return [line.partition(" = ")[2] for line in lines if line.startswith(prefix + " = ")]

    listed = {url.rpartition("/")[2] for url in values("!Series_supplementary_file")}
    processing = Counter(values("!Sample_data_processing"))
    out = dict(series=values("^SERIES"), pubmed=values("!Series_pubmed_id"), samples=len(values("^SAMPLE")),
               family_receipt=receipt("family"))
    for role in ("fc", "p"):
        rec = out[role] = {"authenticated": False}
        try:
            rec["receipt"] = receipt(role)
            status, url = rec["receipt"]["record"][-1]
            name = url.rpartition("/")[2]
        except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError) as exc:
            if role != "p":
                raise
            rec["error"] = f"{type(exc).__name__}: {exc}"
            continue
        stem = name.removeprefix(SERIES).removesuffix(".gz")  # GEO documents each table by its unprefixed name
        texts = {text: n for text, n in processing.items() if text.startswith(stem + " ")}
        text = next(iter(texts)) if len(texts) == 1 else None
        phrases = {phrase: text is not None and phrase in text for phrase in (SCALE[role], *COMPARATOR)}
        rec.update(http_status=status, release_file=name, listed_in_series=name in listed, documentation=sorted(texts),
                   samples_documenting=sum(texts.values()), phrases=phrases)
        rec["authenticated"] = (out["series"] == [SERIES] and status == 200 and name.startswith(SERIES)
                                and name in listed and all(phrases.values()))
    return out


def frozen_genes(path, names):
    """Approved HGNC record per registered gene: ID, Ensembl stable ID and approved plus previous symbols."""
    records, genes, problems = json.loads(path.read_bytes()), {}, []
    for g in names:
        r = records.get(g) or {}
        symbol, status, ensembl = r.get("symbol"), r.get("status"), r.get("ensembl_gene_id")
        if symbol == g and status == "Approved" and re.fullmatch(r"ENSG\d+", str(ensembl)):
            genes[g] = dict(hgnc_id=r.get("hgnc_id"), ensembl=ensembl, symbols=[g, *(r.get("prev_symbol") or [])])
        else:
            problems.append(f"{g}: symbol/status/Ensembl {symbol}/{status}/{ensembl}")
    shared = sorted(e for e, n in Counter(v["ensembl"] for v in genes.values()).items() if n > 1)
    if shared:
        problems.append(f"Ensembl IDs shared by registered genes: {shared}")
    return genes, problems


def read_table(path, factors, genes):
    """Stream one gene x perturbation table: every row key, structural issues, and the requested cells of rows whose
    Ensembl ID or approved/previous symbol is registered."""
    ids = {g["ensembl"] for g in genes.values()}
    symbols = {s for g in genes.values() for s in g["symbols"]}
    counts, examples = Counter(), {"field_count": [], "row_key": []}
    keys, numbers, rows = [], [], []
    with gzip.open(path, "rt", encoding="utf-8", newline="\n") as stream:
        header = stream.readline().rstrip("\r\n").split("\t")
        width = len(header)
        columns = {f: [i for i in range(2, width) if header[i] == f] for f in factors}
        wanted = sorted({i for c in columns.values() for i in c})
        for n, line in enumerate(stream, start=2):
            line = line.rstrip("\r\n")
            head = line.split("\t", 2)
            number, key = head[0], head[1] if len(head) > 1 else ""
            keys.append(key)
            numbers.append(number)
            symbol, colon, ensembl = key.rpartition(":")
            issues = [k for k, bad in (("field_count", line.count("\t") + 1 != width),
                                       ("row_key", not (colon and symbol and ensembl))) if bad]
            for k in issues:
                counts[k] += 1
                if len(examples[k]) < EXAMPLES:
                    examples[k].append(n)
            ensembl = VERSION.sub("", ensembl)
            if not issues and (ensembl in ids or symbol in symbols):
                fields = line.split("\t")
                rows.append(dict(line=n, row_number=number, key=key, symbol=symbol, ensembl=ensembl,
                                 cells={i: fields[i] for i in wanted}))
    repeated = sorted(k for k, n in Counter(keys).items() if n > 1)
    reasons = [text for text, bad in (
        (f"header field 2 is {header[1:2]}, not {KEY_FIELD!r}", header[1:2] != [KEY_FIELD]),
        ("no data rows", not keys),
        (f"{counts['field_count']} lines differ from the header's {width} fields", counts["field_count"]),
        (f"{counts['row_key']} rows lack a nonempty symbol:Ensembl key", counts["row_key"])) if bad]
    summary = dict(valid=not reasons, reasons=reasons, header_fields=width, target_labels=max(width - 2, 0),
                   data_rows=len(keys), repeated_labels=sum(n > 1 for n in Counter(header[2:]).values()),
                   requested_fields={f: [i + 1 for i in c] for f, c in columns.items()},
                   issues={k: dict(count=counts[k], first_lines=examples[k]) for k in examples},
                   repeated_row_keys=dict(count=len(repeated), first=repeated[:EXAMPLES]), candidate_rows=len(rows))
    return dict(header=header, columns=columns, keys=keys, numbers=numbers, rows=rows, summary=summary)


def parse(path, factors, genes):
    """Undecodable or truncated content is a structural failure of that table; I/O errors stay job failures."""
    try:
        return read_table(path, factors, genes)
    except (UnicodeDecodeError, EOFError, gzip.BadGzipFile, zlib.error) as exc:
        return dict(summary=dict(valid=False, reasons=[f"{type(exc).__name__}: {exc}"]))


def locate(row):
    return dict(line=row["line"], row_number=row["row_number"], key=row["key"])


def identify(rows, genes):
    """brief.md: one row per unique frozen Ensembl ID; symbols only flag ambiguity or a discrepancy."""
    report, candidates = {}, {}
    for g, rec in genes.items():
        by_id = [r for r in rows if r["ensembl"] == rec["ensembl"]]
        by_symbol = [r for r in rows if r["symbol"] in rec["symbols"] and r["ensembl"] != rec["ensembl"]]
        if len(by_id) == 1:
            status, reason = "identified", None
        elif by_id:
            status, reason = "ambiguous", f"{len(by_id)} rows carry {rec['ensembl']}"
        elif by_symbol:
            status, reason = "ambiguous", "frozen ID absent; an approved or previous symbol labels another ID"
        else:
            status, reason = "absent", "neither the frozen ID nor an approved or previous symbol is present"
        candidates[g] = by_id or by_symbol
        report[g] = dict(hgnc_id=rec["hgnc_id"], ensembl=rec["ensembl"], status=status, reason=reason,
                         rows=[locate(r) for r in candidates[g]],
                         symbol_discrepancy=[dict(locate(r), symbol=r["symbol"], previous=r["symbol"] in rec["symbols"])
                                             for r in by_id if r["symbol"] != g],
                         same_symbol_other_ids=[locate(r) for r in by_symbol])
    return report, candidates


def slot(table, gene, columns):
    """One component in one table: category, status (qualified/ambiguous/missing) and every candidate cell."""
    if not columns:
        return dict(status="missing", category="label_absent", unique=False, value=None, cells=[])
    if table["ident"][gene]["status"] == "absent":
        return dict(status="missing", category="row_absent", unique=False, value=None, cells=[])
    cells = []
    for r in table["cands"][gene]:
        for c in columns:
            kind, value = classify(r["cells"][c])
            cells.append(dict(key=r["key"], line=r["line"], field=c + 1, token=r["cells"][c], kind=kind, value=value))
    if table["ident"][gene]["status"] == "identified" and len(columns) == 1:
        (cell,) = cells
        return dict(status=STATUS.get(cell["kind"], "missing"), category=cell["kind"], unique=True,
                    value=cell["value"], cells=cells)
    possible = any(STATUS.get(c["kind"], "missing") != "missing" for c in cells)
    return dict(status="ambiguous" if possible else "missing", unique=False, value=None, cells=cells,
                category="label_repeated" if len(columns) > 1 else "row_ambiguous")


def p_component(gene, factor, fc_slot, p):
    """A P value pairs only when both tables uniquely give the same literal row key under the same exact label."""
    if p is None:
        return dict(category="p_table_unavailable", paired=False, value=None, unpaired_reason="P table invalid",
                    cells=[])
    s = slot(p, gene, p["columns"][factor])
    category = s["category"]
    if s["unique"] and category == "finite":
        category = "eligible" if 0 <= s["value"] <= 1 else "out_of_range"
    paired = s["unique"] and fc_slot["unique"] and s["cells"][0]["key"] == fc_slot["cells"][0]["key"]
    reason = (None if paired else "coefficient slot not uniquely identified" if not fc_slot["unique"]
              else "P slot not uniquely identified" if not s["unique"] else "literal row keys differ")
    return dict(category=category, paired=paired, value=s["value"] if paired and category == "eligible" else None,
                unpaired_reason=reason, cells=s["cells"])


def target(factor, panel, fc, p):
    """brief.md: components, signs, self-RNA, complete mean and P coverage of one named promoter contrast."""
    columns = fc["columns"][factor]
    comps = {g: slot(fc, g, columns) for g in panel}
    status = Counter(c["status"] for c in comps.values())
    complete = status["qualified"] == len(panel)
    if len(columns) > 1:  # a repeated label could still resolve to any one of its columns
        possible = any(all(slot(fc, g, [c])["status"] != "missing" for g in panel) for c in columns)
    else:
        possible = bool(columns) and not status["missing"]
    own = slot(fc, factor, columns)
    for gene, comp in [*comps.items(), (factor, own)]:
        comp["p"] = p_component(gene, factor, comp, p)
    values = [c["value"] for c in comps.values() if c["status"] == "qualified"]
    eligible = sum(c["p"]["paired"] and c["p"]["category"] == "eligible" for c in comps.values())
    return dict(label="exact" if len(columns) == 1 else "repeated" if columns else "absent",
                fc_fields=[c + 1 for c in columns], p_fields=[c + 1 for c in p["columns"][factor]] if p else None,
                complete=complete, possible=possible,
                denominators=dict(outcomes=len(panel), **{k: status[k] for k in ("qualified", "ambiguous", "missing")}),
                coefficients={g: c["value"] if c["status"] == "qualified" else None for g, c in comps.items()},
                p_values={g: c["p"]["value"] for g, c in comps.items()},
                signs=dict(of=len(values), above=sum(v > 0 for v in values), below=sum(v < 0 for v in values),
                           equal=sum(v == 0 for v in values)),
                mean=fmean(values) if complete else None,
                mean_unavailable=None if complete else f"{status['qualified']} of {len(panel)} coefficients qualify",
                p_coverage=dict(eligible=eligible, of=len(panel), complete=eligible == len(panel)),
                self_rna=own, components=comps)


def compare(fc, p):
    """brief.md: complete row keys and target labels across the two files, before any P is paired."""
    a, b = set(fc["keys"]), set(p["keys"])
    return dict(labels_identical=fc["header"] == p["header"], row_keys_identical=fc["keys"] == p["keys"],
                row_numbers_identical=fc["numbers"] == p["numbers"], rows=dict(fc=len(fc["keys"]), p=len(p["keys"])),
                keys_only_fc=dict(count=len(a - b), first=sorted(a - b)[:EXAMPLES]),
                keys_only_p=dict(count=len(b - a), first=sorted(b - a)[:EXAMPLES]))


def run(design, valid, exp):
    factors, panel = design["factors"], design["panel"]
    exp["denominators"] = dict(targets=len(factors), outcomes=len(panel), slots=len(factors) * len(panel))
    reasons = exp["reasons"]
    mismatched = [r for r in ("family", "fc", "hgnc") if r not in valid]
    if mismatched:
        reasons.append(f"primary inputs do not match inputs.sha256: {mismatched}")
    source = exp["source_record"] = source_record(valid["family"]) if "family" in valid else None
    if source and not source["fc"]["authenticated"]:
        reasons.append("the series record does not authenticate the fold-change file and its comparator")
    if "hgnc" in valid:
        genes, problems = frozen_genes(valid["hgnc"], [*factors, *panel])
        exp["hgnc"] = dict(genes=genes, problems=problems)
        reasons += [f"HGNC record: {x}" for x in problems]
    if reasons:
        return  # brief.md UNINTERPRETABLE: coverage is not read from unauthenticated inputs
    fc = parse(valid["fc"], factors, genes)
    exp["fc_table"] = fc["summary"]
    if not fc["summary"]["valid"]:
        reasons.append("globally invalid fold-change table: " + "; ".join(fc["summary"]["reasons"]))
        return
    fc["ident"], fc["cands"] = identify(fc["rows"], genes)

    p, p_reasons, cross = None, [], None  # brief.md: a P-file failure invalidates only the P summaries
    if "p" not in valid:
        p_reasons.append("P file unavailable or mismatched; see provenance.inputs.p")
    elif not source["p"]["authenticated"]:
        p_reasons.append("the series record does not authenticate the P file and its comparator")
    else:
        try:
            p = parse(valid["p"], factors, genes)
        except OSError as exc:
            p = dict(summary=dict(valid=False, reasons=[f"{type(exc).__name__}: {exc}"]))
        exp["p_table"] = p["summary"]
        if p["summary"]["valid"]:
            cross = compare(fc, p)
            p["ident"], p["cands"] = identify(p["rows"], genes)
            exp["p_rows"] = p["ident"]
        else:
            p_reasons += p["summary"]["reasons"]
            p = None

    exp["rows"] = fc["ident"]
    exp["shared_missing_rows"] = {s: [g for g in panel if fc["ident"][g]["status"] == s]
                                  for s in ("absent", "ambiguous")}  # reported once, shared by every target
    targets = exp["targets"] = {f: target(f, panel, fc, p) for f in factors}
    lower = [f for f in factors if targets[f]["complete"]]
    upper = [f for f in factors if targets[f]["possible"]]
    exp["bounds"] = dict(lower=len(lower), upper=len(upper), of=len(factors), complete=lower,
                         unresolved=[f for f in upper if f not in lower],
                         incomplete=[f for f in factors if f not in upper and targets[f]["label"] != "absent"],
                         ineligible_absent_label=[f for f in factors if targets[f]["label"] == "absent"],
                         repeated_label=[f for f in factors if targets[f]["label"] == "repeated"])
    if lower:
        exp.update(pattern="POSITIVE", decision="SUPPORTED")
    elif not upper:
        exp.update(pattern="NEGATIVE", decision="REFUTED")
    else:
        exp.update(pattern="INCONCLUSIVE", decision="INCONCLUSIVE")

    slots = [(f, g, targets[f]["components"][g]) for f in factors for g in panel]
    exp["slot_categories"] = dict(coefficient=Counter(c["category"] for _, _, c in slots),
                                  p=Counter(c["p"]["category"] for _, _, c in slots))
    exp["p_coverage"] = dict(
        valid=p is not None, reasons=p_reasons, cross_file=cross,
        paired_eligible=sum(c["p"]["paired"] and c["p"]["category"] == "eligible" for _, _, c in slots),
        complete_targets=[f for f in factors if targets[f]["p_coverage"]["complete"]],
        out_of_range=[[f, g] for f, g, c in slots if c["p"]["category"] == "out_of_range"],
        fc_only=[[f, g] for f, g, c in slots
                 if c["status"] == "qualified" and not (c["p"]["paired"] and c["p"]["category"] == "eligible")],
        p_only=[[f, g] for f, g, c in slots if c["p"]["category"] == "eligible" and (c["status"] != "qualified" or not c["p"]["paired"])])


def main():
    started = datetime.now(timezone.utc).isoformat()
    mounted(INPUT_DIR)
    mounted(OUTPUT.parent)  # Refuse to start unless inputs and output are on the live share.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})  # design.yaml compute: cpu 1
    info = dict(registration=REG, script_sha256=digest(__file__), inputs={}, output=str(OUTPUT.resolve()),
                started_utc=started, python=sys.version, platform=platform.platform(),
                packages={"PyYAML": version("PyYAML")}, command=shlex.join([sys.executable, *sys.argv]),
                cwd=os.getcwd(), cpu_affinity=sorted(os.sched_getaffinity(0)), gpu=None, cuda=None, seeds=[], runs=1)
    exp = dict(status="running", hypothesis="H111A", pursuit="G1F", study=SERIES, pattern="UNINTERPRETABLE",
               decision=None, reasons=[], technical_errors={}, definitions=DEFINITIONS)
    report = {"status": "running", "provenance": info, "exp_111_coverage": exp}
    try:
        design, valid = authenticate(info)
        run(design, valid, exp)
    except Exception as exc:
        exp["technical_errors"]["driver"] = f"{type(exc).__name__}: {exc}"
        exp.update(pattern="UNINTERPRETABLE", decision=None)
    exp["status"] = report["status"] = "failed" if exp["technical_errors"] else "completed"
    info.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    persist(report)
    summary = {k: exp.get(k) for k in ("status", "pattern", "decision", "reasons", "technical_errors")}
    summary["bounds"] = {k: exp.get("bounds", {}).get(k) for k in ("lower", "upper", "complete", "unresolved")}
    print(json.dumps(summary, allow_nan=False))
    return int(bool(exp["technical_errors"]))


if __name__ == "__main__":
    sys.exit(main())
