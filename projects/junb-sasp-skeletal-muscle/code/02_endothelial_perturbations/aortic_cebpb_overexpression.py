#!/usr/bin/env python3
r"""Registered batch 109: CEBPB and a fixed twelve-gene log2(1 + FPKM) panel in GSE278347.

One deterministic pass over the six deposited FPKM columns; no seed, test or interval applies (brief.md).
The table is read with the standard library so every unparseable entry keeps its original text.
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
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import yaml

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
REG = "21cd0ec081ac8062269e26760108d78f23e91dcb"
OUTPUT = BATCH / "run" / "results.json"  # design.yaml output
ARMS = ("control", "overexpression")
# sources.md GEO table: SOFT title condition and genotype characteristic of each arm.
CONDITION = {"control": ("AdControl", "WT"), "overexpression": ("AdCEBPB", "CEBPB overexpression")}
INPUTS = {  # role: path pinned in inputs.sha256
    "soft": "data/runs/iteration_109/inputs/GSE278347_family.soft.gz",
    "matrix": "data/runs/iteration_109/inputs/GSE278347_1_genes_fpkm_expression.txt.gz",
    "target_id": "data/runs/iteration_109/inputs/CEBPB.hgnc.json",
    "panel_ids": "data/runs/iteration_090/sources/hgnc_ids.json",
    "heatmap": "data/runs/iteration_109/inputs/Fan_heatmap.xlsx",
}
DEFINITIONS = {
    "valid_entries": "Finite nonnegative FPKM values; the denominator of every library summary. Other entries are "
                     "listed in invalid_entries with their text and excluded.",
    "usable_library": "SOFT-qualified, exactly one FPKM column, at least one positive FPKM.",
    "identity": "resolved = exactly one row has the stable ID and exactly that row has the symbol.",
    "difference": "Arithmetic mean overexpression minus arithmetic mean control at full precision; zero is "
                  "nonpositive.",
    "score": "Equal-weight mean of the members' log2(1 + FPKM) within each library.",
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


def authenticate(info):
    """The four registered files must be byte-identical; then every pinned input is hashed."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    git("merge-base", "--is-ancestor", REG, "HEAD")
    info["runtime_head"] = git("rev-parse", "HEAD").decode().strip()
    files = info["registration_files"] = {}
    for name in ("brief.md", "design.yaml", "sources.md", "inputs.sha256"):
        data = (BATCH / name).read_bytes()
        files[name] = hashlib.sha256(data).hexdigest()
        require(data == git("show", f"{REG}:experiments/batch_109/{name}"), f"{name} differs from registration")
    design = yaml.safe_load((BATCH / "design.yaml").read_bytes())
    lines = (BATCH / "inputs.sha256").read_text().splitlines()
    manifest = {rel: sha for sha, rel in (line.split(maxsplit=1) for line in lines)}
    require(set(manifest) == set(INPUTS.values()), "inputs.sha256 lists different files")
    valid = {}
    for role, rel in INPUTS.items():
        record = info["inputs"][role] = dict(path=rel, expected_sha256=manifest[rel])
        try:
            path = mounted(ROOT / rel)
            record.update(resolved=str(path), bytes=path.stat().st_size, sha256=digest(path))
            require(record["sha256"] == manifest[rel], "SHA-256 mismatch")
            record["status"] = "verified"
            valid[role] = path
        except Exception as exc:
            record.update(status="unverified", error=f"{type(exc).__name__}: {exc}")
    return design, valid


def qualify(path, design):
    """Check each registered GSM's SOFT accession, description key, condition, source, organism and genotype."""
    samples = {}
    for block in re.split(r"(?m)^(?=\^)", gzip.decompress(path.read_bytes()).decode()):
        if block.startswith("^SAMPLE = "):
            first, *rest = block.splitlines()
            gsm = first.removeprefix("^SAMPLE = ")
            require(gsm not in samples, f"duplicate SOFT record {gsm}")
            fields = samples[gsm] = {}
            for key, sep, value in (line.partition(" = ") for line in rest):
                if sep:
                    fields.setdefault(key.removeprefix("!Sample_"), []).append(value)
    libraries = {}
    for arm in ARMS:
        condition, genotype = CONDITION[arm]
        for alias, gsm in design[arm].items():
            f = samples.get(gsm, {})
            one = {k: v[0] for k, v in f.items() if len(v) == 1}
            title = re.fullmatch(r"HAECs, (\w+), RNA-seq rep(\d+)", one.get("title", ""))
            traits = f.get("characteristics_ch1", [])
            checks = {
                "soft_record": bool(f),
                "accession": one.get("geo_accession") == gsm,
                "description_key": one.get("description") == alias,
                "title_condition": bool(title) and title[1] == condition,
                "source": one.get("source_name_ch1") == "Human aortic endothelial cells",
                "organism": one.get("organism_ch1") == "Homo sapiens",
                "cell_type": [t for t in traits if t.startswith("cell type: ")]
                == ["cell type: Human aortic endothelial cells"],
                "genotype": [t for t in traits if t.startswith("genotype: ")] == [f"genotype: {genotype}"],
                "grch38": "Assembly: GRCh38" in f.get("data_processing", []),
                "fpkm_declared": any("FPKM" in line for line in f.get("data_processing", [])),
            }
            soft = {k: f.get(k) for k in ("title", "description", "source_name_ch1", "organism_ch1",
                                          "characteristics_ch1")}
            libraries[alias] = dict(gsm=gsm, arm=arm, soft=soft, checks=checks)
    return libraries


def identifiers(valid, target, panel):
    """Stable IDs: the target from its HGNC record, the panel from batch 090's mapping; None if unverified."""
    ids, problems = {}, {}
    try:
        require("target_id" in valid, "CEBPB HGNC record unverified")
        response = json.loads(valid["target_id"].read_bytes())["response"]
        require(response["numFound"] == 1, "HGNC search is not unique")
        (doc,) = response["docs"]
        require((doc["symbol"], doc["status"]) == (target, "Approved"), "HGNC record is not the approved target")
        ids[target] = doc["ensembl_gene_id"]
    except Exception as exc:
        problems[target] = f"{type(exc).__name__}: {exc}"
    try:
        require("panel_ids" in valid, "panel HGNC mapping unverified")
        mapping = json.loads(valid["panel_ids"].read_bytes())
        for gene in panel:
            if gene in mapping:
                ids[gene] = mapping[gene]
            else:
                problems[gene] = "absent from the batch 090 mapping"
    except Exception as exc:
        problems.update(dict.fromkeys(panel, f"{type(exc).__name__}: {exc}"))
    shared = Counter(ids.values())
    for gene, gid in list(ids.items()):
        if not (isinstance(gid, str) and re.fullmatch(r"ENSG\d{11}", gid)) or shared[gid] > 1:
            problems[gene] = f"malformed or shared stable ID {gid!r}"
            del ids[gene]
    return ids, problems


def fpkm(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def scan(path, aliases, ids, symbols):
    """One pass: dimensions, gene-ID census, per-library QC, invalid entries and every row naming a target."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline().rstrip("\r\n").split("\t")
        require(header.count("gene_id") == header.count("gene_name") == 1, "gene_id/gene_name not unique")
        gid_at, name_at = header.index("gene_id"), header.index("gene_name")
        columns = {a: header.index(f"FPKM.{a}") for a in aliases if header.count(f"FPKM.{a}") == 1}
        values = {a: [] for a in columns}
        census, invalid, rows = Counter(), [], []
        wanted_ids, wanted_symbols = set(ids.values()), set(symbols)
        for line_no, line in enumerate(stream, 2):
            row = line.rstrip("\r\n").split("\t")
            require(len(row) == len(header), f"line {line_no}: {len(row)} fields, header has {len(header)}")
            gid, name = row[gid_at], row[name_at]
            census[gid] += 1
            target_row = gid in wanted_ids or name in wanted_symbols
            for alias, j in columns.items():
                value = fpkm(row[j])
                if value is None:
                    invalid.append(dict(line=line_no, gene_id=gid, gene_name=name, library=alias, text=row[j],
                                        target_row=target_row))
                else:
                    values[alias].append(value)
            if target_row:
                rows.append(dict(line=line_no, gene_id=gid, gene_name=name,
                                 fpkm_text={a: row[j] for a, j in columns.items()}))
    n = sum(census.values())
    qc = {a: dict(column=f"FPKM.{a}", entries=n, valid_entries=len(v), invalid_entries=n - len(v),
                  zero_entries=sum(x == 0 for x in v), positive_entries=sum(x > 0 for x in v), fpkm_sum=math.fsum(v))
          for a, v in values.items()}
    matrix = dict(rows=n, fields=len(header), header=header,
                  fpkm_columns=[h for h in header if h.startswith("FPKM.")],
                  count_columns_unused=[h for h in header if h.startswith("count.")],
                  unique_gene_ids=len(census), duplicated_gene_ids={g: c for g, c in census.items() if c > 1},
                  unversioned_ensembl_ids=sum(c for g, c in census.items() if re.fullmatch(r"ENSG\d{11}", g)))
    return matrix, qc, invalid, rows


def sign(value):
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def measure(design, valid, exp):
    groups = {arm: list(design[arm]) for arm in ARMS}
    aliases = [a for arm in ARMS for a in groups[arm]]
    target, panel, five = design["target"], design["panel"], design["figure_4a_members"]
    seven = [g for g in panel if g not in five]
    symbols = [target, *panel]

    def contrast(values, omit=None):
        mean = {arm: fmean(values[a] for a in groups[arm] if a != omit) for arm in ARMS}
        return mean["overexpression"] - mean["control"]

    def summary(values):
        arms = {arm: [values[a] for a in groups[arm]] for arm in ARMS}
        return {arm: dict(mean=fmean(v), min=min(v), max=max(v)) for arm, v in arms.items()}

    def leave_one_library_out(values):
        out = {a: contrast(values, omit=a) for a in aliases}
        return dict(values=out, range=[min(out.values()), max(out.values())])

    require("soft" in valid and "matrix" in valid, "GEO SOFT or FPKM matrix unverified")
    libraries = exp["libraries"] = qualify(valid["soft"], design)
    ids, id_problems = identifiers(valid, target, panel)
    matrix, qc, invalid, rows = scan(valid["matrix"], aliases, ids, symbols)
    exp.update(matrix=matrix, invalid_entries=invalid)
    reasons = exp["reasons"] = []
    if sorted(matrix["fpkm_columns"]) != sorted(f"FPKM.{a}" for a in aliases):
        reasons.append(f"FPKM columns {matrix['fpkm_columns']} differ from the registered libraries")
    for alias, lib in libraries.items():
        problems = [k for k, ok in lib["checks"].items() if not ok]
        lib["qc"] = qc.get(alias)
        if alias not in qc:
            problems.append("FPKM column missing or duplicated")
        elif qc[alias]["positive_entries"] == 0:
            problems.append("no positive FPKM")
        lib.update(problems=problems, usable=not problems)
        if problems:
            reasons.append(f"library {alias}: {', '.join(problems)}")
    exp["usable_libraries_by_arm"] = {arm: sum(libraries[a]["usable"] for a in groups[arm]) for arm in ARMS}

    genes = exp["genes"] = {}
    for gene in symbols:
        gid = ids.get(gene)
        by_id = [r for r in rows if r["gene_id"] == gid]
        by_symbol = [r for r in rows if r["gene_name"] == gene]
        status = ("identifier_unverified" if gid is None else "missing" if not by_id and not by_symbol
                  else "duplicate" if len(by_id) > 1 or len(by_symbol) > 1
                  else "conflicting" if by_id != by_symbol else "resolved")
        seen = {r["line"]: {k: r[k] for k in ("line", "gene_id", "gene_name")} for r in by_id + by_symbol}
        rec = genes[gene] = dict(ensembl_id=gid, identifier_problem=id_problems.get(gene), identity=status,
                                 matrix_rows=[seen[k] for k in sorted(seen)])
        problems = [] if status == "resolved" else [f"identity {status}"]
        if status == "resolved":
            text = by_id[0]["fpkm_text"]
            raw = {a: fpkm(text[a]) if a in text else None for a in aliases}
            rec.update(fpkm_text=text, fpkm=raw,
                       log2_1p_fpkm={a: None if x is None else math.log2(1 + x) for a, x in raw.items()})
            problems += [f"{a}: FPKM missing or invalid" for a, x in raw.items() if x is None]
            problems += [f"{a}: library not usable" for a in aliases if not libraries[a]["usable"]]
        rec.update(problems=problems, valid=not problems)
        if rec["valid"]:
            raw, log = rec["fpkm"], rec["log2_1p_fpkm"]
            rec.update(arms_fpkm=summary(raw), raw_difference=contrast(raw), arms_log2_1p=summary(log),
                       difference=contrast(log), sign=sign(contrast(log)),
                       detected_libraries=sum(x > 0 for x in raw.values()),
                       all_libraries_zero=all(x == 0 for x in raw.values()))
    for alias, lib in libraries.items():
        measured = [genes[g]["fpkm"][alias] for g in symbols if genes[g].get("fpkm", {}).get(alias) is not None]
        lib.update(targets_measured=len(measured), targets_detected=sum(x > 0 for x in measured))

    def score(members):
        bad = [g for g in members if not genes[g]["valid"]]
        if bad:
            return dict(members=members, valid=False, problems=[f"{g} invalid" for g in bad])
        per_library = {a: fmean(genes[g]["log2_1p_fpkm"][a] for g in members) for a in aliases}
        d = contrast(per_library)
        return dict(members=members, valid=True, libraries=per_library, arms=summary(per_library),
                    difference=d, sign=sign(d))

    panel_score = exp["panel_score"] = score(panel)
    primary = {target: genes[target], "panel": panel_score}
    for name, endpoint in primary.items():
        if not endpoint["valid"]:
            reasons.append(f"{name} endpoint invalid: {'; '.join(endpoint['problems'])}")
    exp["primary"] = {name: dict(valid=e["valid"], difference=e.get("difference"), sign=e.get("sign"))
                      for name, e in primary.items()}
    if reasons:
        exp.update(pattern="UNINTERPRETABLE", decision="INCONCLUSIVE")
    elif all(e["difference"] > 0 for e in primary.values()):
        exp.update(pattern="POSITIVE", decision="SUPPORTED")
    else:
        exp.update(pattern="NEGATIVE", decision="REFUTED")
    exp["cebpb_increase_observed"] = genes[target]["difference"] > 0 if genes[target]["valid"] else None

    secondary = exp["secondary"] = {}
    words = {"positive": "higher", "negative": "lower", "zero": "tied"}
    directions = {word: [g for g in panel if genes[g].get("sign") == s] for s, word in words.items()}
    directions["unavailable"] = [g for g in panel if not genes[g]["valid"]]
    secondary["component_directions"] = dict(genes=directions, counts={k: len(v) for k, v in directions.items()})
    secondary["leave_one_library_out"] = {
        name: leave_one_library_out(values) if e["valid"] else None
        for name, e, values in ((target, genes[target], genes[target].get("log2_1p_fpkm")),
                                ("panel", panel_score, panel_score.get("libraries")))}
    if panel_score["valid"]:
        out = {g: score([h for h in panel if h != g])["difference"] for g in panel}
        secondary["leave_one_gene_out"] = dict(values=out, range=[min(out.values()), max(out.values())])
    else:
        secondary["leave_one_gene_out"] = None
    subsets = secondary["figure_4a_subsets"] = dict(five=score(five), seven=score(seven))
    if subsets["five"]["valid"] and subsets["seven"]["valid"]:
        subsets["weighted_contributions"] = {k: len(m) / len(panel) * subsets[k]["difference"]
                                             for k, m in (("five", five), ("seven", seven))}
    try:
        from openpyxl import load_workbook
        require("heatmap" in valid, "Figure 4A workbook unverified")
        book = load_workbook(valid["heatmap"], read_only=True, data_only=True)
        try:
            (sheet,) = book.worksheets
            labels = [row[0] for row in sheet.iter_rows(min_col=1, max_col=1, values_only=True)]
        finally:
            book.close()
        require(labels[0] == "gene", f"unexpected first label {labels[0]!r}")
        shown = [g for g in panel if g in labels[1:]]
        subsets["membership"] = dict(panel_rows_in_heatmap=shown, verified=set(shown) == set(five))
    except Exception as exc:
        subsets["membership"] = dict(verified=False, error=f"{type(exc).__name__}: {exc}")


def main():
    started = datetime.now(timezone.utc).isoformat()
    mounted(ROOT / "data")
    mounted(OUTPUT.parent)  # Refuse to start unless inputs and output are on the live share.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})  # design.yaml compute: cpu 1
    info = dict(registration=REG, script_sha256=digest(__file__), inputs={}, output=str(OUTPUT.resolve()),
                started_utc=started, python=sys.version, platform=platform.platform(),
                packages={p: version(p) for p in ("PyYAML", "openpyxl")},
                command=shlex.join([sys.executable, *sys.argv]), cwd=os.getcwd(),
                cpu_affinity=sorted(os.sched_getaffinity(0)), gpu=None, cuda=None, seeds=[], runs=1)
    exp = dict(status="running", pattern="UNINTERPRETABLE", decision="INCONCLUSIVE", reasons=[],
               technical_errors={}, definitions=DEFINITIONS)
    report = {"status": "running", "provenance": info, "exp_109_haec": exp}
    try:
        design, valid = authenticate(info)
        exp.update({k: design[k] for k in ("hypothesis", "source", "unit", "scale", "contrast")})
        measure(design, valid, exp)
    except Exception as exc:
        exp["technical_errors"]["driver"] = f"{type(exc).__name__}: {exc}"
        exp.update(pattern="UNINTERPRETABLE", decision="INCONCLUSIVE")
    exp["status"] = report["status"] = "failed" if exp["technical_errors"] else "completed"
    info.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    persist(report)
    print(json.dumps({k: exp.get(k) for k in ("status", "pattern", "decision", "primary")}, allow_nan=False))
    return int(bool(exp["technical_errors"]))


if __name__ == "__main__":
    sys.exit(main())
