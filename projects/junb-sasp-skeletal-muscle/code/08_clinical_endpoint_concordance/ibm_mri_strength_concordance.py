"""Registered census of the Paris S1 and S10B–D publication entries."""

import hashlib
import io
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import unicodedata
from collections import Counter
from decimal import Decimal
from importlib import metadata
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
EXP = "exp_173_mri_function"
DOCX = "IBM-supplement.docx"
ARTICLE = "PMC11154752.xml"
SOURCES = (DOCX, ARTICLE, "PMC4672173.xml", "fiatarone.pdf")
FROZEN = {
    "brief.md": "824a2eb5dc120f2de4dd6ec698e6a1cd6eb94f9678231d4aaeeba213887150ab",
    "design.yaml": "4aa8cfeaec540cfa7636d17e8fcd5eeeb9c8e76f49ea5dceb5066267f12ba735",
    "inputs.sha256": "290d34871d5a20d655d289ad04e029fc6910be737c13f71ff24429a87beb020f",
}
ARMS = ("placebo", "sirolimus")
# design.yaml fixes the mappings, absolute clinical units, family, alpha and CPU.
PANELS = {
    "B": ("LE", "6MWD", "6MWD", "m"),
    "C": ("QU", "Knee extension", "knee extension strength", "Nm"),
    "D": ("HS", "Knee flexion", "knee flexion strength", "Nm"),
}
ALPHA = Decimal("0.05")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
S1_FIELDS = ("Patient n°", "Group", "Sex", "BMI(kg/m2)", "Age(years)",
             "Time since symptom onset(years)", "Time since diagnosis(years)",
             "6MWD(m)", "CK(U/L)", "31P MRS")
NUMBER = r"[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+-]?\d+)?"
MISSING = {"", "-", "–", "—", "na", "n/a", "n/d", "nd", "not available", "not determined"}


def unique(items, label):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f"Expected one {label}, found {len(items)}")
    return items[0]


def error(exc):
    return f"{type(exc).__name__}: {exc}"


def cifs(path):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(NAS):
        raise ValueError(f"Outside NAS: {resolved}")
    subprocess.run(["findmnt", "-T", str(resolved), "-t", "cifs", "-n"],
                   check=True, stdout=subprocess.DEVNULL)
    return resolved


def attempt_paths():
    storage = cifs(BATCH / "storage")
    if storage != cifs(ROOT / "data") / "runs" / "iteration_173":
        raise ValueError(f"Unexpected storage target: {storage}")
    supplied = Path(os.environ["CLAUDE_PROJECT_DIR"])
    attempt = cifs(supplied)
    if (not supplied.is_absolute() or attempt != storage / supplied.name
            or not re.fullmatch(r"attempt\.[\w-]+", attempt.name)):
        raise ValueError(f"Unexpected batch 173 attempt: {supplied}")
    out = attempt / "experiments" / "batch_173"
    if cifs(out) != out or not out.is_dir():
        raise ValueError(f"Unexpected output directory: {out}")
    job_file = unique((attempt / ".marvin/dispatch-jobs").glob("*.json"), "native job in fresh attempt")
    if cifs(job_file) != job_file:
        raise ValueError(f"Unexpected native ledger path: {job_file}")
    job = json.loads(job_file.read_bytes())
    if (job.get("state") != "running"
            or job.get("id") != job_file.stem or job.get("output_dir") != str(out)):
        raise ValueError("Native job record does not identify this running attempt and output")
    if os.path.lexists(out / "results.json"):
        raise FileExistsError(out / "results.json")
    # Exclusive ownership survives native submit's invalidation of results.json.
    # Every subsequent atomic replacement belongs to this invocation alone.
    (out / EXP).mkdir()
    return storage, out, job


def checkpoint(out, record):
    def json_number(value):
        if isinstance(value, Decimal):
            return float(value)
        raise TypeError(f"Cannot encode {type(value).__name__}")

    payload = json.dumps({EXP: record}, ensure_ascii=False, indent=2, allow_nan=False, default=json_number)
    # Native submit may unlink its public result before a reused attempt is refused.
    # The first copy survives that operation, including for an interrupted job.
    for destination in (out / EXP / "checkpoint.json", out / "results.json"):
        temporary = destination.with_suffix(".tmp")
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)


def verified_sources(storage, provenance):
    frozen_bytes = {}
    for name, expected in FROZEN.items():
        data = (BATCH / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        provenance["registration_sha256"][name] = digest
        if digest != expected:
            raise ValueError(f"{name} differs from registration d9ed435")
        frozen_bytes[name] = data
    manifest = dict((name, digest) for digest, name in
                    (line.split() for line in frozen_bytes["inputs.sha256"].decode().splitlines()))
    if set(manifest) != set(SOURCES):
        raise ValueError("Unexpected registered sources")
    contents = {}
    for name in SOURCES:
        path = storage / "inputs" / name
        item = {"path": str(path), "expected_sha256": manifest[name]}
        provenance["sources"][name] = item
        try:
            if cifs(path) != path or not path.is_file():
                raise ValueError(f"Unexpected source path: {path}")
            data = path.read_bytes()
            item["sha256"] = hashlib.sha256(data).hexdigest()
            if item["sha256"] != manifest[name]:
                raise ValueError(f"SHA-256 mismatch for {name}")
            item["status"] = "verified"
            if name in (DOCX, ARTICLE):
                contents[name] = data  # parse the exact bytes that were verified
        except Exception as exc:
            item.update(status="failed", error=error(exc))
    return contents


def word_text(element):
    """Keep paragraph and manual line boundaries and all printed run text."""
    paragraphs = [element] if element.tag == W + "p" else element.findall(W + "p")
    separators = {W + "br": "\n", W + "cr": "\n", W + "tab": "\t"}
    return "\n".join("".join((node.text or "") if node.tag == W + "t"
                             else separators.get(node.tag, "") for node in p.iter())
                     for p in paragraphs)


def key(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split()).replace("δ", "∆")


def catalog(data):
    with ZipFile(io.BytesIO(data)) as archive:
        body = ET.fromstring(archive.read("word/document.xml")).find(W + "body")
    if body is None:
        raise ValueError("Missing Word document body")
    entries = {}
    section, title, previous = None, "", ""
    table_number = 0
    pending_note = None
    for node in body:
        if node.tag == W + "p":
            text = word_text(node)
            if not text.strip():
                continue
            if pending_note is not None:
                pending_note["note"] = text
                pending_note = None
            previous = text
            match = re.match(r"Supplementary Tables?\s+(\d+)\b", text.strip(), re.I)
            if match:
                section, title = match[1], text
        elif node.tag == W + "tbl":
            table_number += 1
            label = None
            if section == "1" and key(previous) == key(
                    "Supplementary Table 1 Demographic, clinical and functional data in individual patients at baseline"):
                label = "S1"
            if section == "10" and key(title) == key(
                    "Supplementary Tables 10 Correlations quantitative MRI and clinical/functional/strength parameters"):
                for panel, (_, caption, _, _) in PANELS.items():
                    if key(previous) == key(f"{panel}. Functional/strength parameters: {caption}"):
                        label = "S10" + panel
            if label:
                info = {"source": DOCX, "member": "word/document.xml", "table_number": table_number,
                        "table_caption": title, "panel_caption": previous}
                entries.setdefault(label, []).append((node, info))
                pending_note = info
            previous = ""
    return entries


def flow(data):
    article = ET.fromstring(data)
    if article.findtext('./front/article-meta/article-id[@pub-id-type="doi"]') != "10.1002/jcsm.13451":
        raise ValueError("Unexpected Paris article DOI")

    def prose(node):
        return " ".join("".join(node.itertext()).split())

    fig = article.find('.//fig[@id="jcsm13451-fig-0001"]/caption')
    caption = prose(fig)
    expected = ("one patient (from the placebo group) quitting the study prematurely",
                "18 subjects stayed on sirolimus for the entire study and 4 subjects stopped "
                "sirolimus treatment but remained in the study",
                "44 baseline and 43 year‐1 quantitative MRI data sets",
                "one Dixon series in leg was excluded from further analysis due to partial fat‐water swaps")
    if not all(key(clause) in key(caption) for clause in expected):
        raise ValueError("Figure 1 did not verify the registered visit and imaging exclusions")
    table = article.find('.//table-wrap[@id="jcsm13451-tbl-0001"]')
    headers = [prose(c) for c in table.findall(".//thead//th")]
    row = unique((r for r in table.findall(".//tbody/tr") if prose(r[0]) == "n"), "Table 1 n row")
    counts = {h: int(prose(row[headers.index(h)])) for h in
              ("Controls", "Patients placebo (at baseline)", "Patients sirolimus (at baseline)")}
    if list(counts.values()) != [21, 22, 22]:
        raise ValueError(f"Table 1 cohort counts differ from registration: {counts}")
    methods = [prose(p) for p in article.findall('.//sec[@id="jcsm13451-sec-0011"]/p')]
    return {"status": "verified", "source": ARTICLE, "table_1_n_row": counts,
            "figure_1_caption": caption, "randomized_per_arm": 22,
            "change_pair_ceilings": {"placebo": 21, "sirolimus": 22, "across_arms": 43},
            "healthy_control_change_pairs": 0, "placebo_missed_year_one": 1,
            "sirolimus_stopped_treatment_but_followed": 4,
            "excluded_leg_Dixon_series": 1, "pair_specific_n": "UNKNOWN",
            "source_method": unique((s for s in methods if "Spearman rank" in s), "Spearman method"),
            "source_multiplicity": unique((s for s in methods if "multiple (surrogate)" in s), "MRI convention")}


def decimal_text(raw):
    return unicodedata.normalize("NFKC", raw).strip().translate(str.maketrans("−–‐,", "---."))


def roster(table, location):
    rows = table.findall(W + "tr")
    headers = [word_text(c) for c in rows[0].findall(W + "tc")]
    if [key(h) for h in headers] != [key(h) for h in S1_FIELDS]:
        raise ValueError(f"Unresolved S1 header: {headers}")
    records, issues = [], []
    groups = {arm: [] for arm in ARMS}
    ids = []
    for index, row in enumerate(rows[1:], 2):
        raw = [word_text(c) for c in row.findall(W + "tc")]
        records.append({"row": index, "printed": raw})
        if len(raw) != len(headers):
            issues.append(f"S1 row {index}: wrong number of fields")
            continue
        patient = re.fullmatch(r"(\d+)\s*a?", raw[0].strip(), re.I)
        if patient:
            ids.append(int(patient[1]))
        else:
            issues.append(f"S1 row {index}: unresolved patient label {raw[0]!r}")
        arm = key(raw[1])
        if arm in groups:
            groups[arm].append((index, raw))
        else:
            issues.append(f"S1 row {index}: unknown group {raw[1]!r}")
    if len(ids) != len(set(ids)) or len(records) != 44 or any(len(g) != 22 for g in groups.values()):
        issues.append("Roster failed unique-patient or registered arm-count check")
    summary = {}
    for arm, group in groups.items():
        fields = {}
        for col, field in enumerate(S1_FIELDS[2:], 2):
            missing, values = [], []
            for index, raw in group:
                token = raw[col].strip()
                if token.casefold() in MISSING:
                    missing.append({"row": index, "printed": raw[col]})
                elif col in (2, 9):
                    values.append(token)
                elif re.fullmatch(NUMBER, decimal_text(token)):
                    values.append(Decimal(decimal_text(token)))
                else:
                    issues.append(f"S1 row {index}, {field}: unresolved {raw[col]!r}")
            item = {"n_observed": len(values), "n_missing": len(missing), "missing": missing,
                    "n_unresolved": len(group) - len(values) - len(missing)}
            if col in (2, 9):
                item["counts_as_printed"] = dict(Counter(values))
            elif values:
                item.update(min=min(values), median=statistics.median(values), max=max(values))
            fields[field] = item
        summary[arm] = {"n": len(group), "fields": fields}
    return {"status": "partial" if issues else "verified", **location, "headers": headers,
            "rows": records, "by_randomized_arm": summary, "issues": issues,
            "use": "Baseline roster only. S1 MRS availability does not determine S10 MRI/function pairing."}


def inventory():
    cells = {}
    for arm in ARMS:
        for panel, metric, visit in [("C", "∆cCSArel", "change")] + [
                (p, m, t) for p in PANELS for m, t in (("∆FF", "change"), ("FF", "baseline"))]:
            region, _, outcome, unit = PANELS[panel]
            cell_id = f"S10{panel}/{region}/{metric}/{visit}/{arm}"
            cells[cell_id] = {"panel": "S10" + panel, "region": region, "metric": metric,
                              "visit": visit, "outcome": outcome, "unit": unit, "arm": arm,
                              "primary": metric == "∆cCSArel", "pair_specific_n": "UNKNOWN",
                              "participant_sampling_95ci": "UNMEASURED", "status": "pending"}
    return cells


def locate(table, location, cell):
    source = cell["source"] = dict(location)
    rows = [r.findall(W + "tc") for r in table.findall(W + "tr")]
    # S10D's merged Word grid has narrow spacer widths that split some physical
    # cells. In all panels each printed heading governs one adjacent ρ/P pair.
    heading, sub = rows[:2]
    if len(heading) != 9 or len(sub) != 17:
        raise ValueError("Cannot identify the eight printed column pairs")
    outcome, arm, unit = cell["outcome"], cell["arm"], cell["unit"]
    variable = "∆" + outcome if cell["visit"] == "change" else outcome + " at BL"
    suffix = f"{arm} ({unit})" if unit == "m" else f"({unit}) {arm}"
    wanted = key(f"Correlation with {variable} {suffix}")
    col = unique((i for i, c in enumerate(heading[1:], 1) if key(word_text(c)) == wanted),
                 f"heading {variable} {suffix}")
    source.update(header_row=1, header_cell=col + 1, header_printed=word_text(heading[col]), subheader_row=2)
    labels = [word_text(row[0]) for row in rows]
    region = unique((i for i, text in enumerate(labels) if key(text) == key(cell["region"])),
                    f"region {cell['region']}")
    source.update(region_row=region + 1, region_printed=labels[region])
    candidates = []
    for i in range(region + 1, len(rows)):
        label = key(labels[i])
        if label not in {"ff", "watert2", "ccsa", "∆ff", "∆ccsarel"}:
            break
        if label == key(cell["metric"]):
            candidates.append(i)
    row = unique(candidates, f"{cell['region']} {cell['metric']} row")
    source.update(row=row + 1, row_printed=labels[row])
    if len(rows[row]) != len(sub):
        raise ValueError("Data row and ρ/P subheader have different printed cell counts")
    return sub, rows[row], 2 * col - 1


def observation(sub, data, col, field):
    raw = word_text(data[col])
    heading = word_text(sub[col])
    item = {"printed": raw, "subheader_printed": heading, "physical_column": col + 1}
    if key(heading) != key("ρ" if field == "rho" else "P"):
        return {**item, "status": "invalid", "error": f"Unresolved {field} subheader"}
    if raw.strip().casefold() in MISSING:
        return {**item, "status": "missing"}
    token = decimal_text(raw).replace("≤", "<=").replace("≥", ">=")
    if field == "p":
        token = re.sub(r"^[pP]\s*(?=[=<>])", "", token)
    match = re.fullmatch(rf"(<=|>=|<|>|=)?\s*({NUMBER})", token)
    if not match:
        return {**item, "status": "invalid", "error": "Unrecognized printed number"}
    relation, value = match[1] or "=", Decimal(match[2])
    low, high = Decimal(-1 if field == "rho" else 0), Decimal(1)
    if (not low <= value <= high or (field == "rho" and relation != "=")
            or (relation == "<" and value == low) or (relation == ">" and value == high)):
        return {**item, "status": "invalid", "error": "Invalid relation or out-of-domain value"}
    quantum = Decimal(1).scaleb(value.as_tuple().exponent)
    if relation == "=":
        lower, upper = max(low, value - quantum / 2), min(high, value + quantum / 2)
    elif relation.startswith("<"):
        lower, upper = low, value
    else:
        lower, upper = value, high
    item.update(status="verified", relation=relation, printed_number=value, last_place=quantum,
                kind="rounded" if relation == "=" else "censored", lower=lower, upper=upper)
    if field == "rho":
        item["sign"] = "positive" if lower > 0 else "negative" if upper < 0 else "unresolved"
    return item


def read_cell(cell, tables):
    table, location = unique(tables.get(cell["panel"], []), cell["panel"])
    sub, row, first = locate(table, location, cell)
    for field, col in (("rho", first), ("p", first + 1)):
        try:
            cell[field] = observation(sub, row, col, field)
        except Exception as exc:
            cell[field] = {"status": "invalid", "error": error(exc)}
    statuses = [cell[f]["status"] for f in ("rho", "p")]
    cell["status"] = "verified" if statuses == ["verified", "verified"] else "incomplete"


def finite_decision(cells):
    signs = {c["arm"]: c.get("rho", {}).get("sign", "unresolved") for c in cells.values() if c["primary"]}
    if "negative" in signs.values():
        outcome = "REFUTED"
    elif all(signs.get(arm) == "positive" for arm in ARMS):
        outcome = "SUPPORTED"
    else:
        outcome = "INCONCLUSIVE"
    return {"hypothesis": "H173A", "outcome": outcome, "primary_signs": signs,
            "scope": "Direction of two published coefficients from one trial at printed precision."}


def holm(changes):
    missing = [k for k, c in changes.items() if c.get("p", {}).get("status") != "verified"]
    result = {"method": "Holm", "alpha": ALPHA, "family": list(changes),
              "interpretation": "Upper bounds on adjusted p, using each printed p's upper endpoint."}
    if len(changes) != 8 or missing:
        return {**result, "status": "unavailable", "unavailable_p": missing}
    from statsmodels.stats.multitest import multipletests

    # Holm is coordinatewise nondecreasing, even when the true ranks differ.
    # Decimal object input preserves source precision in Holm's integer products.
    upper = [c["p"]["upper"] for c in changes.values()]
    adjusted = multipletests(upper, alpha=float(ALPHA), method="holm")[1]
    bounds = {k: Decimal(str(v)) for k, v in zip(changes, adjusted, strict=True)}
    return {**result, "status": "completed", "adjusted_p_upper": bounds,
            "upper_at_or_below_alpha": {k: v <= ALPHA for k, v in bounds.items()}}


def contrasts(cells):
    results = []
    for change_id, change in cells.items():
        if change["metric"] != "∆FF":
            continue
        base_id = f"{change['panel']}/{change['region']}/FF/baseline/{change['arm']}"
        base, follow = cells[base_id].get("rho", {}), change.get("rho", {})
        item = {"change_id": change_id, "baseline_id": base_id, "status": "unavailable"}
        if base.get("status") == follow.get("status") == "verified":
            item.update(status="verified", change_minus_baseline=follow["printed_number"] - base["printed_number"],
                        rounding_interval=[follow["lower"] - base["upper"], follow["upper"] - base["lower"]])
        results.append(item)
    return results


def main():
    storage, out, job = attempt_paths()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    versions = {}
    for name in ("statsmodels", "numpy", "scipy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
    provenance = {"commit_of_registration": "d9ed435", "registration_sha256": {}, "sources": {},
                  "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "output": str(out / "results.json"), "checkpoint": str(out / EXP / "checkpoint.json"),
                  "job_id": job["id"],
                  "dispatch_command": ["python3", "tools/dispatch.py", *job["argv"]],
                  "command": [sys.executable, *sys.argv], "python": sys.version, "packages": versions,
                  "platform": platform.platform(), "provider": "local", "cpu": 1, "gpu": "unused",
                  "cuda": "unused", "seeds": [], "stochastic": False}
    cells = inventory()
    record = {"status": "running", "provenance": provenance, "cells": cells,
              "precision": "Nearest printed place, truncated at domain limits. Censor thresholds are as "
                           "printed. Intervals bound publication precision only. Pair-specific ranks and n "
                           "are unavailable. Baseline and follow-up may include different participants.",
              "issues": []}
    checkpoint(out, record)
    contents, tables = {}, {}
    try:
        contents = verified_sources(storage, provenance)
    except Exception as exc:
        record["issues"].append(error(exc))
    for name in SOURCES:
        source = provenance["sources"].get(name, {})
        if source.get("status") != "verified":
            record["issues"].append(f"{name}: {source.get('error', 'no verified registration')}")
    try:
        record["trial_flow"] = flow(contents[ARTICLE])
    except Exception as exc:
        record["trial_flow"] = {"status": "failed", "error": error(exc)}
    try:
        tables = catalog(contents[DOCX])
    except Exception as exc:
        record["issues"].append(f"Supplement unavailable: {error(exc)}")
    try:
        record["baseline_roster"] = roster(*unique(tables.get("S1", []), "S1"))
    except Exception as exc:
        record["baseline_roster"] = {"status": "failed", "error": error(exc)}
    checkpoint(out, record)
    for cell in cells.values():
        try:
            read_cell(cell, tables)
        except Exception as exc:
            cell.update(status="failed", error=error(exc))
            for field in ("rho", "p"):
                cell.setdefault(field, {"status": "unavailable"})
        checkpoint(out, record)
    decision = finite_decision(cells)
    record.update(decision=decision, scientific_status=decision["outcome"],
                  descriptive_contrasts=contrasts(cells))
    changes = {k: c for k, c in cells.items() if c["visit"] == "change"}
    try:
        record["multiplicity"] = holm(changes)
    except Exception as exc:
        record["multiplicity"] = {"status": "failed", "error": error(exc)}
    incomplete = {k: c["status"] for k, c in cells.items() if c["status"] != "verified"}
    record["incomplete_cells"] = incomplete
    failed = (bool(record["issues"]) or record["trial_flow"]["status"] != "verified"
              or record["baseline_roster"]["status"] != "verified" or record["multiplicity"]["status"] == "failed"
              or any(c["status"] == "failed" or any(c.get(f, {}).get("status") == "invalid" for f in ("rho", "p"))
                     for c in cells.values()))
    record["status"] = "failed" if failed else "completed_with_missing_cells" if incomplete else "completed"
    checkpoint(out, record)
    print(EXP, record["status"], decision["outcome"], flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
