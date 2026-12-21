"""Validate the pinned Liu and Chen V1 workbook and score the registered joint response."""
from collections import Counter
from decimal import Decimal
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import yaml


BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
SOURCES = BATCH / "storage" / "sources"
NAS = Path("<DATA_ROOT>")
EXPERIMENT = "exp_170_joint_response"
WORKBOOK, PAPER = "liu-v1.xlsx", "liu-paper.xml"
GROUPS = ("AS", "PLA")
# Exact source headers registered in brief.md; the duplicated pre_BMI columns select nothing.
SHEETS = {
    "Measurements of sarcopenia": {
        "chair": ("pre_Five-repetition chair stand_seconds", "pst_Five-repetition chair stand_seconds"),
        "smi": ("pre_SMI", "pst_SMI"),
    },
    "Blood parameters": {"il6": ("pre_IL-6_pg/ml", "pst_IL-6_pg/ml")},
}


def blank(value):
    return value is None or value == ""


def read_sheet(name, sheet, endpoints, problems):
    """Return {id: (group, {endpoint: (pre, post)})} and the trailing blank rows ignored."""
    sheet.reset_dimensions()  # openpyxl read-only mode otherwise trusts the stored dimension tag
    rows = list(sheet.iter_rows(values_only=True))
    total = len(rows)
    while rows and all(blank(value) for value in rows[-1]):
        rows.pop()
    trailing = total - len(rows)
    if not rows:
        problems.append(f"{name}: no header row")
        return {}, trailing
    header, *data = rows
    index = {}
    for column in ("id", "group", *(c for pair in endpoints.values() for c in pair)):
        hits = [i for i, label in enumerate(header) if label == column]
        if len(hits) == 1:
            index[column] = hits[0]
        else:
            problems.append(f"{name}: column {column!r} appears {len(hits)} times")
    if len(index) != 2 + 2 * len(endpoints):
        return {}, trailing
    records = {}
    for number, row in enumerate(data, start=2):
        where = f"{name} row {number}"
        if all(blank(value) for value in row):
            problems.append(f"{where}: blank row before later records")
            continue
        if any(not blank(value) for value in row[len(header):]):
            problems.append(f"{where}: value outside the header columns")
        row = tuple(row) + (None,) * (len(header) - len(row))
        code, group = row[index["id"]], row[index["group"]]
        if not isinstance(code, str) or not code.strip():
            problems.append(f"{where}: id is not non-empty text ({type(code).__name__})")
            continue
        where += f" id {code!r}"
        if code in records:
            problems.append(f"{where}: id repeated in sheet")
            continue
        if group not in GROUPS:
            problems.append(f"{where}: group {group!r} is not AS or PLA")
        values = {}
        for endpoint, columns in endpoints.items():
            pair = []
            for column in columns:
                value = row[index[column]]
                if blank(value):
                    problems.append(f"{where} {column}: missing")
                elif isinstance(value, bool) or not isinstance(value, (int, float)):
                    problems.append(f"{where} {column}: nonnumeric {type(value).__name__}")
                else:
                    stored = Decimal(str(value))  # the stored cell's decimal string, not binary float
                    if not stored.is_finite():
                        problems.append(f"{where} {column}: nonfinite")
                    elif stored <= 0:
                        problems.append(f"{where} {column}: nonpositive")
                    else:
                        pair.append(stored)
            values[endpoint] = tuple(pair)
        records[code] = (group, values)
    return records, trailing


def load_rows(workbook_bytes, design):
    """Strictly validate both sheets; return score() rows and the validation summary."""
    from openpyxl import load_workbook

    problems, sheets, summary = [], {}, {}
    book = load_workbook(io.BytesIO(workbook_bytes), read_only=True, data_only=True)
    try:
        for name, endpoints in SHEETS.items():
            if name not in book.sheetnames:
                problems.append(f"sheet {name!r} absent")
                continue
            records, trailing = read_sheet(name, book[name], endpoints, problems)
            sheets[name] = records
            counts = Counter(group for group, _ in records.values())
            summary[name] = {"records": len(records), "AS": counts["AS"], "PLA": counts["PLA"],
                             "trailing_blank_rows_ignored": trailing}
    finally:
        book.close()
    if len(sheets) == len(SHEETS):
        performance, blood = (sheets[name] for name in SHEETS)
        only_p, only_b = sorted(set(performance) - set(blood)), sorted(set(blood) - set(performance))
        if only_p or only_b:
            problems.append(f"ID sets differ: only in performance {only_p}, only in blood {only_b}")
        discordant = sorted(c for c in set(performance) & set(blood) if performance[c][0] != blood[c][0])
        if discordant:
            problems.append(f"group labels differ between sheets for IDs {discordant}")
        for name, records in sheets.items():
            counts = {g: summary[name][g] for g in GROUPS}
            if counts != dict(design["arms"]):
                problems.append(f"{name}: arm counts {counts} differ from registered {design['arms']}")
    if problems:
        raise ValueError(f"{len(problems)} validation problem(s): " + "; ".join(problems))
    rows = [{"id": code, "group": group, **values, "il6": blood[code][1]["il6"]}
            for code, (group, values) in performance.items()]
    summary.update(missing=0, nonnumeric=0, nonfinite=0, nonpositive=0, repeated_ids=0,
                   id_set_differences=0, group_label_differences=0)
    return rows, summary


def main():
    design = yaml.safe_load((BATCH / "design.yaml").read_text())
    if design["experiment"] != EXPERIMENT or set(design["arms"]) != set(GROUPS):
        raise ValueError("Registered experiment or arms differ from this entry point")
    out = (ROOT / design["output"]).resolve()
    if not out.is_relative_to(NAS) or not SOURCES.resolve().is_relative_to(NAS):
        raise RuntimeError("Both sources and output must resolve to the mounted NAS")
    for target in (out.parent, SOURCES):
        subprocess.run(["findmnt", "-T", str(target), "-t", "cifs", "-n"],
                       check=True, stdout=subprocess.DEVNULL)
    if out.exists():
        raise FileExistsError(out)
    manifest = {}
    for line in (ROOT / design["input_manifest"]).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = ROOT / name
        if path.parent != SOURCES or path.name in manifest:
            raise ValueError(f"Unexpected source path: {name}")
        manifest[path.name] = digest
    if set(manifest) != {WORKBOOK, PAPER}:
        raise ValueError("Registered and required source files differ")
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "openpyxl": version("openpyxl"),
        "statsmodels": version("statsmodels"),
        "command": [sys.executable, *sys.argv],
        "provider": "local CPU", "cores_requested": 1, "seeds": [],
    }
    if environment["statsmodels"] != design["interval"]["version"]:
        raise RuntimeError("Installed interval implementation differs from registered version")

    record = {"environment": environment, "inputs": {}}
    try:
        data = {}
        for name in (WORKBOOK, PAPER):
            data[name] = (SOURCES / name).read_bytes()
            record["inputs"][name] = actual = hashlib.sha256(data[name]).hexdigest()
            if actual != manifest[name]:
                raise ValueError(f"Input hash mismatch: {name}")
        rows, record["validation"] = load_rows(data[WORKBOOK], design)
        from score import score

        record["metrics"] = score(rows, design)
        json.dumps(record["metrics"], allow_nan=False)
        record["status"] = "completed"
    except Exception as exc:
        record.pop("metrics", None)
        record.pop("validation", None)
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as handle:
        json.dump({EXPERIMENT: record}, handle, allow_nan=False, indent=2)
        handle.write("\n")
    os.replace(handle.name, out)
    print(EXPERIMENT, record["status"], record.get("error", ""))
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
