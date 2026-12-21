"""Registered Kay between-visit retest and baseline-substitution comparison."""

import hashlib
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from fractions import Fraction
from importlib.metadata import version
from io import BytesIO
from math import comb
from pathlib import Path
from xml.etree import ElementTree as ET


BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
EXP = "exp_179_kay"
REGISTRATION = "a0c9b1c337d2971a7a361190a17fa5f5200f02d5"
DOCUMENTS = {
    "brief.md": "facc8f9bf2f625d39b1bd5241d9710a177262fac0ecd6f1a456d679102a706c4",
    "design.yaml": "1e95a47982d2025ca909fd3749e9f4f5dd03b72c696f63512fd9f96295d41797",
    "source.md": "1bf8ebd060dc591a3da10fad2217fe73189995930413fe77cc6460bbf0f41e5e",
}
DIGEST = "08ec1bd99b1ee826cf9dfa4c82085f856ce99cc4d9e39153d7c2572fea6abd15"
# Positions, units, completeness, classes and thresholds are from the pinned registration.
BLOCKS = {
    "force_N": {"title_row": 243, "title": "Strength (N)", "unit": "N"},
    "thickness_mm": {"title_row": 363, "title": "Muscle Thickness (mm)", "unit": "mm"},
}
HEADERS = {"A": "Subject", "B": "Group", "C": "Pre-training 1", "D": "Pre-training 2",
           "E": "Post-training", "F": "8 weeks post-training"}
ROSTER = {i: "ECCPF" if i <= 15 else "ECC" for i in range(1, 28)}
MISSING_ID = 24  # Both F cells only.
GROUP_TOTALS = {"ECCPF": (15, 15), "ECC": (12, 11)}  # roster, complete
CLASSES = ("ineligible", "neither", "force_only", "thickness_only", "both")
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def mounted(path):
    resolved = path.resolve(strict=True)
    if not NAS.is_mount() or not resolved.is_relative_to(NAS):
        raise ValueError(f"Outside mounted NAS: {resolved}")
    subprocess.run(["findmnt", "-n", "-t", "cifs", "-T", str(resolved)], check=True,
                   stdout=subprocess.DEVNULL)
    return resolved


def attempt_output():
    storage = mounted(BATCH / "storage")
    if storage != mounted(BATCH.parents[1] / "data") / "runs/iteration_179":
        raise ValueError(f"Unexpected batch storage: {storage}")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"])
    if (mounted(attempt) != attempt or attempt.parent != storage
            or not re.fullmatch(r"attempt\.[\w-]+", attempt.name)):
        raise ValueError(f"Unexpected attempt directory: {attempt}")
    out = attempt / "experiments" / BATCH.name
    ledgers = list((attempt / ".marvin/dispatch-jobs").glob("*.json"))
    if mounted(out) != out or len(ledgers) != 1 or mounted(ledgers[0]) != ledgers[0]:
        raise ValueError("Expected one native dispatch ledger in this attempt")
    job = json.loads(ledgers[0].read_bytes())
    if job["state"] != "running" or job["id"] != ledgers[0].stem or job["output_dir"] != str(out):
        raise ValueError("Native job does not own this attempt's output")
    argv = job["argv"]
    if not any(argv[i:i+2] == ["--cpu", "1"] for i in range(len(argv))):
        raise ValueError("Expected a native --cpu 1 dispatch")
    if any(out.iterdir()):
        raise FileExistsError(f"Expected fresh output directory: {out}")
    return storage, out, job


def save(out, record):
    payload = (json.dumps({EXP: record}, indent=2, allow_nan=False) + "\n").encode()
    path = out / "results.json"
    temp = path.with_suffix(".tmp")
    stream = temp.open("xb")
    try:
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except (Exception, KeyboardInterrupt):
        temp.unlink(missing_ok=True)
        raise


def source_bytes(storage, receipt):
    for name, expected in DOCUMENTS.items():
        if hashlib.sha256((BATCH / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from registration {REGISTRATION}")
    mode = receipt["KAY_MODE"]
    if mode not in ("production", "smoke"):
        raise ValueError("KAY_MODE must be smoke or production")
    filename = "Dataset.xlsx" if mode == "production" else "deliberately-missing-kay.xlsx"
    path = storage / "sources" / filename
    receipt["input_path"] = str(path)
    if mode == "smoke" and os.path.lexists(path):
        raise ValueError(f"Smoke input unexpectedly exists: {path}")
    if mounted(path) != path:
        raise ValueError(f"Unexpected source path: {path}")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    receipt.update(input_bytes=len(data), input_sha256=digest)
    if digest != DIGEST or len(data) != 32100:
        raise ValueError(f"Workbook differs from Northampton asset 15508890: {len(data)} bytes, {digest}")
    return data


class Cells:
    """Index XML coordinates; validate each position only when its arm needs it."""

    def __init__(self, sheet):
        self.sheet = sheet
        self.rows = Counter()
        self.by_ref = defaultdict(list)
        with sheet._get_source() as stream:
            data, = ET.parse(stream).getroot().findall(XML + "sheetData")
        for row in data.iterfind(XML + "row"):
            row_id = row.get("r")
            self.rows[row_id] += 1
            for cell in row.iterfind(XML + "c"):
                self.by_ref[cell.get("r")].append((row_id, cell))

    def get(self, col, row):
        ref = f"{col}{row}"
        matches = self.by_ref.get(ref, ())
        if self.rows[str(row)] != 1 or len(matches) > 1:
            raise ValueError(f"Missing/duplicate row or duplicate cell at {ref}")
        if not matches:
            return None
        row_id, cell = matches[0]
        if row_id != str(row) or cell.find(XML + "f") is not None:
            raise ValueError(f"Misplaced or formula-derived cell at {ref}")
        return cell

    def check_text(self, col, row, expected):
        ref = f"{col}{row}"
        cell = self.get(col, row)
        value = None
        if cell is not None:
            kind = cell.get("t")
            values = cell.findall(XML + "v")
            inline = cell.findall(XML + "is")
            if kind == "inlineStr" and len(inline) == 1 and not values:
                value = "".join(t.text or "" for t in inline[0].iter(XML + "t"))
            elif kind in ("s", "str") and len(values) == 1 and not inline:
                value = values[0].text
                if kind == "s":
                    if not re.fullmatch(r"[0-9]+", value or "") or int(value) >= len(self.sheet._shared_strings):
                        raise ValueError(f"Invalid shared-string index at {ref}")
                    value = self.sheet._shared_strings[int(value)]
        if value != expected:
            raise ValueError(f"{ref}: expected {expected!r}, found {value!r}")

    def number(self, col, row, expect_blank=False):
        ref = f"{col}{row}"
        cell = self.get(col, row)
        if cell is not None:
            if cell.get("t", "n") != "n" or cell.find(XML + "is") is not None:
                raise ValueError(f"{ref}: expected numeric XML cell, found {cell.get('t')!r}")
            style = int(cell.get("s", "0"))
            book = self.sheet.parent
            if (not 0 <= style < len(book._cell_styles) or style in book._date_formats
                    or style in book._timedelta_formats):
                raise ValueError(f"{ref}: invalid or date/time cell style {style}")
        values = [] if cell is None else cell.findall(XML + "v")
        if expect_blank:
            if values:
                raise ValueError(f"{ref}: registered follow-up blank contains a value")
            return None
        if len(values) != 1 or not NUMBER.fullmatch(values[0].text or ""):
            raise ValueError(f"{ref}: expected one finite decimal XML literal")
        raw = values[0].text
        if Fraction(raw) <= 0:
            raise ValueError(f"{ref}: nonpositive value {raw!r}")
        return raw


def participant_records(cells):
    # Both blocks must independently identify every registered person and group at its position.
    people = {i: {"participant_id": i, "group": group} for i, group in ROSTER.items()}
    for name, block in BLOCKS.items():
        header = block["title_row"] + 1
        for col in "AB":
            cells.check_text(col, header, HEADERS[col])
        for person, group in ROSTER.items():
            row = header + person
            raw = cells.number("A", row)
            if Fraction(raw) != person:
                raise ValueError(f"A{row}: expected subject {person}, found {raw!r}")
            cells.check_text("B", row, group)
            people[person][name] = {"row": row, "unit": block["unit"], "visits": {}}
    return people


def read_visits(cells, people, name, columns):
    block = BLOCKS[name]
    title = block["title_row"]
    cells.check_text("A", title, block["title"])
    for col in columns:
        cells.check_text(col, title + 1, HEADERS[col])
    for person, participant in people.items():
        endpoint = participant[name]
        for col in columns:
            endpoint["visits"][col] = cells.number(col, endpoint["row"], col == "F" and person == MISSING_ID)


def median_interval(ordered):
    # Compare the exact two-sided binomial tail to 0.05 before choosing either order statistic.
    n = len(ordered)
    mass = 0
    interval = None
    for k in range(1, (n + 1) // 2 + 1):
        mass += comb(n, k - 1)
        tail = Fraction(2 * mass, 2**n)
        if tail > Fraction(1, 20):
            break
        interval = {"ranks_one_based": [k, n-k+1], "lower": float(ordered[k-1]),
                    "upper": float(ordered[n-k]), "nominal_coverage": 0.95,
                    "binomial_coverage": float(1-tail)}
    if interval is None:
        raise ValueError(f"No finite registered median interval for n={n}")
    return interval


def retest(cells, people, name):
    read_visits(cells, people, name, "CD")
    signed, absolute, percentages = [], [], []
    for participant in people.values():
        endpoint = participant[name]
        c, d = (Fraction(endpoint["visits"][col]) for col in "CD")
        difference = d - c
        magnitude = abs(difference)
        percent = 200 * magnitude / (d + c)
        endpoint["retest"] = {"D_minus_C": float(difference), "absolute_change": float(magnitude),
                              "absolute_symmetric_difference_pct": float(percent)}
        signed.append(difference)
        absolute.append(magnitude)
        percentages.append(percent)
    if len(signed) != 27:
        raise ValueError(f"{name}: expected 27 baseline pairs, got {len(signed)}")
    return {
        "unit": BLOCKS[name]["unit"], "paired_n": len(signed),
        "mean_signed_change": float(statistics.mean(signed)),
        "sample_sd_signed_change": statistics.stdev(signed),
        "median_signed_change": float(statistics.median(signed)),
        "min_signed_change": float(min(signed)), "max_signed_change": float(max(signed)),
        "median_absolute_change": float(statistics.median(absolute)),
        "median_absolute_symmetric_difference_pct": float(statistics.median(percentages)),
        "marginal_95pct_interval_median_signed_change": median_interval(sorted(signed)),
    }


def classify(participant, baseline):
    states = {}
    for name in BLOCKS:
        visits = participant[name]["visits"]
        b, e, f = (Fraction(visits[col]) for col in (baseline, "E", "F"))
        gain = e > b
        states[name] = {"gain": gain, "retains_half": (2*f >= e+b) if gain else None}
    force = states["force_N"]["retains_half"]
    thickness = states["thickness_mm"]["retains_half"]
    if force is None or thickness is None:
        category = "ineligible"
    elif force and thickness:
        category = "both"
    elif force:
        category = "force_only"
    elif thickness:
        category = "thickness_only"
    else:
        category = "neither"
    return {"category": category, "endpoints": states}


def joint(cells, people):
    for name in BLOCKS:
        read_visits(cells, people, name, "EF")
    matrix = {a: dict.fromkeys(CLASSES, 0) for a in CLASSES}
    groups = {g: {"roster_n": n, "complete_n": m, "complete_ids": [], "changed_ids": []}
              for g, (n, m) in GROUP_TOTALS.items()}
    gained, lost, always_eligible, within_switch = [], [], [], []
    for person, participant in people.items():
        if person == MISSING_ID:
            participant["joint"] = {"status": "excluded", "reason": "both follow-up values missing",
                                    "C": None, "D": None, "changed": None}
            continue
        first, second = (classify(participant, base) for base in "CD")
        a, b = first["category"], second["category"]
        matrix[a][b] += 1
        group = groups[participant["group"]]
        group["complete_ids"].append(person)
        if a != b:
            group["changed_ids"].append(person)
        if a == "ineligible" and b != "ineligible":
            gained.append(person)
        elif a != "ineligible" and b == "ineligible":
            lost.append(person)
        elif a != "ineligible" and b != "ineligible":
            always_eligible.append(person)
            if a != b:
                within_switch.append(person)
        participant["joint"] = {"status": "complete", "C": first, "D": second, "changed": a != b}

    for group, counts in groups.items():
        if len(counts["complete_ids"]) != counts["complete_n"]:
            raise ValueError(f"{group}: complete roster differs from registration")
        counts["changed_n"] = len(counts["changed_ids"])
    rows = {a: sum(matrix[a].values()) for a in CLASSES}
    cols = {b: sum(matrix[a][b] for a in CLASSES) for b in CLASSES}
    changed = sum(matrix[a][b] for a in CLASSES for b in CLASSES if a != b)
    if (sum(rows.values()) != 26 or sum(cols.values()) != 26
            or changed != len(gained) + len(lost) + len(within_switch)
            or changed != sum(g["changed_n"] for g in groups.values())):
        raise ValueError("Transition counts do not reconcile with the registered cohort")
    return {
        "complete_n": 26, "excluded_ids": [MISSING_ID], "changed_n": changed,
        "class_order": CLASSES, "transition_table_C_rows_D_columns": matrix,
        "row_margins_C": rows, "column_margins_D": cols, "group_switches": groups,
        "eligibility_switches": {"n": len(gained) + len(lost), "became_eligible_ids": gained,
                                 "became_ineligible_ids": lost},
        "switches_among_double_gainers": {"eligible_under_both_n": len(always_eligible),
                                          "eligible_under_both_ids": always_eligible,
                                          "changed_n": len(within_switch), "changed_ids": within_switch},
        "full_roster_outer_bounds": {"roster_n": 27, "lower": changed, "upper": changed + 1},
    }


def run_arms(data, record, out):
    from openpyxl import load_workbook

    with closing(load_workbook(BytesIO(data), read_only=True, keep_links=False)) as book:
        if book.sheetnames != ["Sheet1"]:
            raise ValueError(f"Expected Sheet1 alone, found {book.sheetnames}")
        cells = Cells(book["Sheet1"])
        people = record["participant_records"] = participant_records(cells)
        for name in BLOCKS:
            key = f"retest_{name}"
            try:
                record["arms"][key] = {"status": "completed", **retest(cells, people, name)}
            except Exception as exc:
                record["arms"][key] = {"status": "failed"}
                record["errors"][key] = f"{type(exc).__name__}: {exc}"
            save(out, record)
        if record["errors"]:
            record["errors"]["joint"] = "Classification requires both validated baseline endpoints."
            record["arms"]["joint"] = {"status": "blocked"}
        else:
            try:
                record["arms"]["joint"] = {"status": "completed", **joint(cells, people)}
            except Exception as exc:
                record["arms"]["joint"] = {"status": "failed"}
                record["errors"]["joint"] = f"{type(exc).__name__}: {exc}"


def main():
    record = {
        "status": "running", "hypothesis": "H179A", "decision": None, "errors": {},
        "arms": {k: {"status": "not_run"} for k in ("retest_force_N", "retest_thickness_mm", "joint")},
    }
    out = None
    try:
        storage, out, job = attempt_output()
        receipt = record["receipt"] = {
            "registration": REGISTRATION, "document_sha256": DOCUMENTS,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source_doi": "10.24339/655b814f-302e-4b43-a46f-769c5695553a",
            "asset_url": "https://pure.northampton.ac.uk/ws/files/15508890/Dataset.xlsx",
            "article_doi": "10.1007/s00421-020-04466-7", "expected_sha256": DIGEST,
            "sheet": "Sheet1", "blocks": BLOCKS, "header_by_column": HEADERS,
            "provider": "local", "cpu_requested": 1, "gpu_used": None, "stochastic": False, "seeds": [],
            "KAY_MODE": os.environ.get("KAY_MODE"), "python": sys.version, "platform": platform.platform(),
            "started_utc": datetime.now(timezone.utc).isoformat(), "job_id": job["id"],
            "attempt": str(out.parent.parent), "output": str(out / "results.json"),
            "dispatch_command": ["python3", "tools/dispatch.py", *job["argv"]],
            "command": [sys.executable, *sys.argv],
        }
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = min(n for n in (70_000_000_000, soft, hard) if n != resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
        receipt["address_space_limit_bytes"] = cap
        data = source_bytes(storage, receipt)
        receipt["openpyxl"] = version("openpyxl")
        run_arms(data, record, out)
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["execution"] = f"{type(exc).__name__}: {exc}"
    if record["errors"]:
        partial = any(arm["status"] == "completed" for arm in record["arms"].values())
        record["status"] = "partial" if partial else "failed"
    else:
        # Only the native collector can establish that this process exited successfully.
        # Post-run evaluation applies the registered decision rule to a completed native job.
        record.update(status="completed", decision_status="requires_native_completion")
    if "receipt" in record:
        record["receipt"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if out is not None:
        try:
            save(out, record)
        except (Exception, KeyboardInterrupt) as exc:
            record.update(status="failed", decision=None)
            record["errors"]["persist"] = f"{type(exc).__name__}: {exc}"
    # The local adapter parses the last JSON line for its native status/metrics receipt.
    print(json.dumps({k: record[k] for k in ("status", "decision", "errors")}), flush=True)
    return int(bool(record["errors"]))


if __name__ == "__main__":
    sys.exit(main())
