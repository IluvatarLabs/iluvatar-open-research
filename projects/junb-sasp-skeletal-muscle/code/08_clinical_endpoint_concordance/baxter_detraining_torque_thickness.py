"""Archival analysis module."""

import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, Inexact, MAX_PREC, localcontext
from importlib.metadata import version
from io import BytesIO
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as ET


BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
EXP = "exp_178_baxter"
REGISTRATION = "c02cb4df69afba09463f911e349b57df1cdacb43"
DOCUMENTS = {
    "brief.md": "8c54f46253dd93e5516bde9532a88d2214f1c8618e4396c0079ef63a4afff7f4",
    "source.md": "996462b6489ed7918407aaf64237ad885f6b5e50393f873ad6bcc687a8388b20",
    "design.yaml": "c0fb1cf4fe220684141606c5a985dac217ffc30f54f0c4b0edb2f4e86f2f6866",
}
DIGEST = "70c05d9aec91daa1e7d3d7924e4e986c39800ab2d2d53e35837a604211f61bfa"
# All keys, coordinates, thresholds and score weights are from the three registered documents.
ROSTER = {"G1X": (1, 6, 8, 12, 17, 18, 20, 21, 25, 27),
          "G2X": (4, 9, 10, 14, 16, 19, 22, 23, 24, 28, 29)}
COLUMNS = {"MVIC": {"BL": "S", "PT": "T", "PDT": "V"},
           "VLThick": {"BL": "K", "PT": "L", "PDT": "N"}}
ARMS = (("primary", Decimal("0.5"), None),
        ("quarter", Decimal("0.25"), None), ("three_quarters", Decimal("0.75"), None),
        ("half_with_10pct_gain", Decimal("0.5"), Decimal("0.10")))
SCORES = {"torque_only": 1, "thickness_only": -1, "both_retained": 0,
          "neither_retained": 0, "ineligible": 0}
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def mounted(path):
    resolved = path.resolve(strict=True)
    if not NAS.is_mount() or not resolved.is_relative_to(NAS):
        raise ValueError(f"Outside the mounted NAS: {resolved}")
    subprocess.run(["findmnt", "-n", "-T", str(resolved), "-t", "cifs"],
                   check=True, stdout=subprocess.DEVNULL)
    return resolved


def attempt_output():
    """Use the same fresh native job, exclusive checkpoint and output layout as batch 177."""
    storage = mounted(BATCH / "storage")
    if storage != mounted(BATCH.parents[1] / "data") / "runs/iteration_178":
        raise ValueError(f"Unexpected storage: {storage}")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"])
    if (mounted(attempt) != attempt or attempt.parent != storage
            or not re.fullmatch(r"attempt\.[\w-]+", attempt.name)):
        raise ValueError(f"Unexpected attempt: {attempt}")
    out = attempt / "experiments" / BATCH.name
    ledgers = list((attempt / ".marvin/dispatch-jobs").glob("*.json"))
    if mounted(out) != out or len(ledgers) != 1 or mounted(ledgers[0]) != ledgers[0]:
        raise ValueError("Expected one native job in this attempt")
    job = json.loads(ledgers[0].read_bytes())
    if job["state"] != "running" or job["id"] != ledgers[0].stem or job["output_dir"] != str(out):
        raise ValueError("Native job does not own the output directory")
    if os.path.lexists(out / "results.json"):
        raise FileExistsError(out / "results.json")
    (out / EXP).mkdir()
    return storage, out, job


def save(out, record):
    payload = (json.dumps({EXP: record}, indent=2, allow_nan=False) + "\n").encode()
    for path in (out / EXP / "checkpoint.json", out / "results.json"):
        temp = path.with_suffix(".tmp")
        with temp.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)


def source_bytes(storage, provenance):
    mode = provenance["BAXTER_MODE"]
    if mode not in ("smoke", "production"):
        raise ValueError("BAXTER_MODE must be smoke or production")
    for name, expected in DOCUMENTS.items():
        if hashlib.sha256((BATCH / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from registration {REGISTRATION}")
    path = storage / ("deliberately-missing-baxter.xlsx" if mode == "smoke" else "Public_data.xlsx")
    provenance.update(input_path=str(path), expected_sha256=DIGEST)
    if mode == "smoke" and os.path.lexists(path):
        raise ValueError(f"Smoke input unexpectedly exists: {path}")
    if mounted(path) != path:
        raise ValueError(f"Unexpected input path: {path}")
    data = path.read_bytes()
    provenance.update(input_bytes=len(data), input_sha256=hashlib.sha256(data).hexdigest())
    if provenance["input_sha256"] != DIGEST:
        raise ValueError(f"Workbook SHA-256 mismatch: {provenance['input_sha256']}")
    return data


def text_value(cell, sheet):
    if cell is None:
        return None
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(XML + "t"))
    raw = cell.findtext(XML + "v")
    if kind == "s":
        if not raw or not raw.isascii() or not raw.isdigit() or int(raw) >= len(sheet._shared_strings):
            raise ValueError(f"Invalid shared string at {cell.get('r')}: {raw!r}")
        return sheet._shared_strings[int(raw)]
    return raw if kind == "str" else None


def registered_rows(sheet):
    """Resolve keys before decoding measurements. A16 is the qualified numeric summary."""
    from openpyxl.utils.cell import coordinate_from_string

    expected = {"Participant ID": "A", "Group": "B"}
    expected.update({f"{name}_{visit}": col for name, visits in COLUMNS.items() for visit, col in visits.items()})
    with sheet._get_source() as stream:
        sheet_data, = ET.parse(stream).getroot().findall(XML + "sheetData")
    headers = {}
    rows = {}
    seen = set()
    for row in sheet_data.iterfind(XML + "row"):
        number = int(row.attrib["r"])
        if number in seen or number <= 0:
            raise ValueError(f"Invalid or duplicate row {number}")
        seen.add(number)
        cells = {}
        for cell in row.iterfind(XML + "c"):
            ref = cell.attrib["r"]
            col, ref_row = coordinate_from_string(ref)
            if ref_row != number or col in cells:
                raise ValueError(f"Misplaced or duplicate cell {ref}")
            cells[col] = cell
        if number == 1:
            for col, cell in cells.items():
                label = text_value(cell, sheet)
                if label in expected:
                    if label in headers or cell.find(XML + "f") is not None:
                        raise ValueError(f"Ambiguous or derived header {label} at {col}1")
                    headers[label] = col
            continue
        if number == 16:
            continue
        group = text_value(cells.get("B"), sheet)
        if group not in ROSTER:
            continue
        key = cells.get("A")
        if (cells["B"].find(XML + "f") is not None or key is None or key.get("t", "n") != "n"
                or key.find(XML + "f") is not None or len(key.findall(XML + "v")) != 1):
            raise ValueError(f"Expected literal group and numeric ID at row {number}")
        token = key.findtext(XML + "v") or ""
        if not NUMBER.fullmatch(token) or Decimal(token) not in ROSTER[group]:
            raise ValueError(f"Unregistered ID {token!r} for {group} at row {number}")
        person = int(Decimal(token))
        if person in rows:
            raise ValueError(f"Duplicate participant {person} at row {number}")
        rows[person] = (group, number, cells)
    if headers != expected:
        raise ValueError(f"Registered headers differ: expected {expected}, found {headers}")
    expected_ids = set(ROSTER["G1X"] + ROSTER["G2X"])
    if rows.keys() != expected_ids:
        raise ValueError(f"Roster mismatch; missing IDs {sorted(expected_ids - rows.keys())}")
    return rows


def read_measure(cell, ref, sheet):
    """Keep literal XML decimals and Excel types. No textual missing marker was qualified."""
    if cell is None:
        return {"cell": ref, "type": None, "raw": None, "status": "blank"}
    kind = cell.get("t", "n")
    raw = cell.findtext(XML + "v")
    entry = {"cell": ref, "type": kind, "raw": raw, "status": "invalid"}
    formula = cell.find(XML + "f")
    if formula is not None:
        entry["formula"] = {"expression": formula.text, "attributes": dict(formula.attrib)}
        entry["reason"] = "unverified formula-derived measurement"
        return entry
    if len(cell.findall(XML + "v")) > 1 or len(cell.findall(XML + "f")) > 1:
        entry["reason"] = "multiple stored values or formulas"
    elif kind != "n":
        entry["reason"] = "Excel error" if kind == "e" else "nonnumeric measurement"
        if kind in ("inlineStr", "s", "str"):
            entry["text"] = text_value(cell, sheet)
    elif cell.find(XML + "is") is not None:
        entry["reason"] = "inline text in numeric cell"
    elif formula is None and cell.find(XML + "v") is None:
        entry["status"] = "blank"
    elif raw is None or not NUMBER.fullmatch(raw):
        entry["reason"] = "missing or nonfinite/nonnumeric stored value"
    else:
        style = int(cell.get("s", 0))
        if not 0 <= style < len(sheet.parent._cell_styles):
            entry["reason"] = "invalid Excel style"
        elif style in sheet.parent._date_formats or style in sheet.parent._timedelta_formats:
            entry["reason"] = "Excel date or time"
        elif Decimal(raw) <= 0:
            entry["reason"] = "nonpositive measurement"
        else:
            entry["status"] = "observed"
    return entry


def characterize(sheet, record):
    rows = registered_rows(sheet)
    people = record["participants"] = {}
    qa = record["source_checks"] = {}
    invalid = []
    for group, ids in ROSTER.items():
        tally = {f"{name}_{visit}": dict(observed=0, blank=0, invalid=0)
                 for name, visits in COLUMNS.items() for visit in visits}
        matched = []
        qa[group] = {"roster_n": len(ids), "cells_by_measure_visit": tally, "all_six_observed_ids": matched}
        for person in ids:
            _, row, cells = rows[person]
            participant = people[person] = {"group": group, "sheet_row": row}
            complete = True
            for name, visits in COLUMNS.items():
                endpoint = participant[name] = {}
                for visit, col in visits.items():
                    entry = read_measure(cells.get(col), f"{col}{row}", sheet)
                    endpoint[visit] = entry
                    tally[f"{name}_{visit}"][entry["status"]] += 1
                    if entry["status"] != "observed":
                        complete = False
                    if entry["status"] == "invalid":
                        invalid.append(f"{entry['cell']}: {entry['reason']}")
            if complete:
                matched.append(person)
    if invalid:
        raise ValueError("Unresolved measurement errors: " + " | ".join(invalid))

    # Exact subtractions in native units. None can now only denote a real blank.
    for participant in people.values():
        for name, visits in COLUMNS.items():
            endpoint = participant[name]
            values = {v: Decimal(endpoint[v]["raw"]) if endpoint[v]["status"] == "observed" else None
                      for v in visits}
            for after, before in (("PT", "BL"), ("PDT", "PT"), ("PDT", "BL")):
                delta = None
                if values[after] is not None and values[before] is not None:
                    delta = str(values[after] - values[before])
                endpoint[f"{after}_minus_{before}"] = delta


def endpoint_states(endpoint, fraction, minimum_gain):
    gain = endpoint["PT_minus_BL"]
    if gain is None:
        # Even one missing initial value admits all three states under the registered outer bound.
        return ("ineligible", "below", "retained")
    gain = Decimal(gain)
    if gain <= 0 or (minimum_gain is not None and gain < minimum_gain * Decimal(endpoint["BL"]["raw"])):
        return ("ineligible",)
    late = endpoint["PDT_minus_BL"]
    if late is None:
        return ("below", "retained")
    return ("retained",) if Decimal(late) >= fraction * gain else ("below",)


def category(torque, thickness):
    if "ineligible" in (torque, thickness):
        return "ineligible"
    if torque == thickness:
        return "both_retained" if torque == "retained" else "neither_retained"
    return "torque_only" if torque == "retained" else "thickness_only"


def summarize(classifications, ids):
    counts = Counter()
    confirmed = lower = upper = 0
    unresolved = []
    for person in ids:
        row = classifications[person]
        counts[row["classification"]] += 1
        confirmed += "ineligible" not in row["possible_categories"]
        lower += row["lower"]
        upper += row["upper"]
        if row["classification"] == "unresolved":
            unresolved.append(person)
    n = len(ids)
    cells = {label: counts[label] for label in SCORES if label != "ineligible"}
    return {
        "roster_n": n, "confirmed_double_gainer_n": confirmed,
        "retention_cells": cells,
        "confirmed_double_gainers_with_unresolved_retention": confirmed - sum(cells.values()),
        "confirmed_ineligible_n": counts["ineligible"], "eligibility_unknown_n": n - counts["ineligible"] - confirmed,
        "unresolved_ids": unresolved, "S": lower if lower == upper else None,
        "conservative_S_bounds": {"lower": lower, "upper": upper},
        "percentage_point_bounds_per_roster": {"lower": 100 * lower / n, "upper": 100 * upper / n},
    }


def analyze(people, fraction, minimum_gain):
    classifications = {}
    for person, row in people.items():
        torque = endpoint_states(row["MVIC"], fraction, minimum_gain)
        thickness = endpoint_states(row["VLThick"], fraction, minimum_gain)
        possible = sorted({category(t, h) for t, h in product(torque, thickness)})
        scores = [SCORES[c] for c in possible]
        classifications[person] = {
            "classification": possible[0] if len(possible) == 1 else "unresolved",
            "MVIC_states": torque, "VLThick_states": thickness, "possible_categories": possible,
            "lower": min(scores), "upper": max(scores),
        }
    return {
        "status": "completed", "retention_fraction": str(fraction),
        "minimum_relative_gain": None if minimum_gain is None else str(minimum_gain),
        "by_id": classifications, "pooled": summarize(classifications, list(people)),
        "by_group": {group: summarize(classifications, ids) for group, ids in ROSTER.items()},
    }


def primary_decision(pooled):
    bounds = pooled["conservative_S_bounds"]
    if pooled["confirmed_double_gainer_n"]:
        if bounds["lower"] > 0:
            return "SUPPORTED"
        if bounds["upper"] <= 0:
            return "REFUTED"
    return "INCONCLUSIVE"


def main():
    record = {"status": "running", "hypothesis": "H178A", "decision": None, "arms": {}, "errors": {}}
    out = None
    try:
        storage, out, job = attempt_output()
        prov = record["provenance"] = {
            "registration": REGISTRATION, "document_sha256": DOCUMENTS,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "BAXTER_MODE": os.environ.get("BAXTER_MODE"), "job_id": job["id"],
            "attempt": str(out.parent.parent), "output": str(out / "results.json"),
            "dispatch_command": ["python3", "tools/dispatch.py", *job["argv"]], "command": [sys.executable, *sys.argv],
            "provider": "local", "python": sys.version, "platform": platform.platform(),
            "gpu_used": None, "cuda_used": None, "seeds": [], "stochastic": False,
            "sheet": "RAW", "columns": COLUMNS, "units": {"MVIC": "N·m", "VLThick": "mm"},
            "source_doi": "10.24339/df144f2b-b9be-4b65-9c6f-65d4934b5df4",
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = min(n for n in (70_000_000_000, soft, hard) if n != resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
        prov["address_space_limit_bytes"] = cap
        data = source_bytes(storage, prov)
        from openpyxl import load_workbook

        prov["openpyxl"] = version("openpyxl")
        with localcontext() as ctx:
            # Only finite-decimal +, - and * are needed for all decision-bearing operations.
            ctx.prec = MAX_PREC
            ctx.traps[Inexact] = True
            with closing(load_workbook(BytesIO(data), read_only=True, keep_links=False)) as book:
                if book.sheetnames != ["RAW"]:
                    raise ValueError(f"Unexpected worksheet list: {book.sheetnames}")
                characterize(book["RAW"], record)
            for name, fraction, minimum_gain in ARMS:
                try:
                    arm = analyze(record["participants"], fraction, minimum_gain)
                    if name == "primary":
                        arm["decision"] = primary_decision(arm["pooled"])
                    record["arms"][name] = arm
                except Exception as exc:
                    record["arms"][name] = {"status": "failed", "decision": None}
                    record["errors"][name] = f"{type(exc).__name__}: {exc}"
                    if name == "primary":
                        break
                save(out, record)
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["execution"] = f"{type(exc).__name__}: {exc}"
    primary = record["arms"].get("primary", {})
    if record["errors"]:
        record["status"] = "partial" if primary.get("status") == "completed" else "failed"
    else:
        record.update(status="completed", decision=primary["decision"])
    if "provenance" in record:
        record["provenance"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if out is not None:
        save(out, record)
    print(json.dumps({k: record[k] for k in ("status", "decision", "errors")}), flush=True)
    return int(bool(record["errors"]))


if __name__ == "__main__":
    sys.exit(main())
