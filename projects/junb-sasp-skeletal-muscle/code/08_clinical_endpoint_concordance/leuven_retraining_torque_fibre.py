"""MARVIN_175_MISSING_INPUT_SMOKE=1 selects a deliberately absent workbook for the
failure/checkpoint path through the same configured provider.
"""
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib import metadata
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET


BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
EXP = "exp_175_retraining"
REG = "7c425c6b9c63b2446963d68313ee2cd0ae0706d8"
REGISTERED = {
    "brief.md": "7ae21ca010e1d0de7e70507c1795c3bdd731aa4dad67ecc0a2325265a9ce881e",
    "design.yaml": "ba2a08a69139468dc3e705ab0d2f6a8389fe9715a4b15cff767ab307dc623a00",
}
WORKBOOK = "tcxsp69jbd_Raw_data.xlsx"
DIGEST = "eccbfe7340cb410a7849dfa5595596b36164354c888c4084492a10e1736bc1d9"
# All scientific parameters come from brief.md and design.yaml at REG.
GROUPS = ("EXE", "CTR")
BIOPSY = {"EXE": tuple("ABCDEF"), "CTR": tuple("GHI")}
TORQUE = ("SPT_T", "SPT_D", "SPT_R")
AREA = ("CSA_T2_D", "CSA_T2_R")
PRIMARY = 10
MARGINS = (PRIMARY, 5, 15)  # percentage points on each threshold
CONFIDENCE = 0.95
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def mounted(path):
    target = path.resolve(strict=True)
    if not os.path.ismount(NAS) or not target.is_relative_to(NAS):
        raise ValueError(f"Expected mounted NAS path, got {target}")
    subprocess.run(["findmnt", "-n", "-T", str(target), "-t", "cifs"],
                   check=True, stdout=subprocess.DEVNULL)
    return target


def attempt_paths():
    storage = mounted(BATCH / "storage")
    if storage != mounted(BATCH.parents[1] / "data") / "runs" / "iteration_175":
        raise ValueError(f"Unexpected batch storage: {storage}")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"])
    if (mounted(attempt) != attempt or attempt.parent != storage
            or not re.fullmatch(r"attempt\.[\w-]+", attempt.name)):
        raise ValueError(f"Expected a fresh native attempt under {storage}, got {attempt}")
    out = attempt / "experiments" / BATCH.name
    if mounted(out) != out or not out.is_dir():
        raise ValueError(f"Unexpected attempt output: {out}")
    ledgers = list((attempt / ".marvin/dispatch-jobs").glob("*.json"))
    if len(ledgers) != 1 or mounted(ledgers[0]) != ledgers[0]:
        raise ValueError("Expected one native dispatch ledger in this attempt")
    job = json.loads(ledgers[0].read_bytes())
    if job["state"] != "running" or job["id"] != ledgers[0].stem or job["output_dir"] != str(out):
        raise ValueError("Running native job and attempt output directory disagree")
    if os.path.lexists(out / "results.json"):
        raise FileExistsError(out / "results.json")
    (out / EXP).mkdir()  # Exclusive even when native dispatch has invalidated results.json.
    return storage, out, job


def save(out, record):
    payload = (json.dumps({EXP: record}, allow_nan=False, indent=2) + "\n").encode()
    # Separate files: native result invalidation must never remove the evidence copy.
    for dest in (out / EXP / "checkpoint.json", out / "results.json"):
        tmp = dest.with_suffix(".tmp")
        with tmp.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, dest)


def frozen_bytes(storage, provenance, smoke):
    for name, expected in REGISTERED.items():
        digest = hashlib.sha256((BATCH / name).read_bytes()).hexdigest()
        provenance["registration_sha256"][name] = digest
        if digest != expected:
            raise ValueError(f"{name} differs from registration {REG}")
    name = "deliberately-missing-workbook.xlsx" if smoke else WORKBOOK
    path = storage / "inputs" / name
    provenance["input"] = {"path": str(path), "expected_sha256": DIGEST}
    if smoke and os.path.lexists(path):
        raise ValueError("Smoke path unexpectedly exists; refusing to read it")
    if mounted(path) != path:
        raise ValueError(f"Unexpected input path: {path}")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    provenance["input"].update(sha256=digest, size_bytes=len(data))
    if digest != DIGEST:
        raise ValueError(f"Workbook SHA-256 mismatch: {digest}")
    return data  # Parse precisely the bytes just hashed, without reopening the path.


def cell_content(cell, strings):
    """Return XLSX type, literal/cached text and formula flag for a selected cell."""
    if cell is None:
        return "n", None, False
    kind = cell.get("t", "n")
    raw = cell.findtext(XML + "v")
    if kind == "s" and raw is not None:
        raw = strings[int(raw)]
    elif kind == "inlineStr":
        raw = "".join(node.text or "" for node in cell.iter(XML + "t"))
    return kind, raw, cell.find(XML + "f") is not None


def measurement(content, cell_ref):
    kind, raw, formula = content
    # Text and Excel error markers retain their spelling. Unusable cells never become zero.
    audit = {"cell": cell_ref, "source": raw, "formula": formula, "type": kind}
    if not formula and kind in ("s", "inlineStr", "str", "e") and raw == "#N/A":
        state, reason = "missing", "missing marker"
    elif kind == "e":
        state, reason = "invalid", "Excel error"
    elif raw is None or raw == "":
        state, reason = ("invalid", "uncached formula") if formula else ("missing", "blank")
    elif kind != "n":
        state, reason = "invalid", "nonnumeric"
    else:
        try:
            number = Decimal(raw)
        except InvalidOperation:
            state, reason = "invalid", "malformed number"
        else:
            if number.is_finite() and number > 0:
                return Fraction(number), {**audit, "status": "valid"}
            state, reason = "invalid", "nonpositive" if number.is_finite() else "nonfinite"
    return None, {**audit, "status": state, "reason": reason}


def row_cells(ws, row, wanted=None):
    from openpyxl.utils.cell import coordinate_from_string

    cells = {}
    for cell in row.iterfind(XML + "c"):
        ref = cell.attrib["r"]
        column, _ = coordinate_from_string(ref)
        if wanted is None or column in wanted:
            if column in cells:
                raise ValueError(f"{ws.title}: duplicate cell {ref}")
            cells[column] = cell_content(cell, ws._shared_strings)
    return cells


def read_sheet(ws, header, id_field, fields, legend_key, unit_text, issues):
    people, cell_qa, unmatched_rows = {}, {}, {}
    legend = {}
    blank = ("n", None, False)
    # One worksheet stream keeps header discovery from decoding any participant values.
    with ws._get_source() as source:
        rows = (elem for _, elem in ET.iterparse(source, events=("end",)) if elem.tag == XML + "row")
        for row in rows:
            row_no = int(row.attrib["r"])
            if row_no == header:
                headers = row_cells(ws, row)
                row.clear()
                break
            if row_no > header:
                raise ValueError(f"{ws.title}: missing header row {header}")
            cells = row_cells(ws, row, {"A", "B"})
            legend[cells.get("A", blank)[1]] = cells.get("B", blank)[1]
            row.clear()
        else:
            raise ValueError(f"{ws.title}: missing header row {header}")
        if unit_text not in str(legend.get(legend_key, "")):
            raise ValueError(f"{ws.title}: expected {legend_key} legend containing {unit_text!r}")
        columns = {}
        for key in (id_field, "GROUP", *fields):
            matches = [col for col, (_, raw, _) in headers.items() if raw == key]
            if len(matches) != 1:
                raise ValueError(f"{ws.title} row {header}: missing or duplicate column {key}")
            columns[key] = matches[0]

        wanted = set(columns.values())
        for row in rows:
            row_no = int(row.attrib["r"])
            cells = row_cells(ws, row, wanted)
            row.clear()
            values = {k: cells.get(col, blank) for k, col in columns.items()}
            if not any(raw is not None or formula for _, raw, formula in values.values()):
                continue
            label, group = values[id_field][1], values["GROUP"][1]
            person = {"group": group, "row": row_no}
            row_qa = {}
            for field in fields:
                ref = f"{ws.title}!{columns[field]}{row_no}"
                person[field], audit = measurement(values[field], ref)
                row_qa[field] = audit
                if audit["status"] == "invalid":
                    issues.append(f"{ref} ({field}): {audit['reason']}; source={audit['source']!r}")
            if (not label or label.strip() != label or group not in GROUPS
                    or values[id_field][0] not in ("s", "inlineStr", "str")):
                issues.append(f"{ws.title} row {row_no}: invalid ID/GROUP {label!r}/{group!r}")
            elif label in people:
                issues.append(f"{ws.title} row {row_no}: duplicate ID {label!r}")
            else:
                people[label], cell_qa[label] = person, row_qa
                continue
            unmatched_rows[row_no] = row_qa

    by_group = {}
    for group in GROUPS:
        ids = sorted(p for p in people if people[p]["group"] == group)
        summaries = {}
        for field in fields:
            valid = [people[p][field] for p in ids if people[p][field] is not None]
            statuses = Counter(cell_qa[p][field]["status"] for p in ids)
            summaries[field] = {
                "n": len(ids), "valid": len(valid), "missing": statuses["missing"],
                "invalid": statuses["invalid"],
                "min": float(min(valid)) if valid else None, "max": float(max(valid)) if valid else None,
            }
        by_group[group] = {"n": len(ids), "ids": ids, "fields": summaries}
    qa = {"header_row": header, "columns": columns, "unit_legend": legend[legend_key],
          "groups": by_group, "cells": cell_qa}
    if unmatched_rows:
        qa["unmatched_rows"] = unmatched_rows
    return people, qa


def read_workbook(data, record):
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    issues, qa = [], {}
    record.update(structural_issues=issues, source_qa=qa)
    with closing(load_workbook(BytesIO(data), read_only=True, data_only=True)) as book:
        torque, qa["All subjects"] = read_sheet(
            book["All subjects"], 7, "ID", TORQUE, "SPT", "Static peak torque (Nm)", issues)
        biopsy, qa["Biopsy subjects"] = read_sheet(
            book["Biopsy subjects"], 9, "SubjectID", AREA, "CSA", "cross-sectional area (µm²)", issues)
    # A–AN on the full sheet (Leuven 106 workbook convention); A–I in registered biopsy arms.
    if set(torque) != {get_column_letter(i) for i in range(1, 41)}:
        issues.append("All subjects: roster differs from A–AN")
    if Counter(v["group"] for v in torque.values()) != {"EXE": 30, "CTR": 10}:
        issues.append("All subjects: expected 30 exercise and 10 control records")
    for group, ids in BIOPSY.items():
        if {p for p in biopsy if biopsy[p]["group"] == group} != set(ids):
            issues.append(f"Biopsy subjects: {group} roster differs from {ids}")
    for p, b in biopsy.items():
        if p not in torque or torque[p]["group"] != b["group"]:
            issues.append(f"Unmatched ID or conflicting GROUP for biopsy subject {p}")
    if issues:
        raise ValueError("Structural validity failure: " + " | ".join(issues))
    return torque, biopsy


def both(first, second):
    """Conjunction for independent unknown inputs: False dominates, then unknown."""
    if first is False or second is False:
        return False
    return None if first is None or second is None else True


def strength(t, d, r, margin):
    if t is None:
        # A single positive cutoff must lie in (D, R]; equality leaves no possible T.
        impossible = d is not None and r is not None and r <= d
        return None, False if impossible else None
    cutoff = t * (1 - margin)
    deficit = None if d is None else d < cutoff
    reached = None if r is None else r >= cutoff
    return deficit, both(deficit, reached)


def tally(calls):
    calls = list(calls)
    yes, unknown = calls.count(True), calls.count(None)
    return {"n": len(calls), "definite_yes": yes, "definite_no": calls.count(False),
            "classified": len(calls) - unknown, "unknown": unknown, "lower": yes, "upper": yes + unknown}


def changes(before, after):
    if before is None or after is None:
        return {"absolute": None, "relative_fraction": None}
    difference = after - before
    return {"absolute": float(difference), "relative_fraction": float(difference / before)}


def person_record(torque, biopsy):
    t, d, r = (torque[f] for f in TORQUE)
    fields = {f: torque[f] for f in TORQUE}
    delta = {"torque_D_minus_T": changes(t, d), "torque_R_minus_D": changes(d, r)}
    rows = {"All subjects": torque["row"]}
    if biopsy is not None:
        a, b = (biopsy[f] for f in AREA)
        fields.update({f: biopsy[f] for f in AREA})
        delta["area_R_minus_D"] = changes(a, b)
        rows["Biopsy subjects"] = biopsy["row"]
    calls = {}
    for pct in MARGINS:
        margin = Fraction(pct, 100)
        deficit, recovered = strength(t, d, r, margin)
        call = {"deficit": deficit, "recovery": recovered}
        if biopsy is not None:
            grew = None if a is None or b is None else b >= a * (1 + margin)
            call.update(area_growth=grew, event=both(recovered, None if grew is None else not grew))
        calls[str(pct)] = call
    return {"group": torque["group"], "biopsied": biopsy is not None, "rows": rows,
            "values": {f: None if x is None else float(x) for f, x in fields.items()},
            "changes": delta, "reached_actual_T": None if r is None or t is None else r >= t,
            "torque_complete": None not in (t, d, r),
            "five_fields_complete": biopsy is not None and None not in fields.values(),
            "by_margin_pct": calls}


def cp_envelope(lower, upper, n):
    from scipy.stats import beta

    tail = (1 - CONFIDENCE) / 2
    # Exact equal-tailed Clopper–Pearson endpoints are monotone in the event count.
    return [0.0 if lower == 0 else float(beta.ppf(tail, lower, n - lower + 1)),
            1.0 if upper == n else float(beta.ppf(1 - tail, upper + 1, n - upper))]


def score(torque, biopsy, record):
    people = {p: person_record(torque[p], biopsy.get(p)) for p in sorted(torque)}
    record["people"] = people
    record["units"] = {"SPT": "N·m", "CSA_T2": "µm²", "T_D_R_weeks": [12, 24, 36],
                       "relative_fraction": "(after - before) / before",
                       "source_precision": "Exact numeric tokens in source_qa; rational comparisons before display."}
    by_margin = {}
    for pct in MARGINS:
        calls = {p: person["by_margin_pct"][str(pct)] for p, person in people.items()}
        full = {}
        for group in GROUPS:
            ids = [p for p in people if people[p]["group"] == group]
            full[group] = {key: tally(calls[p][key] for p in ids) for key in ("deficit", "recovery")}
            full[group]["observed_TD_pairs"] = sum(None not in (torque[p]["SPT_T"], torque[p]["SPT_D"])
                                                    for p in ids)
            full[group]["observed_TDR_triples"] = sum(people[p]["torque_complete"] for p in ids)
            full[group]["recovery_among_definite_deficits"] = tally(
                calls[p]["recovery"] for p in ids if calls[p]["deficit"] is True)

        ids = BIOPSY["EXE"]
        biopsy_counts = {key: tally(calls[p][key] for p in ids) for key in ("deficit", "recovery", "event")}
        by_margin[str(pct)] = {"exercise_biopsy": biopsy_counts, "full_workbook_torque": full}
    record["by_margin_pct"] = by_margin

    key = str(PRIMARY)
    counts = by_margin[key]["exercise_biopsy"]
    calls = {p: people[p]["by_margin_pct"][key] for p in BIOPSY["EXE"]}
    recoverers = [p for p, call in calls.items() if call["recovery"] is True]
    events = [p for p, call in calls.items() if call["event"] is True]
    nonincreasing = [p for p in events if biopsy[p]["CSA_T2_R"] <= biopsy[p]["CSA_T2_D"]]
    complete = [p for p in calls if people[p]["five_fields_complete"]]
    torque_complete = [p for p in calls if people[p]["torque_complete"]]
    lower, upper = counts["event"]["lower"], counts["event"]["upper"]
    n = len(calls)
    envelope = cp_envelope(lower, upper, n)
    record.update(
        decision="POSITIVE" if lower else "NEGATIVE" if upper == 0 else "UNINTERPRETABLE",
        exercise_biopsy_n=n, primary_event_lower=lower, primary_event_upper=upper,
        primary_recovery_lower=counts["recovery"]["lower"], primary_recovery_upper=counts["recovery"]["upper"],
        primary_event_fraction_lower=lower / n, primary_event_fraction_upper=upper / n,
        reference_ci95_lower=envelope[0], reference_ci95_upper=envelope[1],
    )
    area_calls = tally(calls[p]["area_growth"] for p in recoverers)
    record["primary_details"] = {
        "definite_event_ids": events, "possible_event_ids_including_definite": [
            p for p, call in calls.items() if call["event"] is not False],
        "definite_recovery_ids": recoverers,
        "event_area_declined_or_unchanged": {"n": len(nonincreasing), "ids": nonincreasing},
        "event_area_increased_below_threshold": {"n": len(events) - len(nonincreasing),
                                                 "ids": [p for p in events if p not in nonincreasing]},
        "reached_actual_T_among_definite_recoverers": tally(people[p]["reached_actual_T"] for p in recoverers),
        "area_growth_among_definite_recoverers": area_calls,
        "conditional_concordance": ("Unassessable: no definite recoverer." if not recoverers
                                    else "Unassessable: all definite recoverers lack a valid area pair."
                                    if not area_calls["classified"] else
                                    "Descriptive among definite recoverers with a valid area pair."),
        "complete_five_field_ids": complete, "complete_torque_ids": torque_complete,
        "complete_case_deficits": tally(calls[p]["deficit"] for p in complete),
        "all_complete_men_fail_deficit": all(calls[p]["deficit"] is False for p in complete) if complete else None,
        "all_torque_complete_men_fail_deficit": (all(calls[p]["deficit"] is False for p in torque_complete)
                                                 if torque_complete else None),
        "reference_interval": "Two-sided 95% Clopper–Pearson envelope conditional on independent binomial sampling. "
                              "Volunteer selection prevents population prevalence inference.",
        "scope": "Finite exercise biopsy roster. Controls are descriptive. Individual physiological uncertainty "
                 "and representativeness are unmeasured. No stochastic runs or secondary tests.",
    }


def main():
    smoke = os.environ.get("MARVIN_175_MISSING_INPUT_SMOKE") == "1"
    start = time.monotonic()
    storage, out, job = attempt_paths()
    provenance = {
        "registration_commit": REG, "registration_sha256": {}, "job_id": job["id"],
        "dispatch_command": ["python3", "tools/dispatch.py", *job["argv"]],
        "command": [sys.executable, *sys.argv], "provider": "local", "attempt": os.environ["CLAUDE_PROJECT_DIR"],
        "native_output": str(out / "results.json"), "checkpoint": str(out / EXP / "checkpoint.json"),
        "submitted_at_epoch": job["submitted_at"], "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "packages": {},
        "stochastic": False, "seeds": [], "gpu": "unused", "cuda": "unused",
        "smoke_missing_input": smoke,
    }
    record = {"status": "running", "hypothesis": "H175A", "decision": None}
    for key in ("exercise_biopsy_n", "primary_event_lower", "primary_event_upper",
                "primary_recovery_lower", "primary_recovery_upper", "primary_event_fraction_lower",
                "primary_event_fraction_upper", "reference_ci95_lower", "reference_ci95_upper"):
        record[key] = None
    record.update(provenance=provenance, error=None)
    save(out, record)
    try:
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = min(n for n in (soft, hard, 70_000_000_000) if n != resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
        provenance.update(cpu_affinity=[cpu], address_space_limit_bytes=cap,
                          scorer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        for name in ("openpyxl", "numpy", "scipy"):
            provenance["packages"][name] = metadata.version(name)
        data = frozen_bytes(storage, provenance, smoke)
        torque, biopsy = read_workbook(data, record)
        score(torque, biopsy, record)
        record["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        record.update(status="failed", decision=None,
                      error={"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
    provenance.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - start)
    save(out, record)
    if record["error"]:
        print(record["error"]["traceback"], file=sys.stderr, flush=True)
        return 1
    print(json.dumps({k: v for k, v in record.items() if type(v) in (int, float)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
