"""Independent aggregate check, using the stored decimal values in Tabelle1.
"""

import hashlib
import json
import os
import subprocess
from collections import Counter
from decimal import Decimal, InvalidOperation
from io import BytesIO
from itertools import combinations
from math import comb
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile


NAS = Path("<DATA_ROOT>")
STORE = NAS / "project/runs/iteration_182"
SOURCE = STORE / "sources/lollert_s2.xlsx"
SHA256 = "21ecae8c3ad1d21b46e87b60bcd21dc1d552bbedec277795ecc107255ca7ce52"
INVALID = object()  # Distinct from a blank, so a bad secondary cell fails its own comparison.
# Row 1, S2. 6MWT = metres, FF = fraction, MRC = grade, time = months from B.
# ps denotes psoas, para paraspinal. No crosswalk to the separately labelled S1.
COLUMNS = {
    "A": "ID", "C": "age", "D": "B_6MWT", "I": "B_MRC_ps",
    "K": "B_FF_ps", "L": "B_FF_para", "O": "FU1_time", "P": "FU1_6MWT",
    "U": "FU1_MRC_ps", "W": "FU1_FF_ps", "X": "FU1_FF_para",
    "AA": "FU2_time", "AB": "FU2_6MWT", "AI": "FU2_FF_ps",
}


def fresh_output():
    attempt, output = (Path(os.environ[k]) for k in ("CLAUDE_PROJECT_DIR", "MAINZ_OUTPUT"))
    if not attempt.is_absolute() or not output.is_absolute():
        raise ValueError("Absolute NAS attempt and output paths required")
    attempt, output = attempt.resolve(strict=True), output.resolve(strict=True)
    if (attempt.parent != STORE or output != attempt / "experiments/batch_182"
            or SOURCE.resolve(strict=True) != SOURCE):
        raise ValueError("Expected the pinned source and a separate batch-182 NAS attempt")
    for path in (SOURCE, output):
        mount = subprocess.check_output(
            ["findmnt", "-nro", "TARGET,FSTYPE", "-t", "noautofs", "-T", path], text=True
        )
        if mount.split() != [str(NAS), "cifs"]:
            raise ValueError("Source and output must be on the mounted CIFS share")
    # Dispatch removes the previous results.json before launch. Its retained job
    # records distinguish a reused attempt from a genuinely empty first output.
    jobs = list((attempt / ".marvin/dispatch-jobs").glob("*.json"))
    if len(jobs) != 1 or any(output.iterdir()):
        raise ValueError("Expected one dispatch in a fresh attempt with an empty output")
    job = json.loads(jobs[0].read_bytes())
    if job["state"] != "running" or job["output_dir"] != str(output) or job["id"] != jobs[0].stem:
        raise ValueError("Dispatch record does not match the current attempt")
    return output / "results.json"


def cell_value(cell, strings):
    if cell is None:
        return None
    kind, value = cell.get("t", "n"), cell.findtext("{*}v")
    if kind == "s":
        return strings[int(value)]
    if kind == "inlineStr":
        return "".join(node.text or "" for node in cell.findall("{*}is//{*}t"))
    if kind == "n":
        if value:
            try:
                return Decimal(value)
            except InvalidOperation:
                return INVALID
        if cell.find("{*}f") is None:
            return None
    return INVALID


def roster():
    data = SOURCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("S2 differs from the preregistered SHA-256")
    with ZipFile(BytesIO(data)) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        sheet, = workbook.findall(".//{*}sheet[@name='Tabelle1']")
        rid = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        rel, = rels.findall(f"{{*}}Relationship[@Id='{rid}']")
        table = ET.fromstring(book.read("xl/" + rel.attrib["Target"]))
        strings = ["".join(t.text or "" for t in si.findall(".//{*}t"))
                   for si in ET.fromstring(book.read("xl/sharedStrings.xml"))]
    header, *rows = table.findall("{*}sheetData/{*}row")
    headings = {c.attrib["r"]: cell_value(c, strings) for c in header.findall("{*}c")}
    for col, name in COLUMNS.items():
        if headings.get(col + "1") != name or list(headings.values()).count(name) != 1:
            raise ValueError(f"Expected unique header {name} at {col}1")
    people = {}
    for row in rows:
        cells = {c.attrib["r"].removesuffix(row.attrib["r"]): c for c in row.findall("{*}c")}
        pid = cell_value(cells.get("A"), strings)
        if pid is INVALID:
            raise ValueError("Invalid XLSX cell in the ID column")
        if not isinstance(pid, Decimal):  # Only native numeric ID rows form the S2 roster.
            continue
        if not pid.is_finite() or pid <= 0 or pid != int(pid) or pid in people:
            raise ValueError("Invalid or duplicate numeric participant ID")
        fields = {name: cell_value(cells.get(col), strings)
                  for col, name in COLUMNS.items() if name != "ID"}
        age = fields["age"]
        if not isinstance(age, Decimal) or not age.is_finite() or age <= 0:
            raise ValueError("Missing or invalid S2 baseline age")
        people[pid] = fields
    if len(people) != 13:
        raise ValueError("Expected 13 distinct numeric participant IDs")
    return list(people.values())


def measurement(row, field):
    value = row[field]
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
        raise ValueError(f"Expected a finite nonnegative number in {field}")
    if ("_FF_" in field and value > 1) or ("_MRC_" in field and value > 5):
        raise ValueError(f"Out-of-scale measurement in {field}")
    if field.endswith("_time") and value == 0:
        raise ValueError(f"Expected a positive follow-up month in {field}")
    return value


def comparison(people, start="B", end="FU1", clinical="6MWT", mri="FF_ps"):
    # Baseline time is month zero by definition. Later pairs need both stored months.
    endpoints = [f"{visit}_{name}" for name in (clinical, mri) for visit in (start, end)]
    times = [f"{visit}_time" for visit in (start, end) if visit != "B"]
    missing = Counter()
    cells = Counter()
    gains = []
    for row in people:
        values = {k: measurement(row, k) for k in endpoints + times}
        if len(times) == 2 and all(values[t] is not None for t in times):
            if values[times[1]] <= values[times[0]]:
                raise ValueError("FU2 month must exceed FU1 month for the later interval")
        absent = [k for k, v in values.items() if v is None]
        if absent:
            missing.update(absent)
            gains.append(None)
            continue
        first, last, fat_first, fat_last = (values[k] for k in endpoints)
        decline, call = last < first, fat_last > fat_first
        cells[decline, call] += 1
        gains.append(int(decline == call) - int(decline))  # Reference always calls decline.
    n = sum(cells.values())
    tp, fn, fp, tn = (cells[key] for key in ((True, True), (True, False),
                                              (False, True), (False, False)))
    gain = (tp + tn) - (tp + fn)
    unknown = len(people) - n
    return {
        "n_roster": len(people), "n_complete": n, "n_missing": unknown,
        "missing_by_field": {k: missing[k] for k in endpoints + times},
        "confusion": dict(tp=tp, fn=fn, fp=fp, tn=tn) if n else None,
        "accuracy_mri": (tp + tn) / n if n else None,
        "accuracy_always_decline": (tp + fn) / n if n else None,
        "gain_people": gain if n else None, "gain_pp": 100 * gain / n if n else None,
        "full_roster_gain_people_bounds": [gain - unknown, gain + unknown],
        "full_roster_gain_pp_bounds": [100 * g / len(people) for g in (gain - unknown, gain + unknown)],
    }, gains


def membership_bounds(gains):
    # Each unmeasured person may contribute -1 or +1 at the two respective extremes.
    bounds = [(sum(-1 if g is None else g for g in subset),
               sum(1 if g is None else g for g in subset)) for subset in combinations(gains, 8)]
    if len(bounds) != comb(13, 8):
        raise ValueError("Incomplete enumeration of eight-person memberships")
    low, high = min(lo for lo, hi in bounds), max(hi for lo, hi in bounds)
    return {"n_subsets": len(bounds), "n_per_subset": 8, "n_missing_in_13": gains.count(None),
            "bounds_type": "worst_case_with_unknown_contributions" if None in gains else "sharp",
            "gain_people_bounds": [low, high], "gain_pp_bounds": [100 * low / 8, 100 * high / 8]}


def main():
    output = fresh_output()
    people = roster()
    adults = [p for p in people if p["age"] >= 18]
    restricted = [p for p in adults if p["age"] not in (14, 18)]
    if (len(adults), len(restricted)) != (8, 7):
        raise ValueError("Expected eight S2 adults and seven after excluding ages 14 and 18")
    result = {"preregistration": "dbbad34", "source_sha256": SHA256}
    errors = {}
    for name, group, options in [
        ("primary", adults, {}), ("all_ages", people, {}), ("restricted_adults", restricted, {}),
        ("adult_later_interval", adults, {"start": "FU1", "end": "FU2"}),
        ("adult_paraspinal", adults, {"mri": "FF_para"}),
        ("adult_local_strength", adults, {"clinical": "MRC_ps"}),
    ]:
        try:
            result[name], gains = comparison(group, **options)
            if name == "all_ages":
                result["membership_8_of_13"] = membership_bounds(gains)
        except ValueError as exc:
            errors[name] = str(exc)
    if errors:
        result["errors"] = errors
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"exp_182_verify": result}, stream, allow_nan=False, indent=2)
        stream.write("\n")
    if errors:
        raise SystemExit("Invalid comparison(s): " + ", ".join(errors))


if __name__ == "__main__":
    main()
