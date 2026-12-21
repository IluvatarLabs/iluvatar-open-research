"""Finite-roster Mainz comparison. All definitions and cutoffs are in brief.md."""

import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO
from itertools import combinations
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import openpyxl


EXP = "exp_182_mainz"
NAS = Path("<DATA_ROOT>")
BATCH = Path(__file__).resolve().parent
STORAGE = BATCH / "storage"
SOURCE = STORAGE / "sources/lollert_s2.xlsx"
SHA = "21ecae8c3ad1d21b46e87b60bcd21dc1d552bbedec277795ecc107255ca7ce52"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
INVALID = object()
ADULT = 18
N_ADULTS = 8
N_PEOPLE = 13
ENDPOINTS = ("6MWT", "FF_ps", "FF_para", "MRC_ps")
FIELDS = ("age", "FU1_time", "FU2_time", *(
    f"{visit}_{endpoint}" for visit in ("B", "FU1", "FU2") for endpoint in ENDPOINTS
))
CELLS = ("TP", "FP", "TN", "FN")


class AuditError(ValueError):
    """Safe to report: messages name only fields or schema constraints."""


def output_directory():
    mounts = subprocess.check_output(
        ["findmnt", "-rn", "-t", "cifs", "-M", str(NAS), "-o", "TARGET"], text=True
    ).splitlines()
    if str(NAS) not in mounts or not STORAGE.resolve(strict=True).is_relative_to(NAS):
        raise AuditError("Input storage requires the mounted NAS")
    out = Path(os.environ["MAINZ_OUTPUT"]).resolve()
    if not out.is_relative_to(NAS) or out == NAS:
        raise AuditError("MAINZ_OUTPUT must be a fresh directory on the NAS")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("MAINZ_OUTPUT must be empty")
    return out


def save(out, record):
    # All calculations use Decimal. Only the final presentation uses JSON numbers.
    def as_number(value):
        if isinstance(value, Decimal):
            return float(value)
        raise TypeError("Unexpected aggregate type")

    tmp = out / "results.tmp"
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump({EXP: record}, handle, default=as_number, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(out / "results.json")


def read_roster(data):
    # openpyxl resolves workbook relationships and headers. Numeric literals in sheet
    # XML preserve the exact recorded decimals, including values rounded by float().
    book = openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=False)
    try:
        if "Tabelle1" not in book.sheetnames:
            raise AuditError("Required worksheet missing")
        sheet = book["Tabelle1"]
        with ZipFile(BytesIO(data)) as archive:
            root = ET.fromstring(archive.read(sheet._worksheet_path))
        literals = {c.attrib["r"]: c.findtext(NS + "v") for c in root.iter(NS + "c")
                    if c.get("t", "n") == "n" and c.find(NS + "v") is not None}
        sheet_rows = iter(sheet.rows)
        headers = [c.value for c in next(sheet_rows)]
        if "ID" not in headers or None in headers or len(headers) != len(set(headers)):
            raise AuditError("Missing ID or ambiguous worksheet headers")
        indexes = {name: headers.index(name) for name in FIELDS if name in headers}
        roster, seen = [], set()
        for row in sheet_rows:
            identifier = row[headers.index("ID")]
            if type(identifier.value) not in (int, float):
                # The same sheet carries a textual data dictionary after its roster.
                if any(row[i].value is not None for i in indexes.values()):
                    raise AuditError("Participant fields on a row without a numeric ID")
                continue
            key = Decimal(literals[identifier.coordinate])
            if key != key.to_integral_value() or key <= 0 or key in seen:
                raise AuditError("Invalid or duplicate numeric participant ID")
            seen.add(key)
            readings = {}
            for name, index in indexes.items():
                cell = row[index]
                if cell.value is None:
                    readings[name] = None
                elif cell.data_type == "n" and cell.coordinate in literals:
                    readings[name] = Decimal(literals[cell.coordinate])
                else:
                    readings[name] = INVALID
            roster.append(readings)
        if len(roster) != N_PEOPLE:
            raise AuditError("Numeric participant count differs from registration")
        return roster
    finally:
        book.close()


def valid(field, value):
    if not isinstance(value, Decimal) or not value.is_finite():
        return False
    if field == "age" or field.endswith("_time"):
        return value > 0
    if "_FF_" in field:
        return 0 <= value <= 1
    if "_MRC_" in field:
        return 0 <= value <= 5
    return value >= 0  # distance, in metres


def distribution(values):
    return {"min": min(values), "median": median(values), "max": max(values)} if values else None


def characterize(rows):
    result = {}
    for name in FIELDS:
        if name not in rows[0]:
            result[name] = {"status": "column_missing"}
            continue
        values = [row[name] for row in rows]
        observed = [v for v in values if v is not None]
        accepted = [v for v in observed if valid(name, v)]
        result[name] = {"n_observed": len(observed), "n_missing": values.count(None),
                        "n_invalid": len(observed) - len(accepted), "n_zero": observed.count(0),
                        "observed_valid_range": distribution(accepted)}
    return {"n_people": len(rows), "units": {"age": "years", "time": "months since baseline",
            "6MWT": "metres", "FF": "fraction [0,1]", "MRC": "grade [0,5]"}, "fields": result}


def validate(rows, fields):
    for field in fields:
        if any(field not in row for row in rows):
            raise AuditError(f"Required column missing: {field}")
        if any(row[field] is not None and not valid(field, row[field]) for row in rows):
            raise AuditError(f"Nonblank invalid value in {field}")


@dataclass(frozen=True)
class VisitPair:
    first: str = "B"
    second: str = "FU1"
    image: str = "FF_ps"
    clinical: str = "6MWT"

    @property
    def fields(self):
        endpoints = tuple(f"{visit}_{endpoint}" for visit in (self.first, self.second)
                          for endpoint in (self.image, self.clinical))
        times = tuple(f"{visit}_time" for visit in (self.first, self.second) if visit != "B")
        return endpoints + times


def difference(first, second):
    return None if first is None or second is None else second - first


@dataclass(frozen=True)
class Change:
    months: Decimal | None
    clinical: Decimal | None
    fat_pp: Decimal | None

    @property
    def complete(self):
        return self.months is not None and self.months > 0 and self.clinical is not None and self.fat_pp is not None

    @property
    def cell(self):
        if not self.complete:
            return None
        if self.fat_pp > 0:
            return "TP" if self.clinical < 0 else "FP"
        return "FN" if self.clinical < 0 else "TN"

    @property
    def contribution(self):
        if not self.complete:
            return None
        return int(self.cell == "TN") - int(self.cell == "FN")

    def possible_contributions(self):
        if self.complete:
            return [self.contribution]
        if self.months is None or self.months <= 0:
            return [-1, 1]
        # A known positive MRI call agrees with the reference regardless of the walk.
        calls = (False, True) if self.fat_pp is None else (self.fat_pp > 0,)
        declines = (False, True) if self.clinical is None else (self.clinical < 0,)
        return [int(call == decline) - int(decline) for call in calls for decline in declines]


def changes(rows, pair):
    validate(rows, pair.fields)
    observations = []
    for row in rows:
        start = 0 if pair.first == "B" else row[f"{pair.first}_time"]
        months = difference(start, row[f"{pair.second}_time"])
        clinical = difference(row[f"{pair.first}_{pair.clinical}"], row[f"{pair.second}_{pair.clinical}"])
        fat = difference(row[f"{pair.first}_{pair.image}"], row[f"{pair.second}_{pair.image}"])
        observations.append(Change(months, clinical, None if fat is None else 100 * fat))
    return observations


def percent(count, n):
    return 100 * Decimal(count) / n if n else None


def bounds(low, high, n):
    return {"net_correct_range": [low, high],
            "accuracy_difference_fraction_range": [Decimal(low) / n, Decimal(high) / n],
            "accuracy_difference_pp_range": [percent(low, n), percent(high, n)]}


def compare(rows, pair, *, primary=False):
    observations = changes(rows, pair)
    enrolled = len(rows)
    measured = [change for change in observations if change.complete]
    n = len(measured)
    missing = enrolled - n
    cells = {cell: [change for change in measured if change.cell == cell] for cell in CELLS}
    counts = {cell: len(group) for cell, group in cells.items()}
    imaging = counts["TP"] + counts["TN"]
    reference = counts["TP"] + counts["FN"]
    net = imaging - reference
    if net != counts["TN"] - counts["FN"]:
        raise AuditError("Paired correctness counts do not reconcile")
    possibilities = [item.possible_contributions() for item in observations]
    delete_one = [net - item.contribution for item in measured] if n >= 2 else []
    if n < 2:
        verdict = "UNINTERPRETABLE"
    elif primary:
        verdict = "SUPPORTS_H182A" if net > 0 else "REFUTES_H182A"
    else:
        verdict = "POSITIVE_NET" if net > 0 else "NONPOSITIVE_NET"
    clinical = [item.clinical for item in measured]
    fat_pp = [item.fat_pp for item in measured]
    return {
        "interval": [pair.first, pair.second], "imaging": pair.image, "clinical": pair.clinical,
        "n_enrolled": enrolled, "n_complete": n, "n_incomplete": missing,
        "missing_by_field": {field: sum(r[field] is None for r in rows) for field in pair.fields},
        "n_nonincreasing_intervals": sum(i.months is not None and i.months <= 0 for i in observations),
        "elapsed_months_complete": distribution([i.months for i in measured]),
        "cells": counts if n else dict.fromkeys(CELLS),
        "imaging_correct": imaging if n else None, "reference_correct": reference if n else None,
        "imaging_accuracy_pct": percent(imaging, n), "reference_accuracy_pct": percent(reference, n),
        "net_correct": net if n else None, "accuracy_difference_pp": percent(net, n),
        "verdict": verdict,
        "discrimination_evaluable": bool(0 < reference < n and 0 < counts["TP"] + counts["FP"] < n),
        "clinical_direction": ({"decline": sum(x < 0 for x in clinical), "stable": clinical.count(0),
                                "improvement": sum(x > 0 for x in clinical)} if n else None),
        "imaging_direction": ({"increase": sum(x > 0 for x in fat_pp), "stable": fat_pp.count(0),
                               "decrease": sum(x < 0 for x in fat_pp)} if n else None),
        "clinical_change_unit": "metres" if pair.clinical == "6MWT" else "ordinal grades",
        "cell_magnitudes": {cell: {"clinical_change": distribution([i.clinical for i in group]),
                                   "fat_change_pp": distribution([i.fat_pp for i in group])}
                            for cell, group in cells.items()},
        "leave_one_out": (bounds(min(delete_one), max(delete_one), n - 1) if delete_one else None),
        "full_enrollment_worst_case": bounds(net - missing, net + missing, enrolled),
        "full_enrollment_using_observed_pairs": bounds(
            sum(min(p) for p in possibilities), sum(max(p) for p in possibilities), enrolled),
    }


def age_membership(rows):
    contributions = [change.contribution for change in changes(rows, VisitPair())]
    low, high, memberships = N_ADULTS, -N_ADULTS, 0
    for group in combinations(contributions, N_ADULTS):
        memberships += 1
        low = min(low, sum(-1 if value is None else value for value in group))
        high = max(high, sum(1 if value is None else value for value in group))
    if low > 0:
        verdict = "POSITIVE_FOR_EVERY_MEMBERSHIP"
    elif high <= 0:
        verdict = "NONPOSITIVE_FOR_EVERY_MEMBERSHIP"
    else:
        verdict = "UNRESOLVED_ACROSS_MEMBERSHIPS_OR_MISSING_OUTCOMES"
    return {"memberships": memberships, "n_assumed_adult": N_ADULTS, "n_roster": len(rows),
            "n_incomplete_in_roster": contributions.count(None),
            "bound_type": "sharp" if None not in contributions else "worst_case_allowing_unknown_contributions",
            **bounds(low, high, N_ADULTS), "verdict": verdict}


def failure(exc):
    result = {"status": "failed", "error": type(exc).__name__}
    if isinstance(exc, AuditError):
        result["detail"] = str(exc)
    return result


def main():
    out = output_directory()
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    smoke = os.environ.get("MAINZ_SMOKE", "0")
    if smoke not in ("0", "1"):
        raise AuditError("MAINZ_SMOKE must be 0 or 1")
    source = out / "deliberately_missing.xlsx" if smoke == "1" else SOURCE
    record = {"status": "running", "hypothesis": "H182A", "registration": "dbbad34",
              "mode": "smoke" if smoke == "1" else "production", "expected_source_sha256": SHA,
              "source_sha256": None, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": {"python": platform.python_version(), "openpyxl": openpyxl.__version__,
                              "platform": platform.platform(), "gpu": None, "cuda": None, "seed": None,
                              "deterministic": True, "cpu_affinity": [cpu], "command": shlex.join(sys.orig_argv)}}
    try:
        if not source.resolve().is_relative_to(NAS):
            raise AuditError("Input must resolve to NAS")
        if smoke == "1" and os.path.lexists(source):
            raise AuditError("Missing-input fixture already exists")
        data = source.read_bytes()
        record["source_sha256"] = hashlib.sha256(data).hexdigest()
        if record["source_sha256"] != SHA or smoke == "1":
            raise AuditError("Workbook digest differs from registration")
        rows = read_roster(data)
        record["characterization"] = characterize(rows)
        validate(rows, ("age", *VisitPair().fields))
        if any(row["age"] is None for row in rows):
            raise AuditError("Baseline age missing")
        adults = [r for r in rows if r["age"] >= ADULT]
        if len(adults) != N_ADULTS:
            raise AuditError("S2 adult count differs from registration")
        record["characterization"].update(n_adult=len(adults), n_under_18=len(rows) - len(adults),
                                          n_at_least_65=sum(r["age"] >= 65 for r in rows))
        record["primary"] = compare(adults, VisitPair(), primary=True)
    except Exception as exc:
        record.update(failure(exc))
        save(out, record)
        print(f"Primary source audit failed: {record.get('detail', record['error'])}", file=sys.stderr)
        return 1

    record["status"] = "primary_complete"
    save(out, record)
    restricted = [r for r in adults if r["age"] not in (14, 18)]
    analyses = {
        "age_membership": lambda: age_membership(rows),
        "restricted_adults": lambda: compare(restricted, VisitPair()),
        "all_ages": lambda: compare(rows, VisitPair()),
        "adult_later_interval": lambda: compare(adults, VisitPair("FU1", "FU2")),
        "adult_paraspinal_walk": lambda: compare(adults, VisitPair(image="FF_para")),
        "adult_psoas_strength": lambda: compare(adults, VisitPair(clinical="MRC_ps")),
    }
    failed = []
    for name, analyze in analyses.items():
        try:
            record[name] = {"status": "completed", **analyze()}
        except Exception as exc:
            record[name] = failure(exc)
            failed.append(name)
            print(f"{name} failed: {record[name].get('detail', record[name]['error'])}", file=sys.stderr)
        save(out, record)
    record["status"] = "partial_failure" if failed else "completed"
    save(out, record)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
