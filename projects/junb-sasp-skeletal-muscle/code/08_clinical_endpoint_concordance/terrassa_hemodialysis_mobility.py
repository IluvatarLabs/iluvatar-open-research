"""H181A, Terrassa v1. Registration: brief.md and design.yaml."""

import hashlib
import json
import math
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from pathlib import Path

import openpyxl
from openpyxl.utils import column_index_from_string


EXP = "exp_181_terrassa"
BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
SOURCE = BATCH / "storage/terrassa.xlsx"
SOURCE_SHA = "5e28939db330126a9293a4b75efb1b13353fd4c21128f7975d68b6ce267aa64c"
OLDER = 65
STEP = Decimal("0.01")
CUTOFF = Decimal("2.90")
TUG, KES, THICKNESS = "tug_s", "kes_kg", "thickness_mm"
FIELDS = {TUG: ("AE", "CC"), KES: ("AI", "CG"), THICKNESS: ("AX", "CV")}
TRIALS = (("AF", "AG", "AH"), ("CD", "CE", "CF"))
VISITS = ("initial", "final")
ARMS = {2: "CPE", 1: "NIVR"}
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)")


class StructureError(ValueError):
    """Messages describe schema checks and never contain participant values."""


def output_directory():
    mounts = subprocess.check_output(
        ["findmnt", "-rn", "-t", "cifs", "-M", str(NAS), "-o", "TARGET"], text=True
    ).splitlines()
    if str(NAS) not in mounts:
        raise RuntimeError("Required NAS CIFS mount unavailable")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve(strict=True)
    out = Path(os.environ["TERRASSA_OUTPUT"]).resolve()
    if (out != attempt / "experiments/batch_181" or not out.is_relative_to(NAS)
            or not SOURCE.parent.resolve(strict=True).is_relative_to(NAS)):
        raise ValueError("Expected fixed NAS source and attempt output directory")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Attempt output directory must be empty")
    return out


def save(out, record):
    # Only aggregate dictionaries reach this boundary. Decimals stay exact until JSON.
    tmp = out / "results.tmp"
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump({EXP: record}, handle, indent=2, allow_nan=False, default=json_decimal)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, out / "results.json")


def json_decimal(value):
    if isinstance(value, Decimal):
        return float(value)
    raise TypeError("Unexpected nonnumeric aggregate")


def col(row, name):
    return row[column_index_from_string(name) - 1]


@dataclass(frozen=True)
class Reading:
    value: Decimal | None
    reason: str | None = None
    numeric_text: bool = False


def reading(raw, endpoint):
    text = isinstance(raw, str)
    if text:
        raw = raw.strip()
        if not raw:
            return Reading(None, "blank")
        if raw.upper() == "NR":
            return Reading(None, "NR")
        if raw in {"-", "–", "—", "−"}:
            return Reading(None, "dash")
        if not NUMBER.fullmatch(raw):
            return Reading(None, "unexpected_token")
        raw = raw.replace(",", ".")
    elif raw is None:
        return Reading(None, "blank")
    elif type(raw) not in (float, int):
        return Reading(None, "unexpected_type")
    value = Decimal(str(raw))
    if not value.is_finite():
        return Reading(None, "nonfinite", text)
    if value < 0 or (endpoint != KES and value == 0):
        return Reading(None, "outside_domain", text)
    return Reading(value, numeric_text=text)


def rounded(value):
    return value.quantize(STEP, rounding=ROUND_HALF_UP) if value is not None else None


def change(endpoint, pair):
    initial, final = pair
    if None in pair:
        return None
    return initial - final if endpoint == TUG else final - initial


@dataclass
class Person:
    age: float
    arm: str
    withdrawn: bool
    row: tuple
    readings: dict
    pairs: dict
    changes: tuple


def read_roster(data):
    # Bound both dimensions to exclude the auxiliary statistics and trailing rows.
    wb = openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=False)
    try:
        if wb.sheetnames != ["Data"] or wb["Data"].sheet_state != "visible":
            raise StructureError("Expected the single visible Data worksheet")
        rows = list(wb["Data"].iter_rows(max_row=33, max_col=column_index_from_string("DL"),
                                        values_only=True))
    finally:
        wb.close()
    # Coordinates and labels from source.md; especially distinguish KES from handgrip.
    headers = {
        1: {"C": "Edad (años)", "G": "Grupo", "R": "Initial measurement",
            "BP": "Final measurement"},
        3: {"AE": "TUG (Segundos)", "CC": "TUG (Segundos)", "AF": "Fuerza muscular",
            "CD": "Fuerza muscular", "AW": "Ecografía muscular", "CU": "Ecografía muscular"},
        4: {"AF": "KES (Kg)", "CD": "Fuerza de extensión máxima del cuádriceps (Kg)",
            "AI": "Promedio", "CG": "Promedio", "AX": "Grosor (mm)", "CV": "Grosor (mm)"},
        5: {"A": "CPE"}, 16: {"A": "Out of study"}, 22: {"A": "NIVR"},
    }
    for line, labels in headers.items():
        for column, label in labels.items():
            if str(col(rows[line - 1], column)).strip() != label:
                raise StructureError(f"Header mismatch at {column}{line}")

    keys = set()
    people = []
    for line in (*range(6, 16), *range(17, 20), *range(23, 34)):
        row = rows[line - 1]
        key, age, code = (col(row, c) for c in ("A", "C", "G"))
        if type(key) not in (int, float) or not math.isfinite(key) or key in keys:
            raise StructureError("Invalid or duplicate participant key")
        keys.add(key)
        if type(age) not in (int, float) or not math.isfinite(age) or age <= 0:
            raise StructureError("Invalid roster age")
        if type(code) not in (int, float) or code not in ARMS:
            raise StructureError("Invalid regimen")
        arm = ARMS[code]
        withdrawn = 17 <= line <= 19
        if (line <= 15 and arm != "CPE") or (line >= 23 and arm != "NIVR"):
            raise StructureError("Regimen disagrees with named block")
        has_final = any(v is not None for v in row[column_index_from_string("BP") - 1:])
        if has_final == withdrawn:
            raise StructureError("Final visit coverage disagrees with source roster")
        observations = {e: tuple(reading(col(row, c), e) for c in columns)
                        for e, columns in FIELDS.items()}
        pairs = {e: tuple(rounded(v.value) for v in obs) for e, obs in observations.items()}
        people.append(Person(age, arm, withdrawn, row, observations, pairs,
                             tuple(change(e, pairs[e]) for e in FIELDS)))
    for arm in ARMS.values():
        members = [p for p in people if p.arm == arm]
        if len(members) != 12 or sum(p.age >= OLDER for p in members) != 9:
            raise StructureError("Enrollment or age coverage disagrees with registration")
        if sum(p.age >= OLDER and p.withdrawn for p in members) != int(arm == "CPE"):
            raise StructureError("Older withdrawal coverage disagrees with registration")
    return people


def strata(people, summarize):
    result = {}
    for arm in (*ARMS.values(), "pooled"):
        members = [p for p in people if arm == "pooled" or p.arm == arm]
        result[arm] = {"all": summarize(members),
                       "older": summarize([p for p in members if p.age >= OLDER]),
                       "younger": summarize([p for p in members if p.age < OLDER])}
    return result


def event(triad):
    tug, kes, thickness = triad
    return tug >= CUTOFF and (kes < 0 or thickness < 0)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def wilson(k, n):
    if not n:
        return None
    # Two-sided, uncorrected 95% Wilson score interval as specified in the brief.
    z = statistics.NormalDist().inv_cdf(0.975)
    p = k / n
    center = k + z*z/2
    radius = z * math.sqrt(n*p*(1-p) + z*z/4)
    return [0.0 if k == 0 else (center - radius) / (n + z*z),
            1.0 if k == n else (center + radius) / (n + z*z)]


def joint(group):
    complete = [p.changes for p in group if None not in p.changes]
    crossers = [t for t in complete if t[0] >= CUTOFF]
    declines = Counter((k < 0, h < 0) for _, k, h in crossers)
    kes_only, thickness_only, both = (declines[key] for key in
                                      ((True, False), (False, True), (True, True)))
    k = kes_only + thickness_only + both
    n = len(complete)
    bounds = [k, k + len(group) - n]
    # Mutually exclusive reasons let the reader account for every enrolled noncase.
    noncase = {"incomplete_triad": len(group) - n, "below_tug_reference": n - len(crossers),
               "crossed_without_muscle_decline": declines[False, False]}
    return {"enrolled": len(group), "complete": n, "crossers": len(crossers), "cases": k,
            "kes_only": kes_only, "thickness_only": thickness_only, "both_declined": both,
            "noncase_or_unassessed": noncase, "bounds": bounds, "complete_case_fraction": ratio(k, n),
            "fraction_among_crossers": ratio(k, len(crossers)),
            "enrollment_fraction_bounds": [ratio(v, len(group)) for v in bounds],
            "wilson_95_complete": wilson(k, n), "withdrawn": sum(p.withdrawn for p in group),
            "age_range_years": extent([p.age for p in group])}


def extent(values):
    return [min(values), max(values)] if values else None


def compact_primary(older):
    """Common verifier interface. Verdict refers only to the measured older set."""
    result = {k: older[k] for k in ("crossers", "cases", "kes_only", "thickness_only",
                                     "both_declined", "bounds")}
    result.update(enrolled_older=older["enrolled"], complete_older=older["complete"])
    if not older["complete"]:
        result["verdict"] = "UNASSESSABLE"
    else:
        result["verdict"] = "SUPPORTED" if older["cases"] else "REFUTED"
    return result


def distribution(values):
    if not values:
        return None
    # Inclusive, linearly interpolated quartiles (type 7). Tukey 1.5-IQR flags
    # describe extremes only; every valid value stays in every registered calculation.
    if len(values) == 1:
        q1 = median = q3 = values[0]
    else:
        q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    fence = Decimal("1.5") * (q3 - q1)
    return {"quartiles": [q1, median, q3], "range": extent(values),
            "below_lower_fence": sum(v < q1 - fence for v in values),
            "above_upper_fence": sum(v > q3 + fence for v in values)}


def field_counts(observations):
    return {"available": sum(v.value is not None for v in observations),
            "numeric_text_parsed": sum(v.numeric_text for v in observations),
            "missing_by_reason": dict(Counter(v.reason for v in observations if v.reason))}


def endpoint_summary(group, endpoint):
    paired = [p.pairs[endpoint] for p in group if None not in p.pairs[endpoint]]
    differences = [change(endpoint, pair) for pair in paired]
    result = {"enrolled": len(group), "withdrawn": sum(p.withdrawn for p in group),
              "paired_n": len(paired), "change": distribution(differences),
              "mean_change": statistics.mean(differences) if differences else None,
              "positive_change": sum(d > 0 for d in differences),
              "tied": differences.count(0), "negative_change": sum(d < 0 for d in differences)}
    for i, visit in enumerate(VISITS):
        obs = [p.readings[endpoint][i] for p in group]
        counts = field_counts(obs)
        counts["missing"] = len(group) - counts["available"]
        counts["missing_in_withdrawn"] = sum(p.withdrawn and p.readings[endpoint][i].value is None
                                             for p in group)
        if endpoint == KES:
            counts["zero_kes"] = sum(v.value == 0 for v in obs)
        result[visit] = {**counts, "paired_distribution": distribution([pair[i] for pair in paired])}
    return result


def direction_table(group):
    tug_dirs = ("slower", "tied", "faster")
    muscle_dirs = ("decreased", "tied", "increased")
    table = {t: {k: dict.fromkeys(muscle_dirs, 0) for k in muscle_dirs} for t in tug_dirs}
    for p in group:
        if None not in p.changes:
            t, k, h = (1 + int(v > 0) - int(v < 0) for v in p.changes)
            table[tug_dirs[t]][muscle_dirs[k]][muscle_dirs[h]] += 1
    return table


def case_ranges(group):
    cases = [p.changes for p in group if None not in p.changes and event(p.changes)]
    # A singleton three-endpoint range would expose an individual outcome vector.
    return {"cases": len(cases), "change_ranges": {
        e: extent([t[i] for t in cases]) for i, e in enumerate(FIELDS)
    } if len(cases) >= 2 else None}


def sensitivity(group):
    differences = [[], []]
    trial_obs = [[], []]
    states = Counter()
    for p in group:
        means = []
        for i, columns in enumerate(TRIALS):
            trials = [reading(col(p.row, c), KES) for c in columns]
            trial_obs[i].extend(trials)
            usable = [v.value for v in trials if v.value is not None]
            recomputed = rounded(statistics.mean(usable)) if len(usable) >= 2 else None
            means.append(recomputed)
            recorded = p.pairs[KES][i]
            if recorded is not None and recomputed is not None:
                differences[i].append(abs(recorded - recomputed))
        alternate = (p.changes[0], change(KES, means), p.changes[2])
        orig, alt = None not in p.changes, None not in alternate
        states["recorded_complete"] += orig
        states["recomputed_complete"] += alt
        old_case, new_case = orig and event(p.changes), alt and event(alternate)
        states["recorded_cases"] += old_case
        states["recomputed_cases"] += new_case
        states["lost_eligibility"] += orig and not alt
        states["gained_eligibility"] += alt and not orig
        states["neither_eligible"] += not orig and not alt
        if orig and alt:
            states["common_complete"] += 1
            states["common_recorded_cases"] += old_case
            states["common_recomputed_cases"] += new_case
            states["common_lost_case"] += old_case and not new_case
            states["common_gained_case"] += new_case and not old_case
    # Explicit zeroes distinguish a measured empty cell from a failed calculation.
    counts = {k: states[k] for k in (
        "recorded_complete", "recomputed_complete", "recorded_cases", "recomputed_cases",
        "lost_eligibility", "gained_eligibility", "neither_eligible", "common_complete",
        "common_recorded_cases", "common_recomputed_cases", "common_lost_case", "common_gained_case")}
    for i, visit in enumerate(VISITS):
        counts[visit] = {"comparable_averages": len(differences[i]),
                         "differ_over_0.01_kg": sum(d > STEP for d in differences[i]),
                         "largest_absolute_difference_kg": max(differences[i], default=None),
                         "trial_fields": field_counts(trial_obs[i]),
                         "zero_trials": sum(v.value == 0 for v in trial_obs[i])}
    return counts


def published_comparisons(people):
    # Public v1 Description, Results. All four source contrasts are final minus initial.
    doi = "https://data.mendeley.com/datasets/zwrp3hvb5n/1"
    benchmarks = {"CPE": {TUG: "-6.092", KES: "3.98", THICKNESS: "3.46"},
                  "NIVR": {THICKNESS: "3.58"}}
    result = {}
    for arm, references in benchmarks.items():
        result[arm] = {}
        for e, reference in references.items():
            pairs = [p.pairs[e] for p in people if p.arm == arm and None not in p.pairs[e]]
            observed = statistics.mean([b - a for a, b in pairs]) if pairs else None
            public = Decimal(reference)
            result[arm][e] = {"paired_n": len(pairs), "published_mean": public,
                              "observed_mean": observed,
                              "observed_minus_published": observed - public if pairs else None}
    return {"source": doi, "sign": "final minus initial", "arms": result}


def main():
    out = output_directory()
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    smoke = os.environ.get("TERRASSA_SMOKE", "0")
    if smoke not in ("0", "1"):
        raise ValueError("TERRASSA_SMOKE must be 0 or 1")
    source = out / "missing-input.xlsx" if smoke == "1" else SOURCE
    record = {"status": "running", "hypothesis": "H181A", "registration": "0d64728",
              "source_path": str(source), "expected_source_sha256": SOURCE_SHA, "source_sha256": None,
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": {"python": platform.python_version(), "openpyxl": openpyxl.__version__,
                              "platform": platform.platform(), "cpu_affinity": [cpu], "gpu": None,
                              "cuda": None, "seed": None, "command": shlex.join(sys.orig_argv)},
              "mode": "smoke" if smoke == "1" else "production"}
    try:
        if not source.resolve().is_relative_to(NAS):
            raise StructureError("Input must resolve to NAS")
        if smoke == "1" and os.path.lexists(source):
            raise StructureError("Missing-input fixture already exists")
        data = source.read_bytes()
        record["source_sha256"] = hashlib.sha256(data).hexdigest()
        if smoke == "1" or record["source_sha256"] != SOURCE_SHA:
            raise StructureError("Pinned workbook digest mismatch")
        people = read_roster(data)
        joint_tables = strata(people, joint)
        record["primary"] = compact_primary(joint_tables["pooled"]["older"])
        record["joint_by_stratum"] = joint_tables
    except Exception as exc:
        # Never serialize an exception containing the value of an input cell.
        record.update(status="failed", error=type(exc).__name__)
        if isinstance(exc, StructureError):
            record["detail"] = str(exc)
        save(out, record)
        return 1

    record["status"] = "primary_complete"
    secondary = record["secondary"] = {}
    save(out, record)
    analyses = {e: (lambda e=e: strata(people, lambda g: endpoint_summary(g, e))) for e in FIELDS}
    analyses.update(direction_tug_kes_thickness=lambda: strata(people, direction_table),
                    case_change_ranges=lambda: strata(people, case_ranges),
                    kes_trial_sensitivity=lambda: strata(people, sensitivity),
                    published_means=lambda: published_comparisons(people))
    for name, compute in analyses.items():
        try:
            secondary[name] = {"status": "completed", "result": compute()}
        except Exception as exc:
            secondary[name] = {"status": "failed", "error": type(exc).__name__}
        save(out, record)
    failed = any(a["status"] == "failed" for a in secondary.values())
    record["status"] = "partial_failure" if failed else "completed"
    save(out, record)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
