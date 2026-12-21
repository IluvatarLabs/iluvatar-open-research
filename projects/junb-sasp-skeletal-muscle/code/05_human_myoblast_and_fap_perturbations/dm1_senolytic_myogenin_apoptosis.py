"""Conte et al. source-data analysis. All ranges and decisions follow."""

import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from contextlib import closing
from io import BytesIO
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

import openpyxl
import scipy
from scipy.stats import beta


BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
WORKBOOK = BATCH.parent / "batch_186/storage/dm1-source.xlsx"
SHA256 = "7f00554ebed49e8562a890ce49c22cc215878f0fb43008de9f15a209a7ddffd4"
REGISTRATION = "096b3f3073e1ef7d8e1cd6fc3455d98dfd9602da"
EXPERIMENT = "exp_187_dm1"
ROSTER = 10  # Affected biopsy participants in Supplementary Table 1, p. 14.
MYOG_N, SA_N = 5, 7  # Registered DM1 panel sizes, never the number of imaged cells.
# (MYOG lower threshold, SA-β-Gal upper threshold, inclusive)
CUTOFFS = {"primary": (1.25, 0.80, True), "strict_direction": (1, 1, False),
           "reciprocal_1_5": (1.5, 1 / 1.5, True)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def mounted_path(path):
    path = path.resolve(strict=True)
    mount = subprocess.run(["findmnt", "-n", "-T", str(path), "-t", "cifs", "-o", "TARGET"],
                           capture_output=True, text=True, check=False)
    require(path.is_relative_to(NAS) and mount.returncode == 0 and mount.stdout.strip() == str(NAS),
            f"{path} must be on the mounted CIFS NAS at {NAS}")
    return path


def number(sheet, coordinate, *, anchor=None, maximum=None):
    cell = sheet[coordinate]
    value = cell.value
    source = f"{sheet.title}!{coordinate}"
    require(cell.data_type == "n" and type(value) in (int, float) and math.isfinite(value),
            f"{source}: expected a finite numeric workbook cell, found {value!r}")
    require(value >= 0 and (maximum is None or value <= maximum),
            f"{source}: outside measurement range ({value})")
    require(anchor is None or value == anchor,
            f"{source}: expected vehicle anchor {anchor}, found {value}")
    return {"cell": source, "value": value}


def passing(ratio, marker, cutoff):
    myog, senescence, inclusive = CUTOFFS[cutoff]
    if marker == "myog":
        return ratio >= myog if inclusive else ratio > myog
    return ratio <= senescence if inclusive else ratio < senescence


def staining(book, marker, diagnosis):
    affected = diagnosis == "DM1"
    if marker == "myog":
        sheet, start, n = book["Figure 6"], 22, MYOG_N if affected else 4
        schedule = "One day of treatment followed by five days of differentiation."
    else:
        sheet, start, n = book["Figure 5"], 26, SA_N if affected else 4
        schedule = "Staining after 72 hours of treatment."
    vehicle, treated = ("D", "E") if affected else ("B", "C")
    rows = []
    for row in range(start, start + n):
        baseline = number(sheet, f"{vehicle}{row}", anchor=1)
        ratio = number(sheet, f"{treated}{row}")
        record = {"vehicle": baseline, "treated_over_vehicle": ratio}
        if marker == "myog":
            m = ratio["value"]
            # A zero positive-fraction ratio cannot yield a gain at finite retention.
            record["break_even_total_cell_retention"] = 1 / m if m > 0 else None
            record["finite_break_even_exists"] = m > 0
        rows.append(record)
    ratios = [r["treated_over_vehicle"] for r in rows]
    values = [r["value"] for r in ratios]
    counts = {}
    for name in CUTOFFS:
        cells = [r["cell"] for r in ratios if passing(r["value"], marker, name)]
        counts[name] = {"count": len(cells), "denominator": n, "fraction": len(cells) / n,
                        "passing_treated_cells": cells}
    return {"schedule": schedule, "rows": rows, "n": n, "median": median(values),
            "min": min(values), "max": max(values), "counts": counts}


def metabolic(book, diagnosis):
    # Figure 5A uses a normalized absorbance signal, which can exceed 100.
    sheet = book["Figure 5"]
    columns = "HIJKL" if diagnosis == "DM1" else "CDEFG"
    rows = []
    for col in columns:
        vehicle = number(sheet, f"{col}4", anchor=100)
        treated = number(sheet, f"{col}7")
        rows.append({"vehicle": vehicle, "treated_100_nM": treated,
                     "departure_normalized_pp": treated["value"] - vehicle["value"]})
    return {"n_per_arm": len(rows), "rows": rows, "exposure_hours": 48,
            "unit": "Normalized metabolic signal (% of vehicle). The sampling unit is uncertain."}


def apoptosis(book, diagnosis):
    # Figure 5C supplies percentages by arm, without a verified within-line key.
    sheet = book["Figure 5"]
    vehicle, treated, n = ("D", "E", 7) if diagnosis == "DM1" else ("B", "C", 4)
    arms = {}
    for arm, col in (("vehicle", vehicle), ("treated", treated)):
        cells = [number(sheet, f"{col}{row}", maximum=100) for row in range(15, 15 + n)]
        arms[arm] = {"cells": cells, "n": n, "mean_percent": mean(c["value"] for c in cells)}
    return {"unit": "Annexin V and PI positive cells (%)", "arms": arms,
            "treated_minus_vehicle_mean_pp": arms["treated"]["mean_percent"] - arms["vehicle"]["mean_percent"]}


def reference_interval(k, n):
    # Separate equal-tailed Clopper–Pearson intervals, including both boundary cases.
    return [0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))]


def checked_counts(counts, lower, upper):
    ordered = sorted(counts)
    require(ordered == list(range(lower, upper + 1)),
            f"Uninterpretable: enumerated {ordered}, analytic interval [{lower}, {upper}]")
    return {"lower": lower, "upper": upper, "enumerated_compatible_counts": ordered}


def enumerate_bounds(a, b, *, complete_missing=False):
    """Anonymous slots only. Fix MYOG by relabeling, then visit every SA panel and pass set."""
    require(0 <= a <= MYOG_N <= ROSTER and 0 <= b <= SA_N <= ROSTER, "Invalid panel or pass counts")
    slots = range(ROSTER)
    myog_pass = set(range(a))
    myog_fail = set(range(a, MYOG_N))
    observed, completed = set(), set()
    for panel in combinations(slots, SA_N):
        for responders in combinations(panel, b):
            sa_pass = set(responders)
            both_recorded = len(myog_pass & sa_pass)
            observed.add(both_recorded)
            if complete_missing:
                # Only a recorded failure precludes a favorable joint outcome. Every
                # other donor outside the recorded intersection can be toggled independently.
                sa_fail = set(panel) - sa_pass
                both_possible = ROSTER - len(myog_fail | sa_fail)
                completed.update(range(both_recorded, both_possible + 1))
    lower = max(0, a + b - ROSTER)
    result = {"measured": checked_counts(observed, lower, min(a, b))}
    if complete_missing:
        upper = min(a + ROSTER - MYOG_N, b + ROSTER - SA_N)
        result["hypothetical_with_unassayed_outcomes_free"] = checked_counts(completed, lower, upper)
    return result


def overlap(stains):
    myog, sa = stains["myog"]["DM1"], stains["senescence"]["DM1"]
    require((myog["n"], sa["n"]) == (MYOG_N, SA_N), "Uninterpretable: wrong primary denominators")
    comparisons = {}
    for cutoff in CUTOFFS:
        a, b = myog["counts"][cutoff]["count"], sa["counts"][cutoff]["count"]
        comparisons[cutoff] = {"myog_passes": a, "senescence_passes": b,
                               **enumerate_bounds(a, b, complete_missing=(cutoff == "primary"))}
    primary = comparisons["primary"]
    measured = primary["measured"]
    lower = measured["lower"]
    primary["H187A_conditional_on_roster"] = "supported" if lower >= 1 else "refuted"
    primary["decision"] = "At least one measured overlap was required." if lower else "Overlap was not required."
    primary["positive_measured_overlap_possible"] = measured["upper"] > 0
    primary["hypothetical_iid_95pct_clopper_pearson"] = {}
    primary["loss_of_one_passing_entry"] = {}
    for marker, panel in (("myog", myog), ("senescence", sa)):
        margin = panel["counts"]["primary"]
        primary["hypothetical_iid_95pct_clopper_pearson"][marker] = reference_interval(margin["count"], panel["n"])
        primary["loss_of_one_passing_entry"][marker] = {
            "eligible_cells": margin["passing_treated_cells"],
            "lower_if_any_one_pass_lost": max(0, primary["myog_passes"] + primary["senescence_passes"] - 1 - ROSTER)
            if margin["count"] else None,
            "roster_denominator": ROSTER,
        }
    return {"comparisons": comparisons, "possible_number_measured_in_both_panels":
            enumerate_bounds(MYOG_N, SA_N)["measured"]}


def analyze(book, result):
    errors = result["errors"]
    stains = result["staining"] = {"myog": {}, "senescence": {}}
    for marker in stains:
        for diagnosis in ("DM1", "control"):
            try:
                stains[marker][diagnosis] = staining(book, marker, diagnosis)
            except (KeyError, ValueError) as exc:
                errors.append(f"{marker} {diagnosis}: {exc}")
    if all("DM1" in stains[m] for m in stains):
        try:
            result["conditional_roster_analysis"] = overlap(stains)
        except ValueError as exc:
            errors.append(str(exc))
    for panel, reader in (("metabolic_signal", metabolic), ("apoptosis", apoptosis)):
        result[panel] = {}
        for diagnosis in ("DM1", "control"):
            try:
                result[panel][diagnosis] = reader(book, diagnosis)
            except (KeyError, ValueError) as exc:
                errors.append(f"{panel} {diagnosis}: {exc}")


def write_result(output, result):
    payload = json.dumps({EXPERIMENT: result}, allow_nan=False, ensure_ascii=False, indent=2)
    with NamedTemporaryFile(dir=output, prefix=".results-", delete=False,
                            mode="w", encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(output / "results.json")
        finally:
            tmp.unlink(missing_ok=True)


def main():
    output = mounted_path(Path(os.environ["DM1187_OUTPUT"]))
    require(output == (BATCH / "storage/primary/experiments/batch_187").resolve(),
            "Output must be the isolated batch 187 primary attempt")
    result = {
        "experiment_id": EXPERIMENT, "hypothesis": "H187A", "registration": REGISTRATION,
        "status": "uninterpretable", "errors": [],
        "source": {"doi": "10.1038/s41467-023-39663-3", "version": "PMC10356779.1",
                   "workbook": "41467_2023_39663_MOESM5_ESM.xlsx", "path": str(WORKBOOK.resolve()),
                   "expected_sha256": SHA256, "panels": ["Figure 5A", "Figure 5C", "Figure 5E", "Figure 6E"],
                   "roster_reference": "Supplementary Table 1, page 14"},
        "roster_model": {
            "size": ROSTER, "myog_n": MYOG_N, "senescence_n": SA_N,
            "premise": "Each line within a primary panel comes from a distinct affected biopsy donor on the roster.",
            "limitation": "Individual panel membership is unknown. Without the premise only marginal responses are interpretable. A documented crosswalk requires amended registration.",
        },
        "cutoffs": {name: {"myog_min": m, "senescence_max": s, "inclusive": incl}
                    for name, (m, s, incl) in CUTOFFS.items()},
        "interpretation": {
            "unit": "Donor-derived line within each staining panel. Joint statements concern separate cultures and assay schedules.",
            "uncertainty": "Exact compatible counts for the fixed release. Marginal intervals assume independent exchangeable donors in each panel.",
            "multiplicity": "One finite decision. Controls and sensitivities are descriptive. No population hypothesis tests.",
            "yield": "Conditional on m being a positive-fraction ratio and equal starting inputs, absolute MYOG-positive yield increases only when same-endpoint total-cell retention exceeds 1/m. Equality preserves yield. The caption refers to a number and raw denominators and endpoint retention are unavailable. The earlier metabolic signal cannot supply retention.",
            "scope": "The markers have operational cutoffs. Donor identity, mechanism, absolute myogenic yield and benefit in healthy older people are unresolved.",
        },
        "environment": {"python": platform.python_version(), "openpyxl": openpyxl.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform(),
                        "command": shlex.join(sys.orig_argv), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                        "provider": "local", "gpu": "unused", "seeds": [], "runs": 1,
                        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "results_path": str(output / "results.json")},
    }
    try:
        data = mounted_path(WORKBOOK).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        result["source"].update(sha256=digest, size_bytes=len(data))
        require(digest == SHA256, f"Source SHA-256 mismatch: expected {SHA256}, got {digest}")
        # Parse exactly the bytes just hashed. A formula in a registered numeric cell is invalid.
        with closing(openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=False)) as book:
            analyze(book, result)
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    if not result["errors"]:
        result["status"] = "completed"
    elif "conditional_roster_analysis" in result:
        result["status"] = "failed_descriptive_measurement"
    write_result(output, result)
    if result["errors"]:
        raise SystemExit("\n".join(result["errors"]))


if __name__ == "__main__":
    main()
