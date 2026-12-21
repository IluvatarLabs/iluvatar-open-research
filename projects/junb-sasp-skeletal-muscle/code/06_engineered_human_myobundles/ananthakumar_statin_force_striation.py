"""Registered secondary analysis of Ananthakumar et al., S1 Data (H185A).

Local dispatch supplies a fresh NAS attempt via BUNDLE185_OUTPUT. The source
override used for smoke attempts is subject to the same mount and digest checks.
All scientific choices below come from batch_185/{brief.md,fields.md,design.yaml}. No fitting, random seeds, or significance tests are required.
"""

import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile


EXP = "exp_185_statin"
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/batch_185/storage/source/pone.0242422.s001.zip"
NAS = Path("<DATA_ROOT>")
DIGEST = "f6dddb9b81fcc4f17910de24367c1a722abb6e4e1984bddcb89d7002e0099712"
FILE3 = "Data Repository/Data Repository File 3- Immunofluoroscenece Data Figure 4 and Figure S4.xlsx"
FILE2 = "Data Repository/Data Repository File 2-Force Data Figure 2.xlsx"
SHEET3 = "Data Repository File 3-Immunofl"
SHEET2 = "Data Repository File 2-Force Da"
DONORS = (105, 107, 110, 113, 116, 117, 119, 123, 125, 128, 131, 136, 139, 140, 141, 142, 143)
OLDER = (105, 107, 113, 125, 140, 142)
S7_ADDITION = 117
FORCE_ONLY = (102, 129, 130, 132, 135)
ONE_SIDED = (111, 138)
CONFIDENCE = 0.95
DOSES = {"vehicle": 0, "exposed": 5}
HEAD3 = ("Donor_con", "Donor.ID", "Donor.Type", "Statin.concentration",
         "Fraction of nuclei in striated fibers",
         "Fragmented Fibers/No:of Nuclei in Fragmented Fibers", "Tetanus.Average")
READ_LABELS = tuple(f"Tetanus.Force.{i}" for i in range(1, 5))
ARM_NAMES = ("donor_omission", "older_donors", "fragmentation_ratio", "rank_correlation",
             "accuracy_interval", "joint_loss_missingness", "changes_by_statin",
             "file2_force_reconstruction", "force_reading_omission")


def require_cifs(path):
    mount = subprocess.run(["findmnt", "-rn", "-T", str(path), "-t", "cifs", "-o", "TARGET"],
                           check=False, capture_output=True, text=True)
    if mount.returncode or mount.stdout.strip() != str(NAS):
        raise OSError(f"{path} must be on the CIFS mount at {NAS}")


@contextmanager
def output_directory():
    require_cifs(NAS)
    requested = Path(os.environ["BUNDLE185_OUTPUT"])
    out = requested.resolve()
    if not requested.is_absolute() or NAS not in out.parents:
        raise ValueError("BUNDLE185_OUTPUT must be an absolute attempt directory on the NAS")
    require_cifs(next(p for p in (out, *out.parents) if p.exists()))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Attempt directory is occupied: {out}")
    # Reserve the directory across both atomic publications. Recheck after
    # acquiring the marker in case a competing attempt finished in the interim.
    claim = out / ".measure-in-progress"
    claim.touch(exist_ok=False)
    try:
        if any(p != claim for p in out.iterdir()):
            raise FileExistsError(f"Attempt directory already occupied: {out}")
        yield out
    finally:
        claim.unlink()


def archive_bytes(source):
    path = Path(source["path"]).resolve(strict=True)
    source["resolved_path"] = str(path)
    if NAS not in path.parents:
        raise ValueError(f"Source is outside the configured NAS: {path}")
    require_cifs(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    source.update(sha256=digest, bytes=len(data))
    if digest != DIGEST:
        raise ValueError(f"Expected SHA-256 {DIGEST}, got {digest}")
    return data


@contextmanager
def worksheet(data, member, name):
    import openpyxl

    with ZipFile(BytesIO(data)) as archive:
        if archive.namelist().count(member) != 1:
            raise ValueError(f"Expected exactly one member named {member}")
        book = openpyxl.load_workbook(BytesIO(archive.read(member)), data_only=True)
    try:
        yield book[name]
    finally:
        book.close()


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def source_value(cell):
    value = cell.value
    if value is None or isinstance(value, (str, bool)) or finite(value):
        return value
    return repr(value)  # Keep unexpected Excel types inspectable in strict JSON.


def direction(delta):
    if delta is None:
        return None
    return "fall" if delta < 0 else "rise" if delta > 0 else "tie"


def file3_pairs(data, record):
    issues = record["primary_issues"]
    groups = defaultdict(lambda: defaultdict(list))
    with worksheet(data, FILE3, SHEET3) as sheet:
        headers = tuple(source_value(cell) for cell in sheet[1][:7])
        record["source"]["file3"]["headers"] = headers
        if len(headers) != 7 or any(headers[i] != HEAD3[i] for i in (0, 1, 2, 3, 4, 6)):
            raise ValueError(f"{SHEET3}!A1:G1: unresolved primary key, force or striation header")
        frag_header = headers[5] == HEAD3[5]
        if not frag_header:
            record["diagnostic_issues"]["fragmentation_header"] = f"Unexpected {SHEET3}!F1: {headers[5]!r}"
        for cells in sheet.iter_rows(min_row=2, max_col=7):
            values = [source_value(c) for c in cells]
            if all(v is None for v in values):
                continue
            composite, donor, status, dose, striation, frag, force = values
            row = cells[0].row
            entry = {"row": row, "source_cells": {c.coordinate: v for c, v in zip(cells, values)},
                     "donor": donor, "clinical_status": status, "dose_uM": dose,
                     "force_mN": force if finite(force) else None,
                     "striated_nuclei_fraction": striation if finite(striation) and 0 <= striation <= 1 else None,
                     "fragmentation_ratio": frag if frag_header and finite(frag) and frag >= 0 else None}
            record["file3_rows"].append(entry)
            if type(donor) != int or not finite(dose) or dose not in DOSES.values():
                issues.append(f"{SHEET3}!B{row}:D{row}: invalid donor or dose key")
                continue
            groups[donor][dose].append(entry)
            # A cross-check on the authors' composite key; B and D own the join.
            if composite != donor + dose / 10 or status not in ("Case", "Control"):
                issues.append(f"{SHEET3}!A{row}:D{row}: ambiguous identity")
                entry["identity_error"] = True
            if entry["fragmentation_ratio"] is None:
                record["diagnostic_issues"][f"{SHEET3}!F{row}"] = "Unverified fragmentation ratio"

    for donor, doses in sorted(groups.items()):
        duplicates = {dose: [r["row"] for r in rows] for dose, rows in doses.items() if len(rows) > 1}
        if duplicates:
            issues.append(f"Donor {donor} duplicate File 3 donor-dose rows: {duplicates}")
            continue
        if set(doses) != set(DOSES.values()):
            continue  # The single-condition observations remain in file3_rows.
        vehicle, exposed = (doses[dose][0] for dose in DOSES.values())
        if any(r.get("identity_error") for r in (vehicle, exposed)):
            continue
        if vehicle["clinical_status"] != exposed["clinical_status"]:
            issues.append(f"Donor {donor}: conflicting File 3 clinical status")
            continue
        if any(r[k] is None for r in (vehicle, exposed) for k in ("force_mN", "striated_nuclei_fraction")):
            issues.append(f"Donor {donor}: invalid or missing File 3 primary measurement in rows "
                          f"{vehicle['row']}, {exposed['row']}")
            continue
        force = exposed["force_mN"] - vehicle["force_mN"]
        striation = 100 * (exposed["striated_nuclei_fraction"] - vehicle["striated_nuclei_fraction"])
        frag = None
        if all(r["fragmentation_ratio"] is not None for r in (vehicle, exposed)):
            frag = exposed["fragmentation_ratio"] - vehicle["fragmentation_ratio"]
        classification = {(True, True): "TP", (True, False): "FP",
                          (False, False): "TN", (False, True): "FN"}[force < 0, striation < 0]
        record["donors"][donor] = {
            "vehicle_file3_row": vehicle["row"], "exposed_file3_row": exposed["row"],
            "clinical_status": vehicle["clinical_status"], "force_change_mN": force,
            "striated_nuclei_change_pp": striation, "fragmentation_ratio_change": frag,
            "force_direction": direction(force), "striation_direction": direction(striation),
            "fragmentation_ratio_direction": direction(frag), "classification": classification}
    if set(record["donors"]) != set(DONORS):
        issues.append(f"Expected donors {list(DONORS)}, recovered {sorted(record['donors'])}")


def score(pairs):
    cells = {key: [] for key in ("TP", "FP", "TN", "FN")}
    for donor, pair in pairs.items():
        cells[pair["classification"]].append(donor)
    tp, fp, tn, fn = (len(cells[key]) for key in ("TP", "FP", "TN", "FN"))
    n = len(pairs)
    loss, correct = tp + fn, tp + tn
    constants = {"always_loss": loss, "always_no_loss": n - loss}
    best = max(constants.values())
    gain = correct - best
    return {"n": n, "confusion_counts": {k: len(ids) for k, ids in cells.items()},
            "confusion_donors": cells, "missed_striation_loss_ids": cells["FN"], "false_alarm_ids": cells["FP"],
            "force_fall_n": tp + fp, "striation_loss_n": loss, "striation_no_loss_n": n - loss,
            "striation_loss_fraction": loss / n, "striation_no_loss_fraction": (n - loss) / n,
            "force_fall_fraction": (tp + fp) / n, "correct_n": correct, "accuracy": correct / n,
            "constant_correct_n": constants, "constant_accuracy": {k: v / n for k, v in constants.items()},
            "best_constant_n": best, "best_constants": [k for k, v in constants.items() if v == best],
            "gain_donors": gain, "gain_pp": 100 * gain / n,
            "sensitivity": tp / loss if loss else None, "specificity": tn / (n - loss) if loss < n else None,
            "both_outcome_classes_observed": 0 < loss < n,
            "force_tie_ids": [d for d, p in pairs.items() if p["force_direction"] == "tie"],
            "striation_tie_ids": [d for d, p in pairs.items() if p["striation_direction"] == "tie"]}


def donor_omission(pairs):
    rows = []
    for donor in pairs:
        s = score({d: p for d, p in pairs.items() if d != donor})
        rows.append({"omitted_donor": donor, **{k: s[k] for k in (
            "n", "correct_n", "constant_correct_n", "best_constants", "best_constant_n", "gain_donors", "gain_pp")}})
    return {"omissions": rows, "range_gain_donors": [min(r["gain_donors"] for r in rows),
                                                     max(r["gain_donors"] for r in rows)],
            "range_gain_pp": [min(r["gain_pp"] for r in rows), max(r["gain_pp"] for r in rows)]}


def older_donors(pairs):
    return {"source": "fields.md donor table and design.yaml at 0510345; donor 117 is 64 in File 2 and 65 in S7",
            "age_65_plus_both_sources": score({d: pairs[d] for d in OLDER}),
            "age_65_plus_s7": score({d: pairs[d] for d in (*OLDER, S7_ADDITION)})}


def fragmentation(pairs):
    missing = [d for d, p in pairs.items() if p["fragmentation_ratio_change"] is None]
    if missing:
        raise ValueError(f"Full-roster ratio cross-tab unavailable; missing donors {missing}")
    groups = {"both": [], "force_fall_only": [], "ratio_rise_only": [], "neither": []}
    for donor, pair in pairs.items():
        force, ratio = pair["force_change_mN"] < 0, pair["fragmentation_ratio_change"] > 0
        key = {(True, True): "both", (True, False): "force_fall_only",
               (False, True): "ratio_rise_only", (False, False): "neither"}[force, ratio]
        groups[key].append(donor)
    counts = {k: len(ids) for k, ids in groups.items()}
    return {"n": len(pairs), "counts": counts, "donor_ids": groups,
            "force_fall_n": counts["both"] + counts["force_fall_only"],
            "ratio_rise_n": counts["both"] + counts["ratio_rise_only"], "either_n": len(pairs) - counts["neither"],
            "ratio_tie_ids": [d for d, p in pairs.items() if p["fragmentation_ratio_change"] == 0],
            "force_tie_ids": [d for d, p in pairs.items() if p["force_change_mN"] == 0]}


def rank_correlation(pairs):
    from scipy.stats import spearmanr

    xy = [(p["force_change_mN"], p["striated_nuclei_change_pp"]) for p in pairs.values()
          if finite(p["force_change_mN"]) and finite(p["striated_nuclei_change_pp"])]
    result = {"n_pairwise_complete": len(xy), "rho": None, "reason": None}
    if len(xy) < 2 or any(len(set(axis)) == 1 for axis in zip(*xy)):
        result["reason"] = "Fewer than two pairs or a constant input"
    else:
        x, y = zip(*xy)
        result["rho"] = float(spearmanr(x, y).statistic)
    return result


def accuracy_interval(summary):
    from scipy.stats import beta

    k, n = summary["correct_n"], summary["n"]
    tail = (1 - CONFIDENCE) / 2
    return {"correct_n": k, "n": n, "confidence_level": CONFIDENCE,
            "clopper_pearson": [0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1)),
                                1.0 if k == n else float(beta.isf(tail, k + 1, n - k))],
            "scope": "Accuracy only, conditional on hypothetical independent, exchangeable donor sampling. "
                     "Clinical case-control matching can induce dependence."}


def missingness_bound(summary):
    tp = summary["confusion_counts"]["TP"]
    n_missing = len(FORCE_ONLY) + len(ONE_SIDED)
    return {"n_force_donors": summary["n"] + n_missing, "complete_pairs": summary["n"],
            "one_sided_file3_ids": ONE_SIDED, "no_file3_row_ids": FORCE_ONLY,
            "joint_force_and_striation_loss_n_bounds": [tp, tp + n_missing],
            "scope": "Worst-case count over the 24 source donors using only the 17 complete outcomes."}


def file2_conditions(data, record):
    """Index the long-format technical reads by explicit donor, dose and reading label."""
    file3 = {(r["donor"], r["dose_uM"]): r for r in record["file3_rows"]}
    reads = defaultdict(list)
    with worksheet(data, FILE2, SHEET2) as sheet:
        headers = [source_value(c) for c in sheet[1]]
        record["source"]["file2"]["headers"] = headers
        fields = ("Donor.ID", "Donor.Type", "Statin.Concentration", "Statin.Type", "age", "variable", "value")
        if any(headers.count(k) != 1 for k in ("Donor.ID", "Donor.Type", "Statin.Concentration")):
            raise ValueError(f"{SHEET2}: missing or ambiguous donor, type or dose header: {headers!r}")
        indices = {k: headers.index(k) for k in fields if headers.count(k) == 1}
        for k in fields:
            if k not in indices:
                record["diagnostic_issues"][f"file2_header/{k}"] = "Missing or ambiguous header"
        for cells in sheet.iter_rows(min_row=2):
            row = {k: source_value(cells[indices[k]]) if k in indices else None for k in fields}
            key = (row["Donor.ID"], row["Statin.Concentration"])
            if key in file3:
                row["source_cells"] = {k: cells[i].coordinate for k, i in indices.items()}
                reads[key].append(row)

    conditions = {}
    for key, reference in file3.items():
        donor, dose = key
        rows = reads[key]
        issues = []
        labels = [r["variable"] for r in rows]
        identity_ok = bool(rows) and all(r["Donor.Type"] == reference["clinical_status"] for r in rows)
        if not identity_ok:
            issues.append("Missing File 2 rows or clinical type conflicts with File 3")
        if not set(labels).issubset(READ_LABELS) or len(labels) != len(set(labels)):
            issues.append("Ambiguous or duplicate File 2 reading labels")
        readings = [r for r in rows if finite(r["value"])]
        if any(r["value"] is not None and not finite(r["value"]) for r in rows):
            issues.append("Nonnumeric File 2 force reading")
        if not readings:
            issues.append("No numeric File 2 force reading")
        mean = fmean(r["value"] for r in readings) if not issues else None
        if issues:
            record["diagnostic_issues"][f"file2_force/{donor}/{dose}"] = issues
        statins = {r["Statin.Type"] for r in rows}
        ages = {r["age"] for r in rows}
        statin = next(iter(statins)) if identity_ok and len(statins) == 1 else None
        age = next(iter(ages)) if identity_ok and len(ages) == 1 else None
        if not isinstance(statin, str) or not statin.strip():
            statin = None
            record["diagnostic_issues"][f"file2_statin/{donor}/{dose}"] = "Missing or inconsistent statin"
        if not finite(age):
            age = None
            record["diagnostic_issues"][f"file2_age/{donor}/{dose}"] = "Missing or inconsistent workbook age"
        released = reference["force_mN"]
        conditions[key] = {
            "donor": donor, "dose_uM": dose, "statin": statin, "workbook_age_years": age,
            "file3_force_cell": f"G{reference['row']}", "file3_force_mN": released, "file2_rows": rows,
            "file2_n_numeric_reads": len(readings), "file2_n_used": len(readings) if mean is not None else None,
            "unreleased_read_labels": [label for label in READ_LABELS if label not in labels],
            "file2_mean_mN": mean, "file2_minus_file3_mN": (
                mean - released if mean is not None and released is not None else None)}
    return conditions


def changes_by_statin(conditions, pairs, issues):
    groups = defaultdict(list)
    unresolved = []
    for donor, pair in pairs.items():
        labels = {conditions[donor, dose]["statin"] for dose in DOSES.values()}
        if len(labels) != 1 or None in labels:
            unresolved.append(donor)
            issues[f"statin/{donor}"] = "No single verified File 2 statin across both conditions"
            continue
        groups[labels.pop()].append({"donor": donor, **{k: pair[k] for k in (
            "force_change_mN", "striated_nuclei_change_pp", "fragmentation_ratio_change")}})
    return {"changes": dict(groups), "unassigned_donor_ids": unresolved,
            "scope": "Paired descriptive changes by donor-labelled statin. Rosuvastatin has no paired donor."}


def reconstruction(conditions, pairs):
    comparisons = []
    for donor, pair in pairs.items():
        vehicle, exposed = (conditions[donor, d]["file2_mean_mN"] for d in DOSES.values())
        delta = exposed - vehicle if exposed is not None and vehicle is not None else None
        d2, d3 = direction(delta), pair["force_direction"]
        comparisons.append({
            "donor": donor, "file2_change_mN": delta, "file3_change_mN": pair["force_change_mN"],
            "file2_direction": d2, "file3_direction": d3,
            "direction_discordant": d2 != d3 if d2 is not None else None,
            "fall_call_discordant": (delta < 0) != (pair["force_change_mN"] < 0) if delta is not None else None})
    differences = [r["file2_minus_file3_mN"] for r in conditions.values() if r["file2_minus_file3_mN"] is not None]
    return {"n_file3_conditions": len(conditions), "n_condition_means_compared": len(differences),
            "comparison_tolerance_mN": 1e-12,
            "n_outside_tolerance": sum(abs(d) > 1e-12 for d in differences) if differences else None,
            "comparisons": comparisons, "n_paired_directions_compared": sum(
                r["file2_direction"] is not None for r in comparisons),
            "observed_discordant_direction_ids": [r["donor"] for r in comparisons if r["direction_discordant"]],
            "observed_discordant_fall_call_ids": [r["donor"] for r in comparisons if r["fall_call_discordant"]],
            "scope": "File 2 available-reading arithmetic mean minus File 3 force in mN. "
                     "File 3 remains primary. The origin of any differences is unresolved."}


def reading_omission(conditions, pairs):
    donors = []
    for donor in pairs:
        arms = {arm: conditions[donor, dose] for arm, dose in DOSES.items()}
        means = {k: r["file2_mean_mN"] for k, r in arms.items()}
        trials = []
        base = None
        if None not in means.values():
            base = means["exposed"] - means["vehicle"]
            for arm, condition in arms.items():
                rows = [r for r in condition["file2_rows"] if finite(r["value"])]
                if len(rows) < 2:
                    continue
                for i, row in enumerate(rows):
                    retained = [r for j, r in enumerate(rows) if i != j]
                    reduced = fmean(r["value"] for r in retained)
                    delta = reduced - means["vehicle"] if arm == "exposed" else means["exposed"] - reduced
                    trials.append({"arm": arm, "dose_uM": DOSES[arm], "omitted_read": row["variable"],
                                   "omitted_cell": row["source_cells"]["value"], "omitted_value_mN": row["value"],
                                   "remaining_cells": [r["source_cells"]["value"] for r in retained],
                                   "remaining_n": len(retained), "remaining_mean_mN": reduced,
                                   "force_change_mN": delta, "direction": direction(delta),
                                   "direction_changed": direction(delta) != direction(base),
                                   "fall_call_changed": (delta < 0) != (base < 0)})
        donors.append({"donor": donor, "baseline_file2_change_mN": base, "baseline_direction": direction(base),
                       "file3_direction": pairs[donor]["force_direction"], "omissions": trials if base is not None else None,
                       "n_evaluable_deletions": len(trials) if base is not None else None,
                       "any_fall_call_changed": any(t["fall_call_changed"] for t in trials) if trials else None,
                       "any_direction_changed": any(t["direction_changed"] for t in trials) if trials else None,
                       "reason": None if trials else ("Unavailable File 2 contrast" if base is None
                                                      else "Neither condition has two readings")})
    eligible = [r for r in donors if r["any_fall_call_changed"] is not None]
    changed = [r["donor"] for r in eligible if r["any_fall_call_changed"]]
    return {"donors": donors, "n_evaluable_donors": len(eligible), "observed_fall_call_change_ids": changed,
            "n_changed_among_evaluable": len(changed) if eligible else None,
            "scope": "One File 2 technical reading omitted from one condition; the other mean stays fixed."}


def diagnostic(record, name, function, *args):
    try:
        arm = function(*args)
        # A numerical library can return NaN without raising. Isolate that arm
        # before serialization so it cannot invalidate other measured results.
        json.dumps(arm, allow_nan=False)
        record["diagnostics"][name] = arm
    except Exception as exc:
        record["diagnostic_issues"][name] = f"{type(exc).__name__}: {exc}"


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def new_record(out):
    return {
        "hypothesis": "H185A", "pursuit": "G3BZ", "registration": "0510345",
        "result_path": str(out / "results.json"), "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source": {"article": "10.1371/journal.pone.0242422", "release": "10.1371/journal.pone.0242422.s001",
                   "path": str(os.environ.get("BUNDLE185_SOURCE", SOURCE)), "expected_sha256": DIGEST, "sha256": None,
                   "file3": {"member": FILE3, "sheet": SHEET3}, "file2": {"member": FILE2, "sheet": SHEET2},
                   "field_definitions": "experiments/batch_185/fields.md at 0510345 and S1 Data Repository/"
                                        "Scripts/codes_for_submission_main analysis_S4.Rmd, lines 249-323"},
        "design": {"unit": "donor", "registered_donor_ids": DONORS, "conditions_uM": DOSES,
                   "change": "Exposed minus vehicle, using unrounded measurements. A strict negative is a fall.",
                   "parameter_source": "experiments/batch_185/brief.md and design.yaml at 0510345",
                   "decision": "Compare correct force calls with the more accurate constant on the same donors.",
                   "sampling": "One deterministic release, one finite decision, no hypothesis tests."},
        "labels": {"force_change_mN": "Change in average tetanic force (mN)",
                   "striated_nuclei_change_pp": "Change in fraction of all nuclei in striated fibres (percentage points)",
                   "fragmentation_ratio_change": "Change in fragments per nucleus within fragmented fibres",
                   "accuracy": "Fraction of donor striation changes correctly classified by force direction",
                   "gain_pp": "Accuracy gain over the better constant (percentage points)",
                   "TP": "Force fell and striation fell", "FP": "Force fell and striation did not fall",
                   "TN": "Neither force nor striation fell", "FN": "Striation fell and force did not fall"},
        "limitations": ["One summary per donor and dose. The reported three microscopy images are subsamples.",
                        "Image-level counts, fragmentation weighting and handling of fields without qualifying nuclei "
                        "are unavailable. Precision of individual microscopy changes is unknown.",
                        "No common force-bundle and image identifiers or verified independent preparation batches.",
                        "Selected ex vivo donor measurements. Clinical outcomes and post-withdrawal recovery are unavailable."],
        "environment": {"python": platform.python_version(), "openpyxl": package_version("openpyxl"),
                        "scipy": package_version("scipy"), "numpy": package_version("numpy"), "platform": platform.platform(),
                        "compute": "local CPU", "gpu": None, "cuda": None, "seeds": [], "releases": 1,
                        "command": shlex.join(sys.orig_argv), "cwd": str(Path.cwd())},
        "status": "running", "file3_rows": [], "donors": {}, "primary_issues": [], "diagnostic_issues": {},
        "primary": {"scenario": "UNINTERPRETABLE", "comparison": None, "summary": None, "evaluable": False},
        "file2_conditions": None, "diagnostics": {arm: None for arm in ARM_NAMES}}


def write_result(path, record, target):
    with path.open("x", encoding="utf-8") as handle:
        json.dump({EXP: record}, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    path.replace(target)


def run_diagnostics(data, record):
    pairs = record["donors"]
    summary = record["primary"]["summary"]
    diagnostic(record, "donor_omission", donor_omission, pairs)
    diagnostic(record, "older_donors", older_donors, pairs)
    diagnostic(record, "fragmentation_ratio", fragmentation, pairs)
    diagnostic(record, "rank_correlation", rank_correlation, pairs)
    diagnostic(record, "accuracy_interval", accuracy_interval, summary)
    diagnostic(record, "joint_loss_missingness", missingness_bound, summary)
    try:
        conditions = file2_conditions(data, record)
    except Exception as exc:
        record["diagnostic_issues"]["file2"] = f"{type(exc).__name__}: {exc}"
    else:
        record["file2_conditions"] = list(conditions.values())
        diagnostic(record, "changes_by_statin", changes_by_statin, conditions, pairs, record["diagnostic_issues"])
        diagnostic(record, "file2_force_reconstruction", reconstruction, conditions, pairs)
        diagnostic(record, "force_reading_omission", reading_omission, conditions, pairs)


def main():
    with output_directory() as out:
        target, tmp = out / "results.json", out / "results.tmp"
        record = new_record(out)
        try:
            data = archive_bytes(record["source"])
            file3_pairs(data, record)
            if not record["primary_issues"]:
                pairs = record["donors"]
                summary = score(pairs)
                gain = summary["gain_donors"]
                record["primary"] = {
                    "scenario": "POSITIVE" if gain > 0 else "NEGATIVE",
                    "comparison": "beat" if gain > 0 else "tied" if gain == 0 else "trailed",
                    "evaluable": True, "summary": summary,
                    "discrimination_assessable": summary["both_outcome_classes_observed"],
                    "misses_and_false_alarms": [
                        {"donor": d, "classification": p["classification"], "force_change_mN": p["force_change_mN"],
                         "striated_nuclei_change_pp": p["striated_nuclei_change_pp"]}
                        for d, p in pairs.items() if p["classification"] in ("FN", "FP")]}
        except Exception as exc:
            record["primary_issues"].append(f"{type(exc).__name__}: {exc}")
        primary = record["primary"]
        primary["n_verified_pairs"] = len(record["donors"])
        primary["missing_registered_ids"] = sorted(set(DONORS) - set(record["donors"]))
        if primary["evaluable"]:
            # Preserve the verified primary if a diagnostic is interrupted.
            write_result(tmp, record, target)
            run_diagnostics(data, record)
            record["status"] = "completed"
            record["diagnostic_status"] = "issues_recorded" if record["diagnostic_issues"] else "completed"
        else:
            record["status"] = "failed"
            record["diagnostic_status"] = "not_run"
        write_result(tmp, record, target)
    print(f"{EXP} {record['status']} | {primary['scenario']} | {target}", flush=True)
    for issue in record["primary_issues"]:
        print(issue, file=sys.stderr)
    if record["diagnostic_issues"]:
        print(json.dumps(record["diagnostic_issues"]), file=sys.stderr)
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
