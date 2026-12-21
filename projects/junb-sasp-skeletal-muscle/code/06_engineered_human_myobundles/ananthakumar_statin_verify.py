"""Independent verification of the finite comparison registered.

The local dispatcher should use the same unique NAS directory for --output-dir
and BUNDLE185_OUTPUT. BUNDLE185_SOURCE can select a byte-identical S1 ZIP.
No primary-result schema is required. Compare comparison_tables by table name
and the listed key columns. Counts, directions, ties and donor sets are exact.
Continuous JSON values are in the units named by their fields.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from collections import defaultdict
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from statistics import correlation, mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

NAS = Path("<DATA_ROOT>")
BATCH = Path(__file__).resolve().parent
SOURCE_NAME = "pone.0242422.s001.zip"
SHA256 = "f6dddb9b81fcc4f17910de24367c1a722abb6e4e1984bddcb89d7002e0099712"
FILE2 = "Data Repository/Data Repository File 2-Force Data Figure 2.xlsx"
FILE3 = "Data Repository/Data Repository File 3- Immunofluoroscenece Data Figure 4 and Figure S4.xlsx"
SHEET2 = "Data Repository File 2-Force Da"
SHEET3 = "Data Repository File 3-Immunofl"
HEAD2 = ("Donor.ID", "Donor.Type", "Statin.Concentration", "Statin.Type", "Experiment",
         "desminStain", "gender", "age", "variable", "value")
HEAD3 = ("Donor_con", "Donor.ID", "Donor.Type", "Statin.concentration",
         "Fraction of nuclei in striated fibers",
         "Fragmented Fibers/No:of Nuclei in Fragmented Fibers", "Tetanus.Average")
READINGS = tuple(f"Tetanus.Force.{i}" for i in range(1, 5))
PAIRED = (105, 107, 110, 113, 116, 117, 119, 123, 125, 128, 131, 136, 139, 140, 141, 142, 143)
OLDER = (105, 107, 113, 125, 140, 142)
ONE_SIDED = {(111, 5), (138, 0)}
FORCE_ONLY = {102, 129, 130, 132, 135}
DOSES = (0, 5)
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
KEY = "exp_185_verify"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def nas_path(path):
    """Check the actual mounted filesystem before reading or creating anything."""
    path = path.resolve()
    require(path.is_relative_to(NAS), f"Outside NAS: {path}")
    ancestor = path
    while not ancestor.exists():
        ancestor = ancestor.parent
    mount = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(ancestor), "-o", "TARGET,FSTYPE"], text=True
    ).splitlines()
    require(mount and mount[-1].split() == [str(NAS), "cifs"],
            f"Expected a live CIFS mount at {NAS} for {path}, found {mount}")
    return path


def table(report, name, keys, rows):
    report["comparison_tables"].append({"name": name, "key_columns": keys, "rows": rows})


def worksheet(archive, member, sheet_name, headers):
    """Read only the two pinned single-sheet layouts. Preserve Excel numeric lexemes."""
    require(archive.namelist().count(member) == 1, f"Ambiguous or absent member: {member}")
    with ZipFile(BytesIO(archive.read(member))) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        require([s.get("name") for s in workbook.iter(XML + "sheet")] == [sheet_name],
                f"Unexpected sheet for {member}")
        strings = ["".join(t.text or "" for t in s.iter(XML + "t"))
                   for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = sheet.find(XML + "sheetData").findall(XML + "row")
    require(rows and rows[0].get("r") == "1", f"Header missing in {member}")
    for row in rows:
        number = int(row.attrib["r"])
        values = []
        for index in range(len(headers)):
            address = f"{chr(ord('A') + index)}{number}"
            cell = row.find(f"{XML}c[@r='{address}']")
            raw = cell.findtext(XML + "v") if cell is not None else None
            kind = cell.get("t", "n") if cell is not None else "n"
            if raw in (None, "") and kind == "n":
                value = None
            elif kind == "s":
                value = strings[int(raw)]
            elif kind == "n" and raw:
                value = Fraction(raw)
            else:
                raise ValueError(f"Unresolved cell type {kind} in {sheet_name}!{address}")
            values.append(value)
        if number == 1:
            require(tuple(values) == headers, f"Unexpected columns in {member}: {values}")
        elif any(value is not None for value in values):
            yield number, values


def integer(value, label):
    require(isinstance(value, Fraction) and value.denominator == 1, f"Invalid {label}: {value}")
    return int(value)


def identity(donor, dose, status, source):
    key = integer(donor, f"{source} donor ID"), integer(dose, f"{source} concentration")
    require(key[1] in DOSES and status in ("Case", "Control"), f"Unresolved key at {source}: {key}")
    return key


def numeric(value, label):
    require(value is None or isinstance(value, Fraction), f"Unresolved measurement at {label}")
    return value


def direction(delta):
    return "fall" if delta < 0 else "rise" if delta > 0 else "tie"


def changes_image(archive, report):
    grid = {}
    conditions = []
    table(report, "file3_conditions", ["donor", "dose_uM"], conditions)
    for row, (_, donor_id, status, dose, striation, fragments, force) in worksheet(
        archive, FILE3, SHEET3, HEAD3
    ):
        key = identity(donor_id, dose, status, f"File 3 row {row}")
        require(key not in grid, f"Duplicate File 3 donor-dose {key} at row {row}")
        location = f"File 3 row {row}"
        striation = numeric(striation, location)
        require(striation is None or 0 <= striation <= 1, f"Invalid striated fraction at {location}")
        record = {"donor": key[0], "dose_uM": key[1], "file3_row": row, "status": status,
                  "striated_fraction": striation, "fragment_ratio": numeric(fragments, location),
                  "force_mN": numeric(force, location)}
        grid[key] = record
        conditions.append(record)
    expected = {(donor, dose) for donor in PAIRED for dose in DOSES} | ONE_SIDED
    require(set(grid) == expected,
            f"File 3 donor-dose roster mismatch: missing {sorted(expected-grid.keys())}, "
            f"unexpected {sorted(grid.keys()-expected)}")
    paired = []
    table(report, "file3_paired_changes", ["donor"], paired)
    incomplete = []
    for donor in PAIRED:
        a, b = (grid[donor, dose] for dose in DOSES)
        require(a["status"] == b["status"], f"File 3 status disagrees across doses for {donor}")
        if any(r[k] is None for r in (a, b) for k in ("force_mN", "striated_fraction")):
            incomplete.append(donor)
            continue
        force = b["force_mN"] - a["force_mN"]
        striation = b["striated_fraction"] - a["striated_fraction"]
        frag = None
        if a["fragment_ratio"] is not None and b["fragment_ratio"] is not None:
            frag = b["fragment_ratio"] - a["fragment_ratio"]
        cell = {(True, True): "TP", (True, False): "FP",
                (False, True): "FN", (False, False): "TN"}[force < 0, striation < 0]
        paired.append({"donor": donor, "status": a["status"], "row_vehicle": a["file3_row"],
                       "row_exposed": b["file3_row"], "delta_force_mN": force,
                       "delta_striation_pp": 100 * striation, "delta_fragment_ratio": frag,
                       "force_direction": direction(force), "striation_direction": direction(striation),
                       "fragment_direction": None if frag is None else direction(frag), "cell": cell})
    require(not incomplete, f"Incomplete primary contrasts for donors {incomplete}")
    return grid, paired


def scores(rows):
    counts = {cell: sum(r["cell"] == cell for r in rows) for cell in ("TP", "FP", "TN", "FN")}
    n = len(rows)
    loss = counts["TP"] + counts["FN"]
    k = counts["TP"] + counts["TN"]
    best = max(loss, n - loss)
    return {**counts, "n": n, "K": k, "L": loss, "always_loss_correct": loss,
            "always_no_loss_correct": n - loss, "B": best, "gain_donors": k - best,
            "gain_pp": Fraction(100 * (k - best), n), "accuracy": Fraction(k, n),
            "striation_loss_prevalence": Fraction(loss, n),
            "force_fall_prevalence": Fraction(counts["TP"] + counts["FP"], n),
            "sensitivity": Fraction(counts["TP"], loss) if loss else None,
            "specificity": Fraction(counts["TN"], n - loss) if n > loss else None,
            "discrimination_assessable": 0 < loss < n}


def finite_comparison(report, rows):
    groups = {"full": PAIRED, "age65_consensus": OLDER, "age65_S7": sorted((*OLDER, 117))}
    summaries = []
    for name, ids in groups.items():
        subset = [r for r in rows if r["donor"] in ids]
        summaries.append({"cohort": name, "donors": sorted(ids), **scores(subset)})
    table(report, "classification", ["cohort"], summaries)
    full = summaries[0]
    gain = full["gain_donors"]
    report["primary_decision"] = "positive" if gain > 0 else "negative_tie" if gain == 0 else "negative_loss"
    table(report, "classification_membership", ["cell"], [
        {"cell": cell, "donors": [r["donor"] for r in rows if r["cell"] == cell]}
        for cell in ("TP", "FP", "TN", "FN")])
    table(report, "misses_and_false_alarms", ["donor"], [
        dict(r, absolute_striation_change_pp=abs(r["delta_striation_pp"]))
        for r in rows if r["cell"] in ("FN", "FP")])
    directions = []
    for endpoint in ("force", "striation", "fragment"):
        for sign in ("fall", "tie", "rise"):
            ids = [r["donor"] for r in rows if r[endpoint + "_direction"] == sign]
            directions.append({"endpoint": endpoint, "direction": sign, "n": len(ids), "donors": ids})
    table(report, "paired_directions_and_exact_ties", ["endpoint", "direction"], directions)
    omissions = [{"omitted_donor": d, **scores([r for r in rows if r["donor"] != d])} for d in PAIRED]
    table(report, "refitted_constant_after_donor_omission", ["omitted_donor"], omissions)
    table(report, "omission_range", [], [{
        "n_remaining": len(rows) - 1,
        **{f"{name}_{field}": op(r[field] for r in omissions)
           for name, op in (("min", min), ("max", max)) for field in ("gain_donors", "gain_pp")}}])

    valid = [(r["delta_force_mN"], r["delta_striation_pp"]) for r in rows
             if r["delta_force_mN"] is not None and r["delta_striation_pp"] is not None]
    x, y = zip(*valid)
    constant = len(set(x)) == 1 or len(set(y)) == 1
    table(report, "spearman_signed_changes", [], [{
        "n_pairwise_complete": len(valid), "rho": None if constant else correlation(x, y, method="ranked"),
        "undefined_reason": "constant input" if constant else None}])
    return full


def accuracy_interval(report, full):
    from scipy.special import betaincinv

    k, n = full["K"], full["n"]
    table(report, "clopper_pearson_accuracy", [], [{
        "correct": k, "n": n, "confidence_level": 0.95,
        "lower": 0.0 if k == 0 else float(betaincinv(k, n - k + 1, 0.025)),
        "upper": 1.0 if k == n else float(betaincinv(k + 1, n - k, 0.975)),
        "assumption": "Hypothetical independent, exchangeably sampled donors. Accuracy only."}])


def fragmentation(report, rows):
    missing = [r["donor"] for r in rows if r["delta_fragment_ratio"] is None]
    require(not missing, f"Missing fragmentation changes for {missing}")
    falls = {r["donor"] for r in rows if r["delta_force_mN"] < 0}
    rises = {r["donor"] for r in rows if r["delta_fragment_ratio"] > 0}
    roster = {r["donor"] for r in rows}
    sets = {"force_fall": falls, "fragment_ratio_rise": rises, "both": falls & rises,
            "either_inclusive": falls | rises, "neither": roster - (falls | rises),
            "force_fall_only": falls - rises, "fragment_ratio_rise_only": rises - falls,
            "exactly_one": falls ^ rises}
    table(report, "force_fall_fragment_rise", ["category"], [
        {"category": label, "n": len(ids), "donors": sorted(ids)} for label, ids in sets.items()])


def file2_readings(archive, report):
    readings = defaultdict(dict)
    metadata = {}
    raw = []
    table(report, "file2_source_readings", ["donor", "dose_uM", "reading"], raw)
    for row, values in worksheet(archive, FILE2, SHEET2, HEAD2):
        donor, status, dose, drug, _, _, _, age, label, value = values
        key = identity(donor, dose, status, f"File 2 row {row}")
        require(label in READINGS and label not in readings[key],
                f"Unexpected or duplicate reading for {key} at File 2 row {row}: {label}")
        require(isinstance(drug, str) and drug.strip(), f"Missing statin at File 2 row {row}")
        info = {"statin": drug, "file2_age_years": integer(age, f"age in File 2 row {row}"),
                "status": status}
        require(metadata.setdefault(key, info) == info, f"Inconsistent File 2 metadata for {key}")
        record = {"donor": key[0], "dose_uM": key[1], "reading": label, "file2_row": row,
                  "force_mN": numeric(value, f"File 2 row {row}")}
        raw.append(record)
        readings[key][label] = record
    return readings, metadata


def force_checks(archive, report, grid, paired, full):
    readings, metadata = file2_readings(archive, report)
    roster = sorted({key[0] for key in readings})
    expected = set(PAIRED) | {d for d, _ in ONE_SIDED} | FORCE_ONLY
    require(set(roster) == expected and all((d, c) in readings for d in roster for c in DOSES),
            f"File 2 roster disagrees with registration: {sorted(readings)}")
    for d in roster:
        require(metadata[d, 0] == metadata[d, 5], f"File 2 identity differs across doses for {d}")
    for key, row in grid.items():
        require(row["status"] == metadata[key]["status"], f"Donor.Type disagrees across files at {key}")
    age_ids = {d for d in PAIRED if metadata[d, 0]["file2_age_years"] >= 65}
    require(age_ids == set(OLDER) and metadata[117, 0]["file2_age_years"] == 64,
            f"File 2 older cohort mismatch: {sorted(age_ids)}")
    table(report, "changes_by_statin", ["statin", "donor"], sorted(
        [{**r, **metadata[r["donor"], 0]} for r in paired], key=lambda r: (r["statin"], r["donor"])))

    paired_ids = {r["donor"] for r in paired}
    inventory = [{"donor": d, **metadata[d, 0], "file3_doses_uM": [c for c in DOSES if (d, c) in grid],
                  "complete_primary_pair": d in paired_ids} for d in roster]
    table(report, "microscopy_availability", ["donor"], inventory)
    unknown = sorted(set(roster) - paired_ids)
    tp = full["TP"]
    table(report, "all_force_donors_joint_loss_bounds", [], [{
        "n_force_donors": len(roster), "observed_pairs": len(paired), "observed_joint_loss": tp,
        "incomplete_donors": unknown, "unknown_count": len(unknown), "lower_count": tp,
        "upper_count": tp + len(unknown), "lower_fraction": Fraction(tp, len(roster)),
        "upper_fraction": Fraction(tp + len(unknown), len(roster)),
        "meaning": "Finite missingness bounds using only complete pairs; no sampling assumption."}])

    observed = {}
    means = {}
    condition_rows = []
    table(report, "file2_condition_means", ["donor", "dose_uM"], condition_rows)
    for key, slots in sorted(readings.items()):
        kept = {label: r["force_mN"] for label, r in slots.items() if r["force_mN"] is not None}
        observed[key] = kept
        means[key] = mean(kept.values()) if kept else None
        image = grid.get(key)
        published = image["force_mN"] if image else None
        difference = None if published is None or not kept else means[key] - published
        condition_rows.append({"donor": key[0], "dose_uM": key[1], "n_available": len(kept),
                               "absent_reading_rows": [s for s in READINGS if s not in slots],
                               "blank_readings": [s for s in slots if s not in kept],
                               "file2_mean_mN": means[key], "file3_row": image["file3_row"] if image else None,
                               "file3_force_mN": published, "file2_minus_file3_mN": difference})
    by_donor = {r["donor"]: r for r in paired}
    donor_comparisons, deletions = [], []
    table(report, "file2_donor_directions", ["donor"], donor_comparisons)
    table(report, "file2_single_reading_omission", ["donor", "dose_uM", "omitted_reading"], deletions)
    for donor in PAIRED:
        a, b = (means[donor, c] for c in DOSES)
        baseline = b - a if a is not None and b is not None else None
        primary = by_donor[donor]["delta_force_mN"]
        trials = []
        if baseline is not None:
            for dose in DOSES:
                key = donor, dose
                arm = observed[key]
                if len(arm) < 2:
                    continue
                for label in sorted(arm):
                    reduced = mean(v for s, v in arm.items() if s != label)
                    delta = b - reduced if dose == 0 else reduced - a
                    trials.append({"donor": donor, "dose_uM": dose, "omitted_reading": label,
                                   "file2_row": readings[key][label]["file2_row"],
                                   "n_arm_remaining": len(arm) - 1, "reduced_arm_mean_mN": reduced,
                                   "delta_force_mN": delta, "direction": direction(delta),
                                   "strict_fall_call_changed": (delta < 0) != (baseline < 0),
                                   "three_way_direction_changed": direction(delta) != direction(baseline)})
        deletions.extend(trials)
        donor_comparisons.append({
            "donor": donor, "file2_delta_force_mN": baseline,
            "file3_delta_force_mN": primary, "file2_direction": direction(baseline) if baseline is not None else None,
            "file3_direction": direction(primary),
            "discordant_fall_call": ((baseline < 0) != (primary < 0)) if baseline is not None else None,
            "discordant_three_way_direction": direction(baseline) != direction(primary) if baseline is not None else None,
            "n_single_omissions": len(trials),
            "any_omission_flips_fall_call": any(t["strict_fall_call_changed"] for t in trials) if trials else None,
            "any_omission_changes_direction": any(t["three_way_direction_changed"] for t in trials) if trials else None})
    mean_checks = []
    for label, keys in (("all_file3_rows", grid), ("registered_pairs", {(d, c) for d in PAIRED for c in DOSES})):
        differences = [r["file2_minus_file3_mN"] for r in condition_rows
                       if (r["donor"], r["dose_uM"]) in keys and r["file2_minus_file3_mN"] is not None]
        mean_checks.append({"cohort": label, "n_conditions": len(keys), "n_comparable": len(differences),
                            "comparison_tolerance_mN": 1e-12,
                            "n_within_tolerance": sum(abs(value) <= Fraction(1, 10**12) for value in differences),
                            "n_outside_tolerance": sum(abs(value) > Fraction(1, 10**12) for value in differences)})
    table(report, "file2_mean_agreement", ["cohort"], mean_checks)
    table(report, "file2_robustness_summary", [], [{
        "denominator": "registered paired donors", "n": len(paired_ids),
        "n_compared": sum(r["discordant_fall_call"] is not None for r in donor_comparisons),
        **{field + "_donors": [r["donor"] for r in donor_comparisons if r[field]]
           for field in ("discordant_fall_call", "discordant_three_way_direction",
                         "any_omission_flips_fall_call", "any_omission_changes_direction")},
        "untestable_omission_donors": [r["donor"] for r in donor_comparisons
                                       if not r["n_single_omissions"]],
        "mean_discrepancy_provenance": "Unresolved where values differ; File 3 remains primary."}])
    require(all(means[d, c] is not None for d in paired_ids for c in DOSES),
            "Some paired donors lack a numeric File 2 arm; see file2_condition_means")


def run(report):
    source = nas_path(Path(os.environ.get("BUNDLE185_SOURCE", BATCH / "storage" / "source" / SOURCE_NAME)))
    raw_zip = source.read_bytes()
    digest = hashlib.sha256(raw_zip).hexdigest()
    report["source"].update(path=str(source), bytes=len(raw_zip), observed_sha256=digest)
    require(digest == SHA256, f"Source SHA-256 mismatch: expected {SHA256}, observed {digest}")
    with ZipFile(BytesIO(raw_zip)) as archive:
        grid, paired = changes_image(archive, report)
        full = finite_comparison(report, paired)
        diagnostics = (
            ("accuracy_interval", accuracy_interval, (report, full)),
            ("fragmentation", fragmentation, (report, paired)),
            ("file2", force_checks, (archive, report, grid, paired, full)),
        )
        for name, procedure, args in diagnostics:
            try:
                procedure(*args)
            except Exception as exc:
                report["errors"].append(f"{name}: {type(exc).__name__}: {exc}")


def json_number(value):
    if isinstance(value, Fraction):
        return int(value) if value.denominator == 1 else float(value)
    raise TypeError(f"Unexpected JSON type: {type(value)}")


def main():
    from importlib.metadata import version

    output = nas_path(Path(os.environ["BUNDLE185_OUTPUT"]))
    output.mkdir(parents=True, exist_ok=True)
    success, failure = output / "results.json", output / "exp_185_verify.failed.json"
    require(not any(p.exists() for p in (success, failure)), f"Use a fresh verifier result directory: {output}")
    report = {
        "registration": "05103458bee02298793fa1dc9404f5d6d5d489f2, experiments/batch_185/brief.md and design.yaml",
        "source": {"study_doi": "10.1371/journal.pone.0242422", "s1_doi": "10.1371/journal.pone.0242422.s001",
                   "expected_sha256": SHA256, "file2": [FILE2, SHEET2, list(HEAD2)],
                   "file3": [FILE3, SHEET3, list(HEAD3)]},
        "methods": {
            "software": {"python": platform.python_version(), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
            "contrast": "5 minus 0 uM within donor. Source deltas and available-reading means use exact rational arithmetic.",
            "classification": "Force fall predicts striation fall; ties are no fall. The better constant is refitted per roster.",
            "counts": "K counts correct calls, L counts striation losses, B is the better constant's correct count. Gain is K minus B.",
            "morphology": "Striation uses all nuclei. The fragmentation ratio uses only nuclei in fragmented fibres.",
            "rank_and_interval": "Average ranks for tied changes. Equal-tailed exact binomial interval for accuracy.",
            "age": "File 2 age and the S7 roster frozen in fields.md at 0510345. Donor 117 is 65 in S7 (10.1371/journal.pone.0242422.s008).",
            "robustness": "File 2 available-reading means; delete one reading from one dose, retaining the opposite arm.",
            "comparison": "Independent source reconstruction. Join tables by name and key_columns; null denotes unavailable or undefined.",
            "replication": "One deterministic release, no random seeds or hypothesis tests."},
        "limitations": [
            "The donor is the unit. Clinical case-control matching may induce dependence; generalization is unverified.",
            "File 3 has condition summaries without source image counts, raw numerators/denominators or image-to-force-bundle IDs.",
            "Separate bundles, field selection and technical readings cannot establish individual microscopy precision.",
            "The finite comparison measures exposure; clinical outcomes, withdrawal and recovery are unmeasured."],
        "primary_decision": "uninterpretable", "comparison_tables": [], "errors": [],
    }
    try:
        run(report)
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    try:
        report["methods"]["software"]["scipy"] = version("scipy")
    except ModuleNotFoundError:
        report["methods"]["software"]["scipy"] = None
    report["status"] = "failed" if report["errors"] else "completed"
    destination = failure if report["errors"] else success
    with tempfile.NamedTemporaryFile("w", dir=output, prefix=".verify-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump({KEY: report}, handle, allow_nan=False, default=json_number, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(destination)
    if report["errors"]:
        for message in report["errors"]:
            print(message, file=sys.stderr)
        print(f"Partial verification record: {destination}", file=sys.stderr)
        return 1
    print(f"Independent verification tables: {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
