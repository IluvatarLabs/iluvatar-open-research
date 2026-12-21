#!/usr/bin/env python3
"""H115A, Kanugovi Figure 3E/F. Run via dispatch with --output-dir experiments/batch_115/run."""
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from statistics import mean

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
INPUTS = ROOT / "data/runs/iteration_115/inputs"
REGISTRATION = "583ee34839c702e82348f059ae892cde3d049458"
EXPERIMENT = "exp_115_human_fap"
# design.yaml at REGISTRATION supplies reader order, arms, genes, ticks, counts and allowances.
READERS = ("reader1", "reader2")  # primary, verification
ARMS = ("control", "c1q")  # annotation schema fixes bar order by the published legend
GENES = ("COL1A1", "COL3A1", "COL4A1", "TIMP2", "TIMP3", "MMP14")
F_ALLOWANCE = Fraction(1)
E_ALLOWANCE = Fraction(1, 10)
HEIGHT = 3159  # pinned native 4033 x 3159 JPEG, zero-based rows from the top


def mounted(path):
    """Archival analysis module."""
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(NAS):
        raise OSError(f"Outside NAS: {resolved}")
    mounts = subprocess.check_output(["findmnt", "-rnT", str(resolved), "-o", "TARGET,FSTYPE"], text=True)
    if f"{NAS} cifs" not in mounts.splitlines():
        raise OSError(f"Missing CIFS mount for {resolved}")
    return resolved


def field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else None


def rows(raw, count):
    # With the wrong number of marks, the prescribed positions cannot be assigned.
    return raw if isinstance(raw, list) and len(raw) == count else [None] * count


def pixel(y):
    return type(y) in (int, Fraction) and 0 <= y <= HEIGHT - 1


def calibration(panel, top):
    zero_y, top_y = rows(field(panel, "axis_y"), 2)
    valid = pixel(zero_y) and pixel(top_y) and zero_y > top_y
    return dict(zero_y=zero_y if pixel(zero_y) else None, top_y=top_y if pixel(top_y) else None,
                top_value=top, units_per_pixel=Fraction(top, zero_y - top_y) if valid else None,
                qualified=valid)


def convert(y, axis):
    if axis["qualified"] and pixel(y):
        return (axis["zero_y"] - y) * axis["units_per_pixel"]
    return None


def bar_values(raw, axis):
    return {arm: convert(y, axis) for arm, y in zip(ARMS, rows(raw, 2))}


def estimate(value, allowance):
    return dict(value=value, sensitivity_range=[value - allowance, value + allowance])


def check(a, b, allowance):
    if a is None or b is None:
        return dict(status="unavailable", absolute_disagreement=None)
    delta = abs(a - b)
    return dict(status="agreed" if delta <= allowance else "disputed", absolute_disagreement=delta)


def read_f(panel, axis):
    bars = bar_values(field(panel, "bars"), axis)
    issues = [] if axis["qualified"] else ["Unusable F axis calibration"]
    converted, points, means, offsets = {}, {}, {}, {}
    repeated = {}
    for arm in ARMS:
        raw = field(field(panel, "points"), arm)
        values = [convert(y, axis) for y in rows(raw, 3)]
        converted[arm] = values
        # An unreadable point has unknown rank. Keep every raw row in the hashed reader file.
        points[arm] = sorted(values) if None not in values else None
        means[arm] = mean(values) if points[arm] is not None else None
        repeated[arm] = sorted({y for y in rows(raw, 3) if pixel(y) and raw.count(y) > 1})
        if points[arm] is None:
            issues.append(f"{arm}: three readable circle centers required")
        if bars[arm] is None:
            issues.append(f"{arm}: displayed bar unavailable")
        offset = None if means[arm] is None or bars[arm] is None else means[arm] - bars[arm]
        offsets[arm] = offset
        if offset is not None and abs(offset) > 2 * F_ALLOWANCE:
            issues.append(f"{arm}: point mean differs from displayed bar by more than 2 percentage points")
    return dict(displayed_means=bars, points_in_annotation_order=converted, sorted_points=points, point_means=means,
                point_mean_minus_displayed=offsets, repeated_point_rows=repeated,
                qualified=not issues, issues=issues)


def panel_f(readings):
    primary, verifier = (readings[r] for r in READERS)
    comparisons = {}
    for arm in ARMS:
        comparisons[f"{arm}_bar"] = check(primary["displayed_means"][arm], verifier["displayed_means"][arm],
                                          F_ALLOWANCE)
        left, right = (r["sorted_points"][arm] for r in (primary, verifier))
        for i in range(3):
            comparisons[f"{arm}_rank_{i + 1}"] = check(left[i] if left else None, right[i] if right else None,
                                                       F_ALLOWANCE)
    qualified = all(r["qualified"] for r in readings.values()) and all(
        c["status"] == "agreed" for c in comparisons.values())
    out = dict(units="percent (differences in percentage points)", readings=readings,
               cross_read=comparisons, qualified=qualified, pattern="UNINTERPRETABLE",
               decision="INCONCLUSIVE", estimates_by_reader=None)
    if qualified:
        estimates = {}
        for reader, reading in readings.items():
            points, means, bars = (reading[k] for k in ("sorted_points", "point_means", "displayed_means"))
            estimates[reader] = dict(
                point_means={arm: estimate(means[arm], F_ALLOWANCE) for arm in ARMS},
                point_mean_difference=estimate(means["c1q"] - means["control"], 2 * F_ALLOWANCE),
                displayed_mean_difference=estimate(bars["c1q"] - bars["control"], 2 * F_ALLOWANCE),
                minimum_c1q_minus_maximum_control=estimate(points["c1q"][0] - points["control"][-1], 2 * F_ALLOWANCE))
        lower, upper = estimates[READERS[0]]["minimum_c1q_minus_maximum_control"]["sensitivity_range"]
        pattern = "POSITIVE" if lower > 0 else "NEGATIVE" if upper <= 0 else "UNRESOLVED"
        out.update(estimates_by_reader=estimates, pattern=pattern,
                   decision={"POSITIVE": "SUPPORTED", "NEGATIVE": "REFUTED", "UNRESOLVED": "INCONCLUSIVE"}[pattern])
    return out


def gene_e(readings):
    primary, verifier = (readings[r] for r in READERS)
    checks = {arm: check(primary[arm], verifier[arm], E_ALLOWANCE) for arm in ARMS}
    means = {arm: estimate(primary[arm], E_ALLOWANCE) if checks[arm]["status"] == "agreed" else None
             for arm in ARMS}
    qualified = all(value is not None for value in means.values())
    contrasts = {reader: estimate(bars["c1q"] - bars["control"], 2 * E_ALLOWANCE)
                 for reader, bars in readings.items()} if qualified else None
    return dict(units="fold-change units", reader_displayed_means=readings, cross_read=checks,
                qualified=qualified, displayed_means=means, c1q_minus_control_by_reader=contrasts)


def measure(exp):
    manifest = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", f"{REGISTRATION}:experiments/batch_115/inputs.sha256"], text=True)
    for line in manifest.splitlines():
        expected, relative = line.split(maxsplit=1)
        path = mounted(ROOT / relative)
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        exp["sources"][path.name] = dict(path=relative, sha256=actual, expected_sha256=expected)
        if actual != expected:
            exp["qualification_failures"].append(f"{relative}: SHA-256 mismatch")
    if exp["qualification_failures"]:
        return

    figure_hash = exp["sources"]["figure.jpg"]["sha256"]
    f_reads = {}
    e_reads = {gene: {} for gene in GENES}
    for reader in READERS:
        path = INPUTS / f"{reader}.json"
        record = exp["readers"][reader] = dict(path=str(path.relative_to(ROOT)))
        annotation = {}
        try:
            data = mounted(path).read_bytes()
            record["sha256"] = hashlib.sha256(data).hexdigest()
            obj = json.loads(data, parse_float=Fraction)
            if field(obj, "reader") != reader or field(obj, "figure_sha256") != figure_hash:
                raise ValueError("Reader label or native figure SHA-256 mismatch")
            annotation = obj
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            exp["qualification_failures"].append(f"{reader}: {record['error']}")
            if isinstance(exc, (OSError, subprocess.CalledProcessError)):
                exp["errors"].append(f"{reader}: {record['error']}")
        f_panel, e_panel = (field(annotation, p) for p in ("F", "E"))
        f_axis, e_axis = calibration(f_panel, 30), calibration(e_panel, 6)
        record["calibration"] = dict(F=f_axis, E=e_axis)
        f_reads[reader] = read_f(f_panel, f_axis)
        for gene in GENES:
            e_reads[gene][reader] = bar_values(field(field(e_panel, "bars"), gene), e_axis)

    exp["F"] = panel_f(f_reads)
    exp["E"] = {gene: gene_e(readings) for gene, readings in e_reads.items()}
    exp.update(pattern=exp["F"]["pattern"], decision=exp["F"]["decision"])
    if exp["F"]["qualified"]:
        exp["status"] = "completed" if all(g["qualified"] for g in exp["E"].values()) else "partial"


def main():
    directory = mounted(BATCH / "run")
    destination = directory / "results.json"
    exp = dict(experiment=EXPERIMENT, hypothesis="H115A", registration=REGISTRATION, artifact=str(destination),
               status="uninterpretable", pattern="UNINTERPRETABLE", decision="INCONCLUSIVE",
               sources={}, readers={}, F=None, E={}, qualification_failures=[], errors=[],
               primary_reader=READERS[0], verification_reader=READERS[1],
               read_allowances=dict(F_percentage_points=F_ALLOWANCE, E_fold_change_units=E_ALLOWANCE),
               limitations=[
                   "Read-off ranges describe raster sensitivity only. An upper gap bound of zero permits a tie.",
                   "Repeated y rows can belong to horizontally distinct marks. Readers encode unresolved marks as null.",
                   "Reader 2 checks the same figure. Three F marks per arm and six E mean contrasts are descriptive.",
                   "Donor identities, treatment pairing, cross-assay linkage and cell-count denominators are unknown.",
                   "E reports normalized expression. These panels supply no age-specific, repair or population estimate.",
               ],
               environment=dict(python=sys.version, platform=platform.platform(), libraries="Python standard library",
                                command=shlex.join([sys.executable, *sys.argv]), cwd=os.getcwd(), compute="local CPU",
                                gpu_used=None, cuda_used=None, runs=1, seeds=[], randomness="deterministic",
                                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    try:
        measure(exp)
    except (OSError, subprocess.CalledProcessError) as exc:
        exp["errors"].append(f"{type(exc).__name__}: {exc}")
    if exp["errors"]:
        exp["status"] = "failed"
    # The dispatcher reads results.json on this volume and the final JSON object on stdout.
    fd, tmp = tempfile.mkstemp(prefix=".results.", suffix=".tmp", dir=mounted(directory))
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump({"status": exp["status"], EXPERIMENT: exp}, stream, indent=2, default=float, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, destination)
    finally:
        Path(tmp).unlink(missing_ok=True)
    metrics = {k: exp[k] for k in ("status", "pattern", "decision", "qualification_failures", "errors")}
    metrics["qualified_E_genes"] = [gene for gene, record in exp["E"].items() if record["qualified"]]
    print(json.dumps(metrics))
    return int(bool(exp["errors"]))


if __name__ == "__main__":
    sys.exit(main())
