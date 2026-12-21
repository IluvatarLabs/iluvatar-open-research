"""Bound disagreement between the registered functional and nonfunctional criteria."""
from fractions import Fraction
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import yaml


BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
EXPERIMENT = "exp_171_label_disagreement"
# Each registered JSON contains a particular completed experiment used by this analysis.
SOURCES = {
    "experiments/batch_168/results.json": "exp_168_function_agreement",
    "experiments/batch_169/results.json": "exp_169_joint_recovery",
    "experiments/batch_170/results.json": "exp_170_joint_response",
}
STATES = {"met": (True,), "failed": (False,), "unknown": (False, True)}


def require_keys(table, expected, where):
    if not isinstance(table, dict):
        raise ValueError(f"{where}: expected a mapping")
    missing = set(expected) - table.keys()
    extra = table.keys() - set(expected)
    if missing or extra:
        raise ValueError(f"{where}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def count(value, where):
    if type(value) is not int or value < 0:  # JSON booleans are not counts
        raise ValueError(f"{where}: expected a nonnegative integer, got {value!r}")
    return value


def reconcile(observed, expected, where):
    if count(observed, where) != expected:
        raise ValueError(f"{where}: count {observed} differs from expected {expected}")


def vienna_cells(record):
    table = record["vienna_tri_state_patterns"]
    patterns = {
        f"sppb_gain={f},mass={m},il6={i}": (f, m, i)
        for f, m, i in product(STATES, repeat=3)
    }
    require_keys(table, patterns, "Vienna tri-state patterns")
    return [(states, count(table[key], key)) for key, states in patterns.items()]


def masters_cells(cell, label):
    table = cell["stain_pass"]
    # These fields summarize the two gait groups; they are not additional groups.
    summaries = {"risk_difference_bounds", "direction", "resolved_only_difference",
                 "resolved_only_direction", "completeness_changes_direction"}
    require_keys(table, {"gainers", "nongainers"} | summaries, label)
    cells = []
    for group, gait in (("gainers", "met"), ("nongainers", "failed")):
        row = table[group]
        where = f"{label}/{group}"
        require_keys(row, set(STATES) | {"n", "pass_rate_bounds", "resolved_only"}, where)
        counts = {stain: count(row[stain], f"{where}/{stain}") for stain in STATES}
        reconcile(row["n"], sum(counts.values()), where)
        cells.extend(((gait, stain), n) for stain, n in counts.items())
    return cells


def rooks_cells(row, where):
    patterns = {"both": ("met", "met"), "gait_only": ("met", "failed"),
                "mass_only": ("failed", "met"), "neither": ("failed", "failed")}
    require_keys(row, set(patterns) | {"n"}, where)
    return [(states, count(row[key], f"{where}/{key}")) for key, states in patterns.items()]


def liu_cells(row, where):
    table = row["eight_patterns"]
    patterns = {}
    for states in product(("met", "failed"), repeat=3):
        names = [name for name, state in zip(("chair", "smi", "il6"), states) if state == "met"]
        patterns["+".join(names) or "none"] = states
    require_keys(table, patterns, where)
    return [(states, count(table[key], f"{where}/{key}")) for key, states in patterns.items()]


def threshold_decision(lower, upper, tolerance, shared_conventions):
    """The unknown true roster and the universal claim have different quantifiers."""
    if lower > tolerance:
        actual = "supported"
    elif upper <= tolerance:
        actual = "refuted"
    else:
        actual = "unresolved"

    # Each recordwise endpoint has a witness. Vienna's witnesses need not share
    # one scoring convention. Only a crossing interval can change that decision.
    shared = "unresolved" if shared_conventions and actual == "unresolved" else (
        "supported" if lower > tolerance else "refuted"
    )
    return {
        "actual_roster_decision": actual,
        "guaranteed_above_under_recordwise_completions": lower > tolerance,
        "at_or_below_attainable_under_recordwise_completions": lower <= tolerance,
        "guarantee_with_shared_conventions": shared,
    }


def summarize(cells, n, where, tolerance, shared_conventions=False):
    reconcile(sum(size for _, size in cells), n, where)
    bounds = {name: [0, 0] for name in ("F_only", "T_only", "disagreement")}
    for states, size in cells:
        # F is the first component. T requires every other component to pass,
        # so a known failure determines T even when another component is missing.
        possible = {name: [] for name in bounds}
        for f, *components in product(*(STATES[state] for state in states)):
            t = all(components)
            possible["F_only"].append(f and not t)
            possible["T_only"].append(t and not f)
            possible["disagreement"].append(f != t)
        for name, indicators in possible.items():
            bounds[name][0] += size * min(indicators)
            bounds[name][1] += size * max(indicators)

    lower, upper = bounds["disagreement"]
    result = {"n": n}
    for name, (lo, hi) in bounds.items():
        result[name] = {"count_bounds": [lo, hi], "fraction_bounds": [lo / n, hi / n]}
    result["decision"] = threshold_decision(Fraction(lower, n), Fraction(upper, n),
                                            tolerance, shared_conventions)
    return result


def primary_summary(strata, tolerance):
    envelope = {}
    for index, name in enumerate(("minimum_lower", "minimum_upper")):
        fractions = {
            key: Fraction(row["disagreement"]["count_bounds"][index], row["n"])
            for key, row in strata.items()
        }
        minimum = min(fractions.values())
        envelope[name] = {"exact": str(minimum), "fraction": float(minimum),
                          "strata": [key for key, value in fractions.items() if value == minimum]}
    envelope["interpretation"] = (
        "For strict exceedance in every stratum, tolerances below minimum_lower are guaranteed. "
        "From minimum_lower inclusive to minimum_upper exclusive, the actual roster decision "
        "is unresolved under recordwise completions. At or above minimum_upper it is refuted."
    )
    decisions = [row["decision"] for row in strata.values()]

    def conjunction(key):
        labels = {d[key] for d in decisions}
        if "refuted" in labels:
            return "refuted"
        return "supported" if labels == {"supported"} else "unresolved"

    low_witnesses = [s for s, row in strata.items()
                     if row["decision"]["at_or_below_attainable_under_recordwise_completions"]]
    return {
        "strict_tolerance": str(tolerance),
        "actual_roster_decision": conjunction("actual_roster_decision"),
        "guaranteed_above_in_all_strata_under_recordwise_completions": not low_witnesses,
        "strata_attaining_at_or_below_under_recordwise_completions": low_witnesses,
        "guarantee_with_shared_conventions": conjunction("guarantee_with_shared_conventions"),
        "tolerance_envelope": envelope,
    }


def measure(records, design):
    rosters = design["rosters"]
    require_keys(rosters, {"vienna", "masters", "rooks_active", "rooks_placebo", "liu_AS", "liu_PLA"},
                 "registered rosters")
    for name, n in rosters.items():
        if count(n, name) == 0:
            raise ValueError(f"{name}: empty registered roster")
    threshold = design["tolerance"]
    if threshold["comparison"] != "strictly_greater":
        raise ValueError("Expected a strict reporting tolerance")
    tolerance = Fraction(threshold["numerator"], threshold["denominator"])

    training = records["exp_168_function_agreement"]
    if training["failed_sections"]:
        raise ValueError(f"Incomplete training input: {training['failed_sections']}")
    selected = training["sample_selection"]
    reconcile(selected["Vienna"]["received_as_treated"]["training"], rosters["vienna"], "Vienna training")
    strata = {"vienna": summarize(vienna_cells(training), rosters["vienna"], "vienna", tolerance,
                                  shared_conventions=True)}
    reconcile(selected["MASTERS"]["released_completers"], rosters["masters"], "MASTERS completers")
    grid = training["masters_association"]
    registered = design["masters_cells"]
    if len(registered) != 4 or len(set(registered)) != 4:
        raise ValueError("Expected four distinct registered MASTERS threshold cells")
    require_keys(grid, registered, "MASTERS threshold grid")
    primary = design["masters_primary"]
    if primary != training["cohorts"]["MASTERS"]["cell"]:
        raise ValueError("MASTERS primary cell differs between design and source")
    sensitivity = {key: summarize(masters_cells(grid[key], key), rosters["masters"], key, tolerance)
                   for key in registered}
    strata["masters"] = sensitivity[primary]

    rooks = records["exp_169_joint_recovery"]["metrics"]["cells"]
    require_keys(rooks, {"active", "placebo"}, "Rooks arms")
    for arm, row in rooks.items():
        name = f"rooks_{arm}"
        reconcile(row["n"], rosters[name], name)
        strata[name] = summarize(rooks_cells(row, name), rosters[name], name, tolerance)

    liu = records["exp_170_joint_response"]["metrics"]["arms"]
    require_keys(liu, {"AS", "PLA"}, "Liu V1 arms")
    for arm, row in liu.items():
        name = f"liu_{arm}"
        reconcile(row["n"], rosters[name], name)
        strata[name] = summarize(liu_cells(row, name), rosters[name], name, tolerance)

    return {
        "hypothesis": design["hypothesis"],
        "units": "Count and fraction of all records within each fixed stratum. Bounds are inclusive.",
        "bounds_basis": ("Recordwise completions of missing states. The bounds for Vienna can be "
                         "conservative under shared score-field or visit conventions."),
        "strata": strata,
        "masters_primary": primary,
        "masters_threshold_sensitivity": sensitivity,
        "primary": primary_summary(strata, tolerance),
    }


def require_cifs(path):
    resolved = path.resolve()
    if not resolved.is_relative_to(NAS):
        raise ValueError(f"Expected a path on the registered NAS: {resolved}")
    subprocess.run(["findmnt", "-T", str(resolved), "-t", "cifs", "-n"],
                   check=True, stdout=subprocess.DEVNULL)


def load_inputs(design, hashes):
    manifest = {}
    for line in (ROOT / design["inputs"]).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if name in manifest:
            raise ValueError(f"Duplicate manifest path: {name}")
        manifest[name] = digest
    require_keys(manifest, SOURCES, "input manifest")
    records = {}
    for name, experiment in SOURCES.items():
        path = (ROOT / name).resolve(strict=True)
        require_cifs(path)
        data = path.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        if hashes[name] != manifest[name]:
            raise ValueError(f"Input hash mismatch: {name}")
        record = json.loads(data)[experiment]
        if record.get("status") != "completed":
            raise ValueError(f"{name}: {experiment} status is {record.get('status')!r}")
        records[experiment] = record
    return records


def main():
    design = yaml.safe_load((BATCH / "design.yaml").read_text())
    if design["experiment"] != EXPERIMENT:
        raise ValueError("Registered experiment differs from this entrypoint")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve(strict=True)
    if attempt.parent != (BATCH / "storage").resolve() or not attempt.name.startswith("attempt."):
        raise ValueError("Expected a new batch-local NAS attempt directory")
    out = (attempt / design["output"]).resolve()
    require_cifs(out.parent)
    if out.exists():
        raise FileExistsError(out)
    record = {"environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "command": [sys.executable, *sys.argv], "provider": "local CPU",
                              "cores_requested": 1, "seeds": []}, "inputs": {}}
    try:
        records = load_inputs(design, record["inputs"])
        metrics = measure(records, design)
        json.dumps(metrics, allow_nan=False)
        record.update(status="completed", metrics=metrics,
                      validation={"completed_inputs": list(records), "reconciled_rosters": design["rosters"]})
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as handle:
        json.dump({EXPERIMENT: record}, handle, allow_nan=False, indent=2)
        handle.write("\n")
    os.replace(handle.name, out)
    print(EXPERIMENT, record["status"], record.get("error", ""))
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
