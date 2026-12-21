#!/usr/bin/env python3
"""Paired JUNB RNA measurements in GSE211204, registered.
"""
import sys

# Native local workers must not write import caches, including before the mount check.
sys.dont_write_bytecode = True

import hashlib
import json
import math
import os
import platform
import shlex
import statistics
import subprocess
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

BATCH = Path(__file__).resolve().parent
REPO = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
EXP = "exp_138_paired_junb"
PIN = "e22ce1833af35798562f4bf52248f037360c82e5"
CPM_SCALE = 1_000_000
CPM_FLOOR = 1  # F137_54 and batch_138/brief.md: verify the qualified roster.
CONFIDENCE = 0.95  # batch_138/brief.md, MEASUREMENT


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def production_path():
    dev = NAS.stat().st_dev
    device = f"{os.major(dev)}:{os.minor(dev)}"
    entries = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    require(any(e[2] == device and e[4] == str(NAS) and e[e.index("-") + 1] == "cifs"
                for e in entries), f"{NAS} is not a mounted CIFS filesystem")
    storage = (BATCH / "storage").resolve(strict=True)
    require(storage == (REPO / "data/runs/iteration_138").resolve(strict=True)
            and storage.is_relative_to(NAS) and storage.stat().st_dev == dev, "incorrect batch storage")
    root = storage / "production"
    out = root / "experiments/batch_138/results.json"
    require(os.environ.get("CLAUDE_PROJECT_DIR") == str(root)
            and out.parent.resolve(strict=True) == out.parent and out.parent.stat().st_dev == dev
            and not out.is_symlink(), f"expected native output under the real CIFS production root {root}")
    return out


def checkpoint(out, record):
    encoded = json.dumps({EXP: record}, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=out.parent, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)


def registered_inputs(record):
    import yaml

    documents = {}
    for name in ("design.yaml", "brief.md"):
        path = BATCH / name
        registered = subprocess.check_output(["git", "-C", str(REPO), "show", f"{PIN}:{path.relative_to(REPO)}"])
        require(path.read_bytes() == registered, f"{name} differs from registration {PIN}")
        documents[name] = registered
    design = yaml.safe_load(documents["design.yaml"])
    record.update(registration=PIN, design=design, hypothesis=design["hypothesis"], inputs={})
    require(design["experiment"] == EXP and set(design["inputs"]) == {"family.soft.gz", "counts.txt.gz"},
            "unexpected registered experiment or input list")
    blobs = {}
    for name, expected in design["inputs"].items():
        path = (REPO / design["source_directory"] / name).resolve(strict=True)
        require(path.is_relative_to(NAS) and path.stat().st_dev == NAS.stat().st_dev, f"input outside NAS: {path}")
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        record["inputs"][name] = {"path": str(path), "bytes": len(data), "expected_sha256": expected, "sha256": actual}
        require(actual == expected, f"SHA-256 mismatch for {name}")
        blobs[name] = data
    return design, blobs


def load_cohort(design, blobs, record):
    from experiments.batch_137.measure import matrix_data, registry, roster, row_keys

    expected = design["roster"]
    visits = [*design["primary"]["visits"], "AR"]
    libraries = registry(blobs["family.soft.gz"], visits)["libraries"]
    expected_visits = {v: expected[v] for v in visits}
    by, details = roster(libraries, visits, {**expected_visits, "no_AR": expected["missing_AR"],
                                             "complete_triplets": design["recovery"]["complete_people"]})
    record["roster"] = details
    # Frozen SOFT specimen titles give Subj_1 through Subj_11, one sample per observed visit.
    people = {f"Subj_{i}" for i in range(1, expected["baseline"] + 1)}
    require(set(by) == people and details["matches_prediction"]
            and len(libraries) == sum(expected_visits.values()), "unexpected GSE211204 participant/visit roster")
    for subject, samples in by.items():
        wanted = set(visits) - ({"AR"} if subject in expected["missing_AR"] else set())
        require(set(samples) == wanted, f"incorrect visits for {subject}: {samples}")

    qc = {}
    counts = matrix_data(blobs["counts.txt.gz"], qc)
    require(set(counts.columns) == set(libraries), "matrix columns and SOFT library labels disagree")
    require(all(math.isfinite(x) and x > 0 for x in qc["library_sums"].values()), "invalid all-row library sum")
    require(qc["fractional_entries"] > 0, "registered fractional expected-count matrix has no fractional entries")
    record["matrix"] = qc
    gene = design["gene"]
    keys = row_keys(counts.index)
    matches = keys[keys.stable_id == gene["ensembl"]]
    require(len(matches) == 1 and matches.iloc[0].symbol == gene["symbol"],
            f"expected exactly one stable-ID row with the registered symbol: {gene}")
    row = matches.iloc[0].key
    record["target"] = {**gene, "submitted_row_key": row}
    cpm = {}
    samples = {}
    for lab, specimen in libraries.items():
        count = float(counts.at[row, lab])
        total = qc["library_sums"][lab]
        fraction = count / total
        require(math.isfinite(fraction) and 0 <= fraction <= 1, f"invalid JUNB RNA fraction in {lab}")
        cpm[lab] = fraction * CPM_SCALE
        samples[lab] = {"subject": specimen["subject"], "visit": specimen["visit"], "gsm": specimen["gsm"],
                        "expected_count": count, "all_row_expected_count_sum": total, "cpm": cpm[lab],
                        "count_gt_0": count > 0, "cpm_ge_1": cpm[lab] >= CPM_FLOOR}
    record["libraries"] = samples
    return by, counts, row, cpm


def direction(value):
    return "increase" if value > 0 else "decrease" if value < 0 else "zero"


def magnitude(interval, margins):
    # log2 applied to each registered ratio also retains equality at the reciprocal boundary.
    low, high = map(math.log2, margins)
    lower, upper = interval
    if lower >= high:
        return "material_increase"
    if upper <= low:
        return "material_decrease"
    if low < lower and upper < high:
        return "material_shift_excluded"
    return "inconclusive"


def paired(by, people, visits, values, unit, design, *, recovery=False, primary=False):
    from scipy.stats import binom

    before, after = visits
    margins = design["primary"]["fold_margins"]
    pairs, logs, differences, ratios = {}, [], [], []
    for s in people:
        base_lab, end_lab = by[s][before], by[s][after]
        base, end = values[base_lab], values[end_lab]
        require(all(math.isfinite(x) and x > 0 for x in (base, end)), f"invalid {unit} in {s} {visits}")
        if unit == "CPM":
            require(min(base, end) >= CPM_FLOOR, f"{s} below the qualified 1 CPM floor in {visits}")
        ratio = end / base
        change = math.log2(ratio)
        delta = end - base
        require(all(map(math.isfinite, (ratio, change, delta))), f"nonfinite paired change for {s}")
        pairs[s] = {"before_library": base_lab, "after_library": end_lab, "before": base, "after": end,
                    "ratio": ratio, "log2_ratio": change, "additive_change": delta}
        logs.append(change)
        differences.append(delta)
        ratios.append(ratio)

    n = len(people)
    ranks = design["recovery" if recovery else "primary"]["order_ranks"]
    k = max(i for i in range(1, (n + 1) // 2 + 1) if 1 - 2 * binom.cdf(i - 1, n, 0.5) >= CONFIDENCE)
    coverage = float(1 - 2 * binom.cdf(k - 1, n, 0.5))
    require([k, n - k + 1] == ranks and CONFIDENCE <= coverage <= 1, "unexpected interval ranks or coverage")

    def estimate(x):
        ordered = sorted(x)
        mid = statistics.median(ordered)
        lo, hi = ordered[k - 1], ordered[n - k]
        require(lo <= mid <= hi, "order interval does not contain the median")
        return {"median": mid, "interval": [lo, hi]}

    log_effect, absolute = estimate(logs), estimate(differences)
    lo, hi = log_effect["interval"]
    fold = 2 ** log_effect["median"]
    fold_limits = [2 ** lo, 2 ** hi]
    positive = sum(v > 0 for v in logs)
    negative = sum(v < 0 for v in logs)
    result = {"before_visit": before, "after_visit": after, "unit": unit, "n_people": n, "people": pairs,
              "order_ranks_one_based": ranks, "nominal_coverage": CONFIDENCE,
              "continuous_binomial_reference_coverage": coverage, "log2_fold": log_effect,
              "additive_change": absolute, "fold": {"median": fold, "interval": fold_limits},
              "percent_change": {"median": 100 * (fold - 1), "interval": [100 * (v - 1) for v in fold_limits]},
              "signs": {"positive": positive, "negative": negative, "ties": n - positive - negative},
              "point_direction": direction(log_effect["median"]),
              "interval_direction": "increase" if lo > 0 else "decrease" if hi < 0 else "includes_zero",
              "ratios_at_or_below_lower_margin": sum(r <= margins[0] for r in ratios),
              "ratios_at_or_above_upper_margin": sum(r >= margins[1] for r in ratios)}
    if not recovery:
        result["magnitude_class"] = magnitude([lo, hi], margins)
    if primary:
        result["two_sided_sign_p"] = min(1.0, float(2 * binom.sf(max(positive, negative) - 1, n, 0.5)))
    return result


def normalized(design, by, counts, row):
    import numpy as np
    from pydeseq2.preprocessing import deseq2_norm_fit, deseq2_norm_transform

    visits = design["primary"]["visits"]
    labels = [by[s][visit] for s in by for visit in visits]
    samples = counts.loc[:, labels].to_numpy().T
    means, use = deseq2_norm_fit(samples)
    require(use.any() and np.array_equal(use, (samples > 0).all(axis=0)), "invalid positive-gene reference")
    norm, factors = deseq2_norm_transform(samples, means, use)
    require(np.isfinite(factors).all() and (factors > 0).all(), "invalid PyDESeq2 size factors")
    target = dict(zip(labels, norm[:, counts.index.get_loc(row)].tolist(), strict=True))
    estimate = paired(by, list(by), visits, target, "RSEM expected counts divided by size factor", design)
    return {**estimate, "reference_gene_count": int(use.sum()),
            "size_factors": dict(zip(labels, factors.tolist(), strict=True)),
            "interval_scope": "descriptive order-statistic envelope; the 22 libraries share a fitted reference"}


def leave_one_out(primary):
    deltas = {s: pair["log2_ratio"] for s, pair in primary["people"].items()}
    center = primary["log2_fold"]["median"]
    omitted = {s: statistics.median(x for person, x in deltas.items() if person != s) for s in deltas}
    return {"unit": "median within-person log2 CPM ratio", "by_omitted_participant": omitted,
            "range": [min(omitted.values()), max(omitted.values())],
            "point_sign_changed": any(direction(x) != direction(center) for x in omitted.values()),
            "point_sign_reversed": any(x * center < 0 for x in omitted.values())}


def main():
    out = production_path()  # Before scientific imports, caches, or any checkpoint.
    sys.path.insert(0, str(REPO))  # Native dispatch runs this as a file, not a package module.
    primary_key, norm_key, loo_key = "primary_cpm", "median_of_ratios", "leave_one_out_cpm"
    record = {"id": EXP, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "runs": 1, "seeds": [], "across_seed_sd": None, "arms": {}, "errors": {},
              "sensitivity": {"normalization": "unassessed", "single_deletion": "unassessed"}}

    def arm(name, calculate, *args, **kwargs):
        try:
            result = calculate(*args, **kwargs)
            record["arms"][name] = {"status": "completed", **result}
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            record["errors"][name] = reason
            record["arms"][name] = {"status": "failed", "error": reason}
            print(f"{name}: {reason}", file=sys.stderr, flush=True)
            result = None
        checkpoint(out, record)
        return result

    try:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        command = ["python3", "tools/dispatch.py", "run", str((BATCH / "measure.py").relative_to(REPO)),
                   "--cpu", "1", "--output-dir", "experiments/batch_138/storage/production/experiments/batch_138"]
        record["environment"] = {
            "python": sys.version, "platform": platform.platform(), "provider": "local", "cpu_requested": 1,
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "gpu": "unused", "cuda": "unused",
            "run_policy": "one deterministic run; no random seeds or across-run SD",
            "worker_command": shlex.join([sys.executable, *sys.argv]),
            "registered_dispatch": f"CLAUDE_PROJECT_DIR={shlex.quote(str(out.parents[2]))} {shlex.join(command)}",
            "output": str(out), "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "versions": {}}
        for package in ("numpy", "pandas", "scipy", "PyYAML", "pydeseq2"):
            try:
                record["environment"]["versions"][package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                record["environment"]["versions"][package] = "not installed"
        design, blobs = registered_inputs(record)
        by, counts, row, cpm = load_cohort(design, blobs, record)
        visits = design["primary"]["visits"]
        complete = [s for s in by if "AR" in by[s]]
        record["recovery_cpm_triplets"] = {s: {v: cpm[lab] for v, lab in by[s].items()} for s in complete}
        record["scope"] = {"unit": "one person, paired observed biopsies",
                           "cpm": "JUNB expected counts per million expected counts across all deposited rows",
                           "primary_inference": "population inference assumes independent representative people; "
                                                "continuous differences give the stated reference coverage",
                           "recovery": "descriptive, conditional on observed triplets"}
        checkpoint(out, record)
        primary = arm(primary_key, paired, by, list(by), visits, cpm, "CPM", design, primary=True)
        for before, after in design["recovery"]["comparisons"]:
            arm(f"completers_{after}_vs_{before}", paired, by, complete, [before, after], cpm, "CPM",
                design, recovery=True)
        deletion = arm(loo_key, leave_one_out, primary) if primary is not None else None
        if primary is None:
            record["arms"][loo_key] = {"status": "unassessed", "reason": "primary CPM arm failed"}
        alternative = arm(norm_key, normalized, design, by, counts, row)
        sensitivity = record["sensitivity"]
        if primary is not None and alternative is not None:
            a, b = primary["log2_fold"]["median"], alternative["log2_fold"]["median"]
            sensitivity["normalization"] = {
                "point_sign_changed": direction(a) != direction(b), "point_sign_reversed": a * b < 0,
                "cpm_magnitude_class": primary["magnitude_class"],
                "size_factor_magnitude_class": alternative["magnitude_class"],
                "magnitude_class_changed": primary["magnitude_class"] != alternative["magnitude_class"]}
        if deletion is not None:
            sensitivity["single_deletion"] = {k: deletion[k] for k in ("point_sign_changed", "point_sign_reversed")}
        checks = [item["point_sign_reversed"] for item in sensitivity.values() if isinstance(item, dict)]
        sensitivity["interpretation_stability"] = ("unstable" if any(checks) else
                                                    "stable" if len(checks) == 2 else "unassessed")
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["experiment"] = f"{type(exc).__name__}: {exc}"
        print(record["errors"]["experiment"], file=sys.stderr, flush=True)
    if record["errors"]:
        completed = any(a["status"] == "completed" for a in record["arms"].values())
        record["status"] = "partial_failure" if completed else "failed"
    else:
        record["status"] = "completed"
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint(out, record)
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
