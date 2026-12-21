"""H192A, registered in batch_192/{brief.md,design.yaml}.
"""
from collections import Counter
from decimal import Decimal
import hashlib
from importlib.metadata import version
from itertools import product
import json
import math
import os
from pathlib import Path
import platform
import shlex
from statistics import fmean, median, stdev
import sys


EXP = "exp_192_training"
NAS = Path("<DATA_ROOT>")
BATCH = Path("experiments/batch_192")
SOURCE = BATCH / "storage/input/ERKANK~1.SAV"
SHA256 = "dd32796c86f0b6465d987f110fcbee52f9b316db48da5849dc6374ff8b66591d"
# All thresholds, arm order and published comparators below come from the registration.
ARMS = {2: "IMT", 1: "control"}
PAPER_AGE = {"IMT": (73.27, 6.61), "control": (71.67, 7.94)}
PAPER_PCT = {"IMT": {"DT": 11.68, "walk": 5.34}, "control": {"DT": -3.65, "walk": -0.89}}
ENDPOINTS = {"DT": ("DT_Pre", "DT_Post"), "walk": ("Wt_6m_pre", "Wt_6m_post")}
PROFILE = ["groups", "age", "height", "weight", *ENDPOINTS["DT"], *ENDPOINTS["walk"],
           "HU_pre", "HU_post", "physical_pre", "physical_post", "mental_pre", "Mental_post"]
RULES = {"primary_5pct": (5, 5), "strict_increase": (0, 0), "both_2.5pct": (2.5, 2.5),
         "both_10pct": (10, 10), "DT_up_walk_20_units": (0, 20), "DT_up_walk_50_units": (0, 50)}
PRIMARY = "primary_5pct"
ALPHA, MARGIN, RTOL = 0.05, 0.20, 1e-10
AGE_MIN, AGE_MAX, EXPECTED_PER_ARM = 60, 80, 15


def ratio(count, n):
    return count / n if n else None


def summary(values):
    return {"n": len(values), "mean": fmean(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None, "median": median(values) if values else None,
            "min": min(values, default=None), "max": max(values, default=None)}


def assess(pre, post, cutoff, absolute=False):
    if pre is None or post is None:
        return None
    if cutoff == 0:
        return post > pre
    if absolute:
        return post - pre >= cutoff
    gain = 100 * (post / pre - 1)
    return gain >= cutoff or math.isclose(gain, cutoff, rel_tol=RTOL, abs_tol=0)


def binary_counts(yes, no, n):
    known = yes + no
    return {"yes": yes, "no": no, "known": known, "unresolved": n - known, "roster_n": n,
            "rate_among_known": ratio(yes, known), "roster_rate_bounds": [ratio(yes, n), ratio(n - no, n)]}


def response_table(measurements, rule):
    dt_cut, walk_cut = RULES[rule]
    dt = [assess(*pair, dt_cut) for pair in measurements["DT"]]
    walk = [assess(*pair, walk_cut, absolute=rule.startswith("DT_up_")) for pair in measurements["walk"]]
    cells = Counter(zip(dt, walk))
    n = len(dt)
    both, dt_only, walk_only, neither = (cells[key] for key in product((True, False), repeat=2))
    categories = {"both": both, "DT_only": dt_only, "walking_only": walk_only, "neither": neither}
    complete = sum(categories.values())
    # One measured failure settles joint nonresponse even if the other outcome is unknown.
    failed = dt_only + walk_only + neither + cells[False, None] + cells[None, False]
    a, b = both + dt_only, both + walk_only
    low, high = max(0, a + b - complete), min(a, b)
    return {"joint": binary_counts(both, failed, n),
            "DT": binary_counts(dt.count(True), dt.count(False), n),
            "walk": binary_counts(walk.count(True), walk.count(False), n),
            "four_categories": categories, "both_components_known_n": complete,
            "proportions_among_both_known": {k: ratio(v, complete) for k, v in categories.items()},
            "partially_observed": {"DT_only_assessed_pass": cells[True, None],
                                   "DT_only_assessed_fail": cells[False, None],
                                   "walk_only_assessed_pass": cells[None, True],
                                   "walk_only_assessed_fail": cells[None, False],
                                   "neither_assessed": cells[None, None]},
            "overlap_among_both_known": {"n": complete, "DT_gains": a, "walk_gains": b, "observed": both,
                                         "possible_counts": [low, high],
                                         "forced_by_margins": low == high if complete else None}}


def paper_pct(pre, post, expected):
    value = 100 * (fmean(post) / fmean(pre) - 1) if pre and post else None
    delta = value - expected if value is not None and expected is not None else None
    return {"pre_n": len(pre), "post_n": len(post), "percent_change_of_means": value,
            "published_pct": expected, "difference_pp": delta,
            "outside_0.10_pp": abs(delta) > 0.10 if delta is not None else None}


def describe_endpoint(frame, endpoint, expected):
    pre_col, post_col = ENDPOINTS[endpoint]
    pre, post = frame[pre_col], frame[post_col]
    # No field or case-specific source documents a completed zero-distance walk.
    # Preserve the finite zero in the inventory, leave its response unassessed.
    pairs = [(a if math.isfinite(a) and a > 0 else None, b if math.isfinite(b) and b > 0 else None)
             for a, b in zip(pre, post)]
    before = [a for a, _ in pairs if a is not None]
    after = [b for _, b in pairs if b is not None]
    valid = [(a, b) for a, b in pairs if a is not None and b is not None]
    changes = [b - a for a, b in valid]
    # Decimal display of stored numbers avoids splitting a recorded difference solely
    # because of binary subtraction noise. Classification always uses the unrounded pair.
    freq = Counter(Decimal(str(b)) - Decimal(str(a)) for a, b in valid)
    report = {"assessable_pre": summary(before), "assessable_post": summary(after), "change": summary(changes),
              "finite_pre_n": int(pre.notna().sum()), "finite_post_n": int(post.notna().sum()),
              "finite_pair_n": int((pre.notna() & post.notna()).sum()),
              "pre_nonpositive": int((pre <= 0).sum()), "post_negative": int((post < 0).sum()),
              "post_zero": int((post == 0).sum()), "unassessable_pairs": len(frame) - len(valid),
              "recorded_difference_frequencies": {str(k): v for k, v in sorted(freq.items())},
              "published_check_available_visits": paper_pct(before, after, expected),
              "published_check_same_pairs": paper_pct([a for a, _ in valid], [b for _, b in valid], expected)}
    if changes:
        from numpy import quantile
        from scipy.stats import skew
        q1, q3 = quantile(changes, [0.25, 0.75])
        # Tukey boxplot fences, test-selection-and-assumptions.md. Retain every pair.
        fence = 1.5 * (q3 - q1)
        skewness = None
        if len(changes) >= 3 and min(changes) < max(changes):
            estimate = float(skew(changes, bias=False))
            skewness = estimate if math.isfinite(estimate) else None
        report["change_diagnostics"] = {"q1": float(q1), "q3": float(q3),
            "outside_1.5_IQR_n": int(sum(x < q1 - fence or x > q3 + fence for x in changes)),
            "skew_bias_corrected": skewness}
    return pairs, changes, report


def describe_arm(frame, name):
    age = summary(frame.age.dropna().tolist())
    reference = PAPER_AGE.get(name)
    age_check = {}
    if reference:
        for key, target in zip(("mean", "sd"), reference):
            value = age[key]
            age_check[key] = {"published": target, "difference_years": value - target if value is not None else None,
                              "matches_published_to_2dp": round(value, 2) == target if value is not None else None}
    report = {"n": len(frame), "age_years": age, "age_table1": age_check,
              "age_below_60": int((frame.age < AGE_MIN).sum()), "age_above_80": int((frame.age > AGE_MAX).sum()),
              "age_unknown": int(frame.age.isna().sum()), "height": summary(frame.height.dropna().tolist()),
              "weight": summary(frame.weight.dropna().tolist()),
              "missing_or_nonfinite_by_field": {c: int(frame[c].isna().sum()) for c in PROFILE},
              "endpoints": {}, "responses": {}}
    pairs, changes = {}, {}
    for endpoint in ENDPOINTS:
        expected = PAPER_PCT.get(name, {}).get(endpoint)
        pairs[endpoint], changes[endpoint], report["endpoints"][endpoint] = describe_endpoint(frame, endpoint, expected)
    report["responses"] = {rule: response_table(pairs, rule) for rule in RULES}
    return report, changes


def newcombe(x, n, y, m):
    from statsmodels.stats.proportion import confint_proportions_2indep
    limits = confint_proportions_2indep(x, n, y, m, method="newcomb", compare="diff",
                                        alpha=ALPHA, correction=False)
    return [float(v) for v in limits]


def verdict(limits):
    if limits[0] > MARGIN:
        return "POSITIVE"
    if limits[1] < MARGIN:
        return "NEGATIVE"
    return "INCONCLUSIVE"


def contrast(first, second):
    x, n = first["yes"], first["known"]
    y, m = second["yes"], second["known"]
    a, b = first["roster_rate_bounds"], second["roster_rate_bounds"]
    lower_upper = [a[0] - b[1], a[1] - b[0]] if a[0] is not None and b[0] is not None else None
    complete = n > 0 and m > 0 and not (first["unresolved"] or second["unresolved"])
    known_ci = newcombe(x, n, y, m) if n and m else None
    return {"known_denominators": [n, m], "roster_RD_bounds": lower_upper,
            "RD_among_known": x/n - y/m if n and m else None, "nominal_Newcombe95_among_known": known_ci,
            "roster_RD": x/n - y/m if complete else None,
            "nominal_Newcombe95_full_rosters": known_ci if complete else None}


def pairing_range(first, second):
    n, m = first["n"], second["n"]
    if not n or not m:
        return {"status": "no fully classifiable records in at least one arm"}
    a, b = first["possible_counts"], second["possible_counts"]
    verdicts = Counter(verdict(newcombe(x, n, y, m)) for x, y in
                       product(range(a[0], a[1]+1), range(b[0], b[1]+1)))
    return {"scope": "Both components known, each arm's marginal gains fixed",
            "denominators": [n, m], "count_ranges": [a, b], "RD_range": [a[0]/n-b[1]/m, a[1]/n-b[0]/m],
            "feasible_count_pairs_by_interval_verdict": dict(sorted(verdicts.items()))}


def mean_contrast(first, second):
    from statsmodels.stats.weightstats import CompareMeans
    result = {"n": [len(first), len(second)], "mean_change_difference": None, "approx_Welch95": None}
    if first and second:
        result["mean_change_difference"] = fmean(first) - fmean(second)
    if len(first) < 2 or len(second) < 2:
        result["interval_status"] = "insufficient paired observations"
    elif min(first) == max(first) and min(second) == max(second):
        result["interval_status"] = "zero estimated sampling variance"
    else:
        model = CompareMeans.from_data(first, second)
        limits = [float(x) for x in model.tconfint_diff(alpha=ALPHA, usevar="unequal")]
        if all(map(math.isfinite, limits)):
            result.update(approx_Welch95=limits, interval_status="computed")
        else:
            result["interval_status"] = "nonfinite Welch limits"
    return result


def describe_cohort(cohort, frame, arm_names):
    changes = {}
    for code, name in arm_names.items():
        cohort["arms"][name], changes[name] = describe_arm(frame.loc[frame.groups == code], name)
    unassigned = frame.loc[~frame.groups.isin(ARMS)]
    if len(unassigned):
        cohort["arms"]["unassigned"], _ = describe_arm(unassigned, "unassigned")
    return changes


def compare_cohort(cohort, changes, arm_names):
    first, second = arm_names.values()
    a, b = (cohort["arms"][name]["responses"] for name in (first, second))
    contrasts = cohort["finite_source_contrasts"] = {"arm_order": [first, second], "responses": {}}
    for rule in RULES:
        contrasts["responses"][rule] = {key: contrast(a[rule][key], b[rule][key]) for key in ("joint", "DT", "walk")}
    contrasts["primary_fixed_margins"] = pairing_range(a[PRIMARY]["overlap_among_both_known"],
                                                      b[PRIMARY]["overlap_among_both_known"])
    contrasts["change"] = {e: mean_contrast(changes[first][e], changes[second][e]) for e in ENDPOINTS}


def load_source(path, result):
    import numpy as np
    import pyreadstat
    result["environment"]["versions"]["pyreadstat"] = pyreadstat.__version__
    blockers, qc = result["attribution_blockers"], result["source"]
    if not path.is_relative_to(NAS):
        raise ValueError("Registered input resolves outside mounted NAS")
    with path.open("rb") as stream:
        qc["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    if qc["sha256"] != SHA256:
        blockers.append("source_hash_mismatch")
    _, meta = pyreadstat.read_sav(str(path), metadataonly=True)
    labels = meta.variable_value_labels.get("groups", {})
    labels_ok = labels == {1: "control", 2: "ımt"}
    qc.update(header_n=meta.number_rows, group_labels_verified=labels_ok,
              original_fields_absent=[c for c in PROFILE if c not in meta.column_names],
              original_fields_nonnumeric=[c for c in PROFILE if c in meta.column_names and
                                          meta.readstat_variable_types[c] not in {"double", "float", "int8", "int16", "int32"}])
    if not labels_ok:
        blockers.append("assignment_labels_unverified")
    if qc["original_fields_absent"] or qc["original_fields_nonnumeric"]:
        blockers.append("required_dictionary_mismatch")
    cols = [c for c in PROFILE if c not in qc["original_fields_absent"] + qc["original_fields_nonnumeric"]]
    if not cols:
        raise ValueError("No registered numeric fields available")
    raw, _ = pyreadstat.read_sav(str(path), usecols=cols, apply_value_formats=False, user_missing=False,
                                 disable_datetime_conversion=True)
    qc["released_n"] = len(raw)
    if meta.number_rows != 2 * EXPECTED_PER_ARM or len(raw) != meta.number_rows:
        blockers.append("header_or_record_count_mismatch")
    if len(cols) == len(PROFILE):
        matched = raw.duplicated(subset=PROFILE, keep=False)
        qc["duplicate_profile_records"] = int(matched.sum())
        qc["distinct_repeated_profiles"] = len(raw.loc[matched, PROFILE].drop_duplicates())
        if matched.any():
            blockers.append("identical_original_profiles_unresolved")
    else:
        qc["duplicate_profile_records"] = qc["distinct_repeated_profiles"] = None
    frame = raw.reindex(columns=PROFILE).replace([np.inf, -np.inf], np.nan)
    qc["arm_code_counts"] = {str(k): int((frame.groups == k).sum()) for k in ARMS}
    qc["unassigned_n"] = int((~frame.groups.isin(ARMS)).sum())
    if qc["unassigned_n"] or any(n != EXPECTED_PER_ARM for n in qc["arm_code_counts"].values()):
        blockers.append("assignment_or_arm_size_mismatch")
    eligible = frame.age.between(AGE_MIN, AGE_MAX)
    if not eligible.all():
        blockers.append("age_out_of_range_or_unknown")
    names = ARMS if labels_ok else {k: f"code_{k}" for k in ARMS}
    return frame, eligible, names


def analyze(root, result):
    frame, eligible, names = load_source((root / SOURCE).resolve(strict=True), result)
    changes = {}
    for key, rows in (("all_released", frame), ("age_60_to_80_inclusive", frame.loc[eligible])):
        cohort = result["cohorts"][key] = {"n": len(rows), "arms": {}}
        changes[key] = describe_cohort(cohort, rows, names)
    # Complete all finite tables first so even a failed numerical procedure leaves its denominators.
    for key, cohort in result["cohorts"].items():
        compare_cohort(cohort, changes[key], names)

    all_rows = result["cohorts"]["all_released"]
    primary = result["primary"]
    counts = [all_rows["arms"][a]["responses"][PRIMARY]["joint"] for a in names.values()]
    if any(c["unresolved"] for c in counts):
        result["attribution_blockers"].append("joint_status_unresolved")
    if result["attribution_blockers"]:
        primary.update(inference_status="withheld", verdict="UNINTERPRETABLE")
    else:
        from scipy.stats import fisher_exact
        estimate = all_rows["finite_source_contrasts"]["responses"][PRIMARY]["joint"]
        ci = estimate["nominal_Newcombe95_full_rosters"]
        table = [[c["yes"], c["no"]] for c in counts]
        primary.update(inference_status="computed", verdict=verdict(ci), RD=estimate["roster_RD"],
                       Newcombe95=ci, Fisher_table=table,
                       Fisher_two_sided_p=float(fisher_exact(table, alternative="two-sided").pvalue))


def main():
    if not NAS.is_mount():
        raise RuntimeError(f"Required NAS is unmounted: {NAS}")
    out = Path(os.environ["MUSCLE192_OUTPUT"]).resolve()
    if out == NAS or not out.is_relative_to(NAS):
        raise ValueError("MUSCLE192_OUTPUT must resolve beneath the mounted NAS")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("MUSCLE192_OUTPUT must be fresh")
    path = out / "results.json"
    result = {"hypothesis": "H192A", "status": "crashed", "attribution_blockers": [], "cohorts": {},
              "primary": {"inference_status": "not_computed", "verdict": None},
              "source": {"file": str(SOURCE), "expected_sha256": SHA256, "profile_columns": PROFILE},
              "config": {"registration": "5fb7f80:experiments/batch_192/{brief.md,design.yaml}",
                         "analysis_unit": "one intact SAV case", "primary_rule": PRIMARY, "cutoffs": RULES,
                         "relative_tolerance_at_percent_boundary": RTOL, "alpha": ALPHA, "RD_margin": MARGIN,
                         "age_range_inclusive": [AGE_MIN, AGE_MAX], "expected_per_arm": EXPECTED_PER_ARM,
                         "scale": "recorded units; 20/50 walking benchmarks conditional on metres",
                         "walk_zero": "No case-specific completion indicator in the registered sources; unexplained zero is unassessable.",
                         "interval_scope": "Descriptive unadjusted contrasts for released records. Only primary.verdict addresses H192A.",
                         "Welch_assumptions": "Independent people across arms, paired differences within people, approximately normal arm means. Unequal variances allowed; check change spread, skew and extremes."},
              "environment": {"python": sys.version, "platform": platform.platform(), "executable": sys.executable,
                              "command": shlex.join(sys.orig_argv), "device": "local CPU", "gpu_used": None,
                              "cuda_used": None, "stochastic": False, "seeds": [], "runs": 1, "versions": {}},
              "artifact": str(path)}
    try:
        for pkg in ("numpy", "pandas", "scipy", "statsmodels"):
            result["environment"]["versions"][pkg] = version(pkg)
        result["source"]["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        root = Path(os.environ["MUSCLE192_ROOT"]).resolve(strict=True)
        analyze(root, result)
        result["status"] = "completed"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    staged = out / ".results.json.tmp"
    with staged.open("x", encoding="utf-8") as stream:
        json.dump({EXP: result}, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    staged.replace(path)
    print(f"{EXP} {result['status']} {path}")
    return int(result["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
