#!/usr/bin/env python3
"""exp_075_precision: normal-theory SD and mean interval factors by donor count.

Implements experiments/batch_075/brief.md and design.yaml (preregistered). For every integer n in 3..200, df = n - 1:
    lower_factor = sqrt(df / chi2.ppf(0.975, df))
    upper_factor = sqrt(df / chi2.ppf(0.025, df))
    limit_ratio = upper_factor / lower_factor
    mean_halfwidth_factor = t.ppf(0.975, df) / sqrt(n)
then the first n whose limit_ratio <= 3.0, 2.0 and 1.5. Deterministic and
data-free: no donor data, SD, effect size, simulation or seed.

Writes experiments/batch_075/run/results.json (a symlink onto the NAS) only
when every preregistered check passes on the production rows; otherwise it
exits nonzero and writes no results file.
"""

import hashlib
import json
import math
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

T0 = time.perf_counter()  # elapsed time includes the SciPy import below
STARTED = datetime.now(timezone.utc)

import numpy  # noqa: E402  (version record only; SciPy returns NumPy scalars)
import scipy  # noqa: E402
from scipy.stats import chi2, t  # noqa: E402

EXP_ID = "exp_075_precision"
PREREGISTRATION_COMMIT = "211d60c60f5073b08f1c76c3bd94a0e780c24854"
BATCH_DIR = Path(__file__).resolve().parent
OUT_LINK = BATCH_DIR / "run"  # design.yaml output_directory; symlink onto the NAS
NAS_ROOT = Path("<DATA_ROOT>")

N_GRID = range(3, 201)  # search domain, not a recruitment bound
POLICIES = (3.0, 2.0, 1.5)  # declared design-policy choices; no published standard
DISPLAY_N = (6, 12, 18, 24, 40, 60, 100)  # display never drives selection
NOT_CHECKED = ("donor independence", "normality", "assay validity",
               "no selective censoring", "no material shared-run dependence")

NIST_SD = "https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/sdconfli.htm"
NIST_CHI2 = "https://www.itl.nist.gov/div898/handbook/eda/section3/eda358.htm"
NIST_MEAN = "https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm"
VALUE_KEYS = ("chi2_ppf_0.025", "chi2_ppf_0.975", "lower_factor", "upper_factor",
              "limit_ratio", "t_ppf_0.975", "mean_halfwidth_factor")


def require_nas_output_dir() -> Path:
    """    autofs placeholder, and holds no prior results.json."""
    try:
        out_dir = OUT_LINK.resolve(strict=True)  # walking the path triggers the automount
        mounts = [line.split() for line in Path("/proc/self/mounts").read_text().splitlines()]
    except OSError as exc:
        sys.exit(f"REFUSED: NAS output directory unavailable: {exc}")
    cifs = any(m[1] == str(NAS_ROOT) and m[2] in ("cifs", "smb3") for m in mounts)
    if not (cifs and out_dir.is_dir() and out_dir.is_relative_to(NAS_ROOT)):
        sys.exit(f"REFUSED: {OUT_LINK} -> {out_dir} is not a directory on a mounted "
                 f"CIFS share at {NAS_ROOT}")
    if (out_dir / "results.json").exists():
        sys.exit(f"REFUSED: {out_dir / 'results.json'} exists; a prior run is never overwritten")
    return out_dir


def grid_row(n: int) -> dict:
    df = n - 1
    q025 = float(chi2.ppf(0.025, df))
    q975 = float(chi2.ppf(0.975, df))
    t975 = float(t.ppf(0.975, df))
    lower = math.sqrt(df / q975)
    upper = math.sqrt(df / q025)
    return {"n": n, "df": df, "chi2_ppf_0.025": q025, "chi2_ppf_0.975": q975,
            "lower_factor": lower, "upper_factor": upper, "limit_ratio": upper / lower,
            "t_ppf_0.975": t975, "mean_halfwidth_factor": t975 / math.sqrt(n)}


def close(observed: float, expected: float, tol: float) -> bool:
    return abs(observed - expected) <= tol  # False for NaN


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    out_dir = require_nas_output_dir()
    rows = [grid_row(n) for n in N_GRID]
    by_n = {r["n"]: r for r in rows}
    checks = []

    def check(name: str, passed: bool, **evidence) -> None:
        checks.append({"name": name, "passed": passed, **evidence})

    bad = [r["n"] for r in rows if not all(math.isfinite(r[k]) and r[k] > 0 for k in VALUE_KEYS)]
    check("finite_positive_quantiles_and_factors", not bad, failing_n=bad)
    bad = [r["n"] for r in rows if not 0 < r["lower_factor"] < 1 < r["upper_factor"]]
    check("factor_order_0_lt_lower_lt_1_lt_upper", not bad, failing_n=bad)
    bad = [b["n"] for a, b in zip(rows, rows[1:]) if not b["limit_ratio"] < a["limit_ratio"]]
    check("limit_ratio_strictly_decreasing_in_n", not bad, failing_n=bad)

    # Reference anchors read from the production rows, so they also test the
    # n -> df and quantile -> factor mapping.
    r = by_n[100]
    q = [r["chi2_ppf_0.025"], r["chi2_ppf_0.975"]]
    check("nist_df99_chi2_quantiles_from_n100_row",
          close(q[0], 73.361, 0.001) and close(q[1], 128.422, 0.001),
          observed=q, expected=[73.361, 128.422], absolute_tolerance=0.001, source=NIST_CHI2)
    r = by_n[5]
    lim = [1.31 * r["lower_factor"], 1.31 * r["upper_factor"]]
    check("nist_sd_limits_s1.31_from_n5_row",
          close(lim[0], 0.78486, 1e-5) and close(lim[1], 3.76436, 1e-5),
          observed=lim, expected=[0.78486, 3.76436], absolute_tolerance=1e-5,
          source=NIST_SD + " (Program 3, Hahn and Meeker example)")
    tv = by_n[195]["mean_halfwidth_factor"] * math.sqrt(195)
    check("nist_t_from_n195_row_halfwidth_times_sqrt195", close(tv, 1.9723, 1e-4),
          observed=tv, expected=1.9723, absolute_tolerance=1e-4, source=NIST_MEAN)

    policies = {}
    for target in POLICIES:
        key = str(target)
        i = next((i for i, row in enumerate(rows) if row["limit_ratio"] <= target), None)
        if i is None:
            policies[key] = {"target": target, "attained_within_grid": False, "first_n": None,
                             "note": "not attained for n <= 200: outside the registered grid; "
                                     "not evaluated beyond it and not a feasibility claim"}
            continue
        sel = rows[i]
        prev = rows[i - 1] if i > 0 else None
        check(f"threshold_bracket_policy_{key}",
              prev is not None and prev["n"] == sel["n"] - 1
              and sel["limit_ratio"] <= target < prev["limit_ratio"],
              first_n=sel["n"], ratio_at_first_n=sel["limit_ratio"],
              ratio_at_preceding_n=None if prev is None else prev["limit_ratio"])
        policies[key] = {"target": target, "attained_within_grid": True, "first_n": sel["n"],
                         "selected_row": sel, "preceding_row": prev}

    failed = [c for c in checks if not c["passed"]]
    if failed:
        print(json.dumps({"experiment_id": EXP_ID, "status": "failed_validation",
                          "failed_checks": failed}), file=sys.stderr)
        return 1

    n2, n15 = policies["2.0"]["first_n"], policies["1.5"]["first_n"]
    selected = {p["first_n"] for p in policies.values() if p["first_n"] is not None}
    results_path = out_dir / "results.json"
    elapsed = time.perf_counter() - T0
    peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # Linux: KiB
    record = {EXP_ID: {
        "experiment_id": EXP_ID,
        "status": "completed",
        "iteration": 75,
        "batch": "batch_075",
        "purpose": "deterministic conditional precision planning; no biological data",
        "method": "NIST normal-theory chi-square SD interval and t mean interval; "
                  "scipy.stats.chi2.ppf and scipy.stats.t.ppf",
        "unit": "one independent donor paired log2 change averaged over two valid analytical runs",
        "alpha": 0.05,
        "coverage": "two-sided 95 percent",
        "n_grid": {"start": 3, "stop_inclusive": 200, "step": 1},
        "seed": None,
        "runs": 1,
        "all_checks_passed": True,
        "checks": checks,
        "policies": policies,
        "prediction": {
            "registered": "U/L<=2 first reached within 40 donors; U/L<=1.5 requires more "
                          "(planning prediction only)",
            "policy_2.0_first_n_at_most_40": n2 is not None and n2 <= 40,
            "policy_1.5_requires_more_than_policy_2.0":
                None if n2 is None else (n15 is None or n15 > n2),
        },
        "future_donor_statistic_assumptions": {name: "NOT CHECKED" for name in NOT_CHECKED},
        "physical_donor_n": "UNMEASURED",
        "interpretation_limits": [
            "Prospective dimensionless planning factors under the normal model; not measurements "
            "of biological variance, effects or assay performance.",
            "Units: for a future sample SD s of the donor statistic, the SD interval is "
            "[s*lower_factor, s*upper_factor] and the mean interval is mean(delta) +/- "
            "s*mean_halfwidth_factor. No s is supplied, fitted or simulated; "
            "mean_halfwidth_factor is in units of that future SD, not a measured interval.",
            "Conditional, not recruitment: n counts independent donors each contributing one "
            "valid paired statistic (both runs valid) after successful assay qualification. "
            "Recruitment policy remains a PI/executor input; a smaller achieved n keeps "
            "descriptive data at its actual uncertainty but does not meet the selected policy.",
            "If separate age strata are required, each must meet its own precision requirement; "
            "total donors cannot substitute for per-stratum donors.",
            "No adequacy is claimed for a biological claim, the mean-shift decision or the "
            "complete qualification decision; no count alone certifies fitness.",
            "The normal-theory SD interval is highly sensitive to non-normality (NIST); heavy "
            "tails can make these counts optimistic, not conservative. Fallback if assumptions "
            "fail in the donor series: descriptive reporting only; no substitute interval is "
            "chosen after seeing donor outcomes.",
            "The policy must be frozen before any donor measurement; targets 3, 2 and 1.5 are "
            "declared design-policy choices with no published assay standard.",
        ],
        "sources": [NIST_SD, NIST_CHI2, NIST_MEAN],
        "display_rows": [by_n[n] for n in sorted(set(DISPLAY_N) | selected)],
        "grid": rows,
        "provenance": {
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "script_sha256": sha256(Path(__file__).resolve()),
            "brief_md_sha256": sha256(BATCH_DIR / "brief.md"),
            "design_yaml_sha256": sha256(BATCH_DIR / "design.yaml"),
            "results_project_path": "experiments/batch_075/run/results.json",
            "results_resolved_path": str(results_path),
        },
        "environment": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "python_executable": sys.executable,
            "scipy": scipy.__version__,
            "numpy": numpy.__version__,
            "platform": platform.platform(),
            "gpu": "none (not used)",
            "cuda": "not used",
            "command": [sys.executable, *sys.argv],
            "cwd": os.getcwd(),
            "started_utc": STARTED.isoformat(timespec="seconds"),
            "elapsed_seconds_before_write": elapsed,
            "peak_rss_kib_before_write": peak_rss_kib,
        },
    }}
    text = json.dumps(record, indent=1, allow_nan=False) + "\n"
    staged = out_dir / ".results.json.tmp"
    with open(staged, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(staged, results_path)
    print(json.dumps({"experiment_id": EXP_ID, "status": "completed",
                      "checks_passed": len(checks),
                      "first_n": {k: p["first_n"] for k, p in policies.items()},
                      "elapsed_seconds": round(elapsed, 3), "peak_rss_kib": peak_rss_kib,
                      "results": str(results_path)}, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
