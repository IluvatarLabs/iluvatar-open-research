"""Day-14 aged-muscle histology, registered in batch_197.
"""

import hashlib
import io
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from fractions import Fraction
from itertools import accumulate
from pathlib import Path
from statistics import mean, stdev

import openpyxl
import scipy
from scipy import optimize, stats


EXP = "exp_197_riparini"
PIN = "004ed52913abd1d5ce349684a64d4a785fce1ea6"
BATCH = Path("experiments/batch_197")
NAS = Path("<DATA_ROOT>")
SOURCE = Path("data/runs/iteration_196/input/Riparini_Fig8.xlsx")
DIGEST = "1bd786c77779ab6f5b22885a5db461eb28c78c92a24e65100e028cd033d016b1"
DOCS = {
    "brief.md": "5a3de852c25a8a5b25b88bc076e7ad34a4958ebd0af55066fbc21e62078d67f8",
    "design.yaml": "accc13247542db74226c21425febb2ed25e1f5d13111fc11fa9894e57ade9d29",
    "source.md": "31daa816cb0b82dfc3c3aeafc6ffdfd49d30fc8a72d084054782f5b186679920",
}
# Sampling units, bin edges, thresholds and inference settings: frozen brief
# MEASUREMENT and DECISION RULE, design.yaml, and the panel-specific source.md.
ARMS = ("PBS", "combined")
MICE = ("#1", "#2", "#3", "#4")
EDGES = tuple(range(0, 3001, 200))
MIDPOINTS = tuple((a + b) // 2 for a, b in zip(EDGES, EDGES[1:]))
MARGIN_PP = Fraction(-10)
STAIN_BENCHMARK = Fraction(4, 5)
ALPHA = 0.05
TARGET_POWER = 0.80


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unavailable(reason):
    return {"status": "UNINTERPRETABLE", "reason": reason}


def checked(function, *args):
    """Capture one registered output so failures leave independent outputs usable."""
    try:
        return {"status": "completed", **function(*args)}
    except Exception as exc:
        return unavailable(f"{type(exc).__name__}: {exc}")


def verify_nas(path):
    mounts = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(path), "-o", "TARGET,FSTYPE"], text=True
    ).splitlines()
    require(path.is_relative_to(NAS) and f"{NAS} cifs" in mounts, f"NAS is not mounted for {path}")


def native_output():
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"])
    require(attempt.is_absolute(), "CLAUDE_PROJECT_DIR must be an absolute NAS attempt path")
    attempt = attempt.resolve(strict=True)
    verify_nas(attempt)
    out = Path(os.environ["MUSCLE197_OUTPUT"]).resolve()
    require(attempt in out.parents, f"Output outside attempt: {out}")
    for path in (attempt / ".marvin/dispatch-jobs").glob("*.json"):
        job = json.loads(path.read_text())
        if job.get("pid") == os.getppid() and job.get("state") == "running":
            require(job["output_dir"] == str(out), "MUSCLE197_OUTPUT differs from native --output-dir")
            out.mkdir(parents=True, exist_ok=True)
            verify_nas(out)
            return out, {"job_id": job["id"], "attempt": str(attempt),
                         "dispatch_command": shlex.join(["python3", "tools/dispatch.py", *job["argv"]])}
    raise RuntimeError("Expected the running native dispatch job in CLAUDE_PROJECT_DIR")


def json_number(value):
    if isinstance(value, Fraction):
        return float(value)
    raise TypeError(f"Unexpected JSON value of type {type(value).__name__}")


def write(path, result):
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps({EXP: result}, default=json_number, indent=2,
                                 allow_nan=False, ensure_ascii=False) + "\n", encoding="utf-8")
    staged.replace(path)


def design_precision():
    n = len(MICE)
    df = 2 * n - 2
    scale = math.sqrt(1 / n + 1 / n)
    critical = stats.t.isf(ALPHA / 2, df)

    def power(d):
        ncp = d / scale
        return stats.nct.cdf(-critical, df, ncp) + stats.nct.sf(critical, df, ncp)

    upper = 1.0
    while power(upper) < TARGET_POWER:
        upper *= 2
    d = optimize.brentq(lambda value: power(value) - TARGET_POWER, 0, upper)
    return dict(n_per_arm=n, df=df, alpha_two_sided=ALPHA, target_power=TARGET_POWER,
                t_critical=critical, half_width_in_common_sds=critical * scale,
                detectable_difference_in_common_sds=d, power_at_solution=power(d),
                common_sd_pp_for_10pp_at_target_power=float(abs(MARGIN_PP)) / d,
                assumptions="Independent Gaussian mice, equal common SD, two-sided test against zero. "
                            "For a nonzero margin use distance beyond the margin. Population SD is unknown.")


def fiber_qc(book):
    sheet = book["Fig. 8d"]
    headers = [sheet[cell].value for cell in ("B2", "J2")]
    require(sheet["B1"].value == "14 DPI", "Fig. 8d day label differs")
    require(headers == ["Aged + PBS", "Aged + aSpp1 + aIL6R"], f"Fig. 8d arm headers: {headers}")
    merges = {str(r) for r in sheet.merged_cells.ranges}
    require({"B2:I2", "J2:Q2"} <= merges, "Fig. 8d arm spans differ")
    bins = [sheet.cell(row, 1).value for row in range(4, 19)]
    require(bins == [f"{a}-{b}" for a, b in zip(EDGES, EDGES[1:])], f"Fig. 8d bin labels: {bins}")
    muscles = {arm: {} for arm in ARMS}
    for arm, start in zip(ARMS, (2, 10)):
        for offset, key in enumerate(m + side for m in MICE for side in "ab"):
            column = start + offset
            label = sheet.cell(3, column)
            require(label.value == key, f"Fig. 8d!{label.coordinate}: expected {key}, got {label.value!r}")
            counts = []
            for row in range(4, 19):
                cell = sheet.cell(row, column)
                value = cell.value
                require(type(value) in (int, float) and math.isfinite(value) and value >= 0
                        and int(value) == value, f"Fig. 8d!{cell.coordinate}: invalid count {value!r}")
                counts.append(int(value))
            total = sum(counts)
            require(total > 0, f"Fig. 8d: zero total for {arm} {key}")
            muscles[arm][key] = dict(column=label.column_letter, counts=counts, first_bin_count=counts[0],
                                     recorded_total=total, above_first_bin_total=total-counts[0])
    return dict(cells="Fig. 8d!B4:Q18", raw_arm_headers=headers, bins_um2=bins, muscles=muscles,
                units="Counted myofibers in deposited CSA bins (µm²)", count_cells=16 * len(bins))


def stain_qc(book):
    sheet = book["Fig. 8e"]
    require(sheet["A1"].value == "Picro-Sirirus Red Staining 14 DPI", "Fig. 8e raw title differs")
    headers = [sheet[cell].value for cell in ("A2", "B2")]
    require(headers == ["Aged + PBS", "Aged + ⍺Spp1+ ⍺IL6R"], f"Fig. 8e arm headers: {headers}")
    readings = {arm: {} for arm in ARMS}
    for column, arm in enumerate(ARMS, start=1):
        for row in range(3, 6):
            cell = sheet.cell(row, column)
            value = cell.value
            require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                    f"Fig. 8e!{cell.coordinate}: invalid stain reading {value!r}")
            readings[arm][cell.coordinate] = Fraction(str(value))
    return dict(cells="Fig. 8e!A3:B5", raw_arm_headers=headers, readings=readings,
                units="Picrosirius Red integrated density (native ImageJ units)")


def qualify(root, files):
    for relative, expected in [(BATCH / name, sha) for name, sha in DOCS.items()] + [(SOURCE, DIGEST)]:
        path = (root / relative).resolve(strict=True)
        if relative == SOURCE:
            verify_nas(path)
        data = path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        files[str(relative)] = dict(path=str(path), expected_sha256=expected, sha256=actual)
        require(actual == expected, f"SHA-256 mismatch for {relative}")
    # Load only the verified workbook bytes; formulas must remain distinguishable from raw numbers.
    book = openpyxl.load_workbook(io.BytesIO(data), data_only=False)
    try:
        return {"fiber": checked(fiber_qc, book), "stain": checked(stain_qc, book)}
    finally:
        book.close()


def arm_means(values):
    return {arm: mean(group.values()) for arm, group in values.items()}


def contrast(means):
    return means["combined"] - means["PBS"]


def first_bin(qc):
    tas, mice = {}, {}
    for arm, group in qc["muscles"].items():
        tas[arm] = {key: Fraction(100 * ta["first_bin_count"], ta["recorded_total"])
                    for key, ta in group.items()}
        mice[arm] = {m: mean(tas[arm][m + side] for side in "ab") for m in MICE}
    means = arm_means(mice)
    delta = contrast(means)
    relative = (dict(status="completed", percent=100 * delta / means["PBS"]) if means["PBS"]
                else unavailable("Relative change is undefined at a zero PBS mean"))
    return dict(ta_percent=tas, mouse_percent=mice, mean_percent=means,
                sample_sd_pp={a: stdev(v.values()) for a, v in mice.items()},
                difference_pp=delta, exact_difference_pp=str(delta), relative_to_PBS=relative,
                margin_pp=MARGIN_PP, finite_H197A="POSITIVE" if delta <= MARGIN_PP else "NEGATIVE")


def welch(primary):
    samples = primary["mouse_percent"]
    require(any(len(set(v.values())) > 1 for v in samples.values()),
            "Both between-mouse sample variances are zero; Welch interval and p-value unavailable")
    treated, pbs = ([float(x) for x in samples[arm].values()] for arm in ("combined", "PBS"))
    test = stats.ttest_ind(treated, pbs, equal_var=False, alternative="two-sided")
    low, high = test.confidence_interval(1 - ALPHA)
    require(all(map(math.isfinite, (test.statistic, test.df, test.pvalue, low, high))),
            "Nonfinite Welch statistic, df, p-value or interval")
    population = "supports_margin" if high <= MARGIN_PP else "excludes_margin" if low > MARGIN_PP else "unresolved"
    return dict(confidence=1 - ALPHA, nominal_interval_pp=[low, high], population_margin=population,
                t=test.statistic, df=test.df, exploratory_two_sided_p_against_zero=test.pvalue,
                assumptions="Independent comparable mice. Random sampling and normality are unverified at n=4/arm. "
                            "The published first-bin result informed selection; no project-wide familywise control.")


def pooled(qc):
    mice = {arm: {} for arm in ARMS}
    for arm, group in qc["muscles"].items():
        for m in MICE:
            pair = [group[m + side] for side in "ab"]
            mice[arm][m] = Fraction(100 * sum(ta["first_bin_count"] for ta in pair),
                                    sum(ta["recorded_total"] for ta in pair))
    means = arm_means(mice)
    delta = contrast(means)
    return dict(mouse_percent=mice, mean_percent=means, difference_pp=delta,
                exact_difference_pp=str(delta), at_or_below_margin=delta <= MARGIN_PP)


def mouse_omissions(primary):
    rows = []
    for arm, values in primary["mouse_percent"].items():
        for mouse in values:
            means = primary["mean_percent"].copy()
            means[arm] = mean(x for m, x in values.items() if m != mouse)
            delta = contrast(means)
            rows.append(dict(omitted_arm=arm, omitted_mouse=mouse, difference_pp=delta,
                             exact_difference_pp=str(delta), at_or_below_margin=delta <= MARGIN_PP))
    return dict(omissions=rows)


def distribution(qc, start):
    """Average normalized TA distributions bilaterally, then across mice."""
    ta_index, mouse_index, arm_profiles = {}, {}, {}
    midpoints = MIDPOINTS[start:]
    for arm, group in qc["muscles"].items():
        ta_index[arm], mouse_index[arm] = {}, {}
        mouse_profiles = []
        for m in MICE:
            pair = []
            for side in "ab":
                key = m + side
                counts = group[key]["counts"][start:]
                total = sum(counts)
                require(total > 0, f"No retained counts for {arm} {key} from {EDGES[start]} µm² onward")
                profile = [Fraction(c, total) for c in counts]
                ta_index[arm][key] = sum(p * mid for p, mid in zip(profile, midpoints, strict=True))
                pair.append(profile)
            mouse_profiles.append([mean(column) for column in zip(*pair, strict=True)])
            mouse_index[arm][m] = mean(ta_index[arm][m + side] for side in "ab")
        arm_profiles[arm] = [mean(column) for column in zip(*mouse_profiles, strict=True)]
    means = arm_means(mouse_index)
    pbs, treated = (accumulate(arm_profiles[arm][:-1]) for arm in ARMS)
    boundaries = [dict(upper_edge_um2=edge, PBS_percent=100 * c, combined_percent=100 * t,
                       difference_pp=100 * (t - c))
                  for edge, c, t in zip(EDGES[start + 1:-1], pbs, treated, strict=True)]
    return dict(first_retained_lower_edge_um2=EDGES[start], ta_midpoint_um2=ta_index,
                mouse_midpoint_um2=mouse_index, mean_midpoint_um2=means,
                midpoint_difference_um2=contrast(means), cumulative_profile=boundaries,
                max_bin_location_ambiguity_of_contrast_um2=EDGES[1] - EDGES[0])


def stain_summary(qc):
    means = arm_means(qc["readings"])
    ratio = means["combined"] / means["PBS"]
    return dict(units=qc["units"], readings=qc["readings"], arithmetic_means=means,
                difference=contrast(means), treated_to_PBS_ratio=ratio, exact_ratio=str(ratio),
                descriptive_ratio_benchmark=STAIN_BENCHMARK, at_or_below_benchmark=ratio <= STAIN_BENCHMARK,
                mouse_interval=unavailable("Entry independence, mouse identity and TA aggregation are unverified"),
                inference="Descriptive under comparable acquisition; no inferential p-value.")


def stain_omissions(qc):
    # Cell coordinates identify anonymous entries. All nine PBS × treated deletions are independent choices.
    retained = {arm: {omit: mean(v for key, v in values.items() if key != omit) for omit in values}
                for arm, values in qc["readings"].items()}
    rows = [dict(omitted_PBS=c, omitted_combined=t, difference=tmean - cmean)
            for c, cmean in retained["PBS"].items() for t, tmean in retained["combined"].items()]
    diffs = [r["difference"] for r in rows]
    return dict(units=qc["units"], omissions=rows, descriptive_range=[min(diffs), max(diffs)],
                interpretation="Two entries retained per arm; the range has no confidence coverage.")


def main():
    root = Path(os.environ.get("MUSCLE197_ROOT") or Path.cwd()).resolve(strict=True)
    out, native = native_output()
    path = out / "results.json"
    checkpoint = out / "qc_before_effects.json"
    result = dict(experiment=EXP, hypothesis="H197A", registration=PIN, status="running",
                  root=str(root), output=str(path), files={}, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment=dict(python=sys.version, openpyxl=openpyxl.__version__, scipy=scipy.__version__,
                                   platform=platform.platform(), device="local CPU", gpu_used=None, cuda_used=None,
                                   seeds=[], deterministic_runs=1, command=shlex.join(sys.orig_argv), **native),
                  contrast="Combined anti-SPP1 and anti-IL-6R minus PBS, day 14 in aged injured muscle.",
                  scope="Shares and midpoint indices cover recorded bins. Exact fiber sizes, overflow, sampled "
                        "tissue area, fiber density and growth trajectories are unavailable.",
                  joint=unavailable("No cross-panel mouse identifiers; within-mouse association is unidentifiable"))
    result["fixed_n_precision"] = checked(design_precision)
    try:
        qc = qualify(root, result["files"])
    except Exception as exc:
        qc = {arm: unavailable(f"{type(exc).__name__}: {exc}") for arm in ("fiber", "stain")}
    result["qc"] = qc
    result["pre_effect_checkpoint"] = str(checkpoint)
    # Publish the fixed-n calculation and both panel qualifications before any treatment contrast.
    write(checkpoint, result)
    analyses = result["analyses"] = {}

    def measure(name, source, function, *args):
        if source["status"] != "completed":
            analyses[name] = unavailable(source["reason"])
        else:
            analyses[name] = checked(function, source, *args)
        write(path, result)
        return analyses[name]

    primary = measure("fiber_primary", qc["fiber"], first_bin)
    measure("fiber_welch", primary, welch)
    measure("fiber_pooled_within_mouse", qc["fiber"], pooled)
    measure("fiber_leave_one_mouse_out", primary, mouse_omissions)
    measure("fiber_full_distribution", qc["fiber"], distribution, 0)
    measure("fiber_distribution_above_first_bin", qc["fiber"], distribution, 1)
    measure("stain", qc["stain"], stain_summary)
    measure("stain_leave_one_entry_per_arm_out", qc["stain"], stain_omissions)

    states = [item["status"] for item in analyses.values()]
    if all(s == "UNINTERPRETABLE" for s in states):
        result["status"] = "failed"
    elif "UNINTERPRETABLE" in states or result["fixed_n_precision"]["status"] != "completed":
        result["status"] = "partial"
    else:
        result["status"] = "completed"
    write(path, result)
    print(f"{EXP} {result['status']} {path}", flush=True)
    return int(result["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
