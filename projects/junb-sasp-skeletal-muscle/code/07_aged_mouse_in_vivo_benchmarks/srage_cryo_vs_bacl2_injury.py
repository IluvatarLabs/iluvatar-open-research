"""Horwitz day-7 mouse-mean fiber area, registered.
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
from itertools import product
from pathlib import Path
from statistics import median

import numpy
import PIL
import scipy
import yaml
from PIL import Image
from scipy import optimize, stats


EXP = "exp_198_area"
PIN = "a321f64d0ae0d03ac9d71fb1235af5645cca3768"
BATCH = Path("experiments/batch_198")
NAS = Path("<DATA_ROOT>")
DOCS = {
    "brief.md": "c4973ec682a7eac8c7cbc8bdba36d95d66201e2bb7d448d5c08992a8084f6f37",
    "design.yaml": "1912a4a068e893cd29989b18ee04839e383dcf1ee1f630187628eb75a7ded65d",
    "archive.md": "75ade45688de8fa742341bf17d31d071b44ab657a456ea317cd13e465b1307d3",
    "interval_method.md": "bb94999ba587a15587cf86a58df7f66f8ca2f187f041493bc71ad0fdb960df2f",
    "literature.md": "72adff1b3679ff2216869a2eb8ca0f30be2ffd44d23c214c8f6795297859f121",
}

# Zero-based inclusive native coordinates. Each stroke is (left x, right x,
# y search window). These are disjoint flank windows on the SAME horizontal
# stroke. No value of a treatment contrast or reconstruction of p chose them.
# "stem" is a column of continuous whisker ink, verified on the original TIFF.
PROBES = {
    "cryo": {
        "size": (3900, 5084),
        "vehicle": {
            "stem": 2266,
            "mean": ((2222, 2225), (2300, 2303), (3066, 3090)),
            "upper": ((2239, 2242), (2285, 2288), (3001, 3016)),
            "lower": ((2239, 2242), (2285, 2288), (3128, 3145)),
        },
        "treated": {
            "stem": 2459,
            "mean": ((2430, 2433), (2477, 2480), (3012, 3032)),
            "upper": ((2436, 2439), (2480, 2483), (2959, 2974)),
            "lower": ((2436, 2439), (2483, 2486), (3059, 3075)),
        },
        "visual_check": "1H: Aged WT (18 mo), 7dpi (Cryo-Injury), Mean CSA (µm²). "
                        "Each arm has a separated low-area dot; especially apparent on the right. "
                        "The printed p-value bracket lies above the caps.",
    },
    "barium": {
        "size": (2028, 2624),
        "vehicle": {
            "stem": 412,
            "mean": ((386, 389), (434, 437), (1732, 1749)),
            "upper": ((407, 409), (415, 417), (1705, 1714)),
            "lower": ((395, 398), (429, 432), (1760, 1769)),
        },
        "treated": {
            "stem": 533,
            "mean": ((516, 518), (546, 548), (1740, 1756)),
            "upper": ((519, 522), (541, 544), (1696, 1706)),
            "lower": ((527, 529), (551, 553), (1783, 1792)),
        },
        "visual_check": "S1D/E: Aged WT (18 mo), 7dpi (BaCl₂), Mean CSA (µm²). "
                        "The right arm has an isolated low-area dot and several high dots "
                        "at the upper whisker. Markers touch both arms' outlines.",
    },
}
ARMS = ("vehicle", "treated")
# Source-specific optical choices, not statistical tuning. At 96/255 the tick
# cores agree with archive.md and black ink separates from both gray bar fills.
# A drop of 1/8 of the local background-to-ink contrast also counts partially
# covered edge pixels for thickness; it avoids counting faint JPEG ringing.
DARK = 96
EDGE_FRACTION = 1 / 8


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(function, *args):
    try:
        return {"status": "completed", **function(*args)}
    except Exception as exc:
        return {"status": "UNINTERPRETABLE", "reason": f"{type(exc).__name__}: {exc}"}


def valid(record):
    require(record["status"] == "completed", record.get("reason", "Incomplete prerequisite"))
    return record


def verify_nas(path):
    require(path.is_relative_to(NAS), f"Path outside NAS: {path}")
    mounts = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(path), "-o", "TARGET,FSTYPE"], text=True
    ).splitlines()
    require(f"{NAS} cifs" in mounts, f"No mounted NAS filesystem at {path}")


def native_output():
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve(strict=True)
    verify_nas(attempt)
    out = Path(os.environ["MUSCLE198_OUTPUT"]).resolve()
    require(attempt in out.parents, f"Output outside native attempt: {out}")
    # Check the containing filesystem before even creating a missing output.
    verify_nas(next(p for p in (out, *out.parents) if p.exists()))
    for path in (attempt / ".marvin/dispatch-jobs").glob("*.json"):
        job = json.loads(path.read_text())
        if job.get("pid") != os.getppid() or job.get("state") != "running":
            continue
        require(job["output_dir"] == str(out), "MUSCLE198_OUTPUT differs from native --output-dir")
        argv = job["argv"]
        require(any(argv[i:i+2] == ["--cpu", "1"] for i in range(len(argv))) or "--cpu=1" in argv,
                "Registration requires native dispatch with --cpu 1")
        out.mkdir(parents=True, exist_ok=True)
        verify_nas(out)
        return out, dict(job_id=job["id"], attempt=str(attempt),
                         dispatch_command=shlex.join(["python3", "tools/dispatch.py", *argv]))
    raise RuntimeError("Expected the running native local dispatch worker as parent")


def write(path, result):
    stage = path.with_suffix(".json.tmp")
    def number(value):
        if isinstance(value, Fraction):
            return float(value)
        raise TypeError(type(value).__name__)
    stage.write_text(json.dumps({EXP: result}, default=number, allow_nan=False,
                                indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    stage.replace(path)


def pinned_bytes(path, expected, files, on_nas=False):
    absolute = path.resolve()
    entry = files[path.name] = dict(path=str(absolute), expected_sha256=expected)
    if on_nas:
        verify_nas(absolute)
    data = absolute.read_bytes()
    entry.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    require(entry["sha256"] == expected, f"SHA-256 mismatch: {absolute}")
    return data


def registration(batch, files):
    docs = {name: pinned_bytes(batch / name, sha, files) for name, sha in DOCS.items()}
    return {"design": yaml.safe_load(docs["design.yaml"])}


def bounds(value, radius):
    return value - radius, value + radius


def subtract(first, second):
    return first[0] - second[1], first[1] - second[0]


def scaled(limits, scale):
    candidates = [a * b for a, b in product(limits, scale)]
    return min(candidates), max(candidates)


def column_ink(image, x, y0, y1):
    profile = [image.getpixel((x, y)) for y in range(y0, y1 + 1)]
    dark = [i for i, gray in enumerate(profile) if gray <= DARK]
    require(dark and 0 < dark[0] <= dark[-1] < len(profile)-1
            and len(dark) == dark[-1]-dark[0]+1,
            f"Missing, clipped or multiple ink runs at x={x}, y={y0}..{y1}: {profile}")
    first, last = dark[0], dark[-1]
    black = min(profile[first:last+1])
    # The two sides may have different backgrounds (white above a gray bar).
    before = profile[0] - EDGE_FRACTION * (profile[0] - black)
    after = profile[-1] - EDGE_FRACTION * (profile[-1] - black)
    while profile[first-1] <= before:
        first -= 1
    while profile[last+1] <= after:
        last += 1
    return dict(x=x, gray=profile, core_y=[y0+dark[0], y0+dark[-1]],
                center_y=Fraction(2*y0+dark[0]+dark[-1], 2),
                visible_y=[y0+first, y0+last], thickness_px=last-first+1)


def stroke(image, flanks, y_window, minimum):
    y0, y1 = y_window
    columns = [[column_ink(image, x, y0, y1) for x in range(left, right+1)]
               for left, right in flanks]
    centers = [median(c["center_y"] for c in flank) for flank in columns]
    flat = [c for flank in columns for c in flank]
    # The median of flank medians gives each flank equal weight. The widest
    # visible column (including antialiasing) is conservative for tolerance.
    center = median(centers)
    thickness = max(c["thickness_px"] for c in flat)
    tol = max(minimum, math.ceil(thickness / 2))
    require(max(abs(c["center_y"]-center) for c in flat) <= tol,
            f"Flanks disagree for {flanks}, {y_window}: {centers}")
    left, right = flanks[0][0], flanks[-1][1]
    # A continuous row of dark ink joins the two flanks across the shaft.
    rows = [y for y in range(max(c["core_y"][0] for c in flat), min(c["core_y"][1] for c in flat)+1)
            if all(image.getpixel((x, y)) <= DARK for x in range(left, right+1))]
    require(rows, f"No continuous horizontal stroke between {left} and {right} in {y_window}")
    return dict(x_windows=flanks, y_window=y_window, columns=columns, flank_centers_y=centers,
                bridge_rows_y=rows, center_y=center, thickness_px=thickness, tolerance_px=tol,
                y_range=bounds(center, tol))


def attachment(image, x, which, bar, cap):
    mean_rows = valid(bar)["bridge_rows_y"]
    cap_rows = valid(cap)["bridge_rows_y"]
    if which == "upper":
        first, last = max(cap_rows), min(mean_rows)
    else:
        first, last = max(mean_rows), min(cap_rows)
    require(first < last, f"{which} cap on wrong side of bar at x={x}")
    brightest = max(image.getpixel((x, y)) for y in range(first, last+1))
    require(brightest <= DARK, f"Gap in {which} whisker at x={x}, y={first}..{last}, max gray={brightest}")
    return dict(x=x, y_span=[first, last], max_gray=brightest)


def read_panel(batch, key, cfg, minimum, files):
    spec = PROBES[key]
    data = pinned_bytes(batch / cfg["file"], cfg["sha256"], files, on_nas=True)
    with Image.open(io.BytesIO(data)) as source:
        require(source.format == "TIFF" and source.size == spec["size"], f"Wrong format/size for {key}")
        image = source.convert("L")
    ticks, groups = [], {}
    x = cfg["tick_x"]
    for y, value in zip(cfg["ticks_y"], cfg["ticks_value"], strict=True):
        # Eight native pixels each way include the whole printed tick and white
        # background on either side at the pinned column (archive.md).
        window = (math.floor(y)-8, math.ceil(y)+8)
        ticks.append(dict(value_um2=value, registered_y=y,
                          **checked(stroke, image, [(x, x)], window, minimum)))
    for arm in ARMS:
        windows = spec[arm]
        group = groups[arm] = {}
        xmin, xmax = cfg[arm+"_x"]
        for name in ("mean", "upper", "lower"):
            left, right, y_window = windows[name]
            require(xmin <= left[0] <= left[1] < windows["stem"] < right[0] <= right[1] <= xmax,
                    f"{key}/{arm}/{name} probe outside registered group or does not straddle stem")
            group[name] = checked(stroke, image, (left, right), y_window, minimum)
        group["attachments"] = {side: checked(attachment, image, windows["stem"], side,
                                               group["mean"], group[side]) for side in ("upper", "lower")}
    return dict(panel=cfg["panel"], native_size=spec["size"], visual_check=spec["visual_check"],
                ticks=ticks, groups=groups)


def calibration(panel):
    ticks = valid(panel)["ticks"]
    for tick in ticks:
        valid(tick)
    bottom, top = ticks[0], ticks[-1]
    span = top["value_um2"] - bottom["value_um2"]
    distance = subtract(bottom["y_range"], top["y_range"])
    require(span > 0 and distance[0] > 0 and bottom["value_um2"] == 0, "Invalid outer axis anchors")
    units_per_px = span / (bottom["center_y"]-top["center_y"])
    checks = []
    for tick in ticks:
        y = tick["center_y"]
        predicted = bottom["center_y"] - tick["value_um2"] / units_per_px
        checks.append(dict(value_um2=tick["value_um2"], measured_y=y, registered_y=tick["registered_y"],
                           linear_prediction_y=predicted, residual_px=y-predicted,
                           tolerance_px=tick["tolerance_px"],
                           passed=max(abs(y-tick["registered_y"]), abs(y-predicted)) <= tick["tolerance_px"]))
    status = {} if all(t["passed"] for t in checks) else {
        "status": "UNINTERPRETABLE", "reason": "A registered tick or linear calibration exceeds tolerance"}
    return dict(tick_checks=checks, bottom=bottom["center_y"], top=top["center_y"],
                bottom_range=bottom["y_range"], top_range=top["y_range"], span_um2=span,
                units_per_px=units_per_px, scale_range=(span/distance[1], span/distance[0]), **status)


def arm_mean(bar, axis):
    valid(bar)
    valid(axis)
    y = bar["center_y"]
    # Retain the same bottom in numerator and denominator. This linear
    # fractional calibration has its extrema at endpoints in each coordinate.
    possible = [(bottom-v)*axis["span_um2"]/(bottom-top) for bottom, top, v in
                product(axis["bottom_range"], axis["top_range"], bar["y_range"])]
    return dict(y=y, y_range=bar["y_range"], mean_um2=(axis["bottom"]-y)*axis["units_per_px"],
                reading_range_um2=[min(possible), max(possible)])


def arm_sd(group, axis):
    bar = valid(group["mean"])
    valid(axis)
    attached = [side for side, match in group["attachments"].items() if match["status"] == "completed"]
    require(attached, "Neither cap is qualified and attached to the mean")
    diagnostics = {}
    if len(attached) == 2:
        upper, lower = group["upper"], group["lower"]
        midpoint = (upper["center_y"]+lower["center_y"])/2
        combined = bar["tolerance_px"] + Fraction(upper["tolerance_px"]+lower["tolerance_px"], 2)
        offset = midpoint - bar["center_y"]
        diagnostics.update(midpoint_y=midpoint, midpoint_minus_mean_px=offset,
                           midpoint_combined_tolerance_px=combined)
        if abs(offset) > combined:
            return dict(status="UNINTERPRETABLE", reason="Cap midpoint misses bar beyond tolerance",
                        **diagnostics)
        sd = (lower["center_y"]-upper["center_y"])/2
        limits = tuple(v/2 for v in subtract(lower["y_range"], upper["y_range"]))
        method = "half_bilateral_cap_separation"
    else:
        side = attached[0]
        above, below = (group[side], bar) if side == "upper" else (bar, group[side])
        sd = below["center_y"] - above["center_y"]
        limits = subtract(below["y_range"], above["y_range"])
        method = f"single_{side}_cap_to_mean"
    require(sd > 0 and limits[0] > 0, "Cap/bar ordering unresolved over reading tolerance")
    return dict(method=method, qualified_caps=attached, sd_px=sd, range_px=limits,
                sd_um2=sd*axis["units_per_px"], reading_range_um2=scaled(limits, axis["scale_range"]),
                **diagnostics)


def injury_difference(arms, axis):
    vehicle, treated = [valid(arms[a]["mean"]) for a in ARMS]
    # Image y increases downward. In treated minus vehicle the common origin
    # cancels and the signed height is VEHICLE y minus TREATED y.
    dpx = vehicle["y"]-treated["y"]
    limits = subtract(vehicle["y_range"], treated["y_range"])
    d = dpx*axis["units_per_px"]
    return dict(contrast="AAV9-sRAGE minus Vehicle FFB", delta_px=dpx, reading_range_px=limits,
                difference_um2=d, reading_range_um2=scaled(limits, axis["scale_range"]),
                percent_change_from_vehicle=100*d/vehicle["mean_um2"])


def welch(arms, delta, axis, n, confidence):
    valid(delta)
    control, treated = [valid(arms[a]["sd"]) for a in ARMS]
    a, b = control["sd_px"]**2/n, treated["sd_px"]**2/n
    df = (a+b)**2 / ((a*a+b*b)/(n-1))
    alpha = 1-confidence
    critical = stats.t.isf(alpha/2, float(df))
    se = math.sqrt(a+b)*float(axis["units_per_px"])
    central = bounds(float(delta["difference_um2"]), critical*se)
    # For nonnegative variance terms (a+b)^2 >= a^2+b^2, hence df >= n-1.
    # The t critical value decreases with df. The larger critical value times
    # the largest SE encloses every half-width, including interior df extrema.
    max_se_px = math.hypot(control["range_px"][1], treated["range_px"][1])/math.sqrt(n)
    critical_max = stats.t.isf(alpha/2, n-1)
    radius = critical_max*max_se_px
    lo, hi = delta["reading_range_px"]
    expanded = scaled((float(lo)-radius, float(hi)+radius), axis["scale_range"])
    return dict(two_sided_confidence=confidence, df=df, central_se_um2=se,
                central_t_critical=critical, central_interval_um2=central,
                df_lower_bound=n-1, t_critical_upper_bound=critical_max, se_upper_bound_px=max_se_px,
                reading_expanded_outer_interval_um2=expanded)


def direction(interval, unresolved):
    if interval[0] > 0:
        return "POSITIVE"
    if interval[1] < 0:
        return "NEGATIVE"
    return unresolved


def finite_D(cryo, barium):
    valid(cryo)
    valid(barium)
    d = cryo["difference_um2"] - barium["difference_um2"]
    envelope = subtract(cryo["reading_range_um2"], barium["reading_range_um2"])
    return dict(difference_um2=d, exact_difference_um2=str(d), reading_range_um2=envelope,
                exact_range_um2=[str(v) for v in envelope], finite_H198A=direction(envelope, "UNDETERMINED"))


def population_D(cryo, barium, confidence):
    valid(cryo)
    valid(barium)
    central = subtract(cryo["central_interval_um2"], barium["central_interval_um2"])
    expanded = subtract(cryo["reading_expanded_outer_interval_um2"], barium["reading_expanded_outer_interval_um2"])
    return dict(combined_nominal_confidence=confidence, central_endpoint_difference_um2=central,
                reading_expanded_outer_interval_um2=expanded,
                exploratory_population_H198A=direction(expanded, "INCONCLUSIVE"))


def author_check(cryo, n, printed):
    delta = valid(cryo["difference"])
    control, treated = [valid(cryo["arms"][a]["sd"]) for a in ARMS]
    df = 2*(n-1)
    # Equal n makes the pooled Student SE hypot(s1,s2)/sqrt(n); df stays 2n-2.
    # Work in native px: one panel's positive common scale cancels exactly.
    def student_p(magnitude, s1, s2):
        t_abs = float(magnitude)*math.sqrt(n)/math.hypot(s1, s2)
        return float(2*stats.t.sf(t_abs, df))
    low, high = delta["reading_range_px"]
    min_abs = 0 if low <= 0 <= high else min(abs(low), abs(high))
    max_abs = max(abs(low), abs(high))
    c, t = control["range_px"], treated["range_px"]
    p_range = (student_p(max_abs, c[0], t[0]), student_p(min_abs, c[1], t[1]))
    central = student_p(abs(delta["delta_px"]), control["sd_px"], treated["sd_px"])
    # With bilateral caps the numerator and SD separations use disjoint
    # coordinates. Their extrema above are attainable and p is continuous.
    bilateral = all(len(sd["qualified_caps"]) == 2 for sd in (control, treated))
    inside = p_range[0] <= printed <= p_range[1]
    compatible = inside if bilateral or not inside else None
    return dict(method="two-sided pooled unpaired Student t, transcription diagnostic only", df=df,
                printed_p=printed, reconstructed_p=central, p_reading_range=p_range,
                range_type="attainable" if bilateral else "outer_bound_single_cap_shares_mean",
                printed_p_compatible=compatible,
                **({"status": "UNINTERPRETABLE", "reason": "Printed p inside only an outer bound: single-cap SD shares the mean"}
                   if compatible is None else {}))


def precision(n, confidence, target):
    df = 2*(n-1)
    alpha = 1-confidence
    critical = stats.t.isf(alpha/2, df)
    def power(d):
        ncp = d*math.sqrt(n/2)
        return stats.nct.cdf(-critical, df, ncp) + stats.nct.sf(critical, df, ncp)
    upper = 1
    while power(upper) < target:
        upper *= 2
    detectable = optimize.brentq(lambda d: power(d)-target, 0, upper)
    return dict(n_per_arm=n, df=df, two_sided_alpha=alpha, target_power=target,
                detectable_difference_in_common_sds=detectable, power_at_solution=power(detectable),
                scope="One injury, independent normal mice with a common SD. No interaction power or observed power.")


def main():
    out, native = native_output()
    root = Path(os.environ.get("MUSCLE198_ROOT") or Path.cwd()).resolve(strict=True)
    cpu = min(os.sched_getaffinity(0))
    for task in Path("/proc/self/task").iterdir():
        os.sched_setaffinity(int(task.name), {cpu})
    result_path, checkpoint = out/"results.json", out/"qc_before_effects.json"
    result = dict(experiment=EXP, hypothesis="H198A", registration=PIN, status="running",
                  root=str(root), output=str(result_path), pre_effect_checkpoint=str(checkpoint),
                  files={}, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  environment=dict(python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__,
                                   Pillow=PIL.__version__, PyYAML=yaml.__version__, platform=platform.platform(),
                                   cpu_affinity=[cpu], gpu_used=None, cuda_used=None, seeds=[], deterministic_runs=1,
                                   command=shlex.join(sys.orig_argv), **native),
                  extraction=dict(coordinates="native x,y from upper left; inclusive windows",
                                  dark_core_max_gray=DARK, visible_edge_fraction=EDGE_FRACTION,
                                  center="median of flank median dark-stroke centerlines",
                                  tolerance="max(2, ceil(widest visible column thickness / 2))"),
                  source_context="Archive and literature at registration; both native panels print n=10 per arm, "
                                 "Vehicle FFB left, AAV9-sRAGE right. Captions identify mouse means ± SD and unpaired arms.",
                  sampling_scope="40 mouse-by-injury observations. Unique mice and cross-injury linkage unknown. "
                                 "Within-injury independence and t approximations are assumed. Individual values, "
                                 "normality, influence and field selection cannot be checked from group summaries. "
                                 "Bonferroni permits any between-injury dependence. Post-publication selection "
                                 "limits nominal coverage to a fixed-question interpretation.")
    reg = result["registration_check"] = checked(registration, root/BATCH, result["files"])
    if reg["status"] != "completed":
        result["status"] = "failed"
        write(result_path, result)
        return 1
    design = reg["design"]
    n = design["n_per_arm_per_injury"]
    confidence = design["two_sided_marginal_confidence"]
    minimum = design["minimum_coordinate_allowance_native_pixels"]
    result["fixed_n_precision"] = checked(precision, n, confidence, design["power_reference"])
    qc, summaries = {}, {}
    result.update(qc=qc, raw_summary=summaries)
    for key, cfg in design["inputs"].items():
        panel = qc[key] = checked(read_panel, root/BATCH, key, cfg, minimum, result["files"])
        axis = panel["calibration"] = checked(calibration, panel)
        arms = summaries[key] = {}
        for arm in ARMS:
            if panel["status"] == "completed":
                group = panel["groups"][arm]
                mean, sd = checked(arm_mean, group["mean"], axis), checked(arm_sd, group, axis)
            else:
                mean = sd = dict(status="UNINTERPRETABLE", reason=panel["reason"])
            arms[arm] = dict(n=n, mean=mean, sd=sd)
        write(result_path, result)
    write(checkpoint, result)  # Both panels, every probe, raw summaries and design power before any effect.

    analyses = result["analyses"] = {}
    for key, arms in summaries.items():
        axis = qc[key]["calibration"]
        delta = checked(injury_difference, arms, axis)
        analyses[key] = dict(arms=arms, difference=delta, welch=checked(welch, arms, delta, axis, n, confidence))
        write(result_path, result)
    cryo, barium = analyses["cryo"], analyses["barium"]
    analyses["finite_D"] = checked(finite_D, cryo["difference"], barium["difference"])
    analyses["population_D"] = checked(population_D, cryo["welch"], barium["welch"], design["combined_nominal_confidence"])
    analyses["published_p_diagnostic"] = checked(author_check, cryo, n, design["inputs"]["cryo"]["author_p"])
    requested = [analyses[k] for k in ("finite_D", "population_D", "published_p_diagnostic")]
    requested.append(result["fixed_n_precision"])
    all_caps = all(len(row["sd"].get("qualified_caps", [])) == 2 for arms in summaries.values() for row in arms.values())
    any_mean = any(row["mean"]["status"] == "completed" for arms in summaries.values() for row in arms.values())
    result["status"] = ("completed" if all_caps and all(r["status"] == "completed" for r in requested)
                        else "partial" if any_mean else "failed")
    write(result_path, result)
    print(f"{EXP} {result['status']} {result_path}", flush=True)
    return int(result["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
