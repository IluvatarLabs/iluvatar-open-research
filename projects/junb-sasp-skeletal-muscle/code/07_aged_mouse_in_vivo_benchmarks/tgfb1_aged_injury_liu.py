"""Mouse-level H195A analysis, for audited local CPU dispatch.

All scientific parameters come from experiments/batch_195/brief.md
and design.yaml. Exact worksheet labels, formats and coordinates come from
source_layout.md in that registration. Mouse IDs are local to each panel.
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
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import scipy
from openpyxl.utils.cell import get_column_letter, range_boundaries
from scipy import optimize, stats


EXP = "exp_195_liu"
PIN = "cac7c0989ac9893ab560a080878b6bc986130f26"
NAS = Path("<DATA_ROOT>")
SOURCE = Path("experiments/batch_194/storage/sources/discovery/41467_2025_66582_MOESM4_ESM.xlsx")
SHA256 = "ed7c21dccb42509d79ad7f0fc8c1ccf017679a0aa36c1977e969f145369a903c"
ARMS = ("vehicle", "TGFβ1")
BOUNDARY = 400
CLOSURE_TOL = 0.001
SIZE_MARGIN, RATIO_MARGIN = 10, 1.25
SIZE_REFERENCES, RATIO_REFERENCES = (5, 10, 15), (1.10, 1.25, 1.50)
POINTWISE, COMPONENT = 0.95, 0.975
DESIGN_ALPHA, TARGET_POWER, DEPARTURES = 0.025, 0.80, (0.5, 1, 2)


@dataclass(frozen=True)
class Panel:
    sheet: str
    marker: str
    title: str
    area: str
    counts: tuple
    control: str = "Vehicle"
    bins: tuple = ()


PANELS = {
    "early_fiber": Panel("Fig. 7", "H2", "Fig. 7l", "H3:P11", (4, 4), "Vehicle",
                         ("0-200", "200-400", "400-600", "600-800", "800-1000",
                          "1000-1200", "1200-1400", "1400+")),
    "late_collagen": Panel("Supp. Fig. 8", "B18", "Supp. Fig. 8e", "B19:C25", (5, 6)),
    "late_fiber": Panel("Supp. Fig. 8", "B2", "Supp. Fig. 8c", "B3:K14", (4, 5), "Saline",
                        ("0-200", "200-400", "400-800", "800-1200", "1200-1600", "1600-2000",
                         "2000-2400", "2400-2800", "2800-3200", "3200-3600", "3600+")),
    "early_collagen": Panel("Fig. 7", "K13", "Fig. 7p", "K14:L19", (5, 5)),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unavailable(reason):
    return {"status": "UNINTERPRETABLE", "reason": reason}


def finite(value):
    result = float(value)
    require(math.isfinite(result), "Nonfinite numerical result")
    return result


def verify_nas(path):
    require(path.is_relative_to(NAS), f"Path resolves outside the NAS: {path}")
    # Verify the actual filesystem, including when autofs is present underneath CIFS.
    mounts = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(path), "-o", "TARGET,FSTYPE"], text=True
    ).splitlines()
    require(f"{NAS} cifs" in mounts, f"Mounted project NAS required for {path}, found {mounts}")


def output_directory():
    directory = os.environ.get("MUSCLE195_OUTPUT")
    require(directory, "Set MUSCLE195_OUTPUT to a fresh NAS directory")
    out = Path(directory).resolve()
    ancestor = out
    while not ancestor.exists():
        ancestor = ancestor.parent
    verify_nas(ancestor)
    out.mkdir(parents=True, exist_ok=True)
    verify_nas(out)
    require(not any(out.iterdir()), f"Output directory must be empty: {out}")
    return out


def persist(path, result):
    payload = json.dumps({EXP: result}, indent=2, ensure_ascii=False, allow_nan=False)
    tmp = path.with_name(".results.json.tmp")
    tmp.write_text(payload + "\n", encoding="utf-8")
    tmp.replace(path)


def panel_rows(book, spec):
    require(spec.sheet in book.sheetnames, f"Missing sheet {spec.sheet}")
    ws = book[spec.sheet]
    require(ws[spec.marker].value == spec.title, f"Unexpected panel marker at {spec.sheet}!{spec.marker}")
    left, top, right, bottom = range_boundaries(spec.area)
    rows = list(ws.iter_rows(min_row=top, max_row=bottom + 1, min_col=left, max_col=right + 1))
    require(len(rows) == bottom - top + 2 and all(len(r) == right - left + 2 for r in rows),
            f"Incomplete panel rectangle {spec.area}")
    require(all(c.value is None for c in rows[-1]) and all(r[-1].value is None for r in rows),
            f"Occupied separator beyond registered panel {spec.area}")
    return [r[:-1] for r in rows[:-1]]


def number(cell, coordinate, fmt):
    value = cell.value
    require(cell.data_type == "n" and type(value) in (int, float) and math.isfinite(value),
            f"Missing or nonfinite numeric measurement at {coordinate}")
    require(cell.number_format == fmt, f"Unexpected Excel number format at {coordinate}")
    return float(value)


def arm_stats(scores):
    return {
        "n": len(scores), "mean": finite(np.mean(scores)),
        "sd": 0.0 if np.all(scores == scores[0]) else finite(np.std(scores, ddof=1)),
        "min": float(np.min(scores)), "max": float(np.max(scores)),
    }


def welch(control, treated, levels, ratio):
    """Fit on the analysis scale. Exponentiate both log CI limits for ratios."""
    if np.all(control == control[0]) and np.all(treated == treated[0]):
        return {key: unavailable("Zero within-arm variance in both arms") for key in levels}
    try:
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            fit = stats.ttest_ind(treated, control, equal_var=False, alternative="two-sided")
        df = finite(fit.df)
        require(df > 0, "Undefined Welch degrees of freedom")
    except (ValueError, ArithmeticError) as exc:
        return {key: unavailable(str(exc)) for key in levels}
    intervals = {}
    for key, level in levels.items():
        try:
            ci = fit.confidence_interval(confidence_level=level)
            bounds = [finite(ci.low), finite(ci.high)]
            if ratio:
                bounds = [finite(math.exp(b)) for b in bounds]
            intervals[key] = {"status": "estimable", "confidence": level, "bounds": bounds, "df": df,
                              "warnings": [str(w.message) for w in messages]}
        except (ValueError, ArithmeticError) as exc:
            intervals[key] = unavailable(str(exc))
    return intervals


def point(control, treated, ratio):
    delta = finite(np.mean(treated) - np.mean(control))
    return finite(math.exp(delta)) if ratio else delta


def contrast(groups, *, primary=False, ratio=False):
    levels = {"pointwise_95": POINTWISE}
    if primary:
        levels["simultaneous_component_97_5"] = COMPONENT
    control, treated = groups
    arms = {name: arm_stats(scores) for name, scores in zip(ARMS, groups)}
    estimate = point(control, treated, ratio)
    result = {
        "status": "estimable", "estimate": estimate, "arms_on_analysis_scale": arms,
        "welch": welch(control, treated, levels, ratio),
    }
    if ratio:
        result["mean_log_difference"] = point(control, treated, False)
        result["geometric_means"] = {arm: finite(math.exp(a["mean"])) for arm, a in arms.items()}
        ci = result["welch"]["pointwise_95"]
        # The registered one-sided 97.5% upper limit excludes ratios strictly above it.
        result["one_sided_97_5_upper_ratio"] = (
            {"status": "estimable", "upper": ci["bounds"][1], "excludes": "ratios strictly above upper"}
            if ci["status"] == "estimable" else ci.copy()
        )
    return result


def diagnostic(groups, labels, ratio=False):
    """Keep each deletion and observed order statistic for the research lead."""
    deletions, qq = [], {}
    for i, (arm, scores, ids) in enumerate(zip(ARMS, groups, labels)):
        theoretical, observed = stats.probplot(scores, dist="norm", fit=False)
        qq[arm] = {"normal_quantiles": theoretical.tolist(), "ordered_scores": observed.tolist()}
        for j, mouse in enumerate(ids):
            reduced = list(groups)
            reduced[i] = np.delete(scores, j)
            deletions.append({"arm": arm, "omitted_mouse": mouse, "estimate": point(*reduced, ratio)})
    estimates = [d["estimate"] for d in deletions]
    return {"leave_one_mouse_out": {"deletions": deletions, "envelope": [min(estimates), max(estimates)]},
            "normal_qq_on_analysis_scale": qq}


def fiber_panel(spec, rows, primary):
    left, top, _, bottom = range_boundaries(spec.area)
    headers = [[f"{arm}_{letter}" for letter in "abcdefghijklmnopqrstuvwxyz"[:n]]
               for arm, n in zip((spec.control, "TGFβ1"), spec.counts)]
    require([c.value for c in rows[0]] == ["Range", *headers[0], *headers[1]],
            "Fiber arm names, mouse IDs, order or counts differ from registration")
    require(tuple(row[0].value for row in rows[1:]) == spec.bins, "Unexpected native bin labels or order")
    mice = []
    for j, mouse in enumerate(headers[0] + headers[1], start=1):
        column = get_column_letter(left + j)
        fractions = [number(row[j], f"{column}{r}", "0.00000%")
                     for r, row in enumerate(rows[1:], start=top + 1)]
        require(all(0 <= x <= 1 for x in fractions), f"Fraction outside [0,1] for {mouse}")
        total = math.fsum(fractions)
        require(1 - CLOSURE_TOL <= total <= 1 + CLOSURE_TOL, f"Histogram closure failed for {mouse}: {total}")
        mice.append({"mouse": mouse, "arm": ARMS[int(j > spec.counts[0])],
                     "range": f"{column}{top + 1}:{column}{bottom}", "bin_fractions": fractions,
                     "fraction_sum": total})

    profile = []
    result = {"status": "completed", "bin_labels": spec.bins, "mice": mice, "cumulative_profile": profile,
              "units": "Native upper-bin shares in percent; TGFβ1 minus vehicle in percentage points"}
    for i, label in enumerate(spec.bins[1:], start=1):
        boundary = int(label.split("-")[0].rstrip("+"))
        values = np.array([100 * math.fsum(m["bin_fractions"][i:]) for m in mice])
        groups = np.split(values, [spec.counts[0]])
        at_400 = boundary == BOUNDARY
        endpoint = contrast(groups, primary=primary and at_400)
        profile.append({"bins_starting_at_um2": boundary,
                        "arm_means_percent": {a: s["mean"] for a, s in endpoint["arms_on_analysis_scale"].items()},
                        "difference_pp": endpoint["estimate"], "pointwise_95_pp": endpoint["welch"]["pointwise_95"]})
        if at_400:
            for mouse, value in zip(mice, values):
                mouse["upper_400_percent"] = float(value)
            result["upper_400_difference_pp"] = endpoint
            if primary:
                endpoint["diagnostics"] = diagnostic(groups, headers)
    return result


def collagen_panel(spec, rows, primary):
    left, top, _, _ = range_boundaries(spec.area)
    require([c.value for c in rows[0]] == [spec.control, "TGFβ1"], "Unexpected collagen arm labels or order")
    require(len(rows) == max(spec.counts) + 1, "Unexpected collagen panel height")
    mice, groups, labels = [], [], []
    for j, (arm, count) in enumerate(zip(ARMS, spec.counts)):
        column = get_column_letter(left + j)
        require(all(row[j].value is None for row in rows[count + 1:]), f"Extra mouse entry in column {column}")
        ids = [f"{column}{top + i}" for i in range(1, count + 1)]
        values = np.array([number(rows[i][j], mouse, "0.00000") for i, mouse in enumerate(ids, start=1)])
        labels.append(ids)
        groups.append(values)
        mice.extend({"mouse": m, "arm": arm, "raw": float(x),
                     "natural_log": math.log(x) if x > 0 else None} for m, x in zip(ids, values))
    result = {"status": "completed", "mice": mice, "raw_difference": contrast(groups),
              "units": "Relative collagen I fluorescence density, unmodified workbook scale"}
    nonpositive = [m["mouse"] for m in mice if m["raw"] <= 0]
    if nonpositive:
        result["geometric_ratio"] = unavailable(f"Nonpositive intensities at {', '.join(nonpositive)}")
        result["status"] = "partial"
    else:
        logged = [np.log(group) for group in groups]
        ratio = result["geometric_ratio"] = contrast(logged, primary=primary, ratio=True)
        if primary:
            ratio["diagnostics"] = diagnostic(logged, labels, ratio=True)
    return result


def precision(counts):
    """Registered two-sided equal-SD design reference, independent of observed scores."""
    n0, n1 = counts
    df = n0 + n1 - 2
    scale = math.sqrt(1 / n0 + 1 / n1)
    critical = finite(stats.t.isf(DESIGN_ALPHA / 2, df))

    def power(departure):
        ncp = departure / scale
        return finite(stats.nct.cdf(-critical, df, ncp) + stats.nct.sf(critical, df, ncp))

    upper = 1.0
    while power(upper) < TARGET_POWER:
        upper *= 2
    mde = optimize.brentq(lambda d: power(d) - TARGET_POWER, 0, upper)
    return {"status": "completed", "arm_ns": counts, "df": df, "alpha_two_sided": DESIGN_ALPHA,
            "t_critical": critical, "ci_97_5_half_width_sd_units": critical * scale,
            "power_at_departure_sd": {str(d): power(d) for d in DEPARTURES},
            "target_per_endpoint": TARGET_POWER, "minimum_detectable_departure_sd": mde,
            "power_at_solved_departure": power(mde)}


def endpoint_decisions(endpoint, margins, primary_margin, ratio):
    if endpoint["status"] != "estimable":
        return unavailable(endpoint["reason"])
    estimate = endpoint["estimate"]
    result = {"status": "estimable", "estimate": estimate, "primary_margin": primary_margin,
              "no_effect": 1 if ratio else 0, "intervals": {}, "sensitivity": []}
    for key, interval in endpoint["welch"].items():
        entry = interval.copy()
        if interval["status"] == "estimable":
            low, high = interval["bounds"]
            entry["includes_no_effect"] = low <= result["no_effect"] <= high
        result["intervals"][key] = entry
    for margin in margins:
        row = {"margin": margin, "finite_pass": estimate < margin if ratio else estimate >= margin}
        for key, interval in result["intervals"].items():
            state = "UNINTERPRETABLE"
            if interval["status"] == "estimable":
                low, high = interval["bounds"]
                supports = high < margin if ratio else low >= margin
                contradicts = low >= margin if ratio else high < margin
                state = "SUPPORTED" if supports else "CONTRADICTED" if contradicts else "INCONCLUSIVE"
            row[key] = state
        result["sensitivity"].append(row)
        if margin == primary_margin:
            result["finite"] = "POSITIVE" if row["finite_pass"] else "NEGATIVE"
            result["population"] = row["simultaneous_component_97_5"]
    return result


def decisions(panels):
    components = {}
    for name, key, refs, margin, ratio in (
        ("early_fiber", "upper_400_difference_pp", SIZE_REFERENCES, SIZE_MARGIN, False),
        ("late_collagen", "geometric_ratio", RATIO_REFERENCES, RATIO_MARGIN, True),
    ):
        panel = panels[name]
        endpoint = panel.get(key, unavailable(panel.get("reason", "Panel has no verified primary estimate")))
        components[name] = endpoint_decisions(endpoint, refs, margin, ratio)
    finite_states = [c.get("finite", "UNINTERPRETABLE") for c in components.values()]
    population_states = [c.get("population", "UNINTERPRETABLE") for c in components.values()]
    # A measured contradiction of either necessary condition suffices. An
    # unavailable component is never itself evidence against the hypothesis.
    def conjunction(states, positive, negative):
        if negative in states:
            return negative
        if "UNINTERPRETABLE" in states:
            return "UNINTERPRETABLE"
        return positive if all(s == positive for s in states) else "INCONCLUSIVE"

    return {"components": components, "finite_archive": conjunction(finite_states, "POSITIVE", "NEGATIVE"),
            "population": conjunction(population_states, "SUPPORTED", "CONTRADICTED"),
            "joint_coverage": "Nominal 95% Bonferroni using two approximate 97.5% Welch intervals."}


def main():
    root = Path(os.environ.get("MUSCLE195_ROOT") or Path.cwd()).resolve(strict=True)
    path = output_directory() / "results.json"
    program = Path(__file__).resolve(strict=True)
    panels = {name: {"status": "pending"} for name in PANELS}
    result = {
        "experiment": EXP, "hypothesis": "H195A", "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
        "registration": f"{PIN}:experiments/batch_195/brief.md", "program": str(program),
        "script_sha256": hashlib.sha256(program.read_bytes()).hexdigest(), "root": str(root), "output": str(path),
        "source": {"path": str(root / SOURCE), "expected_sha256": SHA256, "status": "pending"},
        "environment": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                        "openpyxl": openpyxl.__version__, "platform": platform.platform(),
                        "provider": "local", "device": "CPU", "gpu_used": None, "cuda_used": None,
                        "command": shlex.join(sys.orig_argv), "seeds": [], "deterministic": True},
        "design_reference": {"scope": "Two independent normal arms with common SD. Power is per endpoint for a "
                                      "departure from its practical boundary. Joint power is unmeasured."},
        "panels": panels, "errors": {},
        "interpretation_limits": [
            "Outcome-informed analysis of published mice. The practical margins have no validated biological calibration.",
            "Separate terminal cohorts. Each panel weights mice equally. The 19 primary mice are distinct. "
            "Cross-assay IDs and the total number of distinct mice including companions are unknown.",
            "Day 5 measures size among eMyHC-positive fibers. Selection into that pool can change its upper-bin share. "
            "Day 30 measures TA myofiber size. No per-fiber inference or individual trajectory.",
            "Body-weight randomization, open treatment administration, blinded image analysis. Panel-level sex, "
            "technical batch and arm-specific gain information are unavailable.",
            "Population intervals assume independent, approximately normal mouse scores on the analysis scale. "
            "Small arms cannot verify normality. Inspect order statistics, ranges and deletion envelopes.",
            "The log ratio assumes a common within-panel fluorescence scale. Normalization and additive background "
            "are unknown. Arm-specific gains or an additive offset prevent a proportional abundance interpretation.",
            "The four panels do not measure function, total fibrosis or human safety. No cross-harvest fluorescence "
            "comparison or project-wide significance claim.",
        ],
    }
    # Exclusive creation reserves an empty attempt even when two processes race.
    with path.open("x", encoding="utf-8") as stream:
        json.dump({EXP: result}, stream, ensure_ascii=False, allow_nan=False)
    for name in ("early_fiber", "late_collagen"):
        try:
            result["design_reference"][name] = precision(PANELS[name].counts)
        except Exception as exc:
            reason = result["errors"][f"design/{name}"] = f"{type(exc).__name__}: {exc}"
            result["design_reference"][name] = unavailable(reason)
    try:
        source = (root / SOURCE).resolve(strict=True)
        verify_nas(source)
        data = source.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        result["source"].update(resolved_path=str(source), observed_sha256=actual)
        require(actual == SHA256, "Workbook SHA-256 differs from registration")
        # Parse exactly the bytes whose digest was verified.
        book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=False)
    except Exception as exc:
        reason = result["errors"]["workbook"] = f"{type(exc).__name__}: {exc}"
        result["source"].update(unavailable(reason))
        for name in panels:
            panels[name] = unavailable(reason)
    else:
        result["source"]["status"] = "verified"
        try:
            for name, spec in PANELS.items():
                try:
                    rows = panel_rows(book, spec)
                    if spec.bins:
                        panel = fiber_panel(spec, rows, primary=name == "early_fiber")
                    else:
                        panel = collagen_panel(spec, rows, primary=name == "late_collagen")
                except Exception as exc:
                    reason = result["errors"][name] = f"{type(exc).__name__}: {exc}"
                    panel = unavailable(reason)
                panel.update(sheet=spec.sheet, marker=spec.title, marker_cell=spec.marker, range=spec.area,
                             registered_counts=dict(zip(ARMS, spec.counts)))
                panels[name] = panel
                result["decision"] = decisions(panels)
                persist(path, result)
        finally:
            book.close()
    result["decision"] = decisions(panels)
    statuses = [panel["status"] for panel in panels.values()]
    if all(status == "UNINTERPRETABLE" for status in statuses):
        result["status"] = "failed"
    elif result["errors"] or any(status != "completed" for status in statuses):
        result["status"] = "partial"
    else:
        result["status"] = "completed"
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    persist(path, result)
    print(f"{EXP} {result['status']} {path}", flush=True)
    return int(bool(result["errors"]))


if __name__ == "__main__":
    sys.exit(main())
