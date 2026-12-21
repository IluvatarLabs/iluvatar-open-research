"""Graphical H159A score for the registration.

Reader intake: inputs/landmarks/reader1.json and inputs/landmarks/reader2.json.
Each is one independent JSON object with "reader" (distinct nonblank identifier),
"grip" (left 5A, whole-limb grip) and "stain" (numerical S6A, Sirius-red area).
Write annotations independently on the named full page, without computed effects.

Each readable endpoint is an object with these fields:

  status "ok" (certifies panel, arm identities, linear axis and,
                     for each cap or dot set used, SEM identity or eight distinct mice)
  image_sha256 hash of this endpoint's grip.png or stain.png
  unit "gf" for grip; "%" for stain (tick values in percent)
  panel_xyxy [left, top, right, bottom] incl. ticks and all marks
  native_pixel_px one effective native source pixel in rendered pixels
                     (for vector marks use one rendered pixel)
  stroke_width_px full rendered stroke width; use a conservative maximum
                     for marks without an individual width
  ticks two objects {"value": numeric label, "xy": point};
                     use the lowest and highest labelled ticks of the same axis
  arms object with "GFP" and "active", each keyed by its printed
                     group assignment, regardless of left/right position

A point is [x, y] or [x, y, full_stroke_width_px]. All positions and lengths
are in original 300-DPI page pixels, zero-based from top left, x right, y down.
When viewing a magnified crop, convert back to the original full-page coordinates.
For each arm, prefer "mean": point and "sem_cap": {"side": "upper" or "lower",
"xy": point}. Prefer the upper cap if both can be read. If the mean and cap
cannot both be read in that arm, supply "dots": [point, ...] only when all
eight distinct centers are readable. Dot order is arbitrary. Centers are
matched in full-page x and y within the same arm and panel only. Never split
an overlap or use significance stars.
If neither method supplies an arm's SEM, retain its readable mean alone.
Use "ok" for mixed readings, including a mean alone in one arm. If supplying
only the two means, use "means_only" and give a reason. A missing arm SEM
withholds the population interval and p-value but permits the sample comparison.
For ambiguous panel/scale/arm identity or an unreadable arm mean with no
complete dot set, use {"status": "ambiguous", "reason": "..."} and retain any
partial landmarks. Unreadable marks may be omitted or null. Zero is a valid
coordinate or tick label.

score(batch_dir, inputs_dir) is called from the native production CWD. Results
include unadjusted p_zero for the caller's fixed family of three Holm tests.
"""
import hashlib
import json
import math
import sys
from itertools import product
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

from scipy.stats import t

# Native dispatch runs the caller from a separate NAS directory. The sibling
# prepare module owns the source identities, render geometry and stage contract.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.batch_159.prepare import BATCH, DPI, PAGE, PDF, REL, digest, mounted_stage, pdf_pins, require

N = 8
ALPHA = 0.05
FAMILY = 3
ARMS = ("GFP", "active")
MARGINS = {"grip": 15.4, "stain": 1.0}


class Mark(NamedTuple):
    x: float
    y: float
    radius: float

    @property
    def bounds(self):
        return self.y - self.radius, self.y + self.radius


def numeric(value, label):
    require(type(value) in (float, int) and math.isfinite(value), f"Expected finite number: {label}")
    return float(value)


def text_field(value, label):
    require(isinstance(value, str) and value.strip(), f"Missing {label}")
    return value.strip()


def present(value):
    return value is not None and value != "" and value != [] and value != {}


def hull(intervals):
    return min(pair[0] for pair in intervals), max(pair[1] for pair in intervals)


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def multiply(a, b):
    values = [x * y for x, y in product(a, b)]
    return min(values), max(values)


def combine_marks(marks):
    return fmean(m.y for m in marks), hull([m.bounds for m in marks])


def dot_sem(ys):
    # Sample SD (n-1 denominator) divided by sqrt(n).
    center = fmean(ys)
    return math.sqrt(math.fsum((y - center) ** 2 for y in ys) / (N * (N - 1)))


def parse_panel(raw, key, image):
    require(isinstance(raw, dict), f"Missing or blank {key} annotation")
    status = raw.get("status")
    require(status in ("ok", "means_only"), f"Reader withheld {key}: {raw.get('reason', status)}")
    require(raw.get("image_sha256") == image["sha256"], f"Reader used different {key} pixels")
    require(raw.get("unit") == ("gf" if key == "grip" else "%"), "Unknown or incorrect physical axis unit")
    native = numeric(raw["native_pixel_px"], "native_pixel_px")
    stroke = numeric(raw["stroke_width_px"], "stroke_width_px")
    require(min(native, stroke) > 0, "Unresolved native pixel size or stroke width")
    left, top, right, bottom = [numeric(v, "panel_xyxy") for v in raw["panel_xyxy"]]
    require(0 <= left < right < image["width_px"] and 0 <= top < bottom < image["height_px"],
            "Panel box is outside full-page pixel centers")

    def point(values):
        require(isinstance(values, list) and len(values) in (2, 3), "Expected [x,y] or [x,y,stroke_width]")
        x, y = [numeric(v, "landmark") for v in values[:2]]
        width = numeric(values[2], "landmark stroke") if len(values) == 3 else stroke
        require(left <= x <= right and top <= y <= bottom and width > 0, "Mark outside panel or invalid width")
        return Mark(x, y, max(native, width / 2))

    ticks = sorted([(numeric(tick["value"], "tick label"), point(tick["xy"])) for tick in raw["ticks"]],
                   key=lambda tick: tick[0])
    require(len(ticks) == 2 and ticks[0][0] < ticks[1][0] and ticks[0][1].y > ticks[1][1].y,
            "Two distinct labelled ticks increasing upward are required")
    arms = raw["arms"]
    require(set(arms) == set(ARMS) and all(isinstance(arms[a], dict) for a in ARMS), "Unresolved arm labels")
    groups = {}
    for a in ARMS:
        mean_xy = arms[a].get("mean")
        sem_cap = arms[a].get("sem_cap")
        dots = arms[a].get("dots")
        if (status == "ok" and present(mean_xy) and isinstance(sem_cap, dict)
                and present(sem_cap.get("xy")) and sem_cap.get("side") in ("upper", "lower")):
            mean, cap = point(mean_xy), point(sem_cap["xy"])
            sign = 1 if sem_cap["side"] == "upper" else -1
            sem = sign * (mean.y - cap.y)
            require(sem > 0, f"{a} labelled SEM cap does not lie on its indicated side of the mean")
            groups[a] = {"mean": mean, "cap": cap, "side": sign, "sem": sem, "x": mean.x}
        elif status == "ok" and isinstance(dots, list) and len(dots) == N and all(map(present, dots)):
            points = [point(v) for v in dots]
            require(len({(p.x, p.y) for p in points}) == N, f"{a} has repeated dot centers")
            groups[a] = {"dots": points, "x": fmean(p.x for p in points)}
        else:
            require(present(mean_xy), f"{a} has neither a complete eight-dot reading nor a readable mean")
            mean = point(mean_xy)
            groups[a] = {"mean": mean, "x": mean.x}
    x0, x1 = (groups[a]["x"] for a in ARMS)
    require(x0 != x1, "Arms occupy the same horizontal center")
    for a, other in (("GFP", "active"), ("active", "GFP")):
        group = groups[a]
        if "cap" in group:
            x = group["cap"].x
            require(abs(x - group["x"]) < abs(x - groups[other]["x"]), f"{a} SEM cap arm is ambiguous")
    return {"ticks": ticks, "groups": groups, "gfp_left": x0 < x1, "box": (left, top, right, bottom)}


def axis_calibration(panels):
    labels = [tuple(v for v, _ in p["ticks"]) for p in panels]
    require(labels[0] == labels[1], "Readers disagree on the labelled calibration ticks")
    (left, top, right, bottom), (l2, t2, r2, b2) = [p["box"] for p in panels]
    require(max(left, l2) < min(right, r2) and max(top, t2) < min(bottom, b2), "Reader panel boxes are disjoint")
    require(panels[0]["gfp_left"] == panels[1]["gfp_left"], "Readers disagree on arm assignment")
    low, high = [combine_marks([p["ticks"][i][1] for p in panels]) for i in (0, 1)]
    separation = subtract(low[1], high[1])
    require(separation[0] > 0, "Calibration boxes permit zero or reversed scale")
    dv = labels[0][1] - labels[0][0]
    return {"tick_values": labels[0], "low_y": low[0], "low_y_bounds": low[1],
            "high_y": high[0], "high_y_bounds": high[1], "units_per_upward_px": dv / (low[0] - high[0]),
            "scale_bounds": (dv / separation[1], dv / separation[0]), "GFP_left": panels[0]["gfp_left"]}


def dot_matches(dot_sets):
    """Indices of the same physical mark across readings. Refuse a forced assignment."""
    if len(dot_sets) == 1:
        return [(i,) for i in range(N)]
    first, second = dot_sets
    distances = [[math.hypot(a.x - b.x, a.y - b.y) for b in second] for a in first]

    def nearest(row):
        best = min(row)
        require(row.count(best) == 1, "Tied nearest dot centers between readings")
        return row.index(best)

    forward = [nearest(row) for row in distances]
    reverse = [nearest(col) for col in zip(*distances)]
    require(all(reverse[j] == i for i, j in enumerate(forward)), "No unambiguous two-reader dot correspondence")
    return list(enumerate(forward))


def arm_summary(groups):
    """Center two independent readings; take hulls of mark boxes, never pool mice."""
    mean_centers, mean_boxes, sem_centers, sem_upper = [], [], [], []
    dot_sets = [g["dots"] for g in groups if "dots" in g]
    trace = {"reader_methods": ["dots" if "dots" in g else "mean_sem" if "cap" in g else "mean_only"
                                for g in groups]}
    if dot_sets:
        matches = dot_matches(dot_sets)
        landmarks = [[dots[i] for dots, i in zip(dot_sets, pair)] for pair in matches]
        centers, boxes = zip(*(combine_marks(marks) for marks in landmarks))
        trace.update(dot_indices_zero_based=matches, dot_centers_y=centers, dot_boxes_y=boxes)
        mean_centers.append(fmean(centers))
        mean_boxes.append((fmean(lo for lo, _ in boxes), fmean(hi for _, hi in boxes)))
        sem_centers.append(dot_sem(centers))
        # SEM is a norm of centered coordinates. Its maximum on a box occurs
        # at a vertex; enumerate all 2^8, without matching mice across panels.
        sem_upper.append(max(dot_sem(ys) for ys in product(*boxes)))
    for group in groups:
        if "mean" in group:
            mean_centers.append(group["mean"].y)
            mean_boxes.append(group["mean"].bounds)
    mean_box = hull(mean_boxes)
    for group in groups:
        if "cap" in group:
            sem_centers.append(group["sem"])
            cap_box = group["cap"].bounds
            # Allow either reader's mean and the adverse identifiable cap;
            # a lower cap denotes the same SEM length as an upper one.
            upper = mean_box[1] - cap_box[0] if group["side"] == 1 else cap_box[1] - mean_box[0]
            sem_upper.append(upper)
    variance_readable = all("cap" in g or "dots" in g for g in groups)
    return {**trace, "mean_y": fmean(mean_centers), "mean_y_bounds": mean_box,
            "sem_px": fmean(sem_centers) if variance_readable else None,
            "sem_upper_px": max(sem_upper) if variance_readable else None}


def sampling_interval(effect_bounds, se, df, alpha):
    half_width = float(t.isf(alpha / 2, df)) * se
    return [effect_bounds[0] - half_width, effect_bounds[1] + half_width]


def calculate(key, panels, result):
    axis = axis_calibration(panels)
    scale = axis["units_per_upward_px"]
    arms = {a: arm_summary([p["groups"][a] for p in panels]) for a in ARMS}
    for arm in arms.values():
        arm["n_mice"] = N
        arm["mean"] = axis["tick_values"][0] + scale * (axis["low_y"] - arm["mean_y"])
        arm["sem"] = None if arm["sem_px"] is None else arm["sem_px"] * scale
    gfp, active = (arms[a] for a in ARMS)
    # A shared intercept cancels before bounding the contrast. Increasing image
    # y points downward, so GFP y minus active y gives active minus GFP in units.
    effect = scale * (gfp["mean_y"] - active["mean_y"])
    delta_px = subtract(gfp["mean_y_bounds"], active["mean_y_bounds"])
    effect_bounds = multiply(delta_px, axis["scale_bounds"])
    margin = MARGINS[key]
    lo, hi = effect_bounds
    if key == "grip":
        point_pass, can_pass, can_fail = effect > margin, hi > margin, lo <= margin
    else:
        point_pass, can_pass, can_fail = effect < margin, lo < margin, hi >= margin
    result.update(calibration=axis, arms=arms, active_minus_GFP=effect, effect_pixel_bounds=delta_px,
                  reading_only_bounds=effect_bounds, point_margin_met=point_pass,
                  possible_point_pass=can_pass, possible_point_fail=can_fail,
                  reading_error_changes_point_decision=can_fail if point_pass else can_pass,
                  relative_difference_percent=100 * effect / gfp["mean"] if gfp["mean"] != 0 else None)
    if gfp["mean"] == 0:
        result["relative_difference_reason"] = "The central GFP mean is zero."
    if any(arm["sem"] is None for arm in arms.values()):
        result.update(status="uninterpretable", reason="Both means readable; SEM not qualified by both readers")
        return
    se = math.hypot(gfp["sem"], active["sem"])
    if se == 0:
        result.update(status="uninterpretable", reason="Zero combined sampling variance at the central reading")
        return
    # Welch-Satterthwaite with an arm-level SEM already incorporating n.
    df = (N - 1) / math.fsum((arm["sem"] / se) ** 4 for arm in arms.values())
    outer_se = axis["scale_bounds"][1] * math.hypot(gfp["sem_upper_px"], active["sem_upper_px"])
    outer = sampling_interval(effect_bounds, outer_se, N - 1, ALPHA / FAMILY)
    if key == "grip":
        support, refute = outer[0] > margin, outer[1] < margin
    else:
        support, refute = outer[1] < margin, outer[0] > margin
    result.update(status="completed", decision="SUPPORTED" if support else "REFUTED" if refute else "INCONCLUSIVE",
                  se=se, df=df, ci95=sampling_interval((effect, effect), se, df, ALPHA),
                  bonferroni_ci=sampling_interval((effect, effect), se, df, ALPHA / FAMILY),
                  p_zero=float(2 * t.sf(abs(effect) / se, df)), outer_se_upper=outer_se,
                  outer_df=N-1, outer_ci95=sampling_interval(effect_bounds, outer_se, N-1, ALPHA),
                  outer_bonferroni_ci=outer, support_margin_boundary_exclusive=outer[0] if key == "grip" else outer[1])


def direct_file(path):
    require(path.resolve(strict=True) == path, f"Redirected run file: {path}")
    return path


def read_annotation(path):
    record = {"file": str(path)}
    try:
        raw = direct_file(path).read_bytes()
        record["sha256"] = hashlib.sha256(raw).hexdigest()
        doc = json.loads(raw)
        require(isinstance(doc, dict), "Reader file must contain a JSON object")
        record["reader"] = text_field(doc.get("reader"), "reader identity")
        return record, doc
    except (OSError, ValueError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record, {}


def endpoint(key, readers, inputs, pins):
    result = {"status": "uninterpretable", "decision": "UNINTERPRETABLE", "p_zero": None,
              "unit": "gf" if key == "grip" else "percentage points", "margin": MARGINS[key],
              "ci95": None, "bonferroni_ci": None, "outer_bonferroni_ci": None, "outer_ci95": None,
              "point_margin_met": None, "possible_point_pass": None, "possible_point_fail": None,
              "reading_error_changes_point_decision": None, "readers": []}
    try:
        for meta, doc in readers:
            raw = doc.get(key)
            entry = dict(meta)
            result["readers"].append(entry)
            json.dumps(raw, allow_nan=False)  # Never put nonfinite JSON in the native receipt.
            entry["annotation"] = raw
        receipt_path = inputs.parent / "prepare" / REL / "results.json"
        source = json.loads(direct_file(receipt_path).read_bytes())["exp_159_render"]
        image = source["images"][key]
        result["render"] = {**image, "receipt": str(receipt_path), "page": source["page"], "dpi": source["dpi"],
                            "page_box": source["page_box"], "renderer": source["renderer"]}
        require(source["page"] == PAGE and source["dpi"] == DPI and source["page_box"] == "MediaBox",
                "Incorrect page, raster scale or page box in prepare receipt")
        require(image["status"] == "ok" and image["pdf"] == PDF[key] and image["pdf_sha256"] == pins[key],
                f"{key} has no qualified original PDF render")
        path = direct_file(inputs / "landmarks" / f"{key}.png")
        require(image["path"] == f"landmarks/{key}.png" and digest(path) == image["sha256"],
                f"{key} PNG differs from the native preparation receipt")
        for meta, _ in readers:
            require("error" not in meta, meta.get("error"))
        require(readers[0][0]["reader"] != readers[1][0]["reader"], "Two distinct independent readers required")
        withheld = []
        for entry in result["readers"]:
            raw = entry["annotation"]
            if not present(raw) or isinstance(raw, dict) and raw.get("status") in ("ambiguous", "unreadable"):
                why = raw.get("reason") if isinstance(raw, dict) else None
                withheld.append(f"{entry['reader']}: {why or 'blank or unresolved endpoint'}")
        if withheld:
            result["reason"] = "; ".join(withheld)
            return result
        panels = [parse_panel(entry["annotation"], key, image) for entry in result["readers"]]
        calculate(key, panels, result)
    except (OSError, KeyError, IndexError, ValueError, TypeError, ArithmeticError) as exc:
        result.update(status="failed", decision="UNINTERPRETABLE", p_zero=None,
                      reason=f"{type(exc).__name__}: {exc}")
    return result


def both(values):
    """AND in which a known false decides the conjunction even with a missing arm."""
    if False in values:
        return False
    return None if None in values else True


def score(batch_dir, inputs_dir):
    """Archival analysis module."""
    _, inputs = mounted_stage("production")
    require(Path(batch_dir).resolve(strict=True) == BATCH and Path(inputs_dir).resolve(strict=True) == inputs,
            "Expected registered batch directory and mounted iteration_159 inputs")
    pins = pdf_pins()
    readers = [read_annotation(inputs / "landmarks" / name) for name in ("reader1.json", "reader2.json")]
    endpoints = {key: endpoint(key, readers, inputs, pins) for key in PDF}
    decisions = [rec["decision"] for rec in endpoints.values()]
    joint = ("REFUTED" if "REFUTED" in decisions else
             "SUPPORTED" if all(d == "SUPPORTED" for d in decisions) else "INCONCLUSIVE")
    point = both([rec["point_margin_met"] for rec in endpoints.values()])
    could_pass = both([rec["possible_point_pass"] for rec in endpoints.values()])
    can_fail = [rec["possible_point_fail"] for rec in endpoints.values()]
    could_fail = True if True in can_fail else None if None in can_fail else False
    return {**endpoints, "decision": joint, "both_point_margins": point,
            "reading_error_changes_joint_point_decision": (could_fail if point else could_pass) if point is not None else None,
            "reading_error_interpretation": "True means the conservative envelope cannot exclude a classification change.",
            "method": "Approximate graphical estimates. Central readings give equal weight to the two readers. "
                      "One independent mouse per observation, eight per group. Welch permits unequal arm variances. "
                      "Plots cannot establish raw-outcome normality, randomization or blinding. "
                      "The simultaneous outer intervals relax dependence among landmarks and use seven df; "
                      "their extreme bounds need not be jointly attainable."}
