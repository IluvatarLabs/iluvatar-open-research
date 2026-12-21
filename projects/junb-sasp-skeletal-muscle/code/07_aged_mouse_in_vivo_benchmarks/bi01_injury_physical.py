"""H153_02 physical readouts for the batch 154 dispatch driver. No file writes.

Coordinates are inclusive, zero-based (left x, right x, first y, last y) on
the original JPEG, before enlargement. A band records an identifiable mark.
Its midpoint is a reading, not subpixel accuracy.
The batch_135 reader is the precedent for checking local ink on frozen bytes.
"""

import hashlib
import io
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import t


NAS = Path("<DATA_ROOT>")
ARMS = ("old_vehicle", "old_BI01")
LIMITED = "completed_with_registered_limitation"
TORQUE = {
    "file": "nolt-fig3.jpg", "size": (746, 954),
    "sha256": "11efd12d61a369eada60f32130751858950c40591a0e508b80094d9999d76dd9",
    "source": "lit_doi_10.1007_s11357-023-00976-2, Fig. 3a",
    "selection": "35d BaCl2, right of divider: OV open red and OS hatched red.",
    "units": "mN·m", "difference_units": "mN·m",
    "ticks": [(0, (50, 52, 284, 286)), (1.5, (50, 52, 131, 132)),
              (2.5, (50, 52, 29, 30))],
    # The OV lower cap has a free left wing. The OS upper cap spans the
    # centre point on both sides. Read each bar top away from its centre.
    "means": [(277, 283, 219, 220), (329, 335, 169, 169)],
    "caps": [(283, 288, 229, 229), (333, 349, 156, 156)],
    "cap_sides": ("lower", "upper"), "error": "SEM", "n": None,
}
REMODELING = {
    "file": "chambers-fig4.jpg", "size": (709, 294),
    "sha256": "83a5b9dab879f5751443087fa15075d517efbf54d82351fae51b31ba230be51f",
    "source": "lit_doi_10.1111_acel.70068, Fig. 4D",
    "selection": "Gray BaCl2 bar on the right of each pair, left pair old vehicle, right pair old senolytic.",
    "units": "% total tissue area R-CHP positive", "difference_units": "percentage points",
    "ticks": [(0, (360, 362, 261, 262)), (10, (360, 362, 233, 234)),
              (20, (360, 362, 205, 205)), (30, (360, 362, 177, 177))],
    "means": [(388, 394, 211, 212), (429, 438, 203, 204)],
    # The vehicle cap has a visible left wing beside the central dot.
    "caps": [(388, 394, 202, 203), None],
    "cap_sides": ("upper", None), "error": "SD", "n": (11, 9),
    "registered_limitation": "Overlapping animal dots obscure the injured BI01 R-CHP SD cap.",
}


def read_mark(channel, coords):
    """Validate the annotated horizontal span against ink and its two flanks."""
    left, right, first, last = coords
    rows = range(first - 1, last + 2)
    brightest = [max(channel.getpixel((x, y)) for x in range(left, right + 1))
                 for y in rows]
    # Brightest, rather than darkest, requires ink across the span. Green
    # detects both red and gray/black ink. 160 is the batch 135 ink cutoff.
    peak = max(brightest[1:-1])
    if peak >= 160 or peak >= min(brightest[0], brightest[-1]):
        raise ValueError(f"indistinct horizontal mark at {coords}, green maxima {brightest}")
    return {
        "xyxy_inclusive": [left, first, right, last], "y": (first + last) / 2,
        # Half the full band width plus half a pixel for the antialiased edge.
        "radius_px": max(1.0, (last - first + 2) / 2),
        "green_row_maxima_including_flanks": brightest,
    }


def bounds(mark):
    return np.array([mark["y"] - mark["radius_px"], mark["y"] + mark["radius_px"]])


def scaled(interval, scale):
    products = np.outer(interval, scale)
    return [float(products.min()), float(products.max())]


def axis_read(channel, spec):
    ticks = [dict(read_mark(channel, coords), value=value) for value, coords in spec["ticks"]]
    zero, top = ticks[0], ticks[-1]
    span = bounds(zero) - bounds(top)[::-1]
    if span[0] <= 0:
        raise ValueError("y-axis orientation changes within the calibration allowance")
    for tick in ticks[1:-1]:
        fraction = tick["value"] / top["value"]
        expected = (1 - fraction) * bounds(zero) + fraction * bounds(top)
        observed = bounds(tick)
        if expected[1] < observed[0] or observed[1] < expected[0]:
            raise ValueError(f"tick {tick['value']} incompatible with shared linear calibration")
    return {"ticks": ticks, "units_per_px": top["value"] / (zero["y"] - top["y"]),
            "units_per_px_range": (top["value"] / span[::-1]).tolist()}


def sampling_box(low, high):
    """Enclose the Nolt torque statistics in each continuous box in pixel space.

    Last dimension is vehicle mean, BI01 mean, vehicle cap, BI01 cap.
    A positive shared axis factor multiplies the CI and cancels from t and df.
    Point boxes give the nominal fixed-df statistics.
    """
    dmin, dmax = low[..., 0] - high[..., 1], high[..., 0] - low[..., 1]
    emin, emax = low[..., :2] - high[..., 2:], high[..., :2] - low[..., 2:]
    upper = np.array([side == "upper" for side in TORQUE["cap_sides"]])
    emin, emax = np.where(upper, emin, -emax), np.where(upper, emax, -emin)
    if np.any(emin <= 0):
        raise ValueError("cap and mean overlap or reverse within their allowed readings")
    smin, smax = np.sqrt((emin**2).sum(axis=-1)), np.sqrt((emax**2).sum(axis=-1))
    df = 6  # Fig. 3 caption gives 7–12 per group; brief fixes df=6.
    critical = t.ppf(.975, df)
    hmin, hmax = critical * smin, critical * smax
    tmin = np.minimum(dmin / smin, dmin / smax)
    tmax = np.maximum(dmax / smin, dmax / smax)
    return {"lower95": (dmin - hmax, dmax - hmin), "upper95": (dmin + hmin, dmax + hmax),
            "one_sided_p": (t.sf(tmax, df), t.sf(tmin, df)), "df": df, "se": (smin, smax)}


def reread(marks, axis):
    """Bound interior readings, using actual grid vertices only as witnesses."""
    center = np.array([mark["y"] for mark in marks])
    radius = np.array([mark["radius_px"] for mark in marks])
    nominal = sampling_box(center, center)
    unit = axis["units_per_px"]
    result = {"conditional_ci95": [float(nominal[k][0] * unit) for k in ("lower95", "upper95")],
              "se_difference": float(nominal["se"][0] * unit), "df": nominal["df"],
              "one_sided_p": float(nominal["one_sided_p"][0])}
    # Subdivision tightens conservative enclosures when a boundary is close.
    # No grid is assumed to contain the continuous worst case.
    for subdivisions in (2, 4, 8, 16):
        fractions = np.linspace(-1, 1, subdivisions + 1)
        grid = center + radius * np.array(list(product(fractions, repeat=4)))
        left = np.array(list(product(fractions[:-1], repeat=4)))
        box = sampling_box(center + radius * left, center + radius * (left + 2 / subdivisions))
        witness = sampling_box(grid, grid)
        ranges, flags = {}, {}
        for key, boundary in (("lower95", 0), ("upper95", 0), ("one_sided_p", .05)):
            lo, hi = float(np.min(box[key][0])), float(np.max(box[key][1]))
            ranges[key] = [lo, hi] if key == "one_sided_p" else scaled((lo, hi), axis["units_per_px_range"])
            w = witness[key][0]
            # p < .05 and a CI limit > 0 are strict boundaries.
            if key == "one_sided_p":
                all_low, all_high, crosses = hi < boundary, lo >= boundary, w.min() < boundary <= w.max()
            else:
                all_low, all_high, crosses = hi <= boundary, lo > boundary, w.min() <= boundary < w.max()
            flags[key] = ("all_below" if all_low else "all_above" if all_high else
                          "crosses" if crosses else "unresolved")
        if "unresolved" not in flags.values():
            break
    p = witness["one_sided_p"][0]
    worst = int(np.argmax(p))
    # A single failing witness excludes universal passage. A positive call
    # needs a proof for the entire continuous box, including shared tick error.
    passes = True if ranges["one_sided_p"][1] < .05 else False if p[worst] >= .05 else None
    result.update(reread_outer_bounds=ranges, reread_boundary_flags=flags,
                  subdivisions_per_mark=subdivisions, passes_one_sided_for_every_reading=passes,
                  largest_witnessed_p=float(p[worst]), witness_y_mean_V_BI01_cap_V_BI01=grid[worst].tolist())
    return result


def endpoint(inputs, spec):
    out = {"status": "failed", "source": spec["source"], "file": spec["file"],
           "selection": spec["selection"], "arm_units": spec["units"],
           "difference_units": spec["difference_units"], "error_bar": spec["error"],
           "sampling_model": "Independent animals between treatment arms, conditional on the source cohort.",
           "n_source": list(spec["n"]) if spec["n"] else "7–12 per group; exact arm counts unknown",
           "errors": {}, "arms": {}}
    path = (inputs / spec["file"]).resolve(strict=True)
    if not NAS.is_mount() or not path.is_relative_to(NAS) or path.stat().st_dev != NAS.stat().st_dev:
        raise ValueError(f"input is outside the mounted project NAS: {path}")
    data = path.read_bytes()
    out["sha256"] = hashlib.sha256(data).hexdigest()
    if out["sha256"] != spec["sha256"]:
        raise ValueError(f"{path}: SHA-256 {out['sha256']} differs from registered {spec['sha256']}")
    with Image.open(io.BytesIO(data)) as image:
        out["native_dimensions"] = list(image.size)
        if image.size != spec["size"]:
            raise ValueError(f"{path}: dimensions {image.size}, expected {spec['size']}")
        channel = image.convert("RGB").getchannel("G")

    def capture(key, fn, *args):
        try:
            return fn(*args)
        except (ValueError, ArithmeticError) as exc:
            out["errors"][key] = str(exc)
            return None

    axis = out["axis"] = capture("axis", axis_read, channel, spec)
    means, caps = [], []
    for i, name in enumerate(ARMS):
        mean = capture(f"{name}.mean", read_mark, channel, spec["means"][i])
        coords = spec["caps"][i]
        cap = capture(f"{name}.cap", read_mark, channel, coords) if coords is not None else None
        means.append(mean)
        caps.append(cap)
        arm = out["arms"][name] = {"mean_mark": mean, "cap_mark": cap, "cap_side": spec["cap_sides"][i]}
        if axis and mean:
            arm["mean"] = (axis["ticks"][0]["y"] - mean["y"]) * axis["units_per_px"]
            if cap:
                sign = 1 if spec["cap_sides"][i] == "upper" else -1
                if sign * (mean["y"] - cap["y"]) <= mean["radius_px"] + cap["radius_px"]:
                    out["errors"][f"{name}.cap"] = "cap side or separation unresolved within reading allowance"
                    caps[i] = None
                else:
                    arm[spec["error"]] = sign * (mean["y"] - cap["y"]) * axis["units_per_px"]
        if coords is None:
            arm[spec["error"]] = None
            arm["status"] = LIMITED if axis and mean else "partial"
        else:
            arm["status"] = "complete" if spec["error"] in arm else "partial" if mean or cap else "failed"
    if axis and all(means):
        vehicle, treated = means
        out["difference_BI01_minus_vehicle"] = (vehicle["y"] - treated["y"]) * axis["units_per_px"]
        graph = scaled(bounds(vehicle) - bounds(treated)[::-1], axis["units_per_px_range"])
        out["graphical_interval"] = graph
        out["released_direction"] = "positive" if graph[0] > 0 else "negative" if graph[1] < 0 else "unresolved"
        if all(caps):
            out["sampling"] = capture("sampling", reread, means + caps, axis)
    if "registered_limitation" in spec:
        out["registered_limitation"] = spec["registered_limitation"]
        out["sampling"] = {"conditional_ci95": None, "one_sided_p": None,
                           "passes_one_sided_for_every_reading": None}
    out["status"] = "partial" if out["errors"] else LIMITED if "registered_limitation" in spec else "complete"
    return out


def measure(inputs_path) -> dict:
    """Return two independent endpoint records and the registered intersection–union decision."""
    result = {}
    endpoints = ("exp_154_torque", "exp_154_remodeling")
    for key, spec in zip(endpoints, (TORQUE, REMODELING)):
        try:
            result[key] = endpoint(Path(inputs_path), spec)
        except Exception as exc:  # An unreadable JPEG must not suppress the other endpoint.
            result[key] = {"status": "failed", "source": spec["source"], "file": spec["file"],
                           "errors": {"endpoint": f"{type(exc).__name__}: {exc}"}}
    records = list(result.values())
    signs = [item.get("released_direction") for item in records]
    joint = {
        "hypothesis": "H153_02", "contrast": "Old BI01 minus old vehicle, day 35, injured limb",
        "released_means": ("consistent" if signs == ["positive", "positive"] else
                           "contradicted" if "negative" in signs else "unresolved"),
        "conditional_intersection_union": "unresolved",  # The R-CHP test requires the unreadable BI01 SD.
        "rule": "Each endpoint must have one-sided p < 0.05 at every allowed reading.",
        "mouse_level_association": "unmeasured; no verified cross-assay animal identifiers",
    }
    # The driver persists only these endpoint keys and replaces a failed-hash
    # record. Keep the shared decision with either surviving endpoint.
    for record in records:
        record["physical_joint"] = joint
    return result
