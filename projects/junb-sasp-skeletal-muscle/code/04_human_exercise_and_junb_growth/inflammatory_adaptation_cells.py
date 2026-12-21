"""H172B. Digitize Ahmadi et al., Fig. 3C (PDF p. 5, printed p. 4).

The callable is an arm of measure.py. Scientific QC failures return diagnostics.
Parser, dependency and output errors propagate to the runner's failure record.
"""

import hashlib
import json
from itertools import combinations
from math import hypot
from pathlib import Path

import numpy as np
import pdfplumber
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import rankdata, spearmanr


PDF_SHA256 = "8a58e89b9fffaf2741988554e9481c246ba5f1f7cf5d9bb2890316858fef3c7d"
EXACT = 1e-5
NEAR = 0.24
DRAWS = 9999
SEED = 172

# Source-format constants in pdfplumber's (x, top) page points. The rightmost
# panel includes C, its axes and labels; its spines are offset from the ticks.
PANEL = (383, 571, 556, 709)
X_TICKS = np.linspace(422.919, 546.776, 5)  # printed 0.0 ... 0.4
TOP_TICKS = np.linspace(675.085, 595.518, 6)  # printed 0.0 ... 2.5, upward
FORMAT_TOL = 0.01  # source paths reported to 0.001 pt; includes paint rounding
DIAMETER = 2.653  # original four-cubic marker, independent of age and location


def _axes(page):
    left_spine, bottom_spine = 414.072, 683.925
    xs = sorted(line["x0"] for line in page.lines
                if abs(line["top"] - bottom_spine) < FORMAT_TOL
                and PANEL[0] < line["x0"] < PANEL[2]
                and line["width"] < FORMAT_TOL and line["height"] > 0)
    tops = sorted((line["top"] for line in page.lines
                   if abs(line["x1"] - left_spine) < FORMAT_TOL
                   and PANEL[1] < line["top"] < PANEL[3]
                   and line["height"] < FORMAT_TOL and line["width"] > 0), reverse=True)
    ok = (len(xs) == len(X_TICKS) and len(tops) == len(TOP_TICKS)
          and np.allclose(xs, X_TICKS, rtol=0, atol=FORMAT_TOL)
          and np.allclose(tops, TOP_TICKS, rtol=0, atol=FORMAT_TOL))
    return {"verified": bool(ok), "x_ticks_pdf_x": xs, "x_labels": [0, .1, .2, .3, .4],
            "y_ticks_pdf_top": tops, "y_labels": [0, .5, 1, 1.5, 2, 2.5],
            "rank_coordinates": "PDF x rightward; PDF y = page height minus top, upward"}


def _paint_paths(page):
    # Enumerate in PDF paint order, including intervening non-marker objects.
    # Axis numbers and checksum text are vector outlines in this same form.
    # A diameter match alone would not identify a scatter symbol.
    paths = []
    for ordinal, obj in enumerate(page.iter_layout_objects(page.layout), start=1):
        if not obj.get("path"):
            continue
        x = (obj["x0"] + obj["x1"]) / 2
        top = (obj["top"] + obj["bottom"]) / 2
        if not (PANEL[0] < x < PANEL[2] and PANEL[1] < top < PANEL[3]):
            continue
        shape = "".join(op[0] for op in obj["path"]).removesuffix("h")
        size_ok = max(abs(obj[k] - DIAMETER) for k in ("width", "height")) < FORMAT_TOL
        in_plot = (X_TICKS[0] - FORMAT_TOL <= x <= X_TICKS[-1] + FORMAT_TOL
                   and TOP_TICKS[-1] - FORMAT_TOL <= top <= TOP_TICKS[0] + FORMAT_TOL)
        if not size_ok and not (shape == "mcccc" and in_plot):
            continue
        # The four arcs start at the right extremum and visit bottom, left,
        # top, right in display coordinates. Reject similar-sized text paths.
        anchors_ok = False
        if shape == "mcccc" and size_ok:
            ends = [op[-1] for op in obj["path"] if op[0] != "h"]
            expected = [(obj["x1"], top), (x, obj["bottom"]), (obj["x0"], top),
                        (x, obj["top"]), (obj["x1"], top)]
            anchors_ok = bool(np.allclose(ends, expected, rtol=0, atol=FORMAT_TOL))
        if not in_plot and not anchors_ok:
            continue  # ordinary lettering outside the data window
        paths.append({"id": ordinal, "x": x, "top": top, "in_plot": bool(in_plot),
                      "geometry_ok": anchors_ok, "path": obj["path"], "fill": obj["fill"],
                      "stroke": obj["stroke"], "ink": obj["non_stroking_color"],
                      "outline_ink": obj["stroking_color"]})
    return paths


def _color(ink, value):
    # The registered figure uses DeviceRGB black; allow gray or RGB white
    # for a white interior. A non-stroking color is irrelevant on stroke-only paths.
    return ink in ((value,), (value, value, value), value)


def _markers(paths, height):
    markers, issues = [], []
    i = 0
    while i < len(paths):
        p = paths[i]
        i += 1
        ids = [p["id"]]
        contour = p
        outlined = p["stroke"] and _color(p["outline_ink"], 0)
        if p["geometry_ok"] and p["fill"] and not p["stroke"] and i < len(paths):
            q = paths[i]
            # The source paints the interior first. Match the immediately
            # following contour point-for-point; never merge by proximity alone.
            if (q["id"] == p["id"] + 1 and q["geometry_ok"] and q["stroke"]
                    and not q["fill"] and _color(q["outline_ink"], 0)):
                a, b = ([pt for op in z["path"] for pt in op[1:]] for z in (p, q))
                if np.allclose(a, b, rtol=0, atol=FORMAT_TOL):
                    ids.append(q["id"])
                    contour = q
                    outlined = True
                    i += 1
        age = None
        if p["geometry_ok"]:
            if outlined and (not p["fill"] or _color(p["ink"], 1)):
                age = "young"
            elif p["fill"] and _color(p["ink"], 0) and (outlined or not p["stroke"]):
                age = "older"
        marker = {"id": len(markers) + 1, "age": age, "paint_ids": ids,
                  "center_path_id": contour["id"], "x": contour["x"],
                  "y": height - contour["top"], "top": contour["top"]}
        markers.append(marker)
        if age is None:
            issues.append(f"Unidentified geometry or paint on marker {marker['id']}")
        # A center just beyond a terminal tick may still be on the plotted spine.
        # Keep complete circular glyphs across the panel for the visual ledger.
        if not (p["in_plot"] and contour["in_plot"]):
            marker["outside_tick_centers"] = True
        if age == "older" and p["fill"] and not outlined:
            issues.append(f"Unpaired filled marker {marker['id']}; its outline and multiplicity need source adjudication")
    return markers, issues


def _overlay(page, markers, path):
    # Both copies are the rendered original. Move labels into margins and
    # point leaders to the circumference so the source fill stays visible.
    view = page.crop(PANEL).to_image(resolution=288, antialias=True)
    original = view.original.convert("RGB")
    w, h = original.size
    margin, header = 58, 30
    canvas = Image.new("RGB", (2*w + 2*margin, h + header), "white")
    offset = w + margin
    canvas.paste(original, (0, header))
    canvas.paste(original, (offset, header))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    draw.text((6, 4), "Figure 3C | original", fill="black", font=font)
    draw.text((offset, 4), "Vector IDs | O: older, Y: young, ?: unidentified",
              fill="black", font=font)
    ordered = sorted(markers, key=lambda m: (m["x"], m["id"]))
    split = (len(ordered) + 1) // 2
    for left, group in [(True, ordered[:split]), (False, ordered[split:])]:
        for slot, m in enumerate(sorted(group, key=lambda m: (m["top"], m["id"]))):
            x = offset + (m["x"] - PANEL[0]) * view.scale
            y = header + (m["top"] - PANEL[1]) * view.scale
            edge = offset - 3 if left else offset + w + 3
            label_y = header + (slot + .5) * h / len(group)
            dx, dy = edge - x, label_y - y
            s = (DIAMETER * view.scale / 2 + 1) / max(1, hypot(dx, dy))
            color, prefix = {"older": ("#aa3900", "O"), "young": ("#005ba3", "Y"),
                             None: ("#8b008b", "?")}[m["age"]]
            draw.line([(x + s*dx, y + s*dy), (edge, label_y)], fill=color)
            draw.text((edge, label_y), f"{prefix}{m['id']:02d}", font=font,
                      fill=color, anchor="rm" if left else "lm")
    canvas.save(path)


def _coordinates(markers):
    return np.array([(m["x"], m["y"]) for m in markers], dtype=float).reshape(-1, 2)


def _tie_labels(values, tolerance):
    """Exact ties are transitive; never split one at a near-tie block boundary."""
    labels = np.empty(len(values), dtype=int)
    if not len(labels):
        return labels
    order = np.argsort(values, kind="stable")
    splits = np.flatnonzero(np.diff(values[order]) > EXACT) + 1
    lower, block = -np.inf, 0
    for exact_group in np.split(order, splits):
        if values[exact_group[-1]] - lower > tolerance:
            lower, block = values[exact_group[0]], block + 1
        labels[exact_group] = block
    return labels


def _rank_summary(coords, tolerance=EXACT, pooled_p=False):
    n = len(coords)
    labels = np.column_stack([_tie_labels(v, tolerance) for v in coords.T])
    defined = n >= 2 and all(np.ptp(v) for v in labels.T)
    rho = p = None
    if defined:
        # Average ranks are exactly representable half-integers. Computing the
        # centered dot product preserves the sign at an exact zero.
        ranks = 2 * rankdata(labels, axis=0) - (n + 1)
        x, y = ranks.T
        rho = float((x @ y) / np.sqrt((x @ x) * (y @ y)))
        if pooled_p and n > 2:
            p = float(spearmanr(*labels.T, alternative="two-sided").pvalue)
    return {"n": n, "rho": rho, "nominal_two_sided_p": p}


def _sign_bound(coords):
    """Enclose four times the unnormalized Spearman covariance, including ties.

    Twice a centered midrank is the sum of pairwise comparison signs for that
    observation. Write each axis as fixed signs F plus uncertain signs U. Each
    uncertain pair (i,j) contributes at most |F_i-F_j| to the cross term with
    the other fixed axis; |U_i| is at most the number of incident uncertain pairs.
    Bounding both cross terms and Ux.Uy permits every consistent ordering and
    equality, even some mutually incompatible choices. A straddling bound
    cannot establish that a sign reversal is attainable.
    """
    n = len(coords)
    fixed = np.zeros((2, n), dtype=int)
    uncertain = [[], []]
    degrees = np.zeros_like(fixed)
    for axis, v in enumerate(coords.T):
        for i, j in combinations(range(n), 2):
            delta = v[i] - v[j]
            # The one-ULP guard includes the boundary despite PDF float arithmetic.
            if abs(delta) <= NEAR + max(np.spacing(abs(v[i])), np.spacing(abs(v[j]))):
                uncertain[axis].append((i, j))
                degrees[axis, [i, j]] += 1
            else:
                sign = 1 if delta > 0 else -1
                fixed[axis, i] += sign
                fixed[axis, j] -= sign
    center = int(fixed[0] @ fixed[1])
    radius = int(degrees[0] @ degrees[1])
    for axis in (0, 1):
        other = fixed[1 - axis]
        radius += sum(abs(int(other[i] - other[j])) for i, j in uncertain[axis])
    lo, hi = center - radius, center + radius
    # One fixed strict comparison on each axis rules out constant ranks.
    defined = all(len(pairs) < n*(n-1)//2 for pairs in uncertain)
    return {"covariance_numerator_x4_bounds": [lo, hi], "always_defined": defined,
            "all_positive": defined and lo > 0, "all_nonpositive": defined and hi <= 0,
            "uncertain_pairs_per_axis": [len(pairs) for pairs in uncertain]}


def _bootstrap(coords):
    result = {"seed": SEED, "draws_requested": DRAWS, "draws_attempted": 0,
              "degenerate": 0, "valid": 0, "percentile_95": None,
              "scope": "Paired older-marker resampling, conditional on nominal plotted centers."}
    n = len(coords)
    if n < 4:
        return result
    labels = np.column_stack([_tie_labels(v, EXACT) for v in coords.T])
    draws = np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))
    ranks = rankdata(labels[draws], axis=1) - (n+1)/2
    x, y = ranks[:, :, 0], ranks[:, :, 1]
    denominator = np.sqrt((x*x).sum(axis=1) * (y*y).sum(axis=1))
    valid = denominator > 0
    result.update(draws_attempted=DRAWS, degenerate=int((~valid).sum()), valid=int(valid.sum()))
    if valid.any():
        rhos = (x*y).sum(axis=1)[valid] / denominator[valid]
        result["percentile_95"] = np.percentile(rhos, [2.5, 97.5]).tolist()
    return result


def measure(source: Path, output_dir: Path) -> dict:
    """Return arm B metrics and write the indexed overlay and raw vector evidence."""
    result = {"experiment": "exp_172_older_cells", "hypothesis": "H172B",
              "verdict": "UNINTERPRETABLE", "qc_failures": [], "pdf_page": 5,
              "published_pooled_rho": .54, "published_pooled_p": .008}
    issues = result["qc_failures"]
    if hashlib.sha256(source.read_bytes()).hexdigest() != PDF_SHA256:
        issues.append("Source differs from the registered Ahmadi PDF")
        return result

    with pdfplumber.open(source) as doc:
        page = doc.pages[4]
        axes = _axes(page)
        caption = " ".join(page.crop((35, 706, 567, 760)).extract_text().split())
        age_key = "Open circles: young. Closed circles: old." in caption
        if not axes["verified"]:
            issues.append("Printed panel-C axis/tick geometry not verified")
        if not age_key:
            issues.append("Panel caption does not verify the age key")
        paths = _paint_paths(page)
        markers, paint_issues = _markers(paths, page.height)
        issues.extend(paint_issues)
        overlay = output_dir / "figure_3c_indexed.png"
        _overlay(page, markers, overlay)
    raw = output_dir / "figure_3c_markers.json"
    raw.write_text(json.dumps({"axes": axes, "panel_x_top_bounds": PANEL, "markers": markers,
                               "paint_paths": paths}, indent=2, allow_nan=False) + "\n")
    result.update(axes=axes, caption_age_key_verified=age_key,
                  artifacts={"raw_markers_and_paints": raw.name, "indexed_overlay": overlay.name})

    known = [m for m in markers if m["age"] is not None]
    older = [m for m in known if m["age"] == "older"]
    young = [m for m in known if m["age"] == "young"]
    result["counts"] = {"older": len(older), "young": len(young),
                        "unidentified": len(markers) - len(known), "source_paints": len(paths)}
    if not (1 <= len(young) <= 7 and 4 <= len(older) <= 21):
        issues.append("Age counts outside enrollment ceilings or insufficient for older omissions")

    near_pairs = {"x": [], "y": []}
    duplicates = []
    for a, b in combinations(known, 2):
        for axis in near_pairs:
            distance = abs(a[axis] - b[axis])
            if distance <= NEAR + max(np.spacing(abs(a[axis])), np.spacing(abs(b[axis]))):
                near_pairs[axis].append({"ids": [a["id"], b["id"]], "separation_pt": distance})
        if max(abs(a[axis] - b[axis]) for axis in near_pairs) <= EXACT:
            duplicates.append([a["id"], b["id"]])
            # Original paint sequences and visible overlap must be adjudicated by the overlay reviewer.
    result.update(repeated_center_ids=duplicates, near_pairs=near_pairs,
                  exact_tie_points=EXACT, near_tie_full_separation_points=NEAR)

    pooled, old = _coordinates(known), _coordinates(older)
    # Two fixed, outcome-independent witnesses. A bound covering 0.54 alone
    # is not a recovered coefficient. Report both assignments even on failure.
    pooled_checks = {"nominal": _rank_summary(pooled, pooled_p=True),
                     "near_ties_low_anchored": _rank_summary(pooled, NEAR, pooled_p=True)}
    for name, check in pooled_checks.items():
        tol = EXACT if name == "nominal" else NEAR
        check["tie_blocks_in_axis_order"] = {
            axis: [[m["id"] for m, g in zip(known, groups) if g == label]
                   for label in np.unique(groups)]
            for axis, groups in zip(("x", "y"), [_tie_labels(v, tol) for v in pooled.T])}
        rho = check["rho"]
        check["matches_published_rounding"] = rho is not None and .535 <= rho < .545
    if not any(c["matches_published_rounding"] for c in pooled_checks.values()):
        issues.append("Neither fixed admissible pooled assignment recovers published rounding")
    result.update(pooled_validation=pooled_checks,
                  pooled_p_convention="SciPy two-sided asymptotic Spearman t approximation, df=n-2.",
                  tie_treatment="Exact ties receive midranks. The alternative merges whole exact "
                                "groups low to high only while their full span fits 0.24 pt.")

    old_nominal = _rank_summary(old)
    old_bound = _sign_bound(old)
    omissions = []
    if len(older) >= 4:
        for i, m in enumerate(older):
            subset = np.delete(old, i, axis=0)
            omissions.append({"omitted_id": m["id"], "rho": _rank_summary(subset)["rho"],
                              "sensitivity": _sign_bound(subset)})
    finite = [o["rho"] for o in omissions if o["rho"] is not None]
    result.update(older_rho=old_nominal["rho"], younger_rho=_rank_summary(_coordinates(young))["rho"],
                  older_sensitivity=old_bound, older_omissions=omissions,
                  older_omission_range=[min(finite), max(finite)] if finite else None,
                  undefined_omissions=len(omissions) - len(finite), older_bootstrap=_bootstrap(old))
    result["visual_qc"] = "PENDING: reconcile indexed overlay one-to-one with original glyphs and paint ledger"
    if issues:
        result["scientific_status"] = "UNINTERPRETABLE"
        result["estimate_scope"] = "Extraction diagnostics only; source identity or calibration checks failed"
        return result
    result["scientific_status"] = "PENDING_VISUAL_QC"
    result["verdict"] = "PENDING_VISUAL_QC"
    result["estimate_scope"] = "Provisional until marker coverage, age coding and all overlap multiplicities are verified"
    if old_bound["all_nonpositive"]:
        result["conditional_verdict"] = "NONPOSITIVE_OLDER"
    elif old_nominal["rho"] is None or len(finite) != len(omissions):
        result["conditional_verdict"] = "UNRESOLVED_UNDEFINED_RANKS"
    elif old_bound["all_positive"] and all(o["sensitivity"]["all_positive"] for o in omissions):
        result["conditional_verdict"] = "POSITIVE"
    elif old_nominal["rho"] > 0 and min(finite) <= 0:
        result["conditional_verdict"] = "FRAGILE_SINGLE_OMISSION"
    else:
        result["conditional_verdict"] = "UNRESOLVED_COORDINATE_SENSITIVITY"
    return result
