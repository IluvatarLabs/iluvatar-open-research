"""Petrocelli Figure 6l, H199A. Native local CPU dispatch only; see batch_199/brief.md."""

import hashlib
import io
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import PIL
import scipy
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage, stats


EXP = "exp_199_fap"
PIN = "21940bae166e74a487d6a88735f60854f3f8849f"
BATCH = Path("experiments/batch_199")
NAS = Path("<DATA_ROOT>")
# Zero-based native coordinates, half-open crops. Optical choices from direct
# inspection of the pinned page and Figure 6e legend, before computing effects.
ROI = (1600, 2790, 2580, 3470)
QC_CROP = (1450, 2734, 2610, 3595)
LEGEND_SHA = "58bc02cfe06b08a1a9e80c78a73e0d204acd416cacb4e5f127b26abf72e45bc8"
ARMS = ("placebo", "metformin")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, record):
    stage = path.with_suffix(".tmp")
    data = (json.dumps({EXP: record}, indent=2, allow_nan=False) + "\n").encode("utf-8")
    stage.write_bytes(data)
    stage.replace(path)
    return sha(data)


def on_nas(path):
    path = path.resolve()
    ancestor = next(p for p in (path, *path.parents) if p.exists())
    mount = subprocess.check_output(["findmnt", "-rnT", str(ancestor), "-o", "TARGET,FSTYPE"],
                                    text=True).splitlines()
    require(path.is_relative_to(NAS) and f"{NAS} cifs" in mount, f"NAS mount required: {path}")
    return path


def dispatch_paths():
    root = Path(os.environ["MUSCLE199_ROOT"]).resolve(strict=True)
    require((root / BATCH / "measure.py").samefile(__file__), "MUSCLE199_ROOT differs from script")
    attempt = on_nas(Path(os.environ["CLAUDE_PROJECT_DIR"]))
    out = on_nas(Path(os.environ["MUSCLE199_OUTPUT"]))
    require(attempt in out.parents, "Output must be inside the fresh NAS dispatch attempt")
    for path in (attempt / ".marvin/dispatch-jobs").glob("*.json"):
        job = json.loads(path.read_text())
        if job["pid"] == os.getppid() and job["state"] == "running":
            argv = job["argv"]
            require("--cpu" in argv or any(arg.startswith("--cpu=") for arg in argv),
                    "An explicit native CPU allocation is required")
            require(job["output_dir"] == str(out), "--output-dir differs from MUSCLE199_OUTPUT")
            require(not out.exists() or not any(out.iterdir()), f"Output already used: {out}")
            out.mkdir(parents=True, exist_ok=True)
            return root, out, job
    raise RuntimeError("The native local dispatcher must start this script")


def sources(root, qc):
    files = qc["files"]
    batch = root / BATCH
    registered = {}
    for name in ("brief.md", "design.yaml", "registration_ledger.md"):
        rel = BATCH / name
        pinned = subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{rel}"])
        current = (root / rel).read_bytes()
        files[name] = dict(path=str(root / rel), sha256=sha(current), expected_sha256=sha(pinned))
        require(current == pinned, f"Changed registration file: {name}")
        registered[name] = pinned
    design = yaml.safe_load(registered["design.yaml"])
    src = design["source"]
    wanted = [(src["pdf"], src["pdf_sha256"]), (src["image"], src["image_sha256"]),
              ("storage/input/utah_legend.png", LEGEND_SHA)]
    failures = []
    for name, expected in wanted:
        entry = files[name] = dict(path=str((batch / name).resolve()), expected_sha256=expected)
        try:
            data = on_nas(batch / name).read_bytes()
            entry.update(sha256=sha(data), bytes=len(data))
            require(entry["sha256"] == expected, "SHA-256 mismatch")
            if name == src["image"]:
                raster = data
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            entry["error"] = str(exc)
            failures.append(f"{name}: {exc}")
    require(not failures, " | ".join(failures))
    with Image.open(io.BytesIO(raster)) as page:
        require(page.size == (src["width"], src["height"]), f"Unexpected page size {page.size}")
        return design, page.convert("RGB")


def runs(vector):
    """Inclusive bounds of contiguous True runs."""
    edges = np.flatnonzero(np.diff(np.r_[False, vector, False])).tolist()
    return [[a, b - 1] for a, b in zip(edges[::2], edges[1::2])]


def calibration(page, axis, values):
    # Bands cross the protruding black tick strokes outside the plotting area,
    # clear of labels. Each scanline must see the same tick at native precision.
    if axis == "x":
        box = (1680, 3381, 2520, 3387)
    else:
        box = (1684, 2823, 1691, 3390)
        values = list(reversed(values))  # native y increases down the page
    dark = np.max(np.asarray(page.crop(box)), axis=2) < 128  # halfway from white to black
    scan = dark if axis == "x" else dark.T
    offsets = box[0] if axis == "x" else box[1]
    strokes = [runs(line) for line in scan]
    require(all(len(row) == len(values) for row in strokes), f"{axis}: missing or extra tick")
    centres = offsets + np.mean(np.asarray(strokes), axis=2)
    require(np.all(np.ptp(centres, axis=0) <= 1), f"{axis}: ambiguous tick centre")
    pixels = np.median(centres, axis=0)
    slope, intercept = np.polyfit(values, pixels, 1)
    residual = pixels - (slope * np.array(values) + intercept)
    require((slope > 0 if axis == "x" else slope < 0) and max(abs(residual)) <= 1,
            f"{axis}: labeled ticks disagree with a linear axis by more than one native pixel")
    return dict(band_xyxy=box, values=values, tick_centres_px=pixels.tolist(),
                scanline_tick_centres_px=centres.tolist(), residual_px=residual.tolist(),
                px_per_unit=float(slope), zero_px=float(intercept))


def components(page, qc):
    rgb = np.asarray(page.crop(ROI), dtype=np.int16)
    red, green, blue = rgb.transpose(2, 0, 1)
    # Half of full-scale primary-vs-other-channel contrast keeps saturated
    # marker cores; neutral axes, labels, fit line and white background drop out.
    masks = {"red": red - np.maximum(blue, green) >= 128,
             "blue": blue - np.maximum(red, green) >= 128}
    pieces = []
    for color, mask in masks.items():
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
        for label, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
            footprint = labels[ys, xs] == label
            left, top = ROI[0] + xs.start, ROI[1] + ys.start
            w, h = xs.stop - xs.start, ys.stop - ys.start
            entry = dict(color=color, box_xyxy_inclusive=[left, top, left+w-1, top+h-1],
                         area_px=int(footprint.sum()), row_runs_local_x=[runs(row) for row in footprint])
            qc["components"].append(entry)
            require(0 < xs.start < xs.stop < mask.shape[1] and 0 < ys.start < ys.stop < mask.shape[0],
                    f"Clipped color component at {(left, top)}")
            pieces.append((footprint, entry))
    return pieces


def isolated_shape(mask, radius):
    """Accept only a unique disk or square, with its boundary uncertain by radius pixels."""
    h, w = mask.shape
    require(abs(h - w) <= radius, "Isolated marker has inconsistent diameters")
    yy, xx = np.indices(mask.shape)
    dx, dy = abs(xx - (w-1)/2), abs(yy - (h-1)/2)
    side = (h + w) / 2
    matches = []
    for shape, distance in (("circle", np.hypot(dx, dy)), ("square", np.maximum(dx, dy))):
        inner, outer = distance <= side/2-radius, distance <= side/2+radius
        if np.all(mask[inner]) and np.all(outer[mask]):
            matches.append(shape)
    require(len(matches) == 1, f"Missing or ambiguous marker shape: {matches}")
    # A second centre reading uses the median midpoint of occupied chords.
    def chord_center(rows):
        spans = [np.flatnonzero(row) for row in rows if row.any()]
        return float(np.median([(span[0] + span[-1]) / 2 for span in spans]))
    chord = [chord_center(mask), chord_center(mask.T)]
    centre = [(w-1)/2, (h-1)/2]
    require(max(abs(a-b) for a, b in zip(chord, centre)) <= radius, "Ambiguous isolated centre")
    return matches[0], centre, chord


def touching_squares(mask, sides, radius):
    """Use the lower-left and upper-right exposed corners and the isolated square sizes."""
    h, w = mask.shape
    side = float(np.median(sides))
    half = (side-1)/2
    # Antialiasing can leave the single outermost corner pixel pale. Verify
    # both adjoining edges in the registered radius and their complete chords.
    corner = radius+1
    require(mask[-corner:, :corner].any() and mask[:corner, -corner:].any(),
            "Opposite exposed red square corners missing")
    centres = [(half, h-1-half), (w-1-half, half)]
    yy, xx = np.indices(mask.shape)
    inner = np.zeros_like(mask)
    outer = np.zeros_like(mask)
    witnesses = []
    for i, (cx, cy) in enumerate(centres):
        distance = np.maximum(abs(xx-cx), abs(yy-cy))
        inner |= distance <= side/2-radius
        outer |= distance <= side/2+radius
        # Across each centre column the other square is absent. The bottommost
        # left-square rows and topmost right-square rows expose their full widths.
        column = runs(mask[:, round(cx)])
        require(len(column) == 1, "Split square has no unique exposed vertical span")
        exterior = h-1 if i == 0 else 0
        inward = -1 if i == 0 else 1
        row_indices = [exterior+inward*d for d in range(1, radius+1)]
        horizontal = [runs(mask[y]) for y in row_indices]
        require(all(len(row) == 1 for row in horizontal), "Disconnected exposed horizontal edge")
        x_mid = [sum(row[0])/2 for row in horizontal]
        y_mid = sum(column[0])/2
        spans = [row[0][1]-row[0][0]+1 for row in horizontal] + [column[0][1]-column[0][0]+1]
        require(all(min(sides)-radius <= n <= max(sides)+radius for n in spans),
                "Exposed square widths disagree with isolated squares")
        require(max(abs(x-cx) for x in x_mid) <= radius and abs(y_mid-cy) <= radius,
                "Corner-derived centre disagrees with exposed chords beyond registered allowance")
        witnesses.append(dict(exposed_rows=row_indices, horizontal_runs=horizontal,
                              centre_column=round(cx), vertical_run=column[0]))
    require(np.all(mask[inner]) and np.all(outer[mask]), "Two squares do not account for red pixels")
    require(max(sides)-min(sides) <= radius, "Unstable isolated-square reference width")
    return centres, witnesses


def markers(page, design, qc):
    src = design["source"]
    radius = src["center_radius_native_px"]
    pieces = components(page, qc)
    joined, singles, sides = [], [], []
    for mask, entry in pieces:
        h, w = mask.shape
        if w > h + radius:
            joined.append((mask, entry))
            continue
        shape, centre, chord = isolated_shape(mask, radius)
        entry.update(shape=shape, chord_midpoint_xy_local=chord)
        singles.append((entry, shape, centre))
        if shape == "square":
            sides.extend((w, h))
    require(len(joined) == 1 and joined[0][1]["color"] == "red" and len(sides) == 6,
            "Expected one touching red pair and three isolated squares")
    mask, entry = joined[0]
    centres, witnesses = touching_squares(mask, sides, radius)
    entry.update(shape="two squares", isolated_square_sides_px=sides,
                 exterior_corners_local=[[0, mask.shape[0]-1], [mask.shape[1]-1, 0]],
                 exposed_chords_local=witnesses)
    singles.extend((entry, "square", c) for c in centres)
    points = []
    for entry, shape, (cx, cy) in singles:
        l, t, _, _ = entry["box_xyxy_inclusive"]
        x, y = l+cx, t+cy
        color = entry["color"]
        points.append(dict(color=color, sex=src["colors"][color], shape=shape, arm=src["markers"][shape],
                           x_px=x, y_px=y, rect_xyxy_px=[x-radius, y-radius, x+radius, y+radius]))
    points.sort(key=lambda p: (p["x_px"], p["y_px"]))
    for i, p in enumerate(points, 1):
        p["id"] = f"M{i}"  # plot marks only; no external participant linkage
    require(Counter(p["arm"] for p in points) == src["expected_n"], "Arm roster differs from design")
    # Directly inspected, hash-pinned panel inventory independent of printed r.
    require(Counter((p["color"], p["shape"]) for p in points) ==
            {("red", "square"): 3, ("blue", "square"): 2, ("red", "circle"): 2, ("blue", "circle"): 2},
            "Color/shape inventory differs from the inspected panel")
    return points


def annotate(page, points, path):
    pic = page.crop(QC_CROP)
    draw = ImageDraw.Draw(pic)
    for p in points:
        l, t, r, b = p["rect_xyxy_px"]
        x, y = p["x_px"]-QC_CROP[0], p["y_px"]-QC_CROP[1]
        draw.rectangle((l-QC_CROP[0], t-QC_CROP[1], r-QC_CROP[0], b-QC_CROP[1]), outline="white")
        draw.point((round(x), round(y)), fill="black")
        # Opposite label positions leave both touching markers visible.
        below = any(0 < other["x_px"]-p["x_px"] < 28 and abs(other["y_px"]-p["y_px"]) < 17
                    for other in points)
        draw.text((x, y+14 if below else y-13), p["id"], anchor="mt" if below else "mb",
                  fill="black", stroke_width=2, stroke_fill="white", font_size=15)
    stage = path.with_suffix(".tmp")
    pic.save(stage, format="PNG")
    stage.replace(path)


def wait_for_review(checkpoint, digest, receipt, overlay, original):
    timeout = 240
    print(f"Review {overlay['path']} against {original['path']}. After checking the nine marks, "
          f"atomically publish the bare SHA-256 of {checkpoint} in {receipt} within {timeout}s. "
          f"Expected {digest}", flush=True)
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if os.path.lexists(receipt):
            require(receipt.is_file() and not receipt.is_symlink(), f"Expected a regular file: {receipt}")
            require(receipt.stat().st_mtime_ns >= checkpoint.stat().st_mtime_ns, f"Stale review: {receipt}")
            require(receipt.read_text(encoding="ascii").strip() == digest, f"Review SHA-256 mismatch: {receipt}")
            require(sha(checkpoint.read_bytes()) == digest, f"Checkpoint changed: {checkpoint}")
            for artifact in (overlay, original):
                path = Path(artifact["path"])
                require(sha(path.read_bytes()) == artifact["sha256"], f"Reviewed image changed: {path}")
            return
        time.sleep(min(1, remaining))
    raise TimeoutError(f"No review received in {timeout}s: {receipt}")


def rankings(points, radius):
    pairs = []
    for a, b in combinations(points, 2):
        dx, dy = b["x_px"]-a["x_px"], a["y_px"]-b["y_px"]  # invert native vertical axis
        sign = dx*dy
        score = 1 if sign > 0 else 0 if sign < 0 else 0.5
        fixed = abs(dx) > 2*radius and abs(dy) > 2*radius
        pairs.append(dict(ids=[a["id"], b["id"]], score=score, lower=score if fixed else 0,
                          upper=score if fixed else 1, fixed=fixed))
    n = len(pairs)
    return dict(n_participants=len(points), n_pairs=n, concordant=sum(p["score"] == 1 for p in pairs),
                discordant=sum(p["score"] == 0 for p in pairs), ties=sum(p["score"] == 0.5 for p in pairs),
                uncertain=sum(not p["fixed"] for p in pairs),
                **{key: sum(p[key] for p in pairs)/n for key in ("score", "lower", "upper")}, pairs=pairs)


def groups(points):
    return {arm: [p for p in points if p["arm"] == arm] for arm in ARMS}


def values(points, key):
    return np.asarray([p[key] for p in points], dtype=float)


def summary(x):
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), median=float(np.median(x)),
                range=[float(x.min()), float(x.max())], ordered_values=sorted(x.tolist()))


def difference(arms):
    return float(values(arms["metformin"], "collagen_pp").mean() -
                 values(arms["placebo"], "collagen_pp").mean())


def effects(points, design, pearson):
    src, analysis = design["source"], design["analysis"]
    radius, threshold = src["center_radius_native_px"], analysis["threshold"]
    arms = groups(points)
    ranks = {arm: rankings(rows, radius) for arm, rows in arms.items()}
    if all(rank["lower"] >= threshold for rank in ranks.values()):
        decision = "SUPPORT"
    elif any(rank["upper"] < threshold for rank in ranks.values()):
        decision = "REFUTE"
    else:
        decision = "THRESHOLD_UNRESOLVED"

    x, y = values(points, "collagen_pp"), values(points, "fap_percent")
    total = float((x-x.mean()) @ (y-y.mean()))
    between, within, summaries = 0., {}, {}
    for arm, rows in arms.items():
        xa, ya = values(rows, "collagen_pp"), values(rows, "fap_percent")
        within[arm] = float((xa-xa.mean()) @ (ya-ya.mean()))
        between += len(rows) * (xa.mean()-x.mean()) * (ya.mean()-y.mean())
        summaries[arm] = dict(n=len(rows), collagen_change_pp=summary(xa), fap_percent=summary(ya))
    require(np.isclose(total, sum(within.values())+between), "Covariance decomposition failed")

    # Welch-Satterthwaite interval for independent arm means; confidence from brief.md.
    variance = {arm: values(rows, "collagen_pp").var(ddof=1)/len(rows) for arm, rows in arms.items()}
    se2 = sum(variance.values())
    require(se2 > 0, "Welch interval undefined: both arms constant")
    df = se2**2 / sum(v*v/(len(arms[arm])-1) for arm, v in variance.items())
    delta = difference(arms)
    margin = stats.t.ppf(0.975, df)*np.sqrt(se2)

    loo = []
    for p in points:
        rest = [q for q in points if q["id"] != p["id"]]
        subset = groups(rest)
        loo.append(dict(omitted=p["id"], arm=p["arm"],
                        arm_ranking={arm: rankings(rows, radius) for arm, rows in subset.items()},
                        pooled_ranking=rankings(rest, radius),
                        pooled_pearson_r=float(stats.pearsonr(values(rest, "collagen_pp"),
                                                              values(rest, "fap_percent")).statistic),
                        mean_difference_pp=difference(subset)))
    omitted_deltas = [item["mean_difference_pp"] for item in loo]
    return dict(decision=decision, threshold=threshold, chance_ordering=0.5, perfect_ordering=1,
                primary=ranks, arm_summaries=summaries,
                pooled=dict(ranking=rankings(points, radius), pearson_r=pearson,
                            spearman_rho=float(stats.spearmanr(x, y).statistic)),
                covariance=dict(total_cross_product=total, within_cross_products=within,
                                between_cross_product=float(between), between_fraction=float(between/total),
                                pooled_sample_covariance=total/(len(points)-1)),
                metformin_minus_placebo_collagen_pp=dict(estimate=delta, welch_df=float(df),
                        se=float(np.sqrt(se2)), nominal_95_ci_pp=[float(delta-margin), float(delta+margin)],
                        leave_one_out_range_pp=[min(omitted_deltas), max(omitted_deltas)]),
                leave_one_out=loo)


def main():
    root, out, job = dispatch_paths()
    result_path = out / "results.json"
    checkpoint = out / "qc_before_effects.json"
    picture = out / "centres_native.png"
    qc = dict(files={}, components=[], axes={}, roi_xyxy_half_open=ROI, qc_image_box=QC_CROP,
              geometry="Zero-based native x right, y down. Component runs inclusive relative to each box.",
              legend="Figure 6e: circle placebo, square metformin, red male, blue female.",
              visits="Figure 6l: Sirius Red area REC minus PRE (pp), cultured FAP SA-beta-gal positive at REC (%).",
              visual_check="Compare the labelled native crop and saved exposed chords with the pinned page "
                           "when verifying the nine centre assignments.",
              eligibility="20 randomized (10/arm), aged >=60. Nine assay-complete plotted participants, "
                          "4 placebo and 5 metformin. Other 11 have no plotted paired result. Reasons and "
                          "individual ages >=65 unknown. No imputation or cross-panel identity assignment.")
    record = dict(experiment=EXP, hypothesis="H199A", registration=PIN, script_sha256=sha(Path(__file__).read_bytes()),
                  root=str(root), output=str(out), status="running", qc=qc,
                  artifacts=dict(result=str(result_path), pre_effect_qc=str(checkpoint), native_overlay=str(picture)),
                  software=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                                scipy=scipy.__version__, Pillow=PIL.__version__, PyYAML=yaml.__version__),
                  execution=dict(deterministic_runs=1, seeds=[], gpu_used=None, cuda_used=None, provider="local",
                                 command=shlex.join(sys.orig_argv), native_job=job["id"],
                                 dispatch_command=shlex.join(["python3", "tools/dispatch.py", *job["argv"]]),
                                 job_root=os.environ["CLAUDE_PROJECT_DIR"]),
                  limitations="Pairs reuse participants. Bounds cover centre reading only, conditional on mark identity. "
                              "The nominal Welch interval assumes independent participants and approximately normal "
                              "arm samples; shape is poorly identified at n=4/5. It excludes reading uncertainty. "
                              "Post-publication selection and assay eligibility limit population, causal and multiplicity claims.")
    stage = "source inventory"
    try:
        design, page = sources(root, qc)
        record["design"] = design
        src = design["source"]
        stage = "axis calibration and marker identification"
        for axis in ("x", "y"):
            qc["axes"][axis] = calibration(page, axis, src[f"{axis}_ticks"])
        points = markers(page, design, qc)
        for p in points:
            for axis, key in (("x", "collagen_pp"), ("y", "fap_percent")):
                cal = qc["axes"][axis]
                p[key] = (p[f"{axis}_px"]-cal["zero_px"])/cal["px_per_unit"]
        qc["points"] = points
        annotate(page, points, picture)
        qc["annotated_image"] = dict(path=str(picture), sha256=sha(picture.read_bytes()))
        qc["status"] = "geometry recorded"
        stage = "human overlay review"
        receipt = out / "reviewed.sha256"
        require(not os.path.lexists(receipt), f"Review predates checkpoint: {receipt}")
        digest = save(checkpoint, record)  # Includes all native centres, raw footprints and ticks, before effects.
        wait_for_review(checkpoint, digest, receipt, qc["annotated_image"], qc["files"][src["image"]])
        record["visual_review"] = dict(path=str(receipt), checkpoint_sha256=digest)
        stage = "printed Pearson diagnostic"
        r = float(stats.pearsonr(values(points, "collagen_pp"), values(points, "fap_percent")).statistic)
        require(np.isfinite(r), "Undefined pooled Pearson for the extracted panel")
        diff = abs(r-src["source_r"])
        record["pearson_check"] = dict(observed=r, printed=src["source_r"], absolute_difference=diff,
                                       max_absolute_difference=src["max_absolute_r_discrepancy"])
        require(diff <= src["max_absolute_r_discrepancy"], "Pooled Pearson outside registered tolerance")
        stage = "registered effects"
        record["analyses"] = effects(points, design, r)
        record["status"] = "completed"
        save(result_path, record)
    except Exception as exc:
        record.update(status="UNINTERPRETABLE", failed_stage=stage, reason=f"{type(exc).__name__}: {exc}")
        if not checkpoint.exists():
            save(checkpoint, record)
        save(result_path, record)
        raise
    print(json.dumps({EXP: {"status": record["status"], "result": str(result_path),
                            "decision": record["analyses"]["decision"]}}), flush=True)


if __name__ == "__main__":
    main()
