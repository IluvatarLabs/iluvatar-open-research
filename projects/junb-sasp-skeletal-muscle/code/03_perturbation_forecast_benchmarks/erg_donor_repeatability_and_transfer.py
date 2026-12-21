#!/usr/bin/env python3
"""Score H166A and H166B as registered in batch_166/brief.md and design.yaml.

One deterministic evaluation. Source and visit checkpoints share one atomic results.json.
"""
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# design.yaml compute.cpu, before numerical imports.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import scipy
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = HERE.relative_to(ROOT)
NAS = Path("<DATA_ROOT>")
TABLE = "data/runs/iteration_157/production/experiments/batch_157/primary_genes.tsv.gz"
RECEIPT = "experiments/batch_157/results.json"
MATRIX = str(REL / "storage/sources/GSE32984_series_matrix.txt.gz")
ANNOT = str(REL / "storage/sources/GPL570.annot.gz")
# Registered manifest lines are checked separately so an external pin cannot invalidate H166A.
PINS = {
    TABLE: "c32e2eb35379c7df3564ac67d9f01f3bbc27b63e1eb352d46b2caaf50e0ed700",
    RECEIPT: "12050876b3dd9467ebde71c6d4826d02db6593e76397827cc49cc6eda0724781",
    MATRIX: "fc6da380ccc8ed7f34109a905b53090e963df438c89ba7871bc62c962e804f85",
    ANNOT: "d7cd44352127b1e34f3a720ebea86093ef255a38f1612a85a2962b71bde8f394",
}
DONORS = ("donor1", "donor2", "donor3")
ARMS = ("treated", "control")
GENEID = r"[1-9][0-9]*"
# Source library identifiers are the batch-157 native primary.donors roster.
ROSTER = {
    "donor1": (["GSM2394445"], ["GSM2394456"]),
    "donor2": (["GSM2394446", "GSM2394447"], ["GSM2394457"]),
    "donor3": (["GSM2394448", "GSM2394449"], ["GSM2394458", "GSM2394459"]),
}


class Invalid(ValueError):
    """A registration, input, identity or algebra check withheld the endpoint."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def check_equal(actual, expected, name):
    # Batch 157 score() uses these tolerances for independent floating-point reconstructions.
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, rtol=1e-9, atol=1e-12), f"{name}: reconstruction or finiteness check failed")


def output_path():
    stage = (HERE / "storage/production").resolve(strict=True)
    expected = (ROOT / "data/runs/iteration_166/production").resolve(strict=True)
    ledger = Path(os.environ.get("CLAUDE_PROJECT_DIR", ""))
    mounted = subprocess.check_output(["findmnt", "-rnT", str(stage), "-o", "TARGET,FSTYPE"], text=True)
    require(stage == expected and stage.is_relative_to(NAS) and ledger.is_absolute() and ledger.resolve() == stage
            and f"{NAS} cifs" in mounted.splitlines(), "Expected CLAUDE_PROJECT_DIR on mounted iteration_166/production CIFS")
    out = stage / REL / "results.json"
    require(out.parent.resolve() == out.parent, f"Output directory redirects outside its registered location: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def save(output, records):
    payload = json.dumps(records, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=output.parent, prefix=".results.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)


def pinned(name, log):
    """Parse precisely the bytes whose hash was checked. Inspect only this stage's manifest entries."""
    entry = log[name] = {"expected_sha256": PINS[name]}
    lines = [line.split(maxsplit=1) for line in (HERE / "inputs.sha256").read_text().splitlines()]
    require([row[0] for row in lines if len(row) == 2 and row[1] == name] == [PINS[name]],
            f"Missing, duplicated or changed registration pin for {name}")
    path = (ROOT / name).resolve(strict=True)
    require(path.is_relative_to(NAS), f"Input outside NAS: {name}")
    raw = path.read_bytes()
    entry.update(bytes=len(raw), observed_sha256=hashlib.sha256(raw).hexdigest())
    require(entry["observed_sha256"] == PINS[name], f"Input checksum mismatch: {name}")
    entry["verified"] = True
    return raw


def unique_keys(frame, column):
    keys = frame[column]
    require(keys.notna().all() and keys.str.strip().ne("").all() and keys.is_unique,
            f"Blank or duplicate {column} in input table")


def source(rec, cfg):
    log = rec["input_checks"] = {}
    raw = pinned(TABLE, log)
    prior = json.loads(pinned(RECEIPT, log))["exp_157_vascular_transfer"]
    p = prior["primary"]
    require(prior["mode"] == "production" and p["status"] == "completed" and p["series"] == cfg["source_series"]
            and p["target"] == "ERG", "Wrong native batch-157 primary")
    frame = pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", dtype=str, keep_default_na=False)
    unique_keys(frame, "GeneID")
    require(frame["GeneID"].str.fullmatch(GENEID).all(), "Source GeneIDs must be positive integers")
    frame = frame.set_index("GeneID")
    require(p["artifact"] == {"file": Path(TABLE).name, "rows": len(frame), "sha256": PINS[TABLE]}
            and p["coverage"]["scored_genes"] == len(frame), "Native artifact receipt or feature count differs")
    cols = [f"{d}_{field}" for d in DONORS for field in (*ARMS, "difference")]
    cols += ["mean_difference", *(f"ERG_{m}" for m in cfg["comparators"] if m != "zero")]
    frame = frame[cols].apply(pd.to_numeric, errors="coerce")
    require(np.isfinite(frame.to_numpy()).all(), "Nonfinite source arm, difference or frozen forecast")

    erg = str(cfg["exclude_target_geneid"])
    e = p["engagement"]
    require(e["status"] == "measured" and e["GeneID"] == erg and p["lai_geneids"]["ERG"] == erg
            and p["paired_donors"] == len(DONORS) and set(p["donors"]) == set(e["donors"]) == set(DONORS),
            "Missing native engagement or donor identity")
    samples = {s for groups in ROSTER.values() for group in groups for s in group}
    require(set(e["libraries"]) == set(p["libraries"]) == samples, "Source library roster differs")
    proof = rec["source_proof"] = {"artifact": p["artifact"], "target_geneid": erg, "donors": {}}
    for d in DONORS:
        native = e["donors"][d]
        levels = {}
        for arm, group in zip(ARMS, ROSTER[d]):
            require(p["donors"][d][arm] == group, f"Wrong native {d} {arm} roster")
            expressed = []
            for s in group:
                lib, row = p["libraries"][s], e["libraries"][s]
                require((lib["donor"], lib["arm"]) == (d, arm) and lib["library_total"] > 0
                        and 0 <= row["count"] <= lib["library_total"], f"Invalid native library {s}")
                value = math.log2(1 + row["count"] / lib["library_total"] * 1e6)  # batch 157 primary(), full library
                check_equal(value, row["log2_1p_cpm"], f"{s} ERG log2(1+CPM)")
                expressed.append(value)
            levels[arm] = float(np.mean(expressed))
            check_equal(levels[arm], native[arm], f"{d} ERG {arm} library mean")
            check_equal(frame[f"{d}_{arm}"].mean(), p["donors"][d]["mean_log2_1p_cpm_scored_genes"][arm],
                        f"{d} native {arm} gene universe")
        delta = levels["treated"] - levels["control"]
        check_equal(delta, native["difference"], f"{d} ERG engagement")
        reconstructed = frame[f"{d}_treated"] - frame[f"{d}_control"]
        stored = frame[f"{d}_difference"]
        check_equal(stored, reconstructed, f"{d} paired contrast")
        proof["donors"][d] = {"libraries": dict(zip(ARMS, ROSTER[d])), "erg_arm_means": levels,
                              "erg_difference": delta, "native_erg_difference": native["difference"],
                              "contrast_max_abs_error": float((stored - reconstructed).abs().max())}
        require(delta < 0 and native["difference"] < 0, f"{d} lacks negative ERG engagement")
        if erg in frame.index:
            check_equal(frame.at[erg, f"{d}_difference"], delta, f"{d} target row")
    check_equal(np.mean([row["difference"] for row in e["donors"].values()]), e["mean_difference"], "native ERG mean")
    equal_donor = frame[[f"{d}_difference" for d in DONORS]].mean(axis=1)
    check_equal(frame["mean_difference"], equal_donor, "equal-donor forecast")
    keep = frame.index != erg
    proof.update(mean_contrast_max_abs_error=float((frame["mean_difference"] - equal_donor).abs().max()),
                 source_genes=len(frame), target_rows_excluded=int((~keep).sum()), scored_genes=int(keep.sum()))
    require(keep.any(), "Empty source universe after ERG exclusion")
    return frame.loc[keep]


def mse(observed, forecast):
    return float(np.mean(np.square(observed - forecast)))


def decompose(y, forecast, gain):
    alignment = float(2 * np.mean(y * forecast))
    penalty = float(np.mean(forecast ** 2))
    check_equal(alignment - penalty, gain, "gain vs zero decomposition")
    return {"twice_mean_forecast_times_observed": alignment, "mean_forecast_squared": penalty, "gain": gain}


def repeatability(rec, frame, cfg):
    folds = rec["folds"] = {}
    for d in DONORS:
        others = [k for k in DONORS if k != d]
        y = frame[f"{d}_difference"].to_numpy()
        f = frame[[f"{k}_difference" for k in others]].mean(axis=1).to_numpy()
        zero, candidate = mse(y, 0), mse(y, f)
        gain = zero - candidate
        folds[d] = {"training_donors": others, "genes": len(y), "zero_mse": zero, "empirical_mse": candidate,
                    "gain_vs_zero": gain, "gain_positive": gain > 0, "decomposition": decompose(y, f, gain)}
    gains = [r["gain_vs_zero"] for r in folds.values()]
    mean = float(np.mean(gains))
    rec.update(mean_gain=mean, gain_range=[min(gains), max(gains)],
               finite_decision="pass" if min(gains) > 0 and mean > cfg["minimum_gain"] else "miss",
               population="No interval or test for this census of three donors with overlapping training folds.")


def geo_table(raw, marker):
    """Keep empty annotation fields as strings; isolate GEO framing before pandas sees the TSV."""
    text = gzip.decompress(raw).decode("latin-1").replace("\r\n", "\n")
    head, start, tail = text.partition(marker + "_begin\n")
    body, end, _ = tail.partition("\n" + marker + "_end")
    require(start and end, f"Incomplete {marker} table")
    header = next(csv.reader([body.partition("\n")[0]], delimiter="\t"))
    require(all(header) and len(header) == len(set(header)), f"Blank or duplicate {marker} header")
    # Some annotation rows consist entirely of tabs. They carry no record. A
    # row with an empty ID and any populated field must still reach unique_keys.
    if marker == "!platform_table":
        body = re.sub(r"(?m)^[ \t]*(?:\n|\Z)", "", body)
    return head, header, io.StringIO(body)


def external_inputs(rec, cfg):
    log = rec["input_checks"] = {}
    meta, columns, table = geo_table(pinned(MATRIX, log), "!series_matrix_table")
    keys = ("!Series_geo_accession", "!Sample_title", "!Sample_geo_accession", "!Sample_platform_id",
            "!Sample_source_name_ch1")
    metadata = {}
    for row in csv.reader(io.StringIO(meta), delimiter="\t"):
        if row and row[0] in keys:
            require(row[0] not in metadata, f"Duplicate {row[0]} metadata row")
            metadata[row[0]] = row[1:]
    require(metadata["!Series_geo_accession"] == [cfg["external_series"]] and columns[0] == "ID_REF",
            "Wrong series or probe field")
    signals = pd.read_csv(table, sep="\t", dtype=str, keep_default_na=False)
    unique_keys(signals, "ID_REF")
    signals = signals.set_index("ID_REF")
    annotation_meta, _, annotation = geo_table(pinned(ANNOT, log), "!platform_table")
    require("!Annotation_platform = GPL570" in annotation_meta.splitlines(), "Expected GPL570 annotation")
    mapping = pd.read_csv(annotation, sep="\t", usecols=["ID", "Gene ID"], dtype=str, keep_default_na=False,
                          quoting=csv.QUOTE_NONE, index_col=False)
    unique_keys(mapping, "ID")
    gene = mapping.set_index("ID")["Gene ID"].fillna("").str.strip()
    controls = gene.index.str.startswith("AFFX")
    valid = gene.str.fullmatch(GENEID)
    blank = gene.isin(("", "---"))
    ambiguous = gene.str.count(r"[0-9]+").gt(1)
    rec["annotation"] = {"total_probes": len(gene), "controls": int(controls.sum()),
                         "noncontrol_unannotated": int((~controls & blank).sum()),
                         "noncontrol_ambiguous_gene_id": int((~controls & ambiguous).sum()),
                         "noncontrol_other_invalid_gene_id": int((~controls & ~blank & ~ambiguous & ~valid).sum()),
                         "noncontrol_single_gene": int((~controls & valid).sum())}
    return signals, gene.loc[~controls & valid], metadata, gene.index


def visit_roster(hours, metadata, columns):
    gsm = metadata["!Sample_geo_accession"]
    groups = {a: [] for a in ARMS}
    roster = {}
    # brief.md registered accession ranges; titles and independent source labels come from the GEO header.
    first = {24: 816979, 48: 816985}[hours]
    for arm_index, (arm, label) in enumerate(zip(ARMS, ("Erg", "control"))):
        for i in range(3):
            acc = f"GSM{first + 3 * arm_index + i}"
            title = f"HUVEC_{label} antisense_{hours}hr_rep{i + 1}"
            source_label = f"HUVEC treated with {label} antisense for {hours} hours"
            require(acc in columns and gsm.count(acc) == 1 and metadata["!Sample_title"].count(title) == 1,
                    f"Missing or duplicate accession or title for {acc}")
            pos = gsm.index(acc)
            require(all(len(metadata[k]) == len(gsm) for k in ("!Sample_platform_id", "!Sample_title",
                                                                "!Sample_source_name_ch1")),
                    "Misaligned sample metadata vectors")
            require((metadata["!Sample_title"][pos], metadata["!Sample_platform_id"][pos],
                     metadata["!Sample_source_name_ch1"][pos]) == (title, "GPL570", source_label),
                    f"Title, platform or arm/time label disagrees for {acc}")
            groups[arm].append(acc)
            roster[acc] = {"title": title, "platform": "GPL570", "source": source_label,
                           "arm": arm, "hours": hours, "replicate": i + 1}
    return groups, roster


def visit_profiles(rec, shared, frame, cfg, hours):
    signals, mapping, metadata, annotation_ids = shared
    groups, rec["roster"] = visit_roster(hours, metadata, signals.columns)
    samples = groups["treated"] + groups["control"]
    raw = signals[samples].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(raw) & raw.gt(0)
    qc = rec["array_qc"] = {}
    for acc in samples:
        positive = raw.loc[valid[acc], acc]
        quantiles = {str(q): float(positive.quantile(q)) if len(positive) else None for q in (0, .25, .5, .75, .99, 1)}
        qc[acc] = {"probes": len(raw), "invalid_probes": len(raw) - len(positive), "positive_quantiles": quantiles,
                   "raw_scale_pass": bool(len(positive) and quantiles["0.99"] > 100)}  # brief.md unit check
    failed = [s for s in samples if not qc[s]["raw_scale_pass"]]
    require(not failed, f"Positive-Signal 99th percentile absent or <=100 for {failed}")
    mapped = mapping.reindex(raw.index)
    usable = mapped.notna() & valid.all(axis=1)
    levels = np.log2(raw.loc[usable]).groupby(mapped[usable], sort=False).median()
    genes = frame.index[frame.index.isin(levels.index)]
    rec["coverage"] = {"matrix_probes": len(raw), "matrix_controls": int(raw.index.str.startswith("AFFX").sum()),
                       "matrix_probes_without_annotation_row": int((~raw.index.isin(annotation_ids)).sum()),
                       "matrix_probes_passing_mapping": int(mapped.notna().sum()),
                       "mapped_probes_with_invalid_signal": int((mapped.notna() & ~usable).sum()),
                       "retained_probes": int(usable.sum()), "genes_after_probe_collapse": len(levels),
                       "external_genes_outside_score": len(levels) - len(genes), "source_genes": len(frame),
                       "source_genes_lost": len(frame) - len(genes), "scored_genes": len(genes)}
    erg = str(cfg["exclude_target_geneid"])
    require(erg in levels.index, "Missing mapped ERG after positive finite Signal filter")
    target = levels.loc[erg]
    means = {a: float(target[group].mean()) for a, group in groups.items()}
    delta = means["treated"] - means["control"]
    rec["engagement"] = {"GeneID": erg, "retained_probes": int((usable & mapped.eq(erg)).sum()),
                         "log2_signal_by_array": target.to_dict(), "arm_means": means, "difference": delta}
    require(delta < 0, f"Nonnegative ERG engagement at {hours} hours")
    require(len(genes) >= cfg["external_minimum_genes"], f"Only {len(genes)} common scorable genes")
    return frame.loc[genes], levels.loc[genes, groups["treated"]].to_numpy(), levels.loc[genes, groups["control"]].to_numpy()


def correlations(y, pred):
    if np.ptp(y) == 0 or np.ptp(pred) == 0:
        return {"genes": len(y), "pearson": None, "spearman": None, "reason": "constant gene profile"}
    return {"genes": len(y), "pearson": float(stats.pearsonr(y, pred)[0]),
            "spearman": float(stats.spearmanr(y, pred)[0])}


def decision(interval, margin):
    if interval is None:
        return "withheld"
    if interval[0] > margin:
        return "above_margin"
    if interval[1] < margin:
        return "below_margin"
    return "inconclusive"


def limits(center, se, df, cfg):
    result = {"estimate": center, "se": se, "df": df, "ordinary_95": None, "familywise_95": None}
    if se == 0:
        result["reason"] = "exactly zero estimated variance of the gain"
    else:
        for name, tests in (("ordinary_95", 1), ("familywise_95", len(cfg["comparators"]))):
            half = float(stats.t.ppf(1 - cfg["alpha"] / (2 * tests), df)) * se
            result[name] = [center - half, center + half]
    result["family_margin_decision"] = decision(result["familywise_95"], cfg["minimum_gain"])
    return result


def variance(values):
    # A constant nonzero float vector can have tiny residuals around its rounded mean.
    return 0.0 if np.ptp(values) == 0 else float(np.var(values, ddof=1))


def welch(treated, control, offset, gain, cfg):
    """Gain = mean(b²-f²) + mean_i U_i - mean_j V_j, U/V = gene means of 2(f-b) times arm expression."""
    center = offset + float(treated.mean() - control.mean())
    check_equal(center, gain, "disjoint-arm Welch center")
    vt, vc = variance(treated), variance(control)
    st, sc = vt / len(treated), vc / len(control)
    se = math.sqrt(st + sc)
    df = (st + sc) ** 2 / (st ** 2 / (len(treated) - 1) + sc ** 2 / (len(control) - 1)) if se else None
    return {**limits(center, se, df, cfg), "amplitude_offset": offset, "treated_projections": treated.tolist(),
            "control_projections": control.tolist(), "treated_variance": vt, "control_variance": vc}


def envelope(pairings, model, cfg):
    intervals = [r["comparisons"][model]["interval"] for r in pairings]
    out = {"pairings": len(intervals), "defined_pairings": sum(v["familywise_95"] is not None for v in intervals)}
    for name in ("ordinary_95", "familywise_95"):
        bounds = [v[name] for v in intervals]
        out[name] = None if None in bounds else [min(x[0] for x in bounds), max(x[1] for x in bounds)]
    if out["defined_pairings"] != len(intervals):
        out["reason"] = "At least one admissible pairing has zero gain variance; full envelope withheld."
    out["family_margin_decision"] = decision(out["familywise_95"], cfg["minimum_gain"])
    return out


def score_visit(rec, shared, source_table, cfg, hours):
    primary = hours == cfg["primary_hours"]
    rec.update(hours=hours, role="primary" if primary else "descriptive time sensitivity")
    frame, t, c = visit_profiles(rec, shared, source_table, cfg, hours)
    y = t.mean(axis=1) - c.mean(axis=1)
    f = frame["mean_difference"].to_numpy()
    names = cfg["comparators"]
    pred = {"empirical": f, "zero": np.zeros_like(f), **{m: frame[f"ERG_{m}"].to_numpy() for m in names if m != "zero"}}
    require(all(v.shape == y.shape and np.isfinite(v).all() for v in pred.values()) and np.isfinite(y).all(),
            "Forecasts or observed values are nonfinite or misaligned")
    group_mse = rec["group_mean_mse"] = {m: mse(y, v) for m, v in pred.items()}
    gains = {m: group_mse[m] - group_mse["empirical"] for m in names}
    rec.update(group_mean_gains=gains, zero_decomposition=decompose(y, f, gains["zero"]),
               descriptive_gene_correlations={m: correlations(y, v) for m, v in pred.items()})
    if primary:
        passed = {m: g > cfg["minimum_gain"] for m, g in gains.items()}
        rec.update(comparator_clears_margin=passed, finite_decision="pass" if all(passed.values()) else "miss")

    t_names, c_names = ([s for s, v in rec["roster"].items() if v["arm"] == a] for a in ARMS)
    orders = itertools.permutations(range(len(c_names))) if primary else [tuple(range(len(c_names)))]
    pairs = rec["pairings"] = []
    for order in orders:
        control = c[:, list(order)]
        observed = t - control
        loss = {m: np.mean((observed - v[:, None]) ** 2, axis=0) for m, v in pred.items()}
        item = {"label_matched": list(order) == list(range(len(order))),
                "treated_control_pairs": [[t_names[i], c_names[j]] for i, j in enumerate(order)],
                "individual_mse": {m: v.tolist() for m, v in loss.items()},
                "mean_individual_mse": {m: float(v.mean()) for m, v in loss.items()}, "comparisons": {}}
        for m in names:
            v = loss[m] - loss["empirical"]
            # The outcome-squared term cancels for each isolate. This also checks all six average gains.
            projected = np.mean(pred[m] ** 2 - f ** 2) + 2 * np.mean((f - pred[m])[:, None] * observed, axis=0)
            check_equal(v, projected, f"{hours}h {m} isolate gains")
            check_equal(v.mean(), gains[m], f"{hours}h {m} aggregate gain across pairing {order}")
            result = {"individual_gains": v.tolist(), "mean_gain": float(v.mean())}
            if primary:
                var = variance(projected)
                result.update(gain_variance=var, interval=limits(float(projected.mean()), math.sqrt(var / len(v)),
                                                                 len(v) - 1, cfg))
            item["comparisons"][m] = result
        pairs.append(item)
    if not primary:
        return

    models = rec["population_by_comparator"] = {}
    for m in names:
        weight = 2 * (f - pred[m])[:, None]
        unpaired = welch((weight * t).mean(axis=0), (weight * c).mean(axis=0),
                         float(np.mean(pred[m] ** 2 - f ** 2)), gains[m], cfg)
        outer = envelope(pairs, m, cfg)
        models[m] = {"pairing_envelope": outer, "conditional_disjoint_welch": unpaired,
                     "both_lower_bounds_above_margin": all(x["family_margin_decision"] == "above_margin"
                                                           for x in (outer, unpaired))}
    rec["population_qualified"] = all(x["both_lower_bounds_above_margin"] for x in models.values())
    rec["population_assumptions"] = (
        "Paired envelopes assume the same three isolates in both arms, one of the six pairings, and independent "
        "approximately normal gains at the correct pairing. Welch assumes disjoint independent isolates with "
        "approximately normal arm projections. Both condition on the frozen source and exclude systematic batch "
        "effects. An upper bound excludes the margin only under its stated sampling model.")


def stage(parent, key, fn, *args):
    """Retain partial QC on failure and publish products to downstream stages only after strict JSON validation."""
    part = parent[key] = {"status": "running"}
    try:
        product = fn(part, *args)
        json.dumps(part, allow_nan=False)
    except Exception as exc:
        # Preserve valid diagnostics even if a failed numerical computation inserted a nonfinite field.
        invalid_fields = []
        for field, value in list(part.items()):
            try:
                json.dumps(value, allow_nan=False)
            except (TypeError, ValueError):
                invalid_fields.append(field)
                del part[field]
        if invalid_fields:
            part["unserializable_fields_withheld"] = invalid_fields
        part.update(status="uninterpretable" if isinstance(exc, Invalid) else "crashed",
                    reason=f"{type(exc).__name__}: {exc}")
        return None
    part["status"] = "completed"
    return product


def skipped(parent, key, dependency):
    parent[key] = {"status": "not_run", "reason": f"Required stage {dependency} did not complete"}


def main():
    output = output_path()
    design = (HERE / "design.yaml").read_bytes()
    brief = (HERE / "brief.md").read_bytes()
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg = yaml.safe_load(design)
    register = {"design.yaml": hashlib.sha256(design).hexdigest(), "brief.md": hashlib.sha256(brief).hexdigest()}
    require(register == {"design.yaml": "60b4f72b5d577d4b8dcc8051c09be08b76faef5347fb38b4cc9b1829005e41ab",
                         "brief.md": "04c9420a74a2eb2a10f92e88eebb8d84cd1fc69ce3acc1304dbdba45e39d99ea"},
            "Batch-166 design or brief differs from the implementation registration")
    env = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
           "pandas": pd.__version__, "scipy": scipy.__version__, "PyYAML": yaml.__version__,
           "device": "CPU only", "gpu": None, "cuda": None, "cpu_threads": 1, "command": [sys.executable, *sys.argv]}
    records = {spec["id"]: {"status": "pending", "hypothesis": spec["hypothesis"], "outcome": spec["outcome"],
                            "run_count": 1, "seeds": [], "environment": env, "registration": "d11bb6d",
                            "provenance": {**register, "measure.py": code_sha}, "output": str(output),
                            "minimum_gain": cfg["minimum_gain"]} for spec in cfg["experiments"]}
    a, b = records.values()
    b.update(comparators=cfg["comparators"], alpha=cfg["alpha"], external_minimum_genes=cfg["external_minimum_genes"],
             source_receipt=cfg["experiments"][0]["id"] + ".source")
    a["status"] = "running"
    save(output, records)
    frame = stage(a, "source", source, cfg)
    if frame is None:
        skipped(a, "repeatability", "source")
        a["status"] = a["source"]["status"]
    else:
        stage(a, "repeatability", repeatability, frame, cfg)
        a["status"] = a["repeatability"]["status"]
    b["status"] = "running"
    save(output, records)

    if frame is None:
        skipped(b, "external_inputs", "source")
        shared = None
    else:
        shared = stage(b, "external_inputs", external_inputs, cfg)
    save(output, records)
    visits = (("primary_24h", cfg["primary_hours"]), ("descriptive_48h", cfg["sensitivity_hours"]))
    for key, hours in visits:
        if shared is None:
            skipped(b, key, "external_inputs")
        else:
            stage(b, key, score_visit, shared, frame, cfg, hours)
        save(output, records)
    states = [b[k]["status"] for k, _ in visits]
    if "completed" in states:
        b["status"] = "completed" if all(s == "completed" for s in states) else "partial_failure"
    elif "crashed" in states or b["external_inputs"]["status"] == "crashed":
        b["status"] = "crashed"
    else:
        b["status"] = "uninterpretable"
    save(output, records)
    for exp, record in records.items():
        print(f"{exp}: {record['status']}", flush=True)
        for name, part in record.items():
            if isinstance(part, dict) and "reason" in part:
                print(f"  {name}: {part['reason']}", flush=True)
    return int(any(isinstance(s, dict) and s.get("status") == "crashed"
                   for r in records.values() for s in r.values()))


if __name__ == "__main__":
    sys.exit(main())
