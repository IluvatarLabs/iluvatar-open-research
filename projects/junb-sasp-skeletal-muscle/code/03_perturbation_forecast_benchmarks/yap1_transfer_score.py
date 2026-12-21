"""Production scoring for H158A. All estimands, thresholds and sample assignments are
experiments/batch_158 subdirectory, after issuing the separate freeze checkpoint.
"""
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import re
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
REL = BATCH.relative_to(ROOT)
EXP = "exp_158_yap1_transfer"
CPUS = 2  # design.yaml compute.cpu
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = str(CPUS)
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

from experiments.batch_146.measure import failure, nas_path, require, sha256
from experiments.batch_146.prediction import _metrics

REGISTERED = {
    "brief.md": "2aa1b63c6a1e78e634405a6f1cbb425d153a2c3b1f8072ea42001d931a0064c3",
    "design.yaml": "80ddd21216a03ff91746c8e16213d6e9271be21e2b2b48bae08baad435fdc596",
    "inputs.sha256": "2251123f3159645e63f828bd0f522d10bc6a7dcf814b4eece7f5c7b6ba301455",
}
MODELS = ("direct", "knn", "mean", "ridge")
BASELINES = ("zero", "mean", "ridge")
PAIRS = [(p, b) for p in ("direct", "knn") for b in BASELINES] + [("direct", "knn")]
GENEID = r"[1-9][0-9]*"


def destination():
    storage = nas_path(BATCH / "storage")
    require(storage == nas_path(ROOT / "data/runs/iteration_158"), f"Wrong storage: {storage}")
    mode = Path(os.environ["CLAUDE_PROJECT_DIR"])
    require(mode.is_absolute() and nas_path(mode) == storage / "production",
            f"Production requires CLAUDE_PROJECT_DIR resolving to {storage}/production")
    out = storage / "production" / REL
    require(out.resolve() == out, f"Unexpected output redirect: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return nas_path(out), storage / "freeze" / REL


def save(out, record):
    payload = json.dumps({EXP: record}, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload + "\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(out / "results.json")
        finally:
            tmp.unlink(missing_ok=True)


def manifest(raw):
    pins = {}
    for line in raw.decode().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64}) [ *](.+)", line)
        require(match, f"Invalid sha256sum record: {line!r}")
        digest, name = match.groups()
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and name not in pins,
                f"Expected unique repository-relative path: {name}")
        pins[name] = digest
    return pins


def checked(path, digest):
    raw = path.read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    require(observed == digest, f"{path}: expected SHA-256 {digest}, observed {observed}")
    return raw


def checkpoint(frozen, record):
    """Check every issued entry, including the code, before opening either expression matrix."""
    required = {nas_path(frozen) / "forecast.tsv.gz", frozen / "freeze.json",
                BATCH / "forecast.py", BATCH / "measure.py"}
    issued = record["issued_sha256"] = manifest((BATCH / "frozen.sha256").read_bytes())
    seen, checkpoint_bytes = set(), {}
    for name, digest in issued.items():
        path = (ROOT / name).resolve(strict=True)
        require(path not in seen, f"Two issued names resolve to {path}")
        seen.add(path)
        if path.parent == frozen and path.name in ("forecast.tsv.gz", "freeze.json"):
            checkpoint_bytes[path.name] = checked(path, digest)
        else:
            require(sha256(path) == digest, f"Issued hash mismatch for {name}")
    require(required <= seen, f"Missing checkpoint or code pins: {required - seen}")
    raw = checkpoint_bytes["forecast.tsv.gz"]
    metadata = json.loads(checkpoint_bytes["freeze.json"])
    require(metadata["sha256"] == hashlib.sha256(raw).hexdigest(), "freeze.json forecast digest mismatch")
    if "code_sha256" in metadata:
        require(metadata["code_sha256"] == sha256(BATCH / "forecast.py"), "Forecast generator differs from freeze")
    frame = pd.read_csv(io.BytesIO(raw), compression="gzip", sep="\t", dtype=str, keep_default_na=False)
    require(list(frame.columns) == ["GeneID", "symbol", *MODELS], "Unexpected forecast columns")
    ids, symbols = frame["GeneID"], frame["symbol"]
    require(len(frame) and ids.is_unique and ids.str.fullmatch(GENEID).all() and symbols.is_unique
            and symbols.str.strip().ne("").all() and "YAP1" not in set(symbols) and "10413" not in set(ids),
            "Invalid frozen gene identities or YAP1 present in scored outputs")
    frame = frame.set_index("GeneID")[list(MODELS)].apply(pd.to_numeric, errors="raise")
    require(np.isfinite(frame.to_numpy()).all(), "Nonfinite frozen prediction")
    record.update(forecast_sha256=metadata["sha256"], frozen_genes=len(frame))
    return frame.assign(zero=0.0)


def selected_table(raw, samples, identifier):
    """Read the raw header before pandas can deduplicate it. Materialize selected columns only."""
    with gzip.open(io.BytesIO(raw), "rt", newline="") as f:
        header = next(csv.reader(f, delimiter="\t"))
    require(header[0] == identifier and len(set(header)) == len(header)
            and len(set(samples)) == len(samples) and set(samples) <= set(header),
            f"Unexpected feature column or missing/duplicate GSM in {samples}")
    if identifier == "GeneID":
        # The NCBI header also contains the four gain-of-function samples (sources.md).
        require(set(header[1:]) == set(samples) | {f"GSM{i}" for i in range(2333704, 2333708)},
                "Unexpected GSE87554 RNA sample roster")
    frame = pd.read_csv(io.BytesIO(raw), compression="gzip", sep="\t", dtype=str, keep_default_na=False,
                        usecols=[0, *(header.index(s) for s in samples)])
    return frame.set_index(frame.columns[0])[samples], len(header) - 1


def primary_data(read, spec, genes, target, report):
    arms = {a: spec[a] for a in ("control", "reagent1", "reagent2")}
    samples = sum(arms.values(), [])
    roster = pd.read_csv(io.BytesIO(read(spec["roster"])), compression="gzip", sep="\t",
                         encoding="latin-1", dtype=str, keep_default_na=False).set_index("Sample name")
    rows = roster.loc[roster["Original series"].eq("GSE61989")]
    require(sorted(rows.index) == sorted(samples) and (roster.index.isin(samples)).sum() == len(samples),
            "GSE61989 roster differs from the 12 registered accessions")
    labels = {"control": "RISC-free control", "reagent1": "siYAP RNA #1", "reagent2": "siYAP RNA #2"}
    for arm, group in arms.items():
        for rep, gsm in enumerate(group, start=1):
            require(rows.at[gsm, "Harmonized annotation"] == f"{labels[arm]} transfected, biological rep {rep}",
                    f"{gsm} disagrees with registered {arm} identity")
    report["arms"] = arms
    report["sample_annotation"] = rows["Harmonized annotation"].to_dict()

    # A GPL SOFT annotation table is enclosed by these two markers (batch 110).
    lines = gzip.decompress(read(spec["annotation"])).decode("latin-1").splitlines()
    start = lines.index("!platform_table_begin") + 1
    stop = lines.index("!platform_table_end", start)
    annotation = pd.read_csv(io.StringIO("\n".join(lines[start:stop])), sep="\t", dtype=str,
                             quoting=csv.QUOTE_NONE, keep_default_na=False,
                             usecols=["ID", "Gene ID"]).set_index("ID")["Gene ID"].str.strip()
    unique = ~annotation.index.duplicated(keep=False)
    single = annotation.str.fullmatch(GENEID)
    mapping = annotation[unique & single]
    expr, columns = selected_table(read(spec["expression"]), samples, "")
    require(expr.index.is_unique and expr.index.to_series().str.strip().ne("").all(),
            "Duplicate or empty transcript-cluster ID in expression")
    expr = expr.apply(pd.to_numeric, errors="coerce")
    # Map the deposited features. All measured clusters for a gene must be complete
    # before averaging; pandas' default skipna would let its probes vary by array.
    measured = mapping[mapping.index.isin(expr.index)]
    probes = expr.loc[measured.index]
    bad_probe = ~np.isfinite(probes.to_numpy()).all(axis=1)
    bad_genes = measured[bad_probe].unique()
    keep = ~measured.isin(bad_genes)
    collapsed = probes[keep].groupby(measured[keep], sort=False).mean()
    ids = genes.intersection(collapsed.index, sort=False)
    qc = report["qc"] = {
        "annotation_rows": len(annotation), "duplicate_annotation_rows": int((~unique).sum()),
        "empty_gene_id_unique_clusters": int((unique & annotation.eq("")).sum()),
        "ambiguous_or_invalid_gene_id_unique_clusters": int((unique & ~single & annotation.ne("")).sum()),
        "mapped_clusters": len(mapping), "mapped_genes": mapping.nunique(), "expression_columns": columns,
        "selected_arrays": len(samples), "expression_clusters": len(expr),
        "expression_clusters_without_eligible_mapping": int((~expr.index.isin(mapping.index)).sum()),
        "mapped_clusters_absent_from_expression": int((~mapping.index.isin(expr.index)).sum()),
        "mapped_clusters_present_nonfinite": int(bad_probe.sum()),
        "incomplete_mapped_genes": len(bad_genes), "complete_mapped_genes": len(collapsed),
        "complete_genes_with_multiple_clusters": int((measured[keep].value_counts() > 1).sum()),
        "frozen_genes": len(genes), "frozen_without_mapping": int((~genes.isin(mapping.values)).sum()),
        "frozen_with_no_measured_mapped_cluster": int((genes.isin(mapping.values) & ~genes.isin(measured.values)).sum()),
        "frozen_mapped_incomplete": int(genes.isin(bad_genes).sum()), "matched_genes": len(ids),
    }
    cluster = target["cluster_id"]
    target_values = None
    if mapping.get(cluster) == target["gene_id"] and cluster in expr.index:
        target_values = expr.loc[cluster]
    qc["target_cluster"] = cluster
    return collapsed.loc[ids], target_values, arms, spec["weights"]


def secondary_data(read, spec, genes, target, report):
    arms = {a: spec[a] for a in ("control", "depletion")}
    samples = sum(arms.values(), [])
    counts, columns = selected_table(read(spec["expression"]), samples, "GeneID")
    require(counts.index.is_unique and counts.index.to_series().str.fullmatch(GENEID).all(),
            "NCBI count table needs distinct positive integer GeneIDs")
    counts = counts.apply(pd.to_numeric, errors="raise").astype(float)
    values = counts.to_numpy()
    require(np.isfinite(values).all() and (values >= 0).all() and (values == np.floor(values)).all(),
            "Nonfinite, negative or nonintegral RNA count")
    totals = counts.sum(axis=0)
    require(np.isfinite(totals).all() and (totals > 0).all(), "Nonfinite or empty full RNA library")
    expr = np.log2(1 + 1_000_000 * counts.div(totals, axis="columns"))
    target_values = expr.loc[target["gene_id"]] if target["gene_id"] in expr.index else None
    report["arms"] = arms
    qc = report["qc"] = {"expression_columns": columns, "gene_rows": len(counts),
                         "full_library_counts": totals.to_dict(),
                         "all_zero_in_six_libraries": int(counts.eq(0).all(axis=1).sum()),
                         "zero_count_rows_per_library": counts.eq(0).sum().to_dict()}
    if genes is None:
        ids = counts.index[:0]
        qc["matched_genes"] = None
        qc["unavailable_reason"] = "Primary matched GeneIDs unavailable"
    else:
        ids = genes.intersection(expr.index, sort=False)
        qc.update(primary_matched_genes=len(genes), primary_genes_absent=len(genes)-len(ids),
                  matched_genes=len(ids), all_zero_matched_retained=int(counts.loc[ids].eq(0).all(axis=1).sum()))
    return expr.loc[ids], target_values, arms, {"control": -1, "depletion": 1}


def engagement(values, arms, weights):
    if values is None:
        return {"available": False, "engaged": None, "reason": "Required YAP1 feature missing or ambiguous"}
    means = {a: float(values[g].mean()) if np.isfinite(values[g]).all() else None for a, g in arms.items()}
    contrasts = {a: m - means["control"] if m is not None and means["control"] is not None else None
                 for a, m in means.items() if a != "control"}
    complete = None not in means.values()
    result = {"available": complete, "per_preparation": {s: float(v) if np.isfinite(v) else None
                                                         for s, v in values.items()},
              "arm_means": means, "contrasts_vs_control": contrasts,
              "weighted_contrast": sum(weights[a] * means[a] for a in arms) if complete else None,
              "engaged": all(x < 0 for x in contrasts.values()) if complete else None}
    if not complete:
        result["reason"] = "Nonfinite YAP1 in one or more preparations"
    return result


def metrics(y, p):
    result = _metrics(y, p)
    square = float(np.mean(p*p))
    cross = float(np.mean(p*y))
    result.update(mean_prediction_square=square, mean_prediction_response=cross,
                  positive_optimum_scale=(cross/square if square > 0 and cross > 0 else None),
                  positive_gain_scale_upper_open=(2*cross/square if square > 0 and cross > 0 else None))
    if square == 0 or cross <= 0:
        result["scale_reason"] = "zero prediction energy" if square == 0 else "nonpositive prediction-response product"
    return result


def projection(expr, p, b, arms, weights, gain, alpha, family_means):
    """Rectangular interval: first bound arm means, then project with absolute weights (brief.md)."""
    z = pd.Series(2 * ((p-b) @ expr.to_numpy()) / len(p), index=expr.columns)
    offset = float(np.mean(b*b-p*p))
    df = len(next(iter(arms.values()))) - 1
    critical = float(t.isf(alpha / (2 * family_means), df))
    parts, weighted_mean, weighted_se = {}, 0.0, 0.0
    for arm, group in arms.items():
        v = z[group].to_numpy()
        require(len(v) == df+1, "Rectangular interval requires the registered equal arm sizes")
        mean = float(v.mean())
        sd = float(v.std(ddof=1)) if np.ptp(v) else 0.0
        se, w = sd / np.sqrt(len(v)), weights[arm]
        parts[arm] = {"n": len(v), "weight": w, "mean": mean, "sd": sd, "se": float(se),
                      "bounds": [mean-critical*se, mean+critical*se], "preparations": z[group].to_dict()}
        weighted_mean += w * mean
        weighted_se += abs(w) * se
    # Numerical identity check only; the tolerance never enters a model qualification.
    require(np.isclose(gain, weighted_mean + offset, rtol=1e-9, atol=1e-12),
            f"Observed MSE gain {gain} differs from projected gain {weighted_mean + offset}")
    width = float(critical * weighted_se)
    result = {"mse_gain": gain, "projected_gain": offset + weighted_mean, "offset": offset,
              "weighted_projection_mean": weighted_mean, "sum_abs_weight_se": float(weighted_se),
              "half_width": width, "df": df, "critical_t": critical, "family_arm_means": family_means,
              "arms": parts, "degenerate": bool(weighted_se == 0),
              "interval": [gain-width, gain+width] if weighted_se else None}
    if not weighted_se:
        result["interval_reason"] = "All within-arm projection variances are zero"
    if len(arms) == 3:
        result["raw_p"] = (min(1.0, float(2 * len(arms) * t.sf(abs(gain)/weighted_se, df)))
                           if weighted_se else None)
    return result


def point_gains(y, predictions):
    mse = {name: float(np.mean((p-y)**2)) for name, p in predictions.items()}
    return {f"{p}_vs_{b}": mse[b]-mse[p] for p, b in PAIRS}


def score(expr, frame, arms, weights, design, primary):
    predictions = {m: frame.loc[expr.index, m].to_numpy() for m in frame}
    means = {a: expr[group].mean(axis=1).to_numpy() for a, group in arms.items()}
    y = sum(weights[a] * means[a] for a in arms)
    models = {m: metrics(y, p) for m, p in predictions.items()}
    pairs = {}
    margin, alpha = design["margin"], design["alpha"]
    family = len(arms) * (len(PAIRS) if primary else 1)
    for p, b in PAIRS:
        loss, baseline = models[p]["mse"], models[b]["mse"]
        gain = baseline-loss
        row = projection(expr, predictions[p], predictions[b], arms, weights, gain, alpha, family)
        ci = row["interval"]
        row.update(candidate=p, baseline=b, candidate_mse=loss, baseline_mse=baseline,
                   valid_genes=len(y), meets_point_margin=gain >= margin,
                   lower_exceeds_margin=None if ci is None else ci[0] > margin,
                   upper_below_margin=None if ci is None else ci[1] < margin)
        pairs[f"{p}_vs_{b}"] = row
    result = {"valid_genes": len(y), "gene_ids": expr.index.tolist(), "models": models, "comparisons": pairs,
              "mean_squared_response": models["zero"]["mse"], "mean_response": float(y.mean())}
    if primary:
        # Preserve the registered seven-test Holm family even if a test is unavailable.
        # A 1 only occupies its place for adjustment; it is never reported as an observed p-value.
        raw = [r["raw_p"] for r in pairs.values()]
        adjusted = multipletests([1.0 if p is None else p for p in raw], alpha=alpha, method="holm")[1]
        for r, q in zip(pairs.values(), adjusted):
            r["holm_p"] = float(q) if r["raw_p"] is not None else None
        result["reagent_gains"] = {a: point_gains(means[a]-means["control"], predictions)
                                   for a in ("reagent1", "reagent2")}
        omissions = {}
        for arm, group in arms.items():
            for sample in group:
                others = [s for s in group if s != sample]
                omitted_y = y + weights[arm] * (expr[others].mean(axis=1).to_numpy() - means[arm])
                omissions[sample] = {"arm": arm, "gains": point_gains(omitted_y, predictions)}
        result["single_array_omission_gains"] = omissions
        head = pairs["direct_vs_knn"]
        ci = head["interval"]
        result["head_to_head"] = {
            "point_favours_by_margin": "direct" if head["mse_gain"] >= margin else
                                       "knn" if head["mse_gain"] <= -margin else "neither",
            "interval_favours_by_margin": None if ci is None else
                                          "direct" if ci[0] > margin else "knn" if ci[1] < -margin else "neither"}
    return result


def evaluate(data, frame, design, report, primary):
    expr, target, arms, weights = data
    target_record = report["engagement"] = engagement(target, arms, weights)
    require(target_record["available"], target_record.get("reason"))
    require(len(expr) >= design["minimum_genes"],
            f"{len(expr)} valid shared genes; minimum is {design['minimum_genes']}")
    scored = score(expr, frame, arms, weights, design, primary)
    json.dumps(scored, allow_nan=False)
    report.update(scored, status="completed")
    if primary:
        report["directional_status"] = "evaluable" if target_record["engaged"] else "unresolved_engagement"
        report["qualification"] = {}
        for p in ("direct", "knn"):
            rows = [scored["comparisons"][f"{p}_vs_{b}"] for b in BASELINES]
            point = all(r["meets_point_margin"] for r in rows)
            precision = all(r["lower_exceeds_margin"] is True for r in rows)
            report["qualification"][p] = {"all_point_margins": point, "operational": target_record["engaged"] and point,
                                          "with_precision": target_record["engaged"] and point and precision}
    else:
        report["transfer_under_depletion"] = "descriptive" if target_record["engaged"] else "unresolved"


def portability(out, frozen, frame, data):
    from experiments.batch_158 import forecast
    ked = forecast.kedlian(out, frozen)
    require(isinstance(ked, pd.Series) and ked.index.is_unique and len(ked) == len(frame)
            and frame.index.isin(ked.index).all(), "Kedlian must supply every frozen string GeneID exactly once")
    ked = pd.to_numeric(ked.reindex(frame.index), errors="raise")
    require(np.isfinite(ked).all(), "Nonfinite Kedlian forecast")
    expr, _, arms, weights = data
    y = sum(weights[a] * expr[group].mean(axis=1).to_numpy() for a, group in arms.items())
    predictions = {m: frame.loc[expr.index, m].to_numpy() for m in frame}
    predictions["knn"] = ked.loc[expr.index].to_numpy()
    return {"status": "completed", "valid_genes": len(y), "knn_atlas": "Kedlian",
            "models": {m: metrics(y, p) for m, p in predictions.items()}, "gains": point_gains(y, predictions)}


def main():
    out, frozen = destination()
    rec = {"status": "running", "mode": "production", "hypothesis": "H158A", "registration": "06ec570",
           "runs": 1, "seeds": [], "deterministic": True, "started_utc": datetime.now(timezone.utc).isoformat(),
           "environment": {"command": [sys.executable, *sys.argv], "cwd": str(Path.cwd()), "python": sys.version,
                           "platform": platform.platform(), "provider": "local", "cpus": CPUS,
                           "gpu": "unused", "cuda": "unused", "output": str(out / "results.json"),
                           "packages": {k: version(k) for k in ("numpy", "pandas", "scipy", "statsmodels", "PyYAML")}},
           "inputs_verified": {}, "primary": {}, "secondary": {}, "kedlian": {},
           "assumptions": "Fixed genes. Independent, approximately normal preparations within each arm. "
                          "Unique donors and cross-arm matching unknown. Shared normalization may induce dependence."}
    save(out, rec)
    try:
        files = {name: checked(BATCH / name, digest) for name, digest in REGISTERED.items()}
        design = yaml.safe_load(files["design.yaml"])
        pins = manifest(files["inputs.sha256"])
        rec["config"] = {key: design[key] for key in ("target", "alpha", "margin", "minimum_genes", "compute")}
        rec["config"]["source"] = "brief.md and design.yaml at 06ec570"
        # These shared metric and storage implementations were pinned by the batch 157 scorer.
        for name, digest in {
            "experiments/batch_146/measure.py": "d30e95a978acccb11eb8dec7260bc08c311abb1cace21b3200fff46c8e81f120",
            "experiments/batch_146/prediction.py": "e07e9a10649c37d6d8c1807ab0a868caa2a6fa529d0058525f2bd989c3c76b06",
        }.items():
            checked(ROOT / name, digest)
            rec["inputs_verified"][name] = digest
        frame = checkpoint(frozen, rec)

        def read(name):
            raw = checked(nas_path(ROOT / name), pins[name])
            rec["inputs_verified"][name] = pins[name]
            return raw

        data = None
        primary = rec["primary"]
        try:
            data = primary_data(read, design["primary"], frame.index, design["target"], primary)
            evaluate(data, frame, design, primary, primary=True)
        except Exception as exc:
            primary.update(failure(exc))
        save(out, rec)

        secondary = rec["secondary"]
        try:
            ids = data[0].index if data is not None else None
            secondary_arrays = secondary_data(read, design["secondary"], ids, design["target"], secondary)
            evaluate(secondary_arrays, frame, design, secondary, primary=False)
        except Exception as exc:
            secondary.update(failure(exc))
        save(out, rec)

        knn = primary.get("qualification", {}).get("knn", {})
        if primary["status"] == "completed" and knn.get("with_precision"):
            try:
                diagnostic = portability(out, frozen, frame, data)
                json.dumps(diagnostic, allow_nan=False)
                rec["kedlian"] = diagnostic
            except Exception as exc:
                rec["kedlian"] = failure(exc)
        else:
            reason = "Primary score unavailable"
            if primary["status"] == "completed":
                reason = ("KNN did not clear all three simultaneous lower-bound margins"
                          if primary["engagement"]["engaged"] else "Both primary reagents must reduce YAP1")
            rec["kedlian"] = {"status": "skipped", "reason": reason}
        failed = [a for a in ("primary", "secondary", "kedlian") if rec[a]["status"] == "failed"]
        rec["failed_stages"] = failed
        rec["status"] = ("completed" if not failed else "partial_failure" if
                         any(rec[a]["status"] == "completed" for a in ("primary", "secondary")) else "failed")
    except Exception as exc:
        rec.update(failure(exc))
        for arm in ("primary", "secondary", "kedlian"):
            if not rec[arm]:
                rec[arm] = {"status": "skipped", "reason": rec["reason"]}
    rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save(out, rec)
    print(json.dumps({"status": rec["status"], "results": str(out / "results.json")}), flush=True)
    return int(rec["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
