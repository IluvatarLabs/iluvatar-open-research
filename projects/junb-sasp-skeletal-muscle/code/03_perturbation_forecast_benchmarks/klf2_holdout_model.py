"""H150A training model and conditional Kedlian substitution (brief.md, design.yaml).

Reads only the six batch 146 training response tables, the eligible Lai table and CollecTRI, each
SHA-256 pinned in inputs.sha256. Never opens holdout counts, the GEO matrix or the submitter workbook.
Forecast columns q and x are the KLF2 CollecTRI edge sign (0 off-regulon) and Lai footprint before the
intervention sign; the models use direction * q and direction * x (brief: "Multiply q and x by
intervention direction").
"""

import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
COLLECTRI = f"experiments/{BATCH.name}/storage/sources/collectri.csv"
KEDLIAN = "data/NA_Endothelium_SMC.h5ad"
# batch_146/measure.py REGISTRATION_SHA: the arm, project and direction identities of the training tables.
TRAINING_DESIGN_SHA256 = "151f618b950d275aa0808c19daef53a1b77cab82d3ff293fcf549ff8ca51f410"
FITTED = ("candidate", "prior_only", "calibrated_mean")
COMPARATORS = ("prior_only", "calibrated_mean", "external_mean", "no_change")
COLUMNS = ["GeneID", "symbol", "q", "x", "candidate", *COMPARATORS]


def _design():
    config = yaml.safe_load((BATCH / "design.yaml").read_text())
    raw = (ROOT / config["training"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAINING_DESIGN_SHA256:
        raise ValueError(f"{config['training']} differs from its batch 146 registration")
    return config, yaml.safe_load(raw)


def _pins(manifest):
    return {name: digest for digest, name in (line.split() for line in manifest.read_text().splitlines())}


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(raw, **kwargs):
    return pd.read_csv(io.BytesIO(raw), keep_default_na=False, na_values=["NA"],
                       float_precision="round_trip", **kwargs)


def _write_tsv(frame, path):
    # mtime=0 and no embedded file name make the bytes, and so the frozen hash, reproducible.
    data = gzip.compress(frame.to_csv(sep="\t", index=False, na_rep="NA").encode(), mtime=0)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _num(value):
    value = float(value)
    return value if np.isfinite(value) else None


def _universe(tables, factors):
    """GeneIDs present exactly once in every table with one shared, unique, valid symbol; minus the TFs."""
    duplicated = set().union(*(set(t.GeneID[t.GeneID.duplicated(keep=False)]) for t in tables.values()))
    shared = set.intersection(*(set(t.GeneID) for t in tables.values()))
    pairs = pd.concat([t[["GeneID", "symbol"]] for t in tables.values()]).drop_duplicates()
    pairs = pairs[pairs.GeneID.isin(shared - duplicated)]
    ambiguous = (pairs.symbol.isna() | pairs.symbol.str.strip().isin(["", "-"])
                 | pairs.GeneID.duplicated(keep=False) | pairs.symbol.duplicated(keep=False))
    excluded = set(pairs.GeneID[ambiguous])
    pairs = pairs[~pairs.GeneID.isin(excluded)]
    if not pairs.GeneID.str.fullmatch(r"[1-9][0-9]*").all():
        raise ValueError("malformed NCBI GeneID in the training tables")
    removed = pairs.symbol.isin(factors)
    symbols = pairs[~removed].set_index("GeneID").symbol.sort_index(key=lambda index: index.map(int))
    report = {"rows": {n: len(t) for n, t in tables.items()},
              "duplicate_geneid_rows": {n: int(t.GeneID.duplicated(keep=False).sum()) for n, t in tables.items()},
              "geneids_in_every_table": len(shared), "excluded_duplicate_geneids": len(shared & duplicated),
              "excluded_ambiguous_symbol_geneids": len(excluded),
              "excluded_factors": sorted(pairs.symbol[removed]), "genes": len(symbols)}
    return symbols, report


def _units(values):
    """Average ranks across atlas labels, centered and scaled to unit norm per gene (genes x labels)."""
    units = stats.rankdata(values, method="average", axis=1)
    units -= units.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(units, axis=1, keepdims=True)
    if not (norm > 0).all():
        raise ValueError("constant or nonfinite atlas profile in an eligible gene")
    return units / norm


def _footprint(units, sign):
    """Cosine with the signed regulon activity; a direct target's own signed vector is removed first."""
    residual = sign @ units - sign[:, None] * units
    norm = np.linalg.norm(residual, axis=1)
    x = np.full(len(sign), np.nan)  # Registered: a zero-norm residual footprint is missing.
    np.divide(np.einsum("gl,gl->g", units, residual), norm, out=x, where=norm > 0)
    return np.clip(x, -1, 1)


def _regulons(raw, symbols, factors, minimum):
    """Exact CollecTRI source labels and target symbols; concordant duplicates merged, conflicts dropped."""
    net = _read(raw, usecols=["source", "target", "weight"],
                dtype={"source": str, "target": str, "weight": float})
    if not net.weight.isin([-1.0, 1.0]).all():
        raise ValueError("CollecTRI weights must be exactly +1 or -1")
    edges = net.drop_duplicates()
    conflict = edges.duplicated(["source", "target"], keep=False)
    signs, report = {}, {}
    for factor in factors:
        own = edges[edges.source.eq(factor) & ~conflict]
        sign = symbols.map(own.set_index("target").weight).fillna(0.0).to_numpy()
        report[factor] = {"collectri_rows": int(net.source.eq(factor).sum()), "concordant_edges": len(own),
                          "conflicting_targets_dropped": int(edges.target[edges.source.eq(factor) & conflict].nunique()),
                          "targets_in_universe": int(np.count_nonzero(sign)),
                          "positive": int((sign > 0).sum()), "negative": int((sign < 0).sum())}
        if np.count_nonzero(sign) < minimum:
            raise ValueError(f"{factor}: {np.count_nonzero(sign)} signed targets in the gene universe, minimum {minimum}")
        signs[factor] = sign
    return signs, report


def _predict(frame, fits):
    predicted = {"external_mean": frame["historical_mean"].to_numpy(dtype=float), "no_change": np.zeros(len(frame))}
    for name, fit in fits.items():
        beta = fit["coefficients"]
        predicted[name] = (frame[list(beta)].to_numpy(dtype=float) @ np.array(list(beta.values()))
                           if beta else np.full(len(frame), np.nan))
    return predicted


def fit_and_freeze(out: Path) -> dict:
    """Fit the three registered weighted regressions on historical contrasts and freeze the KLF2 forecast."""
    config, training = _design()
    contrasts = training["contrasts"]
    names = {c: f"{config['training_outputs']}/lai_{c}_predictions.tsv.gz" for c in contrasts}
    lai_name = f"{config['training_outputs']}/lai_features.tsv.gz"
    pins = _pins(ROOT / config["input_checksums"])
    raw = {}
    for name in [*names.values(), lai_name, COLLECTRI]:
        raw[name] = (ROOT / name).resolve(strict=True).read_bytes()  # Parse exactly the bytes that are verified.
        if hashlib.sha256(raw[name]).hexdigest() != pins[name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    tables = {c: _read(raw[n], sep="\t", compression="gzip", usecols=["GeneID", "symbol", "observed"],
                       dtype={"GeneID": str, "symbol": str, "observed": float}) for c, n in names.items()}
    lai = _read(raw[lai_name], sep="\t", compression="gzip", dtype={"GeneID": str, "symbol": str, "stage": str})
    lai = lai[lai.stage.eq("eligible")]
    labels = [c for c in lai.columns if c.startswith("mean_")]
    factors = sorted({spec["target"] for spec in contrasts.values()} | {config["target"]})
    symbols, universe = _universe({**tables, "lai_eligible": lai}, factors)
    ids = symbols.index
    if len(ids) < config["minimum_genes"]:
        raise ValueError(f"{len(ids)} training genes, registered minimum {config['minimum_genes']}")
    y = pd.DataFrame({c: t.set_index("GeneID").observed.loc[ids].to_numpy() for c, t in tables.items()}, index=ids)
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("nonfinite historical response")

    # The footprint basis is the scored universe, so KLF2, like the three training TFs that the batch 146
    # eligibility stage already removed, never contributes its own atlas profile to any regulon activity.
    units = _units(lai.set_index("GeneID").loc[ids, labels].to_numpy(dtype=float))
    signs, coverage = _regulons(raw[COLLECTRI], symbols, factors, config["minimum_regulon_targets"])
    footprints = {f: _footprint(units, s) for f, s in signs.items()}
    for factor, x in footprints.items():
        coverage[factor]["zero_norm_residuals"] = int(np.isnan(x).sum())

    projects = {}
    for contrast, spec in contrasts.items():
        projects.setdefault(spec["project"], []).append(contrast)
    project_mean = pd.DataFrame({p: y[cs].mean(axis=1) for p, cs in projects.items()})
    blocks = []
    for project, members in projects.items():
        m = project_mean.drop(columns=project).mean(axis=1).to_numpy()  # Other projects only.
        for contrast in members:
            spec = contrasts[contrast]
            blocks.append(pd.DataFrame({
                "contrast": contrast, "project": project, "GeneID": ids, "symbol": symbols.to_numpy(),
                "observed": y[contrast].to_numpy(), "weight": 1 / (len(projects) * len(members) * len(ids)),
                "intercept": 1.0, "historical_mean": m, "signed_prior": spec["direction"] * signs[spec["target"]],
                "signed_atlas_footprint": spec["direction"] * footprints[spec["target"]]}))
    train = pd.concat(blocks, ignore_index=True)

    root = np.sqrt(train.weight.to_numpy())
    fits = {}
    for name in FITTED:
        terms = list(config["models"][name])
        design = train[terms].to_numpy(dtype=float)
        fit = fits[name] = {"terms": terms, "coefficients": None}
        if not np.isfinite(design).all():
            fit["reason"] = "missing footprint on the identical training genes"
            continue
        beta, _, rank, _ = np.linalg.lstsq(design * root[:, None], train.observed.to_numpy() * root, rcond=None)
        fit["rank"] = int(rank)
        if rank < len(terms) or not np.isfinite(beta).all():
            fit["reason"] = "rank-deficient design or nonfinite coefficients"
        else:
            fit["coefficients"] = dict(zip(terms, beta.tolist()))

    fitted = _predict(train, fits)
    residuals = {}
    for name, values in fitted.items():
        squared = pd.Series((train.observed.to_numpy() - values) ** 2)
        residuals[name] = {"weighted_rmse": _num(np.sqrt(np.sum(train.weight.to_numpy() * squared))),
                           "rmse_by_contrast": {c: _num(np.sqrt(v))
                                                for c, v in squared.groupby(train.contrast).mean().items()}}
        train[name] = values

    direction, target = config["holdout_direction"], config["target"]
    holdout = pd.DataFrame({"intercept": 1.0, "historical_mean": project_mean.mean(axis=1).to_numpy(),
                            "signed_prior": direction * signs[target],
                            "signed_atlas_footprint": direction * footprints[target]})
    predicted = _predict(holdout, fits)
    forecast = pd.DataFrame({"GeneID": ids, "symbol": symbols.to_numpy(), "q": signs[target].astype(int),
                             "x": footprints[target], **{name: predicted[name] for name in COLUMNS[4:]}})
    separation = {}
    for baseline in COMPARATORS:
        d = _num(np.sqrt(np.mean((predicted["candidate"] - predicted[baseline]) ** 2)))
        entry = separation[baseline] = {"rms_distance": d, "necessary_baseline_rmse": None}
        if d is None:
            entry["reason"] = "candidate or comparator forecast unavailable"
        elif d == 0:
            entry["reason"] = "identical forecasts: a positive gain is impossible"
        else:
            entry["necessary_baseline_rmse"] = (config["minimum_gain"] + d * d) / (2 * d)

    missing = {name: int(np.isnan(predicted[name]).sum()) for name in COLUMNS[4:]}
    result = {
        "status": "partial" if any(missing.values()) else "completed",
        "inputs_sha256": {name: pins[name] for name in raw},
        "universe": universe, "coverage": coverage,
        "training": {"projects": projects, "atlas_labels": [c.removeprefix("mean_") for c in labels],
                     "weight_per_gene": train.groupby("contrast").weight.first().to_dict()},
        "fits": fits, "training_residuals": residuals,
        "forecast": {"target": target, "direction": direction, "genes": len(forecast),
                     "signed_targets": coverage[target]["targets_in_universe"], "missing_predictions": missing},
        "separation": separation,
        "training_sha256": _write_tsv(train.drop(columns="intercept"), out / "training.tsv.gz"),
        "forecast_sha256": _write_tsv(forecast, out / "forecast.tsv.gz"),
    }
    # Written last: a model.json whose forecast_sha256 matches forecast.tsv.gz marks a complete freeze.
    (out / "model.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return result


def kedlian_forecast(training_dir: Path, out: Path):
    """Substitute Kedlian endothelial donor means for the Lai footprint with frozen coefficients and signs."""
    config, training = _design()
    model = json.loads((training_dir / "model.json").read_text())
    raw = (training_dir / "forecast.tsv.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != model["forecast_sha256"]:
        raise ValueError("forecast.tsv.gz differs from the frozen model.json")
    frozen = _read(raw, sep="\t", compression="gzip", dtype={"GeneID": str, "symbol": str})
    fit = model["fits"]["candidate"]
    if fit["coefficients"] is None:
        raise ValueError(f"frozen candidate unavailable: {fit.get('reason')}")
    h5ad = _sha256((ROOT / KEDLIAN).resolve(strict=True))
    if h5ad != _pins(ROOT / "experiments/batch_146/inputs.sha256")[KEDLIAN]:
        raise ValueError(f"SHA-256 mismatch for {KEDLIAN}")

    code = ROOT / "experiments/batch_146/prediction.py"
    spec = importlib.util.spec_from_file_location("batch_146_prediction", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    aggregation = {}
    _, names, means = module._atlas_means("kedlian", training, aggregation)

    # The gene gates of batch_146/prediction.py _atlas_features, in order; frozen genes already passed the
    # NCBI mapping, run inventory, target and panel stages, and symbols match exactly once.
    values = means.to_numpy()
    detected = np.count_nonzero(values, axis=0)
    stage = np.select([~np.isfinite(values).all(axis=0), detected == 0, (values == values[:1]).all(axis=0),
                       2 * detected < len(values)],
                      ["nonfinite_label_mean", "all_zero", "constant_nonzero", "nonzero_in_fewer_than_half_labels"],
                      default="eligible")
    repeated = names.duplicated(keep=False).to_numpy(dtype=bool)
    unique = names.notna().to_numpy(dtype=bool) & ~repeated
    column = pd.Series(np.flatnonzero(unique), index=names[unique].to_numpy())
    kedlian_stage = frozen.symbol.map(pd.Series(stage[unique], index=column.index))
    kedlian_stage[frozen.symbol.isin(names[repeated])] = "duplicate_atlas_symbol"
    kedlian_stage = kedlian_stage.fillna("absent_symbol")
    keep = kedlian_stage.eq("eligible").to_numpy()

    units = _units(values[:, frozen.symbol[keep].map(column).to_numpy(dtype=int)].T)
    sign = frozen.q.to_numpy(dtype=float)[keep]
    target = model["forecast"]["target"]
    if np.count_nonzero(sign) < config["minimum_regulon_targets"]:
        raise ValueError(f"{target}: {np.count_nonzero(sign)} signed targets covered by Kedlian, "
                         f"minimum {config['minimum_regulon_targets']}")
    x = np.full(len(frozen), np.nan)
    x[keep] = _footprint(units, sign)
    direction = model["forecast"]["direction"]
    design = pd.DataFrame({"intercept": 1.0, "historical_mean": frozen.external_mean.to_numpy(dtype=float),
                           "signed_prior": direction * frozen.q.to_numpy(dtype=float),
                           "signed_atlas_footprint": direction * x})
    kedlian = frozen.assign(x=x, candidate=_predict(design, {"candidate": fit})["candidate"])[COLUMNS]
    metadata = {
        "label": "atlas-feature substitution on the same held-out culture, not independent biological replication",
        "refit": False, "coefficients": fit["coefficients"], "training_forecast_sha256": model["forecast_sha256"],
        "h5ad_sha256": h5ad, "aggregation_code_sha256": _sha256(code), "aggregation": aggregation,
        "frozen_genes": len(frozen), "covered_genes": int(keep.sum()),
        "lost_by_stage": {str(k): int(v) for k, v in kedlian_stage[~keep].value_counts().items()},
        "signed_targets": {"frozen": int(np.count_nonzero(frozen.q)), "covered": int(np.count_nonzero(sign))},
        "zero_norm_residuals": int(np.isnan(x[keep]).sum()),
        "artifact": "kedlian_forecast.tsv.gz",
        "artifact_sha256": _write_tsv(kedlian.assign(kedlian_stage=kedlian_stage.to_numpy()),
                                      out / "kedlian_forecast.tsv.gz"),
    }
    return kedlian[keep].reset_index(drop=True), metadata
