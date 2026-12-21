"""H157A training-only forecast freeze and conditional Kedlian diagnostic (brief.md).

measure.py calls freeze(out) before it loads any evaluation outcome and kedlian(out, frozen) only after the registered
promotion gate passes. Neither function reads GSE89970 or any batch 146 outcome.

  freeze(out) writes out/forecast.tsv.gz: GeneID, symbol and <T>_knn, <T>_mean, <T>_ridge for each design.yaml
                       query T, in depletion orientation (an overexpression contrast negates every forecast; the zero
                       control needs no column), and out/freeze.json, the returned record, whose 'sha256' is the
                       SHA-256 of forecast.tsv.gz.
  kedlian(out, frozen) writes out/kedlian.tsv.gz: GeneID, knn, the primary-target five-neighbour forecast on the frozen
                       genes from Kedlian label means; frozen is the directory freeze wrote. Returns its coverage.

Why the neighbours are selected here rather than by KNeighborsRegressor: scikit-learn resolves equidistant neighbours
by training-data order and has no symbol rule, and float distances would break exact Spearman ties by rounding noise;
brief.md registers a lexicographic tie-break. The uniform mean of the selected profiles is what
KNeighborsRegressor(n_neighbors=5, weights="uniform") returns. The ridge control is scikit-learn's own Ridge.
"""
import gzip
import hashlib
import importlib.util
import io
import json
import os
import platform
import subprocess
from collections import Counter
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.linear_model import Ridge

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
RUN_DIRS = ("freeze", "production")
DESIGN_146 = "experiments/batch_146/design.yaml"
KEDLIAN_H5AD = "data/NA_Endothelium_SMC.h5ad"  # SHA-256 registered in experiments/batch_146/inputs.sha256
FORECAST, FREEZE, KEDLIAN = "forecast.tsv.gz", "freeze.json", "kedlian.tsv.gz"
TRAINING_RULE = ("an exact source column label occurring once in the header, equal to a symbol occurring once in the "
                 "Lai table, with a numeric single GeneID, finite nonconstant label means and nonzero means in at "
                 "least half the labels; the four query targets never train")
OUTPUT_RULE = ("a source row symbol (text before the final colon) occurring once in the table, equal to a symbol "
               "occurring once in the Lai table whose numeric GeneID occurs once and whose batch 146 stage is "
               "'eligible'; not a query, retained training target or batch 146 panel gene; finite coefficients in "
               "every retained training column")


def _mounted(path):
    """Archival analysis module."""
    path = Path(path).resolve()
    ancestor = next(p for p in (path, *path.parents) if p.exists())
    mounts = subprocess.check_output(["findmnt", "-rnT", str(ancestor), "-o", "TARGET,FSTYPE"], text=True)
    if not path.is_relative_to(NAS) or f"{NAS} cifs" not in mounts.splitlines():
        raise OSError(f"mounted CIFS share required: {path}")
    return path


def _run_dir(path):
    path = _mounted(path)
    if not any(path.is_relative_to((BATCH / "storage" / d).resolve(strict=True)) for d in RUN_DIRS):
        raise OSError(f"{path} is outside the authorized run folders storage/{RUN_DIRS}")
    return path


def _manifest(path):
    return {name: sha for sha, name in (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def _verified(name, manifest, inputs):
    """Read a registered input once and hash those bytes, so parsing uses exactly what was verified."""
    path = (ROOT / name).resolve(strict=True)
    if not path.is_relative_to(ROOT):
        _mounted(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    inputs[name] = {"resolved": str(path), "bytes": len(data), "sha256": digest, "registered": manifest[name]}
    if digest != manifest[name]:
        raise ValueError(f"{name}: SHA-256 {digest} differs from the registered {manifest[name]}")
    return data


def _publish(path, data):
    """Atomic write of a new file; an existing checkpoint is never replaced."""
    if path.exists():
        raise FileExistsError(f"{path} exists; a frozen artifact is never overwritten")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def _tsv(frame):
    """gzip without a name or time in its header, so an identical freeze reproduces the checksum."""
    return gzip.compress(frame.to_csv(sep="\t", index=False, na_rep="NA", lineterminator="\n").encode(), mtime=0)


def _provenance(inputs):
    return {"code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "inputs": inputs,
            "environment": {"python": platform.python_version(),
                            **{p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")}}}


def _atlas(symbols, values):
    """Label-mean profiles of atlas genes whose symbol occurs once, plus every symbol's multiplicity."""
    counts = symbols.value_counts()
    keep = symbols.map(counts).eq(1).fillna(False).to_numpy(dtype=bool)
    return pd.DataFrame(values[keep], index=pd.Index(symbols[keep].to_numpy(dtype=object))), counts


def _status(names, profiles, counts, training):
    """One atlas row with finite nonconstant label means; a training profile is also nonzero in half the labels."""
    n = np.array([counts.get(x, 0) for x in names])
    values = profiles.reindex(names).to_numpy(dtype=float)
    finite = np.isfinite(values).all(axis=1)
    return pd.Series(np.select(
        [n == 0, n > 1, ~finite, (values == values[:, :1]).all(axis=1),
         training & (2 * np.count_nonzero(values, axis=1) < values.shape[1])],
        ["absent_from_atlas", "duplicate_atlas_symbol", "nonfinite_label_means", "constant_label_means",
         "nonzero_in_fewer_than_half_labels"], "eligible"), index=names)


def _ranks(values):
    """Doubled, centred average ranks within each profile: exact integers whose unit vectors are the registered
    rank-centred, unit-norm coordinates."""
    return np.rint(2 * stats.rankdata(values, method="average", axis=1) - (values.shape[1] + 1)).astype(np.int64)


def _units(ranks):
    return ranks / np.linalg.norm(ranks, axis=-1, keepdims=True)


def _knn(train_ranks, query_ranks, names, responses, k):
    """Uniform mean response of the k training profiles nearest the query; equal distances ordered by symbol.

    sign(c.q)(c.q)^2/|c|^2 on the integer ranks orders exactly as descending Spearman rho, hence as ascending
    Euclidean distance between the unit vectors."""
    dots, norms = train_ranks @ query_ranks, (train_ranks * train_ranks).sum(axis=1)
    key = [Fraction(int(d) * abs(int(d)), int(m)) for d, m in zip(dots, norms)]
    order = sorted(range(len(names)), key=lambda i: (-key[i], names[i]))
    units, query = _units(train_ranks), _units(query_ranks)

    def entry(i):
        return {"symbol": names[i], "spearman": float(units[i] @ query),
                "distance": float(np.linalg.norm(units[i] - query))}

    report = {"training_targets": len(names), "neighbours": [entry(i) for i in order[:k]],
              "next": entry(order[k]) if len(order) > k else None,
              "boundary_tie_broken_by_symbol": len(order) > k and key[order[k - 1]] == key[order[k]]}
    return responses[order[:k]].mean(axis=0), report


def _source(data):
    """GSE210681 log2 fold-change table (batch_111/measure.py): field 2 'genes' holds symbol:Ensembl, perturbation
    labels from field 3. Every line must carry the header's field count, so no short row becomes missing values."""
    text = gzip.decompress(data)
    header = text[:text.index(b"\n")].decode().rstrip("\r").split("\t")
    lines = text.count(b"\n") + (not text.endswith(b"\n"))
    if header[1:2] != ["genes"] or text.count(b"\t") != lines * (len(header) - 1):
        raise ValueError("training table header or field counts differ from the GSE210681 layout")
    return header, text


def _responses(header, text, labels):
    """Row symbols and the float64 coefficients of the given perturbation labels (each unique in the header)."""
    position = {label: i for i, label in enumerate(header)}
    cols = [position[label] for label in labels]
    frame = pd.read_csv(io.BytesIO(text), sep="\t", header=None, skiprows=1, usecols=[1, *cols],
                        dtype={1: str, **dict.fromkeys(cols, np.float64)})
    return frame[1].str.rpartition(":")[0], frame[cols].set_axis(labels, axis=1)


def freeze(out: Path) -> dict:
    out = _run_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (FORECAST, FREEZE):
        if (out / name).exists():
            raise FileExistsError(f"{out / name} exists; a frozen artifact is never overwritten")
    design = yaml.safe_load((BATCH / "design.yaml").read_text())
    queries, k = design["queries"], design["neighbors"]
    manifest, inputs = _manifest(BATCH / "inputs.sha256"), {}
    programs = yaml.safe_load(_verified(DESIGN_146, manifest, inputs))["fixed_programs"]
    panel = programs["matrix"] + programs["cytokines"]  # the 12 genes batch 146 excluded

    table = pd.read_csv(io.BytesIO(_verified(design["atlas"], manifest, inputs)), sep="\t", compression="gzip",
                        dtype=str, keep_default_na=False)
    labels = [c for c in table.columns if c.startswith("mean_")]
    if len(labels) != 20:
        raise ValueError(f"the Lai table has {len(labels)} label-mean columns; brief.md registers 20")
    symbols = table["symbol"].mask(table["symbol"].isin(["", "NA"]))
    lai, counts = _atlas(symbols, table[labels].replace("NA", "nan").astype(float).to_numpy())
    info = table.assign(symbol=symbols)[symbols.isin(lai.index)].set_index("symbol")[["GeneID", "stage"]]
    numeric = info["GeneID"].str.fullmatch(r"[1-9][0-9]*")
    geneid_counts = table["GeneID"].value_counts()

    header, text = _source(_verified(design["training"], manifest, inputs))
    names = pd.Index(header[2:])
    atlas_stage = _status(names, lai, counts, training=True).to_numpy()
    stage = np.select(
        [names.duplicated(keep=False), names.isin(queries), atlas_stage != "eligible",
         ~numeric.reindex(names).eq(True).to_numpy()],
        ["repeated_source_label", "query_target", atlas_stage, "no_numeric_geneid"], "retained")
    train = names[stage == "retained"].tolist()
    if len(train) < k:
        raise ValueError(f"UNINTERPRETABLE: {len(train)} training targets, fewer than {k}")

    rows, coefficients = _responses(header, text, train)
    R = coefficients.to_numpy()
    row = info.reindex(rows)
    unique_geneid = (row["GeneID"].str.fullmatch(r"[1-9][0-9]*").eq(True).to_numpy()
                     & row["GeneID"].map(geneid_counts).eq(1).to_numpy(dtype=bool))
    row_stage = np.select(
        [(rows.isna() | rows.eq("")).to_numpy(), rows.duplicated(keep=False).to_numpy(),
         ~rows.isin(lai.index).to_numpy(), ~unique_geneid, row["stage"].ne("eligible").to_numpy(),
         rows.isin(queries).to_numpy(), rows.isin(train).to_numpy(), rows.isin(panel).to_numpy(),
         ~np.isfinite(R).all(axis=1)],
        ["no_row_symbol", "duplicate_source_symbol", "no_unique_lai_symbol", "no_unique_numeric_lai_geneid",
         "not_eligible_in_batch_146", "query_gene", "training_target", "panel_gene",
         "nonfinite_training_coefficient"], "output")
    keep = row_stage == "output"
    Y = R[keep].T  # training targets x output genes, the common basis of all three fitted forecasts

    C = _ranks(lai.loc[train].to_numpy())
    ridge = Ridge(alpha=design["ridge_alpha"], fit_intercept=design["ridge_intercept"]).fit(_units(C), Y)
    mean = Y.mean(axis=0)  # every training target weighted equally
    query_stage = _status(queries, lai, counts, training=False)
    columns, targets = {}, {}
    for q in queries:
        if query_stage[q] != "eligible":
            targets[q] = {"status": "unavailable", "reason": query_stage[q]}
            columns.update(dict.fromkeys([f"{q}_knn", f"{q}_mean", f"{q}_ridge"], np.full(keep.sum(), np.nan)))
            continue
        c = _ranks(lai.loc[[q]].to_numpy())[0]
        knn, report = _knn(C, c, train, Y, k)
        targets[q] = {"status": "available", **report}
        columns.update({f"{q}_knn": knn, f"{q}_mean": mean, f"{q}_ridge": ridge.predict(_units(c)[None])[0]})

    forecast = pd.DataFrame({"GeneID": row["GeneID"][keep].to_numpy(), "symbol": rows[keep].to_numpy(), **columns})
    if not forecast["GeneID"].is_unique:
        raise ValueError("output GeneIDs are not unique")
    data = _tsv(forecast)
    record = {
        "status": "frozen", **_provenance(inputs),
        "orientation": "depletion; an overexpression contrast negates every nonzero forecast (brief.md)",
        "atlas": {"rows": len(table), "labels": [c.removeprefix("mean_") for c in labels],
                  "symbols_occurring_once": len(lai)},
        "source": {"labels": len(names), "rows": len(rows), "repeated_labels": int(names.duplicated().sum())},
        "training": {"rule": TRAINING_RULE, "stages": {str(s): int(n) for s, n in Counter(stage).items()},
                     "targets": train},
        "output": {"rule": OUTPUT_RULE, "stages": {str(s): int(n) for s, n in Counter(row_stage).items()},
                   "genes": int(keep.sum()), "minimum_genes": design["minimum_genes"],
                   "breadth_met": bool(keep.sum() >= design["minimum_genes"]), "panel": panel},
        "model": {"neighbors": k, "weights": "uniform", "tie_break": "lexicographic source symbol",
                  "features": "within-target average-tie ranks across the labels, centred, unit norm",
                  "ridge": {"alpha": design["ridge_alpha"], "fit_intercept": design["ridge_intercept"],
                            "features": int(C.shape[1]), "further_standardization": False},
                  "mean": "equal-target arithmetic mean of training responses", "zero": "no column"},
        "targets": targets, "file": FORECAST, "columns": list(forecast.columns), "bytes": len(data),
    }
    record["sha256"] = _publish(out / FORECAST, data)
    _publish(out / FREEZE, (json.dumps(record, allow_nan=False, indent=1) + "\n").encode())
    return record


def kedlian(out: Path, frozen: Path) -> dict:
    out, frozen = _run_dir(out), _run_dir(frozen)
    out.mkdir(parents=True, exist_ok=True)
    record = json.loads((frozen / FREEZE).read_bytes())
    data = (frozen / FORECAST).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError("the frozen forecast differs from the checksum in freeze.json")
    genes = pd.read_csv(io.BytesIO(data), sep="\t", compression="gzip", usecols=["GeneID", "symbol"], dtype=str,
                        keep_default_na=False)
    design = yaml.safe_load((BATCH / "design.yaml").read_text())
    target, k = design["primary"]["target"], design["neighbors"]
    manifest, inputs = _manifest(BATCH / "inputs.sha256"), {}
    config = yaml.safe_load(_verified(DESIGN_146, manifest, inputs))
    _verified(KEDLIAN_H5AD, _manifest(ROOT / "experiments/batch_146/inputs.sha256"), inputs)

    spec = importlib.util.spec_from_file_location("batch_146_prediction", ROOT / "experiments/batch_146/prediction.py")
    batch_146 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch_146)
    atlas = {}
    _, names, means = batch_146._atlas_means("kedlian", config, atlas)  # endothelial cells by donor, >= 10 cells
    names = names.astype(object).mask(names.isna() | names.str.strip().isin(["", "-"]).fillna(False))
    profiles, counts = _atlas(names, means.to_numpy().T)

    frozen_train = record["training"]["targets"]
    stage = _status(frozen_train, profiles, counts, training=True)
    train = [t for t in frozen_train if stage[t] == "eligible"]
    report = {"status": "unavailable", **_provenance(inputs), "atlas": atlas, "frozen_sha256": record["sha256"],
              "training": {"frozen": len(frozen_train), "eligible": len(train),
                           "missing": {str(s): stage.index[stage.eq(s)].tolist() for s in set(stage) - {"eligible"}}},
              "target_profile": str(_status([target], profiles, counts, training=False)[target]),
              "genes": len(genes), "file": None,
              "controls": "the frozen Lai mean and ridge forecasts, unrefit: ridge coefficients do not transfer "
                          "between unaligned atlas axes"}
    if record["targets"][target]["status"] != "available" or report["target_profile"] != "eligible" or len(train) < k:
        report["reason"] = f"requires a frozen and an eligible Kedlian {target} profile and >= {k} training profiles"
        return report

    header, text = _source(_verified(design["training"], manifest, inputs))
    rows, coefficients = _responses(header, text, train)
    chosen = rows.isin(set(genes["symbol"])).to_numpy()
    Y = coefficients[chosen].set_axis(rows[chosen].to_numpy()).reindex(genes["symbol"]).to_numpy()
    if not np.isfinite(Y).all():
        raise ValueError("frozen genes lack finite coefficients in the Kedlian training columns")
    C = _ranks(profiles.loc[train].to_numpy())
    knn, report["neighbours"] = _knn(C, _ranks(profiles.loc[[target]].to_numpy())[0], train, Y.T, k)
    lai = {n["symbol"] for n in record["targets"][target]["neighbours"]}
    report["neighbours"]["shared_with_lai"] = sorted(lai & {n["symbol"] for n in report["neighbours"]["neighbours"]})
    report.update(status="completed", file=KEDLIAN,
                  sha256=_publish(out / KEDLIAN, _tsv(pd.DataFrame({"GeneID": genes["GeneID"], "knn": knn}))))
    return report
