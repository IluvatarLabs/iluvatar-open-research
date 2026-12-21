#!/usr/bin/env python3
"""Frozen 5-holdout endothelial perturbation evaluator for batch_203.

Loads the exact frozen gene rosters, observed expression contrasts, and baseline
forecasts for the 5 endothelial perturbation holdouts:
  - 157: GSE89970 (ERG siRNA, primary HAEC, 3 paired donors, RNA-seq log2(1+CPM))
  - 158: GSE61989 (YAP1 siRNA, HUVEC, 3 arms x 4 arrays, microarray RMA log2)
  - 164: GSE267348 (ERG siRNA, HUVEC, 3 ctrl + 3 treated arrays, microarray RMA log2)
  - 166: GSE32984 (ERG antisense 24h, HUVEC, 3 ctrl + 3 treated arrays, GPL570 log2)
  - 167: GSE237895 (shERG, primary HUVEC scRNA-seq pseudobulk, 2 paired donors, log2(1+CPM))

Mandatory sanity gate (--sanity-check):
  Recomputes ALL 5 holdouts' historical baseline MSEs, historical candidate MSEs,
  gains, standard errors, degrees of freedom, and selection-aware envelopes, and
  asserts agreement with experiments/batch_168/results.json and individual batch
  receipts to < 1e-6 (actual target < 1e-11).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import itertools
import json
import math
import re
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
import yaml
from scipy import stats

ROOT = Path("<REPO_ROOT>")
NAS_RUN = Path("<DATA_ROOT>/runs/iteration_203")
BUNDLE_DIR = NAS_RUN / "data"
BUNDLE_NPZ = BUNDLE_DIR / "frozen_holdouts_bundle.npz"
BUNDLE_META = BUNDLE_DIR / "frozen_holdouts_meta.json"

GENEID_RE = re.compile(r"^[1-9][0-9]*$")
ID_AT_RE = re.compile(r"^[1-9][0-9]*_at$")

HOLDOUT_ORDER = ("157", "158", "164", "166", "167")
HOLDOUT_TARGET = {"157": "ERG", "158": "YAP1", "164": "ERG", "166": "ERG", "167": "ERG"}
HOLDOUT_SERIES = {
    "157": "GSE89970",
    "158": "GSE61989",
    "164": "GSE267348",
    "166": "GSE32984",
    "167": "GSE237895",
}
REGISTERED_COMPARATORS = {
    "157": ("zero", "mean", "ridge"),
    "158": ("zero", "mean", "ridge"),
    "164": ("zero", "mean", "ridge"),
    "166": ("zero", "mean", "ridge", "knn"),
    "167": ("zero", "aortic", "mean", "ridge", "knn"),
}
HISTORICAL_CANDIDATE = {
    "157": "knn",
    "158": "direct",
    "164": "knn",
    "166": "aortic",
    "167": "huvec_24h",
}
# Exact family sizes from batch_168/historical.py
# Note: in 158, batch_168 used m=21 (7 pairs x 3 arms in the 2-candidate design);
# for a single new model vs 3 baselines, m_single = 9 (3 comparisons x 3 arms).
# We compute both (exact batch_168 family_size as primary reproduction match, and
# single-candidate m=9 as sensitivity for 158).
FAMILY_SIZE_168 = {"157": 3, "158": 21, "164": 6, "166": 4, "167": 5}
FAMILY_SIZE_SINGLE = {"157": 3, "158": 9, "164": 6, "166": 4, "167": 5}

ALPHA = 0.05
MARGIN = 0.01


def _mse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))


def _corrs(y: np.ndarray, p: np.ndarray) -> Dict[str, Optional[float]]:
    if np.ptp(y) == 0 or np.ptp(p) == 0:
        return {"pearson": None, "spearman": None}
    return {
        "pearson": float(stats.pearsonr(y, p)[0]),
        "spearman": float(stats.spearmanr(y, p)[0]),
    }


def _t_crit(alpha: float, m: int, df: float) -> float:
    return float(stats.t.ppf(1.0 - alpha / (2.0 * m), df))


def _t_interval(center: float, se: Optional[float], df: float, alpha: float, m: int) -> Optional[List[float]]:
    if se is None or se == 0.0:
        return None
    half = _t_crit(alpha, m, df) * se
    return [float(center - half), float(center + half)]


def _variance(values: np.ndarray) -> float:
    return 0.0 if np.ptp(values) == 0 else float(np.var(values, ddof=1))


def _geo_table(raw: bytes, marker: str) -> Tuple[str, List[str], io.StringIO]:
    text = gzip.decompress(raw).decode("latin-1").replace("\r\n", "\n")
    head, start, tail = text.partition(marker + "_begin\n")
    body, end, _ = tail.partition("\n" + marker + "_end")
    if not (start and end):
        raise ValueError(f"Incomplete {marker} table")
    header = next(csv.reader([body.partition("\n")[0]], delimiter="\t"))
    if marker == "!platform_table":
        body = re.sub(r"(?m)^[ \t]*(?:\n|\Z)", "", body)
    return head, header, io.StringIO(body)


def _load_157() -> Dict[str, Any]:
    design = yaml.safe_load((ROOT / "experiments/batch_157/design.yaml").read_text())
    fc_path = ROOT / "experiments/batch_157/storage/freeze/experiments/batch_157/forecast.tsv.gz"
    F = pd.read_csv(fc_path, sep="\t", compression="gzip", dtype=str, keep_default_na=False).set_index("GeneID")
    donors = list(design["primary"]["donors"])
    arms = {(d, arm): list(design["primary"]["donors"][d][arm]) for d in donors for arm in ("treated", "control")}
    samples = [s for g in arms.values() for s in g]
    counts_raw = pd.read_csv(ROOT / design["primary"]["counts"], sep="\t", compression="gzip", dtype=str, keep_default_na=False)
    counts = counts_raw.set_index("GeneID")[samples].apply(pd.to_numeric, errors="raise").astype(float)
    totals = counts.sum(axis=0)
    expr = np.log2(1.0 + counts.div(totals, axis=1) * 1e6)
    level = {key: expr[group].mean(axis=1) for key, group in arms.items()}
    D = pd.DataFrame({d: level[d, "treated"] - level[d, "control"] for d in donors})
    ids = F.index[F.index.isin(D.index)]
    Y = D.loc[ids].to_numpy(dtype=np.float64)  # (G, 3)
    symbols = F.loc[ids, "symbol"].to_numpy(dtype=str)
    comps = {
        "zero": np.zeros(len(ids), dtype=np.float64),
        "mean": F.loc[ids, "ERG_mean"].to_numpy(dtype=np.float64),
        "ridge": F.loc[ids, "ERG_ridge"].to_numpy(dtype=np.float64),
        "knn": F.loc[ids, "ERG_knn"].to_numpy(dtype=np.float64),
    }
    return {
        "gene_ids": ids.to_numpy(dtype=str),
        "symbols": symbols,
        "Y": Y,
        "donors": donors,
        "comparators": comps,
    }


def _load_158() -> Dict[str, Any]:
    design = yaml.safe_load((ROOT / "experiments/batch_158/design.yaml").read_text())
    fc_path = ROOT / "experiments/batch_158/storage/freeze/experiments/batch_158/forecast.tsv.gz"
    F = pd.read_csv(fc_path, sep="\t", compression="gzip", dtype=str, keep_default_na=False).set_index("GeneID")
    spec = design["primary"]
    arms = {a: list(spec[a]) for a in ("control", "reagent1", "reagent2")}
    weights = {a: float(spec["weights"][a]) for a in ("control", "reagent1", "reagent2")}
    samples = sum(arms.values(), [])

    # GPL6244 annotation
    ann_lines = gzip.decompress((ROOT / spec["annotation"]).read_bytes()).decode("latin-1").splitlines()
    start = ann_lines.index("!platform_table_begin") + 1
    stop = ann_lines.index("!platform_table_end", start)
    annotation = pd.read_csv(
        io.StringIO("\n".join(ann_lines[start:stop])),
        sep="\t",
        dtype=str,
        quoting=csv.QUOTE_NONE,
        keep_default_na=False,
        usecols=["ID", "Gene ID"],
    ).set_index("ID")["Gene ID"].str.strip()
    unique = ~annotation.index.duplicated(keep=False)
    single = annotation.str.fullmatch(r"[1-9][0-9]*")
    mapping = annotation[unique & single]

    expr_path = ROOT / spec["expression"]
    with gzip.open(expr_path, "rt", newline="") as f:
        header = next(csv.reader(f, delimiter="\t"))
    expr = pd.read_csv(
        expr_path,
        compression="gzip",
        sep="\t",
        dtype=str,
        keep_default_na=False,
        usecols=[0, *(header.index(s) for s in samples)],
    )
    expr = expr.set_index(expr.columns[0])[samples].apply(pd.to_numeric, errors="coerce")
    measured = mapping[mapping.index.isin(expr.index)]
    probes = expr.loc[measured.index]
    bad_probe = ~np.isfinite(probes.to_numpy()).all(axis=1)
    bad_genes = measured[bad_probe].unique()
    keep = ~measured.isin(bad_genes)
    collapsed = probes[keep].groupby(measured[keep], sort=False).mean()
    ids = F.index.intersection(collapsed.index, sort=False)
    X = collapsed.loc[ids, samples].to_numpy(dtype=np.float64)  # (G, 12)
    symbols = F.loc[ids, "symbol"].to_numpy(dtype=str)
    comps = {
        "zero": np.zeros(len(ids), dtype=np.float64),
        "mean": F.loc[ids, "mean"].to_numpy(dtype=np.float64),
        "ridge": F.loc[ids, "ridge"].to_numpy(dtype=np.float64),
        "knn": F.loc[ids, "knn"].to_numpy(dtype=np.float64),
        "direct": F.loc[ids, "direct"].to_numpy(dtype=np.float64),
    }
    return {
        "gene_ids": ids.to_numpy(dtype=str),
        "symbols": symbols,
        "X": X,  # (G, 12) ordered control(4), reagent1(4), reagent2(4)
        "samples": samples,
        "arms": arms,
        "weights": weights,
        "comparators": comps,
    }


def _load_164() -> Dict[str, Any]:
    design = yaml.safe_load((ROOT / "experiments/batch_164/design.yaml").read_text())
    gsm = list(design["samples"]["control"]) + list(design["samples"]["treated"])
    matrix_path = ROOT / design["matrix"]
    meta, rows, header, in_table = {}, [], None, False
    with gzip.open(matrix_path, "rt", newline="") as fh:
        for rec in csv.reader(fh, delimiter="\t"):
            if not rec:
                continue
            key = rec[0]
            if key == "!series_matrix_table_begin":
                in_table = True
            elif key == "!series_matrix_table_end":
                in_table = False
            elif in_table and header is None:
                header = rec
            elif in_table:
                rows.append(rec)
            elif key == "!Sample_geo_accession":
                meta[key] = rec[1:]
    acc = meta["!Sample_geo_accession"]
    idx = [acc.index(g) for g in gsm]
    valid = [r for r in rows if ID_AT_RE.fullmatch(r[0])]
    gene = np.array([int(r[0][:-3]) for r in valid])
    vals = pd.to_numeric(pd.Series([r[i + 1] for r in valid for i in idx]), errors="coerce")
    M = vals.to_numpy(np.float64).reshape(len(valid), 6)

    fc = pd.read_csv(ROOT / design["forecast"], sep="\t", compression="gzip", dtype=str, keep_default_na=False)
    fid = fc["GeneID"].astype(int).to_numpy()
    complete = np.isfinite(M).all(axis=1)
    row_of = {g: k for k, g in enumerate(gene.tolist())}
    common = sorted(g for g in fid.tolist() if g in row_of and complete[row_of[g]])
    fpos = {g: k for k, g in enumerate(fid.tolist())}
    X = M[[row_of[g] for g in common]].T  # (6, G), [:3] control, [3:] treated
    f_idx = [fpos[g] for g in common]
    symbols = fc["symbol"].to_numpy(dtype=str)[f_idx]
    comps = {
        "zero": np.zeros(len(common), dtype=np.float64),
        "mean": fc["ERG_mean"].to_numpy(dtype=np.float64)[f_idx],
        "ridge": fc["ERG_ridge"].to_numpy(dtype=np.float64)[f_idx],
        "knn": fc["ERG_knn"].to_numpy(dtype=np.float64)[f_idx],
    }
    return {
        "gene_ids": np.array([str(g) for g in common], dtype=str),
        "symbols": symbols,
        "X": X,  # (6, G)
        "samples": gsm,
        "comparators": comps,
    }


def _load_166() -> Dict[str, Any]:
    design = yaml.safe_load((ROOT / "experiments/batch_166/design.yaml").read_text())
    table_path = ROOT / "data/runs/iteration_157/production/experiments/batch_157/primary_genes.tsv.gz"
    frame = pd.read_csv(table_path, sep="\t", compression="gzip", dtype=str, keep_default_na=False).set_index("GeneID")
    erg = str(design["exclude_target_geneid"])
    frame = frame.loc[frame.index != erg]

    mat_raw = (ROOT / "experiments/batch_166/storage/sources/GSE32984_series_matrix.txt.gz").read_bytes()
    ann_raw = (ROOT / "experiments/batch_166/storage/sources/GPL570.annot.gz").read_bytes()
    _, _, mat_io = _geo_table(mat_raw, "!series_matrix_table")
    signals = pd.read_csv(mat_io, sep="\t", dtype=str, keep_default_na=False).set_index("ID_REF")
    _, _, ann_io = _geo_table(ann_raw, "!platform_table")
    mapping_df = pd.read_csv(
        ann_io, sep="\t", usecols=["ID", "Gene ID"], dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE, index_col=False
    )
    gene = mapping_df.set_index("ID")["Gene ID"].fillna("").str.strip()
    controls = gene.index.str.startswith("AFFX")
    valid_map = gene.str.fullmatch(r"[1-9][0-9]*")
    mapping = gene.loc[~controls & valid_map]

    treated_gsm = ["GSM816979", "GSM816980", "GSM816981"]
    control_gsm = ["GSM816982", "GSM816983", "GSM816984"]
    samples = treated_gsm + control_gsm
    raw = signals[samples].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(raw) & raw.gt(0)
    mapped = mapping.reindex(raw.index)
    usable = mapped.notna() & valid.all(axis=1)
    levels = np.log2(raw.loc[usable]).groupby(mapped[usable], sort=False).median()
    ids = frame.index[frame.index.isin(levels.index)]
    T = levels.loc[ids, treated_gsm].to_numpy(dtype=np.float64)  # (G, 3)
    C = levels.loc[ids, control_gsm].to_numpy(dtype=np.float64)  # (G, 3)
    symbols = frame.loc[ids, "symbol"].to_numpy(dtype=str)
    comps = {
        "zero": np.zeros(len(ids), dtype=np.float64),
        "mean": frame.loc[ids, "ERG_mean"].to_numpy(dtype=np.float64),
        "ridge": frame.loc[ids, "ERG_ridge"].to_numpy(dtype=np.float64),
        "knn": frame.loc[ids, "ERG_knn"].to_numpy(dtype=np.float64),
        "aortic": frame.loc[ids, "mean_difference"].to_numpy(dtype=np.float64),
    }
    return {
        "gene_ids": ids.to_numpy(dtype=str),
        "symbols": symbols,
        "T": T,
        "C": C,
        "treated_gsm": treated_gsm,
        "control_gsm": control_gsm,
        "comparators": comps,
    }


def _load_167() -> Dict[str, Any]:
    design = yaml.safe_load((ROOT / "experiments/batch_167/design.yaml").read_text())
    fc_path = ROOT / "experiments/batch_167/storage/freeze/experiments/batch_167/forecast.tsv"
    frozen = pd.read_csv(fc_path, sep="\t", dtype=str, keep_default_na=False)
    scored = frozen[frozen["roster"] == "scored"].reset_index(drop=True)

    src_dir = ROOT / "experiments/batch_167/storage/sources"
    donor_arms = {str(k): dict(v) for k, v in design["donor_arms"].items()}
    qc = design["cell_qc"]
    archives = {}
    for arms in donor_arms.values():
        for acc in arms.values():
            hits = sorted(src_dir.glob(f"{acc}_*.tar.gz"))
            if len(hits) != 1:
                raise FileNotFoundError(f"{acc}: found {hits}")
            archives[acc] = hits[0]

    # Read shared features from first archive
    first_arch = next(iter(archives.values()))
    with tarfile.open(first_arch, "r:gz") as tar:
        raw_feat = gzip.decompress(tar.extractfile("features.tsv.gz").read()).decode("utf-8").splitlines()
    feat_rows = [tuple(line.split("\t")[:3]) for line in raw_feat]
    ge = np.array([i for i, r in enumerate(feat_rows) if r[2] == "Gene Expression"], dtype=np.int64)
    ids_ge = [feat_rows[i][0] for i in ge]
    names_ge = [feat_rows[i][1] for i in ge]
    mt = np.array([k for k, nm in enumerate(names_ge) if nm.startswith("MT-")], dtype=np.int64)
    pos = {fid: k for k, fid in enumerate(ids_ge)}
    idx = np.array([pos[f] for f in scored["feature_id"]], dtype=np.int64)

    level = {}
    for acc, path in archives.items():
        with tarfile.open(path, "r:gz") as tar:
            coo = scipy.io.mmread(gzip.GzipFile(fileobj=tar.extractfile("matrix.mtx.gz")))
        mat = sp.csr_matrix((coo.data.astype(np.int64), (coo.row, coo.col)), shape=coo.shape)
        mat.eliminate_zeros()
        rna = mat[ge]
        cols = rna.shape[1]
        total = np.asarray(rna.sum(axis=0)).ravel()
        detected = np.bincount(rna.indices, minlength=cols)
        mito = np.asarray(rna[mt].sum(axis=0)).ravel()
        frac = np.full(cols, np.inf)
        np.divide(mito, total, out=frac, where=total > 0)
        keep = (total > 0) & (detected >= qc["min_genes"]) & (detected <= qc["max_genes"]) & (frac <= qc["max_mito_fraction"])
        sums = np.asarray(rna @ keep.astype(np.int64)).ravel()
        ret_total = int(sums.sum())
        level[acc] = np.log2(1.0 + 1e6 * sums / ret_total)

    donors = ["941", "936"]
    Y = np.column_stack([level[donor_arms[d]["treated"]][idx] - level[donor_arms[d]["control"]][idx] for d in donors])
    comps = {
        "zero": np.zeros(len(scored), dtype=np.float64),
        "aortic": scored["aortic"].to_numpy(dtype=np.float64),
        "mean": scored["mean"].to_numpy(dtype=np.float64),
        "ridge": scored["ridge"].to_numpy(dtype=np.float64),
        "knn": scored["knn"].to_numpy(dtype=np.float64),
        "huvec_24h": scored["candidate"].to_numpy(dtype=np.float64),
    }
    return {
        "gene_ids": scored["GeneID"].to_numpy(dtype=str),
        "symbols": scored["symbol"].to_numpy(dtype=str),
        "Y": Y,  # (G, 2), columns [941, 936]
        "donors": donors,
        "comparators": comps,
    }


def build_or_load_bundle(rebuild: bool = False) -> Dict[str, Dict[str, Any]]:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    if not rebuild and BUNDLE_NPZ.exists() and BUNDLE_META.exists():
        meta = json.loads(BUNDLE_META.read_text())
        npz = np.load(BUNDLE_NPZ, allow_pickle=False)
        out: Dict[str, Dict[str, Any]] = {}
        for sid in HOLDOUT_ORDER:
            m = meta[sid]
            d: Dict[str, Any] = {
                "gene_ids": npz[f"{sid}_gene_ids"],
                "symbols": npz[f"{sid}_symbols"],
                "comparators": {c: npz[f"{sid}_comp_{c}"] for c in m["comparators"]},
            }
            for k in m["extra_arrays"]:
                d[k] = npz[f"{sid}_{k}"]
            for k, v in m["extra_meta"].items():
                d[k] = v
            out[sid] = d
        return out

    loaders = {"157": _load_157, "158": _load_158, "164": _load_164, "166": _load_166, "167": _load_167}
    bundle = {sid: loaders[sid]() for sid in HOLDOUT_ORDER}
    arrays: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {}
    for sid, d in bundle.items():
        arrays[f"{sid}_gene_ids"] = d["gene_ids"]
        arrays[f"{sid}_symbols"] = d["symbols"]
        for c, v in d["comparators"].items():
            arrays[f"{sid}_comp_{c}"] = v
        extra_arrays = []
        extra_meta = {}
        for k, v in d.items():
            if k in ("gene_ids", "symbols", "comparators"):
                continue
            if isinstance(v, np.ndarray):
                arrays[f"{sid}_{k}"] = v
                extra_arrays.append(k)
            else:
                extra_meta[k] = v
        meta[sid] = {
            "n_genes": int(len(d["gene_ids"])),
            "comparators": list(d["comparators"].keys()),
            "extra_arrays": extra_arrays,
            "extra_meta": extra_meta,
        }
    np.savez_compressed(BUNDLE_NPZ, **arrays)
    BUNDLE_META.write_text(json.dumps(meta, indent=2) + "\n")
    return bundle


def score_study(
    sid: str,
    data: Dict[str, Any],
    p: np.ndarray,
    *,
    alpha: float = ALPHA,
    n_portfolio: int = 5,
    margin: float = MARGIN,
    family_size_override: Optional[int] = None,
    registered_only: bool = True,
) -> Dict[str, Any]:
    """Score a candidate log2-delta vector p on frozen holdout sid."""
    p = np.asarray(p, dtype=np.float64)
    n_genes = len(data["gene_ids"])
    if p.shape != (n_genes,):
        raise ValueError(f"{sid}: expected prediction shape {(n_genes,)}, got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError(f"{sid}: nonfinite values in prediction")

    reg_comps = REGISTERED_COMPARATORS[sid]
    all_comp_names = list(data["comparators"].keys())
    m = family_size_override if family_size_override is not None else FAMILY_SIZE_168[sid]
    alpha_study = alpha / n_portfolio

    # Compute observed y, candidate MSE, baseline MSEs, and per-comparator sampling models
    comp_results: Dict[str, Any] = {}
    extra_study: Dict[str, Any] = {}

    if sid == "157":
        Y = data["Y"]  # (G, 3)
        y = Y.mean(axis=1)
        donors = data["donors"]
        cand_mse = _mse(y, p)
        cand_corrs = _corrs(y, p)
        for bname in all_comp_names:
            b = data["comparators"][bname]
            base_mse = _mse(y, b)
            gain = base_mse - cand_mse
            offset = float(np.mean(b ** 2 - p ** 2))
            proj = offset + 2.0 * ((p - b) @ Y) / n_genes
            direct = np.array([_mse(Y[:, i], b) - _mse(Y[:, i], p) for i in range(len(donors))])
            assert np.allclose(direct, proj, rtol=1e-9, atol=1e-12)
            assert math.isclose(gain, float(proj.mean()), rel_tol=1e-9, abs_tol=1e-12)
            sd = float(proj.std(ddof=1)) if np.ptp(proj) else 0.0
            se = sd / math.sqrt(len(donors)) if sd > 0 else None
            df = len(donors) - 1
            comp_results[bname] = _pack_comp(gain, base_mse, cand_mse, [{"center": gain, "se": se, "df": df}], m, alpha, alpha_study, margin,
                                             extra={"donor_gains": dict(zip(donors, direct.tolist())), "sd": sd})
    elif sid == "158":
        X = data["X"]  # (G, 12)
        samples = data["samples"]
        arms = data["arms"]
        weights = data["weights"]
        col_idx = {s: i for i, s in enumerate(samples)}
        arm_means = {a: X[:, [col_idx[s] for s in g]].mean(axis=1) for a, g in arms.items()}
        y = sum(weights[a] * arm_means[a] for a in arms)
        cand_mse = _mse(y, p)
        cand_corrs = _corrs(y, p)
        for bname in all_comp_names:
            b = data["comparators"][bname]
            base_mse = _mse(y, b)
            gain = base_mse - cand_mse
            offset = float(np.mean(b ** 2 - p ** 2))
            z = 2.0 * ((p - b) @ X) / n_genes
            weighted_mean = 0.0
            weighted_se = 0.0
            arm_details = {}
            for a, g in arms.items():
                v = z[[col_idx[s] for s in g]]
                sd = float(v.std(ddof=1)) if np.ptp(v) else 0.0
                se_a = sd / math.sqrt(len(v))
                w = weights[a]
                weighted_mean += w * float(v.mean())
                weighted_se += abs(w) * se_a
                arm_details[a] = {"mean": float(v.mean()), "sd": sd, "se": se_a, "weight": w}
            assert math.isclose(gain, offset + weighted_mean, rel_tol=1e-9, abs_tol=1e-12)
            se = weighted_se if weighted_se > 0 else None
            df = 3
            comp_results[bname] = _pack_comp(gain, base_mse, cand_mse, [{"center": gain, "se": se, "df": df}], m, alpha, alpha_study, margin,
                                             extra={"arms": arm_details})
    elif sid == "164":
        X = data["X"]  # (6, G)
        Xc, Xt = X[:3], X[3:]
        y = Xt.mean(axis=0) - Xc.mean(axis=0)
        cand_mse = _mse(y, p)
        cand_corrs = _corrs(y, p)
        for bname in all_comp_names:
            b = data["comparators"][bname]
            base_mse = _mse(y, b)
            gain = base_mse - cand_mse
            offset = float(np.mean(b ** 2 - p ** 2))
            z = 2.0 * ((p - b)[None, :] * X).mean(axis=1)
            sc = float(np.std(z[:3], ddof=1)) if np.ptp(z[:3]) else 0.0
            st = float(np.std(z[3:], ddof=1)) if np.ptp(z[3:]) else 0.0
            se_sum = (sc + st) / math.sqrt(3.0)
            assert math.isclose(gain, float(z[3:].mean() - z[:3].mean() + offset), rel_tol=1e-9, abs_tol=1e-12)
            se = se_sum if se_sum > 0 else None
            df = 2
            comp_results[bname] = _pack_comp(gain, base_mse, cand_mse, [{"center": gain, "se": se, "df": df}], m, alpha, alpha_study, margin,
                                             extra={"sd_control": sc, "sd_treated": st})
    elif sid == "166":
        T, C = data["T"], data["C"]  # (G, 3) each
        y = T.mean(axis=1) - C.mean(axis=1)
        cand_mse = _mse(y, p)
        cand_corrs = _corrs(y, p)
        for bname in all_comp_names:
            b = data["comparators"][bname]
            base_mse = _mse(y, b)
            gain = base_mse - cand_mse
            offset = float(np.mean(b ** 2 - p ** 2))
            models = []
            for order in itertools.permutations(range(3)):
                obs = T - C[:, list(order)]
                proj = offset + 2.0 * np.mean((p - b)[:, None] * obs, axis=0)
                assert math.isclose(gain, float(proj.mean()), rel_tol=1e-9, abs_tol=1e-12)
                var = _variance(proj)
                se_p = math.sqrt(var / 3.0) if var > 0 else None
                models.append({"center": gain, "se": se_p, "df": 2})
            # Conditional disjoint-arm Welch
            w = 2.0 * (p - b)[:, None]
            u = (w * T).mean(axis=0)
            v = (w * C).mean(axis=0)
            vt, vc = _variance(u), _variance(v)
            st, sc = vt / 3.0, vc / 3.0
            se_w = math.sqrt(st + sc) if (st + sc) > 0 else None
            df_w = ((st + sc) ** 2 / (st ** 2 / 2.0 + sc ** 2 / 2.0)) if se_w else 2.0
            assert math.isclose(gain, offset + float(u.mean() - v.mean()), rel_tol=1e-9, abs_tol=1e-12)
            models.append({"center": gain, "se": se_w, "df": df_w})
            comp_results[bname] = _pack_comp(gain, base_mse, cand_mse, models, m, alpha, alpha_study, margin)
    elif sid == "167":
        Y = data["Y"]  # (G, 2)
        donors = data["donors"]
        y = Y.mean(axis=1)
        cand_mse_by_donor = {d: _mse(Y[:, i], p) for i, d in enumerate(donors)}
        cand_mse = float(np.mean(list(cand_mse_by_donor.values())))
        cand_corrs = _corrs(y, p)
        extra_study["donor_corrs"] = {d: _corrs(Y[:, i], p) for i, d in enumerate(donors)}
        extra_study["cand_mse_by_donor"] = cand_mse_by_donor
        for bname in all_comp_names:
            b = data["comparators"][bname]
            base_mse_by_donor = {d: _mse(Y[:, i], b) for i, d in enumerate(donors)}
            base_mse = float(np.mean(list(base_mse_by_donor.values())))
            g = {d: base_mse_by_donor[d] - cand_mse_by_donor[d] for d in donors}
            g1, g2 = g[donors[0]], g[donors[1]]
            gain = (g1 + g2) / 2.0
            se = abs(g1 - g2) / 2.0
            se_eff = se if se > 0 else None
            df = 1
            comp_results[bname] = _pack_comp(
                gain, base_mse, cand_mse, [{"center": gain, "se": se_eff, "df": df}], m, alpha, alpha_study, margin,
                extra={"donor_gains": g, "both_donors_positive": bool(g1 > 0 and g2 > 0), "base_mse_by_donor": base_mse_by_donor},
            )
        extra_study["each_donor_beats_zero"] = comp_results["zero"]["both_donors_positive"]
    else:
        raise ValueError(f"Unknown holdout {sid}")

    # Selection-aware envelope over registered comparators
    reg_dict = {b: comp_results[b] for b in reg_comps}
    best_name = min(reg_comps, key=lambda b: reg_dict[b]["gain"])
    best_gain = reg_dict[best_name]["gain"]

    def _sel_env(key: str) -> Optional[List[float]]:
        ivs = [reg_dict[b][key] for b in reg_comps]
        if any(iv is None for iv in ivs):
            return None
        return [float(min(iv[0] for iv in ivs)), float(min(iv[1] for iv in ivs))]

    orig_env = _sel_env("original_family_95")
    exp_env = _sel_env("expanded")

    def _classify(env: Optional[List[float]]) -> str:
        if env is None:
            return "UNAVAILABLE"
        if env[1] < margin:
            return "REFUTED"
        if env[0] > margin:
            return "ESTABLISHED_GAIN"
        return "INCONCLUSIVE"

    # Oracle optimal scalar rescaling ceiling:
    # For any a, mse(y, 0) - mse(y, a*p) = 2*a*mean(p*y) - a^2*mean(p^2)
    # (exact even for donor-averaged MSE in 167 since mean_d(Y_d) = y and Y_d^2 cancels).
    p_msq = float(np.mean(p ** 2))
    py_dot = float(np.mean(p * y))
    zero_mse = comp_results["zero"]["baseline_mse"]
    best_base_mse = reg_dict[best_name]["baseline_mse"]
    if p_msq > 0.0:
        a_nonneg = max(py_dot, 0.0) / p_msq
        gain_zero_nonneg = (max(py_dot, 0.0) ** 2) / p_msq
        a_unrest = py_dot / p_msq
        gain_zero_unrest = (py_dot ** 2) / p_msq
    else:
        a_nonneg = 0.0
        gain_zero_nonneg = 0.0
        a_unrest = 0.0
        gain_zero_unrest = 0.0
    oracle_ceiling = {
        "pred_mean_sq": p_msq,
        "obs_pred_mean_prod": py_dot,
        "opt_scale_nonneg": float(a_nonneg),
        "max_gain_vs_zero_nonneg": float(gain_zero_nonneg),
        "max_gain_vs_best_baseline_nonneg": float(gain_zero_nonneg - (zero_mse - best_base_mse)),
        "opt_scale_unrestricted": float(a_unrest),
        "max_gain_vs_zero_unrestricted": float(gain_zero_unrest),
    }

    return {
        "study": sid,
        "series": HOLDOUT_SERIES[sid],
        "target": HOLDOUT_TARGET[sid],
        "n_genes": n_genes,
        "family_size": m,
        "registered_comparators": list(reg_comps),
        "candidate_mse": cand_mse,
        "observed_mean_sq": float(np.mean(y ** 2)),
        "pred_mean_sq": p_msq,
        "pred_mean": float(np.mean(p)),
        "pred_std": float(np.std(p)),
        "correlations": cand_corrs,
        "oracle_rescaling_ceiling": oracle_ceiling,
        "comparators": comp_results if not registered_only else reg_dict,
        "all_comparators": comp_results,
        "best_baseline": {
            "comparator": best_name,
            "baseline_mse": best_base_mse,
            "gain": best_gain,
            "original_family_95": reg_dict[best_name]["original_family_95"],
            "expanded": reg_dict[best_name]["expanded"],
        },
        "selection_aware_envelope": {
            "original": orig_env,
            "expanded": exp_env,
        },
        "clears_margin_point": bool(best_gain >= margin),
        "classification_at_margin": _classify(exp_env),
        **extra_study,
    }


def _pack_comp(
    gain: float,
    base_mse: float,
    cand_mse: float,
    models: List[Dict[str, Any]],
    m: int,
    alpha: float,
    alpha_study: float,
    margin: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    def _union(a: float, fam: int) -> Optional[List[float]]:
        if any(mod["se"] is None for mod in models):
            return None
        ivs = [_t_interval(mod["center"], mod["se"], mod["df"], a, fam) for mod in models]
        if any(iv is None for iv in ivs):
            return None
        return [float(min(iv[0] for iv in ivs)), float(max(iv[1] for iv in ivs))]

    orig_fam = _union(alpha, m)
    expanded = _union(alpha_study, m)
    out = {
        "gain": float(gain),
        "baseline_mse": float(base_mse),
        "candidate_mse": float(cand_mse),
        "se": models[0]["se"] if len(models) == 1 else [mod["se"] for mod in models],
        "df": models[0]["df"] if len(models) == 1 else [mod["df"] for mod in models],
        "sampling_models": len(models),
        "original_family_95": orig_fam,
        "expanded": expanded,
        "expanded_half_width": None if expanded is None else float((expanded[1] - expanded[0]) / 2.0),
        "expanded_upper_below_margin": None if expanded is None else bool(expanded[1] < margin),
    }
    if extra:
        out.update(extra)
    return out


def score_portfolio(
    bundle: Dict[str, Dict[str, Any]],
    pred_by_target: Mapping[str, Mapping[str, float]],
    *,
    alpha: float = ALPHA,
    margin: float = MARGIN,
    use_168_family_sizes: bool = True,
) -> Dict[str, Any]:
    """Evaluate predictions (symbol -> log2 delta) for ERG and YAP1 across all 5 holdouts."""
    studies = {}
    coverage = {}
    for sid in HOLDOUT_ORDER:
        target = HOLDOUT_TARGET[sid]
        pred_map = pred_by_target[target]
        syms = bundle[sid]["symbols"]
        p = np.zeros(len(syms), dtype=np.float64)
        missing = 0
        for i, sym in enumerate(syms):
            if sym in pred_map:
                p[i] = pred_map[sym]
            else:
                missing += 1
        coverage[sid] = {"scored_genes": len(syms), "predicted_genes": len(syms) - missing, "missing_filled_zero": missing}
        fam_m = FAMILY_SIZE_168[sid] if use_168_family_sizes else FAMILY_SIZE_SINGLE[sid]
        studies[sid] = score_study(sid, bundle[sid], p, alpha=alpha, n_portfolio=5, margin=margin, family_size_override=fam_m, registered_only=False)

    gains = [studies[sid]["best_baseline"]["gain"] for sid in HOLDOUT_ORDER]
    envs = [studies[sid]["selection_aware_envelope"]["expanded"] for sid in HOLDOUT_ORDER]
    mean_gain = float(np.mean(gains))
    if any(e is None for e in envs):
        port_ci = None
        decision = "UNAVAILABLE"
    else:
        port_ci = [float(np.mean([e[0] for e in envs])), float(np.mean([e[1] for e in envs]))]
        if port_ci[1] < margin:
            decision = "REFUTED"
        elif port_ci[0] > margin:
            decision = "ESTABLISHED_GAIN"
        else:
            decision = "INCONCLUSIVE"
    return {
        "studies": studies,
        "coverage": coverage,
        "portfolio_5": {
            "studies": list(HOLDOUT_ORDER),
            "n_studies": 5,
            "two_sided_alpha_per_study": alpha / 5.0,
            "mean_best_baseline_gain": mean_gain,
            "point_minus_margin": mean_gain - margin,
            "n_clearing_margin": int(sum(studies[s]["clears_margin_point"] for s in HOLDOUT_ORDER)),
            "n_positive_gain": int(sum(studies[s]["best_baseline"]["gain"] > 0 for s in HOLDOUT_ORDER)),
            "conditional_interval": port_ci,
            "decision": decision,
        },
    }


def run_sanity_check(bundle: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Verify < 1e-6 reproduction of all 5 holdouts' historical MSEs, gains, and batch_168 intervals."""
    b168 = json.loads((ROOT / "experiments/batch_168/results.json").read_text())["exp_168_historical_portfolio"]["studies"]
    receipts_mse = {
        "157": json.loads((ROOT / "experiments/batch_157/results.json").read_text())["exp_157_vascular_transfer"]["primary"]["scores"]["models"],
        "158": json.loads((ROOT / "experiments/batch_158/results.json").read_text())["exp_158_yap1_transfer"]["primary"]["models"],
        "164": json.loads((ROOT / "experiments/batch_164/results.json").read_text())["exp_164_erg_transfer"]["scores"]["comparisons"],
        "166": json.loads((ROOT / "experiments/batch_166/results.json").read_text())["exp_166_isolate_transfer"]["primary_24h"]["group_mean_mse"],
        "167": json.loads((ROOT / "experiments/batch_167/results.json").read_text())["exp_167_tissue_transfer"]["primary"]["mse"]["donor_mean"],
    }

    max_err = 0.0
    checks: Dict[str, Any] = {}
    for sid in HOLDOUT_ORDER:
        hist_cand = HISTORICAL_CANDIDATE[sid]
        p = bundle[sid]["comparators"][hist_cand]
        # Score at n_portfolio=8 to reproduce batch_168 expanded intervals EXACTLY!
        res = score_study(sid, bundle[sid], p, alpha=ALPHA, n_portfolio=8, margin=MARGIN, family_size_override=FAMILY_SIZE_168[sid], registered_only=False)
        ref_168 = b168[sid]
        study_max = 0.0

        def _chk(a: float, b: float, label: str) -> None:
            nonlocal max_err, study_max
            diff = abs(float(a) - float(b))
            study_max = max(study_max, diff)
            max_err = max(max_err, diff)
            if diff >= 1e-6:
                raise AssertionError(f"SANITY GATE FAILED on {sid} {label}: got {a!r} vs ref {b!r} (diff={diff:.3e})")

        _chk(res["n_genes"], ref_168["genes"], "n_genes")
        _chk(res["best_baseline"]["gain"], ref_168["best_baseline"]["gain"], "best_baseline_gain")
        for bname, ref_c in ref_168["comparators"].items():
            got_c = res["comparators"][bname]
            _chk(got_c["gain"], ref_c["gain"], f"{bname}.gain")
            for k in range(2):
                _chk(got_c["original_family_95"][k], ref_c["original_family_95"][k], f"{bname}.orig[{k}]")
                _chk(got_c["expanded"][k], ref_c["expanded"][k], f"{bname}.exp[{k}]")
        for k in range(2):
            _chk(res["selection_aware_envelope"]["original"][k], ref_168["selection_aware_envelope"]["original"][k], f"env_orig[{k}]")
            _chk(res["selection_aware_envelope"]["expanded"][k], ref_168["selection_aware_envelope"]["expanded"][k], f"env_exp[{k}]")

        # Also check absolute MSEs against each individual batch receipt
        if sid == "157":
            _chk(res["candidate_mse"], receipts_mse["157"]["knn"]["mse"], "cand_mse")
            for b in ("zero", "mean", "ridge"):
                _chk(res["comparators"][b]["baseline_mse"], receipts_mse["157"][b]["mse"], f"{b}_mse")
        elif sid == "158":
            _chk(res["candidate_mse"], receipts_mse["158"]["direct"]["mse"], "cand_mse")
            for b in ("zero", "mean", "ridge", "knn"):
                _chk(res["all_comparators"][b]["baseline_mse"], receipts_mse["158"][b]["mse"], f"{b}_mse")
        elif sid == "164":
            for b in ("zero", "mean", "ridge"):
                _chk(res["comparators"][b]["baseline_mse"], receipts_mse["164"][b]["mse_baseline"], f"{b}_mse")
                _chk(res["candidate_mse"], receipts_mse["164"][b]["mse_model"], f"{b}_cand_mse")
        elif sid == "166":
            _chk(res["candidate_mse"], receipts_mse["166"]["empirical"], "cand_mse")
            for b in ("zero", "mean", "ridge", "knn"):
                _chk(res["comparators"][b]["baseline_mse"], receipts_mse["166"][b], f"{b}_mse")
        elif sid == "167":
            _chk(res["candidate_mse"], receipts_mse["167"]["candidate"], "cand_mse")
            for b in ("zero", "aortic", "mean", "ridge", "knn"):
                _chk(res["comparators"][b]["baseline_mse"], receipts_mse["167"][b], f"{b}_mse")

        checks[sid] = {
            "n_genes": res["n_genes"],
            "historical_candidate": hist_cand,
            "candidate_mse": res["candidate_mse"],
            "best_baseline": res["best_baseline"]["comparator"],
            "best_baseline_mse": res["best_baseline"]["baseline_mse"],
            "best_baseline_gain": res["best_baseline"]["gain"],
            "max_abs_diff_vs_receipts": study_max,
            "passed_1e_6_gate": study_max < 1e-6,
        }

    return {"passed": max_err < 1e-6, "max_abs_diff": max_err, "studies": checks}


def _load_model_runs(model_dir: Path, seeds: Sequence[int], scale_key: str) -> Tuple[Dict[int, Dict[str, Dict[str, float]]], Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Load per-seed predictions for Split A (ERG) and Split B (YAP1), plus 3-seed mean ensemble."""
    per_seed: Dict[int, Dict[str, Dict[str, float]]] = {}
    meta_records: Dict[str, Any] = {}
    arrays_by_target: Dict[str, List[np.ndarray]] = {"ERG": [], "YAP1": []}
    gene_names_ref: Optional[np.ndarray] = None

    for seed in seeds:
        per_seed[seed] = {}
        for split_name, target in (("split_A", "ERG"), ("split_B", "YAP1")):
            tag = f"{split_name}_seed{seed}"
            jpath = model_dir / f"{tag}.json"
            npath = model_dir / f"{tag}.npz"
            if not (jpath.exists() and npath.exists()):
                raise FileNotFoundError(f"Missing model output: {jpath} / {npath}")
            rec = json.loads(jpath.read_text())
            npz = np.load(npath, allow_pickle=False)
            gnames = npz["gene_names"]
            vec = npz[scale_key].astype(np.float64)
            if not np.isfinite(vec).all():
                raise ValueError(f"Non-finite values in {npath}[{scale_key}]")
            if gene_names_ref is None:
                gene_names_ref = gnames
            elif not np.array_equal(gene_names_ref, gnames):
                raise ValueError(f"Gene order mismatch in {npath}")
            per_seed[seed][target] = dict(zip(gnames.tolist(), vec.tolist()))
            arrays_by_target[target].append(vec)
            meta_records[tag] = rec

    assert gene_names_ref is not None
    ensemble: Dict[str, Dict[str, float]] = {}
    for target in ("ERG", "YAP1"):
        mean_vec = np.mean(np.stack(arrays_by_target[target], axis=0), axis=0)
        ensemble[target] = dict(zip(gene_names_ref.tolist(), mean_vec.tolist()))
    return per_seed, ensemble, meta_records


def _summarize_across_seeds(seed_results: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute across-seed mean, SD (ddof=1), min, max, and SD > 50% of |effect| flag."""
    seeds = sorted(seed_results.keys())
    per_study: Dict[str, Any] = {}
    for sid in HOLDOUT_ORDER:
        gains = np.array([seed_results[s]["studies"][sid]["best_baseline"]["gain"] for s in seeds], dtype=np.float64)
        mses = np.array([seed_results[s]["studies"][sid]["candidate_mse"] for s in seeds], dtype=np.float64)
        pearsons = np.array([seed_results[s]["studies"][sid]["correlations"]["pearson"] for s in seeds], dtype=np.float64)
        spearmans = np.array([seed_results[s]["studies"][sid]["correlations"]["spearman"] for s in seeds], dtype=np.float64)
        mean_g = float(gains.mean())
        sd_g = float(gains.std(ddof=1)) if len(gains) > 1 else 0.0
        entry: Dict[str, Any] = {
            "seeds": seeds,
            "best_baseline_gain_by_seed": {str(s): float(g) for s, g in zip(seeds, gains)},
            "best_baseline_gain_mean": mean_g,
            "best_baseline_gain_sd": sd_g,
            "best_baseline_gain_min": float(gains.min()),
            "best_baseline_gain_max": float(gains.max()),
            "sd_exceeds_50pct_of_abs_mean_gain": bool(sd_g > 0.5 * abs(mean_g)) if abs(mean_g) > 0 else bool(sd_g > 0),
            "candidate_mse_mean": float(mses.mean()),
            "candidate_mse_sd": float(mses.std(ddof=1)) if len(mses) > 1 else 0.0,
            "pearson_mean": float(pearsons.mean()),
            "pearson_sd": float(pearsons.std(ddof=1)) if len(pearsons) > 1 else 0.0,
            "spearman_mean": float(spearmans.mean()),
            "spearman_sd": float(spearmans.std(ddof=1)) if len(spearmans) > 1 else 0.0,
            "n_seeds_clearing_margin": int(sum(seed_results[s]["studies"][sid]["clears_margin_point"] for s in seeds)),
        }
        if sid == "167":
            entry["n_seeds_both_donors_beat_zero"] = int(sum(seed_results[s]["studies"][sid]["each_donor_beats_zero"] for s in seeds))
        per_study[sid] = entry

    port_gains = np.array([seed_results[s]["portfolio_5"]["mean_best_baseline_gain"] for s in seeds], dtype=np.float64)
    pm = float(port_gains.mean())
    psd = float(port_gains.std(ddof=1)) if len(port_gains) > 1 else 0.0
    return {
        "per_study": per_study,
        "portfolio_5": {
            "mean_gain_by_seed": {str(s): float(g) for s, g in zip(seeds, port_gains)},
            "mean_gain_across_seeds": pm,
            "sd_gain_across_seeds": psd,
            "sd_exceeds_50pct_of_abs_mean_gain": bool(psd > 0.5 * abs(pm)) if abs(pm) > 0 else bool(psd > 0),
        },
    }


def score_all_models(bundle: Dict[str, Dict[str, Any]], seeds: Sequence[int] = (42, 43, 44)) -> Dict[str, Any]:
    """Run sanity gate, score GEARS & scGPT (all seeds + ensemble, primary & CPM sensitivity), write results.json."""
    import os
    import platform
    import subprocess
    import tempfile
    from datetime import datetime, timezone
    from importlib.metadata import PackageNotFoundError, version

    sanity = run_sanity_check(bundle)
    if not sanity["passed"]:
        raise RuntimeError(f"Mandatory <1e-6 sanity gate failed: max_abs_diff={sanity['max_abs_diff']}")

    # Historical 5-study portfolio (for direct side-by-side comparison at alpha/5)
    hist_studies = {}
    for sid in HOLDOUT_ORDER:
        hc = HISTORICAL_CANDIDATE[sid]
        hist_studies[sid] = score_study(
            sid, bundle[sid], bundle[sid]["comparators"][hc], alpha=ALPHA, n_portfolio=5, margin=MARGIN,
            family_size_override=FAMILY_SIZE_168[sid], registered_only=False
        )
    hist_envs = [hist_studies[s]["selection_aware_envelope"]["expanded"] for s in HOLDOUT_ORDER]
    hist_port = {
        "studies": list(HOLDOUT_ORDER),
        "n_studies": 5,
        "mean_best_baseline_gain": float(np.mean([hist_studies[s]["best_baseline"]["gain"] for s in HOLDOUT_ORDER])),
        "conditional_interval": [float(np.mean([e[0] for e in hist_envs])), float(np.mean([e[1] for e in hist_envs]))],
    }

    models_out: Dict[str, Any] = {}
    for mname, mdir in (("GEARS", NAS_RUN / "gears"), ("scGPT", NAS_RUN / "scgpt")):
        model_entry: Dict[str, Any] = {"scales": {}}
        for scale_label, scale_key in (
            ("primary_delta_log2_1p_10k", "delta_log2_1p_10k"),
            ("sensitivity_delta_log2_1p_cpm", "delta_log2_1p_cpm"),
        ):
            per_seed_preds, ens_pred, meta_recs = _load_model_runs(mdir, seeds, scale_key)
            seed_scores_168 = {
                s: score_portfolio(bundle, per_seed_preds[s], alpha=ALPHA, margin=MARGIN, use_168_family_sizes=True)
                for s in seeds
            }
            ens_score_168 = score_portfolio(bundle, ens_pred, alpha=ALPHA, margin=MARGIN, use_168_family_sizes=True)
            ens_score_single = score_portfolio(bundle, ens_pred, alpha=ALPHA, margin=MARGIN, use_168_family_sizes=False)

            # Leave-one-out & without-167 sensitivity on the 3-seed ensemble
            loo = {}
            for drop_sid in HOLDOUT_ORDER:
                kept = [s for s in HOLDOUT_ORDER if s != drop_sid]
                sub_studies = {
                    s: score_study(
                        s, bundle[s],
                        np.array([ens_pred[HOLDOUT_TARGET[s]].get(sym, 0.0) for sym in bundle[s]["symbols"]], dtype=np.float64),
                        alpha=ALPHA, n_portfolio=4, margin=MARGIN, family_size_override=FAMILY_SIZE_168[s], registered_only=False
                    )
                    for s in kept
                }
                sub_envs = [sub_studies[s]["selection_aware_envelope"]["expanded"] for s in kept]
                loo[drop_sid] = {
                    "kept_studies": kept,
                    "mean_best_baseline_gain": float(np.mean([sub_studies[s]["best_baseline"]["gain"] for s in kept])),
                    "conditional_interval": [
                        float(np.mean([e[0] for e in sub_envs])),
                        float(np.mean([e[1] for e in sub_envs])),
                    ] if all(e is not None for e in sub_envs) else None,
                }

            model_entry["scales"][scale_label] = {
                "scale_key": scale_key,
                "by_seed": {str(s): seed_scores_168[s] for s in seeds},
                "across_seed_summary": _summarize_across_seeds(seed_scores_168),
                "ensemble_mean_prediction_family168": ens_score_168,
                "ensemble_mean_prediction_family_single": ens_score_single,
                "ensemble_leave_one_out": loo,
                "ensemble_without_167": loo["167"],
            }
            if "run_metadata" not in model_entry:
                model_entry["run_metadata"] = meta_recs
        models_out[mname] = model_entry

    pkgs = {}
    for p in ("torch", "scanpy", "anndata", "cell-gears", "torch-geometric", "numpy", "pandas", "scipy", "scikit-learn"):
        try:
            pkgs[p] = version(p)
        except PackageNotFoundError:
            pkgs[p] = None

    prep_summary = json.loads((BUNDLE_DIR / "prepare_summary.json").read_text()) if (BUNDLE_DIR / "prepare_summary.json").exists() else None
    git_head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    full_results = {
        "exp_203_standard_model_benchmark": {
            "status": "completed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": "5 frozen endothelial perturbation holdouts (157, 158, 164, 166, 167) trained on GSE210681 teloHAEC Perturb-seq",
            "alpha": ALPHA,
            "margin": MARGIN,
            "seeds": list(seeds),
            "scale_definitions": {
                "primary_delta_log2_1p_10k": "(pred_mean_ln1p - ctrl_mean_ln1p) / ln(2) — direct base-2 conversion of native GEARS/scGPT cell-level ln(1+CP10K) predictions",
                "sensitivity_delta_log2_1p_cpm": "log2(1 + 100 * expm1(max(pred_mean_ln1p, 0))) - log2(1 + 100 * expm1(max(ctrl_mean_ln1p, 0))) — bulk log2(1+CPM) scale-aligned conversion",
            },
            "data_summary": prep_summary,
            "sanity_gate": sanity,
            "historical_5_holdouts_reference": {"studies": hist_studies, "portfolio_5": hist_port},
            "models": models_out,
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "git_head": git_head,
                "packages": pkgs,
            },
        }
    }

    payload = json.dumps(full_results, indent=2, allow_nan=False) + "\n"
    out_nas = NAS_RUN / "results.json"
    with tempfile.NamedTemporaryFile("w", dir=NAS_RUN, prefix=".results.", delete=False) as tf:
        tmp = Path(tf.name)
        try:
            tf.write(payload)
            tf.flush()
            os.fsync(tf.fileno())
            tf.close()
            tmp.replace(out_nas)
        finally:
            tmp.unlink(missing_ok=True)
    link = ROOT / "experiments/batch_203/results.json"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to("storage/results.json")
    print(f"Wrote strict-JSON results to {out_nas} (symlinked at {link})", flush=True)
    return full_results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="Rebuild frozen holdout bundle from raw sources")
    ap.add_argument("--sanity-check", action="store_true", help="Run mandatory <1e-6 reproduction sanity gate")
    ap.add_argument("--score-all", action="store_true", help="Score GEARS & scGPT (all seeds + ensemble) and write results.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()

    bundle = build_or_load_bundle(rebuild=args.rebuild)
    if args.score_all:
        res = score_all_models(bundle, seeds=args.seeds)
        exp = res["exp_203_standard_model_benchmark"]
        print("=== SANITY GATE:", exp["sanity_gate"]["passed"], "max_abs_diff:", exp["sanity_gate"]["max_abs_diff"])
        for mname in ("GEARS", "scGPT"):
            for sc_name in ("primary_delta_log2_1p_10k", "sensitivity_delta_log2_1p_cpm"):
                s = exp["models"][mname]["scales"][sc_name]
                p5 = s["ensemble_mean_prediction_family168"]["portfolio_5"]
                print(f"\n[{mname} | {sc_name}] 3-seed ensemble 5-study mean gain={p5['mean_best_baseline_gain']:+.5f}, CI={p5['conditional_interval']}, decision={p5['decision']}, clears_+0.01={p5['n_clearing_margin']}/5")
                for sid in HOLDOUT_ORDER:
                    st = s["ensemble_mean_prediction_family168"]["studies"][sid]
                    sd_info = s["across_seed_summary"]["per_study"][sid]
                    print(
                        f"  {sid} ({st['series']} {st['target']}): cand_mse={st['candidate_mse']:.5f}, "
                        f"best={st['best_baseline']['comparator']}({st['best_baseline']['baseline_mse']:.5f}), "
                        f"ens_gain={st['best_baseline']['gain']:+.5f}, seed_mean={sd_info['best_baseline_gain_mean']:+.5f}±{sd_info['best_baseline_gain_sd']:.5f}, "
                        f"r={st['correlations']['pearson']:+.4f}, rho={st['correlations']['spearman']:+.4f}, "
                        f"5study_env={[round(x, 5) for x in st['selection_aware_envelope']['expanded']]}"
                    )
        return

    if args.sanity_check or True:
        report = run_sanity_check(bundle)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
