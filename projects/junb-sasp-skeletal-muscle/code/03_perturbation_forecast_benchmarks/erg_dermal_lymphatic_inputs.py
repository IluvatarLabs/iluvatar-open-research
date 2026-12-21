"""Input loader for batch_164: GEO series matrix arrays and frozen batch_157 ERG forecasts."""
import csv
import gzip
import re
import numpy as np
import pandas as pd

FORECAST_COLS = ["ERG_knn", "ERG_mean", "ERG_ridge"]
ID_RE = re.compile(r"^[1-9][0-9]*_at$")


def load_arrays(matrix_path, forecast_path, cfg):
    gsm = list(cfg["samples"]["control"]) + list(cfg["samples"]["treated"])
    titles = list(cfg["sample_titles"]["control"]) + list(cfg["sample_titles"]["treated"])
    labels = [cfg["arm_labels"]["control"]] * 3 + [cfg["arm_labels"]["treated"]] * 3
    target = int(cfg["target_entrez_id"])
    meta, sirna, rows, header, in_table = {}, None, [], None, False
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
            elif key == "!Sample_characteristics_ch1":
                if any(v.startswith("sirna:") for v in rec[1:]):
                    if not (sirna is None):
                        raise ValueError("more than one sirna characteristics line")
                    sirna = rec[1:]
            elif key in ("!Sample_geo_accession", "!Sample_title", "!Sample_platform_id"):
                if not (key not in meta):
                    raise ValueError(f"repeated {key}")
                meta[key] = rec[1:]
    acc = meta["!Sample_geo_accession"]
    if not (header is not None and header[0] == "ID_REF" and header[1:] == acc):
        raise ValueError("matrix header order differs from preamble")
    if not (len(acc) == 12 and len(set(acc)) == 12):
        raise ValueError(f"expected 12 unique arrays, got {len(acc)}")
    idx = [acc.index(g) for g in gsm]
    for name, got, want in (("title", meta["!Sample_title"], titles), ("label", sirna, labels)):
        if not ([got[i] for i in idx] == want):
            raise ValueError(f"{name} mismatch: {[got[i] for i in idx]}")
    if not (all(meta["!Sample_platform_id"][i] == cfg["platform"] for i in idx)):
        raise ValueError("platform mismatch")
    if not (len(rows) == 23786 and all(len(r) == 13 for r in rows)):
        raise ValueError("row count or width mismatch")
    valid = [r for r in rows if ID_RE.fullmatch(r[0])]
    gene = np.array([int(r[0][:-3]) for r in valid])
    if not (len(set(gene.tolist())) == len(gene)):
        raise ValueError("duplicate mapped GeneIDs in matrix")
    vals = pd.to_numeric(pd.Series([r[i + 1] for r in valid for i in idx]), errors="coerce")
    M = vals.to_numpy(float).reshape(len(valid), 6)
    erg = M[gene == target][0] if (gene == target).any() else np.full(6, np.nan)

    fc = pd.read_csv(forecast_path, sep="\t", dtype=str, keep_default_na=False)
    if not {"GeneID", *FORECAST_COLS}.issubset(fc.columns):
        raise ValueError(f"Missing required forecast columns in {list(fc.columns)}")
    fid = fc["GeneID"]
    if not (fid.str.fullmatch(r"[1-9][0-9]*").all()):
        raise ValueError("ambiguous or non-integer forecast GeneID")
    fid = fid.astype(int).to_numpy()
    if not (len(set(fid.tolist())) == len(fid) == 11450 and target not in set(fid.tolist())):
        raise ValueError("frozen registry mismatch")
    F = fc[FORECAST_COLS].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not (np.isfinite(F).all()):
        raise ValueError("nonfinite frozen prediction")

    complete = np.isfinite(M).all(axis=1)
    row_of = {g: k for k, g in enumerate(gene.tolist())}
    common = sorted(g for g in fid.tolist() if g in row_of and complete[row_of[g]])
    fpos = {g: k for k, g in enumerate(fid.tolist())}
    X = M[[row_of[g] for g in common]].T
    f = F[[fpos[g] for g in common]]
    dup = [[gsm[a], gsm[b]] for a in range(6) for b in range(a + 1, 6) if np.array_equal(M[:, a], M[:, b], equal_nan=True)]
    qc = {"arrays_deposited": len(acc), "matrix_ids": len(gene), "non_gene_probes": len(rows) - len(gene), "forecast_ids": len(fid),
          "mapped_in_matrix": int(sum(g in row_of for g in fid.tolist())),
          "missing_values_selected": int((~np.isfinite(M)).sum()), "incomplete_rows": int((~complete).sum()),
          "common_complete_genes": len(common), "erg_finite": bool(np.isfinite(erg).all()),
          "erg_values": [float(v) if np.isfinite(v) else None for v in erg],
          "array_ranges": {g: [float(M[np.isfinite(M[:, k]), k].min()), float(M[np.isfinite(M[:, k]), k].max())] if np.isfinite(M[:, k]).any() else None
                           for k, g in enumerate(gsm)},
          "duplicate_pairs": dup, "below_minimum_genes": len(common) < int(cfg["minimum_genes"])}
    return X, f, erg, qc
