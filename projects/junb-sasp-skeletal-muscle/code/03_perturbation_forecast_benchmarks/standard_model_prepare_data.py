#!/usr/bin/env python3
"""Parse GSE210681 Perturb-seq RDS matrix + Dialout guide table into Split A & Split B AnnData.

Stage 1 (--extract-raw):
  Streams double-gzipped GSE210681_aggregated.2kG.library.mtx.gene_x_cell.RDS.gz
  (R XDR dense REALSXP: 36,601 genes x 214,449 cells, column-major float64 UMI counts)
  in a single low-memory streaming pass into sparse CSR uint32 and extracts dim/dimnames
  from the trailing R attributes. Saves gse210681_raw_counts.h5ad on NAS.

Stage 2 (--build-splits):
  Applies Schnitzler et al. (2024) exact singlet rule from GSE210681_Dialout_guides_per_CBC.txt.gz:
    max_umi_ct >= 4 and X2nd_place_umi_ct <= 0.25 * max_umi_ct
  Verifies control labeling, compares empirical GSE210681 log2FC vs Schnitzler's log2fcs.gz
  to confirm scale alignment, verifies ERG is absent from perturbations, constructs:
    - Split A (ERG holdouts 157, 164, 166, 167): all QC-passing single-gene perturbations + ctrl
    - Split B (YAP1 holdout 158): identical except 0 YAP1-perturbed cells (strict anti-leakage)
  Saves normalized log1p(CP10K) AnnData + metadata JSON on NAS.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

ROOT = Path("<REPO_ROOT>")
SRC_168 = Path("<DATA_ROOT>/runs/iteration_168/sources")
NAS_DATA = Path("<DATA_ROOT>/runs/iteration_203/data")

RDS_GZ = SRC_168 / "GSE210681_aggregated.2kG.library.mtx.gene_x_cell.RDS.gz"
DIALOUT_GZ = SRC_168 / "GSE210681_Dialout_guides_per_CBC.txt.gz"
LOG2FCS_GZ = ROOT / "data/runs/iteration_111/inputs/log2fcs.gz"
RAW_H5AD = NAS_DATA / "gse210681_raw_counts.h5ad"

N_GENES_EXPECTED = 36601
N_CELLS_EXPECTED = 214449
N_ELEM_EXPECTED = N_GENES_EXPECTED * N_CELLS_EXPECTED  # 7,849,047,849


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = stream.read(rem)
        if not b:
            raise EOFError(f"Unexpected EOF with {rem} bytes remaining")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def extract_raw_rds(force: bool = False) -> Path:
    NAS_DATA.mkdir(parents=True, exist_ok=True)
    if RAW_H5AD.exists() and not force:
        print(f"Found existing {RAW_H5AD}, skipping RDS extraction.", flush=True)
        return RAW_H5AD

    sys.path.insert(0, str(SRC_168 / "python"))
    import rdata

    t0 = time.time()
    print(f"Streaming double-gzipped {RDS_GZ} via gzip pipeline...", flush=True)
    # Two C-speed gzip processes in pipeline for ~400-600 MB/s decompression
    p1 = subprocess.Popen(["gzip", "-dc", str(RDS_GZ)], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["gzip", "-dc"], stdin=p1.stdout, stdout=subprocess.PIPE, bufsize=16 * 1024 * 1024)
    p1.stdout.close()

    try:
        hdr = _read_exact(p2.stdout, 39)
        if hdr[:2] != b"X\n":
            raise ValueError(f"Unexpected RDS magic: {hdr[:10]!r}")
        flags, marker, n_elem = struct.unpack(">IiQ", hdr[23:39])
        if flags != 0x020E or marker != -1 or n_elem != N_ELEM_EXPECTED:
            raise ValueError(f"Unexpected RDS REALSXP header: flags=0x{flags:x}, marker={marker}, n_elem={n_elem}")
        print(f"Verified RDS header: flags=0x{flags:x}, n_elem={n_elem} ({N_GENES_EXPECTED} x {N_CELLS_EXPECTED})", flush=True)

        chunk_cells = 2048
        csr_chunks = []
        total_nnz = 0
        cells_done = 0
        while cells_done < N_CELLS_EXPECTED:
            nc = min(chunk_cells, N_CELLS_EXPECTED - cells_done)
            n_bytes = nc * N_GENES_EXPECTED * 8
            buf = _read_exact(p2.stdout, n_bytes)
            arr = np.frombuffer(buf, dtype=">f8").reshape(nc, N_GENES_EXPECTED)
            # Fast nonzero extraction per chunk
            rows, cols = np.nonzero(arr)
            vals = arr[rows, cols]
            if not (np.isfinite(vals).all() and (vals > 0).all() and np.all(vals == np.floor(vals))):
                raise ValueError(f"Non-integer or invalid UMI counts detected in cells {cells_done}..{cells_done+nc}")
            vals_u32 = vals.astype(np.uint32)
            # Build CSR for this chunk directly
            counts_per_row = np.bincount(rows, minlength=nc)
            indptr = np.empty(nc + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(counts_per_row, out=indptr[1:])
            chunk_csr = sp.csr_matrix((vals_u32, cols.astype(np.int32), indptr), shape=(nc, N_GENES_EXPECTED))
            csr_chunks.append(chunk_csr)
            total_nnz += len(vals_u32)
            cells_done += nc
            if cells_done % (chunk_cells * 10) == 0 or cells_done == N_CELLS_EXPECTED:
                dt = time.time() - t0
                print(f"  Parsed {cells_done}/{N_CELLS_EXPECTED} cells ({100*cells_done/N_CELLS_EXPECTED:.1f}%), nnz={total_nnz:,}, elapsed={dt:.1f}s", flush=True)

        # Remaining bytes in stream are the R attributes (dim + dimnames)
        tail = p2.stdout.read()
        print(f"Read trailing attribute bytes: {len(tail):,} bytes in {time.time()-t0:.1f}s", flush=True)
    finally:
        p2.wait()
        p1.wait()

    if p1.returncode != 0 or p2.returncode != 0:
        raise RuntimeError(f"gzip pipeline failed: rc1={p1.returncode}, rc2={p2.returncode}")

    # Parse trailing attributes by wrapping with a 0-length REALSXP that has has_attr=1
    dummy_rds = hdr[:23] + struct.pack(">II", 0x020E, 0) + tail
    parsed_attr = rdata.parser.parse_data(dummy_rds)
    attrs = rdata.conversion.convert(parsed_attr.object.attributes)
    print("Parsed RDS attributes keys:", list(attrs.keys()), flush=True)
    dim = [int(x) for x in attrs["dim"]]
    dimnames = attrs["dimnames"]
    gene_names = [str(g) for g in dimnames[0]]
    cell_barcodes = [str(c) for c in dimnames[1]]
    print(f"Verified dim={dim}, len(genes)={len(gene_names)}, len(barcodes)={len(cell_barcodes)}", flush=True)
    print("Sample gene_names:", gene_names[:10])
    print("Sample barcodes:", cell_barcodes[:10])
    if dim != [N_GENES_EXPECTED, N_CELLS_EXPECTED]:
        raise ValueError(f"dim mismatch: {dim} vs {[N_GENES_EXPECTED, N_CELLS_EXPECTED]}")
    if len(gene_names) != N_GENES_EXPECTED or len(cell_barcodes) != N_CELLS_EXPECTED:
        raise ValueError("dimnames length mismatch")

    print("Stacking CSR chunks...", flush=True)
    X = sp.vstack(csr_chunks, format="csr")
    del csr_chunks
    print(f"Stacked CSR shape={X.shape}, nnz={X.nnz:,}, dtype={X.dtype}", flush=True)

    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=pd.Index(cell_barcodes, name="barcode")),
        var=pd.DataFrame({"raw_gene": gene_names}, index=pd.Index(gene_names, name="raw_gene")),
    )
    tmp_path = RAW_H5AD.with_suffix(".h5ad.tmp")
    adata.write_h5ad(tmp_path)
    tmp_path.replace(RAW_H5AD)
    print(f"Saved {RAW_H5AD} ({RAW_H5AD.stat().st_size / 1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    return RAW_H5AD


def inspect_and_build_splits(inspect_only: bool = False) -> None:
    from experiments.batch_203.evaluate_holdouts import build_or_load_bundle, HOLDOUT_ORDER

    print(f"Loading {RAW_H5AD}...", flush=True)
    adata = sc.read_h5ad(RAW_H5AD)
    print("Raw AnnData:", adata.shape, "nnz:", adata.X.nnz, flush=True)
    print("First 15 raw var names:", adata.var_names[:15].tolist())

    # Check raw gene format (is it symbol:ENSG or just symbol?)
    sample_genes = adata.var_names[:100].tolist()
    has_colon = sum(":" in g for g in sample_genes)
    print(f"Raw var names with ':' in first 100: {has_colon}")
    if has_colon > 50:
        symbols = pd.Series(adata.var_names).str.rpartition(":")[0].to_numpy()
        ensembl = pd.Series(adata.var_names).str.rpartition(":")[2].to_numpy()
    else:
        symbols = adata.var_names.to_numpy(dtype=str)
        ensembl = np.array([""] * len(symbols))
    adata.var["gene_symbol"] = symbols
    adata.var["ensembl"] = ensembl
    sym_counts = pd.Series(symbols).value_counts()
    print(f"Total raw genes: {len(symbols)}, unique symbols: {len(sym_counts)}, duplicated symbols: {(sym_counts > 1).sum()}")
    print("ERG in symbols:", "ERG" in sym_counts.index, "count:", sym_counts.get("ERG", 0))
    print("YAP1 in symbols:", "YAP1" in sym_counts.index, "count:", sym_counts.get("YAP1", 0))

    # Load dialout and apply exact Schnitzler singlet rule; verify 100% match with RDS obs_names
    # RDS obs_names format: "<gene_symbol>:<guide_w_max>:<cbc16>-<lane>"
    dial = pd.read_csv(DIALOUT_GZ, sep="\t")
    singlet_mask = (dial["max_umi_ct"] >= 4) & (dial["X2nd_place_umi_ct"] <= 0.25 * dial["max_umi_ct"])
    dial_s = dial.loc[singlet_mask].copy()
    dial_s["cbc16"] = dial_s["X10x_cbc"].str.split("-", n=1).str[0]
    dial_keys = set((dial_s["gene_symbol"] + "|" + dial_s["guide_w_max"] + "|" + dial_s["cbc16"]).tolist())

    obs_parts = pd.Series(adata.obs_names).str.split(":", n=2, expand=True)
    obs_parts.columns = ["gene_symbol", "guide_w_max", "cbc_lane"]
    obs_parts["cbc16"] = obs_parts["cbc_lane"].str.split("-", n=1).str[0]
    obs_parts["lane"] = obs_parts["cbc_lane"].str.split("-", n=1).str[1]
    rds_keys = obs_parts["gene_symbol"] + "|" + obs_parts["guide_w_max"] + "|" + obs_parts["cbc16"]
    in_dial_singlet = rds_keys.isin(dial_keys).to_numpy()
    print(f"Dialout total={len(dial)}, singlets={len(dial_s)}; RDS cells verified as Schnitzler singlets={in_dial_singlet.sum()}/{adata.n_obs}", flush=True)
    if in_dial_singlet.sum() != adata.n_obs:
        raise ValueError(f"Expected 100% RDS cells in dialout singlets, got {in_dial_singlet.sum()}/{adata.n_obs}")

    # Check holdout gene coverage
    bundle = build_or_load_bundle()
    holdout_union: Set[str] = set()
    for sid in HOLDOUT_ORDER:
        hsyms = set(bundle[sid]["symbols"].tolist())
        holdout_union |= hsyms
        matched = sum(s in sym_counts.index for s in hsyms)
        unique_matched = sum(sym_counts.get(s, 0) == 1 for s in hsyms)
        print(f"Holdout {sid}: {matched}/{len(hsyms)} in GSE210681 ({unique_matched} unique symbol)")
    print(f"Holdout union: {len(holdout_union)}, in GSE210681={sum(s in sym_counts.index for s in holdout_union)}, unique={sum(sym_counts.get(s, 0) == 1 for s in holdout_union)}")

    adata_s = adata
    adata_s.obs["gene_symbol"] = obs_parts["gene_symbol"].to_numpy()
    adata_s.obs["guide_w_max"] = obs_parts["guide_w_max"].to_numpy()
    adata_s.obs["lane"] = obs_parts["lane"].to_numpy()

    # Check total UMI / n_genes distribution per cell
    X_f = adata_s.X.astype(np.float32)
    totals = np.asarray(X_f.sum(axis=1)).ravel()
    ngenes = np.diff(X_f.indptr)
    print(f"Singlet cells QC: n={adata_s.n_obs}, UMI median={np.median(totals):.0f} (min={totals.min():.0f}, max={totals.max():.0f}), "
          f"n_genes median={np.median(ngenes):.0f} (min={ngenes.min()}, max={ngenes.max()})")

    # Check scale alignment against log2fcs.gz for YAP1 and 3 high-cell-count perturbations (TP53, EGFL7, PROX1)
    with gzip.open(LOG2FCS_GZ, "rt") as f:
        header = f.readline().rstrip("\r\n").split("\t")
    test_perts = ["YAP1", "TP53", "EGFL7", "PROX1"]
    cols = [1] + [header.index(p) for p in test_perts]
    lfc_df = pd.read_csv(LOG2FCS_GZ, sep="\t", header=None, skiprows=1, usecols=cols)
    lfc_df.columns = ["raw_gene", *test_perts]
    lfc_df["symbol"] = lfc_df["raw_gene"].str.rpartition(":")[0]
    lfc_df = lfc_df.drop_duplicates("symbol", keep=False).set_index("symbol")

    # Unique symbol genes in adata_s matching holdout_union
    uniq_mask = adata_s.var["gene_symbol"].map(sym_counts).eq(1).to_numpy()
    sym_to_idx = {s: i for i, s in enumerate(adata_s.var["gene_symbol"].to_numpy()) if uniq_mask[i]}
    common_syms = sorted(s for s in holdout_union if s in sym_to_idx and s in lfc_df.index)
    c_idx = np.array([sym_to_idx[s] for s in common_syms], dtype=np.int64)

    # Compare safe-targeting vs negative-control vs combined controls
    for ctrl_name, ctrl_set in [
        ("safe+neg", {"safe-targeting", "negative-control"}),
        ("safe_only", {"safe-targeting"}),
        ("neg_only", {"negative-control"}),
    ]:
        c_mask = adata_s.obs["gene_symbol"].isin(ctrl_set).to_numpy()
        # Normalize each cell to CP10K (using full 36,601 gene total!)
        inv_tot = (1e4 / totals).astype(np.float32)
        for pert in test_perts:
            p_mask = (adata_s.obs["gene_symbol"] == pert).to_numpy()
            # Pseudobulk CPM (sum counts / sum total)
            c_sum = np.asarray(X_f[c_mask].sum(axis=0)).ravel()
            p_sum = np.asarray(X_f[p_mask].sum(axis=0)).ravel()
            c_cpm = 1e6 * c_sum[c_idx] / c_sum.sum()
            p_cpm = 1e6 * p_sum[c_idx] / p_sum.sum()
            pb_log2_1p_cpm = np.log2(1.0 + p_cpm) - np.log2(1.0 + c_cpm)

            # Cell-mean log1p(CP10K) / ln(2)
            Xc_norm = sp.diags(inv_tot[c_mask]) @ X_f[c_mask]
            Xc_norm.data = np.log1p(Xc_norm.data)
            Xp_norm = sp.diags(inv_tot[p_mask]) @ X_f[p_mask]
            Xp_norm.data = np.log1p(Xp_norm.data)
            c_mean_ln1p = np.asarray(Xc_norm.mean(axis=0)).ravel()[c_idx]
            p_mean_ln1p = np.asarray(Xp_norm.mean(axis=0)).ravel()[c_idx]
            delta_log2_1p_10k = (p_mean_ln1p - c_mean_ln1p) / np.log(2.0)

            # Cell-mean CP10K -> log2(1 + 100 * mean_CP10K)
            Xc_lin = sp.diags(inv_tot[c_mask]) @ X_f[c_mask]
            Xp_lin = sp.diags(inv_tot[p_mask]) @ X_f[p_mask]
            c_cp10k = np.asarray(Xc_lin.mean(axis=0)).ravel()[c_idx]
            p_cp10k = np.asarray(Xp_lin.mean(axis=0)).ravel()[c_idx]
            lin_log2_1p_cpm = np.log2(1.0 + 100.0 * p_cp10k) - np.log2(1.0 + 100.0 * c_cp10k)

            # Also check expm1(mean_ln1p) -> log2(1 + 100*expm1)
            expm1_log2_1p_cpm = np.log2(1.0 + 100.0 * np.expm1(np.maximum(p_mean_ln1p, 0.0))) - np.log2(
                1.0 + 100.0 * np.expm1(np.maximum(c_mean_ln1p, 0.0))
            )

            ref = lfc_df.loc[common_syms, pert].to_numpy(dtype=np.float64)
            if ctrl_name == "safe+neg" or pert == "YAP1":
                print(
                    f"Scale check [{ctrl_name}] {pert} (n={p_mask.sum()}): ref_rms={np.sqrt(np.mean(ref**2)):.4f} | "
                    f"pb_log2_1p_cpm(r={np.corrcoef(ref, pb_log2_1p_cpm)[0,1]:.3f}, rms={np.sqrt(np.mean(pb_log2_1p_cpm**2)):.4f}) | "
                    f"lin_log2_1p_cpm(r={np.corrcoef(ref, lin_log2_1p_cpm)[0,1]:.3f}, rms={np.sqrt(np.mean(lin_log2_1p_cpm**2)):.4f}) | "
                    f"expm1_log2_1p_cpm(r={np.corrcoef(ref, expm1_log2_1p_cpm)[0,1]:.3f}, rms={np.sqrt(np.mean(expm1_log2_1p_cpm**2)):.4f}) | "
                    f"delta_log2_1p_10k(r={np.corrcoef(ref, delta_log2_1p_10k)[0,1]:.3f}, rms={np.sqrt(np.mean(delta_log2_1p_10k**2)):.4f})",
                    flush=True,
                )

    if inspect_only:
        return

    # Build Split A and Split B normalized AnnData for GEARS & scGPT
    # Step 1: Full-library normalize_total(1e4) + log1p BEFORE gene subsetting (honest library-size normalization!)
    print("Normalizing full 36,601-gene matrix: CP10K + log1p...", flush=True)
    X_norm = sp.diags((1e4 / totals).astype(np.float32)) @ X_f
    X_norm = X_norm.tocsr()
    X_norm.data = np.log1p(X_norm.data).astype(np.float32)

    # Control label mapping: both safe-targeting and negative-control -> "ctrl"
    ctrl_labels = {"safe-targeting", "negative-control"}
    raw_pert = adata_s.obs["gene_symbol"].astype(str).to_numpy()
    # Map exact single-gene perturbations (exclude Enhancer-*, *-TSS2, *-and-*, 9p21-add-*, etc.)
    # Specifically: keep ctrl_labels -> 'ctrl', and any perturbation symbol that is a unique gene in GSE210681
    # OR in GEARS essential_all_data_pert_genes.pkl (and is NOT an enhancer/combo/TSS2)
    import pickle
    gears_pert_genes = set(pickle.load(open(SRC_168 / "essential_all_data_pert_genes.pkl", "rb")).tolist())
    scgpt_vocab = json.load(open(SRC_168 / "scgpt-vocab.json"))

    # Keep only unique-symbol genes in adata.var
    # Gene universe = union of:
    #   (a) all unique-symbol genes in 5 frozen holdouts
    #   (b) ERG and YAP1
    #   (c) all unique-symbol genes that are perturbed in GSE210681 (so scGPT pert_flags covers every training pert!)
    raw_pert_set = set(raw_pert.tolist()) - ctrl_labels
    valid_single_perts = {
        g for g in raw_pert_set
        if not g.startswith("Enhancer") and "-TSS" not in g and "-and-" not in g and not g.startswith("9p21-")
    }
    keep_gene_syms = (holdout_union | {"ERG", "YAP1"} | valid_single_perts) & {
        s for s, c in sym_counts.items() if c == 1
    }
    gene_mask = adata_s.var["gene_symbol"].isin(keep_gene_syms).to_numpy()
    kept_syms = adata_s.var.loc[gene_mask, "gene_symbol"].to_numpy(dtype=str)
    kept_raw = adata_s.var_names[gene_mask].to_numpy(dtype=str)
    kept_set = set(kept_syms.tolist())

    assert "ERG" in kept_set, "ERG missing from gene universe!"
    assert "YAP1" in kept_set, "YAP1 missing from gene universe!"
    assert "ERG" not in raw_pert_set, "ERG unexpectedly present in GSE210681 perturbations!"

    # Filter cells: ctrl OR perturbation gene in (valid_single_perts & (gears_pert_genes | (kept_set & set(scgpt_vocab))))
    # To train GEARS and scGPT on the EXACT SAME cells? Wait:
    # GEARS official PertData filters perturbations to pert_names (essential_all_data_pert_genes.pkl, 9976 genes).
    # scGPT requires each perturbed gene to be in adata.var (and ideally in scgpt_vocab).
    # Let's check overlap between valid_single_perts in gears_pert_genes vs kept_set & scgpt_vocab!
    perts_both = sorted(g for g in valid_single_perts if g in gears_pert_genes and g in kept_set and g in scgpt_vocab)
    perts_gears_only = sorted(g for g in valid_single_perts if g in gears_pert_genes and g not in perts_both)
    perts_scgpt_only = sorted(g for g in valid_single_perts if g in kept_set and g in scgpt_vocab and g not in gears_pert_genes)
    print(f"Valid single-gene perts: total={len(valid_single_perts)}, in_both={len(perts_both)}, "
          f"gears_only={len(perts_gears_only)}, scgpt_only={len(perts_scgpt_only)}", flush=True)

    # Save full QC-filtered dataset with exact condition strings ("ctrl" or "<GENE>+ctrl")
    # Include all valid single-gene perturbations present in EITHER GEARS pert_genes OR scGPT (kept_set & scgpt_vocab),
    # and mark per-cell flags `in_gears_go` and `in_scgpt_gene` so each model uses its full eligible training set
    # (and we also record the exact cell/perturbation counts!).
    # Wait: the prompt states "Save the processed AnnData (.h5ad) to .../data/ so both models read identical cells."
    # Let's check how many cells are in `perts_both` vs `perts_gears_only` vs `perts_scgpt_only`!
    c_both = adata_s.obs["gene_symbol"].isin(perts_both).sum()
    c_ctrl = adata_s.obs["gene_symbol"].isin(ctrl_labels).sum()
    c_g_all = adata_s.obs["gene_symbol"].isin(valid_single_perts & gears_pert_genes).sum()
    c_s_all = adata_s.obs["gene_symbol"].isin(valid_single_perts & kept_set & set(scgpt_vocab)).sum()
    print(f"Cell counts: ctrl={c_ctrl}, in_both={c_both} ({len(perts_both)} perts), "
          f"gears_all={c_g_all}, scgpt_all={c_s_all}", flush=True)

    # Require >= 10 cells per perturbation (standard Perturb-seq QC so DE/eval isn't degenerate)
    pert_counts = adata_s.obs["gene_symbol"].value_counts()
    eligible_perts = sorted(g for g in perts_both if pert_counts[g] >= 10)
    print(f"Eligible shared perturbations (>=10 cells, in GEARS GO & GSE210681 genes & scGPT vocab): {len(eligible_perts)} "
          f"(YAP1 included: {'YAP1' in eligible_perts}, YAP1 cells={pert_counts.get('YAP1', 0)})", flush=True)

    cell_mask_a = adata_s.obs["gene_symbol"].isin(ctrl_labels | set(eligible_perts)).to_numpy()
    cond_a = np.where(adata_s.obs["gene_symbol"].isin(ctrl_labels).to_numpy(), "ctrl", adata_s.obs["gene_symbol"].astype(str) + "+ctrl")

    X_sub = X_norm[cell_mask_a][:, gene_mask].tocsr()
    obs_a = pd.DataFrame(
        {
            "condition": pd.Categorical(cond_a[cell_mask_a]),
            "pert_gene": adata_s.obs["gene_symbol"].to_numpy()[cell_mask_a],
            "cell_type": pd.Categorical(["teloHAEC"] * int(cell_mask_a.sum())),
            "total_umi": totals[cell_mask_a],
            "n_genes_detected": ngenes[cell_mask_a],
        },
        index=adata_s.obs_names[cell_mask_a],
    )
    obs_a["condition_name"] = "teloHAEC_" + obs_a["condition"].astype(str) + "_1+1"
    var_df = pd.DataFrame(
        {
            "gene_name": kept_syms,
            "raw_gene": kept_raw,
            "in_holdouts": [s in holdout_union for s in kept_syms],
            "in_scgpt_vocab": [s in scgpt_vocab for s in kept_syms],
        },
        index=pd.Index(kept_syms, name="gene_name"),
    )

    adata_a = ad.AnnData(X=X_sub, obs=obs_a, var=var_df)
    # Split B: strictly exclude ALL YAP1-perturbed cells
    mask_b = (adata_a.obs["pert_gene"] != "YAP1").to_numpy()
    adata_b = adata_a[mask_b].copy()

    # Anti-leakage assertions!
    assert (adata_a.obs["pert_gene"] == "ERG").sum() == 0, "LEAKAGE: ERG in Split A!"
    assert (adata_b.obs["pert_gene"] == "ERG").sum() == 0, "LEAKAGE: ERG in Split B!"
    assert (adata_b.obs["pert_gene"] == "YAP1").sum() == 0, "LEAKAGE: YAP1 in Split B!"
    assert (adata_a.obs["pert_gene"] == "YAP1").sum() > 0, "Expected YAP1 in Split A"

    path_a = NAS_DATA / "gse210681_split_A_erg.h5ad"
    path_b = NAS_DATA / "gse210681_split_B_yap1_excluded.h5ad"
    adata_a.write_h5ad(path_a)
    adata_b.write_h5ad(path_b)

    # Also save control cell raw mean CP10K & log1p(CP10K) stats for exact scale alignment!
    ctrl_idx = (adata_a.obs["condition"] == "ctrl").to_numpy()
    ctrl_mean_ln1p = np.asarray(adata_a.X[ctrl_idx].mean(axis=0)).ravel().astype(np.float64)
    # Compute exact mean CP10K from raw counts on the same control cells
    raw_ctrl_cells = adata_s[adata_s.obs["gene_symbol"].isin(ctrl_labels)]
    raw_ctrl_f = raw_ctrl_cells.X.astype(np.float32)
    raw_ctrl_tot = np.asarray(raw_ctrl_f.sum(axis=1)).ravel()
    raw_ctrl_cp10k = sp.diags((1e4 / raw_ctrl_tot).astype(np.float32)) @ raw_ctrl_f
    ctrl_mean_cp10k = np.asarray(raw_ctrl_cp10k.mean(axis=0)).ravel()[gene_mask].astype(np.float64)
    # Also pseudobulk CPM of ctrl
    ctrl_pb_sum = np.asarray(raw_ctrl_f.sum(axis=0)).ravel()
    ctrl_pb_cpm = (1e6 * ctrl_pb_sum[gene_mask] / ctrl_pb_sum.sum()).astype(np.float64)

    np.savez_compressed(
        NAS_DATA / "gse210681_ctrl_stats.npz",
        gene_names=kept_syms,
        ctrl_mean_ln1p=ctrl_mean_ln1p,
        ctrl_mean_cp10k=ctrl_mean_cp10k,
        ctrl_pb_cpm=ctrl_pb_cpm,
    )

    summary = {
        "raw_shape": [int(adata.n_obs), int(adata.n_vars)],
        "dialout_singlets_in_matrix": int(adata_s.n_obs),
        "ctrl_cells": int(ctrl_idx.sum()),
        "ctrl_breakdown": {k: int((adata_s.obs["gene_symbol"] == k).sum()) for k in sorted(ctrl_labels)},
        "n_genes_universe": int(len(kept_syms)),
        "holdout_union_total": int(len(holdout_union)),
        "holdout_union_in_universe": int(sum(s in kept_set for s in holdout_union)),
        "split_A": {
            "path": str(path_a),
            "n_cells": int(adata_a.n_obs),
            "n_conditions": int(adata_a.obs["condition"].nunique()),
            "n_perts": int(adata_a.obs["condition"].nunique() - 1),
            "erg_cells": int((adata_a.obs["pert_gene"] == "ERG").sum()),
            "yap1_cells": int((adata_a.obs["pert_gene"] == "YAP1").sum()),
        },
        "split_B": {
            "path": str(path_b),
            "n_cells": int(adata_b.n_obs),
            "n_conditions": int(adata_b.obs["condition"].nunique()),
            "n_perts": int(adata_b.obs["condition"].nunique() - 1),
            "erg_cells": int((adata_b.obs["pert_gene"] == "ERG").sum()),
            "yap1_cells": int((adata_b.obs["pert_gene"] == "YAP1").sum()),
        },
        "target_in_var": {"ERG": "ERG" in kept_set, "YAP1": "YAP1" in kept_set},
    }
    (NAS_DATA / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-raw", action="store_true")
    ap.add_argument("--inspect-only", action="store_true")
    ap.add_argument("--build-splits", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.extract_raw or (not args.inspect_only and not args.build_splits):
        extract_raw_rds(force=args.force)
    if args.inspect_only:
        inspect_and_build_splits(inspect_only=True)
    elif args.build_splits or not args.extract_raw:
        inspect_and_build_splits(inspect_only=False)


if __name__ == "__main__":
    main()
