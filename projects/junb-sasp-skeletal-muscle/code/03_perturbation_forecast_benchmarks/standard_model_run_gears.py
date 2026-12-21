#!/usr/bin/env python3
"""Official GEARS (cell-gears 0.1.2) training & inference on GSE210681 Split A (ERG) and Split B (YAP1).

Uses unmodified GEARS_Model and GeneSimNetwork from installed cell-gears 0.1.2,
pre-staged Harvard Dataverse GO graph (go_essential_all.csv + essential_all_data_pert_genes.pkl),
train-only Pearson co-expression graph, and vectorized exact-equivalent loss_fct
(verified at runtime against gears.utils.loss_fct to < 1e-5 on batch 0).

Strict anti-leakage:
  - Split A (ERG holdouts 157/164/166/167): 0 ERG cells; 90/10 internal perturbation train/val split.
  - Split B (YAP1 holdout 158): 0 YAP1 cells and 0 ERG cells; 90/10 internal perturbation train/val split.
  - Co-expression graph and early-stopping selection use ONLY internal GSE210681 train/val splits.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import pearsonr
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from gears.model import GEARS_Model
from gears.utils import GeneSimNetwork, loss_fct

SRC_168 = Path("<DATA_ROOT>/runs/iteration_168/sources")
NAS_RUN = Path("<DATA_ROOT>/runs/iteration_203")
NAS_DATA = NAS_RUN / "data"
OUT_DIR = NAS_RUN / "gears"

SPLIT_CONFIG = {
    "split_A": {
        "h5ad": NAS_DATA / "gse210681_split_A_erg.h5ad",
        "target": "ERG",
        "forbidden_perts": ["ERG"],
    },
    "split_B": {
        "h5ad": NAS_DATA / "gse210681_split_B_yap1_excluded.h5ad",
        "target": "YAP1",
        "forbidden_perts": ["ERG", "YAP1"],
    },
}


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fast_loss_fct(
    pred: torch.Tensor,
    y: torch.Tensor,
    perts,
    ctrl: torch.Tensor,
    mask_table: Dict[str, torch.Tensor],
    direction_lambda: float = 0.1,
) -> torch.Tensor:
    """Exact vectorized equivalent of gears.utils.loss_fct (verified <1e-5 at runtime)."""
    perts_list = list(perts)
    counts: Dict[str, int] = {}
    for p in perts_list:
        counts[p] = counts.get(p, 0) + 1
    n_unique = float(len(counts))
    row_scales = torch.tensor(
        [1.0 / (counts[p] * n_unique) for p in perts_list],
        dtype=pred.dtype,
        device=pred.device,
    ).unsqueeze(1)
    row_masks = torch.stack([mask_table[p] for p in perts_list], dim=0)
    w = row_masks * row_scales
    diff = pred - y
    term_autofocus = (diff * diff) * (diff * diff)
    term_dir = direction_lambda * (torch.sign(y - ctrl) - torch.sign(pred - ctrl)) ** 2
    return torch.sum(w * (term_autofocus + term_dir))


def load_go_graph(k: int = 20) -> Tuple[np.ndarray, Dict[str, int], torch.Tensor, torch.Tensor]:
    """Load official GEARS GO perturbation graph from pre-staged NAS files (cached top-k)."""
    pert_genes = pickle.load(open(SRC_168 / "essential_all_data_pert_genes.pkl", "rb"))
    gene2go = pickle.load(open(SRC_168 / "gene2go_all.pkl", "rb"))
    pert_names = np.unique([g for g in pert_genes if g in gene2go])
    node_map_pert = {x: i for i, x in enumerate(pert_names)}

    cache_pt = NAS_DATA / f"gears_go_top{k}_graph.pt"
    if cache_pt.exists():
        saved = torch.load(cache_pt, map_location="cpu", weights_only=False)
        return pert_names, node_map_pert, saved["edge_index"], saved["edge_weight"]

    t0 = time.time()
    go_csv = NAS_DATA / "go_essential_all" / "go_essential_all.csv"
    print(f"[GEARS] Filtering {go_csv} to top {k+1} edges per target...", flush=True)
    df = pd.read_csv(go_csv)
    df_top = (
        df.sort_values(["target", "importance"], ascending=[True, False])
        .groupby("target", sort=False)
        .head(k + 1)
        .reset_index(drop=True)
    )
    valid = df_top["source"].isin(node_map_pert) & df_top["target"].isin(node_map_pert)
    df_top = df_top.loc[valid].reset_index(drop=True)
    sim = GeneSimNetwork(df_top, pert_names.tolist(), node_map=node_map_pert)
    torch.save({"edge_index": sim.edge_index, "edge_weight": sim.edge_weight}, cache_pt)
    print(f"[GEARS] Built & cached GO graph: nodes={len(pert_names)}, edges={sim.edge_index.shape[1]} in {time.time()-t0:.1f}s", flush=True)
    return pert_names, node_map_pert, sim.edge_index, sim.edge_weight


def build_coexpression_graph(
    X_train: sp.csr_matrix,
    device: torch.device,
    cache_path: Path,
    threshold: float = 0.4,
    k: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact GEARS co-expression network (|Pearson r| > threshold, top k+1 per gene) on train cells only."""
    if cache_path.exists():
        saved = torch.load(cache_path, map_location="cpu", weights_only=False)
        return saved["edge_index"], saved["edge_weight"]

    t0 = time.time()
    n_cells, n_genes = X_train.shape
    mean = np.asarray(X_train.mean(axis=0)).ravel().astype(np.float64)
    XtX = torch.zeros((n_genes, n_genes), dtype=torch.float32, device=device)
    bs = 8192
    for start in range(0, n_cells, bs):
        blk = torch.from_numpy(X_train[start : start + bs].toarray().astype(np.float32)).to(device)
        XtX.addmm_(blk.T, blk)
    mean_t = torch.from_numpy(mean.astype(np.float32)).to(device)
    cov = XtX / float(n_cells) - torch.outer(mean_t, mean_t)
    var = torch.diag(cov).clamp(min=0.0)
    std = torch.sqrt(var)
    denom = torch.outer(std, std)
    corr = torch.where(denom > 0, cov / denom, torch.zeros_like(cov))
    corr = corr.clamp(-1.0, 1.0).abs()
    vals, idxs = torch.topk(corr, k=k + 1, dim=1)
    vals_np = vals.cpu().numpy()
    idxs_np = idxs.cpu().numpy()
    del XtX, cov, corr
    torch.cuda.empty_cache()

    src_list, dst_list, w_list = [], [], []
    for i in range(n_genes):
        for j in range(k + 1):
            w = float(vals_np[i, j])
            if w > threshold:
                src_list.append(int(idxs_np[i, j]))
                dst_list.append(i)
                w_list.append(w)
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weight = torch.tensor(w_list, dtype=torch.float32)
    torch.save({"edge_index": edge_index, "edge_weight": edge_weight}, cache_path)
    print(f"[GEARS] Built co-expression graph (train cells={n_cells}): edges={edge_index.shape[1]} in {time.time()-t0:.1f}s", flush=True)
    return edge_index, edge_weight


def make_internal_split(conditions: np.ndarray, seed: int, val_frac: float = 0.1) -> Tuple[List[str], List[str]]:
    unique_perts = sorted(c for c in np.unique(conditions).tolist() if c != "ctrl")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_perts))
    n_val = max(1, int(round(len(unique_perts) * val_frac)))
    val_perts = sorted(unique_perts[i] for i in perm[:n_val])
    train_perts = sorted(unique_perts[i] for i in perm[n_val:]) + ["ctrl"]
    return train_perts, val_perts


def sample_balanced_epoch_indices(
    cond_to_rows: Dict[str, np.ndarray],
    allowed_conds: List[str],
    cells_per_pert: int,
    rng: np.random.Generator,
) -> np.ndarray:
    chosen = []
    for c in sorted(allowed_conds):
        arr = cond_to_rows[c]
        if cells_per_pert <= 0:
            chosen.append(arr)
        elif c == "ctrl":
            k = min(len(arr), max(cells_per_pert * 4, 512))
            chosen.append(rng.choice(arr, size=k, replace=False))
        else:
            k = min(len(arr), cells_per_pert)
            chosen.append(rng.choice(arr, size=k, replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


def compute_pert_filters_and_de(
    X_csr: sp.csr_matrix,
    cond_to_rows: Dict[str, np.ndarray],
    ctrl_mean: np.ndarray,
    top_k_de: int = 20,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    dict_filter: Dict[str, np.ndarray] = {}
    top_de: Dict[str, np.ndarray] = {}
    n_genes = X_csr.shape[1]
    all_idx = np.arange(n_genes, dtype=np.int64)
    for c, rows in cond_to_rows.items():
        if c == "ctrl":
            dict_filter[c] = all_idx
            top_de[c] = np.arange(top_k_de, dtype=np.int64)
            continue
        p_mean = np.asarray(X_csr[rows].mean(axis=0)).ravel()
        nz = np.flatnonzero(p_mean > 0)
        if len(nz) == 0:
            nz = all_idx
        dict_filter[c] = nz
        diff = np.abs(p_mean - ctrl_mean)
        if len(nz) >= top_k_de:
            order = np.argsort(diff[nz])[-top_k_de:][::-1]
            top_de[c] = nz[order]
        else:
            top_de[c] = np.argsort(diff)[-top_k_de:][::-1]
    return dict_filter, top_de


class LazyPertDataset(Dataset):
    def __init__(
        self,
        X_csr: sp.csr_matrix,
        cell_indices: np.ndarray,
        conditions: np.ndarray,
        ctrl_indices: np.ndarray,
        node_map_pert: Dict[str, int],
        top_de: Dict[str, np.ndarray],
        seed: int = 42,
    ):
        self.X_csr = X_csr
        self.cell_indices = cell_indices
        self.conditions = conditions
        self.ctrl_indices = ctrl_indices
        self.node_map_pert = node_map_pert
        self.top_de = top_de
        rng = np.random.default_rng(seed)
        self.paired_ctrl = ctrl_indices[rng.integers(0, len(ctrl_indices), size=len(cell_indices))]

    def __len__(self) -> int:
        return len(self.cell_indices)

    def __getitem__(self, i: int) -> Data:
        ci = int(self.cell_indices[i])
        cond = str(self.conditions[ci])
        y = self.X_csr[ci].toarray().ravel().astype(np.float32)
        if cond == "ctrl":
            x = y
            pert_idx = [-1]
        else:
            x = self.X_csr[int(self.paired_ctrl[i])].toarray().ravel().astype(np.float32)
            gene = cond.split("+")[0]
            pert_idx = [self.node_map_pert[gene]]
        return Data(
            x=torch.from_numpy(x).unsqueeze(1),
            y=torch.from_numpy(y).unsqueeze(0),
            pert_idx=pert_idx,
            pert=cond,
            de_idx=self.top_de[cond].tolist(),
        )


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_loader: DataLoader,
    ctrl_mean: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    sum_pred: Dict[str, np.ndarray] = {}
    sum_true: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}
    de_map: Dict[str, List[int]] = {}
    for batch in val_loader:
        batch = batch.to(device)
        pred = model(batch).detach().cpu().numpy()
        truth = batch.y.detach().cpu().numpy()
        perts = batch.pert
        de_idxs = batch.de_idx
        for i, p in enumerate(perts):
            if p not in sum_pred:
                sum_pred[p] = pred[i].astype(np.float64).copy()
                sum_true[p] = truth[i].astype(np.float64).copy()
                counts[p] = 1
                de_map[p] = de_idxs[i]
            else:
                sum_pred[p] += pred[i]
                sum_true[p] += truth[i]
                counts[p] += 1

    mse_all_list, mse_de_list, pdelta_list = [], [], []
    for p in sorted(sum_pred):
        if p == "ctrl":
            continue
        pm = sum_pred[p] / counts[p]
        tm = sum_true[p] / counts[p]
        mse_all_list.append(float(np.mean((pm - tm) ** 2)))
        de = de_map[p]
        mse_de_list.append(float(np.mean((pm[de] - tm[de]) ** 2)))
        pd_vec = pm - ctrl_mean
        td_vec = tm - ctrl_mean
        if np.ptp(pd_vec) > 0 and np.ptp(td_vec) > 0:
            pdelta_list.append(float(pearsonr(pd_vec, td_vec)[0]))
    return {
        "val_mse_all": float(np.mean(mse_all_list)),
        "val_mse_de": float(np.mean(mse_de_list)),
        "val_pearson_delta": float(np.mean(pdelta_list)) if pdelta_list else 0.0,
        "n_val_perts": len(mse_all_list),
    }


@torch.no_grad()
def predict_target(
    model: nn.Module,
    X_ctrl: sp.csr_matrix,
    target_gene: str,
    node_map_pert: Dict[str, int],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    pert_idx = [node_map_pert[target_gene]]
    n_ctrl, n_genes = X_ctrl.shape
    pred_sum = np.zeros(n_genes, dtype=np.float64)
    ctrl_sum = np.zeros(n_genes, dtype=np.float64)
    for start in range(0, n_ctrl, batch_size):
        end = min(start + batch_size, n_ctrl)
        X_blk = X_ctrl[start:end].toarray().astype(np.float32)
        ctrl_sum += X_blk.sum(axis=0, dtype=np.float64)
        graphs = [
            Data(x=torch.from_numpy(X_blk[i]).unsqueeze(1), pert_idx=pert_idx, pert=[target_gene])
            for i in range(end - start)
        ]
        loader = DataLoader(graphs, batch_size=len(graphs), shuffle=False)
        batch = next(iter(loader)).to(device)
        out = model(batch).detach().cpu().numpy().astype(np.float64)
        pred_sum += out.sum(axis=0)
    return pred_sum / n_ctrl, ctrl_sum / n_ctrl


def load_split_bundle(split_name: str, node_map_pert: Dict[str, int]) -> Dict:
    cfg_split = SPLIT_CONFIG[split_name]
    print(f"[GEARS] Loading {cfg_split['h5ad']} once for {split_name}...", flush=True)
    adata = sc.read_h5ad(cfg_split["h5ad"])
    pert_genes_obs = adata.obs["pert_gene"].astype(str).to_numpy()
    for forb in cfg_split["forbidden_perts"]:
        n_forb = int((pert_genes_obs == forb).sum())
        if n_forb != 0:
            raise RuntimeError(f"ANTI-LEAKAGE VIOLATION: found {n_forb} {forb} cells in {split_name}!")

    gene_names = adata.var["gene_name"].astype(str).tolist()
    node_map = {g: i for i, g in enumerate(gene_names)}
    X_csr = adata.X.tocsr().astype(np.float32)
    conditions = adata.obs["condition"].astype(str).to_numpy()

    in_go_mask = np.array([(c == "ctrl") or (c.split("+")[0] in node_map_pert) for c in conditions], dtype=bool)
    n_dropped = int((~in_go_mask).sum())
    if n_dropped > 0:
        dropped_perts = sorted(set(conditions[~in_go_mask].tolist()))
        print(f"[GEARS] filter_pert_in_go dropped {n_dropped} cells across {len(dropped_perts)} perts absent from gene2go_all.pkl", flush=True)
        X_csr = X_csr[in_go_mask]
        conditions = conditions[in_go_mask]
        pert_genes_obs = pert_genes_obs[in_go_mask]

    ctrl_idx = np.flatnonzero(conditions == "ctrl")
    ctrl_mean = np.asarray(X_csr[ctrl_idx].mean(axis=0)).ravel().astype(np.float64)
    cond_to_rows_list: Dict[str, List[int]] = {}
    for i, c in enumerate(conditions):
        cond_to_rows_list.setdefault(c, []).append(i)
    cond_to_rows = {c: np.array(rows, dtype=np.int64) for c, rows in cond_to_rows_list.items()}
    dict_filter, top_de = compute_pert_filters_and_de(X_csr, cond_to_rows, ctrl_mean, top_k_de=20)
    return {
        "cfg": cfg_split,
        "gene_names": gene_names,
        "node_map": node_map,
        "X_csr": X_csr,
        "conditions": conditions,
        "pert_genes_obs": pert_genes_obs,
        "ctrl_idx": ctrl_idx,
        "ctrl_mean": ctrl_mean,
        "cond_to_rows": cond_to_rows,
        "dict_filter": dict_filter,
        "top_de": top_de,
    }


def run_seed(
    split_name: str,
    bundle: Dict,
    go_bundle: Tuple[np.ndarray, Dict[str, int], torch.Tensor, torch.Tensor],
    seed: int,
    epochs: int,
    batch_size: int,
    cells_per_pert: int,
    device: torch.device,
    pilot: bool = False,
    overwrite: bool = False,
) -> Dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{split_name}_seed{seed}" + ("_pilot" if pilot else "")
    out_json = OUT_DIR / f"{tag}.json"
    out_npz = OUT_DIR / f"{tag}.npz"
    if not pilot and not overwrite and out_json.exists() and out_npz.exists():
        print(f"[GEARS] Found completed {tag}, skipping.", flush=True)
        return json.loads(out_json.read_text())

    pert_names, node_map_pert, G_go, G_go_weight = go_bundle
    cfg_split = bundle["cfg"]
    target_gene = cfg_split["target"]
    if target_gene not in node_map_pert:
        raise RuntimeError(f"Target {target_gene} not in GEARS GO perturbation graph!")

    t_run = time.time()
    set_all_seeds(seed)
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    gene_names = bundle["gene_names"]
    node_map = bundle["node_map"]
    X_csr = bundle["X_csr"]
    conditions = bundle["conditions"]
    ctrl_idx = bundle["ctrl_idx"]
    ctrl_mean = bundle["ctrl_mean"]
    cond_to_rows = bundle["cond_to_rows"]
    dict_filter = bundle["dict_filter"]
    top_de = bundle["top_de"]
    n_genes = len(gene_names)

    ctrl_tensor = torch.from_numpy(ctrl_mean.astype(np.float32)).to(device)
    mask_table: Dict[str, torch.Tensor] = {}
    for c, nz in dict_filter.items():
        m = torch.zeros(n_genes, dtype=torch.float32, device=device)
        m[torch.from_numpy(nz).to(device)] = 1.0 / float(len(nz))
        mask_table[c] = m

    train_conds, val_conds = make_internal_split(conditions, seed=seed, val_frac=0.1)
    train_all_idx = np.concatenate([cond_to_rows[c] for c in train_conds])
    val_idx = np.concatenate([cond_to_rows[c] for c in val_conds])

    coexp_cache = NAS_DATA / f"gears_coexp_{split_name}_seed{seed}.pt"
    G_coexpress, G_coexpress_weight = build_coexpression_graph(
        X_csr[train_all_idx], device, coexp_cache, threshold=0.4, k=20
    )

    val_ds = LazyPertDataset(X_csr, val_idx, conditions, ctrl_idx, node_map_pert, top_de, seed=seed + 1000)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model_args = {
        "hidden_size": 64,
        "num_go_gnn_layers": 1,
        "num_gene_gnn_layers": 1,
        "decoder_hidden_size": 16,
        "num_similar_genes_go_graph": 20,
        "num_similar_genes_co_express_graph": 20,
        "coexpress_threshold": 0.4,
        "uncertainty": False,
        "uncertainty_reg": 1.0,
        "direction_lambda": 0.1,
        "G_go": G_go,
        "G_go_weight": G_go_weight,
        "G_coexpress": G_coexpress,
        "G_coexpress_weight": G_coexpress_weight,
        "device": device,
        "num_genes": n_genes,
        "num_perts": len(pert_names),
        "no_perturb": False,
    }
    set_all_seeds(seed)
    model = GEARS_Model(model_args).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.5)

    best_val_mse_de = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []
    verified_loss_equiv = False
    ep_rng = np.random.default_rng(seed)

    print(
        f"[GEARS] Training {tag}: total_train_cells={len(train_all_idx)} ({len(train_conds)-1} perts+ctrl), "
        f"val_cells={len(val_idx)} ({len(val_conds)} perts), cells_per_pert={cells_per_pert}, B={batch_size}, epochs={epochs}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        epoch_idx = sample_balanced_epoch_indices(cond_to_rows, train_conds, cells_per_pert, ep_rng)
        train_ds = LazyPertDataset(X_csr, epoch_idx, conditions, ctrl_idx, node_map_pert, top_de, seed=seed * 100 + epoch)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)

        model.train()
        loss_sum = 0.0
        n_steps = 0
        for step, batch in enumerate(train_loader):
            batch = batch.to(device)
            optimizer.zero_grad()
            pred = model(batch)
            loss = fast_loss_fct(pred, batch.y, batch.pert, ctrl_tensor, mask_table, direction_lambda=0.1)
            if not verified_loss_equiv:
                with torch.no_grad():
                    ref_loss = loss_fct(
                        pred.detach(), batch.y, batch.pert, ctrl=ctrl_tensor, dict_filter=dict_filter, direction_lambda=0.1
                    )
                    diff_l = abs(float(loss.item()) - float(ref_loss.item()))
                    if diff_l >= 1e-5:
                        raise RuntimeError(f"fast_loss_fct mismatch vs gears.utils.loss_fct: {diff_l:.3e}")
                verified_loss_equiv = True
            if not torch.isfinite(loss):
                raise RuntimeError(f"[GEARS] Non-finite loss at epoch {epoch} step {step}: {loss.item()}")
            loss.backward()
            nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
            optimizer.step()
            loss_sum += float(loss.item())
            n_steps += 1
        scheduler.step()

        val_metrics = evaluate_val(model, val_loader, ctrl_mean, device)
        ep_sec = time.time() - t_ep
        mean_loss = loss_sum / max(1, n_steps)
        row = {
            "epoch": epoch,
            "n_steps": n_steps,
            "train_loss": mean_loss,
            "lr": float(scheduler.get_last_lr()[0]),
            "epoch_sec": ep_sec,
            **val_metrics,
        }
        history.append(row)
        print(
            f"[GEARS {tag}] ep {epoch:2d}/{epochs} ({n_steps} steps) | loss={mean_loss:.5f} | "
            f"val_mse_all={val_metrics['val_mse_all']:.6f} | val_mse_de={val_metrics['val_mse_de']:.5f} | "
            f"val_r_delta={val_metrics['val_pearson_delta']:.4f} | {ep_sec:.1f}s",
            flush=True,
        )
        if val_metrics["val_mse_de"] < best_val_mse_de:
            best_val_mse_de = val_metrics["val_mse_de"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    pred_mean_ln1p, ctrl_check_ln1p = predict_target(
        model, X_csr[ctrl_idx], target_gene, node_map_pert, device, batch_size=batch_size
    )
    if not (np.isfinite(pred_mean_ln1p).all() and np.isfinite(ctrl_check_ln1p).all()):
        raise RuntimeError(f"[GEARS {tag}] Non-finite prediction values!")

    delta_log2_1p_10k = (pred_mean_ln1p - ctrl_check_ln1p) / math.log(2.0)
    delta_log2_1p_cpm = np.log2(1.0 + 100.0 * np.expm1(np.maximum(pred_mean_ln1p, 0.0))) - np.log2(
        1.0 + 100.0 * np.expm1(np.maximum(ctrl_check_ln1p, 0.0))
    )

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / 1e9)
    total_sec = float(time.time() - t_run)

    np.savez_compressed(
        out_npz,
        gene_names=np.array(gene_names, dtype=str),
        pred_mean_ln1p=pred_mean_ln1p,
        ctrl_mean_ln1p=ctrl_check_ln1p,
        delta_log2_1p_10k=delta_log2_1p_10k,
        delta_log2_1p_cpm=delta_log2_1p_cpm,
    )
    if not pilot:
        torch.save(best_state, OUT_DIR / f"{tag}_best.pt")

    rec = {
        "model": "GEARS",
        "package_version": "cell-gears 0.1.2",
        "split": split_name,
        "target": target_gene,
        "seed": seed,
        "pilot": pilot,
        "device": torch.cuda.get_device_name(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "cells_per_pert_per_epoch": cells_per_pert,
        "best_epoch": best_epoch,
        "best_val_mse_de": best_val_mse_de,
        "loss_equiv_verified": verified_loss_equiv,
        "n_genes": n_genes,
        "n_perts_go": len(pert_names),
        "n_train_cells_total": int(len(train_all_idx)),
        "n_train_perts": len(train_conds) - 1,
        "n_val_cells": int(len(val_idx)),
        "n_val_perts": len(val_conds),
        "n_ctrl_cells": int(len(ctrl_idx)),
        "anti_leakage_verified": {f: int((bundle["pert_genes_obs"] == f).sum()) for f in cfg_split["forbidden_perts"]},
        "pred_stats": {
            "delta_log2_1p_10k_rms": float(np.sqrt(np.mean(delta_log2_1p_10k ** 2))),
            "delta_log2_1p_10k_max_abs": float(np.max(np.abs(delta_log2_1p_10k))),
            "delta_log2_1p_cpm_rms": float(np.sqrt(np.mean(delta_log2_1p_cpm ** 2))),
            "delta_log2_1p_cpm_max_abs": float(np.max(np.abs(delta_log2_1p_cpm))),
            "target_self_delta_log2_1p_10k": float(delta_log2_1p_10k[node_map[target_gene]]),
        },
        "peak_vram_gb": peak_vram_gb,
        "total_sec": total_sec,
        "history": history,
        "pred_npz": str(out_npz),
    }
    out_json.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"[GEARS {tag}] DONE in {total_sec:.1f}s | peak_vram={peak_vram_gb:.2f} GB | "
        f"best_ep={best_epoch} | rms(log2_1p_10k)={rec['pred_stats']['delta_log2_1p_10k_rms']:.4f} | "
        f"self_delta={rec['pred_stats']['target_self_delta_log2_1p_10k']:+.4f}",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["split_A", "split_B"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--cells-per-pert", type=int, default=25)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    go_bundle = load_go_graph(k=20)
    for split in args.splits:
        bundle = load_split_bundle(split, go_bundle[1])
        for seed in args.seeds:
            run_seed(
                split_name=split,
                bundle=bundle,
                go_bundle=go_bundle,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                cells_per_pert=args.cells_per_pert,
                device=device,
                pilot=args.pilot,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
