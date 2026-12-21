#!/usr/bin/env python3
"""Official scGPT whole-human perturbation fine-tuning & inference on GSE210681 Split A (ERG) and Split B (YAP1).

Uses the pinned official scGPT TransformerGenerator (scGPT-cebd6fae655b9c585a4807daa3ac31bb764f06b4),
official whole-human checkpoint (scgpt-weights.pt, scgpt-vocab.json, scgpt-args.json), and
follows scgpt-tutorial.txt (Tutorial_Perturbation.ipynb):
  - Pretrained encoder + value_encoder + 12-layer transformer_encoder loaded via load_pretrained
    (mapping Wqkv -> in_proj_weight/bias for PyTorch native SDPA FlashAttention on Blackwell).
  - Fine-tuned with Adam(lr=2e-4 for B=128 linear scaling vs tutorial B=64/1e-4), StepLR(1, 0.9),
    clip_grad_norm_(1.0), bf16 autocast, masked_mse_loss, max_seq_len=1200 (exact checkpoint config
    in scgpt-args.json), always including active batch perturbed genes so every cell sees pert_flag=1.
  - Full-transcriptome evaluation and inference over all 13,605 genes (include_zero_gene="all").

Strict anti-leakage:
  - Identical Split A (0 ERG cells) and Split B (0 YAP1 cells, 0 ERG cells) AnnData and
    identical 90/10 internal perturbation train/val splits per seed.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset

SRC_168 = Path("<DATA_ROOT>/runs/iteration_168/sources")
SCGPT_REPO = SRC_168 / "scGPT-cebd6fae655b9c585a4807daa3ac31bb764f06b4"
sys.path.insert(0, str(SCGPT_REPO))

from scgpt.loss import masked_mse_loss  # noqa: E402
from scgpt.model import TransformerGenerator  # noqa: E402
from scgpt.tokenizer.gene_tokenizer import GeneVocab  # noqa: E402
from scgpt.utils import load_pretrained  # noqa: E402

NAS_RUN = Path("<DATA_ROOT>/runs/iteration_203")
NAS_DATA = NAS_RUN / "data"
OUT_DIR = NAS_RUN / "scgpt"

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
            k = min(len(arr), max(cells_per_pert * 4, 256))
            chosen.append(rng.choice(arr, size=k, replace=False))
        else:
            k = min(len(arr), cells_per_pert)
            chosen.append(rng.choice(arr, size=k, replace=False))
    out = np.concatenate(chosen)
    rng.shuffle(out)
    return out


class ScGPTPertDataset(Dataset):
    def __init__(
        self,
        X_csr: sp.csr_matrix,
        cell_indices: np.ndarray,
        conditions: np.ndarray,
        ctrl_indices: np.ndarray,
        gene_to_idx: Dict[str, int],
        seed: int,
    ):
        self.X_csr = X_csr
        self.cell_indices = cell_indices
        self.conditions = conditions
        self.ctrl_indices = ctrl_indices
        self.gene_to_idx = gene_to_idx
        rng = np.random.default_rng(seed)
        self.paired_ctrl = ctrl_indices[rng.integers(0, len(ctrl_indices), size=len(cell_indices))]

    def __len__(self) -> int:
        return len(self.cell_indices)

    def __getitem__(self, i: int):
        ci = int(self.cell_indices[i])
        cond = str(self.conditions[ci])
        y = self.X_csr[ci].toarray().ravel().astype(np.float32)
        if cond == "ctrl":
            x = y
            pg_idx = -1
        else:
            x = self.X_csr[int(self.paired_ctrl[i])].toarray().ravel().astype(np.float32)
            pg_idx = self.gene_to_idx[cond.split("+")[0]]
        return x, pg_idx, y, cond


def load_pretrained_assets() -> Tuple[GeneVocab, Dict, Dict]:
    vocab = GeneVocab.from_file(SRC_168 / "scgpt-vocab.json")
    for s in ["<pad>", "<cls>", "<eoc>"]:
        if s not in vocab:
            vocab.append_token(s)
    vocab.set_default_index(vocab["<pad>"])
    cfg = json.loads((SRC_168 / "scgpt-args.json").read_text())
    ckpt = torch.load(SRC_168 / "scgpt-weights.pt", map_location="cpu", weights_only=False)
    return vocab, cfg, ckpt


def build_scgpt_model(vocab: GeneVocab, cfg: Dict, ckpt: Dict, device: torch.device) -> TransformerGenerator:
    model = TransformerGenerator(
        ntoken=len(vocab),
        d_model=cfg["embsize"],
        nhead=cfg["nheads"],
        d_hid=cfg["d_hid"],
        nlayers=cfg["nlayers"],
        nlayers_cls=cfg["n_layers_cls"],
        n_cls=1,
        vocab=vocab,
        dropout=0.0,
        pad_token="<pad>",
        pad_value=0,
        pert_pad_id=0,
        use_fast_transformer=False,
    )
    load_pretrained(model, ckpt, prefix=["encoder", "value_encoder", "transformer_encoder"], verbose=False)
    for layer_i in range(cfg["nlayers"]):
        w_loaded = model.transformer_encoder.layers[layer_i].self_attn.in_proj_weight
        w_ckpt = ckpt[f"transformer_encoder.layers.{layer_i}.self_attn.Wqkv.weight"]
        if not torch.equal(w_loaded, w_ckpt):
            raise RuntimeError(f"scGPT pretrained weight verification failed at layer {layer_i}!")
    if not torch.equal(model.encoder.embedding.weight, ckpt["encoder.embedding.weight"]):
        raise RuntimeError("scGPT pretrained encoder embedding verification failed!")
    model.to(device)
    return model


@torch.no_grad()
def evaluate_val_scgpt(
    model: TransformerGenerator,
    X_csr: sp.csr_matrix,
    val_conds: List[str],
    cond_to_rows: Dict[str, np.ndarray],
    ctrl_indices: np.ndarray,
    ctrl_mean: np.ndarray,
    gene_to_idx: Dict[str, int],
    gene_vocab_ids_t: torch.Tensor,
    device: torch.device,
    eval_cells_per_pert: int = 6,
    eval_batch_size: int = 16,
    seed: int = 123,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    n_genes = X_csr.shape[1]

    pert_list = sorted(val_conds)
    true_means = {c: np.asarray(X_csr[cond_to_rows[c]].mean(axis=0)).ravel().astype(np.float64) for c in pert_list}

    ctrl_pool = ctrl_indices[rng.choice(len(ctrl_indices), size=eval_cells_per_pert, replace=False)]
    X_ctrl_pool = X_csr[ctrl_pool].toarray().astype(np.float32)
    ctrl_pool_mean = X_ctrl_pool.mean(axis=0, dtype=np.float64)

    all_jobs: List[Tuple[str, int, int]] = []
    for c in pert_list:
        pg = gene_to_idx[c.split("+")[0]]
        for k in range(eval_cells_per_pert):
            all_jobs.append((c, k, pg))

    pred_sums = {c: np.zeros(n_genes, dtype=np.float64) for c in pert_list}
    for start in range(0, len(all_jobs), eval_batch_size):
        chunk = all_jobs[start : start + eval_batch_size]
        B = len(chunk)
        vals = torch.from_numpy(np.stack([X_ctrl_pool[k] for _, k, _ in chunk], axis=0)).to(device)
        pflags = torch.zeros((B, n_genes), dtype=torch.long, device=device)
        for bi, (_, _, pg) in enumerate(chunk):
            pflags[bi, pg] = 1
        gids = gene_vocab_ids_t.unsqueeze(0).expand(B, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(gids, vals, pflags, src_key_padding_mask=None)["mlm_output"].float()
        out_np = out.cpu().numpy().astype(np.float64)
        for bi, (c, _, _) in enumerate(chunk):
            pred_sums[c] += out_np[bi]

    mse_all_list, mse_de_list, p_abs_list, p_delta_list = [], [], [], []
    for c in pert_list:
        pm = pred_sums[c] / eval_cells_per_pert
        pred_delta = pm - ctrl_pool_mean
        pred_aligned = ctrl_mean + pred_delta
        tm = true_means[c]
        true_delta = tm - ctrl_mean
        mse_all_list.append(float(np.mean((pred_aligned - tm) ** 2)))
        nz = np.flatnonzero(tm > 0)
        de = nz[np.argsort(np.abs(true_delta[nz]))[-20:]] if len(nz) >= 20 else np.argsort(np.abs(true_delta))[-20:]
        mse_de_list.append(float(np.mean((pred_aligned[de] - tm[de]) ** 2)))
        if np.ptp(pred_aligned) > 0 and np.ptp(tm) > 0:
            p_abs_list.append(float(pearsonr(pred_aligned, tm)[0]))
        if np.ptp(pred_delta) > 0 and np.ptp(true_delta) > 0:
            p_delta_list.append(float(pearsonr(pred_delta, true_delta)[0]))

    return {
        "val_mse_all": float(np.mean(mse_all_list)),
        "val_mse_de": float(np.mean(mse_de_list)),
        "val_pearson": float(np.mean(p_abs_list)) if p_abs_list else 0.0,
        "val_pearson_delta": float(np.mean(p_delta_list)) if p_delta_list else 0.0,
        "n_val_perts": len(pert_list),
    }


@torch.no_grad()
def predict_target_scgpt(
    model: TransformerGenerator,
    X_ctrl: sp.csr_matrix,
    target_gene_idx: int,
    gene_vocab_ids_t: torch.Tensor,
    device: torch.device,
    pool_size: int = 500,
    batch_size: int = 16,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    n_ctrl, n_genes = X_ctrl.shape
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_ctrl, size=min(pool_size, n_ctrl), replace=False) if pool_size < n_ctrl else np.arange(n_ctrl)
    pred_sum = np.zeros(n_genes, dtype=np.float64)
    ctrl_sum = np.zeros(n_genes, dtype=np.float64)
    for start in range(0, len(chosen), batch_size):
        idx = chosen[start : start + batch_size]
        X_blk = X_ctrl[idx].toarray().astype(np.float32)
        ctrl_sum += X_blk.sum(axis=0, dtype=np.float64)
        B = len(idx)
        vals = torch.from_numpy(X_blk).to(device)
        pflags = torch.zeros((B, n_genes), dtype=torch.long, device=device)
        pflags[:, target_gene_idx] = 1
        gids = gene_vocab_ids_t.unsqueeze(0).expand(B, -1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(gids, vals, pflags, src_key_padding_mask=None)["mlm_output"].float()
        pred_sum += out.cpu().numpy().sum(axis=0, dtype=np.float64)
    return pred_sum / len(chosen), ctrl_sum / len(chosen)


def load_split_bundle(split_name: str, vocab: GeneVocab) -> Dict:
    cfg_split = SPLIT_CONFIG[split_name]
    print(f"[scGPT] Loading {cfg_split['h5ad']} once for {split_name}...", flush=True)
    adata = sc.read_h5ad(cfg_split["h5ad"])
    pert_genes_obs = adata.obs["pert_gene"].astype(str).to_numpy()
    for forb in cfg_split["forbidden_perts"]:
        n_forb = int((pert_genes_obs == forb).sum())
        if n_forb != 0:
            raise RuntimeError(f"ANTI-LEAKAGE VIOLATION: found {n_forb} {forb} cells in {split_name}!")

    gene_names = adata.var["gene_name"].astype(str).tolist()
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    target_gene = cfg_split["target"]
    if target_gene not in gene_to_idx or target_gene not in vocab:
        raise RuntimeError(f"Target {target_gene} missing from adata.var or scGPT vocab!")

    X_csr = adata.X.tocsr().astype(np.float32)
    conditions = adata.obs["condition"].astype(str).to_numpy()
    ctrl_idx = np.flatnonzero(conditions == "ctrl")
    ctrl_mean = np.asarray(X_csr[ctrl_idx].mean(axis=0)).ravel().astype(np.float64)
    cond_to_rows_list: Dict[str, List[int]] = {}
    for i, c in enumerate(conditions):
        cond_to_rows_list.setdefault(c, []).append(i)
    cond_to_rows = {c: np.array(rows, dtype=np.int64) for c, rows in cond_to_rows_list.items()}
    gene_vocab_ids = np.array([vocab[g] if g in vocab else vocab["<pad>"] for g in gene_names], dtype=np.int64)
    n_in_vocab = int(sum(g in vocab for g in gene_names))
    return {
        "cfg": cfg_split,
        "gene_names": gene_names,
        "gene_to_idx": gene_to_idx,
        "X_csr": X_csr,
        "conditions": conditions,
        "pert_genes_obs": pert_genes_obs,
        "ctrl_idx": ctrl_idx,
        "ctrl_mean": ctrl_mean,
        "cond_to_rows": cond_to_rows,
        "gene_vocab_ids": gene_vocab_ids,
        "n_in_vocab": n_in_vocab,
    }


def run_seed(
    split_name: str,
    bundle: Dict,
    assets: Tuple[GeneVocab, Dict, Dict],
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    max_seq_len: int,
    cells_per_pert: int,
    eval_cells_per_pert: int,
    device: torch.device,
    pilot: bool = False,
    overwrite: bool = False,
) -> Dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{split_name}_seed{seed}" + ("_pilot" if pilot else "")
    out_json = OUT_DIR / f"{tag}.json"
    out_npz = OUT_DIR / f"{tag}.npz"
    if not pilot and not overwrite and out_json.exists() and out_npz.exists():
        print(f"[scGPT] Found completed {tag}, skipping.", flush=True)
        return json.loads(out_json.read_text())

    vocab, model_cfg, ckpt = assets
    cfg_split = bundle["cfg"]
    target_gene = cfg_split["target"]
    t_run = time.time()
    set_all_seeds(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    gene_names = bundle["gene_names"]
    n_genes = len(gene_names)
    gene_to_idx = bundle["gene_to_idx"]
    X_csr = bundle["X_csr"]
    conditions = bundle["conditions"]
    ctrl_idx = bundle["ctrl_idx"]
    ctrl_mean = bundle["ctrl_mean"]
    cond_to_rows = bundle["cond_to_rows"]
    gene_vocab_ids_t = torch.from_numpy(bundle["gene_vocab_ids"]).to(device)

    train_conds, val_conds = make_internal_split(conditions, seed=seed, val_frac=0.1)

    set_all_seeds(seed)
    model = build_scgpt_model(vocab, model_cfg, ckpt, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

    best_val_mse = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []

    print(
        f"[scGPT] Training {tag}: n_genes={n_genes} ({bundle['n_in_vocab']} in vocab), "
        f"train_perts={len(train_conds)-1}, val_perts={len(val_conds)}, "
        f"cells_per_pert={cells_per_pert}, B={batch_size}, lr={lr}, L={max_seq_len}, epochs={epochs}",
        flush=True,
    )

    ep_rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        epoch_indices = sample_balanced_epoch_indices(cond_to_rows, train_conds, cells_per_pert, ep_rng)
        train_ds = ScGPTPertDataset(X_csr, epoch_indices, conditions, ctrl_idx, gene_to_idx, seed=seed * 100 + epoch)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)

        model.train()
        loss_sum = 0.0
        n_steps = 0
        for step, (x_b, pg_b, y_b, _cond_b) in enumerate(train_loader):
            B = x_b.shape[0]
            active_pg = sorted({int(g) for g in pg_b.tolist() if g >= 0})
            if len(active_pg) >= max_seq_len:
                sel_genes = np.array(active_pg[:max_seq_len], dtype=np.int64)
            else:
                active_set = set(active_pg)
                cand = np.random.choice(n_genes, size=max_seq_len + len(active_pg), replace=False)
                fill = [int(g) for g in cand if int(g) not in active_set][: max_seq_len - len(active_pg)]
                sel_genes = np.array(active_pg + fill, dtype=np.int64)

            sel_t = torch.from_numpy(sel_genes)
            in_vals = x_b[:, sel_t].to(device, non_blocking=True)
            tgt_vals = y_b[:, sel_t].to(device, non_blocking=True)

            pos_map = {g: j for j, g in enumerate(active_pg)}
            pflags = torch.zeros((B, len(sel_genes)), dtype=torch.long)
            for bi, g in enumerate(pg_b.tolist()):
                if g >= 0 and g in pos_map:
                    pflags[bi, pos_map[g]] = 1
            pflags = pflags.to(device, non_blocking=True)
            mapped_ids = gene_vocab_ids_t[sel_t.to(device)].unsqueeze(0).expand(B, -1)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_vals = model(mapped_ids, in_vals, pflags, src_key_padding_mask=None)["mlm_output"]
                mask_all = torch.ones_like(in_vals, dtype=torch.bool)
                loss = masked_mse_loss(out_vals, tgt_vals, mask_all)

            if not torch.isfinite(loss):
                raise RuntimeError(f"[scGPT] Non-finite loss at epoch {epoch} step {step}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_sum += float(loss.item())
            n_steps += 1

        scheduler.step()
        train_sec = time.time() - t_ep

        t_val = time.time()
        val_metrics = evaluate_val_scgpt(
            model, X_csr, val_conds, cond_to_rows, ctrl_idx, ctrl_mean, gene_to_idx, gene_vocab_ids_t, device,
            eval_cells_per_pert=eval_cells_per_pert, eval_batch_size=16, seed=seed + 999,
        )
        val_sec = time.time() - t_val
        mean_loss = loss_sum / max(1, n_steps)
        row = {
            "epoch": epoch,
            "n_steps": n_steps,
            "train_loss": mean_loss,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_sec": train_sec,
            "val_sec": val_sec,
            **val_metrics,
        }
        history.append(row)
        print(
            f"[scGPT {tag}] ep {epoch:2d}/{epochs} ({n_steps} steps) | loss={mean_loss:.5f} | "
            f"val_mse={val_metrics['val_mse_all']:.6f} | val_mse_de={val_metrics['val_mse_de']:.5f} | "
            f"val_r={val_metrics['val_pearson']:.4f} | val_r_delta={val_metrics['val_pearson_delta']:.4f} | "
            f"tr={train_sec:.1f}s val={val_sec:.1f}s",
            flush=True,
        )
        if val_metrics["val_mse_all"] < best_val_mse:
            best_val_mse = val_metrics["val_mse_all"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    pred_pool_ln1p, ctrl_pool_ln1p = predict_target_scgpt(
        model, X_csr[ctrl_idx], gene_to_idx[target_gene], gene_vocab_ids_t, device,
        pool_size=64 if pilot else 500, batch_size=16, seed=seed,
    )
    if not (np.isfinite(pred_pool_ln1p).all() and np.isfinite(ctrl_pool_ln1p).all()):
        raise RuntimeError(f"[scGPT {tag}] Non-finite prediction values!")

    delta_ln1p = pred_pool_ln1p - ctrl_pool_ln1p
    pred_mean_ln1p = ctrl_mean + delta_ln1p
    delta_log2_1p_10k = delta_ln1p / math.log(2.0)
    delta_log2_1p_cpm = np.log2(1.0 + 100.0 * np.expm1(np.maximum(pred_mean_ln1p, 0.0))) - np.log2(
        1.0 + 100.0 * np.expm1(np.maximum(ctrl_mean, 0.0))
    )

    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / 1e9)
    total_sec = float(time.time() - t_run)

    np.savez_compressed(
        out_npz,
        gene_names=np.array(gene_names, dtype=str),
        pred_mean_ln1p=pred_mean_ln1p,
        ctrl_mean_ln1p=ctrl_mean,
        pred_pool_ln1p=pred_pool_ln1p,
        ctrl_pool_ln1p=ctrl_pool_ln1p,
        delta_log2_1p_10k=delta_log2_1p_10k,
        delta_log2_1p_cpm=delta_log2_1p_cpm,
    )
    if not pilot:
        torch.save(best_state, OUT_DIR / f"{tag}_best.pt")

    rec = {
        "model": "scGPT",
        "checkpoint": "official whole-human (scgpt-weights.pt, cebd6fae)",
        "split": split_name,
        "target": target_gene,
        "seed": seed,
        "pilot": pilot,
        "device": torch.cuda.get_device_name(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "max_seq_len": max_seq_len,
        "cells_per_pert_per_epoch": cells_per_pert,
        "best_epoch": best_epoch,
        "best_val_mse_all": best_val_mse,
        "n_genes": n_genes,
        "n_genes_in_vocab": bundle["n_in_vocab"],
        "n_train_perts": len(train_conds) - 1,
        "n_val_perts": len(val_conds),
        "n_ctrl_cells": int(len(ctrl_idx)),
        "anti_leakage_verified": {f: int((bundle["pert_genes_obs"] == f).sum()) for f in cfg_split["forbidden_perts"]},
        "pred_stats": {
            "delta_log2_1p_10k_rms": float(np.sqrt(np.mean(delta_log2_1p_10k ** 2))),
            "delta_log2_1p_10k_max_abs": float(np.max(np.abs(delta_log2_1p_10k))),
            "delta_log2_1p_cpm_rms": float(np.sqrt(np.mean(delta_log2_1p_cpm ** 2))),
            "delta_log2_1p_cpm_max_abs": float(np.max(np.abs(delta_log2_1p_cpm))),
            "target_self_delta_log2_1p_10k": float(delta_log2_1p_10k[gene_to_idx[target_gene]]),
        },
        "peak_vram_gb": peak_vram_gb,
        "total_sec": total_sec,
        "history": history,
        "pred_npz": str(out_npz),
    }
    out_json.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"[scGPT {tag}] DONE in {total_sec:.1f}s | peak_vram={peak_vram_gb:.2f} GB | "
        f"best_ep={best_epoch} | rms(log2_1p_10k)={rec['pred_stats']['delta_log2_1p_10k_rms']:.4f} | "
        f"self_delta={rec['pred_stats']['target_self_delta_log2_1p_10k']:+.4f}",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["split_A", "split_B"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-len", type=int, default=1200)
    ap.add_argument("--cells-per-pert", type=int, default=12)
    ap.add_argument("--eval-cells-per-pert", type=int, default=6)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    assets = load_pretrained_assets()
    for split in args.splits:
        bundle = load_split_bundle(split, assets[0])
        for seed in args.seeds:
            run_seed(
                split_name=split,
                bundle=bundle,
                assets=assets,
                seed=seed,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                max_seq_len=args.max_seq_len,
                cells_per_pert=args.cells_per_pert,
                eval_cells_per_pert=args.eval_cells_per_pert,
                device=device,
                pilot=args.pilot,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()
