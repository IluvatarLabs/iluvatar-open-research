"""Fixed-array scorer for exp_164_erg_transfer (H164A); see experiments/batch_164/brief.md."""
import numpy as np
from scipy import stats

NAMES = ("zero", "mean", "ridge")


def _f(v):
    """Make a value JSON-safe. Nonfinite values become None, never inf or NaN."""
    v = float(v)
    return v if np.isfinite(v) else None


def _rect(zc, zt, offset, alpha, k, margin=None):
    """Bonferroni two-mean rectangle with k two-sided intervals and df=2 per arm mean."""
    sc, st = np.std(zc, ddof=1), np.std(zt, ddof=1)
    se_sum = (sc + st) / np.sqrt(3.0)
    est = zt.mean() - zc.mean() + offset
    q = stats.t.ppf(1 - alpha / (2 * k), df=2)
    out = {"estimate": _f(est), "sd_treated": _f(st), "sd_control": _f(sc),
           "se_sum": _f(se_sum), "t_quantile": _f(q), "identifiable": bool(se_sum > 0)}
    if se_sum > 0:
        out.update(lower=_f(est - q * se_sum), upper=_f(est + q * se_sum), width=_f(2 * q * se_sum))
        if margin is not None:
            out["adjusted_p_vs_margin"] = _f(min(1.0, k * 2 * stats.t.sf(abs(est - margin) / se_sum, 2)))
            out["required_se_sum_to_resolve"] = _f(abs(est - margin) / q)
    else:
        out.update(lower=None, upper=None, width=None, adjusted_p_vs_margin=None,
                   note="zero estimated within-arm variance; no population interval or p-value inferred")
    return out


def _gains(Xc, Xt, f):
    y = Xt.mean(0) - Xc.mean(0)
    p = f[:, 0]
    base = {"zero": np.zeros_like(p), "mean": f[:, 1], "ridge": f[:, 2]}
    mse_p = np.mean((p - y) ** 2)
    res = {}
    for n in NAMES:
        b = base[n]
        mse_b = np.mean((b - y) ** 2)
        res[n] = {"mse_baseline": mse_b, "mse_model": mse_p, "gain": mse_b - mse_p,
                  "gain_identity": 2 * np.mean((p - b) * y) + np.mean(b ** 2 - p ** 2)}
    return y, base, res


def score_arrays(X, f, erg, qc, cfg):
    X, f, erg = np.asarray(X, float), np.asarray(f, float), np.asarray(erg, float)
    G = X.shape[1] if X.ndim == 2 else 0
    if X.shape != (6, G) or f.shape != (G, 3) or erg.shape != (6,):
        raise ValueError(f"shape mismatch: X{X.shape} f{f.shape} erg{erg.shape}")
    if not (np.isfinite(X).all() and np.isfinite(f).all()):
        raise ValueError("nonfinite input; exclusions must be applied before scoring")
    margin, alpha, min_genes = float(cfg["margin"]), float(cfg["alpha"]), int(cfg["minimum_genes"])
    dups = list(qc.get("duplicate_pairs", []))
    Xc, Xt = X[:3], X[3:]
    if G < min_genes or not np.isfinite(erg).all():
        return {"finite_decision": "uninterpretable", "broader_decision": "suppressed",
                "n_genes": G, "target_finite": bool(np.isfinite(erg).all()), "minimum_genes": min_genes}
    y, base, g = _gains(Xc, Xt, f)
    p = f[:, 0]

    erg_effect = erg[3:].mean() - erg[:3].mean()
    erg_ci = _rect(erg[:3], erg[3:], 0.0, alpha, 2)
    if dups:
        erg_ci.update(lower=None, upper=None, width=None, identifiable=False, note="duplicate array profiles")
    engaged = bool(erg_effect < 0)
    enough = bool(G >= min_genes)

    V = np.mean((Xt.var(0, ddof=1) + Xc.var(0, ddof=1)) / 3.0)
    B, C = np.mean(p ** 2), np.mean(p * y)
    comps, degenerate = {}, False
    for n in NAMES:
        b = base[n]
        z = 2 * ((p - b)[None, :] * X).mean(1)
        rect = _rect(z[:3], z[3:], np.mean(b ** 2 - p ** 2), alpha, 6, margin)
        if dups:
            rect.update(lower=None, upper=None, width=None, adjusted_p_vs_margin=None, identifiable=False, note="duplicate array profiles")
        degenerate |= (rect["se_sum"] == 0)
        r = g[n]
        if not np.isclose(r["gain"], r["gain_identity"], rtol=1e-9, atol=1e-12):
            raise ArithmeticError(f"Loss and gain identity disagree for {n}")
        comps[n] = {k: _f(v) for k, v in r.items()}
        comps[n]["identity_abs_diff"] = _f(abs(r["gain"] - r["gain_identity"]))
        comps[n]["interval"] = rect
        comps[n]["signal_ceiling_observed"] = _f(r["mse_baseline"])
        comps[n]["signal_ceiling_adjusted"] = _f(r["mse_baseline"] - V)

    omissions = []
    for i in range(6):
        keep = [j for j in range(6) if j != i]
        Xo, eo = X[keep], erg[keep]
        nc = 2 if i < 3 else 3
        _, _, go = _gains(Xo[:nc], Xo[nc:], f)
        e = eo[nc:].mean() - eo[:nc].mean()
        gains = {n: _f(go[n]["gain"]) for n in NAMES}
        disposition = "uninterpretable" if e >= 0 else ("positive" if all(v > margin for v in gains.values()) else "negative")
        omissions.append({"finite_decision": disposition, "omitted_index": i, "arm": "control" if i < 3 else "treated",
                          "gains": gains, "erg_effect": _f(e),
                          "gate_pass": bool(e < 0 and all(go[n]["gain"] > margin for n in NAMES))})

    interpretable = enough and engaged
    all_pass = all(g[n]["gain"] > margin for n in NAMES)
    finite = ("uninterpretable" if not interpretable else "positive" if all_pass else "negative")
    inference_ok = interpretable and not dups and not degenerate
    if not inference_ok:
        broader = "suppressed"
    elif all(comps[n]["interval"]["lower"] > margin for n in NAMES):
        broader = "corroborated_conditional_preparation_model"
    elif (erg_ci["upper"] is not None and erg_ci["upper"] < 0
          and all(comps[n]["signal_ceiling_observed"] > margin and comps[n]["signal_ceiling_adjusted"] > margin for n in NAMES)
          and any(comps[n]["interval"]["upper"] < margin for n in NAMES)):
        broader = "miss_supported_conditional_preparation_model"
    else:
        broader = "inconclusive"

    return {
        "n_genes": G, "minimum_genes": min_genes, "enough_genes": enough,
        "margin": margin, "alpha": alpha, "duplicate_pairs": dups, "degenerate_variance": bool(degenerate),
        "erg": {"effect": _f(erg_effect), "engaged": engaged, "nominal_ci": erg_ci,
                "all_omissions_negative": all(o["erg_effect"] is not None and o["erg_effect"] < 0 for o in omissions)},
        "comparisons": comps,
        "noise_contribution_V": _f(V),
        "scale": {"B": _f(B), "C": _f(C), "max_gain_vs_zero_nonneg_scale": _f(max(C, 0) ** 2 / B if B > 0 else 0.0),
                  "max_any_predictor_vs_zero": _f(np.mean(y ** 2)), "alignment_required": _f((margin + B) / 2)},
        "omissions": omissions,
        "omission_changes_finite_decision": any(o["finite_decision"] != finite for o in omissions),
        "finite_decision": finite,
        "broader_decision": broader,
        "inference_suppressed_reasons": [r for r, c in (("insufficient_genes", not enough), ("erg_not_engaged", not engaged),
                                                         ("duplicate_arrays", bool(dups)), ("zero_variance", degenerate)) if c],
    }
