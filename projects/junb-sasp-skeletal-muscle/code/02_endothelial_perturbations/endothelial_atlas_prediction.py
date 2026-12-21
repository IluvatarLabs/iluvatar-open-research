"""H146A prediction arm. Scientific choices and thresholds are frozen in brief.md."""

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats


ROOT = Path(__file__).resolve().parents[2]
NAS = Path("<DATA_ROOT>")
ATLAS = {"lai": "Vascular_scsn_RNA.h5ad", "kedlian": "NA_Endothelium_SMC.h5ad"}
PRIMARY_BASELINES = ("no_change", "external_mean", "mean_only")
TERMS = {"candidate": ("intercept", "m", "x"), "mean_only": ("intercept", "m"),
         "atlas_only": ("intercept", "x")}
METHODS = ("candidate", *PRIMARY_BASELINES, "atlas_only")


def _nas(path):
    path = path.resolve(strict=True)
    if not NAS.is_mount() or not path.is_relative_to(NAS):
        raise OSError(f"Expected a path on the mounted NAS: {path}")
    return path


def _atlas_means(atlas, config, report):
    """Batch 083's stored CSR X and read_elem convention, accumulated by label in float64."""
    path = _nas(ROOT / "data" / ATLAS[atlas])
    with h5py.File(path, "r") as h:
        x = h["X"]
        if x.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError(f"{path}: X must be deposited CSR")
        n_obs, n_vars = map(int, x.attrs["shape"])
        var = h["var"]
        var_index = pd.Series(ad.io.read_elem(var[var.attrs["_index"]]), dtype="string")
        symbol_field = "feature_name" if atlas == "kedlian" else var.attrs["_index"]
        names = pd.Series(ad.io.read_elem(var[symbol_field]), dtype="string")
        if len(names) != n_vars or len(var_index) != n_vars:
            raise ValueError(f"{path}: var axis does not match X")

        def obs(field):
            values = pd.Series(ad.io.read_elem(h["obs"][field]), dtype="string")
            if len(values) != n_obs:
                raise ValueError(f"{path}: obs.{field} does not match X")
            return values

        if atlas == "lai":
            annotation = obs("Annotation").isin(["CapEC", "VenEC", "ArtEC"])
            modality, selected, group = obs("tech"), "snRNA", "sample"
        else:
            annotation = obs("cell_type").str.contains("endothelial", case=False, regex=False, na=False)
            modality, selected, group = obs("suspension_type"), "cell", "donor_id"
        mask = annotation & modality.eq(selected).fillna(False)
        groups = obs(group).where(mask)
        groups = groups.where(groups.str.strip().ne(""))
        sizes = groups.value_counts().sort_index()
        retained = sizes[sizes >= config["atlas_min_cells"]]
        report.update(file=str(path), symbol_field=str(symbol_field), group_field=group,
                      matrix="X", n_obs=n_obs, n_vars=n_vars, modality=selected,
                      observed_modalities=modality.dropna().unique().tolist(),
                      rows_excluded_annotation=int((~annotation).sum()),
                      rows_excluded_modality=int((annotation & ~mask).sum()),
                      rows_without_label=int((mask & groups.isna()).sum()),
                      label_sizes={str(k): int(v) for k, v in sizes.items()},
                      labels_below_minimum=int(len(sizes) - len(retained)),
                      rows_below_label_minimum=int(sizes.sum() - retained.sum()),
                      retained_labels=len(retained), retained_rows=int(retained.sum()))
        if len(retained) < config["atlas_min_labels"]:
            raise ValueError(f"{atlas}: only {len(retained)} eligible {group} labels")
        codes = pd.Categorical(groups, categories=retained.index).codes
        sums = np.zeros((len(retained), n_vars), dtype=np.float64)
        ds = ad.io.sparse_dataset(x)
        block_rows = 4096  # Batch 083/run.py BLOCK_ROWS, an I/O bound only.
        for start in range(0, n_obs, block_rows):
            block = codes[start:start + block_rows]
            rows = np.flatnonzero(block >= 0)
            if len(rows):
                membership = sparse.csr_matrix(
                    (np.ones(len(rows)), (block[rows], np.arange(len(rows)))),
                    shape=(len(retained), len(rows)),
                )
                sums += (membership @ ds[start:start + len(block)][rows]).toarray()
    return var_index, names, pd.DataFrame(sums / retained.to_numpy()[:, None], index=retained.index)


def _atlas_features(atlas, mapping, inventory, config, write_table, report):
    var_index, names, means = _atlas_means(atlas, config, report)
    targets = sorted({spec["target"] for spec in config["contrasts"].values()})
    markers = config["fixed_programs"]["matrix"] + config["fixed_programs"]["cytokines"]
    values = means.to_numpy()
    finite = np.isfinite(values).all(axis=0)
    detected = np.count_nonzero(values, axis=0)
    constant = (values == values[:1, :]).all(axis=0)
    ids = names.map(pd.Series(mapping.index, index=mapping.to_numpy()))
    # Mutually exclusive, in order. NCBI mapping ambiguity is removed before inventory intersection.
    stages = [
        ("missing_symbol", names.isna() | names.fillna("").str.strip().isin(["", "-"])),
        ("duplicate_atlas_symbol", names.duplicated(keep=False)),
        ("no_unique_ncbi_symbol_mapping", ids.isna()),
        ("absent_run_geneid", ids.notna() & ~ids.isin(inventory)),
        ("nonfinite_label_mean", ~finite),
        ("all_zero", detected == 0),
        ("constant_nonzero", constant),
        ("nonzero_in_fewer_than_half_labels", 2 * detected < len(means)),
        ("excluded_target", names.isin(targets)),
        ("excluded_panel_gene", names.isin(markers)),
    ]
    reasons = np.select([np.asarray(mask, dtype=bool) for _, mask in stages],
                        [name for name, _ in stages], default="eligible")
    keep = reasons == "eligible"
    report["feature_counts"] = {name: int((reasons == name).sum())
                                for name in [*(s[0] for s in stages), "eligible"]}
    audit = pd.DataFrame({"atlas_id": var_index, "symbol": names, "GeneID": ids, "stage": reasons,
                          "labels_nonzero": pd.array(np.where(finite, detected, np.nan), dtype="Int64")})
    # Target expression is a reference vector, never a response gene or subject to the gene prevalence filter.
    features = pd.DataFrame(index=pd.Index(ids[keep].to_numpy(), name="GeneID"))
    units = stats.rankdata(values[:, keep], method="average", axis=0)
    units -= units.mean(axis=0)
    units /= np.linalg.norm(units, axis=0)
    target_errors = {}
    for target in targets:
        pos = np.flatnonzero(names.eq(target).fillna(False).to_numpy(dtype=bool))
        if len(pos) != 1:
            target_errors[target] = f"{len(pos)} matching atlas symbols"
        elif not finite[pos[0]] or constant[pos[0]]:
            target_errors[target] = "nonfinite or constant label means"
        else:
            ranks = stats.rankdata(values[:, pos[0]], method="average")
            ranks -= ranks.mean()
            features[target] = np.clip((ranks / np.linalg.norm(ranks)) @ units, -1, 1)
            audit.loc[keep, f"rho_{target}"] = features[target].to_numpy()
    audit = pd.concat([audit, means.T.add_prefix("mean_")], axis=1)
    report["feature_audit"] = write_table(audit, f"{atlas}_features")
    report["target_errors"] = target_errors
    if target_errors:
        raise ValueError(f"{atlas}: unavailable target features {target_errors}")
    return features


def _training(held, projects, responses, signed, write_table):
    train = {p: names for p, names in projects.items() if p != held}
    project_mean = pd.DataFrame({p: responses[names].mean(axis=1) for p, names in train.items()})
    external = project_mean.mean(axis=1)
    inner = pd.DataFrame({p: project_mean.drop(columns=p).mean(axis=1) for p in train})
    # Retain each inner m once per project; its contrasts share it, including the two glucose settings.
    means_table = inner.add_prefix("inner_excluding_").assign(outer_external_mean=external).rename_axis("GeneID")
    report = {"external_means": write_table(means_table.reset_index(), f"means_{held}"),
              "training_contrasts": train, "weight_per_gene_by_contrast": {}, "fits": {}}
    blocks, ys, weights = [], [], []
    for project, contrasts in train.items():
        weight = 1 / (len(train) * len(contrasts) * len(external))
        for contrast in contrasts:
            blocks.append(np.column_stack((np.ones(len(external)), inner[project], signed[contrast])))
            ys.append(responses[contrast].to_numpy())
            weights.append(np.full(len(external), weight))
            report["weight_per_gene_by_contrast"][contrast] = weight
    root_weight = np.sqrt(np.concatenate(weights))
    design = pd.DataFrame(np.vstack(blocks) * root_weight[:, None], columns=TERMS["candidate"])
    y = np.concatenate(ys) * root_weight
    for method, terms in TERMS.items():
        try:
            beta, _, rank, _ = np.linalg.lstsq(design[list(terms)], y, rcond=None)
            fit = {"rank": int(rank), "coefficients": None}
            if rank < len(terms) or not np.isfinite(beta).all():
                fit["reason"] = "rank-deficient design or nonfinite coefficients"
            else:
                fit["coefficients"] = dict(zip(terms, beta.tolist()))
        except np.linalg.LinAlgError as exc:
            fit = {"coefficients": None, "reason": str(exc)}
        report["fits"][method] = fit
    return external, report


def _metrics(observed, predicted):
    mse = float(np.mean(np.square(observed - predicted)))
    result = {"mse": mse, "rmse": float(np.sqrt(mse)), "pearson": None, "spearman": None}
    if np.ptp(observed) == 0 or np.ptp(predicted) == 0:
        result["correlation_reason"] = "constant observed response or prediction"
    else:
        for name, fn in (("pearson", stats.pearsonr), ("spearman", stats.spearmanr)):
            coefficient = fn(observed, predicted).statistic
            if np.isfinite(coefficient):
                result[name] = float(coefficient)
            else:
                result[f"{name}_reason"] = "nonfinite correlation on the fixed gene universe"
    return result


def _gain(candidate, baseline, metrics, method, log_expr, arms, alpha, simultaneous):
    gain = metrics[method]["mse"] - metrics["candidate"]["mse"]
    loss = metrics[method]["mse"]
    contrast = {"mse_gain": gain, "relative_gain": gain / loss if loss else None,
                "ci95": None, "projection_offset": float(np.mean(baseline**2 - candidate**2))}
    if not loss:
        contrast["relative_gain_reason"] = "zero baseline MSE"
    if simultaneous:
        contrast["simultaneous_ci"] = None
    # Scale by two here so the arm difference is already in MSE-gain units.
    samples = arms["treated"] + arms["control"]
    projected = 2 * (candidate - baseline) @ log_expr[samples].to_numpy() / len(candidate)
    contrast["scaled_library_projections"] = dict(zip(samples, projected.tolist()))
    treated, control = np.split(projected, [len(arms["treated"])])
    contrast["projected_gain"] = float(contrast["projection_offset"] + treated.mean() - control.mean())
    if np.ptp(treated) == 0 and np.ptp(control) == 0:
        contrast["interval_reason"] = "zero projection variance in both arms"
        return contrast
    variances = np.array([v.var(ddof=1) / v.size if np.ptp(v) else 0.0 for v in (treated, control)])
    se = np.sqrt(variances.sum())
    if not np.isfinite(se) or se == 0:
        contrast["interval_reason"] = "projection standard error is numerically undefined"
        return contrast
    df = 1 / np.sum((variances / variances.sum())**2 / (np.array([treated.size, control.size]) - 1))
    contrast.update(projection_se=float(se), welch_df=float(df))
    levels = {"ci95": alpha}
    if simultaneous:
        levels["simultaneous_ci"] = alpha / len(PRIMARY_BASELINES)
    for key, tail in levels.items():
        width = float(stats.t.isf(tail / 2, df) * se)
        contrast[key] = [gain - width, gain + width]
    return contrast


def _score(contrast, features, external, fits, responses, expr, symbols, config, write_table, prefix):
    arms = config["contrasts"][contrast]
    ids = features.index
    observed = responses.loc[ids, contrast].to_numpy()
    m = external.loc[ids].to_numpy()
    x = features[arms["target"]].to_numpy() * arms["direction"]
    predicted = {"no_change": np.zeros(len(ids)), "external_mean": m}
    unavailable = {}
    for method, fit in fits.items():
        beta = fit["coefficients"]
        if beta is None:
            unavailable[method] = fit["reason"]
        else:
            predicted[method] = beta["intercept"] + beta.get("m", 0) * m + beta.get("x", 0) * x
    table = pd.DataFrame({"GeneID": ids, "symbol": symbols.loc[ids].to_numpy(), "observed": observed,
                          "signed_atlas_feature": x})
    for method in METHODS:
        table[method] = predicted.get(method, np.nan)
    report = {"status": "partial" if unavailable else "completed", "project": arms["project"],
              "target": arms["target"], "direction": arms["direction"], "n_genes": len(ids),
              "n_treated": len(arms["treated"]), "n_control": len(arms["control"]),
              "predictions": write_table(table, f"{prefix}_{contrast}_predictions")}
    metrics = {method: _metrics(observed, values) for method, values in predicted.items()}
    for method, reason in unavailable.items():
        metrics[method] = dict.fromkeys(("mse", "rmse", "pearson", "spearman"))
        metrics[method]["reason"] = reason
    report["metrics"] = metrics
    report["comparisons"] = {}
    for method in (*PRIMARY_BASELINES, "atlas_only"):
        simultaneous = contrast == config["primary"] and method in PRIMARY_BASELINES
        if "candidate" in unavailable or method in unavailable:
            comparison = {"mse_gain": None, "relative_gain": None, "ci95": None,
                          "reason": unavailable.get("candidate") or unavailable[method]}
            if simultaneous:
                comparison["simultaneous_ci"] = None
        else:
            comparison = _gain(predicted["candidate"], predicted[method], metrics, method,
                               expr.loc[ids], arms, config["alpha"], simultaneous)
        report["comparisons"][method] = comparison
    return report


def _decision(primary, config):
    threshold = config["minimum_gain"]
    comparisons = primary.get("comparisons", {})
    gains = [comparisons.get(m, {}).get("mse_gain") for m in PRIMARY_BASELINES]
    intervals = [comparisons.get(m, {}).get("simultaneous_ci") for m in PRIMARY_BASELINES]
    decision = {"contrast": config["primary"], "comparators": list(PRIMARY_BASELINES),
                "minimum_gain": threshold, "family_alpha": config["alpha"],
                "trigger_portability": False}
    if any(v is None for v in gains):
        decision.update(pattern="uninterpretable", reason="one or more primary gains unavailable")
    elif min(gains) <= 0:
        decision["pattern"] = "refuted_finite_superiority"
    elif min(gains) < threshold:
        decision["pattern"] = "insufficient_practical_gain"
    elif all(ci is not None and ci[0] > threshold for ci in intervals):
        decision.update(pattern="finite_pass_conditional_precision_pass", trigger_portability=True)
    else:
        decision["pattern"] = "finite_pass_precision_unresolved"
    return decision


def _aggregates(rows, projects):
    """A complete contrast mean per study, then an equal-weight mean of all five studies."""
    results = {}
    for field, methods, measures in (("metrics", METHODS, ("mse", "rmse", "pearson", "spearman")),
                                     ("comparisons", (*PRIMARY_BASELINES, "atlas_only"),
                                      ("mse_gain", "relative_gain"))):
        results[field] = {}
        for method in methods:
            results[field][method] = {}
            for measure in measures:
                means = {}
                for project, contrasts in projects.items():
                    values = [rows[c].get(field, {}).get(method, {}).get(measure) for c in contrasts]
                    means[project] = float(np.mean(values)) if None not in values else None
                complete = all(v is not None for v in means.values())
                estimate = {"by_study": means, "mean": float(np.mean(list(means.values()))) if complete else None}
                if not complete:
                    estimate["reason"] = "undefined or unavailable contrast estimate in a required study"
                results[field][method][measure] = estimate
    return results


def _failure(exc):
    return {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}


def _portability(frozen, fitted_means, folds, projects, responses, expr, symbols, inventory,
                 config, write_table, report):
    report.update(atlas={}, frozen_genes=len(frozen), modality_shift="Lai snRNA to Kedlian cells",
                  outcomes="same held-out culture libraries", refit=False)
    kedlian = _atlas_features("kedlian", symbols, inventory, config, write_table, report["atlas"])
    shared = frozen.index[frozen.index.isin(kedlian.index)]
    retained = frozen.index.isin(shared)
    coverage = pd.DataFrame({"GeneID": frozen.index, "symbol": symbols.loc[frozen.index].to_numpy(),
                             "retained_in_kedlian": retained})
    report.update(shared_genes=len(shared), lost_genes=int((~retained).sum()),
                  frozen_gene_coverage=write_table(coverage, "kedlian_frozen_gene_coverage"))
    full = len(shared) == len(frozen)
    report["full_universe"] = ({"status": "available", "scores": "paired_scores"} if full else
                               {"status": "unavailable", "reason": "one or more frozen gene features lost"})
    if len(shared) < config["minimum_gene_count"]:
        report.update(status="unavailable", reason="shared gene count below the registered minimum")
        return
    paired = report["paired_scores"] = {}
    for atlas, features in (("lai", frozen.loc[shared]), ("kedlian", kedlian.loc[shared])):
        rows = {}
        for project, contrasts in projects.items():
            for contrast in contrasts:
                if project not in fitted_means:
                    rows[contrast] = {"status": "unavailable", "reason": folds[project]["reason"]}
                    continue
                try:
                    rows[contrast] = _score(contrast, features, fitted_means[project],
                                            folds[project]["fits"], responses, expr, symbols, config, write_table,
                                            f"transfer_{atlas}")
                except Exception as exc:
                    rows[contrast] = _failure(exc)
        paired[atlas] = {"contrasts": rows, "equal_study": _aggregates(rows, projects)}
    complete = all(row["status"] == "completed" for arm in paired.values() for row in arm["contrasts"].values())
    report["status"] = "completed" if complete else "partial"


def run(counts: pd.DataFrame, symbols: pd.Series, config: dict, out: Path) -> dict:
    """Consume validated sample columns and the full one-to-one human NCBI GeneID-to-Symbol map."""
    contrasts = config["contrasts"]
    primary = config["primary"]
    rows, folds, meta = {}, {}, {}
    result = {"status": "uninterpretable", "atlas": meta, "folds": folds, "contrasts": rows,
              "portability": {"status": "not_triggered", "reason": "primary precision gate not passed"}}

    def write_table(frame, stem):
        path = out / f"{stem}.tsv.gz"
        config["_atomic_tsv"](frame, path, sep="\t", index=False, na_rep="NA",
                              compression={"method": "gzip", "compresslevel": 1})
        return path.name

    try:
        out = _nas(out)
        projects = {}
        samples = []
        for name, arms in contrasts.items():
            projects.setdefault(arms["project"], []).append(name)
            samples.extend(arms["treated"] + arms["control"])
            if min(len(arms["treated"]), len(arms["control"])) < 2:
                raise ValueError(f"{name}: incomplete treatment or control group")
        if len(contrasts) != 6 or len(projects) != 5 or primary not in contrasts:
            raise ValueError("all six registered contrasts in five projects are required")
        expected = set(samples)
        if len(samples) != 34 or len(expected) != 34:
            raise ValueError("the registered design must contain 34 distinct libraries")
        observed = set(counts.columns)
        if expected != observed or not counts.columns.is_unique:
            raise ValueError(f"prediction requires all 34 registered libraries exactly once; "
                             f"missing={sorted(expected - observed)}, unexpected={sorted(observed - expected)}")
        values = counts.to_numpy(dtype=np.float64)
        depths = values.sum(axis=0)
        if (not counts.index.is_unique or not np.isfinite(values).all() or (values < 0).any()
                or not np.isfinite(depths).all() or (depths <= 0).any()):
            raise ValueError("invalid count matrix: GeneIDs, finite nonnegative counts or positive totals")
        invalid = symbols.isna() | symbols.fillna("").str.strip().isin(["", "-"]) | symbols.index.isna()
        ambiguous_id = symbols.index.duplicated(keep=False)
        ambiguous_symbol = symbols.duplicated(keep=False)
        mapping = symbols[~(invalid | ambiguous_id | ambiguous_symbol)]
        result["mapping"] = {"input_rows": len(symbols), "invalid_rows": int(invalid.sum()),
                             "duplicate_geneid_rows": int(ambiguous_id.sum()),
                             "duplicate_symbol_rows": int(ambiguous_symbol.sum()),
                             "one_to_one": len(mapping), "structural_geneids": len(counts),
                             "structural_geneids_without_mapping": int((~counts.index.isin(mapping.index)).sum())}
        features = _atlas_features("lai", mapping, counts.index, config, write_table, meta)
        if len(features) < config["minimum_gene_count"]:
            raise ValueError(f"only {len(features)} eligible genes, minimum {config['minimum_gene_count']}")
        # The full library denominator precedes any gene filter. Only structural GeneIDs enter eligibility.
        expr = np.log2(1 + counts.loc[features.index].astype(float).div(depths, axis=1) * 1e6)
        responses = pd.DataFrame({c: expr[arms["treated"]].mean(axis=1) - expr[arms["control"]].mean(axis=1)
                                  for c, arms in contrasts.items()})
        signed = {c: features[arms["target"]] * arms["direction"] for c, arms in contrasts.items()}
        fitted_means = {}
        for held, names in projects.items():
            try:
                external, fold = _training(held, projects, responses, signed, write_table)
                fitted_means[held], folds[held] = external, fold
            except Exception as exc:
                folds[held] = _failure(exc)
                rows.update({name: {"project": held, **folds[held]} for name in names})
                continue
            for name in names:
                try:
                    rows[name] = _score(name, features, external, fold["fits"], responses, expr,
                                        mapping, config, write_table, "lai")
                except Exception as exc:
                    rows[name] = {"project": held, **_failure(exc)}
        result["decision"] = _decision(rows[primary], config)
        result["equal_study"] = _aggregates(rows, projects)
        if result["decision"]["pattern"] != "uninterpretable":
            result["status"] = "completed" if all(r["status"] == "completed" for r in rows.values()) else "partial"
        if result["decision"]["trigger_portability"]:
            transfer = result["portability"] = {}
            try:
                config["_verify_input"](ROOT / "data" / ATLAS["kedlian"])
                _portability(features, fitted_means, folds, projects, responses, expr, mapping,
                             counts.index, config, write_table, transfer)
            except Exception as exc:
                transfer.update(_failure(exc))
                transfer.setdefault("full_universe", _failure(exc))
            if transfer["status"] != "completed":
                result["status"] = "partial"
    except Exception as exc:
        result["reason"] = _failure(exc)["reason"]
        for name, arms in contrasts.items():
            rows.setdefault(name, {"status": "unavailable", "project": arms["project"], "reason": result["reason"]})
        result.setdefault("decision", _decision(rows.get(primary, {}), config))
    return result
