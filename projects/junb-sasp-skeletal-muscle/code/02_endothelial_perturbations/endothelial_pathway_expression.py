"""Registered secondary expression analyses for batch 146."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
from scipy import stats


BATCH = Path(__file__).resolve().parent
SOURCES = BATCH / "storage" / "sources"
DE_FIELDS = ["logFC", "CI.L", "CI.R", "AveExpr", "t", "P.Value", "adj.P.Val", "B",
             "moderated_df"]


def _r_command(tmp):
    env = dict(os.environ, TMPDIR=str(tmp), OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    location = SOURCES / "software" / "r-runtime-location.txt"
    script = str(BATCH / "differential.R")
    if location.is_file():
        home = Path(location.read_text().strip()) / "usr/lib/R"
        binary = home / "bin/exec/R"
        if binary.is_file():
            libs = [str(home / "lib"), env.get("LD_LIBRARY_PATH", "")]
            env.update(R_HOME=str(home), R_LIBS_SITE=str(home / "site-library"),
                       LD_LIBRARY_PATH=os.pathsep.join(filter(None, libs)))
            return [str(binary), "--vanilla", "--slave", "-f", script, "--args"], env
    binary = shutil.which("Rscript")
    if not binary:
        raise FileNotFoundError(f"No Rscript or extracted R at the location in {location}")
    return [binary, "--vanilla", script], env


def _fit(matrix, n_control, out):
    """Read intermediate filter/QC outputs even when a subsequent R step fails."""
    genes = pd.DataFrame(index=matrix.index, columns=DE_FIELDS, dtype=float)
    genes["retained"] = pd.Series(pd.NA, index=genes.index, dtype="boolean")
    result = {"status": "unavailable", "reason": None, "libraries": None}
    with TemporaryDirectory(dir=out, prefix=".voom-") as directory:
        tmp = Path(directory)
        try:
            command, env = _r_command(tmp)
            matrix.to_csv(tmp / "counts.tsv", sep="\t", index_label="gene_id")
            proc = subprocess.run([*command, str(n_control), *matrix.columns], cwd=tmp,
                                  env=env, capture_output=True, text=True, check=False)
            result["r_messages"] = proc.stderr.strip() or None
            if (tmp / "filter.tsv").exists():
                flags = pd.read_csv(tmp / "filter.tsv", sep="\t", dtype={"gene_id": str},
                                    true_values=["TRUE"], false_values=["FALSE"]).set_index("gene_id")
                if not flags.index.equals(matrix.index):
                    raise ValueError("R filter inventory differs from input GeneIDs")
                genes["retained"] = flags.retained.astype("boolean")
            if (tmp / "libraries.tsv").exists():
                qc = pd.read_csv(tmp / "libraries.tsv", sep="\t")
                if qc["sample"].tolist() != matrix.columns.tolist():
                    raise ValueError("R library QC inventory differs from the registered contrast")
                result["libraries"] = _records(qc)
            if proc.returncode:
                raise RuntimeError(f"R exited {proc.returncode}: {proc.stderr.strip()}")
            table = pd.read_csv(tmp / "estimates.tsv", sep="\t", dtype={"gene_id": str, **dict.fromkeys(DE_FIELDS, float)},
                                float_precision="round_trip").set_index("gene_id")
            if not table.index.equals(genes.index[genes.retained.fillna(False)]):
                raise ValueError("R estimate inventory differs from retained GeneIDs")
            genes[DE_FIELDS] = table[DE_FIELDS].replace([np.inf, -np.inf], np.nan)
            version, edger, limma = proc.stdout.strip().split("\t")
            result["software"] = {"R": version, "edgeR": edger, "limma": limma}
            if not genes["P.Value"].notna().any():
                raise ValueError("No valid moderated p-values")
            result["status"] = "complete"
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            result["reason"] = str(exc)
    genes["interval_reason"] = None
    missing_ci = genes[["CI.L", "CI.R"]].isna().any(axis=1)
    genes.loc[missing_ci, "interval_reason"] = result["reason"] or "undefined moderated interval"
    genes.loc[genes.retained.eq(False).fillna(False), "interval_reason"] = "filtered by filterByExpr"
    result["input_genes"] = len(genes)
    result["retained_genes"] = int(genes.retained.sum()) if genes.retained.notna().all() else None
    result["filtered_genes"] = len(genes) - result["retained_genes"] if result["retained_genes"] is not None else None
    result["valid_tests"] = int(genes["P.Value"].count()) if result["status"] == "complete" else None
    return genes, result


def _memberships(config, symbols):
    fixed = config["fixed_programs"]
    sets = dict(fixed)
    hallmark = config["hallmark_programs"]
    source_error = None
    try:
        path = SOURCES / "hallmark.gmt"
        config["_verify_input"](path)
        with path.open() as source:
            for line in source:
                name, _, *members = line.rstrip("\r\n").split("\t")
                if name in hallmark:
                    if name in sets or not members or not all(members) or len(set(members)) != len(members):
                        raise ValueError(f"Invalid or duplicate Hallmark set {name}")
                    sets[name] = members
    except Exception as exc:
        source_error = f"{type(exc).__name__}: {exc}"
    panels = {}
    for name in [*fixed, *hallmark]:
        required = 1.0 if name in fixed else 0.8
        members = sets.get(name)
        if name in hallmark and (source_error or not members):
            panels[name] = {"members": None, "used": None, "excluded": None, "coverage": None,
                            "required": required, "reason_code": "hallmark_input_error",
                            "reason": source_error or "Absent from pinned GMT"}
            continue
        used = [member for member in members if member in symbols]
        coverage = len(used) / len(members)
        panels[name] = {"members": members, "used": used,
                        "excluded": [member for member in members if member not in symbols],
                        "coverage": coverage, "required": required,
                        "reason_code": "insufficient_marker_coverage" if coverage < required else None,
                        "reason": "Insufficient mapped member coverage" if coverage < required else None}
    return panels


def _welch(values, arm):
    control = values.loc[arm["control"]].to_numpy()
    treated = values.loc[arm["treated"]].to_numpy()
    result = {"control_mean": float(control.mean()), "treated_mean": float(treated.mean()),
              "effect": float(treated.mean() - control.mean()), "control_sd": float(control.std(ddof=1)),
              "treated_sd": float(treated.std(ddof=1)), "ci_low": None, "ci_high": None,
              "welch_df": None, "interval_reason": None, "reason_code": None}
    if np.ptp(control) == 0 and np.ptp(treated) == 0:
        result["reason_code"] = "zero_library_variance"
        result["interval_reason"] = "Both arms have zero observed library variance"
    else:
        test = stats.ttest_ind(treated, control, equal_var=False, nan_policy="raise")
        ci = test.confidence_interval(confidence_level=0.95)
        if np.isfinite([ci.low, ci.high, test.df]).all():
            result.update(ci_low=float(ci.low), ci_high=float(ci.high), welch_df=float(test.df))
        else:
            result["reason_code"] = "nonfinite_welch_interval"
            result["interval_reason"] = "Nonfinite Welch interval"
    return result


def _scores(matrix, arm, mapping, panels, config, input_error):
    sample_rows, rows = [], []
    if matrix is not None:
        depth = matrix.sum(axis=0)
        selected = matrix.loc[mapping.index].set_axis(mapping.to_numpy(), axis=0)
        expression = np.log2(1 + selected.div(depth, axis="columns") * 1e6)
    features = [("program", name, panel["used"]) for name, panel in panels.items()]
    sasp = config["fixed_programs"]["cytokines"] + config["fixed_programs"]["matrix"]
    features += [("sasp12_gene", name, [name]) for name in sasp]
    features.append(("target", arm["target"], [arm["target"]]))
    for kind, name, members in features:
        panel = panels[name] if kind == "program" else {}
        reason = input_error or panel.get("reason")
        code = "contrast_input_error" if input_error else panel.get("reason_code")
        if not reason and (not members or not all(gene in expression.index for gene in members)):
            reason = "No unambiguous measured symbol"
            code = "unmeasured_symbol"
        row = {"kind": kind, "name": name, "effect": None, "ci_low": None,
               "ci_high": None, "interval_reason": reason, "reason_code": code, "margin_relation": None}
        if kind == "program":
            row.update(n_members=len(panel["members"]) if panel["members"] is not None else None,
                       n_mapped=len(members) if members is not None else None, coverage=panel["coverage"])
        if not reason:
            try:
                values = expression.loc[members].mean(axis=0)
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite library score")
                for group in ("control", "treated"):
                    sample_rows.extend({"kind": kind, "name": name, "sample": sample, "arm": group,
                                        "log2_cpm_score": float(values[sample])} for sample in arm[group])
                row.update(_welch(values, arm))
            except Exception as exc:
                row.update(reason_code="score_error", interval_reason=f"{type(exc).__name__}: {exc}")
            if kind == "program" and row["ci_low"] is not None:
                margin = config["small_program_margin"]
                low, high = row["ci_low"], row["ci_high"]
                if -margin < low and high < margin:
                    row["margin_relation"] = "inside"
                elif low > margin or high < -margin:
                    row["margin_relation"] = "outside"
                else:
                    row["margin_relation"] = "touches_or_crosses_boundary"
        rows.append(row)
    return rows, sample_rows


def _records(frame):
    finite = frame.replace([np.inf, -np.inf], np.nan).astype(object)
    return finite.where(finite.notna(), None).to_dict("records")


def run(counts: pd.DataFrame, symbols: pd.Series, config: dict, out: Path) -> dict:
    out = out.resolve()
    nas = Path("<DATA_ROOT>")
    if not nas.is_mount() or not out.is_relative_to(nas):
        raise RuntimeError("Expression output requires the mounted NAS")
    out.mkdir(exist_ok=True, parents=True)
    unique = symbols.notna() & ~symbols.index.duplicated(keep=False) & ~symbols.duplicated(keep=False)
    mapping = symbols[unique & symbols.index.isin(counts.index)]
    panels = _memberships(config, set(mapping))
    errors = {f"membership/{name}": panel["reason"] for name, panel in panels.items()
              if panel["reason_code"] == "hallmark_input_error"}
    fits, contrasts, score_rows, library_scores, library_qc = {}, {}, [], [], []
    for name, arm in config["contrasts"].items():
        samples = arm["control"] + arm["treated"]
        input_error = None
        try:
            if len(set(samples)) != len(samples) or min(len(arm[g]) for g in ("control", "treated")) < 2:
                raise ValueError("Contrast requires distinct samples and two or more libraries per arm")
            missing = [sample for sample in samples if sample not in counts.columns]
            if missing:
                raise ValueError(f"Missing registered sample columns: {', '.join(missing)}")
            matrix = counts.loc[:, samples]
            if list(matrix.columns) != samples or not matrix.index.is_unique:
                raise ValueError("Duplicate count sample or GeneID keys")
            if (not np.isfinite(matrix.to_numpy()).all() or (matrix < 0).any().any()
                    or (matrix.sum(axis=0) <= 0).any()):
                raise ValueError("Counts must be finite, nonnegative, with positive library totals")
        except (KeyError, TypeError, ValueError) as exc:
            input_error = f"{type(exc).__name__}: {exc}"
            matrix = None
        if input_error:
            fit = {"status": "unavailable", "reason": input_error, "valid_tests": None}
        else:
            try:
                fits[name], fit = _fit(matrix, len(arm["control"]), out)
            except Exception as exc:
                fit = {"status": "unavailable", "reason": f"{type(exc).__name__}: {exc}", "valid_tests": None}
        if fit["status"] != "complete":
            errors[f"{name}/de"] = fit["reason"]
        qc = {row["sample"]: row for row in fit.get("libraries") or []}
        depths = matrix.sum(axis=0).to_dict() if matrix is not None else {}
        for group in ("control", "treated"):
            for sample in arm[group]:
                library_qc.append({"contrast": name, "sample": sample, "arm": group,
                                   "full_library_size": depths.get(sample), "filtered_library_size": None,
                                   "tmm_factor": None, "effective_library_size": None, **qc.get(sample, {}),
                                   "normalization_error": None if sample in qc else fit["reason"]})
        try:
            rows, sample_rows = _scores(matrix, arm, mapping, panels, config, input_error)
        except Exception as exc:
            errors[f"{name}/scores"] = f"{type(exc).__name__}: {exc}"
            rows, sample_rows = [], []
        for row in rows:
            if row["reason_code"] in {"score_error", "nonfinite_welch_interval"}:
                errors[f"{name}/{row['kind']}/{row['name']}"] = row["interval_reason"]
        score_rows.extend(dict(contrast=name, **row) for row in rows)
        library_scores.extend(dict(contrast=name, **row) for row in sample_rows)
        contrasts[name] = {"project": arm["project"], "control": arm["control"], "treated": arm["treated"],
                           "de": fit, "scores": rows}

    complete = len(contrasts) == 6 and all(c["de"]["status"] == "complete" for c in contrasts.values())
    pooled = {"status": "complete" if complete else "unavailable", "valid_tests": None, "discoveries": None,
              "reason": None if complete else "Six registered contrasts with valid gene tests are required"}
    outputs = {}

    def publish(key, basename, frame, **kwargs):
        try:
            config["_atomic_tsv"](frame, out / basename, sep="\t", index=False, **kwargs)
        except Exception as exc:
            errors[f"output/{basename}"] = f"{type(exc).__name__}: {exc}"
        else:
            outputs[key] = basename

    if fits:
        genes = pd.concat(fits, names=["contrast", "gene_id"]).reset_index()
        genes.insert(2, "symbol", genes.gene_id.map(mapping))
        genes["q_pooled"] = np.nan
        valid = genes["P.Value"].notna()
        if complete:
            try:
                genes.loc[valid, "q_pooled"] = stats.false_discovery_control(genes.loc[valid, "P.Value"], method="bh")
                pooled.update(valid_tests=int(valid.sum()), discoveries=int((genes.q_pooled < config["alpha"]).sum()))
            except Exception as exc:
                errors["pooled_bh"] = f"{type(exc).__name__}: {exc}"
                pooled.update(status="unavailable", reason=errors["pooled_bh"])
                genes["q_pooled"] = np.nan
        publish("genes", "expression-genes.tsv.gz", genes, na_rep="NA")
        for name, group in genes.groupby("contrast", sort=False):
            entry = contrasts[name]["de"]
            entry["pooled_discoveries"] = (int((group.q_pooled < config["alpha"]).sum())
                                            if pooled["status"] == "complete" else None)
            target = config["contrasts"][name]["target"]
            direction = config["contrasts"][name]["direction"]
            selection = group.loc[group.symbol.eq(target)]
            engagement = _records(selection)[0] if len(selection) else {"logFC": None, "interval_reason": "No unambiguous measured symbol"}
            effect = engagement["logFC"]
            entry["target_engagement"] = {"target": target, "expected_direction": direction,
                                          "matches_direction": None if effect is None else bool(effect * direction > 0),
                                          "gene_test": engagement}

    publish("library_qc", "expression-library-qc.tsv.gz", pd.DataFrame(library_qc), na_rep="NA")
    score_table = pd.DataFrame(score_rows) if score_rows else pd.DataFrame(columns=[
        "contrast", "kind", "name", "effect", "ci_low", "ci_high", "interval_reason", "reason_code", "margin_relation"])
    publish("scores", "expression-scores.tsv.gz", score_table, na_rep="NA")
    publish("library_scores", "expression-library-scores.tsv.gz", pd.DataFrame(
        library_scores, columns=["contrast", "kind", "name", "sample", "arm", "log2_cpm_score"]))
    any_estimate = any(row["effect"] is not None for row in score_rows) or any(
        entry["de"]["valid_tests"] for entry in contrasts.values())
    status = "complete" if complete and not errors else ("partial" if any_estimate else "unavailable")
    return {"status": status, "errors": errors, "outputs": outputs, "contrasts": contrasts, "pooled_bh": pooled,
            "program_coverage": panels, "direction": "treated minus control",
            "score_scale": "Equal-member mean of log2(1 + CPM) using full library totals",
            "conditional_intervals": "Unadjusted 95% Welch intervals assume independent, approximately normal "
                                     "library preparations. Donor independence and pairing are unresolved.",
            "program_margin": config["small_program_margin"], "discovery_threshold": config["alpha"],
            "software": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}}
