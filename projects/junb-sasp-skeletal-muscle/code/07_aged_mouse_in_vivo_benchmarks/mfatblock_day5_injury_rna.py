"""Registered GSE292861 whole-muscle library comparison."""

import csv
import gzip
import hashlib
import io
import itertools
import json
import os
import platform
import re
import resource
import subprocess
import sys
import traceback
import warnings
from collections import Counter
from importlib import metadata
from pathlib import Path

# One BLAS thread per worker; Linux affinity bounds the entire process tree.
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm
from sklearn.decomposition import PCA

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
EXP = "exp_174_muscle_rna"
SOFT = "GSE292861_family.soft.gz"
COUNTS = "GSE292861_gene_count.txt.gz"
FROZEN = {
    "brief.md": "328339dcf776670df316661c29b112b26cff1389de47e215cae84eea8529e650",
    "design.yaml": "ef8330e5d8016e2e12dbd8aef0973f959846f768254682ba7a438a57ec3150ee",
    "inputs.sha256": "bcf847978aa0eabcea52330255b259f65e47eb52dacf894ac5d0ab34f55dab08",
}
# These analysis settings and labels are frozen in design.yaml and brief.md.
CTRL = [f"ctrl_{i}" for i in range(1, 7)]
KO = [f"KO_{i}" for i in range(1, 7)]
ROSTERS = {"full_release": (CTRL, KO), "label_aligned": (CTRL[:5], KO[:4])}
PRIMARY = ["Adipoq", "Fabp4"]
MATRIX = ["Col1a1", "Col3a1"]
SEX = ["Xist", "Ddx3y"]
MARKERS = PRIMARY + MATRIX + ["Pparg", "Plin1", "Cebpa"]
ALPHA = 0.05
READ_FLOOR = 100
CPUS = 2


def sha(data):
    return hashlib.sha256(data).hexdigest()


def mounted(path):
    target = path.resolve(strict=True)
    if not target.is_relative_to(NAS) or not os.path.ismount(NAS):
        raise ValueError(f"Expected mounted NAS, got {target}")
    subprocess.run(["findmnt", "-T", str(target), "-t", "cifs", "-n"],
                   check=True, stdout=subprocess.DEVNULL)
    return target


def attempt_paths():
    storage = mounted(BATCH / "storage")
    if storage != mounted(ROOT / "data") / "runs" / "iteration_174":
        raise ValueError(f"Unexpected batch storage {storage}")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"])
    if (mounted(attempt) != attempt or attempt.parent != storage
            or not re.fullmatch(r"attempt\.[\w-]+", attempt.name)):
        raise ValueError(f"Expected a fresh native attempt under {storage}: {attempt}")
    out = attempt / "experiments" / "batch_174"
    if mounted(out) != out or not out.is_dir():
        raise ValueError(f"Unexpected attempt output {out}")
    jobs = list((attempt / ".marvin/dispatch-jobs").glob("*.json"))
    if len(jobs) != 1 or mounted(jobs[0]) != jobs[0]:
        raise ValueError("Expected exactly one native job in this fresh attempt")
    job = json.loads(jobs[0].read_bytes())
    if job["state"] != "running" or job["id"] != jobs[0].stem or job["output_dir"] != str(out):
        raise ValueError("Native job record disagrees with the running attempt/output")
    if os.path.lexists(out / "results.json"):
        raise FileExistsError(out / "results.json")
    (out / EXP).mkdir()  # exclusive, also guards checkpoint after native invalidation
    os.environ["JOBLIB_TEMP_FOLDER"] = str(attempt)
    return storage, out, job


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def save(out, record):
    for path in (out / EXP / "checkpoint.json", out / "results.json"):
        atomic_json(path, {EXP: record})


def inputs(storage, provenance):
    for name, expected in FROZEN.items():
        actual = sha((BATCH / name).read_bytes())
        provenance["registration_sha256"][name] = actual
        if actual != expected:
            raise ValueError(f"{name} differs from registration 4399075")
    manifest = {name: digest for digest, name in
                (line.split() for line in (BATCH / "inputs.sha256").read_text().splitlines())}
    if set(manifest) != {COUNTS, SOFT}:
        raise ValueError("Unexpected inputs in registration")
    contents = {}
    for name, expected in manifest.items():
        path = storage / "inputs" / name
        if mounted(path) != path:
            raise ValueError(f"Unexpected source path {path}")
        data = path.read_bytes()
        actual = sha(data)
        provenance["sources"][name] = {"path": str(path), "sha256": actual, "expected_sha256": expected}
        if actual != expected:
            raise ValueError(f"Input hash mismatch for {name}")
        contents[name] = data
    return contents


def geo_mapping(data):
    lines = gzip.decompress(data).decode().splitlines()
    if lines.count("^SERIES = GSE292861") != 1:
        raise ValueError("Wrong or ambiguous GEO series")
    blocks = {}
    sample = None
    for line in lines:
        if line.startswith("^"):
            sample = None
            if line.startswith("^SAMPLE = "):
                accession = line.split(" = ", 1)[1]
                if accession in blocks:
                    raise ValueError(f"Duplicate SOFT record {accession}")
                sample = blocks[accession] = []
        elif sample is not None:
            sample.append(line)
    names = CTRL + KO
    expected = {f"GSM{8867600 + i}": label for i, label in enumerate(names)}
    if set(blocks) != set(expected):
        raise ValueError("SOFT accession roster differs from registration")
    mapping = {}
    for gsm, label in expected.items():
        text = "\n".join(blocks[gsm])

        def field(pattern):
            values = re.findall(pattern, text, re.MULTILINE)
            if len(values) != 1:
                raise ValueError(f"{gsm}: expected unique field {pattern!r}, got {values!r}")
            return values[0]

        lib = field(r"^!Sample_description = Library name: (.+)$")
        genotype = field(r"^!Sample_characteristics_ch1 = genotype: (.+)$")
        if (lib.casefold() != label.casefold() or field(r"^!Sample_geo_accession = (.+)$") != gsm
                or genotype != ("Wildtype" if label in CTRL else "FAP no ppary")):
            raise ValueError(f"{gsm}: library/genotype mismatch")
        required = ["!Sample_organism_ch1 = Mus musculus", "!Sample_source_name_ch1 = tibialis anterior",
                    "!Sample_characteristics_ch1 = cell type: whole muscle lysate",
                    "!Sample_characteristics_ch1 = treatment: 5 days post glycerol injection"]
        if any(blocks[gsm].count(value) != 1 for value in required):
            raise ValueError(f"{gsm}: unexpected organism, tissue, preparation or treatment")
        mapping[label] = {
            "soft_library_name": lib, "geo": gsm, "genotype": genotype,
            "biosample": field(r"^!Sample_relation = BioSample: .*?/(SAMN\d+)$"),
            "sra_experiment": field(r"^!Sample_relation = SRA: .*?[=/](SRX\d+)$"),
        }
    for key in ("biosample", "sra_experiment"):
        if len({row[key] for row in mapping.values()}) != len(mapping):
            raise ValueError(f"Duplicate {key} in GEO")
    return mapping


def count_matrix(data):
    with gzip.open(io.BytesIO(data), "rt") as handle:
        header = next(csv.reader(handle, delimiter="\t"))
    annotation = {"gene_id", "gene_name", "gene_chr", "gene_start", "gene_end", "gene_strand",
                  "gene_length", "gene_biotype", "gene_description", "tf_family"}
    if len(set(header)) != len(header) or set(header) != annotation | set(CTRL + KO):
        raise ValueError(f"Unexpected count header: {header}")
    frame = pd.read_csv(io.BytesIO(data), compression="gzip", sep="\t", keep_default_na=False,
                        usecols=["gene_id", "gene_name", *CTRL, *KO],
                        dtype={"gene_id": str, "gene_name": str}).set_index("gene_id")
    if frame.empty or frame.index.has_duplicates or (frame.index.str.strip() == "").any():
        raise ValueError("Missing or duplicated feature IDs or empty matrix")
    symbols = frame.pop("gene_name")
    raw = frame.loc[:, CTRL + KO].T
    # Untouched integer fields, with no rounding/coercion of fractional values.
    if not all(pd.api.types.is_integer_dtype(t) for t in raw.dtypes) or (raw < 0).any().any():
        raise ValueError("Counts must be finite nonnegative integers")
    if not (raw.sum(axis=1) > 0).all():
        raise ValueError("Empty library")
    matches = {}
    for marker in MARKERS + SEX:
        # Reject case variants or multiple IDs instead of choosing a convenient match.
        candidates = symbols.index[symbols.str.casefold() == marker.casefold()].tolist()
        exact = len(candidates) == 1 and symbols[candidates[0]] == marker
        matches[marker] = {"status": "matched" if exact else "ambiguous" if candidates else "missing",
                           "ids": candidates, "gene_id": candidates[0] if exact else None}
    return raw, symbols, matches


def raw_qc(raw):
    return {
        "n_features": raw.shape[1], "n_libraries": raw.shape[0],
        "raw_depth": raw.sum(axis=1).to_dict(), "detected_genes": (raw > 0).sum(axis=1).to_dict(),
        "zero_fraction": (raw == 0).mean(axis=1).to_dict(),
        "duplicate_profiles": [[a, b] for a, b in itertools.combinations(raw.index, 2)
                               if np.array_equal(raw.loc[a], raw.loc[b])],
    }


def normalized_qc(raw, eligible, ctrl, ko, qc):
    from pydeseq2.preprocessing import deseq2_norm

    fit_counts = raw.loc[:, eligible].to_numpy()
    if not (fit_counts > 0).all(axis=0).any():
        raise ValueError("Median-of-ratios undefined on eligible features")
    _, sizes = deseq2_norm(fit_counts)
    if not (np.isfinite(sizes) & (sizes > 0)).all():
        raise ValueError("Invalid median-ratio size factors")
    sizes = pd.Series(sizes, index=raw.index)
    normalized = raw.div(sizes, axis="index")
    log_counts = np.log2(1 + normalized)
    corr = log_counts.T.corr()
    # PCA centers each gene over libraries and keeps native expression variance.
    pca = PCA(n_components=min(raw.shape[0] - 1, raw.shape[1]), svd_solver="full")
    pcs = pca.fit_transform(log_counts)
    if not np.isfinite(corr).all().all() or not np.isfinite(pca.explained_variance_ratio_).all():
        raise ValueError("Degenerate library correlations or PCA")
    group_pairs = {"control_control": itertools.combinations(ctrl, 2),
                   "KO_KO": itertools.combinations(ko, 2), "control_KO": itertools.product(ctrl, ko)}
    qc.update(size_factors=sizes.to_dict(), transformed_matrix="log2(1 + normalized counts), all features",
              library_pearson=corr.to_dict(), median_pearson_by_pair_type={
                  k: float(np.median([corr.loc[a, b] for a, b in pairs]))
                  for k, pairs in group_pairs.items()},
              pca_variance_fraction=pca.explained_variance_ratio_.tolist(),
              pca_scores={name: row.tolist() for name, row in zip(raw.index, pcs, strict=True)})
    return normalized, sizes


def row_values(row):
    """Use JSON null for unavailable PyDESeq2 values, never synthesize a test."""
    return {k: (None if pd.isna(v) else v.item() if isinstance(v, np.generic) else v)
            for k, v in row.items()}


def table_artifact(out, arm, table):
    path = out / EXP / f"{arm}.genes.tsv.gz"
    tmp = path.with_suffix(".tmp")
    table.to_csv(tmp, compression={"method": "gzip", "mtime": 0}, sep="\t", na_rep="NA",
                 index_label="gene_id", mode="x")
    os.replace(tmp, path)
    return {"path": str(path), "sha256": sha(path.read_bytes()), "rows": len(table),
            "columns": ["gene_id", *table.columns]}


def marker_call(markers, duplicates):
    fields = [markers[k] for k in PRIMARY]
    estimates = [row.get("log2FoldChange") for row in fields]
    decision = {"outcome": "INCONCLUSIVE", "both_log2fc_le_minus_one":
                all(value <= -1 for value in estimates) if None not in estimates else None}
    if duplicates or any(row["gene_id"] is None for row in fields):
        decision["reason"] = "duplicate profiles or unresolved primary marker mapping"
        return decision
    calls = [row["signed_q_call"] for row in fields]
    if "higher" in calls:
        decision["outcome"] = "CONTRADICTED"
    elif all(call == "lower" for call in calls):
        decision["outcome"] = "SUPPORTED"
    return decision


def marker_rows(table, raw, normalized, matches):
    markers = {}
    for name in MARKERS:
        row = markers[name] = matches[name].copy()
        if row["gene_id"] is None:
            continue
        gene = row["gene_id"]
        row.update(row_values(table.loc[gene]))
        row["raw_counts"] = raw[gene].to_dict()
        row["normalized_counts"] = normalized[gene].to_dict()
        lo, hi = row["ci95_log2_low"], row["ci95_log2_high"]
        row["interval_includes_halving"] = lo <= -1 <= hi if lo is not None and hi is not None else None
        row["interval_includes_doubling"] = lo <= 1 <= hi if lo is not None and hi is not None else None
        if row["q"] is None or row["log2FoldChange"] is None:
            row["signed_q_call"] = "unavailable"
        elif row["q"] < ALPHA and row["log2FoldChange"] != 0:
            row["signed_q_call"] = "higher" if row["log2FoldChange"] > 0 else "lower"
        else:
            row["signed_q_call"] = "no_signed_call"
    return markers


def run_fit(arm, ctrl, ko, all_counts, symbols, matches, out, state, checkpoint):
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    raw = all_counts.loc[ctrl + ko]
    qc = state["qc"] = raw_qc(raw)
    totals = raw.sum(axis=0)
    eligible = totals >= READ_FLOOR
    qc.update(eligible_features=int(eligible.sum()), excluded_below_read_floor=int((~eligible).sum()))
    checkpoint()
    normalized, sizes = normalized_qc(raw, eligible, ctrl, ko, qc)
    state["sex_marker_qc"] = {
        name: {**matches[name], "raw_counts": raw[matches[name]["gene_id"]].to_dict(),
               "normalized_counts": normalized[matches[name]["gene_id"]].to_dict()}
        if matches[name]["gene_id"] is not None else matches[name] for name in SEX}
    checkpoint()
    meta = pd.DataFrame({"genotype": ["control"] * len(ctrl) + ["KO"] * len(ko)}, index=raw.index)
    dds = DeseqDataSet(counts=raw.loc[:, eligible], metadata=meta, design="~genotype",
                       fit_type="parametric", size_factors_fit_type="ratio", refit_cooks=False, n_cpus=CPUS)
    design = dds.obsm["design_matrix"]
    qc["design_rank"] = int(np.linalg.matrix_rank(design))
    qc["design_columns"] = list(design.columns)
    if qc["design_rank"] != design.shape[1]:
        raise ValueError("Rank-deficient genotype design")
    dds.deseq2()
    fitted_sizes = dds.obs["size_factors"]
    if not fitted_sizes.index.equals(raw.index) or not np.allclose(fitted_sizes, sizes, rtol=1e-12, atol=0):
        raise ValueError("QC size factors disagree with fitted size factors")
    state["verified_fitted_size_factors"] = fitted_sizes.to_dict()
    stats = DeseqStats(dds, contrast=["genotype", "KO", "control"], alpha=ALPHA,
                       cooks_filter=True, independent_filter=False, n_cpus=CPUS, quiet=True)
    stats.summary()
    fit = stats.results_df.drop(columns="padj").copy()
    if not fit.index.equals(raw.columns[eligible]):
        raise ValueError("Fitted feature IDs/order disagree with the registered filter")
    if np.isinf(fit.to_numpy()).any() or not fit["pvalue"].dropna().between(0, 1).all():
        raise ValueError("Invalid model output")
    finite = fit["pvalue"].notna()
    fit["q"] = false_discovery_control(fit["pvalue"].fillna(1).to_numpy(), method="bh")
    fit.loc[~finite, "q"] = np.nan
    z = norm.ppf(1 - ALPHA / 2)
    fit["ci95_log2_low"] = fit["log2FoldChange"] - z * fit["lfcSE"]
    fit["ci95_log2_high"] = fit["log2FoldChange"] + z * fit["lfcSE"]
    fit["cooks_outlier"] = dds.cooks_outlier()
    convergence = ["_genewise_converged", "_MAP_converged", "_LFC_converged"]
    for col in convergence:
        fit[col] = dds.var[col]
    qc["dispersion_trend_used"] = dds.uns["disp_function_type"]
    qc["failed_convergence_counts"] = {col: int((fit[col] == False).sum()) for col in convergence}  # noqa: E712
    table = pd.DataFrame({"gene_name": symbols, "total_reads": totals, "eligible": eligible,
                          "control_mean_normalized": normalized.loc[ctrl].mean(),
                          "KO_mean_normalized": normalized.loc[ko].mean()})
    table["KO_minus_control_normalized"] = table["KO_mean_normalized"] - table["control_mean_normalized"]
    table = table.join(fit)
    table["status"] = "below_read_floor"
    table.loc[eligible, "status"] = "missing_test"
    table.loc[fit.index[fit["cooks_outlier"] & ~finite], "status"] = "cooks_filtered"
    table.loc[fit.index[finite], "status"] = "tested"
    adj = fit["q"] < ALPHA
    lfc = fit["log2FoldChange"]
    state["tallies"] = {
        "all_features": len(table), "eligible": len(fit), "finite_tests": int(finite.sum()),
        "untestable_eligible": int((~finite).sum()), "nominal_p_lt_005": int((fit.pvalue < ALPHA).sum()),
        "adjusted_q_lt_005": int(adj.sum()), "adjusted_up": int((adj & (lfc > 0)).sum()),
        "adjusted_down": int((adj & (lfc < 0)).sum()),
        "adjusted_up_log2fc_ge_one": int((adj & (lfc >= 1)).sum()),
        "adjusted_down_log2fc_le_minus_one": int((adj & (lfc <= -1)).sum()),
    }
    state["gene_table"] = table_artifact(out, arm, table)
    markers = state["markers"] = marker_rows(table, raw, normalized, matches)
    state["finite_adipocyte_rule"] = marker_call(markers, qc["duplicate_profiles"])


def roster_envelope(raw, sizes, matches):
    subsets = list(itertools.product(itertools.combinations(CTRL, 5), itertools.combinations(KO, 4)))
    if len(subsets) != 90:
        raise ValueError("Registered sensitivity needs exactly 90 distinct rosters")
    normalized = raw.div(sizes, axis="index")
    results = {}
    for name in MARKERS:
        match = matches[name]
        row = results[name] = match.copy()
        if match["gene_id"] is None:
            continue
        counts = normalized[match["gene_id"]]
        differences = np.array([counts.loc[list(ko)].mean() - counts.loc[list(ctrl)].mean()
                                for ctrl, ko in subsets])
        row.update(min_difference=float(differences.min()), max_difference=float(differences.max()),
                   negative=int((differences < 0).sum()), zero=int((differences == 0).sum()),
                   positive=int((differences > 0).sum()))
    negatives = [results[k].get("negative") for k in PRIMARY]
    return {"rosters": len(subsets), "markers": results, "size_factors": sizes.to_dict(),
            "both_primary_negative_in_all_rosters": all(n == len(subsets) for n in negatives)
            if None not in negatives else None}


def main():
    storage, out, job = attempt_paths()
    cpus = sorted(os.sched_getaffinity(0))[:CPUS]
    if len(cpus) != CPUS:
        raise RuntimeError("Two local CPU cores required")
    os.sched_setaffinity(0, cpus)
    # Parent, two loky workers and their two trackers share the configured 70 GB.
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    process_cap = min(n for n in (soft, hard, 70_000_000_000 // 5) if n != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_AS, (process_cap, hard))
    versions = {}
    for pkg in ("pydeseq2", "numpy", "pandas", "scipy", "scikit-learn", "anndata", "formulaic",
                "formulaic-contrasts", "joblib", "statsmodels"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "missing"
    provenance = {"registration_commit": "4399075", "registration_sha256": {}, "sources": {},
                  "scorer_sha256": sha(BATCH.joinpath("measure.py").read_bytes()), "job_id": job["id"],
                  "dispatch_command": ["python3", "tools/dispatch.py", *job["argv"]],
                  "command": [sys.executable, *sys.argv], "python": sys.version, "platform": platform.platform(),
                  "packages": versions, "provider": "local", "cpu_affinity": cpus,
                  "per_process_address_space_limit": process_cap, "gpu": "unused", "cuda": "unused",
                  "stochastic": False, "seeds": [], "output": str(out / "results.json"),
                  "checkpoint": str(out / EXP / "checkpoint.json")}
    arms = {name: {"status": "pending", "control": ctrl, "KO": ko}
            for name, (ctrl, ko) in ROSTERS.items()}
    arms["roster_sensitivity"] = {"status": "pending"}
    record = {"status": "running", "hypothesis": "H174A", "provenance": provenance, "arms": arms,
              "assumptions": {
                  "units": "Separately labeled libraries; independent animal N, pooling, side and litter UNKNOWN.",
                  "batch": "Batch allocation and sex for the complete deposit UNKNOWN. No library exclusions.",
                  "label_aligned": "Numbering correspondence to the published nine libraries UNVERIFIED.",
                  "normalization": "Median ratio assumes balanced changes or a majority of unchanged genes.",
                  "model": "Genotype-only negative-binomial Wald model treating libraries as independent. "
                           "Pointwise intervals and BH values are conditional software outputs.",
                  "tissue": "Bulk muscle composition can change. Later force was measured at a different harvest.",
                  "thresholds": "Registration 4399075: total reads >=100 per fit, two-sided BH q<0.05 over "
                                "all eligible features, missing p=1 for adjustment only. Absolute log2FC>=1 "
                                "is a descriptive display threshold."},
              "animal_level_decision": "INCONCLUSIVE", "finite_full_release_decision": "UNMEASURED"}
    checkpoint = lambda: save(out, record)
    checkpoint()
    try:
        data = inputs(storage, provenance)
        record["library_mapping"] = geo_mapping(data[SOFT])
        raw, symbols, matches = count_matrix(data[COUNTS])
        record["marker_mapping"] = matches
        if versions["pydeseq2"] != "0.5.4":
            raise ValueError(f"Required PyDESeq2 0.5.4, got {versions['pydeseq2']}")
    except Exception:
        record["input_or_dependency_error"] = traceback.format_exc()
        for state in arms.values():
            state.update(status="blocked", reason="shared input or dependency failure")
        record["status"] = "failed"
        checkpoint()
        return 1
    for arm, (ctrl, ko) in ROSTERS.items():
        state = arms[arm]
        state["status"] = "running"
        checkpoint()
        try:
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                try:
                    run_fit(arm, ctrl, ko, raw, symbols, matches, out, state, checkpoint)
                finally:
                    state["warnings"] = dict(Counter(str(w.message) for w in captured))
            state["status"] = "completed"
            if arm == "full_release":
                record["finite_full_release_decision"] = state["finite_adipocyte_rule"]["outcome"]
        except Exception:
            state.update(status="failed", error=traceback.format_exc())
        checkpoint()
    state = arms["roster_sensitivity"]
    full_sizes = arms["full_release"].get("verified_fitted_size_factors")
    if full_sizes is None:
        state.update(status="blocked", reason="Verified full-release fitted size factors unavailable")
    else:
        state["status"] = "running"
        checkpoint()
        try:
            state.update(roster_envelope(raw, pd.Series(full_sizes), matches), status="completed")
        except Exception:
            state.update(status="failed", error=traceback.format_exc())
    complete = sum(entry["status"] == "completed" for entry in arms.values())
    record["status"] = "completed" if complete == len(arms) else "partial_failure" if complete else "failed"
    checkpoint()
    print(EXP, record["status"], record["finite_full_release_decision"], flush=True)
    return int(complete != len(arms))


if __name__ == "__main__":
    sys.exit(main())
