#!/usr/bin/env python3
"""Archival analysis module."""
import csv
import gzip
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
if __name__ == "__main__":
    # Set before NumPy/Pandas can start worker threads. They inherit this CPU mask.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import numpy as np
import pandas as pd
import scipy
from scipy import stats

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.batch_152.measure import contrast as welch_contrast

NAS = Path("<DATA_ROOT>")
DATA = NAS / "project"
RUN = DATA / "runs/iteration_154"
COUNTS = "GSE294565_gene_count.txt.gz"
SERIES = "GSE294565_series_matrix.txt.gz"
RNA = "exp_154_collagen_rna"
FIGURES = {"exp_154_torque": "nolt-fig3.jpg", "exp_154_remodeling": "chambers-fig4.jpg"}
MANIFEST_DIGEST = "db188a4b6212bd5b9f9426b30c246140d6fa404cbfbf6bfbd5240dddb5654ce6"
SPECIMEN_DIGEST = "72d29b20d46bfe229b51186ff02573eca0b029090bd24221e6653b1a5042c78c"

# brief.md, Measurement/Decision Rule. PBS titles omit time; their columns specify day 35.
GENES = ["Col1a1", "Col1a2", "Col3a1"]
N_PER_GROUP = 4
MIN_CPM = 1
MIN_LIBRARIES = 4
LEVEL = 0.95
MARGIN = math.log2(1.20)
GROUPS = {
    "YV35dPBS": ("Young", "Vehicle", 35, "PBS"), "OV35dPBS": ("Old", "Vehicle", 35, "PBS"),
    "YV7dBa": ("Young", "Vehicle", 7, "Ba"), "YV35dBa": ("Young", "Vehicle", 35, "Ba"),
    "OV7dBa": ("Old", "Vehicle", 7, "Ba"), "OV35dBa": ("Old", "Vehicle", 35, "Ba"),
    "BI01_day7": ("Old", "Senolytic", 7, "Ba"), "BI01_day35": ("Old", "Senolytic", 35, "Ba"),
}
FILENAME_BI01 = {"OS27dBa": "BI01_day7", "OS235dBa": "BI01_day35"}
SWAPPED = {"BI01_day7": "BI01_day35", "BI01_day35": "BI01_day7"}
LATE = {"BI01_day35": 1, "OV35dBa": -1}
EARLY = {"BI01_day7": 1, "OV7dBa": -1}
# Keys here are physical filename prefixes. No treated cohort needs a calendar day.
TWO_HARVEST = {"OS27dBa": 0.5, "OS235dBa": 0.5, "OV7dBa": -0.5, "OV35dBa": -0.5}
DESCRIPTIVE = {
    "day7_old_BI01_minus_old_vehicle": EARLY,
    "day35_minus_day7_treatment_difference": {**LATE, "BI01_day7": -1, "OV7dBa": 1},
    **{f"day{day}_old_{regimen}_minus_young_vehicle": {arm: 1, f"YV{day}dBa": -1}
       for day in (7, 35) for regimen, arm in (("vehicle", f"OV{day}dBa"), ("BI01", f"BI01_day{day}"))},
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def production_paths():
    mounted = any(line.split()[4] == str(NAS) and " - cifs " in line
                  for line in Path("/proc/self/mountinfo").read_text().splitlines())
    if not mounted:
        raise RuntimeError(f"Required CIFS mount unavailable: {NAS}")
    inputs, production = RUN / "inputs", RUN / "production"
    for path, expected in ((ROOT / "data", DATA), (BATCH / "storage", RUN),
                           (inputs, inputs), (production, production)):
        if path.resolve(strict=True) != expected or expected.stat().st_dev != NAS.stat().st_dev:
            raise RuntimeError(f"Misdirected storage: {path} must resolve to {expected} on {NAS}")
    out = production / "results.json"
    if os.path.lexists(out):
        raise FileExistsError(out)
    return inputs, out


def verify_inputs(inputs):
    manifest = BATCH / "inputs.sha256"
    if sha256(manifest) != MANIFEST_DIGEST:
        raise ValueError("inputs.sha256 differs from registration cf5b750")
    records = {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        path = inputs / name
        record = records[name] = {"expected_sha256": expected, "path": str(path), "verified": False}
        try:
            if path.resolve(strict=True) != path or path.stat().st_dev != NAS.stat().st_dev or not path.is_file():
                raise ValueError(f"Not a regular input on the registered mount: {path}")
            record.update(sha256=sha256(path), bytes=path.stat().st_size)
            if record["sha256"] != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            record["verified"] = True
        except (OSError, ValueError) as exc:
            record["error"] = str(exc)
    return records


def geo_roster(path):
    """Use title, library description and accession from the same GEO sample record only."""
    wanted = {"!Series_geo_accession", "!Sample_title", "!Sample_geo_accession", "!Sample_description"}
    fields = {}
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.reader(f, delimiter="\t"):
            if row and row[0] in wanted:
                if row[0] in fields:
                    raise ValueError(f"Repeated GEO field {row[0]}")
                fields[row[0]] = row[1:]
            if row and row[0] == "!series_matrix_table_begin":
                break
    if fields.get("!Series_geo_accession") != ["GSE294565"]:
        raise ValueError("Unexpected GEO series")
    labels = {}
    for group, (age, regimen, day, limb) in GROUPS.items():
        time = "without injury" if limb == "PBS" else f"{day} days following BaCl injury"
        title = f"{age} mice treated with a {regimen if regimen == 'Senolytic' else 'vehicle'} {time}"
        tissue = "PBS" if limb == "PBS" else f"{day} DPI"
        labels[title] = (group, f"Library name: {age} {regimen} {tissue}")
    roster = {}
    titles, accessions, descriptions = (fields[k] for k in ("!Sample_title", "!Sample_geo_accession",
                                                            "!Sample_description"))
    for identifiers in (titles, accessions, descriptions):
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Repeated GEO title, accession or RNA library description")
    for title, gsm, description in zip(titles, accessions, descriptions, strict=True):
        base, _, ordinal = title.rpartition(", ")
        group, expected = labels[base]
        if (not ordinal.isdecimal() or description != f"{expected} - {ordinal}"
                or not re.fullmatch(r"GSM\d+", gsm)):
            raise ValueError(f"Inconsistent GEO sample: {gsm}, {title}, {description}")
        roster[gsm] = (title, group, description)
    return roster


def specimen_assignments(roster):
    path = BATCH / "sample_manifest.tsv"
    if sha256(path) != SPECIMEN_DIGEST:
        raise ValueError("sample_manifest.tsv differs from amendment c48ff74")
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != ["gsm", "srr", "geo_title", "original_fastq_stem"]:
            raise ValueError("Unexpected specimen manifest fields")
        rows = list(reader)
    expected_n = N_PER_GROUP * len(GROUPS)
    if len(rows) != expected_n or any(len({r[k] for r in rows}) != expected_n for k in reader.fieldnames):
        raise ValueError("Expected 32 distinct GSMs, SRRs, titles and original FASTQ stems")
    if set(roster) != {r["gsm"] for r in rows}:
        raise ValueError("Series GSMs differ from the frozen specimen manifest")
    assignments = {name: {g: [] for g in GROUPS} for name in ("filename_day", "geo_title_day")}
    for row in rows:
        gsm, stem = row["gsm"], row["original_fastq_stem"]
        title, title_group, description = roster[gsm]
        prefix, _, suffix = stem.rpartition("_")
        file_group = FILENAME_BI01.get(prefix, prefix)
        if (row["geo_title"] != title or not re.fullmatch(r"SRR\d+", row["srr"])
                or not suffix.isdecimal() or file_group not in GROUPS
                or title_group != SWAPPED.get(file_group, file_group)):
            raise ValueError(f"Specimen {gsm} ({stem}) differs from the registered source assignments")
        assignments["filename_day"][file_group].append(stem)
        assignments["geo_title_day"][title_group].append(stem)
        row.update(geo_description=description, filename_day_group=file_group, geo_title_day_group=title_group)
    for name, groups in assignments.items():
        for group, members in groups.items():
            if len(members) != N_PER_GROUP:
                raise ValueError(f"{name}: {group} has {len(members)} libraries, expected {N_PER_GROUP}")
    return rows, assignments


def count_table(path, specimens):
    with gzip.open(path, "rt", newline="") as f:
        header = next(csv.reader([f.readline()], delimiter="\t"))
        if len(set(header)) != len(header):
            raise ValueError("Duplicate count header fields")
        annotations = {"gene_id", "gene_name", "gene_chr", "gene_start", "gene_end", "gene_strand",
                       "gene_length", "gene_biotype", "gene_description", "tf_family"}
        codes = [c for c in header if c not in annotations]
        expected = {row["original_fastq_stem"] for row in specimens}
        if set(codes) != expected:
            raise ValueError(f"Count header differs from frozen stems: missing={sorted(expected-set(codes))}, "
                             f"unexpected={sorted(set(codes)-expected)}")
        table = pd.read_csv(f, sep="\t", names=header, usecols=["gene_name", *codes],
                            dtype=str, keep_default_na=False)
    names = table.pop("gene_name").str.strip()
    names = names.mask(names.isin(["", "-", ".", "NA", "N/A"]), "")
    return names, table[codes].apply(pd.to_numeric, errors="coerce").astype(float)


def summary(values):
    return {"n": int(values.size), "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "min": float(values.min()), "max": float(values.max())}


def estimate(scores, groups, coefficients, *, margin=False, test=False, omit=None):
    values = {g: scores.loc[[s for s in groups[g] if s != omit]].to_numpy() for g in coefficients}
    result = welch_contrast(values, coefficients, [LEVEL])
    effect = result["estimate"]
    intervals = result.pop("intervals")
    ci = result["ci95"] = intervals[f"{LEVEL:g}"] if intervals else None
    result["status"] = "completed" if ci else "partial"
    if margin:
        result["ratio_geomeans_1_plus_abundance"] = 2 ** effect
        result["finite_at_or_above_margin"] = effect >= MARGIN
        result["conditional_interval_decision"] = (
            None if ci is None else "supports" if ci["lower"] >= MARGIN else
            "excludes" if ci["upper"] < MARGIN else "unresolved")
    if test:
        result["p_one_sided_greater_than_margin"] = (
            float(stats.t.sf((effect - MARGIN) / result["se"], result["df"])) if ci else None)
    return result


def compare_decisions(primary, alternative):
    out = {}
    for key in ("finite_at_or_above_margin", "conditional_interval_decision"):
        a, b = primary.get(key), alternative.get(key)
        out[key] = None if a is None or b is None else a != b
    return out


def median_ratio(collapsed, totals):
    # Same centered log-median ratio and common depth as batch 152, measure.py:459.
    ref = collapsed.loc[(collapsed > 0).all(axis=1)]
    if ref.empty:
        raise ValueError("No named gene is positive in every library")
    logs = np.log(ref)
    log_factors = logs.sub(logs.mean(axis=1), axis="index").median(axis=0)
    factors = np.exp(log_factors - log_factors.mean())
    depth = float(np.exp(np.log(totals).mean()))
    scaled = collapsed.loc[GENES].div(factors, axis="columns") * (1e6 / depth)
    if not np.isfinite(scaled.to_numpy()).all():
        raise ValueError("Nonfinite median-ratio normalized panel")
    scores = np.log2(1 + scaled).mean(axis=0)
    return scores, {"status": "completed", "positive_reference_genes": len(ref),
                    "centered_size_factors": factors.to_dict(), "common_geometric_mean_depth": depth,
                    "library_scores": scores.to_dict()}


def conditional_results(record, groups, scores, normalized, norm_info):
    """Calendar-day estimates conditional on the one mapping that owns this record."""
    record["groups"] = {g: {"members": codes, **summary(scores.loc[codes])} for g, codes in groups.items()}
    primary = record["primary_day35"] = estimate(scores, groups, LATE, margin=True, test=True)
    secondary = record["descriptive_nominal"] = {
        label: estimate(scores, groups, weights) for label, weights in DESCRIPTIVE.items()}
    omissions = record["leave_one_library_out"] = {}
    for group in LATE:
        for code in groups[group]:
            alt = estimate(scores, groups, LATE, margin=True, omit=code)
            omissions[code] = {**alt, "omitted_group": group, "changed": compare_decisions(primary, alt)}
    alt_norm = estimate(normalized, groups, LATE, margin=True) if normalized is not None else dict(norm_info)
    alt_norm["changed"] = compare_decisions(primary, alt_norm)
    record["median_ratio_day35"] = alt_norm
    changes = {"normalization": alt_norm["changed"], **{s: v["changed"] for s, v in omissions.items()}}
    record["sensitivity"] = {
        "changed_boundaries": {k: [d for d, changed in flags.items() if changed] for k, flags in changes.items()},
        "unassessable_boundaries": {k: [d for d, changed in flags.items() if changed is None]
                                    for k, flags in changes.items()},
        "qualify_sampling_conclusion": any(changed is not False for flags in changes.values()
                                           for changed in flags.values()),
    }
    parts = [primary, *secondary.values(), *omissions.values(), alt_norm]
    record["status"] = "completed" if all(x["status"] == "completed" for x in parts) else "partial"


def analyze_rna(inputs, result):
    specimens, assignments = specimen_assignments(geo_roster(inputs / SERIES))
    result["specimen_manifest"] = specimens
    names, counts = count_table(inputs / COUNTS, specimens)
    v = counts.to_numpy()
    missing = ~np.isfinite(v)
    negative = v < 0
    frequencies = names[names != ""].value_counts()
    qc = result["qc"] = {
        "raw_rows": len(names), "unnamed_rows": int((names == "").sum()),
        "distinct_named_symbols": len(frequencies),
        "duplicate_symbol_row_counts": frequencies[frequencies > 1].to_dict(),
        "nonfinite_or_missing_per_library": dict(zip(counts.columns, missing.sum(axis=0))),
        "negative_per_library": dict(zip(counts.columns, negative.sum(axis=0))),
    }
    if missing.any() or negative.any():
        raise ValueError("Nonfinite, missing or negative counts; see per-library QC")
    totals = counts.sum(axis=0)  # Includes every row, even if gene_name is missing.
    qc["library_totals"] = totals.to_dict()
    if not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Nonpositive or nonfinite library size")
    qc["library_size_summary"] = summary(totals)
    qc["fractional_cells"] = int((v != np.trunc(v)).sum())
    qc["identical_library_vectors"] = [[a, b] for a, b in combinations(counts.columns, 2)
                                       if np.array_equal(counts[a].to_numpy(), counts[b].to_numpy())]
    if qc["identical_library_vectors"]:
        raise ValueError("Distinct-library requirement unresolved for identical count vectors; see QC")
    named = names != ""
    collapsed = counts.loc[named].groupby(names[named], sort=False).sum()
    panel = collapsed.loc[collapsed.index.intersection(GENES)]
    cpm = panel.div(totals, axis="columns") * 1e6
    logs = np.log2(1 + cpm)
    passed = (cpm >= MIN_CPM).sum(axis=1)
    qc["panel_coverage"] = {
        g: {"source_rows": int(frequencies.get(g, 0)), "libraries_ge_1_cpm": int(passed.get(g, 0)),
            "eligible": g in passed and int(passed[g]) >= MIN_LIBRARIES} for g in GENES}
    conditional = result["conditional_mappings"] = {}
    for name, groups in assignments.items():
        conditional[name] = {"descriptive_gene_day35_log2_differences": {
            g: float(logs.loc[g, groups["BI01_day35"]].mean() - logs.loc[g, groups["OV35dBa"]].mean())
            for g in logs.index}}
    if not all(item["eligible"] for item in qc["panel_coverage"].values()):
        raise ValueError("Fixed three-gene panel failed mapping or group-blind expression coverage; see QC")
    scores = logs.loc[GENES].mean(axis=0)
    result["libraries"] = {s: {"total_counts": totals[s], "score": scores[s], "panel_cpm": cpm[s].to_dict()}
                           for s in counts.columns}
    try:
        normalized, norm_info = median_ratio(collapsed, totals)
    except Exception as exc:
        normalized, norm_info = None, failure(exc)
    result["median_ratio_normalization"] = norm_info
    for name, groups in assignments.items():
        conditional_results(conditional[name], groups, scores, normalized, norm_info)

    primaries = [record["primary_day35"] for record in conditional.values()]
    effects = [p["estimate"] for p in primaries]
    intervals = [p["ci95"] for p in primaries]
    result["day35_conditional_sensitivity_envelope"] = {
        "point_estimate_range": [min(effects), max(effects)],
        "conditional_ci95_outer_limits": (
            [min(ci["lower"] for ci in intervals), max(ci["upper"] for ci in intervals)]
            if all(ci is not None for ci in intervals) else None),
        "scope": "Range across the two documented assignments only. Outer limits are not a calendar-day CI.",
    }
    cohorts = {prefix: assignments["filename_day"][FILENAME_BI01.get(prefix, prefix)] for prefix in TWO_HARVEST}
    balanced = result["two_harvest_average"] = {
        "cohorts_by_original_filename_prefix": cohorts,
        "scope": "Equally weighted mean treatment difference across the two sampled harvests; nominal 95% intervals.",
        "cpm": estimate(scores, cohorts, TWO_HARVEST, margin=True),
        "median_ratio": estimate(normalized, cohorts, TWO_HARVEST, margin=True) if normalized is not None else norm_info,
    }
    parts = [*conditional.values(), balanced["cpm"], balanced["median_ratio"]]
    result["status"] = "completed" if all(x["status"] == "completed" for x in parts) else "partial"


def failure(exc):
    return {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def physical_results(inputs, checks, production):
    """If one image failed verification, expose only verified bytes to the two-endpoint reader."""
    from experiments.batch_154 import physical

    good = [f for f in FIGURES.values() if checks[f]["verified"]]
    if len(good) == len(FIGURES):
        return physical.measure(inputs)
    if not good:
        return {}
    with tempfile.TemporaryDirectory(prefix=".verified-figures-", dir=production) as tmp:
        subset = Path(tmp)
        for name in good:
            shutil.copyfile(inputs / name, subset / name)
            if sha256(subset / name) != checks[name]["expected_sha256"]:
                raise ValueError(f"Copy of verified figure changed: {name}")
        return physical.measure(subset)


def strict_json(value):
    def native(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(f"Unexpected JSON value {type(x).__name__}")
    return json.dumps(value, allow_nan=False, default=native, indent=2)


def publish(out, records):
    # Native dispatch serializes writers for an output directory. Rename on the same share.
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=".results-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(strict_json(records) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    finally:
        Path(tmp).unlink(missing_ok=True)


def main():
    started = datetime.now(timezone.utc).isoformat()
    if len(sys.argv) != 1:
        raise ValueError("This registered entry point accepts no script arguments")
    inputs, out = production_paths()
    checks = verify_inputs(inputs)
    rna = {
        "experiment": RNA, "hypothesis": "H154A", "dataset": "GSE294565",
        "primary": {"hypothesis": "H154A", "unconditional_classification": "UNINTERPRETABLE",
                    "reason": "GEO titles and original FASTQ stems assign all eight BI01 libraries to opposite days."},
        "registration": {"commit": "cf5b750", "pre_outcome_amendment": "c48ff74",
                         "sources": ["brief.md", "design.yaml", "sources.md", "sample_manifest.tsv"],
                         "specimen_manifest_sha256": SPECIMEN_DIGEST,
                         "prior": ["F148_55", "P148_51", "H153_02", "P153_51"],
                         "panel": GENES, "score": "equal-weight mean log2(1 + CPM)", "min_cpm": MIN_CPM,
                         "min_libraries": MIN_LIBRARIES, "libraries_per_group": N_PER_GROUP,
                         "margin_ratio": 1.20, "margin_log2": MARGIN, "interval_level": LEVEL,
                         "family": "One primary RNA contrast. Other RNA contrasts are nominal or sensitivity analyses."},
        "assumptions": [
            "Each frozen FASTQ stem identifies one count column and links to its SRR and GEO sample.",
            "Every treated calendar-day estimate is conditional on its named assignment. Both use the same libraries.",
            "The balanced contrast assumes both mappings preserve the two actual cohorts and one independent mouse per library.",
            "Intervals and p assume distinct independent mice, comparable processing and approximately normal arm scores.",
            "Four libraries per group cannot verify mouse identity. Withhold unconditional mouse-population conclusions.",
            "Group SDs and individual scores describe spread at small N. Welch allows unequal variance; primary omissions assess influence.",
            "The margin refers to the ratio of geometric means of 1 + CPM over the three genes and libraries.",
            "The two-sided 95% interval determines the conditional decision. The one-sided margin p is supplementary.",
            "Day 7 and 35 are independent harvests. PBS libraries contribute to normalization, never paired differences.",
            "Bulk relative RNA depends on tissue composition. Absolute synthesis, a continuous time course and cross-assay mouse linkage are unmeasured.",
        ],
    }
    try:
        for name in (COUNTS, SERIES):
            if not checks[name]["verified"]:
                raise ValueError(checks[name]["error"])
        analyze_rna(inputs, rna)
    except Exception as exc:
        rna.update(failure(exc))
    try:
        strict_json(rna)
    except (TypeError, ValueError) as exc:
        rna = {"experiment": RNA, "hypothesis": "H154A", **failure(exc)}
    records = {RNA: rna}
    try:
        physical = physical_results(inputs, checks, out.parent)
    except Exception as exc:
        physical = {key: failure(exc) for key in FIGURES}
    for key, name in FIGURES.items():
        try:
            if not checks[name]["verified"]:
                raise ValueError(checks[name]["error"])
            endpoint = physical[key]
            if not isinstance(endpoint, dict) or not endpoint.get("status"):
                raise ValueError(f"{key} missing endpoint record or status")
            strict_json(endpoint)
            records[key] = endpoint
        except Exception as exc:
            records[key] = failure(exc)
    rna["run_provenance"] = {
        "inputs": checks, "manifest_sha256": MANIFEST_DIGEST, "output": str(out),
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                          (Path(__file__).resolve(), BATCH / "physical.py", ROOT / "experiments/batch_152/measure.py")
                          if p.is_file()},
        "started_utc": started, "finished_measurement_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "scipy": scipy.__version__, "pandas": pd.__version__,
        "Pillow_loaded": getattr(sys.modules.get("PIL"), "__version__", None),
        "entry_command": shlex.join(sys.orig_argv), "cwd": os.getcwd(), "provider": "local",
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "gpu_used": None, "cuda_used": None,
        "seeds": [], "stochastic_runs": 0, "design": "single deterministic analysis",
    }
    publish(out, records)
    statuses = {key: value["status"] for key, value in records.items()}
    print(strict_json({"results": str(out), "statuses": statuses}))
    # The registered unreadable cap is a completed measurement outcome.
    success = {"complete", "completed", "ok", "completed_with_registered_limitation"}
    return int(any(str(s).lower() not in success for s in statuses.values()))


if __name__ == "__main__":
    sys.exit(main())
