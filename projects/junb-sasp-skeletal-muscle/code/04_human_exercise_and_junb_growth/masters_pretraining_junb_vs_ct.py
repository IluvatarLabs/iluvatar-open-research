#!/usr/bin/env python3
"""exp_155_baseline_growth (H155A): baseline JUNB CPM vs week-16 minus baseline mid-thigh CT area, 31 MASTERS
placebo participants, GSE163434 featureCounts; original GSE157585 RSEM as a sensitivity.

Registered: experiments/batch_155/brief.md, design.yaml, inputs.sha256, sources.md. The GSE157585 SOFT
and author-notebook parsers, the subject/table helpers, the least-squares rank residualization and the percentile
interval are imported from experiments/batch_098/implement.py.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import shlex
import sys
import tempfile
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True  # Importing batch_098 must not write into a prior batch.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"  # design.yaml compute: cpu 1; set before numpy loads.
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.batch_098 import implement as B098  # noqa: E402
from experiments.batch_098.implement import interval, notebook, number, on_nas, partial, require, unique  # noqa: E402

EXP = "exp_155_baseline_growth"
RUN = Path("<DATA_ROOT>/runs/iteration_155")
PRODUCTION = RUN / "production"
OUTPUT = PRODUCTION / "experiments" / "batch_155" / "results.json"
MANIFEST_SHA = "6fd9a8b60db0756149d24e0aeaabd6a2c8690136619049fc9abef5dab07bcc39"
FC, FC_SOFT = "GSE163434_featureCounts.txt.gz", "GSE163434_family.soft.gz"
RSEM, RSEM_SOFT, HTML = "counts.txt.gz", "GSE157585_family.soft.gz", "masters.html"
# design.yaml
TARGET, SYMBOL = "ENSG00000171223", "JUNB"
N, SITE_N, SITE_SEX_N, SHARED_N, PAIRED_N = 31, {"UAB": 20, "UK": 11}, [12, 8, 6, 5], 29, 20
FLOOR_CPM, CT_TOL, THRESHOLD = 1.0, Decimal("0.01"), 0.50
B, BOOT_SEED, PERM_SEED, TOL = 9999, 155, 156, 1e-12  # TOL: permutation equality tolerance, batch_142 design.yaml
INFLUENTIAL = ("UABMAS012", "UKMET36")
SITES = {"1": ("UAB", "UABMAS"), "2": ("UK", "UKMET")}  # batch_098 site code -> (label, SubjectID prefix)
ASSUMPTIONS = [
    "One person per design-table SubjectID; one pretreatment vastus lateralis library per person.",
    "featureCounts columns: GSM accession for the 29 GSE157585 libraries (GSE163434 'Reanalysis of' relations); "
    "the literal GEO title for the two new baseline libraries (GSE163434 SOFT title, time point 1).",
    "The two new baseline libraries carry no GEO arm field; their placebo status rests on notebook Treatment code "
    "1, which every GEO plaPRT-coded reused baseline also has.",
    "Sex code 2 indicator; site code 2 (UK) indicator; codes are the notebook's, without relabelling.",
    "CT gain = wide avg_area_w16 minus avg_area_w0 in Decimal at displayed precision, so equal displayed gains "
    "tie exactly; long-table areas are concordance checks only (0.01 cm2).",
    "CPM = 1e6 * JUNB count / sum of all deposited feature rows in that library, before any filtering.",
    "Bootstrap and permutation inference assume independent participants within fixed site-by-sex strata, a "
    "representative conditional sampling mechanism and exchangeability within strata under the null.",
    "Percentile interval coverage is nominal only; strata of 5 to 12 people may under-cover.",
    "Subset analyses re-rank midranks within the retained people.",
]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish(record):
    directory = on_nas(OUTPUT.parent)
    with tempfile.NamedTemporaryFile("w", dir=directory, prefix=".results.json.", encoding="utf-8",
                                     delete=False) as tmp:
        path = Path(tmp.name)
        try:
            json.dump({EXP: record}, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(path, OUTPUT)
        finally:
            path.unlink(missing_ok=True)


def failure(exc):
    return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def inputs(records):
    manifest = BATCH / "inputs.sha256"
    records["manifest"] = {"path": "experiments/batch_155/inputs.sha256", "sha256": sha256(manifest),
                           "expected_sha256": MANIFEST_SHA}
    require(records["manifest"]["sha256"] == MANIFEST_SHA, "inputs.sha256 differs from registration 741b0c9")
    raw, names = {}, []
    for line in manifest.read_text().splitlines():
        digest, path = line.split()
        name = Path(path).name
        names.append(name)
        records[name] = {"path": path, "expected_sha256": digest}
        if name == RSEM:  # read and SHA-checked only inside its own sensitivity, after the primary
            records[name]["verified_in"] = "sensitivity.shared_29_rsem"
            continue
        blob = on_nas(ROOT / path).read_bytes()
        records[name].update(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
        require(records[name]["sha256"] == digest, f"SHA-256 mismatch: {path}")
        raw[name] = blob
    require(sorted(names) == sorted({FC, FC_SOFT, RSEM, RSEM_SOFT, HTML}), f"Unexpected manifest input set {names}")
    return raw


def soft_163434(blob):
    """Series 'Reanalysis of' GSMs and the new GEO sample records, each keyed by its exact title."""
    relations, series_gsms, samples = [], [], {}
    for block in re.split(r"(?m)^(?=\^)", gzip.decompress(blob).decode().replace("\r\n", "\n")):
        if block.startswith("^SERIES = GSE163434\n"):
            relations = re.findall(r"^!Series_relation = Reanalysis of: (GSM\d+)$", block, re.M)
            series_gsms = re.findall(r"^!Series_sample_id = (\S+)$", block, re.M)
        if not block.startswith("^SAMPLE = "):
            continue
        head, *lines = block.splitlines()
        fields = defaultdict(list)
        for line in lines:
            key, sep, value = line.partition(" = ")
            if sep:
                fields[key].append(value)
        gsm = head.removeprefix("^SAMPLE = ")
        traits = dict(v.split(": ", 1) for v in fields["!Sample_characteristics_ch1"])
        titles = fields["!Sample_title"]
        require(fields["!Sample_geo_accession"] == [gsm] and fields["!Sample_series_id"] == ["GSE163434"]
                and len(titles) == 1 and titles[0] not in samples, f"{gsm}: conflicting accession, series or title")
        samples[titles[0]] = {"gsm": gsm, "title": titles[0], "time_point": traits.get("time point"),
                              "age": traits.get("age"), "description": fields["!Sample_description"]}
    require(len(relations) == len(set(relations)) and sorted(series_gsms) == sorted(s["gsm"] for s in samples.values()),
            "GSE163434 series relations or sample roster inconsistent")
    return set(relations), samples


def count_matrix(blob, delimiter, wanted):
    """R write.table matrix: header of library names only; each row is the quoted ENSG<id>.<version>_<symbol>
    label then one value per library. Library totals sum every row. Returns the target row and totals.
    Registered contract: finite nonnegative counts; whether any value is fractional is recorded, not gated."""
    labels, rows, fractional = [], [], False
    with gzip.open(io.BytesIO(blob), "rt", newline="") as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        header = next(reader)
        require(len(header) == len(set(header)), "Duplicated library name in count header")
        for row in reader:
            require(len(row) == 1 + len(header), f"count line {reader.line_num}: {len(row)} fields")
            require(re.fullmatch(r"ENSG\d{11}\.\d+_.+", row[0]) is not None, f"count line {reader.line_num}: {row[0]!r}")
            values = np.array(row[1:], dtype=float)  # 'NA' or text raises ValueError
            require(np.isfinite(values).all() and (values >= 0).all(), f"{row[0]}: nonfinite or negative count")
            fractional = fractional or bool((values != np.round(values)).any())
            labels.append(row[0])
            rows.append(values)
    matrix = np.vstack(rows)
    hits = [i for i, label in enumerate(labels) if label.split(".", 1)[0] == TARGET]
    require(len(hits) == 1, f"{TARGET}: {len(hits)} rows after stripping the version")
    label = labels[hits[0]]
    require(label.split("_", 1)[1] == SYMBOL, f"{TARGET} row labelled {label!r}, expected symbol {SYMBOL}")
    missing = sorted(set(wanted) - set(header))
    require(not missing, f"Libraries absent from count header: {missing}")
    col = {name: j for j, name in enumerate(header)}
    libs = {w: {"target_count": float(matrix[hits[0], col[w]]), "library_total": float(matrix[:, col[w]].sum())}
            for w in wanted}
    for w, lib in libs.items():
        require(lib["library_total"] > 0, f"{w}: nonpositive library total")
        lib["cpm"] = 1e6 * lib["target_count"] / lib["library_total"]
    census = {"libraries_in_header": len(header), "feature_rows": len(rows), "target_label": label,
              "fractional_values_present": fractional}
    return header, libs, census


def cohort(tables, geo157, relations, new163, fc_header):
    """All design-table people, each matched at baseline across design, long, wide, GSM tables, GEO and header."""
    design = unique(tables["design"], "SubjectID", "design table")
    wide = unique(tables["ct_wide"], "SubjectID", "wide CT table")
    gsm_rows = unique(tables["gsm"], "SeqID", "GSM table")
    unique(tables["gsm"], "GSM", "GSM table")
    unique(tables["long"], "SeqID", "long table")
    long = defaultdict(dict)
    for row in tables["long"]:
        require(row["Timepoint"] in ("1", "3") and row["Timepoint"] not in long[row["SubjectID"]],
                f"long table: unexpected or duplicated Timepoint {row['Timepoint']!r} for {row['SubjectID']}")
        long[row["SubjectID"]][row["Timepoint"]] = row
    require(set(long) <= set(design), f"long-table people outside the design table: {sorted(set(long) - set(design))}")
    people = []
    for subject, d in sorted(design.items()):
        w0, w16 = long.get(subject, {}).get("1"), long.get(subject, {}).get("3")
        seq = d["SeqID_w0"]
        require(w0 is not None and w0["SeqID"] == seq, f"{subject}: no long baseline row with design SeqID_w0 {seq!r}")
        require(d["Site"] in SITES and subject.startswith(SITES[d["Site"]][1]), f"{subject}: site code {d['Site']!r}")
        require((w0["Sex"], w0["Treatment"], w0["Age"]) == (d["Sex"], d["Treatment"], d["Age"]) and d["Treatment"] == "1",
                f"{subject}: sex/treatment/age differ between design and long rows, or treatment is not code 1")
        p = {"SubjectID": subject, "site_code": d["Site"], "site": SITES[d["Site"]][0], "sex_code": d["Sex"],
             "notebook_age": d["Age"], "treatment_code": d["Treatment"], "batch": w0["Batch"], "baseline_SeqID": seq}
        if seq in gsm_rows:  # reused GSE157585 library
            g, lib = gsm_rows[seq], geo157.get(seq)
            require(lib is not None and (lib["gsm"], lib["title"]) == (g["GSM"], g["ID"]),
                    f"{subject} {seq}: GSM table {g['GSM']}/{g['ID']!r} disagrees with GSE157585 GEO")
            require((lib["arm"], lib["biopsy"], lib["batch"]) == ("plaPRT", "1", w0["Batch"]),
                    f"{subject} {seq}: GEO arm/biopsy/batch {lib['arm']}/{lib['biopsy']}/{lib['batch']}")
            require(g["GSM"] in relations, f"{subject}: {g['GSM']} not a GSE163434 reanalysed sample")
            p.update(featurecounts_column=g["GSM"], GSM=g["GSM"], rsem_column=seq, geo_title=lib["title"])
        else:  # new GSE163434 library, column is the literal SeqID
            s = new163.get(seq)
            require(seq not in geo157, f"{subject}: {seq} is a GSE157585 library missing from the GSM table")
            require(s is not None and s["time_point"] == "1" and s["age"] == d["Age"]
                    and s["description"] == [f"Sex: {d['Sex']}"], f"{subject} {seq}: GSE163434 record {s}")
            p.update(featurecounts_column=seq, GSM=s["gsm"], rsem_column=None, geo_title=s["title"])
        require(p["featurecounts_column"] in fc_header, f"{subject}: {p['featurecounts_column']} not in featureCounts")
        wr = wide.get(subject)
        require(wr is not None, f"{subject}: no wide CT row")
        a0, a16, dw = (area(wr[k], f"{subject} wide {k}") for k in ("avg_area_w0", "avg_area_w16", "d_area_w0"))
        require(abs(a0 - area(w0["avg_area"], f"{subject} long w0")) <= CT_TOL,
                f"{subject}: long baseline CT {w0['avg_area']} vs wide {a0}")
        if w16 is not None:
            require(w16["SeqID"] == d["SeqID_w16"] and abs(a16 - area(w16["avg_area"], f"{subject} long w16")) <= CT_TOL,
                    f"{subject}: long week-16 row {w16['SeqID']}/{w16['avg_area']} vs design/wide {d['SeqID_w16']}/{a16}")
        gain = a16 - a0
        require(abs(gain - dw) <= CT_TOL, f"{subject}: wide d_area_w0 {dw} vs computed gain {gain}")
        p.update(ct_w0_cm2=float(a0), ct_w16_cm2=float(a16), ct_gain_cm2=float(gain), ct_gain_decimal=str(gain),
                 ct_w0_long=w0["avg_area"], ct_w16_long=w16 and w16["avg_area"],
                 ct_w16_source="wide; long concordant" if w16 else "wide only (no long week-16 row)",
                 paired_rna=bool(w16 is not None and d["SeqID_w16"] in gsm_rows))
        people.append(p)
    columns = [p["featurecounts_column"] for p in people]
    require(len(columns) == len(set(columns)), "A featureCounts column is assigned to more than one person")
    return people


def area(value, label):
    number(value, label)  # finite numeric, else ValueError
    return Decimal(value)


def strata(people):
    """Site-by-sex index blocks in source code order (site code, then sex code)."""
    keys = sorted({(p["site_code"], p["sex_code"]) for p in people})
    return keys, [np.array([i for i, p in enumerate(people) if (p["site_code"], p["sex_code"]) == k]) for k in keys]


def coefficient(x, y, cov, keep=None, names=("site", "sex")):
    """Partial Spearman: global midranks of x and y within the kept people, residualized on intercept + covariates.
    Covariates 'ct0' (baseline CT) and 'site'/'sex'/'batch3' indicators; ct0 is re-ranked within the subset."""
    keep = np.ones(len(x), bool) if keep is None else keep
    z = [rankdata(cov[n][keep]) if n == "ct0" else cov[n][keep] for n in names]
    return partial(rankdata(x[keep]), rankdata(y[keep]), z, list(names))


def value(x, y, cov, keep=None, names=("site", "sex")):
    r = coefficient(x, y, cov, keep, names)
    return r["partial_rank_correlation"] if r["status"] == "completed" else math.nan


def inference(x, y, cov, blocks, observed):
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    boot = np.empty(B)
    for b in range(B):  # per draw, strata in source order: Generator.choice(block, size=len(block), replace=True)
        idx = np.concatenate([rng.choice(blk, size=len(blk), replace=True) for blk in blocks])
        boot[b] = value(x[idx], y[idx], {k: v[idx] for k, v in cov.items()})
    ci = interval(boot, B)  # batch_098: percentile [2.5, 97.5] of valid draws, withheld if > 1% invalid
    rng = np.random.Generator(np.random.PCG64(PERM_SEED))
    perm, order = np.empty(B), np.arange(len(x))
    for b in range(B):  # per draw, strata in source order: Generator.permutation(block) relabels x within stratum
        for blk in blocks:
            order[blk] = rng.permutation(blk)
        perm[b] = value(x[order], y, cov)
    invalid = int((~np.isfinite(perm)).sum())
    exceed = int((np.abs(perm[np.isfinite(perm)]) >= abs(observed) - TOL).sum())
    p = None if invalid else (1 + exceed) / (B + 1)
    out = {"bootstrap": {"draws": B, "seed": BOOT_SEED, "generator": "numpy PCG64", "strata": "site_by_sex",
                         "interval": ci, "valid_draw_quantiles_1_5_25_50_75_95_99":
                             [float(q) for q in np.percentile(boot[np.isfinite(boot)], [1, 5, 25, 50, 75, 95, 99])]
                             if np.isfinite(boot).any() else None},
           "permutation": {"draws": B, "seed": PERM_SEED, "generator": "numpy PCG64", "strata": "site_by_sex",
                           "permuted": "baseline CPM across people within stratum", "invalid_draws": invalid,
                           "exceedances": exceed, "tie_tolerance": TOL, "two_sided_p_plus_one": p,
                           "monte_carlo_se": None if p is None else math.sqrt(p * (1 - p) / B),
                           **({"reason": "undefined permuted coefficients; p withheld"} if invalid else {})}}
    lim = ci["percentile_95"]
    out["population_decision"] = (None if lim is None else "supports_large_positive" if lim[0] > THRESHOLD else
                                  "excludes_large_positive" if lim[1] < THRESHOLD else "unresolved")
    out["interval_excludes_zero"] = None if lim is None else bool(lim[0] > 0 or lim[1] < 0)
    out["population_rule"] = "lower > +0.50 supports; upper < +0.50 excludes; spanning or touching unresolved"
    return out


def rsem_29(record, y, cov, people, shared):
    """Self-contained RSEM sensitivity: read, SHA-check and parse GSE157585 counts, then score the shared 29.
    Any failure here fails only this sensitivity; record is result['inputs'][RSEM] and gains the observed digest."""
    blob = on_nas(ROOT / record["path"]).read_bytes()
    record.update(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob))
    require(record["sha256"] == record["expected_sha256"], f"SHA-256 mismatch: {record['path']}")
    _, rs, census = count_matrix(blob, "\t", [p["rsem_column"] for p in people if p["rsem_column"]])
    values = {p["SubjectID"]: {"rsem_column": p["rsem_column"], **rs[p["rsem_column"]]} for p in people
              if p["rsem_column"]}
    rsem = np.array([rs[p["rsem_column"]]["cpm"] if p["rsem_column"] else math.nan for p in people])
    return {**coefficient(rsem, y, cov, shared), "census": census, "participants": values,
            "rsem_cpm_shared": summary([v["cpm"] for v in values.values()]),
            "rsem_cpm_below_floor": sorted(k for k, v in values.items() if v["cpm"] < FLOOR_CPM)}


def sensitivities(x, y, cov, people, observed, rsem_record):
    ids = np.array([p["SubjectID"] for p in people])
    site = np.array([p["site"] for p in people])
    shared = np.array([p["rsem_column"] is not None for p in people])
    paired = np.array([p["paired_rna"] for p in people])
    out = {
        "fully_unadjusted": lambda: coefficient(x, y, cov, names=()),
        "site_only": lambda: coefficient(x, y, cov, names=("site",)),
        "within_site": lambda: {s: {"unadjusted": coefficient(x, y, cov, site == s, ()),
                                    "sex_adjusted": coefficient(x, y, cov, site == s, ("sex",))} for s in SITE_N},
        "add_baseline_ct_rank": lambda: coefficient(x, y, cov, names=("site", "sex", "ct0")),
        "add_batch3_indicator": lambda: coefficient(x, y, cov, names=("site", "sex", "batch3")),
        "omit_published_influential": lambda: (require(set(INFLUENTIAL) <= set(ids), "influential IDs absent")
                                               or {"omitted": list(INFLUENTIAL),
                                                   **coefficient(x, y, cov, ~np.isin(ids, INFLUENTIAL))}),
        "leave_one_out": lambda: loo(x, y, cov, ids, observed),
        "shared_29_featurecounts": lambda: coefficient(x, y, cov, shared),
        "shared_29_rsem": lambda: rsem_29(rsem_record, y, cov, people, shared),
        "paired_rna_overlap": lambda: {"shared_with_week16_rna": int((shared & paired).sum()), "registered": PAIRED_N,
                                       "matches_registration": int((shared & paired).sum()) == PAIRED_N,
                                       "members": sorted(ids[shared & paired].tolist())},
    }
    return out


def loo(x, y, cov, ids, observed):
    values = {sid: value(x, y, cov, ids != sid) for sid in ids}
    defined = [v for v in values.values() if math.isfinite(v)]
    return {"coefficient_by_omitted_person": {k: v if math.isfinite(v) else None for k, v in values.items()},
            "undefined": len(values) - len(defined), "range": [min(defined), max(defined)] if defined else None,
            "below_threshold": sorted(k for k, v in values.items() if math.isfinite(v) and v < THRESHOLD),
            "at_or_above_threshold": sorted(k for k, v in values.items() if math.isfinite(v) and v >= THRESHOLD),
            "primary_meets_threshold": observed >= THRESHOLD}


def summary(v):
    v = np.asarray(v, float)
    return {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()), "mean": float(v.mean())}


def main():
    started = datetime.now(timezone.utc).isoformat()
    require(len(sys.argv) == 1, "This registered entry point accepts no script arguments")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    on_nas(PRODUCTION)
    require(Path.cwd().resolve() == PRODUCTION, f"cwd {Path.cwd()} is not the staged production folder {PRODUCTION}")
    require(not os.path.lexists(OUTPUT), f"{OUTPUT} already exists")
    reused = ROOT / "experiments/batch_098/implement.py"
    result = {
        "status": "incomplete", "hypothesis": "H155A", "registration": "741b0c9", "study": "GSE163434",
        "sensitivity_study": "GSE157585", "target": {"ensembl": TARGET, "symbol": SYMBOL},
        "output": str(OUTPUT), "assumptions": ASSUMPTIONS, "inputs": {},
        "methods": {"predictor": "baseline JUNB CPM, featureCounts (GSE163434)", "outcome": "wide avg_area_w16 - avg_area_w0 (cm2)",
                    "primary": "Pearson of residuals after OLS of global midranks (average ties) of CPM and CT gain "
                               "on intercept + site code 2 + sex code 2 indicators (batch_098 partial)",
                    "floor_cpm": FLOOR_CPM, "ct_tolerance_cm2": str(CT_TOL), "threshold": THRESHOLD,
                    "p_value": "(1 + #|r_perm| >= |r_obs| - 1e-12) / (B + 1)"},
        "provenance": {"started_utc": started, "python": sys.version, "platform": platform.platform(),
                       "packages": {k: metadata.version(k) for k in ("numpy", "scipy", "beautifulsoup4")},
                       "entry_command": shlex.join(sys.orig_argv), "cwd": os.getcwd(), "provider": "local",
                       "cpu_affinity": sorted(os.sched_getaffinity(0)), "gpu": None, "cuda": None,
                       "seeds": {"bootstrap": BOOT_SEED, "permutation": PERM_SEED}, "independent_runs": 1,
                       "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                                         (Path(__file__).resolve(), reused, BATCH / "design.yaml", BATCH / "brief.md")}},
    }
    try:
        raw = inputs(result["inputs"])
        geo157 = B098.geo(raw[RSEM_SOFT])
        relations, samples = soft_163434(raw[FC_SOFT])
        tables, positions = notebook(raw[HTML])
        fc_header = next(csv.reader(io.StringIO(gzip.decompress(raw[FC]).split(b"\n", 1)[0].decode()), delimiter=" "))
        expected = relations | set(samples)
        require(set(fc_header) == expected and len(fc_header) == 53,
                f"featureCounts header vs GSE163434 relations + titles: {sorted(set(fc_header) ^ expected)}")
        people = cohort(tables, geo157, relations, samples, set(fc_header))
        keys, blocks = strata(people)
        sites = dict(Counter(p["site"] for p in people))
        result["census"] = {
            "notebook_tables": {k: {"position": positions[k], "rows": len(v)} for k, v in tables.items()},
            "gse157585_libraries": len(geo157), "gse163434_new_samples": sorted(samples),
            "gse163434_reanalysed_gsms": len(relations), "featurecounts_columns": len(fc_header),
            "people": len(people), "by_site": sites,
            "strata_site_sex_codes": [{"site_code": k[0], "sex_code": k[1], "n": len(b)} for k, b in zip(keys, blocks)],
            "by_batch": dict(Counter(p["batch"] for p in people)),
            "featurecounts_column_kind": dict(Counter("GSM" if p["rsem_column"] else "literal SeqID" for p in people)),
            "rsem_shared": sum(p["rsem_column"] is not None for p in people),
            "long_week16_row": sum(p["ct_w16_long"] is not None for p in people),
            "paired_week16_rna": sum(p["paired_rna"] for p in people)}
        require(len(people) == N and sites == SITE_N and [len(b) for b in blocks] == SITE_SEX_N
                and result["census"]["rsem_shared"] == SHARED_N,
                f"Cohort {len(people)} {sites} {[len(b) for b in blocks]} shared {result['census']['rsem_shared']} "
                f"differs from registered {N} {SITE_N} {SITE_SEX_N} shared {SHARED_N}")
        publish(result)  # roster and denominators recorded before any expression value is read
        _, fc, result["census"]["featurecounts"] = count_matrix(
            raw[FC], " ", [p["featurecounts_column"] for p in people])
        for p in people:
            p["featurecounts"] = fc[p["featurecounts_column"]]
        below = [p["SubjectID"] for p in people if p["featurecounts"]["cpm"] < FLOOR_CPM]
        result["census"]["distributions"] = {
            "featurecounts_library_total": summary([p["featurecounts"]["library_total"] for p in people]),
            "featurecounts_target_count": summary([p["featurecounts"]["target_count"] for p in people]),
            "featurecounts_cpm": summary([p["featurecounts"]["cpm"] for p in people]),
            "ct_w0_cm2": summary([p["ct_w0_cm2"] for p in people]),
            "ct_gain_cm2": summary([p["ct_gain_cm2"] for p in people]),
            "tied_ct_gain_values": {g: n for g, n in Counter(p["ct_gain_decimal"] for p in people).items() if n > 1},
            "featurecounts_cpm_below_floor": below}
        result["participants"] = people
        require(not below, f"Primary baseline CPM below {FLOOR_CPM}: {below}")
        x = np.array([p["featurecounts"]["cpm"] for p in people])
        y = np.array([p["ct_gain_cm2"] for p in people])
        cov = {"site": np.array([p["site_code"] == "2" for p in people], float),
               "sex": np.array([p["sex_code"] == "2" for p in people], float),
               "batch3": np.array([p["batch"] == "3" for p in people], float),
               "ct0": np.array([p["ct_w0_cm2"] for p in people])}
        primary = coefficient(x, y, cov)
        require(primary["status"] == "completed", f"Primary coefficient undefined: {primary}")
        rho = primary["partial_rank_correlation"]
        for p, rx, ry in zip(people, rankdata(x), rankdata(y), strict=True):
            p["global_midrank"] = {"cpm": float(rx), "ct_gain": float(ry)}
        result["primary"] = {**primary, "status": "completed", "coefficient": rho,
                             "sample_prediction": "met" if rho >= THRESHOLD else "missed",
                             "registered_pattern": "POSITIVE" if rho >= THRESHOLD else "NEGATIVE"}
    except Exception as exc:
        result.update(status="failed", primary={"registered_pattern": "UNINTERPRETABLE", **failure(exc)})
        print(f"{EXP} primary failure: {result['primary']['reason']}", file=sys.stderr, flush=True)
        publish(result)
        return 1
    publish(result)
    try:  # an inference failure withholds only the interval and p (brief.md UNINTERPRETABLE)
        result["primary"]["inference"] = {"status": "completed", **inference(x, y, cov, blocks, rho)}
    except Exception as exc:
        result["primary"]["inference"] = failure(exc)
        print(f"{EXP} inference: {exc}", file=sys.stderr, flush=True)
    publish(result)
    result["sensitivity"] = {}
    for name, fn in sensitivities(x, y, cov, people, rho, result["inputs"][RSEM]).items():
        try:
            result["sensitivity"][name] = {"status": "completed", "result": fn()}
        except Exception as exc:
            result["sensitivity"][name] = failure(exc)
            print(f"{EXP} sensitivity {name}: {exc}", file=sys.stderr, flush=True)
        publish(result)
    crashed = [k for k, v in result["sensitivity"].items() if v["status"] == "failed"]
    crashed += ["inference"] if result["primary"]["inference"]["status"] == "failed" else []
    result["status"] = "partial" if crashed else "completed"
    result["provenance"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    publish(result)
    print(json.dumps({"experiment": EXP, "status": result["status"], "output": str(OUTPUT)}))
    return 2 if crashed else 0


if __name__ == "__main__":
    sys.exit(main())
