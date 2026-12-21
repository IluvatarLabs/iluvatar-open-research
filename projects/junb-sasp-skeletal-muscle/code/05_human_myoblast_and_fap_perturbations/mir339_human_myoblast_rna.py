"""Day-5 paired human RNA scores, registered (brief.md, design.yaml, source.md).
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
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml
from scipy import optimize, stats


EXP = "exp_196_yu"
PIN = "91717c8e26e102986bf6f67db339dd5aacd43b70"
BATCH = Path("experiments/batch_196")
NAS = Path("<DATA_ROOT>")
DOCUMENTS = {
    "design.yaml": "a75cc5d8a4868d59b41e90d449e70ea9f873fd2a7b910023eb6de39fd3f343ad",
    "brief.md": "f0e8462520b786fb476253f05235f2be04c4fb5562dc556d47cbaac8c47eee01",
    "source.md": "7d6892ebb62bab1731bfbd4d490e03512b54f5a5a7cb50199056ebe980b513dd",
}
# Frozen brief, MEASUREMENT and DECISION RULE. The primary CPM denominator
# is an integer, permitting exact equality at either practical margin.
FOLD = Fraction(5, 4)
DELTA = math.log2(FOLD)
CPM = 1_000_000
ARMS = ("control", "mimic")
BINS = ("material_decrease", "subthreshold", "material_increase", "undetected_both_arms", "unavailable")
METHODS = ("total_cpm", "median_ratio")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unavailable(reason):
    return {"status": "UNINTERPRETABLE", "reason": reason}


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify_nas(path):
    require(path.is_relative_to(NAS), f"Resolved path outside NAS: {path}")
    mounts = subprocess.check_output(["findmnt", "-rn", "-T", str(path), "-o", "TARGET,FSTYPE"], text=True)
    require(f"{NAS} cifs" in mounts.splitlines(), f"Project NAS is not mounted for {path}: {mounts.strip()}")


def native_paths(root):
    jobs = (root / BATCH / "storage/jobs").resolve(strict=True)
    verify_nas(jobs)
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"])
    require(attempt.is_absolute() and attempt.is_dir(), "Native dispatcher requires an absolute existing attempt root")
    records = (attempt / ".marvin/dispatch-jobs").resolve(strict=True)
    out = Path(os.environ["MUSCLE196_OUTPUT"]).resolve()
    require(out != jobs and out.is_relative_to(jobs) and records.is_relative_to(jobs),
            "Place both native --output-dir and native job records beneath batch_196/storage/jobs")
    verify_nas(records)
    receipts = []
    for path in records.glob("*.json"):
        receipt = json.loads(path.read_text())
        if receipt.get("pid") == os.getppid() and receipt.get("state") == "running":
            receipts.append((path, receipt))
    require(len(receipts) == 1, "Expected one live native local worker receipt for this process")
    receipt_path, receipt = receipts[0]
    require(receipt["output_dir"] == str(out), "Native --output-dir differs from MUSCLE196_OUTPUT")
    argv = receipt["argv"]
    require(("--cpu", "1") in zip(argv, argv[1:]) and "--gpu-type" not in argv,
            "Expected a native --cpu 1 job")
    parent = next(p for p in (out, *out.parents) if p.exists())
    verify_nas(parent)
    out.mkdir(parents=True, exist_ok=True)
    verify_nas(out)
    require(not any(out.iterdir()), f"Expected fresh empty output directory: {out}")
    return out, {"job_id": receipt["id"], "receipt": str(receipt_path),
                 "dispatch_command": shlex.join(["python3", "tools/dispatch.py", *receipt["argv"]])}


def persist(path, data):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({EXP: data}, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def verified(path, expected, log, on_nas=False):
    info = log[path.name] = {"path": str(path), "expected_sha256": expected}
    path = path.resolve(strict=True)
    if on_nas:
        verify_nas(path)
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    info.update(resolved_path=str(path), observed_sha256=actual, verified=actual == expected)
    require(info["verified"], f"SHA-256 mismatch for {path.name}")
    return payload


def inputs(root, result):
    docs = {name: verified(root / BATCH / name, digest, result["files"])
            for name, digest in DOCUMENTS.items()}
    design = yaml.safe_load(docs["design.yaml"])
    source = docs["source.md"].decode()
    # Include the BioSample download from the source qualification manifest.
    manifest = dict(re.findall(r"^\| (\S+) \| \d+ \| `([a-f0-9]{64})` \|", source, re.M))
    require(len(manifest) == 4 and all(manifest[v["file"]] == v["sha256"] for v in
            (design["counts"], design["metadata"], design["symbol_map"])), "Manifest and design disagree")
    blobs = {name: verified(root / design["input_dir"] / name, digest, result["files"], on_nas=True)
             for name, digest in manifest.items()}
    return design, source, {key: blobs[design[key]["file"]] for key in ("counts", "metadata", "symbol_map")}


def one(values, field):
    require(len(values) == 1, f"Expected one {field}, found {values}")
    return values[0]


def sample_key(soft, source, design, columns):
    """Join columns by library suffix, SOFT subjects by title and arms by treatment."""
    expected = {}
    for line in source.splitlines():
        if not re.match(r"^\| [1-6] \|", line):
            continue
        donor, *fields = [c.strip() for c in line.strip("|").split("|")]
        cols, libs, gsms, bios = (c.split(" / ") for c in fields)
        require(cols == list(map(str, design["pairs_control_then_mimic"][int(donor) - 1])),
                f"Source/design pair mismatch for donor {donor}")
        for arm, col, lib, gsm, bio in zip(ARMS, cols, libs, gsms, bios, strict=True):
            expected[(donor, arm)] = dict(column=col, library=lib, gsm=gsm, biosample=bio)

    observed = {}
    for section in re.split(r"(?m)^\^", gzip.decompress(soft).decode()):
        if not section.startswith("SAMPLE = "):
            continue
        first, *lines = section.splitlines()
        fields = defaultdict(list)
        for line in lines:
            k, sep, value = line.partition(" = ")
            if sep:
                fields[k].append(value)
        if one(fields["!Sample_organism_ch1"], "organism") != "Homo sapiens":
            continue
        gsm = one(fields["!Sample_geo_accession"], "GSM")
        require(first == f"SAMPLE = {gsm}", f"Inconsistent SOFT accession {gsm}")
        title = one(fields["!Sample_title"], "title")
        subject = re.fullmatch(r"Subject (\d+) - human cells transfected with (.+)", title)
        require(subject, f"Invalid human subject title {title}")
        donor, title_arm = subject.groups()
        treatment = one([v.removeprefix("treatment: ") for v in fields["!Sample_characteristics_ch1"]
                         if v.startswith("treatment: ")], "treatment")
        treatments = {"control": "control", "miR-339-5p overexpression": "mimic"}
        require(treatment in treatments, f"Unregistered treatment for {gsm}: {treatment}")
        arm = treatments[treatment]
        require(title_arm == {"control": "negative control miRNA mimic", "mimic": "miR-339 mimic"}[arm],
                f"Treatment conflicts with title for {gsm}")
        lib = one([v.removeprefix("Library name: ") for v in fields["!Sample_description"]
                   if v.startswith("Library name: ")], "library")
        bio = one([v.rsplit("/", 1)[-1] for v in fields["!Sample_relation"] if v.startswith("BioSample: ")],
                  "BioSample")
        require((donor, arm) not in observed, f"Duplicated donor/arm: {donor}/{arm}")
        observed[(donor, arm)] = dict(column=lib.rsplit("_", 1)[-1], library=lib, gsm=gsm, biosample=bio)
    require(observed == expected and len(observed) == 12, "SOFT donor-arm key differs from frozen source table")
    for field in ("column", "library", "gsm", "biosample"):
        require(len({row[field] for row in observed.values()}) == 12, f"Nonunique {field} in human key")
    require(set(columns) == {r["column"] for r in observed.values()}, "CSV and human SOFT libraries differ")
    return {d: {arm: observed[d, arm] for arm in ARMS} for d in sorted({d for d, _ in observed})}


def count_table(blob):
    with gzip.open(io.BytesIO(blob), "rt", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader)
        require(len(header) == 13 and header[0] == "" and len(set(header)) == 13, f"Invalid CSV header: {header}")
        rows = []
        for row in reader:
            require(len(row) == len(header), f"Wrong number of fields on count line {reader.line_num}")
            rows.append(row)
    counts = pd.DataFrame(rows, columns=header).set_index("")
    require(counts.index.str.fullmatch(r"ENSG[0-9]{11}").all(), "Missing or malformed Ensembl feature identifier")
    for col in counts:
        # Keep integer-valued decimal/scientific notation exact as well. A
        # floating conversion could silently round a fractional count to an integer.
        plain = counts[col].str.fullmatch(r"[0-9]+")
        alternate = counts.loc[~plain, col]
        parsed = {}
        for token in alternate.unique():
            try:
                x = Decimal(token)
            except InvalidOperation as exc:
                raise ValueError(f"Invalid count token in library {col}: {token!r}") from exc
            require(x.is_finite() and 0 <= x <= np.iinfo(np.int64).max and x == x.to_integral_value(),
                    f"Invalid nonnegative integer count in library {col}: {token!r}")
            parsed[token] = str(int(x))
        if parsed:
            counts.loc[~plain, col] = alternate.map(parsed)
        counts[col] = counts[col].astype("int64")
    return counts


def marker_map(blob, panels, counts):
    fields = ["hgnc_id", "symbol", "ensembl_gene_id", "prev_symbol", "alias_symbol", "status"]
    hgnc = pd.read_csv(io.BytesIO(blob), sep="\t", usecols=fields, dtype=str, keep_default_na=False)
    hgnc = hgnc[hgnc.status == "Approved"]
    multiplicity = counts.index.value_counts()
    markers = {}
    for genes in panels.values():
        for gene in genes:
            matches = hgnc[hgnc.symbol == gene]
            route = "approved symbol"
            if matches.empty:
                aliases = pd.concat([hgnc[key].str.split("|", regex=False).explode()
                                     for key in ("prev_symbol", "alias_symbol")])
                matches = hgnc.loc[aliases[aliases == gene].index.unique()]
                route = "previous or alias symbol"
            candidates = matches[["hgnc_id", "symbol", "ensembl_gene_id"]].to_dict("records")
            entry = markers[gene] = {"lookup": route, "candidates": candidates}
            if len(candidates) != 1:
                entry.update(unavailable(f"Expected one HGNC match, found {len(candidates)}"))
                continue
            entry.update(candidates[0])
            n = entry["deposited_rows"] = int(multiplicity.get(entry["ensembl_gene_id"], 0))
            if n != 1:
                entry.update(unavailable(f"Expected one deposited feature, found {n}"))
            else:
                entry["status"] = "verified"
    return markers


def quality(counts):
    libraries = {}
    for col, series in counts.items():
        total = sum(map(int, series))
        libraries[col] = dict(total=total, nonzero_features=int(series.gt(0).sum()),
                              largest_gene_fraction=int(series.max()) / total if total else None,
                              top_ten_gene_fraction=sum(map(int, series.nlargest(10))) / total if total else None)
    return dict(features=len(counts), expected_features=62710, unique_features=counts.index.nunique(),
                duplicate_features=counts.index[counts.index.duplicated()].unique().tolist(),
                positive_in_every_library=int(counts.gt(0).all(axis=1).sum()), libraries=libraries)


def design_precision(design, n):
    ref = design["power_reference"]
    df, alpha, target = ref["df"], ref["alpha"], ref["target"]
    require(df == n - 1, "Paired design degrees of freedom do not match donor count")
    cutoff = float(stats.t.isf(alpha / 2, df))
    multiplier = float(stats.t.ppf((1 + design["confidence"]) / 2, df)) / math.sqrt(n)

    def power(d):
        ncp = d * math.sqrt(n)
        return float(stats.nct.cdf(-cutoff, df, ncp) + stats.nct.sf(cutoff, df, ncp))

    upper = 1.
    while power(upper) < target:
        upper *= 2
    dz = optimize.brentq(lambda d: power(d) - target, 0., upper)
    return dict(n_donors=n, df=df, alpha_two_sided=alpha, target_power=target, t_critical=cutoff,
                ci_halfwidth_per_paired_sd=multiplier, sd_at_halfwidth_delta=DELTA / multiplier,
                minimum_detectable_dz=dz, power_at_solved_dz=power(dz), largest_sd_for_delta_at_target=DELTA / dz,
                scope="Two-sided paired-t test against zero under normal differences; margin clearance is unmeasured.")


def median_ratios(counts, totals):
    # batch_194/measure.py, median_ratios: arithmetic median on the ratio scale.
    positive = counts.loc[counts.gt(0).all(axis=1)].to_numpy(dtype=float)
    require(len(positive) > 0, "No feature positive in all twelve libraries")
    medians = np.median(positive / stats.gmean(positive, axis=1)[:, None], axis=0)
    factors = medians / stats.gmean(medians)
    common = float(stats.gmean(totals.to_numpy(dtype=float)))
    denoms = pd.Series(common * factors, index=counts.columns)
    require(np.isfinite(denoms).all() and denoms.gt(0).all(), "Invalid median-ratio effective denominators")
    return denoms, dict(eligible_genes=len(positive), geometric_mean_library_total=common,
                        medians=dict(zip(counts.columns, medians.tolist())),
                        centered_factors=dict(zip(counts.columns, factors.tolist())),
                        effective_denominators=denoms.to_dict())


def magnitude(value):
    if value >= DELTA:
        return "material_increase"
    if value <= -DELTA:
        return "material_decrease"
    return "subthreshold"


def exact_magnitude(ratio, n):
    boundary = FOLD ** n
    if ratio >= boundary:
        return "material_increase"
    if ratio <= 1 / boundary:
        return "material_decrease"
    return "subthreshold"


def exact_change(ratio, n):
    """Log geometric mean ratio, preserving exact ties at 1 and 1.25^(+/-n)."""
    if ratio == 1:
        return 0.
    mag = max(ratio, 1 / ratio)
    delta = DELTA if mag == FOLD ** n else math.log1p(float(mag - 1)) / (n * math.log(2))
    return delta if ratio > 1 else -delta


def paired_interval(mean, sd, n, confidence):
    if not math.isfinite(sd) or sd == 0:
        return unavailable("Zero or nonfinite paired variance")
    se = sd / math.sqrt(n)
    half = float(stats.t.ppf((1 + confidence) / 2, n - 1)) * se
    low, high = mean - half, mean + half
    if not all(map(math.isfinite, (low, high))):
        return unavailable("Nonfinite paired interval bounds")
    if low >= DELTA:
        state = "supports_material_increase"
    elif high <= -DELTA:
        state = "supports_material_decrease"
    elif -DELTA < low and high < DELTA:
        state = "excludes_material_mean_change"
    else:
        state = "inconclusive"
    return dict(status="estimable", confidence=confidence, df=n - 1, se=se, bounds=[low, high], magnitude=state)


def point(changes, ratios, genes):
    if ratios is None:
        return math.fsum(changes) / len(changes)
    return exact_change(math.prod(ratios), len(changes) * genes)


def panel_result(genes, markers, counts, denoms, key, *, exact, matrix, confidence):
    report = {"registered_genes": genes, "markers": {}, "unavailable_genes": []}
    ids = [markers[g].get("ensembl_gene_id") for g in genes]
    usable, raw, levels, products = [], {}, {}, {}
    for gene, gid in zip(genes, ids):
        marker = markers[gene]
        if marker["status"] != "verified" or ids.count(gid) != 1:
            reason = marker.get("reason", "Registered markers map to the same feature")
            report["markers"][gene] = {**marker, **unavailable(reason)}
            report["unavailable_genes"].append(gene)
            continue
        usable.append(gene)
        raw[gene] = counts.loc[gid].to_dict()
        y = levels[gene] = np.log2(1. + CPM * counts.loc[gid].astype(float) / denoms).to_dict()
        ratios = []
        if exact:
            products[gene] = {c: Fraction(int(denoms[c]) + CPM * x, int(denoms[c])) for c, x in raw[gene].items()}
        pairs = {}
        for d, arms in key.items():
            c, m = (arms[a]["column"] for a in ARMS)
            change = y[m] - y[c]
            if exact:
                ratios.append(products[gene][m] / products[gene][c])
                change = exact_change(ratios[-1], 1)
            pairs[d] = dict(control=y[c], mimic=y[m], difference=change)
        report["markers"][gene] = dict(status="measured", hgnc_id=marker["hgnc_id"], approved_symbol=marker["symbol"],
                                       ensembl_gene_id=gid, counts_by_library=raw[gene], paired_levels=pairs,
                                       all_zero=not any(raw[gene].values()),
                                       mean_difference=point([p["difference"] for p in pairs.values()],
                                                             ratios if exact else None, 1))

    def paired_scores(names):
        donor_rows, ratios = {}, []
        for d, arms in key.items():
            c, m = (arms[a]["column"] for a in ARMS)
            control, mimic = (math.fsum(levels[g][col] for g in names) / len(names) for col in (c, m))
            change = mimic - control
            if exact:
                ratios.append(math.prod(products[g][m] / products[g][c] for g in names))
                change = exact_change(ratios[-1], len(names))
                category = exact_magnitude(ratios[-1], len(names))
            else:
                category = magnitude(change)
            detected = any(raw[g][c] or raw[g][m] for g in names)
            donor_rows[d] = dict(control=control, mimic=mimic, difference=change, detected=detected,
                                 magnitude=category, joint_label=category if detected else "undetected_both_arms")
        return donor_rows, ratios if exact else None

    if matrix and exact:
        deletions = report["leave_one_gene_out"] = {}
        for gene in genes:
            subset = [g for g in genes if g != gene]
            if any(g not in usable for g in subset):
                deletions[gene] = unavailable("Retained subset includes an unavailable marker")
            else:
                rows, ratios = paired_scores(subset)
                deletions[gene] = point([r["difference"] for r in rows.values()], ratios, len(subset))
    if report["unavailable_genes"]:
        report.update(unavailable("Incomplete registered panel; see unavailable_genes"))
        return report
    donors, ratios = paired_scores(genes)
    diffs = [row["difference"] for row in donors.values()]
    mean = point(diffs, ratios, len(genes))
    sd = 0. if len(set(diffs)) == 1 else float(np.std(diffs, ddof=1))
    interval = paired_interval(mean, sd, len(diffs), confidence)
    category = exact_magnitude(math.prod(ratios), len(diffs) * len(genes)) if exact else magnitude(mean)
    report.update(status="measured", donors=donors, n_donors=len(diffs), mean_difference=mean,
                  ratio_geometric_means_1_plus_normalized_counts=2 ** mean,
                  mean_control=math.fsum(r["control"] for r in donors.values()) / len(diffs),
                  mean_mimic=math.fsum(r["mimic"] for r in donors.values()) / len(diffs),
                  median_difference=float(np.median(diffs)), range_difference=[min(diffs), max(diffs)],
                  sd_difference=sd if math.isfinite(sd) else None, interval=interval,
                  n_by_sign={k: sum(int(np.sign(x)) == s for x in diffs)
                             for k, s in (("decrease", -1), ("zero", 0), ("increase", 1))},
                  magnitude=category, finite_archive="NEGATIVE" if category == "subthreshold" else "POSITIVE",
                  biological_detectability="detected" if any(r["detected"] for r in donors.values())
                  else "undetectable_in_all_libraries", omitted_donors=[])
    if matrix and exact:
        report["leave_one_donor_out"] = {
            d: point(diffs[:i] + diffs[i+1:], ratios[:i] + ratios[i+1:], len(genes)) for i, d in enumerate(donors)
        }
    return report


def decision(panel):
    if panel.get("status") != "measured":
        return dict(finite_archive="UNINTERPRETABLE", population="UNINTERPRETABLE",
                    reason=panel.get("reason", "Panel has no estimate"))
    ci = panel["interval"]
    return dict(finite_archive=panel["finite_archive"], magnitude=panel["magnitude"],
                mean_difference=panel["mean_difference"], population=ci.get("magnitude", "UNINTERPRETABLE"),
                interval=ci, biological_detectability=panel["biological_detectability"])


def joint_summary(panels, key):
    # Explicit unavailable/undetected cells preserve the denominator even
    # when a companion fails or a mathematically zero score is undetectable.
    donors = {}
    table = {myo: dict.fromkeys(BINS, 0) for myo in BINS}
    for d in key:
        components = {}
        for name, panel in panels.items():
            paired = panel.get("donors", {}).get(d)
            if paired is None:
                components[name] = dict(label="unavailable", reason=panel.get("reason", "No paired value"))
            else:
                components[name] = dict(label=paired["joint_label"], difference=paired["difference"])
        donors[d] = components
        table[components["myogenic"]["label"]][components["matrix"]["label"]] += 1
    return dict(donors=donors, myogenic_rows_by_matrix_columns=table,
                material_myogenic_decrease_by_matrix=table["material_decrease"])


def comparison(primary, sensitivity):
    if primary.get("status") != "measured" or sensitivity.get("status") != "measured":
        return unavailable("Both normalizations need an evaluable panel")
    donors = {}
    for d, p in primary["donors"].items():
        s = sensitivity["donors"][d]
        donors[d] = dict(change_in_difference=s["difference"] - p["difference"],
                         sign_changed=bool(np.sign(s["difference"]) != np.sign(p["difference"])),
                         label_changed=s["joint_label"] != p["joint_label"])
    return dict(status="measured", change_in_mean=sensitivity["mean_difference"] - primary["mean_difference"],
                mean_sign_changed=bool(np.sign(sensitivity["mean_difference"]) != np.sign(primary["mean_difference"])),
                practical_class_changed=sensitivity["magnitude"] != primary["magnitude"],
                finite_decision_changed=sensitivity["finite_archive"] != primary["finite_archive"],
                conditional_decision_changed=decision(primary)["population"] != decision(sensitivity)["population"],
                heterogeneity={k: {"total_cpm": primary[k], "median_ratio": sensitivity[k]} for k in
                               ("sd_difference", "median_difference", "range_difference", "n_by_sign")},
                donors=donors)


def characterize(root, result):
    design, source, blobs = inputs(root, result)
    result["design"] = design
    counts = count_table(blobs["counts"])
    qc = result["library_qc"] = quality(counts)
    result["design_precision"] = design_precision(design, len(design["pairs_control_then_mimic"]))
    markers = result["marker_mapping"] = marker_map(blobs["symbol_map"], design["panels"], counts)
    totals = pd.Series({c: v["total"] for c, v in qc["libraries"].items()})
    marker_ids = {m["ensembl_gene_id"] for m in markers.values() if m.get("ensembl_gene_id")}
    other_duplicates = set(qc["duplicate_features"]) - marker_ids
    require(not other_duplicates, f"Duplicated background Ensembl rows: {sorted(other_duplicates)}")
    # A registered marker missing/duplicated in the deposit affects its own
    # panel. Any unexplained table-size discrepancy is a shared integrity error.
    missing = marker_ids - set(counts.index)
    require(qc["features"] == qc["expected_features"] or
            qc["unique_features"] + len(missing) == qc["expected_features"],
            "Human feature inventory differs from source.md beyond identifiable missing registered markers")
    try:
        key = result["verified_pairs"] = sample_key(blobs["metadata"], source, design, counts.columns)
        require(totals.gt(0).all(), f"Nonpositive library totals: {totals.index[totals.le(0)].tolist()}")
    except ValueError:
        # Identifiable library-level readings survive a broken pair or a zero
        # denominator. No treatment effect or donor assignment is inferred here.
        result["unpaired_marker_counts_by_library"] = {
            g: counts.loc[m["ensembl_gene_id"]].to_dict() for g, m in markers.items() if m["status"] == "verified"
        }
        raise
    return design, counts, key, markers, totals


def analyze(result, path, design, counts, key, markers, totals):
    panels = design["panels"]
    for method in METHODS:
        run = result["analyses"][method]
        if method == "total_cpm":
            denoms = totals
            run["normalization"] = {"denominators": totals.to_dict(), "unit": "log2(1 + CPM)"}
        else:
            try:
                denoms, run["normalization"] = median_ratios(counts, totals)
            except Exception as exc:
                reason = result["errors"][method] = f"{type(exc).__name__}: {exc}"
                run.update(unavailable(reason), panels={name: unavailable(reason) for name in panels})
                run["H196A"] = decision(run["panels"][design["primary"]])
                run["joint"] = joint_summary(run["panels"], key)
                persist(path, result)
                continue

        for name, genes in panels.items():
            try:
                panel = panel_result(genes, markers, counts, denoms, key, exact=method == "total_cpm",
                                     matrix=name == design["primary"], confidence=design["confidence"])
            except Exception as exc:
                panel = unavailable(f"{type(exc).__name__}: {exc}")
            run["panels"][name] = panel
            if panel["status"] != "measured":
                result["errors"][f"{method}/{name}"] = panel["reason"]
            if name == design["primary"]:
                run["H196A"] = decision(panel)
            persist(path, result)
        run["joint"] = joint_summary(run["panels"], key)
        statuses = [p["status"] for p in run["panels"].values()]
        if all(status != "measured" for status in statuses):
            run["status"] = "UNINTERPRETABLE"
        elif any(p.get("interval", {}).get("status") != "estimable" for p in run["panels"].values()):
            run["status"] = "partial"
        else:
            run["status"] = "completed"
        persist(path, result)
    p, s = (result["analyses"][m]["panels"] for m in METHODS)
    result["normalization_comparison"] = {name: comparison(p[name], s[name]) for name in panels}


def main():
    root = Path(os.environ.get("MUSCLE196_ROOT") or Path.cwd()).resolve(strict=True)
    out, native = native_paths(root)
    path, checkpoint = out / "results.json", out / "qc_before_effects.json"
    program = Path(__file__).resolve(strict=True)
    result = dict(experiment=EXP, hypothesis="H196A", registration=PIN, started_utc=utc(), status="running",
                  root=str(root), output=str(path), files={}, program=str(program),
                  script_sha256=hashlib.sha256(program.read_bytes()).hexdigest(),
                  environment=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                                   scipy=scipy.__version__, pyyaml=yaml.__version__, platform=platform.platform(),
                                   device="local CPU", gpu_used=None, cuda_used=None, deterministic=True, seeds=[],
                                   cpu_affinity=sorted(os.sched_getaffinity(0)), command=shlex.join(sys.orig_argv),
                                   thread_limits={k: os.getenv(k) for k in
                                                  ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                                   **native),
                  delta=DELTA, confidence_scope="One primary matrix endpoint. Companion intervals are pointwise "
                  "descriptions; gene changes, deletions and sensitivity comparisons are descriptive.",
                  contrast="Day-5 miR-339-5p mimic minus day-5 negative control in the same donor.",
                  interpretation_limits=[
                      "Six donors. A paired-t interval assumes independent preparations and approximately normal "
                      "differences; six differences give limited evidence about that distribution.",
                      "Controls have odd library IDs, mimics even. Processing order, randomization and individual "
                      "age/sex assignments are unknown; an arm-specific handling effect cannot be separated.",
                      "Relative RNA abundance can change with library composition or cell-state mixture. "
                      "Matrix and cytokine RNA do not measure net proteolysis, fibrosis or inflammation.",
                      "The published myogenic direction was known at registration. Fusion, proliferation and tissue "
                      "repair have no verified individual cross-assay linkage. No older-adult inference.",
                      "Practical margin has no clinical calibration. No project-wide multiplicity control."],
                  analyses={m: dict(status="pending", panels={}) for m in METHODS}, errors={})
    # Reserve the result file exclusively even if two processes reach the same output.
    with path.open("x") as f:
        json.dump({EXP: result}, f, allow_nan=False)
    try:
        design, counts, key, markers, totals = characterize(root, result)
        # This retained NAS artifact has no marker expression or contrasts. Its
        # successful publication precedes the first call that can compute an effect.
        result["qc_checkpoint"] = {"status": "completed", "utc": utc(), "path": str(checkpoint)}
        persist(checkpoint, {k: result[k] for k in ("experiment", "registration", "script_sha256", "environment",
                "files", "design", "verified_pairs", "marker_mapping", "library_qc", "design_precision", "qc_checkpoint")})
        result["qc_checkpoint"]["sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        persist(path, result)
    except Exception as exc:
        reason = result["errors"]["before_effects"] = f"{type(exc).__name__}: {exc}"
        result["qc_checkpoint"] = unavailable(reason)
        for run in result["analyses"].values():
            run.update(unavailable(reason), panels={k: unavailable(reason) for k in ("matrix", "cytokine", "myogenic")},
                       H196A=decision(unavailable(reason)))
        result["status"] = "failed"
    else:
        analyze(result, path, design, counts, key, markers, totals)
        states = [a["status"] for a in result["analyses"].values()]
        result["status"] = ("completed" if all(s == "completed" for s in states) else
                            "failed" if all(s == "UNINTERPRETABLE" for s in states) else "partial")
    result["decision"] = result["analyses"]["total_cpm"]["H196A"]
    result["sensitivity_decision"] = result["analyses"]["median_ratio"]["H196A"]
    result["finished_utc"] = utc()
    persist(path, result)
    print(f"{EXP} {result['status']} {path}", flush=True)
    return int(bool(result["errors"]))


if __name__ == "__main__":
    sys.exit(main())
