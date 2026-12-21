"""Registered H194A measurement. Run on local CPU via the audited dispatcher.

The registration fixes every scientific parameter. As in batch 193, integer
counts permit exact comparisons of products of (1 + CPM) on the primary scale.
No phenotype pairing, gene selection, stochastic fit, or imputation is used.
"""
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import platform
import shlex
import statistics
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import scipy
from scipy import optimize, stats


EXP = "exp_194_nfix"
BATCH = Path("experiments/batch_194")
NAS = Path("<DATA_ROOT>")
PIN = "b19129649dc032c3eda03ba874911ac35ef797aa"
DOCS = {
    "brief.md": "306f91cf09383ef6f7d2ff6ad43acc9becb2f5fc3bbf6159db976a2e6923f508",
    "design.yaml": "0f0576a8210bda8fccf05dd212b896650e152d67ef66282e1c967de69f0a525a",
    "inputs.json": "c8f73bb524315c9200f195c24e843804a5fcb058397718090fc521a170fd5532",
}
RAW = "GSE305570_Data_Preprocess.raw.txt.gz"
SHORT = "GSE305570_Data_Preprocess.count.txt.gz"
SOFT = "GSE305570_family.soft.gz"
RUNINFO = "PRJNA1305512_RunInfo.csv"
FOLD = Fraction(5, 4)
MARGIN = math.log2(FOLD)
ALPHA, POWER = 0.05, 0.80  # brief.md, Characterization, precision and robustness
GROUPS = {
    "chemokine_cytokine": ("CCL2", "CXCL1", "CXCL2", "CXCL3", "CXCL6", "IL6", "CXCL8"),
    "matrix_remodelling": ("SERPINE1", "MMP1", "MMP3", "PLAU", "PLAUR"),
}
PANEL = GROUPS["chemokine_cytokine"] + GROUPS["matrix_remodelling"]
# Registered source_primary.md -> source_inventory/results.json, tables.raw.panel_ids.
# The companion identity is HGNC:4223, https://www.ensembl.org/id/ENSG00000138379 .
GENES = {
    "CCL2": "ENSG00000108691", "CXCL1": "ENSG00000163739", "CXCL2": "ENSG00000081041",
    "CXCL3": "ENSG00000163734", "CXCL6": "ENSG00000124875", "IL6": "ENSG00000136244",
    "CXCL8": "ENSG00000169429", "SERPINE1": "ENSG00000106366", "MMP1": "ENSG00000196611",
    "MMP3": "ENSG00000149968", "PLAU": "ENSG00000122861", "PLAUR": "ENSG00000011422",
    "NFIX": "ENSG00000008441", "MSTN": "ENSG00000138379",
}


class Library(NamedTuple):
    gsm: str
    arm: str
    replicate: int
    library: str
    sample_name: str
    biosample: str
    experiment: str
    run: str


# source_primary.md six-row crosswalk, with the explicit BioSample joins from SOFT/RunInfo.
SAMPLES = {
    "NC1": Library("GSM9179599", "siCtrl", 1, "Sample1", "Con_Nr1", "SAMN50608315", "SRX30098995", "SRR34980203"),
    "NC2": Library("GSM9179600", "siCtrl", 2, "Sample2", "Con_Nr2", "SAMN50608312", "SRX30098996", "SRR34980202"),
    "NC3": Library("GSM9179601", "siCtrl", 3, "Sample3", "Con_Nr3", "SAMN50608314", "SRX30098997", "SRR34980201"),
    "NFIX1": Library("GSM9179602", "siNFIX", 1, "Sample4", "NFIX_Sr1", "SAMN50608316", "SRX30098998", "SRR34980200"),
    "NFIX2": Library("GSM9179603", "siNFIX", 2, "Sample5", "NFIX_Sr2", "SAMN50608313", "SRX30098999", "SRR34980199"),
    "NFIX3": Library("GSM9179604", "siNFIX", 3, "Sample6", "NFIX_Sr3", "SAMN50608311", "SRX30099000", "SRR34980198"),
}
COLS = list(SAMPLES)
CTRL = tuple(c for c in COLS if SAMPLES[c].arm == "siCtrl")
NFIX = tuple(c for c in COLS if SAMPLES[c].arm == "siNFIX")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def nas_mount(path):
    # A path prefix alone also matches the local directory underneath an absent mount.
    mount = subprocess.check_output(
        ["findmnt", "--noheadings", "--raw", "--target", str(path), "--output", "TARGET,FSTYPE"],
        text=True).splitlines()
    require(path.is_relative_to(NAS) and f"{NAS} cifs" in mount,
            f"Expected the mounted CIFS NAS for {path}, found {mount}")


def checked(errors, key, function, *args):
    try:
        return function(*args)
    except Exception as exc:
        errors[key] = f"{type(exc).__name__}: {exc}"
        return None


def read_sources(root, data_root, result):
    documents = {}
    for name, expected in DOCS.items():
        content = (root / BATCH / name).read_bytes()
        actual = result["registration_sha256"][name] = digest(content)
        require(actual == expected, f"Registration mismatch for {name}: expected {expected}, found {actual}")
        documents[name] = content

    def read_source(entry):
        record = {"path": entry["path"], "expected_sha256": entry["sha256"], "sha256": None}
        result["inputs"][Path(entry["path"]).name] = record
        path = (root / entry["path"]).resolve(strict=True)
        require(path.is_relative_to(data_root), f"Source outside project NAS data: {path}")
        nas_mount(path)
        content = path.read_bytes()
        record.update(resolved_path=str(path), sha256=digest(content), bytes=len(content))
        require(record["sha256"] == entry["sha256"], f"Source digest mismatch for {path}")
        return content

    sources = {}
    for entry in json.loads(documents["inputs.json"]):
        name = Path(entry["path"]).name
        sources[name] = checked(result["errors"], name, read_source, entry)
    return sources


def sample_inventory(soft, runinfo):
    records = {}
    current = None
    for line in gzip.decompress(soft).decode().splitlines():
        if line.startswith("^"):
            current = None
            if line.startswith("^SAMPLE = "):
                gsm = line.removeprefix("^SAMPLE = ")
                require(gsm not in records, f"Duplicate SOFT accession {gsm}")
                current = records[gsm] = defaultdict(list)
        elif current is not None and line.startswith("!Sample_"):
            field, value = line.removeprefix("!Sample_").split(" = ", 1)
            current[field].append(value)
    require(set(records) == {s.gsm for s in SAMPLES.values()}, "SOFT sample roster differs from registration")
    runs = list(csv.DictReader(io.StringIO(runinfo.decode("utf-8-sig"))))
    by_biosample = {r["BioSample"]: r for r in runs}
    require(len(runs) == len(by_biosample) == len(SAMPLES), "RunInfo must have one run per BioSample")
    inventory = {}
    for col, sample in SAMPLES.items():
        rec = records[sample.gsm]
        title = f"human immortalized skeletal muscle cell, {sample.arm}, rep{sample.replicate}"
        for key, value in {"geo_accession": sample.gsm, "series_id": "GSE305570", "title": title,
                           "organism_ch1": "Homo sapiens", "description": f"Library name: {sample.library}"}.items():
            require(rec[key] == [value], f"{col}: SOFT {key} differs: {rec[key]}")
        require("cell type: myoblast" in rec["characteristics_ch1"], f"{col}: wrong cell type")
        relations = {"BioSample": f"BioSample: https://www.ncbi.nlm.nih.gov/biosample/{sample.biosample}",
                     "SRA": f"SRA: https://www.ncbi.nlm.nih.gov/sra?term={sample.experiment}"}
        for field, expected in relations.items():
            require([r for r in rec["relation"] if r.startswith(field + ":")] == [expected],
                    f"{col}: ambiguous or inconsistent SOFT {field}")
        r = by_biosample[sample.biosample]
        for key, value in {"Run": sample.run, "Experiment": sample.experiment, "LibraryName": sample.library,
                           "SampleName": sample.sample_name, "BioProject": "PRJNA1305512",
                           "ScientificName": "Homo sapiens"}.items():
            require(r[key] == value, f"{col}: RunInfo {key} differs: {r[key]}")
        inventory[col] = dict(sample._asdict(), title=title, soft_relations=rec["relation"])
    return inventory


def count_table(data, expected_rows):
    with gzip.open(io.BytesIO(data), "rt", newline="") as reader:
        rows = csv.reader(reader, delimiter="\t")
        header = next(rows)
        require(header[:2] == ["ensembleID", "gene"] and len(header) == 2 + len(COLS)
                and set(header[2:]) == set(COLS), f"Wrong or duplicate gene/sample columns: {header}")
        records = []
        for row in rows:
            require(len(row) == len(header), f"Wrong field count at line {rows.line_num}")
            records.append(row)
    require(len(records) == expected_rows, f"Expected {expected_rows} rows, found {len(records)}")
    table = pd.DataFrame(records, columns=header).set_index("ensembleID", verify_integrity=True)
    require(table.index.str.fullmatch(r"ENSG[0-9]{11}").all(), "Missing or malformed Ensembl row ID")
    for col in COLS:
        valid = table[col].str.fullmatch(r"[0-9]+")
        require(valid.all(), f"{col}: missing or invalid nonnegative integer counts at {table.index[~valid][:5].tolist()}")
        table[col] = table[col].astype("int64")
    return table


def library_qc(table):
    counts = table[COLS]
    by_library = {}
    for col in COLS:
        values = counts[col]
        total = sum(map(int, values))
        zeros = int(values.eq(0).sum())
        by_library[col] = dict(library_total=total, detected_genes=len(table) - zeros, zero_counts=zeros,
                               zero_fraction=zeros / len(table), largest_gene_count=int(values.max()),
                               largest_gene_fraction=int(values.max()) / total if total else None,
                               missing_counts=0)
    symbol_sizes = table["gene"].value_counts()
    return dict(gene_rows=len(table), unique_ensembl_ids=len(table.index.unique()), sample_columns=COLS,
                missing_symbols=int(table["gene"].eq("").sum()), duplicated_symbols=int((symbol_sizes > 1).sum()),
                detected_in_any=int(counts.gt(0).any(axis=1).sum()), by_library=by_library)


def library_correlations(table):
    counts = table[COLS]
    detected = counts.loc[counts.gt(0).any(axis=1)]
    corr = detected.corr(method="spearman")
    return dict(genes=len(detected), scale="raw counts, genes positive in at least one library; average tied ranks",
                undefined_for=[c for c in COLS if detected[c].nunique() < 2],
                rho={c: {k: None if pd.isna(v) else float(v) for k, v in corr[c].items()} for c in COLS})


def table_overlap(raw, short):
    shared = raw.index.intersection(short.index)
    large, small = raw.loc[shared], short.loc[shared]
    diff = large[COLS].ne(small[COLS])
    symbol_diff = large["gene"].ne(small["gene"])
    return dict(raw_rows=len(raw), short_rows=len(short), shared_ids=len(shared),
                only_raw=len(raw) - len(shared), only_short=short.index.difference(raw.index).tolist(),
                symbol_mismatch_ids=shared[symbol_diff].tolist(), exact_count_rows=int((~diff.any(axis=1)).sum()),
                mismatching_rows=int(diff.any(axis=1).sum()), mismatching_cells=int(diff.sum().sum()),
                mismatching_cells_by_library=diff.sum().to_dict(),
                all_short_rows_match_exactly=bool(len(shared) == len(short) and not symbol_diff.any()
                                                   and not diff.any().any()))


def target_row(raw, symbol):
    ids = raw.index[raw["gene"].eq(symbol)].tolist()
    require(ids == [GENES[symbol]], f"{symbol}: expected unique {GENES[symbol]}, found {ids}")
    return raw.loc[ids[0], COLS].astype("int64")


class Scores(NamedTuple):
    values: dict
    products: dict | None
    genes: int


def scores_on_scale(counts, names, denominators, exact):
    rows = counts.loc[list(names), COLS]
    cpm = rows.div(denominators, axis="columns") * 1_000_000
    values = np.log2(1.0 + cpm).mean(axis=0).to_dict()
    products = None
    if exact:
        products = {}
        for col in COLS:
            total = int(denominators[col])
            products[col] = math.prod(Fraction(total + 1_000_000 * int(n), total) for n in rows[col])
    return Scores(values, products, len(names))


def product_ratio(scores, ctrl, treated):
    # Raise each arm product to put means on one common exponent, even for 2 vs 3.
    n = math.lcm(len(ctrl), len(treated))
    products = scores.products
    ratio = (math.prod(products[c] for c in treated) ** (n // len(treated))
             / math.prod(products[c] for c in ctrl) ** (n // len(ctrl)))
    return ratio, n * scores.genes


def point(scores, ctrl=CTRL, treated=NFIX):
    delta = statistics.fmean(scores.values[c] for c in treated) - statistics.fmean(scores.values[c] for c in ctrl)
    if scores.products is None:
        return dict(delta=delta, sign=int(np.sign(delta)), at_or_above_m=delta >= MARGIN,
                    at_or_below_minus_m=delta <= -MARGIN)
    ratio, exponent = product_ratio(scores, ctrl, treated)
    threshold = FOLD ** exponent
    # Avoid cancellation at zero and explicitly preserve exact boundary equalities.
    if Fraction(1, 2) <= ratio <= 2:
        delta = math.log1p(float(ratio - 1)) / (exponent * math.log(2))
    if ratio == threshold:
        delta = MARGIN
    if ratio == 1 / threshold:
        delta = -MARGIN
    return dict(delta=delta, sign=(ratio > 1) - (ratio < 1), at_or_above_m=ratio >= threshold,
                at_or_below_minus_m=ratio <= 1 / threshold)


def welch(arms, delta):
    terms = [a["sd"] ** 2 / a["n"] for a in arms.values()]
    variance = sum(terms)
    se = math.sqrt(variance)
    if not se:
        return dict(status="UNASSESSABLE", reason="Zero Welch standard error", se=se, df=None, ci95=None)
    df = variance ** 2 / sum(term ** 2 / (a["n"] - 1) for term, a in zip(terms, arms.values()))
    critical = float(stats.t.ppf(1 - ALPHA / 2, df))
    lower, upper = delta - critical * se, delta + critical * se
    require(all(map(math.isfinite, (df, lower, upper))), "Nonfinite Welch interval")
    return dict(status="estimable", se=se, df=df, t_critical=critical, ci95=[lower, upper],
                material_rise="supported" if lower >= MARGIN else "excluded" if upper < MARGIN else "inconclusive",
                material_fall=upper <= -MARGIN, inside_practical_band=lower > -MARGIN and upper < MARGIN)


def contrast(scores, errors, scope):
    arms = {}
    for name, columns in (("siCtrl", CTRL), ("siNFIX", NFIX)):
        values = [scores.values[c] for c in columns]
        sd = statistics.stdev(values)
        if scores.products is not None and len({scores.products[c] for c in columns}) == 1:
            sd = 0.0  # Equal exact products mean identical log scores, even if summation rounded differently.
        arms[name] = dict(n=len(values), mean=statistics.fmean(values), sd=sd)
    observed = point(scores)
    interval = checked(errors, scope + "/welch", welch, arms, observed["delta"])
    return dict(status="estimable", values=scores.values, arms=arms, **observed,
                ratio_geometric_means_1_plus_cpm=2 ** observed["delta"],
                welch=interval or dict(status="UNASSESSABLE", reason=errors[scope + "/welch"], ci95=None))


def panel_report(scores, errors, scope):
    result = contrast(scores, errors, scope)
    result["decision"] = "POSITIVE" if result["at_or_above_m"] else "NEGATIVE"
    result["finite_H194A"] = "meets_predicted_magnitude" if result["at_or_above_m"] else "fails_predicted_magnitude"
    return result


def engagement_report(scores, errors, scope):
    result = contrast(scores, errors, scope)
    interval = result["welch"]["ci95"]
    result.update(observed_engagement=result["at_or_below_minus_m"],
                  upper95_meets_minus_m=None if interval is None else interval[1] <= -MARGIN)
    return result


def sensitivity(estimate, baseline):
    if baseline is None or baseline.get("status") != "estimable":
        return dict(delta_minus_primary=None, sign_changed=None, crosses_plus_m=None, crosses_minus_m=None)
    return dict(delta_minus_primary=estimate["delta"] - baseline["delta"],
                sign_changed=estimate["sign"] != baseline["sign"],
                crosses_plus_m=estimate["at_or_above_m"] != baseline["at_or_above_m"],
                crosses_minus_m=estimate["at_or_below_minus_m"] != baseline["at_or_below_minus_m"])


def permutation_reference(scores):
    # An assignment and its complement have exactly equal absolute effects.
    # Products compare |Delta| including all additional ties without a floating tolerance.
    observed, _ = product_ratio(scores, CTRL, NFIX)
    threshold = max(observed, 1 / observed)
    assignments = []
    for treated in itertools.combinations(COLS, len(NFIX)):
        ctrl = tuple(c for c in COLS if c not in treated)
        ratio, _ = product_ratio(scores, ctrl, treated)
        absolute = max(ratio, 1 / ratio)
        assignments.append(dict(siNFIX=treated, delta=point(scores, ctrl, treated)["delta"],
                                tied=absolute == threshold, in_tail=absolute >= threshold))
    n = len(assignments)
    tail = sum(item["in_tail"] for item in assignments)
    return dict(assignments=assignments, total=n, tail_count=tail, tail_fraction=tail / n,
                tied_count=sum(item["tied"] for item in assignments),
                minimum_without_extra_ties=dict(numerator=2, denominator=n, fraction=2 / n),
                scope="Exchangeability reference only; random assignment is unverified.")


def design_precision():
    n0, n1 = len(CTRL), len(NFIX)
    df = n0 + n1 - 2
    critical = float(stats.t.ppf(1 - ALPHA / 2, df))
    scale = math.sqrt(1 / n0 + 1 / n1)

    def power(d):
        ncp = d / scale
        return float(stats.nct.sf(critical, df, ncp) + stats.nct.cdf(-critical, df, ncp))

    upper = 1.0
    while power(upper) < POWER:
        upper *= 2
    d = optimize.brentq(lambda x: power(x) - POWER, 0, upper)
    return dict(n_ctrl=n0, n_siNFIX=n1, alpha_two_sided=ALPHA, target_power=POWER, df=df,
                t_critical=critical, standardized_MDE=d, achieved_power=power(d),
                equal_sd_halfwidth_multiplier=critical * scale, sd_for_halfwidth_m=MARGIN / (critical * scale),
                scope="Equal-variance normal design reference for a departure from zero; biological SD unknown.")


def median_ratios(raw, totals):
    values = raw[COLS].to_numpy(dtype=np.float64)
    positive = values[(values > 0).all(axis=1)]
    require(len(positive) > 0, "No full-table genes positive in all six libraries")
    # batch_193/measure.py:median_ratio; batch 194 additionally fixes gmean(factors) at one.
    raw_factors = np.median(positive / stats.gmean(positive, axis=1)[:, None], axis=0)
    factors = raw_factors / stats.gmean(raw_factors)
    ref_total = float(stats.gmean(totals.to_numpy(dtype=float)))
    denoms = pd.Series(factors * ref_total, index=COLS)
    require(np.isfinite(denoms).all() and (denoms > 0).all(), "Invalid median-of-ratios effective totals")
    return dict(eligible_genes=len(positive), geometric_mean_library_total=ref_total,
                medians=dict(zip(COLS, raw_factors.tolist())), centered_factors=dict(zip(COLS, factors.tolist())),
                effective_denominators=denoms.to_dict())


def decomposition(contributions, baseline):
    sums = {group: math.fsum(contributions[g] for g in genes) if all(g in contributions for g in genes) else None
            for group, genes in GROUPS.items()}
    combined = math.fsum(sums.values()) if None not in sums.values() else None
    residual = None
    if combined is not None and baseline is not None:
        residual = combined - baseline["delta"]
        # Roundoff check for a linear identity on the log scale, never a decision tolerance.
        scale = max(1, *map(abs, baseline["values"].values()))
        require(abs(residual) <= 32 * math.ulp(float(scale)), f"Component sums fail reconstruction: {residual}")
    return dict(per_gene_delta_over_12=contributions, signed_sums=sums, reconstructed_delta=combined,
                reconstruction_residual=residual)


def persist(path, result):
    temporary = path.with_name(".results.json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump({EXP: result}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def measure(root, data_root, path, result):
    errors = result["errors"]
    sources = read_sources(root, data_root, result)
    result["design_precision"] = checked(errors, "design_precision", design_precision)
    inventory = None
    if sources[SOFT] is not None and sources[RUNINFO] is not None:
        inventory = checked(errors, "sample_mapping", sample_inventory, sources[SOFT], sources[RUNINFO])
    result["verified_samples"] = inventory
    raw = checked(errors, "raw_table", count_table, sources[RAW], 42_361) if sources[RAW] is not None else None
    short = checked(errors, "short_table", count_table, sources[SHORT], 16_013) if sources[SHORT] is not None else None
    qc = result["characterization"]
    if short is not None:
        qc["short_table"] = checked(errors, "short_table_qc", library_qc, short)
    if raw is None:
        return
    qc["raw_table"] = library_qc(raw)
    qc["spearman"] = checked(errors, "spearman", library_correlations, raw)
    if short is not None:
        qc["short_vs_raw"] = checked(errors, "short_vs_raw", table_overlap, raw, short)

    totals = pd.Series({c: qc["raw_table"]["by_library"][c]["library_total"] for c in COLS})
    valid_rows = {}
    for gene in GENES:
        row = checked(errors, f"identity/{gene}", target_row, raw, gene)
        if row is not None:
            valid_rows[gene] = row
            result["genes"][gene] = dict(ensembl_id=GENES[gene], counts=row.to_dict())
    persist(path, result)
    require((totals > 0).all(), f"Nonpositive full library total for {totals.index[totals <= 0].tolist()}")
    counts = pd.DataFrame.from_dict(valid_rows, orient="index", columns=COLS)
    for gene, record in result["genes"].items():
        cpm = counts.loc[gene].div(totals) * 1_000_000
        record.update(cpm=cpm.to_dict(), log2_1_plus_cpm=np.log2(1.0 + cpm).to_dict())
    norm = result["median_of_ratios"] = checked(errors, "median_of_ratios", median_ratios, raw, totals)
    if inventory is None:
        return  # Raw QC and anonymous per-column expression survive an ambiguous treatment map.

    def score(names, denominators=totals, exact=True):
        return scores_on_scale(counts, names, denominators, exact)

    def endpoint(label, names, report, denominators, exact):
        unavailable = [g for g in names if g not in valid_rows]
        if unavailable:
            return dict(status="UNINTERPRETABLE", missing_or_ambiguous=unavailable)
        estimate = checked(errors, label, lambda: report(score(names, denominators, exact), errors, label))
        return estimate if estimate is not None else dict(status="UNINTERPRETABLE", reason=errors[label])

    result["primary"] = endpoint("primary", PANEL, panel_report, totals, True)
    baseline = result["primary"] if result["primary"]["status"] == "estimable" else None
    result["NFIX"] = endpoint("NFIX", ["NFIX"], engagement_report, totals, True)
    if result["NFIX"]["status"] == "estimable":
        result["attribution"] = ("Observed RNA engagement; reagent specificity remains unverified."
                                 if result["NFIX"]["observed_engagement"]
                                 else "Inadequate observed RNA engagement; decline NFIX-specific attribution.")
    persist(path, result)

    result["MSTN"] = endpoint("MSTN", ["MSTN"], contrast, totals, True)
    contributions = {}
    for gene in PANEL:
        if gene in valid_rows:
            effect = checked(errors, "component/" + gene, lambda: point(score([gene])))
            if effect is not None:
                result["genes"][gene]["delta"] = effect["delta"]
                contributions[gene] = effect["delta"] / len(PANEL)
    result["decomposition"] = checked(errors, "decomposition", decomposition, contributions, baseline)
    primary_scores = checked(errors, "panel_scores", score, PANEL) if all(g in valid_rows for g in PANEL) else None
    if primary_scores is not None:
        result["exchangeability"] = checked(errors, "exchangeability", permutation_reference, primary_scores)
        for col in COLS:
            effect = checked(errors, "omit_culture/" + col, point, primary_scores,
                             tuple(c for c in CTRL if c != col), tuple(c for c in NFIX if c != col))
            if effect is not None:
                result["leave_one_culture_out"][col] = {**effect, **sensitivity(effect, baseline)}
    for gene in PANEL:
        kept = [g for g in PANEL if g != gene]
        if all(g in valid_rows for g in kept):
            effect = checked(errors, "omit_gene/" + gene, lambda: point(score(kept)))
            if effect is not None:
                result["leave_one_gene_out"][gene] = {**effect, **sensitivity(effect, baseline)}
    persist(path, result)

    if norm is not None:
        denoms = pd.Series(norm["effective_denominators"])
        for label, names, report in (("panel", PANEL, panel_report), ("NFIX", ["NFIX"], engagement_report)):
            estimate = endpoint("median_of_ratios/" + label, names, report, denoms, False)
            if estimate["status"] == "estimable":
                reference = baseline if label == "panel" else result["NFIX"]
                estimate.update(sensitivity(estimate, reference))
                flag = estimate["crosses_plus_m"]
                if label == "NFIX" and flag is not None:
                    flag = flag or estimate["crosses_minus_m"]
                estimate["denominator_sensitive"] = flag
            norm[label] = estimate


def main():
    root_arg = Path(os.environ["MUSCLE194_ROOT"])
    out_arg = Path(os.environ["MUSCLE194_OUTPUT"])
    require(root_arg.is_absolute() and out_arg.is_absolute(), "Both MUSCLE194 paths must be absolute")
    root, out = root_arg.resolve(strict=True), out_arg.resolve(strict=True)
    top = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True).strip()
    require(root == Path(top).resolve(), "MUSCLE194_ROOT must identify the repository root")
    data_root = (root / "data").resolve(strict=True)
    nas_mount(data_root)
    nas_mount(out)
    require(out.is_relative_to(data_root) and len(out.relative_to(data_root).parts) >= 3
            and out.parts[-2:] == BATCH.parts and out.is_dir() and not any(out.iterdir()),
            "Expected a fresh empty NAS attempt/experiments/batch_194 directory under project data")
    path = out / "results.json"
    program = Path(__file__).resolve(strict=True)
    unavailable = dict(status="UNINTERPRETABLE", reason="Required verified inputs unavailable; see errors.")
    result = dict(
        experiment=EXP, hypothesis="H194A", status="started", errors={}, registration_commit=PIN,
        registration_sha256={}, inputs={}, program=str(program), script_sha256=digest(program.read_bytes()),
        root=str(root), output=str(path), repository_head=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        environment=dict(python=sys.version, executable=sys.executable, numpy=np.__version__, pandas=pd.__version__,
                         scipy=scipy.__version__, platform=platform.platform(), architecture=platform.machine(),
                         provider="local", device="CPU", gpu_used=None, cuda_used=None,
                         command=shlex.join(sys.orig_argv), seeds_used=[], deterministic=True),
        design=dict(source=f"{PIN}:{BATCH}/brief.md and design.yaml", primary_table=RAW, panel=PANEL,
                    groups=GROUPS, line="iCell-0086a", culture="proliferating, 36 h", independent_unit="culture",
                    contrast="siNFIX minus siCtrl, unpaired", verified_rna_fusion_pairs=0,
                    normalization="log2(1 + 10^6 * count / full library total); unweighted panel mean",
                    margin=MARGIN, margin_ratio=float(FOLD), reference="pointwise two-sided Welch 95% CI",
                    primary_contrasts=1, gene_wise_tests=0, scope="Outcome-informed secondary analysis, one line."),
        characterization=dict(short_table=None, raw_table=None, spearman=None, short_vs_raw=None,
                              gaps=["Randomization, laboratory block, run order, donor age and annotation release unverified.",
                                    "FASTQ quality, per-cell absolute abundance, cell composition and RNA–fusion pairing unavailable.",
                                    "Three cultures per arm cannot validate repeat-culture normality or independence."]),
        genes={}, primary=unavailable.copy(), NFIX=unavailable.copy(), MSTN=unavailable.copy(),
        attribution="Unverified RNA engagement; decline NFIX-specific attribution.",
        exchangeability=None, decomposition=None, median_of_ratios=None, leave_one_gene_out={}, leave_one_culture_out={})
    # Exclusive creation gives one runner ownership even if two see the same empty attempt.
    with path.open("x", encoding="utf-8") as stream:
        json.dump({EXP: result}, stream, allow_nan=False)
    try:
        repo_digest = result["repository_program_sha256"] = digest((root / BATCH / "measure.py").read_bytes())
        require(repo_digest == result["script_sha256"], "Executed program differs from repository source")
        measure(root, data_root, path, result)
    except Exception as exc:
        result["errors"]["execution"] = f"{type(exc).__name__}: {exc}"
    result["status"] = "incomplete" if result["errors"] else "completed"
    persist(path, result)
    print(f"{EXP} {result['status']} {path}", flush=True)
    return int(bool(result["errors"]))


if __name__ == "__main__":
    sys.exit(main())
