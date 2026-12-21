r"""The local adapter inherits the ledger environment and working directory. It does
not forward --output-dir to the script. As in batch 146, the ledger selects
both the mode and the matching results.json. Smoke reads real primary inputs.
Dependencies: Linux CIFS, Git, Python >=3.11, PyYAML and openpyxl (workbook only).
The scan is deterministic, streams the regional files, and uses no resampling.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
from collections import defaultdict
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import NormalDist
from tempfile import NamedTemporaryFile

ROOT = Path(os.environ.get("MARVIN_PROJECT_DIR") or Path.cwd()).resolve()
BATCH = "experiments/batch_147"
PIN = "8fe313c886e8d327ae02f9952c25f97a1aa4b042"
EXP = "exp_147_fusion_eqtl"
NAS = Path("<DATA_ROOT>")
ARCHIVE = "eqtl_permute.tar.gz"
BOOK = "supplementary_tables.xlsx"
ANCHORS = {"JUNB": "gene", "CEBPB": "CEBPB-ensembl.json"}
REGIONS = {"JUNB": "QTD000281.chr19.11790000-13795000.tsv.gz",
           "CEBPB": "QTD000281.chr20.48500000-52000000.tsv.gz"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def destination():
    dev = NAS.stat().st_dev  # Trigger autofs, then require its actual backing mount.
    mounts = (s.split() for s in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == f"{os.major(dev)}:{os.minor(dev)}" and m[4] == str(NAS)
                and m[m.index("-") + 1] == "cifs" for m in mounts), f"{NAS} requires a mounted CIFS share")
    storage = (ROOT / "data/runs/iteration_147").resolve(strict=True)
    ledger = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve(strict=True)
    require(storage.is_relative_to(NAS) and storage.stat().st_dev == dev and ledger.parent == storage
            and ledger.name in {"production", "smoke"}, "Expected the iteration_147 production or smoke ledger")
    out = ledger / BATCH
    require(out.resolve(strict=True) == out and out.stat().st_dev == dev, f"Invalid output directory {out}")
    return out, ledger.name


def save(out, record):
    with NamedTemporaryFile("w", dir=out, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump({EXP: record}, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(out / "results.json")
        finally:
            tmp.unlink(missing_ok=True)


def section(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"{fn.__name__}: {error}", file=sys.stderr, flush=True)
        return {"status": "failed", "error": error}


def registered(name):
    return subprocess.check_output(["git", "-C", ROOT, "show", f"{PIN}:{BATCH}/{name}"], text=True)


def finite(value):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def probability(value):
    x = finite(value)
    return x if x is not None and 0 <= x <= 1 else None


def released_q(value):
    # Census the printed decimal exactly, including equality at the boundary.
    try:
        q = Decimal(value)
    except (InvalidOperation, TypeError):
        return None
    return q if q.is_finite() and 0 <= q <= 1 else None


def integer(value):
    x = finite(value)
    return int(x) if x is not None and x.is_integer() else None


def interval(beta, se, z):
    half = z * se
    return {"low": beta - half, "high": beta + half, "half_width": half}


def rows(stream, required):
    reader = csv.DictReader(stream, delimiter="\t", strict=True)
    fields = reader.fieldnames or []
    require(set(required) <= set(fields) and len(fields) == len(set(fields)), f"Invalid TSV header: {fields}")
    for row in reader:
        require(None not in row, "TSV row has unlabelled fields")
        yield row


def annotation(check, gene, spec):
    a = json.loads(check(ANCHORS[gene]).read_bytes())
    require((a["display_name"], a["id"], a["seq_region_name"], a["assembly_name"])
            == (gene, spec["gene_id"], spec["chromosome"], "GRCh38")
            and 0 < a["start"] <= a["end"] and a["strand"] in (1, -1), f"Unexpected annotation for {gene}")
    return {k: a[k] for k in ("display_name", "id", "seq_region_name", "assembly_name", "strand", "start", "end")}


def target(raw, anchor, design, primary):
    result = {"source_rows": raw, "allele_key": None, "beta_alt": None}
    if len(raw) != 1:
        return dict(result, discovery="ambiguous_identity" if raw else "absent")
    r = raw[0]
    tss = re.fullmatch(r"chr([0-9]+):([0-9]+)", r.get("featureCoordinates_tss") or "")
    if "error" in anchor:
        return dict(result, discovery="identity_unverified", error=anchor["error"])
    chrom = anchor["seq_region_name"]
    # A BED start can be one below the 1-based Ensembl locus boundary.
    if (not tss or tss[1] != chrom or not anchor["start"] - 1 <= int(tss[2]) <= anchor["end"]
            or r.get("strand") != {1: "+", -1: "-"}[anchor["strand"]]):
        return dict(result, discovery="invalid_identity", reason="TSS or strand disagrees with the annotated locus")

    q = released_q(r.get("qvalue"))
    threshold = design["discovery_q"]
    result.update(q=None if q is None else float(q), discovery=("invalid_q" if q is None else
                                  "reported" if q <= threshold else "tested_above_threshold"),
                  strict_q_lt=None if q is None else q < threshold)
    v = re.fullmatch(r"chr([0-9]+):([1-9][0-9]*):([ACGT]+):([ACGT]+)", r.get("variant") or "")
    oriented = bool(v and v[1] == chrom and v[3] != v[4]
                    and (r.get("other_allele"), r.get("effect_allele")) == (v[3], v[4]))
    if oriented:
        result["allele_key"] = [chrom, int(v[2]), v[3], v[4]]
    distance = integer(r.get("distance_var_pheno"))
    delta = int(v[2]) - int(tss[2]) if v else None
    window = design["cis_window_bp"]
    # The release supplies the signed distance. Corroborate it by window overlap:
    # REF spans POS through POS + len(REF) - 1. In 1-based coordinates the TSS
    # is the displayed value, or one base higher if the display uses a BED start.
    cis = (distance is not None and abs(distance) <= window
           and delta is not None and v[1] == chrom
           and delta + len(v[3]) - 1 >= -window and delta <= window + 1)
    beta, se = finite(r.get("beta")), finite(r.get("se"))
    p, p_beta, m = probability(r.get("p-value")), probability(r.get("p_beta")), integer(r.get("n_variants_tested"))
    checks = {"ALT_REF_key": oriented, "cis_distance": cis, "finite_beta": beta is not None,
              "positive_SE": se is not None and se > 0, "nominal_p": p is not None,
              "p_beta": p_beta is not None, "positive_variant_count": m is not None and m >= 1}
    result.update(beta_alt=beta if oriented else None, se=se, nominal_p=p, p_beta=p_beta, m=m,
                  position_minus_displayed_tss=delta, magnitude_checks=checks)
    if oriented and cis and beta is not None and checks["positive_SE"]:
        result["nominal_95_after_selection"] = interval(beta, se, 1.96)
        if primary and checks["positive_variant_count"]:
            z = -NormalDist().inv_cdf(design["alpha"] / (4 * m))
            result["two_locus_cis_window_sensitivity_95"] = interval(beta, se, z)
    return result


def census(archive, members, anchors, design, cluster):
    name = f"eqtl_permute/{cluster}.permute.tsv"
    matches = [m for m in members if m.name == name]
    require(len(matches) == 1 and matches[0].isfile(), f"Expected one regular {name}, found {len(matches)} entries")
    member = matches[0]
    threshold = design["discovery_q"]
    locations, hits = defaultdict(list), defaultdict(list)
    total = valid = missing = lt = eq = unnamed = 0
    with io.TextIOWrapper(archive.extractfile(member), encoding="utf-8") as stream:
        for r in rows(stream, ["feature"]):
            total += 1
            gene = r["feature"]
            if gene and gene.strip():
                locations[gene].append((r.get("featureCoordinates_tss"), r.get("variant")))
            else:
                unnamed += 1
            if gene in anchors:
                hits[gene].append(r)
            value = r.get("qvalue")
            q = released_q(value)
            if q is not None:
                valid += 1
                lt += q < threshold
                eq += q == threshold
            elif (value or "").strip().lower() in {"", ".", "na", "nan", "n/a", "null"}:
                missing += 1
    require(total and locations, f"{member.name} contains no named features")
    duplicates = {g: {"rows": len(locs), "distinct_TSS_variant": list(dict.fromkeys(locs))}
                  for g, locs in locations.items() if len(locs) > 1}
    return {"status": "read", "member": member.name, "total_rows": total, "distinct_features": len(locations),
            "unnamed_features": unnamed, "duplicate_feature_names": len(duplicates), "duplicates": duplicates,
            "valid_q": valid, "missing_q": missing, "invalid_q": total - valid - missing,
            "q_le": lt + eq, "q_lt": lt, "q_equal": eq,
            "targets": {g: target(hits[g], a, design, cluster == design["primary_compartment"])
                        for g, a in anchors.items()}}


def decision(table):
    if table["status"] != "read":
        return {"status": "uninterpretable_table", "error": table["error"], "documented_discoveries": None}
    states = {g: t["discovery"] for g, t in table["targets"].items()}
    passed = sum(v == "reported" for v in states.values())
    if passed:
        status = "established_at_least_one_reported"
    elif all(v == "tested_above_threshold" for v in states.values()):
        status = "refuted_both_tested_above_threshold"
    elif set(states.values()) <= {"absent", "tested_above_threshold"}:
        status = "zero_documented_incomplete_testing"
    else:
        status = "unresolved_target_status"
    return {"status": status, "documented_discoveries": passed, "targets": states,
            "strict_q_lt_discoveries": sum(t.get("strict_q_lt") is True for t in table["targets"].values()),
            "incomplete_target_coverage": any(v not in {"reported", "tested_above_threshold"} for v in states.values())}


def compare_counts(table, tested, significant):
    if table["status"] != "read":
        return {"status": "release_table_unavailable", "error": table["error"]}
    return {"tested_agreement": {k: table[k] == tested for k in ("total_rows", "distinct_features", "valid_q")},
            "discovery_agreement": {k: table[k] == significant for k in ("q_le", "q_lt")}}


def workbook(check, tables):
    from openpyxl import load_workbook

    wb = load_workbook(check(BOOK), read_only=True, data_only=True)
    try:
        values = iter(wb["qtl_scan_info"].values)
        header = next(values)
        sheet = [dict(zip(header, row, strict=True)) for row in values]
    finally:
        wb.close()

    def compare(cluster, table):
        matches = [r for r in sheet if r["cluster"] == cluster.replace("_", " ")]
        require(len(matches) == 1, f"Expected one qtl_scan_info row for {cluster}")
        r = matches[0]
        source = {k: int(r[k]) for k in ("nsamples_eqtl", "ntested_eqtl", "nsig_eqtl", "n_pheno_pcs_eqtl")}
        return dict(source, **compare_counts(table, source["ntested_eqtl"], source["nsig_eqtl"]))
    return {cluster: section(compare, cluster, table) for cluster, table in tables.items()}


def bulk_metadata(check, dataset):
    with check("r7.tsv").open() as stream:
        match = [r for r in rows(stream, ["dataset_id"]) if r["dataset_id"] == dataset]
    require(len(match) == 1, f"Expected one {dataset} row")
    r = match[0]
    require((r["study_id"], r["study_label"], r["tissue_id"], r["quant_method"], int(r["sample_size"]))
            == ("QTS000015", "GTEx", "UBERON_0001134", "ge", 702), "Unexpected Catalogue dataset metadata")
    return r


def bulk(check, gene, gene_id, lead, design):
    path = check(REGIONS[gene])
    key = lead.get("allele_key")
    if key:
        chrom, pos, ref, alt = key
        site, variant = f"chr{chrom}_{pos}_", f"chr{chrom}_{pos}_{ref}_{alt}"
    exact, inconsistent = [], []
    total = gene_rows = site_rows = site_gene = 0
    with gzip.open(path, "rt") as stream:
        for r in rows(stream, "chromosome position ref alt variant gene_id molecular_trait_id beta se pvalue rsid".split()):
            total += 1
            gene_matches = [re.sub(r"\.\d+$", "", r[k] or "") == gene_id for k in ("gene_id", "molecular_trait_id")]
            gene_rows += all(gene_matches)
            if not key:
                continue
            column_site = (r["chromosome"], r["position"]) == (chrom, str(pos))
            site_rows += column_site
            site_gene += column_site and all(gene_matches)
            id_key = r["variant"] == variant
            column_key = column_site and (r["ref"], r["alt"]) == (ref, alt)
            if any(gene_matches) and (id_key or column_key):
                if id_key and column_key and all(gene_matches):
                    exact.append(r)
                else:
                    inconsistent.append(r)
            elif all(gene_matches) and (column_site or (r["variant"] or "").startswith(site)):
                if r["variant"] != "chr{chromosome}_{position}_{ref}_{alt}".format(**r):
                    inconsistent.append(r)
    require(total, "Regional file contains no data rows")
    result = {"gene_id": gene_id, "key": key, "region_rows": total, "regional_gene_rows": gene_rows,
              "site_rows": site_rows if key else None, "site_gene_rows": site_gene if key else None,
              "exact_rows": exact, "inconsistent_candidate_rows": inconsistent,
              "alias_count": len(exact), "rsid_aliases": [r["rsid"] for r in exact]}
    if not key:
        return dict(result, status="no_usable_endothelial_key", reason=lead.get("discovery", lead.get("status")))
    if inconsistent:
        return dict(result, status="source_field_mismatch")
    if not exact:
        bounds = re.search(r"\.(\d+)-(\d+)\.tsv\.gz$", path.name)
        if not int(bounds[1]) <= pos <= int(bounds[2]):
            return dict(result, status="outside_frozen_region")
        return dict(result, status="site_gene_other_alleles" if site_gene else "exact_pair_absent")
    r = exact[0]
    if any(any(alias[k] != r[k] for k in r if k != "rsid") for alias in exact[1:]):
        return dict(result, status="ambiguous_conflicting_duplicates")
    beta, se, p = finite(r["beta"]), finite(r["se"]), probability(r["pvalue"])
    if beta is None or se is None or se <= 0 or p is None:
        return dict(result, status="invalid_bulk_estimate")
    simultaneous = interval(beta, se, -NormalDist().inv_cdf(design["alpha"] / 4))
    lo, hi, margin = simultaneous["low"], simultaneous["high"], design["min_meaningful_abs_effect"]
    if lo > margin or hi < -margin:
        magnitude = "materially_positive" if lo > margin else "materially_negative"
    elif -margin <= lo and hi <= margin:
        magnitude = "bounded_small"
    else:
        magnitude = "magnitude_unresolved"
    fusion_beta = lead["beta_alt"]
    direction = "unavailable"
    if fusion_beta is not None:
        direction = ("zero" if beta == 0 or fusion_beta == 0 else
                     "concordant" if (fusion_beta > 0) == (beta > 0) else "opposite")
    return dict(result, status="matched", beta_alt=beta, se=se, nominal_p=p,
                nominal_95=interval(beta, se, 1.96), simultaneous_two_gene_95=simultaneous,
                bulk_magnitude=magnitude, descriptive_point_directions=direction)


def portal(check, lead):
    obj = json.loads(check("gtex_junb_muscle_v8.json").read_bytes())
    data, paging = obj["data"], obj["paging_info"]
    require(paging["page"] == 0 and paging["numberOfPages"] == 1 and paging["totalNumberOfItems"] == len(data),
            "Incomplete original GTEx portal response")
    key = lead.get("allele_key")
    variant = "chr{}_{}_{}_{}_b38".format(*key) if key else None
    for r in data:
        require((r["geneSymbol"], r["gencodeId"], r["tissueSiteDetailId"], r["datasetId"])
                == ("JUNB", "ENSG00000171223.5", "Muscle_Skeletal", "gtex_v8"), "Wrong GTEx portal scope")
        require(re.fullmatch(r"chr19_[1-9]\d*_[ACGT]+_[ACGT]+_b38", r["variantId"]), "Invalid portal variantId")
    matches = [r for r in data if r["variantId"] == variant]
    return {"status": "compared" if key else "no_usable_endothelial_key", "listed_rows": len(data),
            "queried_variant": variant, "exact_pair_member": bool(matches) if key else None, "matching_rows": matches}


def measure(out, mode, rec):
    import yaml

    design = yaml.safe_load(registered("design.yaml"))
    design["discovery_q"] = Decimal(str(design["discovery_q"]))
    pins = {}
    for line in registered("inputs.sha256").splitlines():
        digest, rel = line.split()
        pins[Path(rel).name] = (digest, rel)

    def check(name):
        if name == BOOK and mode == "smoke":
            raise FileNotFoundError("Smoke intentionally withholds supplementary_tables.xlsx")
        digest, rel = pins[name]
        path = (ROOT / rel).resolve(strict=True)
        require(path.is_relative_to(NAS) and path.stat().st_dev == out.stat().st_dev, f"Input outside mounted NAS: {rel}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        rec["input_sha256"][rel] = actual
        require(actual == digest, f"SHA-256 mismatch for {rel}: expected {digest}, observed {actual}")
        return path

    specs, clusters, primary = design["targets"], design["compartments"], design["primary_compartment"]
    anchors = rec["annotations"] = {g: section(annotation, check, g, spec) for g, spec in specs.items()}
    tables = rec["fusion"] = {}
    with ExitStack() as files:
        try:
            archive = files.enter_context(tarfile.open(check(ARCHIVE), "r:gz"))
            members = archive.getmembers()
        except Exception as exc:
            for cluster in clusters:
                tables[cluster] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        else:
            for cluster in [primary, *(c for c in clusters if c != primary)]:
                tables[cluster] = section(census, archive, members, anchors, design, cluster)
                if cluster == primary:
                    rec["primary"] = decision(tables[primary])
                save(out, rec)
    endothelial = tables[primary]
    rec["primary"] = decision(endothelial)
    # Extended Data Fig. 4b is transcribed in the registered sources.md. Its
    # denominator and discovery count can be compared even without the workbook.
    rec["extended_data_4b"] = dict(tested_label=14090, discoveries_label=199,
                                    **compare_counts(endothelial, 14090, 199))
    save(out, rec)
    if mode == "smoke":
        before = json.loads((out / "results.json").read_text())[EXP]
    rec["supplementary_table_4"] = section(workbook, check, tables)
    save(out, rec)
    meta = rec["catalogue_r7"] = section(bulk_metadata, check, design["catalogue_dataset"])
    leads = endothelial.get("targets", {})
    rec["bulk"] = {}
    for g, spec in specs.items():
        rec["bulk"][g] = section(bulk, check, g, spec["gene_id"], leads.get(g, endothelial), design)
        save(out, rec)
    rec["original_portal_JUNB"] = section(portal, check, leads.get("JUNB", endothelial))
    save(out, rec)

    book = rec["supplementary_table_4"]
    sections = {**anchors, **tables, "catalogue_metadata": meta, "JUNB_portal": rec["original_portal_JUNB"]}
    sections.update({f"bulk_{g}": v for g, v in rec["bulk"].items()})
    failed = [name for name, item in sections.items() if item.get("status") == "failed"]
    if book.get("status") == "failed":
        failed.append("workbook")
    else:
        failed.extend(f"workbook_{c}" for c in clusters if book[c].get("status") == "failed")
    rec["failed_sections"] = failed
    if mode == "smoke":
        require(failed == ["workbook"], f"Expected only the withheld workbook to fail, observed {failed}")
        disk = json.loads((out / "results.json").read_text())[EXP]
        require(disk["primary"] == before["primary"] and disk["fusion"][primary] == before["fusion"][primary]
                and disk["fusion"][primary]["status"] == "read"
                and disk["supplementary_table_4"]["error"].startswith("FileNotFoundError: Smoke intentionally"),
                "Primary checkpoint or intended failure missing")
        return "smoke_verified"
    return "partial_failure" if failed else "completed"


def main():
    out, mode = destination()
    rec = {"status": "running", "mode": mode, "registration": PIN, "input_sha256": {},
           "units": "source-normalized expression per additional ALT dosage",
           "sampling": "One deterministic census. Donors supply pseudobulks. Compartments overlap. "
                       "Specific variant regression N is unknown. Bulk AN and ma_samples are diagnostics.",
           "interval_scope": "FUSION intervals are nominal after lead selection or an approximate within-locus "
                             "sensitivity. Bulk two-gene intervals are descriptive at FUSION-selected loci. "
                             "Both GTEx products reuse participants."}
    save(out, rec)
    try:
        rec["status"] = measure(out, mode, rec)
    except Exception as exc:
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    save(out, rec)
    print(f"{EXP} {rec['status']}: {out / 'results.json'}", flush=True)
    return int(rec["status"] not in {"completed", "smoke_verified"})


if __name__ == "__main__":
    sys.exit(main())
