#!/usr/bin/env python3
r"""exp_167_forecast_issue and exp_167_tissue_transfer (H167A, iteration 167), as registered in
experiments/batch_167/brief.md and design.yaml.

freeze rebuilds the 24-hour GSE32984 forecast with the pinned batch 166 helpers (source, external_inputs,
visit_profiles), records the SHA-256 of the GeneID-keyed source vector, then verifies the GSE237895 pins, archive
member inventories and the four sample identities. From the target archives it decompresses only features.tsv.gz.
It writes forecast.tsv (never overwriting one) and the exp_167_forecast_issue receipt.

production requires the committed experiments/batch_167/issued.sha256 to cover the freeze forecast.tsv and the
freeze receipt to record it, recomputes the forecast and requires it to equal the issued file, and only then opens
the four count matrices. It scores the primary barcode QC and the stricter sensitivity in separate stages, so a
failed sensitivity cannot remove the primary. results.json keeps exp_167_forecast_issue and exp_167_tissue_transfer
at top level.
"""
import os
import sys

CPUS = 4  # design.yaml compute.cpu. Set before any numerical import.
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _variable in THREAD_VARIABLES:
    os.environ[_variable] = str(CPUS)
sys.dont_write_bytecode = True  # Importing the batch 166 module must not write into the repository.

import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import tarfile  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib.metadata import PackageNotFoundError, version  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402  (registers scipy's Matrix Market thread pool with threadpoolctl)
import scipy.sparse as sp  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REL = "experiments/batch_167"
NAS = Path("<DATA_ROOT>")
FREEZE, EXP, HYPOTHESIS = "exp_167_forecast_issue", "exp_167_tissue_transfer", "H167A"
MODES = ("freeze", "production")
B166_PATH = "experiments/batch_166/measure.py"
FORECAST = "forecast.tsv"
MEMBERS = ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz")  # each archive root holds exactly these
# sources.md donor table: matched pLKO-empty control and shERG library per donor, with their ENA runs.
DONOR_ARMS = {"941": {"control": "GSM7656140", "treated": "GSM7656141"},
              "936": {"control": "GSM7656144", "treated": "GSM7656145"}}
RUNS = {"GSM7656140": "SRR25376456", "GSM7656141": "SRR25376455",
        "GSM7656144": "SRR25376452", "GSM7656145": "SRR25376451"}
SERIES_SAMPLES = 12  # sources.md accounts for the four scored and eight other GSE237895 libraries.
# Comparator column in the pinned batch 157 primary table; zero is the fifth comparator.
TABLE_COLUMNS = {"aortic": "mean_difference", "mean": "ERG_mean", "ridge": "ERG_ridge", "knn": "ERG_knn"}
FORECASTS = ("candidate", "zero", *TABLE_COLUMNS)
LABEL_FIELDS = ("!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1", "!Sample_description")


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_pins():
    pins = {}
    for line in (HERE / "inputs.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split()
        if rel in pins or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid or duplicated inputs.sha256 line: {line!r}")
        pins[rel] = digest
    return pins


def _module(name, path):
    """importlib's documented recipe for importing a source file under an explicit module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


PINS = read_pins()
if file_sha256(ROOT / B166_PATH) != PINS.get(B166_PATH):  # Verify before executing the registered helper.
    raise ValueError(f"{B166_PATH} differs from {REL}/inputs.sha256")
B166 = _module("batch166_measure", ROOT / B166_PATH)
for _variable in THREAD_VARIABLES:  # batch 166 sets one thread at import; numerical pools are already loaded.
    os.environ[_variable] = str(CPUS)
require, check_equal = B166.require, B166.check_equal


def now():
    return datetime.now(timezone.utc).isoformat()


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux reports KiB.


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def destination():
    """Archival analysis module."""
    storage = (HERE / "storage").resolve(strict=True)
    # batch_166/measure.py:83-85: the automounted NAS lists an autofs and a cifs line; require the cifs one.
    mounted = subprocess.run(["findmnt", "-rnT", str(storage), "-o", "TARGET,FSTYPE"],
                             capture_output=True, text=True).stdout.splitlines()
    if f"{NAS} cifs" not in mounted:
        raise SystemExit(f"Refusing to start: {storage} is not on the mounted CIFS share {NAS} (findmnt: {mounted})")
    if storage != (ROOT / "data/runs/iteration_167").resolve(strict=True) or not storage.is_relative_to(NAS):
        raise SystemExit(f"Refusing to start: batch storage {storage} is not data/runs/iteration_167 on {NAS}")
    value = os.environ.get("CLAUDE_PROJECT_DIR", "")
    ledger = Path(value)
    if not (value and ledger.is_absolute() and ledger.name in MODES):
        raise SystemExit(f"Refusing to start: set CLAUDE_PROJECT_DIR to {storage}/freeze or {storage}/production")
    (storage / ledger.name).mkdir(exist_ok=True)
    if ledger.resolve(strict=True) != storage / ledger.name:
        raise SystemExit(f"Refusing to start: CLAUDE_PROJECT_DIR {value} is not {storage / ledger.name}")
    out = storage / ledger.name / REL
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != out:
        raise SystemExit(f"Refusing to start: {out} redirects outside its registered location")
    return out, ledger.name, storage


def threads():
    """Loaded BLAS, OpenMP and Matrix Market pools; any pool above the registered CPU count fails the run."""
    pools = [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for p in threadpool_info()]
    require(all((p["num_threads"] or 0) <= CPUS for p in pools), f"Thread pools exceed {CPUS} threads: {pools}")
    return pools


def environment(out):
    packages = {}
    for name in ("numpy", "pandas", "scipy", "PyYAML", "threadpoolctl"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": packages, "device": "CPU only",
            "gpu": None, "cuda": None, "cpus": CPUS, "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "thread_variables": {v: os.environ.get(v) for v in THREAD_VARIABLES},
            "command": [sys.executable, *sys.argv], "cwd": str(Path.cwd()),
            "claude_project_dir": os.environ.get("CLAUDE_PROJECT_DIR"), "output": str(out),
            "git_head": git("rev-parse", "HEAD").stdout.strip() or None, "memory_advisory_gb": 70}


def chain(rec, records, output, steps):
    """Run (key, fn, args) stages in order; after the first failure every later stage is recorded not_run."""
    products, failed = {}, None
    for key, fn, args in steps:
        if failed:
            B166.skipped(rec, key, failed)
            continue
        product = B166.stage(rec, key, fn, *args(products))
        B166.save(output, records)
        if rec[key]["status"] == "completed":
            products[key] = product
        else:
            failed = key
    return products, failed


# ----------------------------------------------------------------------------------------------- registration

def registration(part, raw):
    d = yaml.safe_load(raw)
    qc = d.get("cell_qc", {})
    require(d.get("iteration") == 167 and d.get("experiment") == EXP and d.get("hypothesis") == HYPOTHESIS
            and d.get("freeze") == FREEZE and d.get("input_hashes") == f"{REL}/inputs.sha256"
            and d.get("forecast_source") == "GSE32984" and d.get("source_hours") == 24
            and d.get("aortic_reference") == "GSE89970" and d.get("evaluation_series") == "GSE237895"
            and d.get("comparators") == ["zero", "aortic", "mean", "ridge", "knn"] and d.get("exclude_target") == "ERG"
            and qc == {"min_genes": 100, "max_genes": 9000, "max_mito_fraction": 0.30, "sensitivity_min_genes": 500}
            and d.get("minimum_common_genes") == 1000 and d.get("minimum_gain") == 0.01 and d.get("alpha") == 0.05
            and d.get("compute", {}).get("cpu") == CPUS and d.get("compute", {}).get("stochastic") is False,
            "design.yaml does not register the computation this file implements (brief.md)")
    arms = {str(k): dict(v) for k, v in d["donor_arms"].items()}
    require(arms == DONOR_ARMS, f"design.yaml donor_arms {arms} differ from the sources.md roster")
    d["donor_arms"] = arms
    shared = {rel: PINS.get(rel) == digest for rel, digest in B166.PINS.items()}
    require(all(shared.values()), f"batch 166 source pins differ from {REL}/inputs.sha256: {shared}")
    part.update(design=d, batch166_module={"path": B166_PATH, "sha256": PINS[B166_PATH], "verified_before_import": True},
                batch166_pins_equal_batch167_pins=shared)
    return d


# ------------------------------------------------------------------------------------------- forecast source

def vector_sha256(ids, values):
    """SHA-256 of the GeneID-keyed candidate: UTF-8 'GeneID\\tcandidate' header, then one line per gene in
    batch 157 table order with Python's shortest round-trip float repr."""
    text = "GeneID\tcandidate\n" + "".join(f"{g}\t{float(v)!r}\n" for g, v in zip(ids, values))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def forecast_source(part, design):
    """Batch 166 audited 24-hour array rule, unscaled: treated mean minus control mean of three log2 Signals per
    GeneID, on the batch 157 genes minus the target. Comparators come from the same pinned batch 157 rows."""
    receipt = json.loads(B166.pinned(B166.RECEIPT, part.setdefault("receipt_check", {})))
    erg = receipt["exp_157_vascular_transfer"]["primary"]["lai_geneids"][design["exclude_target"]]
    require(isinstance(erg, str) and re.fullmatch(B166.GENEID, erg), f"No native {design['exclude_target']} GeneID")
    cfg = part["batch166_config"] = {
        "source_series": design["aortic_reference"], "external_series": design["forecast_source"],
        "comparators": [m for m in design["comparators"] if m != "aortic"], "exclude_target_geneid": erg,
        "external_minimum_genes": design["minimum_common_genes"]}
    aortic = B166.source(part.setdefault("aortic_source", {}), cfg)
    shared = B166.external_inputs(part.setdefault("array_inputs", {}), cfg)
    frame, treated, control = B166.visit_profiles(part.setdefault("array_24h", {}), shared, aortic, cfg,
                                                  design["source_hours"])
    raw = B166.pinned(B166.TABLE, part.setdefault("crosswalk_check", {}))  # unmodified batch 157 table
    table = pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", usecols=["GeneID", "symbol"], dtype=str,
                        keep_default_na=False)
    B166.unique_keys(table, "GeneID")
    symbols = table.set_index("GeneID")["symbol"]
    if erg in symbols.index:
        require(symbols[erg] == design["exclude_target"], f"GeneID {erg} is not {design['exclude_target']}")
    symbol = symbols.reindex(frame.index)
    require(symbol.notna().all(), "A scored GeneID is absent from the batch 157 symbol table")
    out = pd.DataFrame({"GeneID": list(frame.index), "symbol": symbol.to_list(),
                        "candidate": treated.mean(axis=1) - control.mean(axis=1), "zero": 0.0,
                        **{m: frame[c].to_numpy(dtype=float) for m, c in TABLE_COLUMNS.items()}})
    values = out[list(FORECASTS)].to_numpy(dtype=float)
    require(np.isfinite(values).all(), "Nonfinite candidate or comparator")
    part["crosswalk"] = {"table_rows": len(table), "target_geneid": erg, "target_row_in_table": erg in symbols.index}
    part["source_vector"] = {"genes": len(out), "sha256": vector_sha256(out["GeneID"], out["candidate"]),
                             "recorded_utc": now(), "serialization": vector_sha256.__doc__.split(":", 1)[1].strip()}
    part["forecast_mean_square"] = {m: float(np.mean(out[m] ** 2)) for m in FORECASTS}
    part["training_profile_correlation"] = {
        "source_universe": B166.correlations(out["candidate"].to_numpy(), out["aortic"].to_numpy())}
    return out


# ------------------------------------------------------------------------------------- target identity, features

def inventory(path):
    with tarfile.open(path, "r:gz") as tar:
        members = [{"name": m.name, "regular_file": m.isfile(), "bytes": m.size} for m in tar.getmembers()]
    require(sorted(m["name"] for m in members) == sorted(MEMBERS) and all(m["regular_file"] for m in members),
            f"{path.name}: archive members {members} are not exactly {MEMBERS} at the root")
    return members


def soft_identity(text, design, archives):
    """Family SOFT: every ^SAMPLE block; the four scored ones must name their donor, arm, series and archive."""
    blocks, current = {}, None
    for line in text.splitlines():
        if line.startswith("^"):
            kind, sep, acc = line[1:].partition("=")
            current = (kind.strip().upper(), acc.strip())
            require(sep and current not in blocks, f"Malformed or duplicated SOFT entity {line!r}")
            blocks[current] = {}
        elif line.startswith("!") and current is not None:
            key, sep, value = line.partition("=")
            if sep:
                blocks[current].setdefault(key.strip(), []).append(value.strip())
    series = design["evaluation_series"]
    require(("SERIES", series) in blocks, f"series.soft lacks ^SERIES = {series}")
    samples = {acc: fields for (kind, acc), fields in blocks.items() if kind == "SAMPLE"}
    listed = blocks["SERIES", series].get("!Series_sample_id", [])
    require(len(samples) == SERIES_SAMPLES and sorted(samples) == sorted(listed),
            f"SOFT samples {sorted(samples)} do not match the {SERIES_SAMPLES} !Series_sample_id entries {listed}")
    accounting, scored = {}, {}
    for acc, fields in samples.items():
        files = [v.rsplit("/", 1)[-1] for k, vs in fields.items() if k.startswith("!Sample_supplementary_file")
                 for v in vs]
        accounting[acc] = {"title": fields.get("!Sample_title"), "supplementary_files": files,
                           "role": "scored" if acc in RUNS else "not scored: other exposure or control type (sources.md)"}
        if acc not in RUNS:
            require(not set(files) & {p.name for p in archives.values()}, f"{acc} carries a registered archive")
    for donor, arms in design["donor_arms"].items():
        others = [d for d in design["donor_arms"] if d != donor]
        for arm, acc in arms.items():
            require(acc in samples, f"Missing study identity {acc} in series.soft")
            fields = samples[acc]
            label = " | ".join(v for k in LABEL_FIELDS for v in fields.get(k, []))
            low = label.lower()
            donor_ok = re.search(rf"(?<!\d){donor}(?!\d)", label) and not any(
                re.search(rf"(?<!\d){d}(?!\d)", label) for d in others)
            arm_ok = ("sherg" in low) if arm == "treated" else ("plko" in low and "empty" in low and "sherg" not in low)
            series_ok = series in fields.get("!Sample_series_id", [])
            file_ok = archives[acc].name in accounting[acc]["supplementary_files"]
            scored[acc] = {"donor": donor, "arm": arm, "label_fields": label, "donor_label": bool(donor_ok),
                           "arm_label": arm_ok, "series": series_ok, "archive_named": file_ok}
            require(donor_ok and arm_ok and series_ok and file_ok, f"{acc} identity check failed: {scored[acc]}")
    return {"samples": len(samples), "scored": scored, "accounting": accounting}


def ena_identity(text):
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    rows = list(reader)
    keys = ("run_accession", "experiment_accession", "sample_accession")
    require(set(keys) <= set(reader.fieldnames or []), f"ena.tsv lacks {keys}: {reader.fieldnames}")
    found = {}
    for acc, run in RUNS.items():
        hits = [r for r in rows if r["run_accession"] == run]
        require(len(hits) == 1, f"ENA run {run} occurs {len(hits)} times")
        row = {k: v or "" for k, v in hits[0].items() if k is not None}
        require(any(re.search(rf"(?<![0-9A-Za-z]){acc}(?![0-9])", v) for v in row.values()),
                f"ENA run {run} does not name {acc}")
        found[acc] = row
    for key in keys:
        values = [r[key] for r in found.values()]
        require(all(values) and len(set(values)) == len(values), f"ENA {key} values are not distinct: {values}")
    return {"rows": len(rows), "columns": reader.fieldnames, "libraries": found}


def target_inputs(part, design):
    """GSE237895 pins, archive inventories and the four identities. Archives are hashed, never parsed here."""
    sources = {rel: d for rel, d in PINS.items() if rel.startswith(f"{REL}/storage/sources/")}
    checks = part["pins"] = {}  # digests only; the metadata bytes in raw stay out of the JSON checkpoint
    raw = {}
    for rel, digest in sources.items():
        path = (ROOT / rel).resolve(strict=True)
        require(path.is_relative_to(NAS), f"Input outside NAS: {rel}")
        if rel.endswith(".tar.gz"):
            observed = file_sha256(path)
        else:
            raw[rel] = path.read_bytes()  # metadata parsed from exactly the bytes hashed
            observed = hashlib.sha256(raw[rel]).hexdigest()
        checks[rel] = {"expected": digest, "observed": observed, "bytes": path.stat().st_size}
        require(observed == digest, f"Input checksum mismatch: {rel}")
    archives = {}
    for donor, arms in design["donor_arms"].items():
        for arm, acc in arms.items():
            hits = [rel for rel in sources if Path(rel).name.startswith(f"{acc}_") and rel.endswith(".tar.gz")]
            require(len(hits) == 1, f"{acc}: {len(hits)} pinned archives")
            archives[acc] = (ROOT / hits[0]).resolve(strict=True)
    part["archives"] = {acc: {"file": p.name, "members": inventory(p)} for acc, p in archives.items()}
    soft, ena = f"{REL}/storage/sources/series.soft", f"{REL}/storage/sources/ena.tsv"
    require(soft in raw and ena in raw, "series.soft and ena.tsv must be pinned")
    part["geo"] = soft_identity(raw[soft].decode("utf-8"), design, archives)
    part["ena"] = ena_identity(raw[ena].decode("utf-8"))
    return archives


def features(part, archives):
    """features.tsv.gz of each library; identities must agree exactly across the four libraries."""
    shared = None
    for acc, path in archives.items():
        with tarfile.open(path, "r:gz") as tar:
            raw = gzip.decompress(tar.extractfile("features.tsv.gz").read())
        rows = [line.split("\t") for line in raw.decode("utf-8").splitlines()]
        require(rows and all(len(r) >= 3 and all(r[:3]) for r in rows), f"{acc}: malformed features.tsv.gz")
        rows = [tuple(r[:3]) for r in rows]
        part[acc] = {"rows": len(rows), "decompressed_sha256": hashlib.sha256(raw).hexdigest(),
                     "feature_types": dict(Counter(r[2] for r in rows))}
        require(shared is None or rows == shared, f"{acc}: feature identities differ from the first library")
        shared = rows
    ge = [i for i, r in enumerate(shared) if r[2] == "Gene Expression"]
    ids, names = [shared[i][0] for i in ge], [shared[i][1] for i in ge]
    require(ge and len(set(ids)) == len(ids), "Absent or duplicated Gene Expression feature IDs")
    mt = [k for k, name in enumerate(names) if name.startswith("MT-")]
    require(mt, "No MT- Gene Expression features: the mitochondrial gate cannot be applied")
    counts = Counter(names)
    target = "ERG"
    part["shared"] = {"identical_across_libraries": True, "features": len(shared), "rna_features": len(ge),
                      "mitochondrial_features": [names[k] for k in mt],
                      "duplicated_rna_symbols": sum(1 for c in counts.values() if c > 1),
                      "target_feature_symbol_count": counts[target]}
    position = {fid: k for k, fid in enumerate(ids)}
    return {"rows": shared, "ge": np.array(ge), "mt": np.array(mt), "ids": ids, "names": names, "counts": counts,
            "position": position, "target": names.index(target) if counts[target] == 1 else None}


def roster(part, source, feat, design):
    """Exact, unique symbol join of the batch 157 symbol and the measured feature name. Expression plays no part."""
    target, counts = design["exclude_target"], feat["counts"]
    unique = {name: feat["ids"][k] for k, name in enumerate(feat["names"]) if counts[name] == 1}
    duplicated = source["symbol"].duplicated(keep=False)

    def reason(symbol, dup):
        if not symbol.strip():
            return "no_source_symbol"
        if dup:
            return "duplicate_source_symbol"
        if symbol == target:
            return "target"
        if counts[symbol] == 0:
            return "no_feature_symbol"
        return "ambiguous_feature_symbol" if counts[symbol] > 1 else "scored"

    reasons = [reason(s, d) for s, d in zip(source["symbol"], duplicated)]
    table = source.copy()
    table.insert(2, "feature_id", [unique[s] if r == "scored" else "" for s, r in zip(source["symbol"], reasons)])
    table.insert(3, "roster", reasons)
    scored = table[table["roster"] == "scored"]
    require(scored["feature_id"].is_unique, "Two GeneIDs map to one measured feature")
    minimum = design["minimum_common_genes"]
    part.update(source_genes=len(table), roster_counts=dict(Counter(reasons)), scored_genes=len(scored),
                minimum_common_genes=minimum, adequate=len(scored) >= minimum,
                measured_rna_features=len(feat["ids"]), measured_rna_features_not_scored=len(feat["ids"]) - len(scored),
                target={"symbol": target, "feature_symbol_count": counts[target],
                        "feature_id": feat["ids"][feat["target"]] if feat["target"] is not None else None},
                training_profile_correlation_scored=B166.correlations(scored["candidate"].to_numpy(),
                                                                      scored["aortic"].to_numpy()))
    return table


def tsv_bytes(table):
    return table.to_csv(sep="\t", index=False, float_format="%.17g", lineterminator="\n").encode("utf-8")


def issue(part, table, out):
    """Atomic forecast.tsv; an existing issued file is never replaced."""
    path = out / FORECAST
    require(not path.exists(), f"{path} exists; an issued forecast is never overwritten")
    raw = tsv_bytes(table)
    fd, name = tempfile.mkstemp(dir=out, prefix=".forecast.")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        require(not path.exists(), f"{path} appeared during issuance")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    digest = file_sha256(path)
    require(digest == hashlib.sha256(raw).hexdigest(), "Issued forecast.tsv differs from the bytes written")
    part.update(file=str(path), sha256=digest, bytes=len(raw), rows=len(table),
                scored_rows=int((table["roster"] == "scored").sum()), columns=list(table.columns), issued_utc=now(),
                reads="target archives: features.tsv.gz decompressed; barcodes and matrix members inventoried only",
                sha256sum_line=f"{digest}  {REL}/storage/freeze/{REL}/{FORECAST}")


# ---------------------------------------------------------------------------------------- production gates

def issuance(part, storage, rec, records):
    """The committed issued.sha256 must cover the freeze forecast.tsv, and the freeze receipt must record it."""
    rel = f"{REL}/issued.sha256"
    path = ROOT / rel
    require(path.is_file(), f"{rel} is absent; production runs only after the issuance receipt is committed")
    receipt = part["receipt"] = {
        "tracked": git("ls-files", "--error-unmatch", rel).returncode == 0,
        "unchanged_from_head": git("diff", "--quiet", "HEAD", "--", rel).returncode == 0,
        "last_commit": git("log", "-1", "--format=%H %cI", "--", rel).stdout.strip() or None}
    require(receipt["tracked"] and receipt["unchanged_from_head"] and receipt["last_commit"],
            f"{rel} is not committed unchanged at HEAD: {receipt}")
    listed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition(" ")
        name = name[1:] if name[:1] in (" ", "*") else name  # sha256sum text (" ") or binary ("*") marker
        target = (ROOT / name).resolve(strict=True)
        require(re.fullmatch(r"[0-9a-f]{64}", digest) and target not in listed, f"Invalid issued.sha256 line {line!r}")
        raw = target.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"{name} differs from issued.sha256")
        listed[target] = (name, digest, raw)
    freeze_dir = storage / "freeze" / REL
    forecast = (freeze_dir / FORECAST).resolve(strict=True)
    require(forecast in listed, f"issued.sha256 does not cover {forecast}")
    _, digest, raw = listed[forecast]
    results = (freeze_dir / "results.json").resolve(strict=True)
    prior = json.loads(results.read_bytes())[FREEZE]
    issued = prior.get("issue", {})
    rows = raw.count(b"\n") - 1
    require(prior.get("mode") == "freeze" and prior.get("status") == "issued" and issued.get("sha256") == digest
            and issued.get("rows") == rows, "The freeze receipt does not record this forecast.tsv and row count")
    for key in (f"{REL}/design.yaml", f"{REL}/brief.md", f"{REL}/inputs.sha256"):
        require(prior["registration_sha256"][key] == rec["registration_sha256"][key], f"{key} changed since freeze")
    part.update(manifest={n: d for n, d, _ in listed.values()}, forecast=str(forecast), forecast_sha256=digest,
                rows=rows, freeze_results_covered=results in listed, freeze_finished_utc=prior.get("finished_utc"),
                measure_unchanged_since_freeze=(prior["registration_sha256"][f"{REL}/measure.py"]
                                                == rec["registration_sha256"][f"{REL}/measure.py"]))
    records[FREEZE] = prior  # retained verbatim at top level
    return {"raw": raw, "record": prior}


def frozen_vector(part, issued, table, rec):
    """The issued file must equal today's recomputation; scoring uses the issued values."""
    frozen = pd.read_csv(io.BytesIO(issued["raw"]), sep="\t", dtype=str, keep_default_na=False)
    require(list(frozen.columns) == list(table.columns), f"Issued columns {list(frozen.columns)}")
    for col in ("GeneID", "symbol", "feature_id", "roster"):
        require(frozen[col].tolist() == table[col].astype(str).tolist(), f"Issued {col} differs from recomputation")
    deviation = {}
    for col in FORECASTS:
        # Python float() is correctly rounded, so each %.17g field returns the exact binary64 that was issued.
        values = frozen[col].map(float).to_numpy(dtype=float)
        recomputed = table[col].to_numpy(dtype=float)
        require(np.isfinite(values).all() and np.array_equal(values, recomputed),
                f"Issued {col} differs from the recomputation")
        deviation[col] = float(np.abs(values - recomputed).max())
        frozen[col] = values
    digest = vector_sha256(frozen["GeneID"], frozen["candidate"])
    require(digest == issued["record"]["forecast_source"]["source_vector"]["sha256"]
            == rec["forecast_source"]["source_vector"]["sha256"], "Source vector SHA-256 differs from the freeze")
    scored = frozen[frozen["roster"] == "scored"].reset_index(drop=True)
    require(len(scored) == issued["record"]["issue"]["scored_rows"], "Scored row count differs from the freeze")
    part.update(rows=len(frozen), scored_rows=len(scored), source_vector_sha256=digest,
                max_abs_issued_minus_recomputed=deviation)
    return scored


# ---------------------------------------------------------------------------------------------- measurement

def library(entry, path, feat, design):
    """Per-barcode RNA gates on one raw library, then gene sums over eligible barcodes for both registered cutoffs."""
    qc = design["cell_qc"]
    with tarfile.open(path, "r:gz") as tar:
        barcodes = gzip.decompress(tar.extractfile("barcodes.tsv.gz").read()).decode("utf-8").splitlines()
        rows, cols, entries, fmt, field, symmetry = scipy.io.mminfo(
            gzip.GzipFile(fileobj=tar.extractfile("matrix.mtx.gz")))
        entry["matrix"] = {"features": int(rows), "barcodes": int(cols), "entries": int(entries), "format": fmt,
                           "field": field, "symmetry": symmetry}
        require(fmt == "coordinate" and field in ("integer", "real") and symmetry == "general"
                and rows == len(feat["rows"]) and cols == len(barcodes), f"Unexpected matrix header {entry['matrix']}")
        require(all(barcodes) and len(set(barcodes)) == cols, "Blank or duplicated barcodes")
        coo = scipy.io.mmread(gzip.GzipFile(fileobj=tar.extractfile("matrix.mtx.gz")))
    require(sp.issparse(coo) and coo.shape == (rows, cols) and coo.nnz == entries, "Matrix body disagrees with header")
    data = coo.data
    require(np.isfinite(data).all() and (data >= 0).all() and np.equal(np.floor(data), data).all(),
            "Raw matrix entries must be finite nonnegative integral counts")
    matrix = sp.csr_matrix((data.astype(np.int64), (coo.row, coo.col)), shape=coo.shape)
    del coo, data
    require(matrix.nnz == entries, "Duplicated matrix coordinates")
    matrix.eliminate_zeros()
    entry["matrix"].update(explicit_zero_entries=int(entries - matrix.nnz), all_feature_umis=int(matrix.sum()))
    rna = matrix[feat["ge"]]
    del matrix
    total = np.asarray(rna.sum(axis=0)).ravel()
    detected = np.bincount(rna.indices, minlength=cols)  # RNA features with a positive count, per barcode
    mito = np.asarray(rna[feat["mt"]].sum(axis=0)).ravel()
    fraction = np.full(cols, np.inf)
    np.divide(mito, total, out=fraction, where=total > 0)
    positive = total > 0
    base = positive & (detected <= qc["max_genes"]) & (fraction <= qc["max_mito_fraction"])
    entry["barcode_gates"] = {"listed": int(cols), "positive_rna": int(positive.sum()),
                              "above_max_genes": int((positive & (detected > qc["max_genes"])).sum()),
                              "above_max_mito_fraction": int((positive & (fraction > qc["max_mito_fraction"])).sum())}
    entry["rna_umis_all_barcodes"] = int(total.sum())
    sums = {}
    for name, low in (("primary", qc["min_genes"]), ("sensitivity", qc["sensitivity_min_genes"])):
        keep = base & (detected >= low)
        s = np.asarray(rna @ keep.astype(np.int64)).ravel()
        retained = int(s.sum())
        require(retained == int(total[keep].sum()), f"{name}: gene sums do not recover the retained total")
        entry[name] = {"min_genes": low, "below_min_genes": int((positive & (detected < low)).sum()),
                       "retained_barcodes": int(keep.sum()), "retained_rna_umis": retained,
                       "normalization_total": retained, "rna_features_detected_after_pooling": int((s > 0).sum()),
                       "median_detected_rna_features": float(np.median(detected[keep])) if keep.any() else None,
                       "pooled_mitochondrial_fraction": float(mito[keep].sum() / retained) if retained else None,
                       "median_mitochondrial_fraction": float(np.median(fraction[keep])) if keep.any() else None}
        sums[name] = {"sums": s, "total": retained}
    return sums


def libraries(part, archives, feat, design):
    pseudo = {}
    for donor, arms in design["donor_arms"].items():
        for arm, acc in arms.items():
            entry = part[acc] = {"donor": donor, "arm": arm, "file": archives[acc].name, "status": "running"}
            pseudo[acc] = library(entry, archives[acc], feat, design)
            entry.update(status="loaded", peak_rss_bytes=peak_rss_bytes())
    return pseudo


def finite_class(gain, margin):
    return "loss_or_tie" if gain <= 0 else "above_margin" if gain > margin else "positive_within_margin"


def direction_split(forecast, observed):
    labels = {-1: "negative", 0: "zero", 1: "positive"}
    f, y = np.sign(forecast), np.sign(observed)
    return {f"forecast_{labels[a]}_observed_{labels[b]}": int(((f == a) & (y == b)).sum())
            for a in labels for b in labels}


def score(part, scored, pseudo, feat, design, cutoff):
    """brief.md MEASUREMENT, DECISION RULE and diagnostics for one barcode cutoff."""
    names, margin, alpha = design["comparators"], design["minimum_gain"], design["alpha"]
    donors = design["donor_arms"]
    require(len(donors) == 2, "The registered interval formula assumes two donors")
    part["barcode_min_genes"] = design["cell_qc"]["min_genes" if cutoff == "primary" else "sensitivity_min_genes"]
    idx = np.array([feat["position"][f] for f in scored["feature_id"]], dtype=np.int64)
    n = len(idx)
    level = {}
    for acc, entry in pseudo.items():
        total = entry[cutoff]["total"]
        require(total > 0, f"{acc}: nonpositive retained RNA total")
        level[acc] = np.log2(1 + 1e6 * entry[cutoff]["sums"] / total)  # every RNA feature in the denominator
    Y = {d: level[a["treated"]][idx] - level[a["control"]][idx] for d, a in donors.items()}
    require(all(np.isfinite(y).all() for y in Y.values()), "Nonfinite donor contrast")
    F = {m: scored[m].to_numpy(dtype=float) for m in FORECASTS}
    part["genes"] = {"scored": n, "minimum": design["minimum_common_genes"],
                     "adequate": n >= design["minimum_common_genes"]}
    part["observed"] = {d: {"mean": float(y.mean()), "mean_square": float(np.mean(y ** 2)),
                            "exact_zero_genes": int((y == 0).sum())} for d, y in Y.items()}

    t = feat["target"]
    if t is None:
        engagement = {"status": "unavailable", "reason": "no unique ERG Gene Expression feature",
                      "feature_symbol_count": feat["counts"]["ERG"], "both_negative": False}
    else:
        engagement = {"status": "measured", "feature_id": feat["ids"][t],
                      "libraries": {acc: {"count": int(e[cutoff]["sums"][t]), "log2_1p_cpm": float(level[acc][t])}
                                    for acc, e in pseudo.items()},
                      "donors": {d: {"control": float(level[a["control"]][t]), "treated": float(level[a["treated"]][t]),
                                     "difference": float(level[a["treated"]][t] - level[a["control"]][t])}
                                 for d, a in donors.items()}}
        engagement["both_negative"] = all(v["difference"] < 0 for v in engagement["donors"].values())
    part["engagement"] = engagement

    mse = {d: {m: B166.mse(y, F[m]) for m in FORECASTS} for d, y in Y.items()}
    part["mse"] = {"donors": mse, "donor_mean": {m: float(np.mean([mse[d][m] for d in donors])) for m in FORECASTS}}
    t_crit = float(stats.t.ppf(1 - alpha / (2 * len(names)), len(donors) - 1))
    comparisons = part["comparisons"] = {}
    for b in names:
        g = {d: mse[d][b] - mse[d]["candidate"] for d in donors}
        g1, g2 = g.values()
        mean, spread = (g1 + g2) / 2, abs(g1 - g2)
        half = t_crit * spread / 2
        baseline = part["mse"]["donor_mean"][b]
        comparisons[b] = {
            "donor_gains": g, "donor_gain_positive": {d: v > 0 for d, v in g.items()}, "mean_gain": mean,
            "relative_mean_gain": mean / baseline if baseline > 0 else None, "class": finite_class(mean, margin),
            "abs_donor_gain_difference": spread, "se": spread / 2, "zero_dispersion": spread == 0,
            "bonferroni_simultaneous_95": {"t": t_crit, "half_width": half, "lower": mean - half, "upper": mean + half},
            "lower_bound_above_margin": mean - half > margin,
            "half_width_at_most_margin": spread <= 2 * margin / t_crit}

    reasons = []
    if not part["genes"]["adequate"]:
        reasons.append(f"{n} shared non-target genes, fewer than {design['minimum_common_genes']}")
    if not engagement["both_negative"]:
        reasons.append("ERG unavailable or nonnegative in at least one donor")
    means = [comparisons[b]["mean_gain"] for b in names]
    zero_each = all(comparisons["zero"]["donor_gain_positive"].values())
    pattern = ("UNINTERPRETABLE" if reasons else "NEGATIVE" if min(means) <= 0
               else "POSITIVE" if min(means) > margin and zero_each else "INTERMEDIATE")
    part["classification"] = {
        "pattern": pattern, "uninterpretable_reasons": reasons, "finite_pass": pattern == "POSITIVE",
        "each_donor_beats_zero": zero_each, "comparator_classes": {b: comparisons[b]["class"] for b in names},
        "observed_comparison_only": bool(reasons),
        "population_interval_condition": all(c["lower_bound_above_margin"] and not c["zero_dispersion"]
                                             for c in comparisons.values()),
        "population_qualification": "not claimed: also requires independent donor sampling and measurement "
                                    "exchangeability, which one library per donor and arm cannot establish",
        "minimum_attainable_two_sided_sign_test_p": float(stats.binomtest(2, 2).pvalue),
        "interval_assumptions": "iid Gaussian donor gains, conditional on both training datasets, their shared "
                                "protocols and this gene set; not diagnosable with two donors"}

    zero_genes = np.sum([e[cutoff]["sums"][idx] for e in pseudo.values()], axis=0) == 0
    contributions = {}
    for b in names:
        by = {}
        for d, y in Y.items():
            c = (y - F[b]) ** 2 - (y - F["candidate"]) ** 2
            groups = {name: {"genes": int(mask.sum()), "weighted_contribution": float(c[mask].sum() / n),
                             "within_group_mean": float(c[mask].mean()) if mask.any() else None}
                      for name, mask in (("zero_in_all_four_libraries", zero_genes), ("complement", ~zero_genes))}
            check_equal(sum(v["weighted_contribution"] for v in groups.values()), comparisons[b]["donor_gains"][d],
                        f"{cutoff} {b} {d} zero-count decomposition")
            by[d] = groups
        by["donor_mean"] = {k: float(np.mean([by[d][k]["weighted_contribution"] for d in donors])) for k in by[d]}
        check_equal(sum(by["donor_mean"].values()), comparisons[b]["mean_gain"], f"{cutoff} {b} mean decomposition")
        contributions[b] = by
    nonzero = [m for m in FORECASTS if m != "zero"]
    part["diagnostics"] = {
        "zero_count_genes": int(zero_genes.sum()), "zero_count_contributions": contributions,
        "alignment_and_penalty_vs_zero": {d: {m: B166.decompose(y, F[m], mse[d]["zero"] - mse[d][m]) for m in nonzero}
                                          for d, y in Y.items()},
        "gene_correlations": {d: {m: B166.correlations(y, F[m]) for m in nonzero} for d, y in Y.items()},
        "direction_split": {d: {m: direction_split(F[m], y) for m in nonzero} for d, y in Y.items()},
        "training_profile_correlation": B166.correlations(F["candidate"], F["aortic"])}


def qc_dependence(part, primary, sensitivity, design):
    p, s = primary["classification"], sensitivity["classification"]
    differs = [b for b in design["comparators"] if p["comparator_classes"][b] != s["comparator_classes"][b]]
    part.update(primary_pattern=p["pattern"], sensitivity_pattern=s["pattern"], comparator_classes_differ=differs,
                qc_dependent=p["pattern"] != s["pattern"] or bool(differs),
                note="The primary outcome stands; the sensitivity reuses the same donors and genes.")


# -------------------------------------------------------------------------------------------------- driver

def freeze_run(rec, records, output, design_raw, out, storage):
    _, failed = chain(rec, records, output, [
        ("registration", registration, lambda p: (design_raw,)),
        ("forecast_source", forecast_source, lambda p: (p["registration"],)),
        ("target_inputs", target_inputs, lambda p: (p["registration"],)),
        ("features", features, lambda p: (p["target_inputs"],)),
        ("roster", roster, lambda p: (p["forecast_source"], p["features"], p["registration"])),
        ("issue", issue, lambda p: (p["roster"], out)),
    ])
    rec["status"] = "issued" if failed is None else rec[failed]["status"]


def production_run(rec, records, output, design_raw, out, storage):
    products, failed = chain(rec, records, output, [
        ("registration", registration, lambda p: (design_raw,)),
        ("issuance", issuance, lambda p: (storage, rec, records)),
        ("forecast_source", forecast_source, lambda p: (p["registration"],)),
        ("target_inputs", target_inputs, lambda p: (p["registration"],)),
        ("features", features, lambda p: (p["target_inputs"],)),
        ("roster", roster, lambda p: (p["forecast_source"], p["features"], p["registration"])),
        ("frozen_vector", frozen_vector, lambda p: (p["issuance"], p["roster"], rec)),
        ("libraries", libraries, lambda p: (p["target_inputs"], p["features"], p["registration"])),
    ])
    cutoffs = ("primary", "sensitivity")
    if failed:
        for key in (*cutoffs, "qc_dependence"):
            B166.skipped(rec, key, failed)
        rec["status"] = rec[failed]["status"]
        return
    design = products["registration"]
    for key in cutoffs:  # independent stages: a failed sensitivity leaves the primary intact
        B166.stage(rec, key, score, products["frozen_vector"], products["libraries"], products["features"], design, key)
        B166.save(output, records)
    if all(rec[k]["status"] == "completed" for k in cutoffs):
        B166.stage(rec, "qc_dependence", qc_dependence, rec["primary"], rec["sensitivity"], design)
    else:
        B166.skipped(rec, "qc_dependence", "primary and sensitivity")
    if rec["primary"]["status"] != "completed":
        rec["status"] = rec["primary"]["status"]
    else:
        rec["status"] = ("completed" if all(rec[k]["status"] == "completed" for k in ("sensitivity", "qc_dependence"))
                         else "partial_failure")
        rec["pattern"] = rec["primary"]["classification"]["pattern"]


def main():
    out, mode, storage = destination()
    output = out / "results.json"
    raw = {name: (HERE / name).read_bytes() for name in ("design.yaml", "brief.md", "inputs.sha256")}
    rec = {"status": "running", "mode": mode, "hypothesis": HYPOTHESIS, "deterministic": True, "seeds": [],
           "runs": 1, "registration_sha256": {**{f"{REL}/{k}": hashlib.sha256(v).hexdigest() for k, v in raw.items()},
                                              f"{REL}/measure.py": file_sha256(Path(__file__)),
                                              B166_PATH: PINS[B166_PATH]},
           "environment": environment(out), "started_utc": now()}
    records = {FREEZE if mode == "freeze" else EXP: rec}
    B166.save(output, records)
    try:
        with threadpool_limits(limits=CPUS):
            rec["environment"]["thread_pools"] = threads()
            run = freeze_run if mode == "freeze" else production_run
            run(rec, records, output, raw["design.yaml"], out, storage)
            rec["environment"]["thread_pools_final"] = threads()
    except Exception as exc:  # Driver failure outside a stage: keep every completed stage and the traceback.
        rec.update(status="crashed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
        print(rec["traceback"], file=sys.stderr, flush=True)
    rec.update(finished_utc=now())
    rec["environment"]["peak_rss_bytes"] = peak_rss_bytes()
    B166.save(output, records)
    print(json.dumps({"results": str(output), "mode": mode, "status": rec["status"], "pattern": rec.get("pattern")}),
          flush=True)
    for name, part in rec.items():
        if isinstance(part, dict) and "reason" in part:
            print(f"  {name}: {part['status']}: {part['reason']}", file=sys.stderr, flush=True)
    return int(rec["status"] not in ("issued", "completed"))


if __name__ == "__main__":
    sys.exit(main())
