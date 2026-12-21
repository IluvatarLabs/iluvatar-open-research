#!/usr/bin/env python3
r"""exp_153_erg_forecast (H153A, iteration 153): frozen signed ERG-target forecast on GSE292727 24 h siERG.

Implements experiments/batch_153/brief.md and design.yaml as registered. Two dispatches, one
local CPU each, deterministic (no seeds, resampling or random draws). From the repository root:

freeze reads only the roster metadata (holdout.tsv, runs.tsv, GEO series matrix), CollecTRI, the Lai table,
the two ID-only manifests and the batch 150 model. It writes forecast.tsv (direct targets and the ten
expression-matched control sets, long format), eligibility.tsv.gz and results.json. It never opens or hashes
the eight NCBI count objects or the Salmon matrix.
production requires the freeze forecast.tsv whose SHA-256 equals the first token of
experiments/batch_153/frozen.sha256, rebuilds it from the same blind inputs and requires identical bytes,
then scores the NCBI primary and the same-roster Salmon sensitivity with every registered diagnostic.
Conventions follow experiments/batch_150/measure.py (NAS checks, git-pinned registration, staged results).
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
import subprocess
import sys
import traceback
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "1"  # design.yaml compute: one local CPU
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
REL = "experiments/batch_153"
PIN = "b6328cccbc01409669b4856e8d7c3eccab05e54d"  # registration commit
EXP, HYPOTHESIS = "exp_153_erg_forecast", "H153A"
NAS = Path("<DATA_ROOT>")
MODES = ("freeze", "production")
ARMS = ("control", "treated")
FORECAST = "forecast.tsv"
TF, TF_GENEID = "ERG", "2078"  # brief.md: ERG is human NCBI GeneID 2078
GENEID = r"[1-9][0-9]*"
REPO_INPUTS = (f"{REL}/holdout.tsv", f"{REL}/runs.tsv")  # registered repository files; all data are on the NAS
IDENTITY = ("PECAM1", "VWF", "CDH5", "CLDN5", "KDR", "EMCN")  # experiments/batch_146/design.yaml:98-104
OMITTED = "FGF2"  # brief.md: its only ERG reference is an electroretinogram study (sources.md)
TITLE = {"control": "TeloHAEC 24hr Ctrl siRNA treated RNA-seq rep {}",
         "treated": "TeloHAEC 24hr ERG siRNA treated RNA-seq rep {}"}
TREATMENT = {"control": "24hr Ctrl siRNA", "treated": "24hr ERG siRNA"}
COLUMNS = ("set", "role", "target_symbol", "target_GeneID", "sign", "sign_decision", "symbol", "GeneID", "f",
           "external_mean", "target_external_mean", "distance", "collectri_references")
ENDPOINTS = ("direct_gain_over_zero", "excess_gain_over_matched_sets")  # design.yaml endpoints
MEASURE = ("y = treated minus control log2(1 + 1e6 * count / full library total) per replicate block; "
           "f = -sign * b; gain g = mean over direct targets of y^2 - (y - f)^2 = 2 f y - f^2; matched-set gain G_k is "
           "the same mean over set k (each control carries its target's f); h = g - mean_k G_k. Equal weight per gene "
           "and block; point estimates are block means, equal to the gains on the mean response (affine form).")
DECISION = ("Sample: with adequate inputs and ERG mean contrast < 0, both point estimates > margin qualify, otherwise "
            "misses. Population (paired t, df = blocks - 1, two-sided 97.5% per endpoint): both lower bounds > margin "
            "supported conditional on the sampling model; either upper bound < margin excluded under the model; "
            "otherwise unresolved; zero block SD makes intervals and tests unavailable. Holm over the two one-sided "
            "tests is supporting only.")
SAMPLING = ("Four numbered culture replicates of one immortalized aortic endothelial line, each a block of one treated "
            "and one control library. Genes and matched sets add no biological degrees of freedom. No donor-population "
            "claim.")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def need(S, *keys):
    missing = [k for k in keys if k not in S]
    require(not missing, f"Unavailable after an earlier failed stage: {missing}")
    return [S[k] for k in keys]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def destination():
    """Archival analysis module."""
    dev = NAS.stat().st_dev  # Triggers autofs; then require the backing CIFS mount (batch 150 measure.py:108-128).
    mounts = (line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == f"{os.major(dev)}:{os.minor(dev)}" and m[4] == str(NAS) and m[m.index("-") + 1] == "cifs"
                for m in mounts), f"{NAS} requires a mounted CIFS share")
    storage = (ROOT / "data/runs/iteration_153").resolve(strict=True)
    require(storage == (BATCH / "storage").resolve(strict=True) and storage.is_relative_to(NAS)
            and storage.stat().st_dev == dev, f"Batch storage must be iteration_153 on {NAS}: {storage}")
    value = os.environ.get("CLAUDE_PROJECT_DIR", "")
    ledger = Path(value)
    require(value and ledger.is_absolute() and ledger.parent == storage and ledger.name in MODES
            and ledger.resolve(strict=True) == ledger and ledger.is_dir() and ledger.stat().st_dev == dev,
            f"Set CLAUDE_PROJECT_DIR to {storage}/freeze or {storage}/production")
    for directory in (ledger / ".marvin", ledger / ".marvin/dispatch-jobs"):  # The dispatcher's job ledger.
        if directory.exists() or directory.is_symlink():
            require(directory.resolve(strict=True) == directory and directory.is_dir()
                    and directory.stat().st_dev == dev, f"Invalid job ledger directory {directory}")
    out = ledger / REL
    out.mkdir(parents=True, exist_ok=True)
    require(out.resolve(strict=True) == out and out.is_dir() and out.stat().st_dev == dev, f"Invalid output {out}")
    return out, ledger.name, storage


def atomic_write(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save(out, record):
    text = json.dumps({EXP: record}, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    atomic_write(out / "results.json", text.encode("utf-8"))


def write_table(frame, name, out):
    buffer = io.BytesIO()
    frame.to_csv(buffer, sep="\t", index=False, na_rep="NA", compression={"method": "gzip", "mtime": 0})
    atomic_write(out / name, buffer.getvalue())
    return {"file": name, "sha256": sha256(buffer.getvalue()), "rows": len(frame)}


def section(fn, S, *args):
    """Run one stage; its products enter S only when its record is complete and strict-JSON safe."""
    try:
        record, products = fn(S, *args)
        json.dumps(record, allow_nan=False)
    except Exception as exc:
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
        print(f"FAILED {fn.__name__}: {error}", file=sys.stderr, flush=True)
        return {"status": "failed", "error": error}
    S.update(products)
    return record


def registered(rel):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{PIN}:{rel}"])


def registration(rec, mode):
    """Registered design and manifests from the registration commit, and a digest-verifying reader."""
    texts = {n: registered(f"{REL}/{n}") for n in ("brief.md", "design.yaml", "holdout.tsv", "runs.tsv", "inputs.sha256")}
    rec["registration"] = {"commit": PIN, "sha256": {n: sha256(v) for n, v in texts.items()}}
    design = yaml.safe_load(texts["design.yaml"])
    require(design["experiment"] == EXP and design["hypotheses"] == [HYPOTHESIS]
            and design["metadata"] == f"{REL}/holdout.tsv" and design["run_index"] == f"{REL}/runs.tsv"
            and design["hashes"] == f"{REL}/inputs.sha256" and tuple(design["endpoints"]) == ENDPOINTS,
            "Registered design.yaml does not name the H153A experiment, manifests and endpoints")
    holdout = list(csv.DictReader(io.StringIO(texts["holdout.tsv"].decode()), delimiter="\t"))
    runs = list(csv.DictReader(io.StringIO(texts["runs.tsv"].decode()), delimiter="\t"))
    expected = {}
    for line in texts["inputs.sha256"].decode().splitlines():
        digest, rel = line.split()
        require(rel not in expected, f"{rel} pinned twice")
        expected[rel] = {"sha256": digest}
    for row in runs:
        require(expected.get(row["path"], {}).get("sha256") == row["sha256"],
                f"runs.tsv and inputs.sha256 disagree for {row['path']}")
        expected[row["path"]]["md5"] = row["md5"]
    names = {Path(rel).name: rel for rel in expected}
    require(len(names) == len(expected), "Pinned input file names must be unique")
    withheld = {row["path"] for row in runs} | {names["timecourse.csv.gz"]}  # Outcome-bearing count files.
    cache, dev = {}, NAS.stat().st_dev
    for rel in expected:
        rec["inputs"][rel] = {"expected": expected[rel], "status": "not_read"}

    def read(rel):
        if rel in cache:
            return cache[rel]
        entry = rec["inputs"][rel]
        if mode == "freeze" and rel in withheld:
            entry["status"] = "withheld_not_opened"
            raise PermissionError(f"freeze never opens outcome-bearing {rel}")
        try:
            path = (ROOT / rel).resolve(strict=True)
            require((path.is_relative_to(NAS) and path.stat().st_dev == dev) or rel in REPO_INPUTS,
                    f"Input outside the mounted NAS: {rel} -> {path}")
            raw = path.read_bytes()
            entry["observed"] = {k: hashlib.new(k, raw, usedforsecurity=False).hexdigest() for k in expected[rel]}
            entry["bytes"] = len(raw)
            require(entry["observed"] == expected[rel], f"Digest mismatch for {rel}")
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        entry["status"] = "verified"
        cache[rel] = raw
        return raw

    for rel in expected:  # Blind inputs now; outcome files only in production after the frozen forecast verifies.
        if rel in withheld:
            if mode == "freeze":
                rec["inputs"][rel]["status"] = "withheld_not_opened"
            continue
        try:
            read(rel)
        except Exception:  # Recorded in rec["inputs"]; a consuming stage raises again.
            pass
    return design, {"read": read, "rel": names, "withheld": withheld, "holdout": holdout, "runs": runs}


def series_matrix(raw):
    """GEO series-matrix !Sample_ rows (quoted, tab-separated) keyed by row name; columns follow the GSM row."""
    fields = {}
    for row in csv.reader(io.StringIO(gzip.decompress(raw).decode("utf-8")), delimiter="\t"):
        if row and row[0].startswith("!Sample_"):
            fields.setdefault(row[0], []).append(row[1:])
    gsms = fields["!Sample_geo_accession"][0]
    require(len(set(gsms)) == len(gsms), "Duplicate GSM in the series matrix")
    return fields, gsms


def sample(fields, gsms, gsm):
    require(gsms.count(gsm) == 1, f"{gsm} is not exactly once in the series matrix")
    i = gsms.index(gsm)
    characteristics = {}
    for line in fields["!Sample_characteristics_ch1"]:
        key, sep, value = line[i].partition(": ")
        require(sep and key not in characteristics, f"{gsm}: unparseable characteristic {line[i]!r}")
        characteristics[key] = value
    return {"title": [r[i] for r in fields["!Sample_title"]], "library": [r[i] for r in fields["!Sample_description"]],
            "relation": [r[i] for r in fields["!Sample_relation"]], "characteristics": characteristics}


def roster(S):
    """Sample identity: holdout.tsv, runs.tsv and GEO metadata must agree exactly. No expression is read."""
    holdout, runs = S["holdout"], S["runs"]
    require(len(holdout) == 8 and sorted((int(r["replicate"]), r["arm"]) for r in holdout)
            == [(k, a) for k in range(1, 5) for a in ARMS], "holdout.tsv needs one control and one treated per block 1-4")
    require(len({r["GSM"] for r in holdout}) == len({r["library"] for r in holdout}) == 8, "Duplicate GSM or library")
    run_of = {r["GSM"]: r for r in runs}
    require(len(runs) == 8 and set(run_of) == {r["GSM"] for r in holdout} and len({r["run"] for r in runs}) == 8
            and len({r["biosample"] for r in runs}) == 8, "runs.tsv does not hold one unique run per registered GSM")
    fields, gsms = series_matrix(S["read"](S["rel"]["erg-metadata.gz"]))
    libraries = []
    for h in sorted(holdout, key=lambda r: (int(r["replicate"]), ARMS.index(r["arm"]))):
        gsm, rep, arm, run = h["GSM"], int(h["replicate"]), h["arm"], run_of[h["GSM"]]
        m = sample(fields, gsms, gsm)
        c = m["characteristics"]
        checks = {"runs_library": run["library"] == h["library"],
                  "runs_path": run["path"] == f"{REL}/storage/sources/{run['run']}.tsv",
                  "title": m["title"] == [TITLE[arm].format(rep)], "treatment_time": c.get("treatment") == TREATMENT[arm],
                  "batch": c.get("batch") == str(rep), "cell_line": c.get("cell line") == "TeloHAEC",
                  "library": m["library"] == [f"Library name: {h['library']}"],
                  "biosample": f"BioSample: https://www.ncbi.nlm.nih.gov/biosample/{run['biosample']}" in m["relation"]}
        require(all(checks.values()), f"{gsm} identity disagrees: {[k for k, ok in checks.items() if not ok]}")
        libraries.append({"replicate": rep, "arm": arm, "GSM": gsm, "library": h["library"], "run": run["run"],
                          "biosample": run["biosample"], "path": run["path"], "title": m["title"][0],
                          "treatment": c["treatment"], "batch": c["batch"]})
    blocks = [{"replicate": k, **{a: next(x["GSM"] for x in libraries if (x["replicate"], x["arm"]) == (k, a))
                                  for a in ARMS}} for k in range(1, 5)]
    record = {"status": "verified", "libraries": libraries, "blocks": blocks,
              "rule": "Blocks are the GEO batch numbers, equal to the title replicate numbers; arms from exact "
                      "titles and 24 h treatment characteristics; runs joined by GSM, library and BioSample."}
    return record, {"libraries": libraries, "blocks": blocks}


def forecast_bytes(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(COLUMNS)
    for row in rows:  # repr gives the shortest exact round-trip float text, so the bytes are reproducible.
        writer.writerow([repr(row[c]) if isinstance(row[c], float) else row[c] for c in COLUMNS])
    return buffer.getvalue().encode("utf-8")


def parse_forecast(raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t"))
    require(rows and tuple(rows[0]) == COLUMNS, f"{FORECAST} columns must be {COLUMNS}")
    R = pd.DataFrame(rows)
    for column in ("set", "sign"):
        R[column] = R[column].astype(int)
    for column in ("f", "external_mean", "target_external_mean", "distance"):
        R[column] = R[column].map(float)
    return R


def coverage(R, design):
    """Registered coverage floor, both signs and ten complete disjoint matched sets (brief UNINTERPRETABLE list)."""
    direct, controls = R[R["set"] == 0], R[R["set"] > 0]
    sets, minimum = sorted(set(controls["set"])), int(design["minimum_targets"])
    sizes = {str(k): int((controls["set"] == k).sum()) for k in sets}
    record = {"direct_targets": len(direct), "activating": int((direct["sign"] > 0).sum()),
              "repressing": int((direct["sign"] < 0).sum()), "matched_sets": len(sets), "set_sizes": sizes,
              "controls": len(controls), "unique_controls": int(controls["symbol"].nunique())}
    reasons = []
    if len(direct) < minimum:
        reasons.append(f"{len(direct)} matched non-self targets; registered minimum {minimum}")
    if not record["activating"] or not record["repressing"]:
        reasons.append("absent sign: the direct set needs at least one activating and one repressing target")
    if (sets != list(range(1, int(design["matching_sets"]) + 1)) or any(v != len(direct) for v in sizes.values())
            or record["unique_controls"] != len(controls) or controls["symbol"].isin(direct["symbol"]).any()):
        reasons.append("insufficient controls: matched sets are incomplete or not disjoint")
    record.update(adequate=not reasons, reasons=reasons)
    return record


def construct(S, design):
    """The registered roster and forecast from blind inputs only. Returns (forecast bytes or None, record, table)."""
    read, rel = S["read"], S["rel"]
    b, n_sets = float(design["forecast_amplitude"]), int(design["matching_sets"])
    model = json.loads(read(rel["model.json"]))
    coefficient = model["fits"]["prior_only"]["coefficients"]["signed_prior"]
    require(model.get("status") == "completed" and coefficient == b,
            f"design forecast_amplitude {b!r} differs from the batch 150 prior_only signed_prior {coefficient!r}")
    ncbi = read(rel["ncbi-ids.txt"]).decode("ascii").splitlines()
    require(all(re.fullmatch(GENEID, x) for x in ncbi) and len(set(ncbi)) == len(ncbi),
            "ncbi-ids.txt must list unique NCBI GeneIDs")
    ncbi = set(ncbi)
    salmon_names = read(rel["feature-names.txt"]).decode("utf-8").splitlines()
    names = Counter(salmon_names)
    lai = pd.read_csv(io.BytesIO(read(rel["lai_features.tsv.gz"])), sep="\t", compression="gzip", dtype=str,
                      keep_default_na=False)
    labels = [c for c in lai.columns if c.startswith("mean_")]
    require(labels and {"symbol", "GeneID", "stage"} <= set(lai.columns), "Lai table lacks symbol/GeneID/stage/mean_")
    means = lai[labels].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    lai["finite_means"] = np.isfinite(means).all(axis=1)
    lai["external_mean"] = np.where(lai["finite_means"], means.mean(axis=1), np.nan)  # unweighted over Lai labels
    eligible = lai[lai["stage"] == "eligible"]
    by_symbol = dict(tuple(eligible.groupby("symbol", sort=False)))
    id_count = eligible["GeneID"].value_counts()

    def identity(symbol):
        """None if symbol passes every registered identity and eligibility filter, else the first failure."""
        if names[symbol] != 1:
            return "absent_from_salmon_row_names" if names[symbol] == 0 else "duplicated_in_salmon_row_names"
        rows = by_symbol.get(symbol)
        if rows is None:
            stages = sorted(set(lai.loc[lai["symbol"] == symbol, "stage"]))
            return "lai_not_eligible:" + (",".join(stages) or "absent")
        if len(rows) > 1:
            return "duplicated_lai_eligible_symbol"
        gid = rows["GeneID"].iloc[0]
        if not re.fullmatch(GENEID, gid):
            return "invalid_geneid"
        if id_count[gid] > 1:
            return "duplicated_lai_eligible_geneid"
        if gid not in ncbi:
            return "geneid_absent_from_ncbi_ids"
        if not rows["finite_means"].iloc[0]:
            return "nonfinite_external_mean"
        return None

    def lai_id(symbol):
        rows = by_symbol.get(symbol)
        return rows["GeneID"].iloc[0] if rows is not None and len(rows) == 1 else None

    net = pd.read_csv(io.BytesIO(read(rel["collectri.csv"])), dtype=str, keep_default_na=False)
    require({"source", "target", "weight", "references", "sign_decision"} <= set(net.columns), "CollecTRI columns")
    erg = net[net["source"] == TF].assign(sign=lambda x: pd.to_numeric(x["weight"], errors="coerce"))
    require(len(erg) and erg["sign"].isin([1.0, -1.0]).all(), "ERG CollecTRI weights must be exactly +1 or -1")
    annotated = sorted(set(erg["target"]))  # Python string order is Unicode code-point order.
    targets, excluded = [], {}
    for symbol in annotated:
        rows = erg[erg["target"] == symbol]
        signs = sorted(set(rows["sign"]))
        info = {"collectri_rows": len(rows), "signs": [int(s) for s in signs],
                "sign_decision": ";".join(sorted(set(rows["sign_decision"]))),
                "references": ";".join(sorted(set(";".join(rows["references"]).split(";")) - {""}))}
        why = "ERG_itself" if symbol == TF else "conflicting_signs" if len(signs) != 1 else identity(symbol)
        if why:
            excluded[symbol] = {"reason": why, **info}
        else:
            row = by_symbol[symbol].iloc[0]
            targets.append({"symbol": symbol, "GeneID": row["GeneID"], "sign": int(signs[0]),
                            "external_mean": float(row["external_mean"]), **info})

    pool, status = {}, []
    for row in eligible.itertuples():
        if row.symbol == TF or row.GeneID == TF_GENEID:
            why = "ERG"
        elif row.symbol in excluded or any(t["symbol"] == row.symbol for t in targets):
            why = "erg_annotated"
        else:
            why = identity(row.symbol)
        status.append(why or "control_pool")
        if why is None:
            pool[row.symbol] = (row.GeneID, float(row.external_mean))

    n = len(targets)
    rows_out, used, pairings = [], {}, {}
    if len(pool) >= n_sets * n:
        for t in targets:  # Ascending code-point order of the exact symbols; nearest unused, ties by symbol.
            nearest = sorted((abs(m - t["external_mean"]), s) for s, (_, m) in pool.items() if s not in used)[:n_sets]
            f = -t["sign"] * b
            base = {"target_symbol": t["symbol"], "target_GeneID": t["GeneID"], "sign": t["sign"],
                    "sign_decision": t["sign_decision"], "f": f, "target_external_mean": t["external_mean"],
                    "collectri_references": t["references"]}
            rows_out.append({**base, "set": 0, "role": "direct", "symbol": t["symbol"], "GeneID": t["GeneID"],
                             "external_mean": t["external_mean"], "distance": 0.0})
            for k, (distance, s) in enumerate(nearest, 1):
                used[s] = k
                rows_out.append({**base, "set": k, "role": "control", "symbol": s, "GeneID": pool[s][0],
                                 "external_mean": pool[s][1], "distance": distance})
            pairings[t["symbol"]] = {"external_mean": t["external_mean"], "controls": [s for _, s in nearest],
                                     "distances": [d for d, _ in nearest]}
    raw = forecast_bytes(rows_out) if rows_out else None
    if raw is not None:
        cover = coverage(parse_forecast(raw), design)
    else:
        cover = {"adequate": False, "direct_targets": n, "reasons": [
            f"insufficient controls: pool of {len(pool)} for {n_sets} x {n} required"] + (
            [f"{n} matched non-self targets; registered minimum {design['minimum_targets']}"]
            if n < int(design["minimum_targets"]) else [])}

    table = eligible[["symbol", "GeneID", "stage", "external_mean"]].assign(status=status)
    table["matched_set"] = table["symbol"].map(used).astype("Int64")
    table.loc[table["symbol"].isin([t["symbol"] for t in targets]), "status"] = "direct_target"
    table = pd.concat([table, lai.loc[lai["stage"] != "eligible", ["symbol", "GeneID", "stage", "external_mean"]]
                       .assign(status=lambda x: "lai_stage:" + x["stage"])], ignore_index=True)
    decisions = Counter(t["sign_decision"] for t in targets)
    record = {
        "rule": "Direct: exact source == 'ERG' CollecTRI targets with one concordant +/-1 sign, ERG excluded, unique in "
                "the Salmon row-name manifest, one Lai stage=eligible row with a unique numeric GeneID present in the "
                "NCBI ID manifest and finite means over every mean_ column. Controls: the same filters on Lai eligible "
                "rows, minus every ERG-annotated symbol and ERG. Targets in code-point order take the ten nearest unused "
                "controls by |external mean difference|, ties by symbol; the k-th nearest forms matched set k and "
                "carries its target's f = -sign * b.",
        "forecast_amplitude_b": b, "batch150_prior_only_signed_prior": coefficient,
        "manifests": {"ncbi_ids": len(ncbi), "salmon_row_names": len(salmon_names),
                      "salmon_unique_row_names": len(names)},
        "lai": {"rows": len(lai), "eligible_rows": len(eligible), "labels": [c.removeprefix("mean_") for c in labels]},
        "tf": {"symbol": TF, "registered_geneid": TF_GENEID, "lai_geneid": lai_id(TF),
               "lai_stages": sorted(set(lai.loc[lai["symbol"] == TF, "stage"])), "in_ncbi_ids": TF_GENEID in ncbi,
               "salmon_row_name_count": names[TF]},
        "identity_panel_geneids": {s: lai_id(s) for s in IDENTITY},
        "collectri": {"erg_rows": len(erg), "annotated_symbols": annotated,
                      "row_signs": {"+1": int((erg["sign"] > 0).sum()), "-1": int((erg["sign"] < 0).sum())},
                      "row_sign_decisions": dict(Counter(erg["sign_decision"]))},
        "excluded_annotations": excluded,
        "direct_targets": [{k: t[k] for k in ("symbol", "GeneID", "sign", "sign_decision", "external_mean",
                                               "collectri_rows")} for t in targets],
        "represented": {"activating": sum(t["sign"] > 0 for t in targets),
                        "repressing": sum(t["sign"] < 0 for t in targets), "sign_decisions": dict(decisions),
                        "regulon_default_signs": decisions.get("regulon", 0), "pmid_signs": decisions.get("PMID", 0)},
        "control_pool": {"size": len(pool), "required": n_sets * n, "eligible_rows_by_status": dict(Counter(status))},
        "pairings": pairings,
        "matched_sets": {str(k): {"mean_external_mean": float(np.mean([pool[s][1] for s, v in used.items() if v == k])),
                                  "max_distance": max(p["distances"][k - 1] for p in pairings.values())}
                         for k in range(1, n_sets + 1)} if pairings else {},
        "coverage": cover,
    }
    return raw, record, table


def freeze(S, design, out):
    raw, record, table = construct(S, design)
    if raw is not None:
        atomic_write(out / FORECAST, raw)
        require(sha256((out / FORECAST).read_bytes()) == sha256(raw), f"{FORECAST} did not persist intact")
        record["forecast"] = {"file": FORECAST, "sha256": sha256(raw), "bytes": len(raw), "columns": list(COLUMNS),
                              "rows": raw.count(b"\n") - 1}
    record["eligibility"] = write_table(table, "eligibility.tsv.gz", out)
    record["status"] = "frozen" if record["coverage"]["adequate"] else "insufficient_coverage"
    return record, {}


def frozen(S, design, storage):
    """Production: the issued freeze, unchanged and reproducible from the registered blind construction."""
    issued = (BATCH / "frozen.sha256").read_text(encoding="utf-8").split()
    require(issued and re.fullmatch(r"[0-9a-f]{64}", issued[0]), "frozen.sha256 must start with a SHA-256 digest")
    source = storage / "freeze" / REL
    path = source / FORECAST
    require(path.resolve(strict=True) == path and path.stat().st_dev == NAS.stat().st_dev, f"Invalid {path}")
    raw = path.read_bytes()
    digest = sha256(raw)
    require(digest == issued[0], f"{path} SHA-256 {digest} differs from the issued {issued[0]}")
    prior = json.loads((source / "results.json").read_text(encoding="utf-8"))[EXP]
    require(prior.get("mode") == "freeze" and prior.get("status") == "frozen"
            and prior["freeze"]["forecast"]["sha256"] == digest, "The freeze ledger does not record this forecast")
    rebuilt, record, _ = construct(S, design)
    require(rebuilt == raw, "The registered blind construction no longer reproduces the issued forecast")
    R = parse_forecast(raw)
    cover = coverage(R, design)
    require(record["tf"]["lai_geneid"] == TF_GENEID, f"Lai maps ERG to {record['tf']['lai_geneid']}, not {TF_GENEID}")
    return ({"status": "verified", "issued": issued, "forecast": str(path), "forecast_sha256": digest,
             "rebuilt_identical": True, "freeze_status": prior["status"],
             "measure_unchanged_since_freeze": prior["hashes"]["script_sha256"] == sha256(Path(__file__).read_bytes()),
             "coverage": cover},
            {"R": R, "construction": record, "coverage": cover})


def ncbi_counts(S):
    """Primary: NCBI run-level gene counts (header Geneid, <run>_count), full per-run totals, GeneID strings."""
    libraries, read = need(S, "libraries", "read")
    manifest = set(read(S["rel"]["ncbi-ids.txt"]).decode("ascii").splitlines())
    counts, qc = {}, []
    for lib in libraries:
        column = f"{lib['run']}_count"
        frame = pd.read_csv(io.BytesIO(read(lib["path"])), sep="\t", dtype=str, keep_default_na=False)
        require(list(frame.columns) == ["Geneid", column], f"{lib['run']} header {list(frame.columns)}")
        ids = frame["Geneid"]
        require(ids.str.fullmatch(GENEID).all() and ids.is_unique, f"{lib['run']}: GeneIDs must be unique and numeric")
        values = pd.to_numeric(frame[column], errors="coerce").set_axis(ids)
        v = values.to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            invalid = int((~np.isfinite(v) | (v < 0)).sum())
        require(invalid == 0, f"{lib['run']}: {invalid} nonnumeric, nonfinite or negative counts")
        total = float(v.sum())
        require(total > 0, f"{lib['run']}: nonpositive library total")
        counts[lib["GSM"]] = values
        qc.append({**{k: lib[k] for k in ("replicate", "arm", "GSM", "library", "run")}, "library_total": total,
                   "gene_rows": len(v), "detected_genes": int((v > 0).sum()), "noninteger_values": int((v % 1 != 0).sum())})
    shared = set.intersection(*(set(c.index) for c in counts.values()))
    E = pd.concat({g: np.log2(1 + 1e6 * c / c.sum()) for g, c in counts.items()}, axis=1, join="inner")
    C = pd.concat(counts, axis=1, join="inner")
    record = {"status": "completed", "source": "NCBI SRA run-level gene counts (runs.tsv objects)", "libraries": qc,
              "shared_geneids": len(shared), "ids_match_manifest": shared == manifest,
              "manifest_only": len(manifest - shared), "counts_only": len(shared - manifest)}
    return record, {"ncbi_E": E, "ncbi_C": C}


def salmon_counts(S):
    """Sensitivity: submitter Salmon matrix, fractional counts allowed, full-library totals over every row."""
    libraries, read = need(S, "libraries", "read")
    manifest = read(S["rel"]["feature-names.txt"]).decode("utf-8").splitlines()
    text = gzip.decompress(read(S["rel"]["timecourse.csv.gz"])).decode("utf-8")
    header = next(csv.reader(io.StringIO(text)))
    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, header=None, skiprows=1)
    require(frame.shape[1] == len(header), f"{frame.shape[1]} fields per row vs {len(header)} header fields")
    names = frame[0].tolist()
    record = {"source": "GEO submitter Salmon matrix (timecourse.csv.gz)", "header": header, "rows": len(names),
              "row_names_match_manifest": names == manifest, "unique_row_names": len(set(names)) == len(names)}
    for lib in libraries:
        require(header.count(lib["library"]) == 1, f"Salmon header must name {lib['library']} exactly once")
    values = frame[[header.index(lib["library"]) for lib in libraries]].apply(pd.to_numeric, errors="coerce")
    values = values.set_axis([lib["GSM"] for lib in libraries], axis=1).set_axis(names, axis=0)
    v = values.to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        invalid = {g: int(n) for g, n in zip(values.columns, (~np.isfinite(v) | (v < 0)).sum(axis=0))}
    totals = values.sum(axis=0)
    record["libraries"] = [{**{k: lib[k] for k in ("replicate", "arm", "GSM", "library")},
                            "library_total": float(totals[lib["GSM"]]) if not invalid[lib["GSM"]] else None,
                            "invalid_values": invalid[lib["GSM"]], "detected_genes": int((v[:, j] > 0).sum()),
                            "fractional_values": int((v[:, j] % 1 != 0).sum())} for j, lib in enumerate(libraries)]
    problems = [p for p, bad in (("invalid count values", any(invalid.values())),
                                 ("nonpositive library total", any(invalid.values()) or (totals <= 0).any()),
                                 ("duplicated row names", not record["unique_row_names"])) if bad]
    if problems:
        record.update(status="unavailable", reason="; ".join(problems))
        print(f"UNAVAILABLE Salmon sensitivity: {record['reason']}", file=sys.stderr, flush=True)
        return record, {}
    record["status"] = "completed"
    return record, {"salmon_E": np.log2(1 + 1e6 * values / totals), "salmon_C": values}


def paired(values, levels, margin=None):
    """Block-mean estimate with paired t intervals (df = blocks - 1); zero SD leaves inference unavailable."""
    v = np.asarray(values, dtype=float)
    out = {"estimate": float(v.mean()), "blocks": v.tolist(), "df": v.size - 1, "sd": float(v.std(ddof=1)),
           "se": None, "intervals": None}
    if margin is not None:
        out.update(margin=margin, estimate_minus_margin=out["estimate"] - margin, t_vs_margin=None,
                   p_one_sided_above_margin=None)
    if out["sd"] == 0:
        out["unavailable"] = "zero block SD: no interval or test (brief.md)"
        return out
    se = out["sd"] / math.sqrt(v.size)
    out["se"] = se
    out["intervals"] = {}
    for name, level in levels.items():
        half = float(student_t.ppf(1 - (1 - level) / 2, v.size - 1)) * se
        out["intervals"][name] = {"confidence": level, "lower": out["estimate"] - half,
                                  "upper": out["estimate"] + half, "half_width": half}
    if margin is not None:
        t = (out["estimate"] - margin) / se
        out.update(t_vs_margin=t, p_one_sided_above_margin=float(student_t.sf(t, v.size - 1)))
    return out


def welch(a, b, shift, levels):
    """shift + mean(a) - mean(b), Welch-Satterthwaite df; a constant arm adds zero (batch 150 measure.py:415-429)."""
    terms = [float(v.var(ddof=1)) / v.size if np.ptp(v) else 0.0 for v in (a, b)]
    out = {"estimate": float(shift + a.mean() - b.mean()), "constant": float(shift), "treated_scores": a.tolist(),
           "control_scores": b.tolist(), "se": math.sqrt(sum(terms)), "df": None, "intervals": None}
    if out["se"] == 0:
        out["unavailable"] = "scores constant within both arms: no interval"
        return out
    out["df"] = sum(terms) ** 2 / sum(v * v / (x.size - 1) for v, x in zip(terms, (a, b)) if v > 0)
    out["intervals"] = {}
    for name, level in levels.items():
        half = float(student_t.ppf(1 - (1 - level) / 2, out["df"])) * out["se"]
        out["intervals"][name] = {"confidence": level, "lower": out["estimate"] - half,
                                  "upper": out["estimate"] + half, "half_width": half}
    return out


def holm(p):
    order = sorted(p, key=lambda k: (p[k], k))
    adjusted, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        adjusted[k] = running
    return adjusted


def population(endpoints, margin):
    sims = [(e["intervals"] or {}).get("simultaneous") for e in endpoints]
    if None in sims:
        return "unavailable_zero_variance"
    if all(s["lower"] > margin for s in sims):
        return "supported_conditional_on_sampling_model"
    if any(s["upper"] < margin for s in sims):
        return "excluded_under_model"
    return "unresolved"


def gains(R, D, f):
    """Per-block direct gains, matched-set gains (sets x blocks) and excess gains for the rows in R."""
    def gain(mask):
        return (2 * f[mask, None] * D[mask] - f[mask, None] ** 2).mean(axis=0)
    sets = R["set"].to_numpy()
    G = np.array([gain(sets == k) for k in sorted(set(sets) - {0})])
    g = gain(sets == 0)
    return g, G, g - G.mean(axis=0)


def endpoints(R, D, f, levels, margin):
    g, G, h = gains(R, D, f)
    return {"targets": int((R["set"] == 0).sum()), ENDPOINTS[0]: paired(g, levels, margin),
            ENDPOINTS[1]: paired(h, levels, margin),
            "matched_set_gains": {str(k): float(G[i].mean()) for i, k in enumerate(sorted(set(R["set"]) - {0}))}}


def decide(e, erg, reasons, margin):
    g, h = e[ENDPOINTS[0]], e[ENDPOINTS[1]]
    reasons = list(reasons)
    if erg is None:
        reasons.append("ERG measurement unavailable")
    elif not erg < 0:
        reasons.append("nonnegative ERG mean contrast")
    finite = "qualifies" if g["estimate"] > margin and h["estimate"] > margin else "misses"
    p = {k: e[k]["p_one_sided_above_margin"] for k in ENDPOINTS}
    return {"margin": margin, "finite_sample": finite, "population": population([g, h], margin),
            "pattern": "UNINTERPRETABLE" if reasons else "POSITIVE" if finite == "qualifies" else "NEGATIVE",
            "uninterpretable_reasons": reasons, "erg_mean_contrast": erg,
            "holm_adjusted_one_sided": holm(p) if None not in p.values() else None}


def analyze(S, design, out, source, reasons):
    """Every registered endpoint, decision and diagnostic for one count source on the frozen roster."""
    if f"{source}_E" not in S:
        prior = S.get(f"{source}_record", {})
        return {"status": "unavailable", "reason": prior.get("reason") or prior.get("error") or "counts unavailable"}, {}
    R, blocks, construction = need(S, "R", "blocks", "construction")
    E, C = S[f"{source}_E"], S[f"{source}_C"]
    key = "GeneID" if source == "ncbi" else "symbol"
    keys = R[key].tolist()
    absent = [k for k in keys if k not in E.index]
    require(not absent, f"{len(absent)} frozen genes absent from {source}: {absent[:10]}")
    T, K = [x["treated"] for x in blocks], [x["control"] for x in blocks]
    b, margin, alpha = float(design["forecast_amplitude"]), float(design["mse_gain_margin"]), float(design["alpha"])
    levels = {"simultaneous": 1 - alpha / len(ENDPOINTS), "nominal": 1 - alpha}
    D = E.loc[keys, T].to_numpy(dtype=float) - E.loc[keys, K].to_numpy(dtype=float)
    require(np.isfinite(D).all(), "Nonfinite response on the frozen genes")
    f, y, sets = R["f"].to_numpy(dtype=float), D.mean(axis=1), R["set"].to_numpy()

    tf_key = TF_GENEID if source == "ncbi" else TF
    erg = None
    if tf_key in E.index:
        d = E.loc[tf_key, T].to_numpy(dtype=float) - E.loc[tf_key, K].to_numpy(dtype=float)
        erg = {"key": tf_key, "counts": {g: float(C.at[tf_key, g]) for g in K + T},
               "log2_1p_cpm": {g: float(E.at[tf_key, g]) for g in K + T},
               **paired(d, {"nominal": 1 - alpha}), "lower_in_depletion": bool(d.mean() < 0)}
    main = endpoints(R, D, f, levels, margin)
    mse = {}
    for label, mask in [("direct", sets == 0)] + [(f"set_{k}", sets == k) for k in range(1, int(design["matching_sets"]) + 1)]:
        zero, fit = float(np.mean(y[mask] ** 2)), float(np.mean((y[mask] - f[mask]) ** 2))
        mse[label] = {"genes": int(mask.sum()), "mse_zero": zero, "mse_forecast": fit, "gain": zero - fit}
    matched_mean = float(np.mean([v["gain"] for k, v in mse.items() if k != "direct"]))
    identity = {"direct_gain_from_mse": mse["direct"]["gain"], "excess_gain_from_mse": mse["direct"]["gain"] - matched_mean}
    for name, value in zip(ENDPOINTS, identity.values()):
        require(math.isclose(value, main[name]["estimate"], rel_tol=1e-9, abs_tol=1e-12), f"Affine identity failed: {name}")

    contribution = 2 * f * y - f ** 2
    direct = sets == 0
    order = np.argsort(-contribution[direct], kind="stable")
    ranked = [{"rank": i + 1, "symbol": R["symbol"].to_numpy()[direct][j], "GeneID": R["GeneID"].to_numpy()[direct][j],
               "sign": int(R["sign"].to_numpy()[direct][j]), "sign_decision": R["sign_decision"].to_numpy()[direct][j],
               "f": float(f[direct][j]), "mean_response": float(y[direct][j]),
               "block_responses": D[direct][j].tolist(), "contribution": float(contribution[direct][j]),
               "share_of_gain": float(contribution[direct][j] / direct.sum())} for i, j in enumerate(order)]

    def subset(mask, f_used=f):
        return endpoints(R[mask].reset_index(drop=True), D[mask], f_used[mask], levels, margin)

    groups = {}
    for name, q in (("activating", 1), ("repressing", -1)):
        mask = R["sign"].to_numpy() == q
        groups[name] = subset(mask) if mask[direct].any() else {"status": "unavailable", "reason": "no targets"}
        if mask[direct].any():
            groups[name]["weighted_contribution_to_direct_gain"] = (
                groups[name][ENDPOINTS[0]]["estimate"] * mask[direct].sum() / direct.sum())
    baseline = {}
    control_mean, treated_mean = E.loc[keys, K].to_numpy().mean(axis=1), E.loc[keys, T].to_numpy().mean(axis=1)
    for name, mask in [("direct_targets", direct), ("all_matched_controls", sets > 0),
                       ("direct_activating", direct & (R["sign"].to_numpy() > 0)),
                       ("direct_repressing", direct & (R["sign"].to_numpy() < 0)),
                       ("controls_activating", (sets > 0) & (R["sign"].to_numpy() > 0)),
                       ("controls_repressing", (sets > 0) & (R["sign"].to_numpy() < 0))] + [
            (f"set_{k}", sets == k) for k in range(1, int(design["matching_sets"]) + 1)]:
        baseline[name] = {"genes": int(mask.sum()), "mean_control_log2_1p_cpm": float(control_mean[mask].mean())
                          if mask.any() else None, "mean_treated_log2_1p_cpm": float(treated_mean[mask].mean())
                          if mask.any() else None, "mean_response": float(y[mask].mean()) if mask.any() else None}
    pmid = R["sign_decision"].to_numpy() == "PMID"
    omit = R["target_symbol"].to_numpy() != OMITTED

    panel, down = {}, []
    for symbol in IDENTITY:
        pkey = symbol if source == "salmon" else construction["identity_panel_geneids"].get(symbol)
        roles = R.loc[R["symbol"] == symbol, ["set", "role", "target_symbol"]].to_dict("records")
        entry = {"archived_erg_annotation": symbol in construction["collectri"]["annotated_symbols"],
                 "frozen_roles": [{k: (int(v) if k == "set" else v) for k, v in r.items()} for r in roles], "key": pkey}
        if pkey is None or pkey not in E.index:
            panel[symbol] = {**entry, "status": "unavailable", "reason": "no unique Lai GeneID or absent from counts"}
            continue
        d = E.loc[pkey, T].to_numpy(dtype=float) - E.loc[pkey, K].to_numpy(dtype=float)
        panel[symbol] = {**entry, "status": "measured", "block_responses": d.tolist(), "mean_response": float(d.mean()),
                         "mean_control_log2_1p_cpm": float(E.loc[pkey, K].mean()),
                         "mean_treated_log2_1p_cpm": float(E.loc[pkey, T].mean())}
        if not entry["archived_erg_annotation"]:
            down.append(d)
    outside = [s for s in IDENTITY if panel[s]["status"] == "measured" and not panel[s]["archived_erg_annotation"]]
    always_down = None
    if down:
        blocks_gain = (2 * -b * np.array(down) - b * b).mean(axis=0)
        always_down = {"genes": outside, "f": -b, "estimate": float(blocks_gain.mean()), "blocks": blocks_gain.tolist()}

    tq = float(student_t.ppf(1 - (1 - levels["simultaneous"]) / 2, len(blocks) - 1))
    precision = {"t_quantile": tq, "half_width_per_block_sd": tq / math.sqrt(len(blocks)),
                 "sd_needed_for_endpoint_0.01_above_margin": 0.01 * math.sqrt(len(blocks)) / tq,
                 "attained": {k: {"sd": main[k]["sd"], "half_width": (main[k]["intervals"] or {}).get(
                     "simultaneous", {}).get("half_width")} for k in ENDPOINTS}}

    X = E.loc[keys]
    masks = [sets == k for k in range(1, int(design["matching_sets"]) + 1)]

    def library_scores(columns):
        V = X[columns].to_numpy(dtype=float)
        zg = (2 * f[direct, None] * V[direct]).mean(axis=0)
        return zg, zg - np.mean([(2 * f[m, None] * V[m]).mean(axis=0) for m in masks], axis=0)
    shift_g = -float(np.mean(f[direct] ** 2))
    shift_h = shift_g + float(np.mean([np.mean(f[m] ** 2) for m in masks]))
    (gt, ht), (gc, hc) = library_scores(T), library_scores(K)
    unpaired = {ENDPOINTS[0]: welch(gt, gc, shift_g, levels), ENDPOINTS[1]: welch(ht, hc, shift_h, levels)}
    for name in ENDPOINTS:
        require(math.isclose(unpaired[name]["estimate"], main[name]["estimate"], rel_tol=1e-9, abs_tol=1e-12),
                f"Welch linear scores do not reproduce {name}")
    unpaired["population"] = population([unpaired[k] for k in ENDPOINTS], margin)

    omissions = {}
    for i, block in enumerate(blocks):
        keep = [j for j in range(len(blocks)) if j != i]
        e = endpoints(R, D[:, keep], f, levels, margin)
        erg_est = float(np.mean([erg["blocks"][j] for j in keep])) if erg else None
        omissions[str(block["replicate"])] = {**{k: e[k] for k in ENDPOINTS}, **decide(e, erg_est, reasons, margin)}

    table = R.assign(**{f"count_{g}": C.loc[keys, g].to_numpy() for g in K + T},
                     **{f"log2_1p_cpm_{g}": E.loc[keys, g].to_numpy() for g in K + T},
                     **{f"response_rep{x['replicate']}": D[:, i] for i, x in enumerate(blocks)},
                     mean_response=y, contribution=contribution)
    record = {
        "status": "completed", "source": source, "key": key, "measure": MEASURE, "decision_rule": DECISION,
        "sampling": SAMPLING, "blocks": blocks, "levels": levels, "erg": erg,
        "endpoints": {k: main[k] for k in ENDPOINTS},
        "decision": decide(main, erg["estimate"] if erg else None, reasons, margin),
        "mse": mse, "mse_identity": identity, "matched_set_gains": main["matched_set_gains"],
        "matched_set_gain_blocks": {str(k): gains(R, D, f)[1][k - 1].tolist() for k in range(1, len(masks) + 1)},
        "ordered_direct_contributions": ranked, "precision": precision,
        "diagnostics": {
            "activation_only": subset(np.ones(len(R), dtype=bool), np.full(len(R), -b)),
            "sign_groups": groups, "baseline_expression": baseline,
            "pmid_signs": {"targets": int(pmid[direct].sum()), "regulon_default_targets": int(
                (R["sign_decision"].to_numpy()[direct] == "regulon").sum()),
                "other_decision_targets": int((~pmid[direct] & (R["sign_decision"].to_numpy()[direct] != "regulon")).sum()),
                **(subset(pmid) if pmid[direct].any() else {"status": "unavailable", "reason": "no PMID targets"})},
            "omit_" + OMITTED: subset(omit) if not omit[direct].all() else {"status": "not_present"},
            "identity_panel": {"genes": panel, "outside_archived_erg_list": outside, "always_down_gain_over_zero": always_down},
            "welch_unpaired_library_scores": unpaired, "leave_one_pair_out": omissions},
        "artifact": write_table(table, f"scores_{source}.tsv.gz", out),
    }
    return record, {}


def uninterpretable_inputs(rec):
    """Registered input verification and ID-manifest concordance; any failure makes the pattern UNINTERPRETABLE."""
    reasons = [f"failed input verification: {k}" for k, v in rec["inputs"].items() if v.get("status") != "verified"]
    if rec["ncbi"].get("status") != "completed":
        reasons.append(f"NCBI counts invalid: {rec['ncbi'].get('error')}")
    elif not rec["ncbi"]["ids_match_manifest"]:
        reasons.append("ncbi-ids.txt is not the intersection of the eight NCBI GeneID lists")
    if not rec["salmon"].get("row_names_match_manifest"):
        reasons.append("feature-names.txt is not verified as the Salmon row names")
    return reasons


def main():
    out, mode, storage = destination()
    rec = {"status": "running", "mode": mode, "hypothesis": HYPOTHESIS, "inputs": {}, "runs": 1, "seeds": [],
           "random_draws": 0, "compute": {"provider": "local", "cpu": 1, "gpu": None},
           "hashes": {"script_sha256": sha256(Path(__file__).read_bytes()),
                      "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()},
           "environment": {"python": sys.version, "platform": platform.platform(), "command": [sys.executable, *sys.argv],
                           "cwd": str(Path.cwd()), "claude_project_dir": os.environ["CLAUDE_PROJECT_DIR"],
                           "output": str(out), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                           "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "PyYAML")}}}
    save(out, rec)
    try:
        design, S = registration(rec, mode)
        rec["design"] = design
        rec["roster"] = section(roster, S)
        save(out, rec)
        require(rec["roster"]["status"] == "verified", f"Sample identity failed: {rec['roster'].get('error')}")
        blind = {k: v["status"] for k, v in rec["inputs"].items() if k not in S["withheld"] and v["status"] != "verified"}
        require(not blind, f"Blind inputs failed verification: {blind}")
        if mode == "freeze":
            rec["freeze"] = section(freeze, S, design, out)
            rec["status"] = rec["freeze"]["status"]
        else:
            rec["frozen"] = section(frozen, S, design, storage)
            save(out, rec)
            if rec["frozen"]["status"] != "verified" or not rec["frozen"]["coverage"]["adequate"]:
                rec["status"] = "not_scored"
                rec["not_scored_reason"] = rec["frozen"].get("error") or rec["frozen"]["coverage"]["reasons"]
            else:
                for rel in sorted(S["withheld"]):  # Outcome files are verified only after the freeze verifies.
                    try:
                        S["read"](rel)
                    except Exception:
                        pass
                rec["ncbi"] = section(ncbi_counts, S)
                rec["salmon"] = S["salmon_record"] = section(salmon_counts, S)
                save(out, rec)
                reasons = uninterpretable_inputs(rec)
                rec["primary"] = section(analyze, S, design, out, "ncbi", reasons)
                save(out, rec)
                rec["sensitivity_salmon"] = section(analyze, S, design, out, "salmon", reasons)
                failed = [k for k in ("ncbi", "salmon", "primary", "sensitivity_salmon") if rec[k]["status"] == "failed"]
                rec["failed_sections"] = failed
                rec["status"] = "partial_failure" if failed else "completed"
    except Exception as exc:
        traceback.print_exc()
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    rec["receipts"] = {p.name: sha256(p.read_bytes()) for p in sorted(out.iterdir())
                       if p.is_file() and p.name != "results.json" and not p.name.startswith(".")}
    save(out, rec)
    summary = {"results": str(out / "results.json"), "status": rec["status"]}
    if "primary" in rec and rec["primary"].get("status") == "completed":
        summary["pattern"] = rec["primary"]["decision"]["pattern"]
    print(json.dumps(summary), flush=True)
    return int(rec["status"] not in {"frozen", "completed"})


if __name__ == "__main__":
    sys.exit(main())
