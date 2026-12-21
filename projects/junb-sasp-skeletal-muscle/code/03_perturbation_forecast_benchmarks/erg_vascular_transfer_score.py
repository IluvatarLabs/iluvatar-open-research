#!/usr/bin/env python3
r"""exp_157_vascular_transfer (H157A, iteration 157): frozen atlas-neighbour forecasts scored on GSE89970 ERG depletion.

Implements experiments/batch_157/brief.md and design.yaml as registered. Two deterministic local
dispatches with two CPUs each, from the repository root:

freeze calls the sibling forecast.freeze(out). That reads only the training screen, the Lai table and the batch 146
design (verifying each against inputs.sha256) and publishes forecast.tsv.gz and freeze.json, never overwriting either.
This script then requires freeze.json to equal the returned record and to carry the forecast checksum, the registered
input digests and today's forecast.py digest. Freeze never opens or hashes the GSE89970 counts and never loads the 34
batch 146 libraries.

production never fits or refreezes a forecast. Before any outcome read it requires every line of
experiments/batch_157/frozen.sha256 (sha256sum output, paths relative to the repository root, as in batch 153) to
verify and to cover the freeze ledger's forecast.tsv.gz and freeze.json. The freeze results.json must record that
snapshot, and forecast.py must be the code that froze it. Production then scores the ERG primary. Only when the
registered promotion gate passes does it run forecast.kedlian(out, freeze_dir), which recomputes the five-neighbour
choice from Kedlian features (brief.md). It scores the six batch 146 contrasts, loaded by
batch_146.measure.load_libraries, as descriptive secondaries.
"""
import os
import sys

CPUS = 2  # design.yaml compute.cpu. Set before any numerical import, including the batch 146 helpers.
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for _variable in THREAD_VARIABLES:
    os.environ[_variable] = str(CPUS)
sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from importlib.metadata import PackageNotFoundError, version  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402
from threadpoolctl import threadpool_info  # noqa: E402

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
REL = "experiments/batch_157"
EXP, HYPOTHESIS = "exp_157_vascular_transfer", "H157A"
REGISTRATION = "7dd35ccfd0ec9d0cd6f6aaf105eb9145144879f9"
REGISTERED = {  # Digests at the registration commit. The batch 146 helpers execute here, so they are pinned too.
    f"{REL}/design.yaml": "fcebd59842920dad04cda855d30a7d2281ca5ce929365b47717f85db1e9829d3",
    f"{REL}/inputs.sha256": "0103327b954307374eb961fdc7766386c62ee6d98274e9123e2bcd6c13bf9678",
    "experiments/batch_146/measure.py": "d30e95a978acccb11eb8dec7260bc08c311abb1cace21b3200fff46c8e81f120",
    "experiments/batch_146/prediction.py": "e07e9a10649c37d6d8c1807ab0a868caa2a6fa529d0058525f2bd989c3c76b06",
}
MODES = ("freeze", "production")
TARGETS = ("ERG", "JUNB", "CEBPB", "ATF3")  # design.yaml queries; ERG is the primary
MODELS = ("knn", "mean", "ridge")  # forecast.tsv.gz columns <TARGET>_<model>, depletion orientation
COMPARATORS = ("zero", "mean", "ridge")  # design.yaml controls; knn is the candidate
FORECAST, FREEZE_JSON, KEDLIAN = "forecast.tsv.gz", "freeze.json", "kedlian.tsv.gz"
GENEID = r"[1-9][0-9]*"

for _rel, _digest in REGISTERED.items():  # Verify before executing any registered helper.
    with (ROOT / _rel).open("rb") as _stream:
        if hashlib.file_digest(_stream, "sha256").hexdigest() != _digest:
            raise ValueError(f"{_rel} differs from registration {REGISTRATION}")


def _module(name, path):
    """importlib's documented recipe for importing a source file under an explicit module name."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


B146 = _module("batch146_measure", ROOT / "experiments/batch_146/measure.py")
B146P = _module("batch146_prediction", ROOT / "experiments/batch_146/prediction.py")
require, nas_path, sha256, failure = B146.require, B146.nas_path, B146.sha256, B146.failure


def destination():
    """Archival analysis module."""
    storage = nas_path(BATCH / "storage")
    require(storage == nas_path(ROOT / "data/runs/iteration_157"), f"Wrong batch storage: {storage}")
    value = os.environ.get("CLAUDE_PROJECT_DIR", "")
    ledger = Path(value)
    require(value and ledger.is_absolute() and ledger.name in MODES and nas_path(ledger) == storage / ledger.name,
            f"Set CLAUDE_PROJECT_DIR to {storage}/freeze or {storage}/production")
    out = storage / ledger.name / REL
    out.mkdir(parents=True, exist_ok=True)
    return nas_path(out), ledger.name, storage


def save(out, record):
    """Atomic strict-JSON results.json (batch 146 save under this experiment's key)."""
    payload = json.dumps({EXP: record}, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=out, prefix=".results.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(out / "results.json")
        finally:
            tmp.unlink(missing_ok=True)


def section(fn, S, *args):
    """One stage; its products join S only when its record is complete and strict-JSON safe (batch 153 convention)."""
    try:
        record, products = fn(S, *args)
        json.dumps(record, allow_nan=False)
    except Exception as exc:
        return failure(exc)
    S.update(products)
    return record


def threads():
    """Loaded BLAS/OpenMP pools; any pool above the registered CPU count fails the run."""
    pools = [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for p in threadpool_info()]
    require(all(p["num_threads"] <= CPUS for p in pools), f"Thread pools exceed {CPUS} threads: {pools}")
    return pools


def packages():
    found = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "PyYAML", "threadpoolctl", "anndata",
                 "h5py"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def verify(rec, pins, rel):
    """Read a pinned NAS input once and hash those bytes, so parsing uses exactly what was verified."""
    entry = rec["inputs"][rel]
    try:
        raw = nas_path(ROOT / rel).read_bytes()
        entry.update(observed=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        require(entry["observed"] == pins[rel], f"SHA-256 mismatch for {rel}")
    except Exception as exc:
        entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    entry["status"] = "verified"
    return raw


def write(frame, out, name):
    B146.atomic_tsv(frame, out / name, index=False, na_rep="NA")
    return {"file": name, "rows": len(frame), "sha256": sha256(out / name)}


def read_forecast(raw, panel, record):
    """forecast.tsv.gz as forecast.freeze documents it; a target is available only if all three columns are finite."""
    frame = pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", dtype=str, keep_default_na=False)
    columns = ["GeneID", "symbol", *(f"{t}_{m}" for t in TARGETS for m in MODELS)]
    require(list(frame.columns) == columns == record["columns"], f"Forecast columns {list(frame.columns)}")
    require(len(frame) and frame["GeneID"].str.fullmatch(GENEID).all() and frame["GeneID"].is_unique
            and frame["symbol"].str.strip().ne("").all() and frame["symbol"].is_unique,
            "Forecast GeneIDs and symbols must be unique, numeric and nonempty")
    excluded = sorted(set(frame["symbol"]) & {*TARGETS, *panel, *record["training"]["targets"]})
    require(not excluded, f"Query, training or panel genes in the scored universe: {excluded}")
    frame = frame.set_index("GeneID")
    targets = {}
    for t in TARGETS:
        cols = [f"{t}_{m}" for m in MODELS]
        frame[cols] = frame[cols].apply(pd.to_numeric, errors="coerce")
        bad = int((~np.isfinite(frame[cols].to_numpy(dtype=float))).sum())
        targets[t] = {"available": not bad, "nonfinite_values": bad, "freeze_status": record["targets"][t]["status"]}
        require(targets[t]["available"] == (targets[t]["freeze_status"] == "available"),
                f"{t}: forecast values disagree with freeze.json availability")
    return frame, targets


def freeze(S, out, rec, pins, design):
    """forecast.freeze(out), then the record, checksum, input digests and table structure it published."""
    code = rec["sha256"][f"{REL}/forecast.py"] = sha256(BATCH / "forecast.py")
    returned = _module("forecast", BATCH / "forecast.py").freeze(out)
    stored = json.loads((out / FREEZE_JSON).read_bytes())
    require(isinstance(returned, dict) and stored == json.loads(json.dumps(returned, allow_nan=False)),
            "freeze.json is not the record forecast.freeze returned")
    raw = (out / FORECAST).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(stored["status"] == "frozen" and stored["sha256"] == digest and stored["code_sha256"] == code,
            "freeze.json does not record this forecast.tsv.gz and forecast.py")
    for rel in (design["training"], design["atlas"], design["secondary"]["design"]):
        require(stored["inputs"][rel]["sha256"] == pins[rel], f"The freeze did not read the registered {rel}")
        rec["inputs"][rel].update(status="verified_by_forecast_freeze", observed=stored["inputs"][rel]["sha256"])
    F, targets = read_forecast(raw, S["panel"], stored)
    minimum = int(design["minimum_genes"])
    return {"status": "frozen", "forecast": {"file": FORECAST, "sha256": digest, "bytes": len(raw), "genes": len(F)},
            "targets": targets, "training_targets": len(stored["training"]["targets"]),
            "breadth": {"genes": len(F), "minimum": minimum, "met": len(F) >= minimum}, "freeze_json": stored}, {}


def frozen(S, storage):
    """Production gate: the issued snapshot, unchanged, recorded by the freeze ledger, made by today's forecast.py."""
    source = nas_path(storage / "freeze" / REL)
    listed = {}
    for line in (BATCH / "frozen.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, name = line.partition(" ")
        name = name[1:] if name[:1] in (" ", "*") else name  # sha256sum text (" ") or binary ("*") marker
        path = (ROOT / name).resolve(strict=True)
        require(re.fullmatch(r"[0-9a-f]{64}", digest) and path not in listed, f"Invalid frozen.sha256 line {line!r}")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"{name} differs from frozen.sha256")
        listed[path] = (name, digest, raw)
    for name in (FORECAST, FREEZE_JSON):
        require(source / name in listed, f"frozen.sha256 does not cover {source / name}")
    _, digest, raw = listed[source / FORECAST]
    stored = json.loads(listed[source / FREEZE_JSON][2])
    prior = json.loads((source / "results.json").read_text(encoding="utf-8"))[EXP]
    require(prior["mode"] == "freeze" and prior["status"] == "frozen" and prior["freeze"]["freeze_json"] == stored
            and stored["sha256"] == digest, "The freeze ledger does not record this snapshot")
    require(stored["code_sha256"] == S["code"], "forecast.py differs from the code that froze the forecast")
    F, targets = read_forecast(raw, S["panel"], stored)
    return ({"status": "verified", "freeze_dir": str(source), "manifest": {n: d for n, d, _ in listed.values()},
             "forecast_sha256": digest, "genes": len(F), "targets": targets,
             "training_targets": len(stored["training"]["targets"]), "freeze_started_utc": prior.get("started_utc"),
             "measure_unchanged_since_freeze": prior["sha256"][f"{REL}/measure.py"] == S["measure"],
             "freeze_json": stored},
            {"F": F, "targets": targets, "frozen_dir": source})


def lai_ids(raw):
    """Lai GeneID for each query symbol occurring once with a numeric GeneID (self-expression lookups only)."""
    frame = pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", usecols=["symbol", "GeneID"], dtype=str,
                        keep_default_na=False)
    ids = {}
    for t in TARGETS:
        hits = frame.loc[frame["symbol"] == t, "GeneID"].tolist()
        ids[t] = hits[0] if len(hits) == 1 and re.fullmatch(GENEID, hits[0]) else None
    return ids


def model_metrics(y, P):
    """batch 146 MSE and correlations per model, plus mean signed error (prediction minus observation) and magnitude."""
    out = {}
    for name, p in P.items():
        out[name] = B146P._metrics(y, p)
        out[name].update(mean_signed_error=float(np.mean(p - y)), prediction_mean_square=float(np.mean(p ** 2)))
    return out


def paired(values, alpha):
    """Ordinary paired t over donors (df = n - 1); an exactly zero SD withholds intervals and tests (brief.md)."""
    v = np.asarray(values, dtype=float)
    out = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "df": int(v.size - 1), "se": None, "t": None,
           "p_two_sided": None, "ci95": None, "simultaneous_ci": None}
    if out["sd"] == 0:
        out["interval_reason"] = "projected donor gains have exactly zero SD"
        return out
    test = stats.ttest_1samp(v, 0.0)
    out.update(se=out["sd"] / math.sqrt(v.size), t=float(test.statistic), p_two_sided=float(test.pvalue),
               ci95=[float(x) for x in test.confidence_interval(confidence_level=1 - alpha)],
               simultaneous_ci=[float(x) for x in test.confidence_interval(
                   confidence_level=1 - alpha / len(COMPARATORS))])  # two-sided Bonferroni over the three controls
    return out


def score(Y, donors, P, alpha):
    """Gains of P['knn'] over each control (brief.md MEASUREMENT); Y is genes x donors of depleted minus control."""
    y, genes, p = Y.mean(axis=1), Y.shape[0], P["knn"]
    donor_mse = {m: dict(zip(donors, np.mean((Y - q[:, None]) ** 2, axis=0).tolist())) for m, q in P.items()}
    result = {"genes": genes, "observed": {"mean": float(y.mean()), "mean_square": float(np.mean(y ** 2)),
                                           "donor_means": dict(zip(donors, Y.mean(axis=0).tolist()))},
              "models": model_metrics(y, P), "donor_mse": donor_mse, "comparisons": {}}
    for name in COMPARATORS:
        b = P[name]
        loss, candidate = result["models"][name]["mse"], result["models"]["knn"]["mse"]
        gain = loss - candidate
        direct = np.array([donor_mse[name][d] - donor_mse["knn"][d] for d in donors])
        offset = float(np.mean(b ** 2 - p ** 2))
        projected = offset + 2 * ((p - b) @ Y) / genes  # mean(b^2 - p^2) + 2 mean[(p - b) y_d]
        require(np.allclose(direct, projected, rtol=1e-9, atol=1e-12)
                and math.isclose(gain, projected.mean(), rel_tol=1e-9, abs_tol=1e-12),
                f"Direct and projected gains disagree against {name}")
        result["comparisons"][name] = {
            "mse_gain": float(gain), "baseline_mse": loss, "candidate_mse": candidate,
            "relative_gain": float(gain / loss) if loss > 0 else None,
            "amplitude_term": offset, "observation_term": float(2 * np.mean((p - b) * y)),
            "donor_gains": dict(zip(donors, direct.tolist())),
            "projected_donor_gains": dict(zip(donors, projected.tolist())),
            "max_abs_direct_minus_projected": float(np.abs(direct - projected).max()),
            "leave_one_donor_out": {d: float(np.delete(projected, i).mean()) for i, d in enumerate(donors)},
            **paired(projected, alpha)}
    p_values = [result["comparisons"][b]["p_two_sided"] for b in COMPARATORS]
    if None in p_values:
        result["holm_reason"] = "a comparator has zero projected donor SD"
    else:
        for b, q in zip(COMPARATORS, multipletests(p_values, alpha=alpha, method="holm")[1]):
            result["comparisons"][b]["holm_p_two_sided"] = float(q)
    return result


def primary(S, design, out, rec, pins, outcome):
    """GSE89970: equal-library arm means, depleted minus control per donor, equal-donor mean; registered scores."""
    if not S["targets"]["ERG"]["available"]:
        return {"status": "unavailable", "reason": "primary ERG forecast unavailable in the frozen snapshot"}, {}
    spec, F, alpha, minimum = design["primary"], S["F"], float(design["alpha"]), int(design["minimum_genes"])
    donors = list(spec["donors"])
    arms = {(d, arm): list(spec["donors"][d][arm]) for d in donors for arm in ("treated", "control")}
    samples = [s for group in arms.values() for s in group]
    require(len(set(samples)) == len(samples), "A library is assigned twice in design.yaml")
    raw = verify(rec, pins, outcome)  # Outcome bytes are opened only after the snapshot verified.
    frame = pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", dtype=str, keep_default_na=False)
    require(frame.columns[0] == "GeneID" and frame.columns.is_unique, "Count header must start with GeneID")
    require(frame["GeneID"].str.fullmatch(GENEID).all() and frame["GeneID"].is_unique, "GeneIDs must be unique")
    missing = [s for s in samples if s not in frame.columns]
    require(not missing, f"Missing study identity: {missing} absent from the GSE89970 count header")
    counts = frame.set_index("GeneID")[samples].apply(pd.to_numeric, errors="coerce")
    values = counts.to_numpy(dtype=float)
    totals = values.sum(axis=0)
    with np.errstate(invalid="ignore"):
        invalid = (~np.isfinite(values) | (values < 0)).sum(axis=0)
    require(not invalid.any() and (totals > 0).all(), f"Invalid counts {dict(zip(samples, invalid.tolist()))} "
            f"or library totals {dict(zip(samples, totals.tolist()))}")
    libraries = {}
    for (d, arm), group in arms.items():
        for s in group:
            i = samples.index(s)
            libraries[s] = {"donor": d, "arm": arm, "library_total": float(totals[i]), "gene_rows": len(counts),
                            "detected_genes": int((values[:, i] > 0).sum()),
                            "noninteger_values": int((values[:, i] % 1 != 0).sum())}
    # Full deposited total per library, before any gene intersection (brief.md EVALUATION).
    expr = np.log2(1 + counts.div(pd.Series(totals, index=samples), axis=1) * 1e6)
    level = {key: expr[group].mean(axis=1) for key, group in arms.items()}
    D = pd.DataFrame({d: level[d, "treated"] - level[d, "control"] for d in donors})
    ids = F.index[F.index.isin(D.index)]
    require(len(ids), "No forecast GeneID occurs in the count matrix")
    Y = D.loc[ids].to_numpy()
    require(np.isfinite(Y).all(), "Nonfinite donor contrast")
    P = {"zero": np.zeros(len(ids)), **{m: F.loc[ids, f"ERG_{m}"].to_numpy(dtype=float) for m in MODELS}}
    scores = score(Y, donors, P, alpha)

    erg = S["lai_ids"]["ERG"]
    if erg in D.index:
        engagement = {"status": "measured", "GeneID": erg,
                      "libraries": {s: {"count": float(counts.at[erg, s]), "log2_1p_cpm": float(expr.at[erg, s])}
                                    for s in samples},
                      "donors": {d: {"treated": float(level[d, "treated"][erg]),
                                     "control": float(level[d, "control"][erg]),
                                     "difference": float(D.at[erg, d])} for d in donors},
                      "mean_difference": float(D.loc[erg].mean())}
        engagement["lower_after_depletion"] = engagement["mean_difference"] < 0
    else:
        engagement = {"status": "unavailable", "GeneID": erg, "reason": "no unique Lai ERG GeneID in the count matrix"}

    y = Y.mean(axis=1)
    table = pd.DataFrame({"GeneID": ids.to_numpy(), "symbol": F.loc[ids, "symbol"].to_numpy(),
                          **{f"{d}_{arm}": level[d, arm].loc[ids].to_numpy() for d, arm in arms},
                          **{f"{d}_difference": D.loc[ids, d].to_numpy() for d in donors}, "mean_difference": y,
                          **{f"ERG_{m}": P[m] for m in MODELS},
                          **{f"gain_vs_{b}": (y - P[b]) ** 2 - (y - P["knn"]) ** 2 for b in COMPARATORS}})
    t_sim = float(stats.t.ppf(1 - alpha / (2 * len(COMPARATORS)), len(donors) - 1))
    unmatched = F.index[~F.index.isin(D.index)]
    record = {
        "status": "completed", "series": spec["series"], "target": "ERG", "orientation": "depletion, as frozen",
        "estimand": "equal-gene MSE on the equal-donor mean of depleted minus control log2(1+CPM) arm means",
        "paired_donors": sum(bool(arms[d, "treated"] and arms[d, "control"]) for d in donors),
        "libraries": libraries,
        "donors": {d: {"treated": arms[d, "treated"], "control": arms[d, "control"],
                       "mean_log2_1p_cpm_scored_genes": {a: float(level[d, a].loc[ids].mean())
                                                         for a in ("treated", "control")}} for d in donors},
        "coverage": {"forecast_genes": len(F), "count_matrix_genes": len(D), "scored_genes": len(ids),
                     "unmatched_forecast_geneids": sorted(unmatched, key=int), "minimum_genes": minimum,
                     "adequate": len(ids) >= minimum},
        "engagement": engagement, "lai_geneids": S["lai_ids"], "scores": scores,
        "precision": {"donors": len(donors), "bonferroni_t": t_sim,
                      "simultaneous_half_width_per_donor_sd": t_sim / math.sqrt(len(donors)),
                      "donor_sd_for_half_width_at_margin": float(design["margin"]) * math.sqrt(len(donors)) / t_sim},
        "artifact": write(table, out, "primary_genes.tsv.gz"),
    }
    return record, {"Y": Y, "ids": ids, "P": P, "donors": donors}


def decide(S, primary, design, training_targets):
    """brief.md PREDICTION / DECISION RULE: finite pattern on the donor-mean contrast, promotion gate on intervals."""
    margin, minimum = float(design["margin"]), int(design["minimum_genes"])
    decision = {"status": "completed", "margin": margin, "comparators": list(COMPARATORS),
                "family_alpha": float(design["alpha"]),
                "training_targets": training_targets, "promotion": False, "population": None,
                "uninterpretable_reasons": []}
    reasons = decision["uninterpretable_reasons"]
    if training_targets < int(design["neighbors"]):
        reasons.append(f"{training_targets} training targets, fewer than {design['neighbors']}")
    if primary.get("status") != "completed":
        reasons.append(f"primary {primary.get('status')}: {primary.get('reason')}")
        decision["pattern"] = "UNINTERPRETABLE"
        return decision, {}
    if primary["paired_donors"] < 3:
        reasons.append(f"{primary['paired_donors']} paired donors, fewer than three")
    if not primary["coverage"]["adequate"]:
        reasons.append(f"{primary['coverage']['scored_genes']} common response genes, fewer than {minimum}")
    erg = primary["engagement"].get("mean_difference")
    if erg is None:
        reasons.append("ERG self-expression unavailable")
    elif erg >= 0:
        reasons.append("nonnegative average ERG difference after depletion")
    comparisons = primary["scores"]["comparisons"]
    gains = decision["gains"] = {b: comparisons[b]["mse_gain"] for b in COMPARATORS}
    decision["pattern"] = ("UNINTERPRETABLE" if reasons else "POSITIVE" if min(gains.values()) >= margin
                           else "NEGATIVE" if min(gains.values()) <= 0 else "INTERMEDIATE")
    if reasons:
        return decision, {}
    population = {}
    for b in COMPARATORS:
        ci = comparisons[b]["simultaneous_ci"]
        population[b] = ("unavailable_zero_sd" if ci is None else "lower_bound_above_margin" if ci[0] > margin
                         else "upper_bound_below_margin" if ci[1] < margin else "unresolved")
    classes = set(population.values())
    decision["population"] = population
    decision["conjunction"] = ("excluded_at_margin_under_donor_model" if "upper_bound_below_margin" in classes
                               else "all_lower_bounds_above_margin" if classes == {"lower_bound_above_margin"}
                               else "unavailable_zero_sd" if "unavailable_zero_sd" in classes else "unresolved")
    decision["promotion"] = decision["pattern"] == "POSITIVE" and classes == {"lower_bound_above_margin"}
    return decision, {}


def transfer(S, design, out):
    """Kedlian portability: forecast.kedlian(out, freeze_dir), then both atlas forecasts and the frozen Lai controls
    on their shared outcome genes, no refit."""
    report = _module("forecast", BATCH / "forecast.py").kedlian(out, S["frozen_dir"])
    minimum = int(design["minimum_genes"])
    record = {"status": "unavailable", "kedlian_forecast": report, "refit": False, "minimum_genes": minimum,
              "outcomes": "the primary GSE89970 donor contrasts"}
    if report.get("status") != "completed":
        record["reason"] = report.get("reason", f"forecast.kedlian status {report.get('status')}")
        return record, {}
    raw = (out / KEDLIAN).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == report["sha256"], f"{KEDLIAN} differs from forecast.kedlian's checksum")
    frame = pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", dtype=str, keep_default_na=False)
    require(list(frame.columns) == ["GeneID", "knn"] and frame["GeneID"].str.fullmatch(GENEID).all()
            and frame["GeneID"].is_unique, f"{KEDLIAN} must hold unique numeric GeneID and knn")
    knn = pd.to_numeric(frame["knn"], errors="coerce").set_axis(frame["GeneID"])
    require(np.isfinite(knn.to_numpy(dtype=float)).all(), f"Nonfinite Kedlian forecast in {KEDLIAN}")
    keep = S["ids"].isin(knn.index)
    record.update(primary_scored_genes=len(keep), shared_genes=int(keep.sum()), lost_genes=int((~keep).sum()))
    if keep.sum() < minimum:
        record["reason"] = f"{int(keep.sum())} shared outcome genes, fewer than {minimum}"
        return record, {}
    Y, P = S["Y"][keep], {m: v[keep] for m, v in S["P"].items()}
    record.update(status="completed", lai=score(Y, S["donors"], P, float(design["alpha"])),
                  kedlian=score(Y, S["donors"], {**P, "knn": knn.loc[S["ids"][keep]].to_numpy(dtype=float)},
                                float(design["alpha"])))
    return record, {}


def contrast(name, spec, S, counts, expr, design):
    """One batch 146 contrast: frozen forecasts (overexpression reversed), batch 146 Welch library projections."""
    target, direction = spec["target"], int(spec["direction"])
    alpha, minimum = float(design["alpha"]), int(design["minimum_genes"])
    require(direction in (-1, 1), f"Unregistered direction {direction}")
    missing = [s for s in spec["treated"] + spec["control"] if s not in counts.columns]
    require(not missing, f"Libraries failed verification: {missing}")
    require(S["targets"][target]["available"], f"{target} forecast unavailable in the frozen snapshot")
    F = S["F"]
    ids = F.index[F.index.isin(expr.index)]
    coverage = {"forecast_genes": len(F), "scored_genes": len(ids), "unmatched_forecast_genes": len(F) - len(ids),
                "minimum_genes": minimum, "adequate": len(ids) >= minimum}
    require(coverage["adequate"], f"{len(ids)} common genes, fewer than {minimum}")
    X = expr.loc[ids]
    y = (X[spec["treated"]].mean(axis=1) - X[spec["control"]].mean(axis=1)).to_numpy()
    sign = -direction  # Frozen in depletion orientation; an overexpression contrast (+1) reverses every forecast.
    P = {"zero": np.zeros(len(ids)), **{m: sign * F.loc[ids, f"{target}_{m}"].to_numpy(dtype=float) for m in MODELS}}
    models = model_metrics(y, P)
    comparisons = {}
    for b in COMPARATORS:
        c = B146P._gain(P["knn"], P[b], {"candidate": models["knn"], b: models[b]}, b, X, spec, alpha, False)
        require(math.isclose(c["projected_gain"], c["mse_gain"], rel_tol=1e-9, abs_tol=1e-12),
                f"Projected and direct gains disagree against {b}")
        comparisons[b] = c
    tid = S["lai_ids"][target]
    self_expression = ({"GeneID": tid, "treated_mean": float(expr.loc[tid, spec["treated"]].mean()),
                        "control_mean": float(expr.loc[tid, spec["control"]].mean())} if tid in expr.index
                       else {"status": "unavailable", "GeneID": tid})
    if "treated_mean" in self_expression:
        self_expression["difference"] = self_expression["treated_mean"] - self_expression["control_mean"]
    record = {"status": "completed", "project": spec["project"], "target": target, "direction": direction,
              "forecast_sign": sign, "n_treated": len(spec["treated"]), "n_control": len(spec["control"]),
              "coverage": coverage, "observed": {"mean": float(y.mean()), "mean_square": float(np.mean(y ** 2))},
              "models": models, "comparisons": comparisons, "target_self_expression": self_expression}
    table = pd.DataFrame({"contrast": name, "project": spec["project"], "GeneID": ids.to_numpy(), "observed": y,
                          **{m: P[m] for m in MODELS}})
    return record, table


def equal_projects(rows, projects):
    """Descriptive: each project's contrast mean, then the equal mean of the five projects (brief.md)."""
    measures = [("comparisons", b, k) for b in COMPARATORS for k in ("mse_gain", "relative_gain")]
    measures += [("models", m, k) for m in ("zero", *MODELS) for k in ("mse", "mean_signed_error")]
    measures += [("models", m, "pearson") for m in MODELS]
    summary = {}
    for field, name, key in measures:
        by = {}
        for project, contrasts in projects.items():
            values = [rows[c].get(field, {}).get(name, {}).get(key) for c in contrasts]
            by[project] = float(np.mean(values)) if None not in values else None
        complete = None not in by.values()
        entry = {"by_project": by, "equal_project_mean": float(np.mean(list(by.values()))) if complete else None}
        if not complete:
            entry["reason"] = "a required contrast estimate is unavailable"
        summary.setdefault(field, {}).setdefault(name, {})[key] = entry
    return summary


def secondary(S, design, out, config146):
    """The six batch 146 contrasts as registered there, recomputed from the 34 verified libraries; descriptive."""
    names = list(config146["contrasts"])
    require(sorted(names) == sorted(design["secondary"]["contrasts"]), "Secondary contrasts differ from design.yaml")
    counts, library_qc = B146.load_libraries(config146, out)
    expr = np.log2(1 + counts.div(counts.sum(axis=0), axis=1) * 1e6)  # full-library totals, as in batch 146
    projects, rows, tables = {}, {}, []
    for name in names:
        spec = config146["contrasts"][name]
        projects.setdefault(spec["project"], []).append(name)
        try:
            rows[name], table = contrast(name, spec, S, counts, expr, design)
            json.dumps(rows[name], allow_nan=False)
            tables.append(table)
        except Exception as exc:
            rows[name] = {"project": spec["project"], "target": spec["target"], **failure(exc)}
    failed = [n for n, r in rows.items() if r["status"] != "completed"]
    record = {"status": "partial_failure" if failed or library_qc["failed_runs"] else "completed",
              "failed_contrasts": failed, "libraries": library_qc,
              "inference": "nominal preparation-level Welch intervals conditional on independent libraries; "
                           "previously examined outcomes, descriptive only",
              "projects": {p: {n: rows[n] for n in ns} for p, ns in projects.items()},
              "equal_project_summary": equal_projects(rows, projects)}
    if tables:
        record["artifact"] = write(pd.concat(tables, ignore_index=True), out, "secondary_genes.tsv.gz")
    return record, {}


def main():
    out, mode, storage = destination()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    rec = {"status": "running", "mode": mode, "hypothesis": HYPOTHESIS, "deterministic": True, "seeds": [], "runs": 1,
           "registration": {"commit": REGISTRATION, "sha256": REGISTERED},
           "sha256": {f"{REL}/measure.py": sha256(Path(__file__))}, "inputs": {}, "batch146_receipts": {},
           "environment": {"python": sys.version, "platform": platform.platform(),
                           "command": [sys.executable, *sys.argv],
                           "cwd": str(Path.cwd()), "claude_project_dir": os.environ["CLAUDE_PROJECT_DIR"],
                           "output": str(out), "cpu_affinity": sorted(os.sched_getaffinity(0)),
                           "thread_variables": {v: os.environ[v] for v in THREAD_VARIABLES},
                           "git_head": head.strip() or None, "packages": packages()},
           "started_utc": datetime.now(timezone.utc).isoformat()}
    save(out, rec)
    try:
        rec["environment"]["thread_pools"] = threads()
        design = yaml.safe_load((BATCH / "design.yaml").read_text(encoding="utf-8"))
        require(design["experiment"] == EXP and [e["hypothesis"] for e in design["experiments"]] == [HYPOTHESIS]
                and tuple(design["queries"]) == TARGETS and tuple(design["controls"]) == COMPARATORS
                and design["primary"]["target"] == TARGETS[0] and design["primary"]["direction"] == "depletion"
                and design["compute"]["cpu"] == CPUS, "design.yaml does not register this experiment")
        pins = {}
        for line in (BATCH / "inputs.sha256").read_text(encoding="utf-8").splitlines():
            digest, rel = line.split()
            require(rel not in pins, f"{rel} pinned twice")
            pins[rel] = digest
        counts_path = (ROOT / design["primary"]["counts"]).resolve(strict=True)
        outcome = [rel for rel in pins if (ROOT / rel).resolve() == counts_path]
        require(len(outcome) == 1 and {design["training"], design["atlas"], design["secondary"]["design"]} <= set(pins),
                "inputs.sha256 does not pin the registered counts, training, atlas and batch 146 design")
        outcome = outcome[0]
        rec["inputs"] = {rel: {"expected": digest, "status": "not_read_by_measure"} for rel, digest in pins.items()}
        rec["inputs"][outcome]["status"] = ("withheld_not_opened" if mode == "freeze"
                                            else "withheld_until_snapshot_verified")
        config146, _ = B146.registration(rec["batch146_receipts"])  # batch 146 design, manifest and annotation pins
        for rel, digest in rec["batch146_receipts"].items():
            if rel in pins:
                require(digest == pins[rel], f"{rel} differs between the batch 146 and batch 157 pins")
                rec["inputs"][rel].update(status="verified_by_batch146_registration", observed=digest)
        S = {"panel": config146["fixed_programs"]["matrix"] + config146["fixed_programs"]["cytokines"]}
        save(out, rec)
        if mode == "freeze":
            rec["freeze"] = section(freeze, S, out, rec, pins, design)
            rec["status"] = "frozen" if rec["freeze"]["status"] == "frozen" else "failed"
        else:
            S.update(code=sha256(BATCH / "forecast.py"), measure=rec["sha256"][f"{REL}/measure.py"])
            rec["sha256"][f"{REL}/forecast.py"] = S["code"]
            rec["frozen"] = section(frozen, S, storage)
            save(out, rec)
            if rec["frozen"]["status"] != "verified":
                rec.update(status="not_scored", not_scored_reason=rec["frozen"]["reason"])
            else:
                S["lai_ids"] = lai_ids(verify(rec, pins, design["atlas"]))
                rec["primary"] = section(primary, S, design, out, rec, pins, outcome)
                rec["decision"] = section(decide, S, rec["primary"], design, rec["frozen"]["training_targets"])
                save(out, rec)
                rec["transfer"] = (section(transfer, S, design, out) if rec["decision"].get("promotion") is True else
                                   {"status": "not_triggered", "reason": "registered promotion gate not passed"})
                save(out, rec)
                rec["secondary"] = section(secondary, S, design, out, config146)
                failed = [k for k in ("primary", "decision", "transfer", "secondary")
                          if rec[k]["status"] in ("failed", "partial_failure")]
                rec["failed_stages"] = failed
                rec["status"] = "partial_failure" if failed else "completed"
        rec["environment"]["thread_pools_final"] = threads()
    except Exception as exc:
        rec.update(status="failed", error=failure(exc))
    rec["receipts"] = {p.name: sha256(p) for p in sorted(out.iterdir())
                       if p.is_file() and p.name != "results.json" and not p.name.startswith(".")}
    rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save(out, rec)
    summary = {"results": str(out / "results.json"), "status": rec["status"]}
    if "pattern" in rec.get("decision", {}):
        summary["pattern"] = rec["decision"]["pattern"]
    print(json.dumps(summary), flush=True)
    return int(rec["status"] not in ("frozen", "completed"))


if __name__ == "__main__":
    sys.exit(main())
