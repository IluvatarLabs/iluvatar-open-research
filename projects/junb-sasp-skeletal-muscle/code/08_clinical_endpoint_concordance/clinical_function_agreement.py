"""H168A clinical endpoint agreement and the G1 historical portfolio (iteration 168).

Implements experiments/batch_168/brief.md and design.yaml (registered) in one deterministic
CPU run: no fitting, no seeds, no new outcome. exp_168_function_agreement is computed from the 161 and
165 receipts; the Vienna strata that the 165 receipt does not itemize are recomputed from the pinned
release by the unchanged 165 functions, and must reproduce that receipt exactly before they are used.
exp_168_historical_portfolio is historical.summarize(root), supplied separately in this folder.

Every file in inputs.sha256 is verified before anything is read. The output holds aggregates only,
never participant identifiers. results.json is saved after each experiment; a failed arm or section
keeps an explicit failed record, with its traceback on stderr, and the exit status is then nonzero.

Both the project stage and the dispatch output directory must refer to storage/recovery.
"""
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAS = Path("<DATA_ROOT>")
B156, B161, B165 = (ROOT / "experiments" / f"batch_{n}" for n in (156, 161, 165))
EVIDENCE_BATCHES = (156, 161, 162, 163, 164, 165)
MANIFEST_ENTRIES = 19
# brief.md, UNIT OF ANALYSIS / EFFECTIVE N: "MASTERS supplies 22 of 48 placebo completers; Vienna supplies
# 19 of 35 as-treated recipients."
REGISTERED = {"MASTERS": {"gainers": 22, "roster": 48}, "Vienna": {"gainers": 19, "roster": 35}}
# batch_161/design.yaml: gait_m_s ['0.05','0.10'] x stain_percentage_points ['0','0.5']; workbook_sha256.
MASTERS_CELLS = [f"gait_min_{g}_stain_max_{s}" for g in ("0.05", "0.10") for s in ("0", "0.5")]
MASTERS_SHA256 = "cd4f3c31154d2195c358531676f1dec4d2668b981de09584ad9935c937100b8c"
VIENNA_SELECTION = "H165B_training_conservative"  # exp_165_release_envelope.conservative_envelope.training
COMPONENTS = ["sppb_gain", "mass", "il6"]
TRI = {1.0: "met", 0.0: "failed"}
UNITS = {
    "people": "counts of unique participants",
    "fractions": "share of the stated denominator of people, 0 to 1",
    "percent_and_pp": "percent of people; differences from 50% in percentage points",
    "MASTERS": {"gait": "m/s, week 16 minus baseline", "stain": "percentage points of Sirius Red-stained area",
                "torque": "N m (Biodex MVIC), week 16 minus week 4"},
    "Vienna": {"sppb": "SPPB points", "mass": "kg estimated appendicular skeletal muscle mass", "il6": "pg/mL"},
}
NOTES = [
    "Finite bounds are exact for these recorded people under each study's own operating rule; unknown tissue or "
    "inflammatory values widen them and are never imputed.",
    "Binomial limits and the two-roster mixture interval are illustrative; they need independent, representative "
    "sampling of functional responders within each trial, which is unverified.",
    "The two cohorts use different endpoints and selection: MASTERS two criteria (gait, staining), Vienna three "
    "(SPPB, estimated mass, IL-6). No cohort measured all four domains together.",
    "Observed-minus-independent counts are descriptive; they cannot establish biological antagonism or "
    "independence. A staining change near zero can reflect measurement error.",
    "Nothing here estimates an intervention's effect on aged human muscle or a common cross-study rate.",
]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def jsonable(record):
    """Round-trip through strict JSON so a non-finite or unserializable value fails inside its own arm."""
    return json.loads(json.dumps(record, allow_nan=False, default=native))


def load_json(path):
    return json.loads(Path(path).read_text())


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def failed(error, where):
    traceback.print_exc()
    return {"status": "failed", "where": where, "error_type": type(error).__name__, "detail": str(error)[:500],
            "traceback": "job stderr"}


def guard(design):
    """Use the registered output location within this attempt's mounted NAS stage."""
    storage = (HERE / "storage").resolve(strict=True)
    registered_stage = storage / "production"
    relative_output = (ROOT / design["output"]).resolve().relative_to(registered_stage)
    requested = Path(os.environ["CLAUDE_PROJECT_DIR"])
    stage = requested.resolve(strict=True)
    if not requested.is_absolute() or stage != storage / "recovery" or not stage.is_relative_to(NAS):
        raise RuntimeError(f"Expected recovery stage {storage / 'recovery'}, got {requested}")
    mounts = subprocess.check_output(["findmnt", "-rnT", str(stage), "-o", "TARGET,FSTYPE"], text=True).splitlines()
    if f"{NAS} cifs" not in mounts:
        raise RuntimeError(f"No CIFS mount at {NAS} for {stage}")
    return stage / relative_output


def verify_manifest():
    entries = [line.split(None, 1) for line in (HERE / "inputs.sha256").read_text().splitlines() if line.strip()]
    if len(entries) != MANIFEST_ENTRIES or any(len(e) != 2 for e in entries):
        raise RuntimeError(f"inputs.sha256 must list {MANIFEST_ENTRIES} 'sha256  path' entries")
    observed = {rel.strip(): digest(ROOT / rel.strip()) for _, rel in entries}
    bad = [rel.strip() for expected, rel in entries if observed[rel.strip()] != expected]
    if bad:
        raise RuntimeError(f"Input digest mismatch: {bad}")
    return observed


def save(output, results):
    payload = json.dumps(results, indent=2, allow_nan=False, default=native) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, suffix=".tmp", delete=False) as temp:
        temp.write(payload)
    Path(temp.name).replace(output)


# ---------------------------------------------------------------- finite bounds and illustrative limits

def one_sided_cp(count, n, tail):
    """Exact Clopper-Pearson lower and upper limits, each one-sided with error `tail`."""
    ci = binomtest(count, n).proportion_ci(confidence_level=1 - 2 * tail, method="exact")
    return ci.low, ci.high


def classify(lower, upper, threshold):
    return "positive" if lower > threshold else "negative" if upper <= threshold else "partially_identified"


def finite(F, U, S, threshold):
    """Share of functional gainers failing the joint criterion lies in [F/N, (F+U)/N]."""
    N = F + U + S
    lower, upper = F / N, (F + U) / N
    need = math.floor(N * threshold) + 1  # smallest count that is a strict majority of N
    if F >= need:
        change = {"kind": "known failures that would have to be reversed to lose the majority", "count": F - need + 1}
    elif F + U >= need:
        change = {"kind": "unknown records that would all have to fail to establish the majority",
                  "count": need - F, "unknown_records_that_would_have_to_pass_to_exclude_it": F + U - need + 1}
    else:
        change = {"kind": "records beyond every possible failure needed for a majority", "count": need - F - U}
    return {"N": N, "known_failures_F": F, "unknown_U": U, "definite_successes_S": S,
            "partition_holds": F + U + S == N, "failure_fraction_bounds": [lower, upper],
            "percent_bounds": [100 * lower, 100 * upper], "classification": classify(lower, upper, threshold),
            "lower_bound_minus_50_pp": 100 * (lower - threshold), "strict_majority_count": need,
            "records_to_change_majority": change}


def cohort(F, U, S, threshold, alpha):
    out = finite(F, U, S, threshold)
    tail = alpha / 2
    out["outer_binomial_limits"] = {
        "lower_at_F": one_sided_cp(F, out["N"], tail)[0], "upper_at_F_plus_U": one_sided_cp(F + U, out["N"], tail)[1],
        "tail_each": tail, "joint_coverage_at_least": 1 - alpha, "method": "exact Clopper-Pearson, union bound",
        "requires": "independent, representative sampling of functional responders in this trial (unverified)"}
    return out


def mixture(cells, alpha):
    """brief.md: lower CP limit on known failures and upper on possible failures per trial, each tail alpha/4,
    weighted by the fixed observed roster sizes."""
    total, tail = sum(c["N"] for c in cells.values()), alpha / (2 * len(cells))
    lower = sum(c["N"] / total * one_sided_cp(c["known_failures_F"], c["N"], tail)[0] for c in cells.values())
    upper = sum(c["N"] / total * one_sided_cp(c["known_failures_F"] + c["unknown_U"], c["N"], tail)[1]
                for c in cells.values())
    return {"weights": {k: c["N"] / total for k, c in cells.items()}, "tail_each": tail, "lower": lower,
            "upper": upper, "spans_50_percent": lower <= 0.5 <= upper,
            "note": "illustrative conditional outer interval for the two-roster mixture; not a common rate"}


def pooled(cells, threshold):
    F, U, S = (sum(c[k] for c in cells.values()) for k in ("known_failures_F", "unknown_U", "definite_successes_S"))
    out = finite(F, U, S, threshold)
    N = out["N"]
    out["one_record_sensitivity"] = {
        "lower_if_one_known_failure_were_not": max(F - 1, 0) / N,
        "classification_then": classify(max(F - 1, 0) / N, out["failure_fraction_bounds"][1], threshold),
        "upper_if_one_more_record_failed": min(F + U + 1, N) / N,
        "classification_then_upper": classify(out["failure_fraction_bounds"][0], min(F + U + 1, N) / N, threshold)}
    return out


# ---------------------------------------------------------------- association diagnostic

def rates(met, fail, unknown):
    n, resolved = met + fail + unknown, met + fail
    return {"n": n, "met": met, "failed": fail, "unknown": unknown,
            "pass_rate_bounds": [met / n, (met + unknown) / n] if n else None,
            "resolved_only": {"n": resolved, "pass_rate": met / resolved if resolved else None}}


def sign(x):
    return None if x is None else "higher_in_gainers" if x > 0 else "lower_in_gainers" if x < 0 else "equal"


def contrast(gainers, nongainers):
    """Finite risk difference bounds: gainer lower minus nongainer upper, gainer upper minus nongainer lower."""
    g, ng = rates(*gainers), rates(*nongainers)
    if g["pass_rate_bounds"] is None or ng["pass_rate_bounds"] is None:
        return {"gainers": g, "nongainers": ng, "status": "not computable: an empty group"}
    lo = g["pass_rate_bounds"][0] - ng["pass_rate_bounds"][1]
    hi = g["pass_rate_bounds"][1] - ng["pass_rate_bounds"][0]
    direction = "higher_in_gainers" if lo > 0 else "lower_in_gainers" if hi < 0 else "unresolved"
    a, b = g["resolved_only"]["pass_rate"], ng["resolved_only"]["pass_rate"]
    resolved = None if a is None or b is None else a - b
    return {"gainers": g, "nongainers": ng, "risk_difference_bounds": [lo, hi], "direction": direction,
            "resolved_only_difference": resolved, "resolved_only_direction": sign(resolved),
            "completeness_changes_direction": direction != sign(resolved)}


def independence(a, b, c, d):
    """Complete cases: a gainer & other criteria met, b gainer & failed, c nongainer & met, d nongainer & failed."""
    n = a + b + c + d
    expected = (a + b) * (a + c) / n if n else None
    return {"complete_cases": n, "gainers": a + b, "other_criteria_met": a + c, "observed_joint_successes": a,
            "expected_given_both_margins": expected,
            "observed_minus_expected": None if expected is None else a - expected,
            "note": "descriptive; conditions on both complete-case margins"}


def counts(status):
    return int((status == 1).sum()), int((status == 0).sum()), int(status.isna().sum())


def conjunction(frame):
    known = frame[["mass", "il6"]]
    return pd.Series(np.where(known.eq(0).any(axis=1), 0.0, np.where(known.eq(1).all(axis=1), 1.0, np.nan)),
                     index=frame.index)


def vienna_association(s):
    """Gainers vs nongainers on definite SPPB status; ambiguous function status is excluded."""
    gain, non = s[s["sppb_gain"] == 1], s[s["sppb_gain"] == 0]
    out = {c: contrast(counts(gain[c]), counts(non[c])) for c in ("mass", "il6")}
    out["mass_and_il6"] = contrast(counts(conjunction(gain)), counts(conjunction(non)))
    out["excluded_ambiguous_function_status"] = int(s["sppb_gain"].isna().sum())
    full = s[s[COMPONENTS].notna().all(axis=1)]
    both, g = conjunction(full) == 1, full["sppb_gain"] == 1
    out["independence_complete_case"] = independence(int((g & both).sum()), int((g & ~both).sum()),
                                                     int((~g & both).sum()), int((~g & ~both).sum()))
    return out


# ---------------------------------------------------------------- MASTERS (161 receipt)

def masters_checks(r, design):
    grid, primary = r["grid"], design["primary_clinical"]["MASTERS"]
    tabs = {k: grid[k]["crosstab_gait_by_stain"] for k in grid}
    checks = {
        "status_completed": r["status"] == "completed",
        "hypothesis_H161A": r["hypothesis"] == "H161A",
        "source_workbook_registered": r["source"]["sha256"] == r["source"]["expected_sha256"] == MASTERS_SHA256,
        "registered_grid_cells": sorted(grid) == sorted(MASTERS_CELLS),
        "primary_grid_flag_unchanged": ([k for k in grid if grid[k]["primary"]] == [primary]
                                        and r["primary"]["cell"] == primary),
        "released_denominator_48": all(grid[k]["released"]["n"] == REGISTERED["MASTERS"]["roster"] for k in grid),
        "crosstab_partitions_released": all(sum(sum(row.values()) for row in t.values())
                                            == REGISTERED["MASTERS"]["roster"] for t in tabs.values()),
        "gait_status_resolved_for_everyone": all(sum(t["gait_unresolved"].values()) == 0 for t in tabs.values()),
        "gait_pass_row_matches_component_count": all(sum(tabs[k]["gait_pass"].values()) == grid[k]["gait"]["pass"]
                                                     for k in grid),
        "primary_gainers_22": sum(tabs[primary]["gait_pass"].values()) == REGISTERED["MASTERS"]["gainers"],
    }
    return checks, tabs


def masters_counts(table):
    """Extract stain outcomes among confirmed gait responders in this threshold cell."""
    row = table["gait_pass"]
    return row["stain_fail"], row["stain_unresolved"], row["stain_pass"]


def masters_association(r, tabs):
    out = {}
    for cell, t in tabs.items():
        gain, non = t["gait_pass"], t["gait_fail"]
        resolved = sum(row["stain_pass"] + row["stain_fail"] for row in t.values())
        out[cell] = {
            "stain_pass": contrast((gain["stain_pass"], gain["stain_fail"], gain["stain_unresolved"]),
                                   (non["stain_pass"], non["stain_fail"], non["stain_unresolved"])),
            "independence_complete_case": independence(gain["stain_pass"], gain["stain_fail"],
                                                       non["stain_pass"], non["stain_fail"]),
            "resolved_stain_records": resolved,
            "resolved_equals_161_complete_case_n": resolved == r["grid"][cell]["complete_case"]["n"],
            "resolved_equals_paired_stain_records": resolved == r["availability"]["stain"]["both"],
        }
    return out


# ---------------------------------------------------------------- Vienna (165 receipt and pinned release)

def vienna_checks(r, rdesign):
    t = r["conservative_envelope"]["training"]
    g = t["sppb_gainers"]
    return {
        "status_completed": r["status"] == "completed",
        "hypothesis_H165B": r["hypothesis"] == "H165B",
        "same_pinned_input": r["input_checks"]["input_sha256"] == r["provenance"]["input_sha256"] == rdesign["sha256"],
        "h165a_receipt_premises_hold": r["h165a_receipt"]["all_hold"] is True,
        "visit_order_interpretable": r["visit_order"]["endpoint_interpretable"] is True,
        "training_recipients_35": t["recipients"] == rdesign["arms"]["training"] == REGISTERED["Vienna"]["roster"],
        "definite_gainers_19": g["n"] == t["components"]["sppb_gain"]["met"] == REGISTERED["Vienna"]["gainers"],
        "gainer_partition": g["joint_met"] + g["joint_failed"] + g["joint_unknown"] == g["n"],
    }


def load_165():
    """The unchanged 165 modules under batch-specific names.

    release_measure.py does `from measure import ...`; run from here that name would resolve to this file,
    so the 165 module is bound to it only while release_measure loads, then the name is released."""
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    measure165 = load("batch165_measure", B165 / "measure.py")
    previous = sys.modules.get("measure")
    sys.modules["measure"] = measure165
    try:
        release165 = load("batch165_release_measure", B165 / "release_measure.py")
    finally:
        if previous is None:
            sys.modules.pop("measure", None)
        else:
            sys.modules["measure"] = previous
    return measure165, release165


def vienna_recompute(receipt):
    """Rebuild the H165B conservative envelope exactly as release_measure.main does and check it against the
    receipt. Returns per-person tri-state frames for training recipients (kept in memory, never written)."""
    M, R = load_165()
    rdesign = load_yaml(B165 / "release_design.yaml")
    config = load_yaml(B165 / rdesign["base_config"])
    m, roster, alpha = config["measurement"], config["roster"], config["precision"]["alpha"]
    fields, anchors = rdesign["sppb_fields"], rdesign["orientation_anchors"]
    source = B165 / rdesign["input"]
    if M.digest(source) != rdesign["sha256"]:
        raise RuntimeError("Vienna release digest differs from release_design.yaml")
    v, meta = M.read(source, list(dict.fromkeys(
        [M.ID, M.VISIT, M.TREATED, *fields, m["mass"], m["il6"], *anchors, *anchors.values()])))
    input_checks = {"fields": M.check_fields(meta, m, roster["visits"]), "roster": M.check_roster(v, roster)}
    base = v[v[M.VISIT] == 1].set_index(M.ID)
    follow = v[v[M.VISIT] == 2].set_index(M.ID).reindex(base.index)
    p = M.person_frame(base, follow, m)
    forward, by_arm, usable = R.orientation(base, follow, p["arm"], rdesign, m)
    env = R.envelope(p, fields, config, forward)
    training = p["arm"] == next(code for code, label in M.ARMS.items() if label == "training")
    reproduced = {
        "fields_and_roster": jsonable(input_checks) == {k: receipt["input_checks"][k] for k in input_checks},
        "visit_order": (jsonable(by_arm) == receipt["visit_order"]["by_arm"]
                        and usable == receipt["visit_order"]["endpoint_interpretable"]),
        "training_envelope": (jsonable(R.describe(env[training], alpha))
                              == receipt["conservative_envelope"]["training"]),
    }
    raw = {f"{f}, {'display' if d else 'full'} precision": M.statuses(p, f, config, display=d, floor_unknown=True)
           for f in fields for d in (True, False)}  # the four interpretations R.envelope intersects
    masked = {}
    for name, frame in raw.items():
        frame = frame.copy()
        frame.loc[~forward, COMPONENTS] = np.nan  # as R.envelope: unqualified visit order is unknown
        known = frame[COMPONENTS]
        frame["joint"] = np.where(known.eq(0).any(axis=1), 0.0, np.where(known.eq(1).all(axis=1), 1.0, np.nan))
        masked[name] = frame[training]
    return {"envelope": env[training], "raw": {k: f[training] for k, f in raw.items()}, "masked": masked,
            "forward": forward[training], "reproduced": reproduced, "input_checks": input_checks,
            "sppb_fields": fields}


def gainer_split(frame):
    j = frame.loc[frame["sppb_gain"] == 1, "joint"]
    return {"N": len(j), "known_failures_F": int((j == 0).sum()), "unknown_U": int(j.isna().sum()),
            "definite_successes_S": int((j == 1).sum())}


def possible_gainers(rec, F, U, S, threshold):
    """Training recipients whose SPPB gain is unresolved across admitted interpretations (or visit order)."""
    s, fwd = rec["envelope"], rec["forward"]
    unresolved = s["sppb_gain"].isna()
    values = pd.concat([f["sppb_gain"] for f in rec["raw"].values()], axis=1)
    missing = values.isna().any(axis=1)
    joint = s.loc[unresolved, "joint"]
    kF, kU, kS = int((joint == 0).sum()), int(joint.isna().sum()), int((joint == 1).sum())
    k, N = kF + kU + kS, F + U + S
    if kS:
        raise RuntimeError("an unresolved SPPB gain cannot carry a definite joint success")
    return {
        "uncertain_sppb_responses": k,
        "reasons": {"visit_order_not_forward_supported": int((unresolved & ~fwd).sum()),
                    "missing_or_invalid_sppb_value": int((unresolved & fwd & missing).sum()),
                    "sppb_totals_disagree": int((unresolved & fwd & ~missing).sum())},
        "joint_status_of_uncertain": {"known_failure": kF, "unknown": kU},
        "include_all_possible_gainers": finite(F + kF, U + kU, S, threshold),
        "outer_over_inclusion": {
            "lower": F / (N + kU), "upper": (F + U + k) / (N + k),
            "classification": classify(F / (N + kU), (F + U + k) / (N + k), threshold),
            "rule": "lower adds only uncertain people without a known failure, as non-failures; "
                    "upper adds every uncertain person as a failure"},
    }


def score_fields(rec, envelope_direction):
    """Each SPPB total and precision on its own, against the labelled release, versus the envelope."""
    out, env = {}, rec["envelope"]
    for name, frame in rec["masked"].items():
        assoc = contrast(counts(conjunction(frame[frame["sppb_gain"] == 1])),
                         counts(conjunction(frame[frame["sppb_gain"] == 0])))
        out[name] = {"sppb_gain": dict(zip(("met", "failed", "unknown"), counts(frame["sppb_gain"]))),
                     "gainers": gainer_split(frame),
                     "mass_and_il6_contrast": assoc,
                     "direction_matches_envelope": assoc.get("direction") == envelope_direction}
    ges, score = (rec["raw"][f"{f}, display precision"]["sppb_gain"] for f in rec["sppb_fields"])
    both = ges.notna() & score.notna()
    out["total_comparison"] = {
        "sppb_gain_status_disagreements": int((ges[both] != score[both]).sum()),
        "known_in_only_one_total": int((ges.notna() ^ score.notna()).sum()),
        "envelope_gainers_gain_under_every_interpretation": bool(all(
            (f.loc[env["sppb_gain"] == 1, "sppb_gain"] == 1).all() for f in rec["masked"].values())),
    }
    return out


def tri_patterns(s):
    """All 27 met/failed/unknown combinations, complete and incomplete, as aggregate counts."""
    labels = s[COMPONENTS].apply(lambda col: col.map(lambda x: TRI.get(x, "unknown")))
    found = labels.apply(lambda row: ",".join(f"{c}={row[c]}" for c in COMPONENTS), axis=1).value_counts()
    keys = (",".join(f"{c}={x}" for c, x in zip(COMPONENTS, combo))
            for combo in product(("met", "failed", "unknown"), repeat=3))
    return {key: int(found.get(key, 0)) for key in keys}


# ---------------------------------------------------------------- the G3 arm

def correlations_156():
    r = load_json(B156 / "results.json")["exp_156_torque_collagen"]
    pr, gait = r["primary"], r["secondary"]["gait"]
    return {
        "note": "distinct measurements from the shared MASTERS release; not an independent cohort",
        "torque_gain_vs_stain_reduction": {
            "n": pr["n"], "coefficient": pr["coefficient"], "method": r["methods"]["primary"],
            "x": r["methods"]["x"], "y": r["methods"]["y"],
            "bootstrap_percentile_95": pr["bootstrap"]["percentile_95"],
            "permutation_two_sided_p": pr["permutation"]["two_sided_p_plus_one"],
            "registered_pattern": pr["registered_pattern"], "population_decision": pr["population_decision"]},
        "gait_gain_vs_stain_reduction": {
            "n": gait["n"], "coefficient": gait["coefficient"], "x": gait["x"], "y": gait["y"],
            "bootstrap_percentile_95": gait["bootstrap"]["percentile_95"], "meets_margin": gait["meets_margin"]},
    }


def section(record, name, compute):
    try:
        record[name] = compute()
    except Exception as error:
        record[name] = failed(error, name)
        record["failed_sections"].append(name)


def function_agreement(design, manifest):
    exp = next(e for e in design["experiments"] if e["id"] == "exp_168_function_agreement")
    threshold, alpha = design["clinical_majority"], design["alpha"]
    if design["primary_clinical"]["Vienna"] != VIENNA_SELECTION:
        raise RuntimeError(f"design.yaml Vienna selection is not {VIENNA_SELECTION}")
    r161 = load_json(B161 / "results.json")["exp_161_gait_stain"]
    r165 = load_json(B165 / "results.json")["exp_165_release_envelope"]
    rdesign, config165 = load_yaml(B165 / "release_design.yaml"), load_yaml(B165 / "design.yaml")
    record = {"status": "completed", "hypothesis": exp["hypothesis"], "outcome": exp["outcome"], "run_count": 1,
              "seeds": [], "units": UNITS, "notes": NOTES, "failed_sections": []}

    m_checks, tabs = masters_checks(r161, design)
    v_checks = vienna_checks(r165, rdesign)
    try:
        vienna = vienna_recompute(r165)
        v_checks.update({f"recomputed_{k}_reproduces_receipt": v for k, v in vienna["reproduced"].items()})
    except Exception as error:
        vienna = None
        record["vienna_recompute"] = failed(error, "vienna_recompute")
        record["failed_sections"].append("vienna_recompute")
    primary_cell = design["primary_clinical"]["MASTERS"]
    F, U, S = masters_counts(tabs[primary_cell])
    g = r165["conservative_envelope"]["training"]["sppb_gainers"]
    vF, vU, vS = g["joint_failed"], g["joint_unknown"], g["joint_met"]
    m_checks["primary_partition"] = F + U + S == REGISTERED["MASTERS"]["gainers"]
    v_checks["primary_partition"] = vF + vU + vS == REGISTERED["Vienna"]["gainers"]
    record["receipt_checks"] = {"MASTERS": {**m_checks, "all_hold": all(m_checks.values())},
                                "Vienna": {**v_checks, "all_hold": all(v_checks.values())}}
    invalid = [c for c, checks in record["receipt_checks"].items() if not checks["all_hold"]]
    if invalid:
        record["status"] = "uninterpretable"
        record["primary"] = {"classification": "uninterpretable", "invalid_cohorts": invalid,
                             "reason": "a receipt, partition, denominator or source-identity check failed"}
        return record

    record["sample_selection"] = {
        "MASTERS": {"trial": r161["registry"]["nct_id"], "arm": r161["registry"]["group"],
                    "randomized": r161["registry"]["milestones"]["STARTED"],
                    "released_completers": r161["grid"][primary_cell]["released"]["n"],
                    "paired_stain_records": r161["availability"]["stain"]["both"],
                    "functional_gainers": F + U + S, "uncertain_function_status": 0,
                    "rule": "gait change >= 0.10 m/s; joint criterion adds Sirius Red change <= 0 pp (161 primary)"},
        "Vienna": {"randomized": {"training": config165["roster"]["assigned_training"],
                                  "social_support": config165["roster"]["assigned_social"]},
                   "received_as_treated": {"training": config165["roster"]["received_training"],
                                           "social_support": config165["roster"]["received_social"]},
                   "crossovers": config165["roster"]["crossovers"],
                   "training_visit_order": r165["visit_order"]["by_arm"]["training"],
                   "functional_gainers": vF + vU + vS,
                   "uncertain_sppb_responses": r165["conservative_envelope"]["training"]["components"]
                   ["sppb_gain"]["unknown"],
                   "rule": "SPPB gain >= 1 under every admitted interpretation; joint criterion adds retained "
                           "estimated mass and nonincreasing IL-6 (H165B conservative envelope)"},
    }
    cohorts = {"MASTERS": cohort(F, U, S, threshold, alpha), "Vienna": cohort(vF, vU, vS, threshold, alpha)}
    cohorts["MASTERS"]["cell"] = primary_cell
    cohorts["Vienna"]["selection"] = VIENNA_SELECTION
    record["cohorts"] = cohorts
    by_cell = {}
    for cell in MASTERS_CELLS:
        cF, cU, cS = masters_counts(tabs[cell])
        both = {"MASTERS": finite(cF, cU, cS, threshold), "Vienna": finite(vF, vU, vS, threshold)}
        by_cell[cell] = {"MASTERS": both["MASTERS"], "pooled": pooled(both, threshold)}
    primary_pooled = by_cell[primary_cell]["pooled"]["classification"]
    survives = all(c["pooled"]["classification"] == "positive" for c in by_cell.values())
    lows, highs = zip(*(c["failure_fraction_bounds"] for c in cohorts.values()))
    record["pooled"] = {
        "note": "secondary descriptive portfolio: disjoint rosters summed; each person judged by their own study's rule",
        "primary_cell": by_cell[primary_cell]["pooled"],
        "equal_weight_cohort_average": {"bounds": [sum(lows) / 2, sum(highs) / 2],
                                        "classification": classify(sum(lows) / 2, sum(highs) / 2, threshold)},
        "by_masters_cell": by_cell,
        "survives_all_four_masters_cells": survives,
        "classification": ("threshold_dependent" if primary_pooled == "positive" and not survives
                           else primary_pooled),
        "illustrative_mixture_interval": mixture(cohorts, alpha),
    }
    section(record, "masters_association", lambda: masters_association(r161, tabs))
    section(record, "masters_correlations_156", correlations_156)
    vienna_sections = {
        "vienna_association": lambda: vienna_association(vienna["envelope"]),
        "vienna_tri_state_patterns": lambda: tri_patterns(vienna["envelope"]),
        "vienna_possible_gainers": lambda: possible_gainers(vienna, vF, vU, vS, threshold),
        "vienna_score_fields": lambda: score_fields(
            vienna, record["vienna_association"].get("mass_and_il6", {}).get("direction")),
    }
    for name, compute in vienna_sections.items():
        if vienna is None:
            record[name] = {"status": "not computed", "reason": "vienna_recompute failed"}
            record["failed_sections"].append(name)
        else:
            section(record, name, compute)

    def directions():
        out = {f"MASTERS {k}": v["stain_pass"]["direction"] for k, v in record["masters_association"].items()}
        out["Vienna envelope mass_and_il6"] = record["vienna_association"]["mass_and_il6"]["direction"]
        return {"by_source_definition": out, "all_agree": len(set(out.values())) == 1}
    if not {"masters_association", "vienna_association"} & set(record["failed_sections"]):
        section(record, "association_directions", directions)
    record["evidence_receipts"] = {
        f"batch_{n}": {"sha256": manifest[f"experiments/batch_{n}/results.json"],
                       "experiments": {k: v.get("status") for k, v in
                                       load_json(ROOT / f"experiments/batch_{n}/results.json").items()}}
        for n in EVIDENCE_BATCHES}
    return record


# ---------------------------------------------------------------- the G1 arm

def historical_portfolio():
    spec = importlib.util.spec_from_file_location("batch168_historical", HERE / "historical.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    summary = module.summarize(ROOT)
    if not isinstance(summary, dict):
        raise TypeError(f"historical.summarize returned {type(summary).__name__}, not dict")
    return summary if "status" in summary else {"status": "completed", **summary}


# ---------------------------------------------------------------- entry point

def environment(started):
    def ver(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return "UNAVAILABLE"
    return {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "device": "CPU only", "gpu": None, "cuda": None, "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "provider": "local", "packages": {n: ver(n) for n in ("numpy", "pandas", "scipy", "PyYAML", "pyreadstat")},
            "command": [sys.executable, *sys.argv], "cwd": str(Path.cwd()),
            "CLAUDE_PROJECT_DIR": os.environ.get("CLAUDE_PROJECT_DIR"), "started_utc": started, "seeds": [],
            "independent_runs": 1, "network": "not used"}


def provenance(manifest):
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    code = {}
    for path in (Path(__file__).resolve(), HERE / "historical.py", HERE / "design.yaml", HERE / "brief.md",
                 HERE / "inputs.sha256"):
        code[str(path.relative_to(ROOT))] = digest(path) if path.is_file() else "ABSENT"
    return {"git_head": head.stdout.strip() if head.returncode == 0 else f"UNAVAILABLE: {head.stderr.strip()}",
            "code_sha256": code, "inputs_sha256_verified": manifest}


def main():
    started = datetime.now(timezone.utc).isoformat()
    design = load_yaml(HERE / "design.yaml")
    ids = [e["id"] for e in design["experiments"]]
    if ids != ["exp_168_function_agreement", "exp_168_historical_portfolio"] or design["compute"]["stochastic"]:
        raise RuntimeError(f"design.yaml experiments {ids} or compute settings differ from the registration")
    output = guard(design)
    results = {key: {"status": "pending"} for key in ids}
    try:
        manifest = verify_manifest()
    except Exception as error:
        for key in ids:
            results[key] = failed(error, "input manifest verification")
        save(output, results)
        return 1
    env = environment(started)
    material = []
    for key, compute in (("exp_168_function_agreement", lambda: function_agreement(design, manifest)),
                         ("exp_168_historical_portfolio", historical_portfolio)):
        try:
            record = jsonable(compute())
        except Exception as error:
            record = failed(error, key)
        if record.get("status") != "completed" or record.get("failed_sections"):
            material.append(key)
        record["environment"] = {**env, "finished_utc": datetime.now(timezone.utc).isoformat()}
        record["provenance"] = provenance(manifest)
        results[key] = record
        save(output, results)  # partial save after each experiment
    g3 = results["exp_168_function_agreement"]
    shown = ({k: c["classification"] for k, c in g3["cohorts"].items()} | {"pooled": g3["pooled"]["classification"]}
             if "cohorts" in g3 else g3.get("primary", g3.get("status")))
    print(f"Collected exp_168_function_agreement: {g3['status']} {shown}; "
          f"exp_168_historical_portfolio: {results['exp_168_historical_portfolio']['status']}; "
          f"material failures: {material or 'none'}; output {output}")
    return 1 if material else 0


if __name__ == "__main__":
    sys.exit(main())
