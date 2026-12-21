#!/usr/bin/env python3
"""exp_161_gait_stain (H161A): exact finite bounds on how many MASTERS placebo completers (48 released; 55 randomized
as a denominator sensitivity) both gained habitual gait speed and had no Sirius Red increase, week 16 minus baseline,
on the 'for JMP' sheet of Long et al.'s pinned workbook (Figshare file 34825861).

Contract: experiments/batch_161/brief.md and design.yaml; thresholds, counts and digests are read from design.yaml.
The workbook reader, roster checks (one PLA / randomization-1 row per unique Study ID, 48 rows, sex, age), exact header
labels, physical domains (gait >= 0 m/s, stain 0-100 %), formula handling and CIFS guard are reused unchanged from
experiments/batch_156/measure.py (its SHA-256 is recorded). Changes are exact decimals of the stored cells (shortest
round-trip repr, the batch 156 convention); an inexact decimal step raises rather than moving a boundary case.
"""
import hashlib
import importlib.util
import json
import os
import platform
import re
import shlex
import sys
import tempfile
import traceback
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, Inexact, getcontext
from importlib import metadata
from pathlib import Path
from statistics import median

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
LOADER = ROOT / "experiments/batch_156/measure.py"
_spec = importlib.util.spec_from_file_location("measure_156", LOADER)
m156 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m156)  # sets the one-thread BLAS variables before numpy loads
import yaml  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

EXP = "exp_161_gait_stain"
PRODUCTION = m156.NAS / "project/runs/iteration_161/production"
OUTPUT_REL = Path("experiments/batch_161/results.json")
REGISTRY = BATCH / "storage/sources/MASTERS-registry.json"  # ClinicalTrials.gov record, participant flow FG001
VISITS = {"gait": ("gait_base", "gait_wk16"), "stain": ("stain_base", "stain_wk16")}
DOMAIN = {"gait": (Decimal(0), Decimal("Infinity")), "stain": (Decimal(0), Decimal(100))}  # brief.md MEASUREMENT
STATES = ("pass", "fail", "unresolved")
METHODS = [
    "Change = week 16 minus baseline within one 'd Study ID' row, in source units (m/s; percentage points of area).",
    "Gait passes when change >= gait_min; stain passes when change <= stain_max; exact threshold ties pass.",
    "A missing visit takes its whole domain (gait [0, inf) m/s, stain [0, 100] %); a component is pass or fail only "
    "if every admissible value agrees, otherwise unresolved. No imputation, MAR or exchangeability assumption.",
    "Joint: pass if both components must pass, fail if either must fail, else unresolved. L = passes, "
    "U = L + unresolved.",
    "Released (48): NEGATIVE if U < 25, POSITIVE if L >= 25, else PARTIALLY_IDENTIFIED. Started (55): [L, U + 7] vs "
    "28; the 7 unreleased randomized people (incl. adverse-event withdrawals) are unknown, never recoded as failures.",
    "Population interval, primary cell only, illustrative: Clopper-Pearson one-sided 97.5% lower bound for L/48 and "
    "upper bound for U/48; the union bound gives >= 95% joint coverage. Requires representative, independent sampling "
    "of completers (unverified); separate from the exact finite bounds.",
    "Grid cells other than the primary are secondary; stain_max 0.5 is an analyst tolerance, not repeatability.",
    "No hypothesis tests, p-values, seeds or data-driven cutpoints. Classes describe recorded changes and cannot "
    "separate individual adaptation from measurement error.",
]
require = m156.require


def scrub(text):
    """Remove Study IDs from batch 156 roster messages ('Study ID 12 on 2 rows', 'ambiguous Study ID 3.5')."""
    return re.sub(r"Study ID (?!with )('[^']*'|\S+)", "Study ID [redacted]", text)


def publish(output, exp):
    data = json.dumps({EXP: exp}, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=output.parent, prefix=".results.json.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, output)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def availability(p, comp):
    base, wk16 = (p["readings"][k]["status"] == "valid" for k in VISITS[comp])
    return "both" if base and wk16 else "baseline_only" if base else "week16_only" if wk16 else "neither"


def change_bounds(p, comp):
    """[low, high] of week 16 minus baseline over every value a missing visit could take in its domain."""
    (b_lo, b_hi), (f_lo, f_hi) = ((Decimal(repr(r["value"])),) * 2 if r["status"] == "valid" else DOMAIN[comp]
                                  for r in (p["readings"][k] for k in VISITS[comp]))
    return f_lo - b_hi, f_hi - b_lo


def classify(lo, hi, comp, t):
    if comp == "gait":  # passes at or above t
        return "pass" if lo >= t else "fail" if hi < t else "unresolved"
    return "pass" if hi <= t else "fail" if lo > t else "unresolved"  # stain passes at or below t


def census(people):
    out = {}
    for k in (*VISITS["gait"], *VISITS["stain"]):
        rs = [(p["row_position"], p["readings"][k]) for p in people]
        vals = [r["value"] for _, r in rs if r["status"] == "valid"]
        out[m156.FIELDS[k]] = {**{s: sum(r["status"] == s for _, r in rs) for s in ("valid", "missing", "invalid")},
                               "formula_cells": sum("formula" in r for _, r in rs), "domain": m156.DOMAINS[k][0],
                               "min": min(vals, default=None), "max": max(vals, default=None),
                               "invalid_cells": [{"row_position": pos, "reason": r["reason"], "raw": r.get("raw")}
                                                 for pos, r in rs if r["status"] == "invalid"]}
    return out


def tally(counts, n):
    return {**counts, "percent": {k: round(100 * v / n, 2) for k, v in counts.items()}}


def margin(n, lo, hi, majority, **extra):
    """Exact finite bounds [lo, hi] on the joint-pass count among n people against a strict majority."""
    return {"n": n, "majority": majority, **extra,
            **tally({"proven_pass_L": lo, "possible_pass_U": hi, "known_fail": n - hi, "unresolved": hi - lo}, n),
            "unresolved_passes_needed_for_majority": max(0, majority - lo),
            "pattern": "NEGATIVE" if hi < majority else "POSITIVE" if lo >= majority else "PARTIALLY_IDENTIFIED"}


def cell(people, g, s, n, ns):
    rows, ties, flips = [], Counter(gait=0, stain=0), Counter(gait=0, stain=0)
    for p in people:
        st = {}
        for comp, t in (("gait", g), ("stain", s)):
            lo, hi = p["bounds"][comp]
            st[comp] = classify(lo, hi, comp, t)
            ties[comp] += t in (lo, hi)
            if comp in p["float"]:  # what float subtraction of the same cells would have classified
                flips[comp] += classify(p["float"][comp], p["float"][comp], comp, float(t)) != st[comp]
        st["joint"] = ("fail" if "fail" in (st["gait"], st["stain"]) else
                       "pass" if st["gait"] == st["stain"] == "pass" else "unresolved")
        rows.append(st)
    c = {k: Counter(r[k] for r in rows) for k in ("gait", "stain", "joint")}
    L, U, gait_possible = c["joint"]["pass"], n - c["joint"]["fail"], n - c["gait"]["fail"]
    cc = [r["joint"] for r, p in zip(rows, people) if p["complete"]]
    return {"gait_min_m_s": str(g), "stain_max_pp": str(s),
            **{k: tally({state: c[k][state] for state in STATES}, n) for k in ("gait", "stain", "joint")},
            "crosstab_gait_by_stain": {f"gait_{a}": {f"stain_{b}": sum(r["gait"] == a and r["stain"] == b for r in rows)
                                                     for b in STATES} for a in STATES},
            "released": margin(n, L, U, n // 2 + 1),
            "started": margin(ns, L, U + ns - n, ns // 2 + 1, unreleased_unknown=ns - n),
            "complete_case": {"n": len(cc), **tally({"pass": cc.count("pass"), "fail": cc.count("fail")}, len(cc))},
            "gait_possible_passes": gait_possible, "gait_alone_excludes_majority": gait_possible < n // 2 + 1,
            "additional_exclusions_due_to_stain": gait_possible - U,
            "rows_with_change_bound_at_threshold": dict(ties),
            "float_subtraction_classification_differences": dict(flips)}


def population(lo, hi, n):
    low = float(binomtest(lo, n).proportion_ci(0.95, "exact").low)
    high = float(binomtest(hi, n).proportion_ci(0.95, "exact").high)
    return {"n": n, "from_L": lo, "from_U": hi, "lower_one_sided_97_5": low, "upper_one_sided_97_5": high,
            "joint_coverage_at_least": 0.95, "upper_at_or_below_one_half": high <= 0.5,
            "requires": "representative, independent sampling of completers (unverified)"}


def main():
    started = datetime.now(timezone.utc).isoformat()
    m156.on_nas(m156.NAS)
    cwd = Path.cwd().resolve()
    if cwd != PRODUCTION:
        raise SystemExit(f"REFUSED: cwd {cwd} is not the staged production folder {PRODUCTION}")
    m156.on_nas(cwd)
    (cwd / OUTPUT_REL.parent).mkdir(parents=True, exist_ok=True)
    output = m156.on_nas(cwd / OUTPUT_REL.parent) / OUTPUT_REL.name
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    exp = {"status": "incomplete", "output": str(output), "methods": METHODS, "provenance": {
        "started_utc": started, "python": sys.version, "platform": platform.platform(),
        "packages": {k: metadata.version(k) for k in ("numpy", "scipy", "openpyxl", "PyYAML")},
        "entry_command": shlex.join(sys.orig_argv), "cwd": str(cwd), "provider": "local",
        "cpu_affinity": sorted(os.sched_getaffinity(0)), "gpu": None, "seeds": [], "independent_runs": 1,
        "file_sha256": {str(p.relative_to(ROOT)): m156.sha256(p) for p in (
            Path(__file__).resolve(), LOADER, *(BATCH / f for f in ("design.yaml", "brief.md", "sources.md")))}}}
    publish(output, exp)
    try:
        design = yaml.safe_load((BATCH / "design.yaml").read_text(encoding="utf-8"))
        n, ns = design["released"], design["started_placebo"]
        exp.update(hypothesis=design["hypotheses"][0]["id"], pursuit=design["pursuit"])
        require(design["experiment"] == EXP and design["worksheet"] == m156.SHEET and design["workbook_sha256"] ==
                m156.SHA and n == m156.COHORT_N == design["complete_gait"] and design["majority"] ==
                {"released": n // 2 + 1, "started": ns // 2 + 1}, "design.yaml disagrees with the reused loader")
        source = m156.on_nas(m156.SOURCE)
        data = source.read_bytes()
        exp["source"] = {"path": str(m156.SOURCE.relative_to(ROOT)), "resolved": str(source), "bytes": len(data),
                         "sha256": hashlib.sha256(data).hexdigest(), "expected_sha256": design["workbook_sha256"]}
        require(exp["source"]["sha256"] == design["workbook_sha256"], "workbook SHA-256 differs from design.yaml")
        raw = m156.on_nas(REGISTRY).read_bytes()
        reg = exp["registry"] = {"path": str(REGISTRY.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(),
                                 "expected_sha256": design["registry_sha256"]}
        require(reg["sha256"] == design["registry_sha256"], "registry SHA-256 differs from design.yaml")
        record = json.loads(raw)
        flow = record["resultsSection"]["participantFlowModule"]
        require(len(flow["periods"]) == 1, f"{len(flow['periods'])} participant-flow periods; one expected")

        def placebo(items):
            return int(next(a["numSubjects"] for a in items if a["groupId"] == "FG001"))
        reg.update(nct_id=record["protocolSection"]["identificationModule"]["nctId"],
                   group=next(g["title"] for g in flow["groups"] if g["id"] == "FG001"),
                   milestones={m["type"]: placebo(m["achievements"]) for m in flow["periods"][0]["milestones"]},
                   withdrawals={w["type"]: placebo(w["reasons"]) for w in flow["periods"][0]["dropWithdraws"]})
        require(reg["nct_id"] == design["source_study"] and reg["group"].startswith("Placebo") and reg["milestones"] ==
                {"STARTED": ns, "COMPLETED": n, "NOT COMPLETED": ns - n} and sum(reg["withdrawals"].values()) == ns - n,
                f"registry FG001 flow {reg['milestones']} / {reg['withdrawals']} is not {ns} started, {n} completed")
        values, formulas, exp["source"]["sheets"] = m156.read_sheet(data)
        qc = {}
        try:
            people = m156.roster(values, formulas, qc)
        finally:
            kept = ("header_row_position", "rows_read", "header_columns", "keyed_rows", "distinct_study_ids",
                    "trailing_blank_rows", "sex_counts")
            exp["cohort_qc"] = {**{k: qc[k] for k in kept if k in qc},
                                "age": {k: v for k, v in qc.get("age", {}).items() if k in ("valid", "min", "max")},
                                "roster_issues": [scrub(i) for i in qc.get("roster_issues", [])]}
        exp["fields"] = census(people)
        bad = {f: c["invalid"] for f, c in exp["fields"].items() if c["invalid"]}
        require(not bad, f"invalid or unresolved-formula gait/stain cells: {bad}")
        getcontext().traps[Inexact] = True
        for p in people:
            p["avail"] = {c: availability(p, c) for c in VISITS}
            p["complete"] = all(a == "both" for a in p["avail"].values())
            p["bounds"] = {c: change_bounds(p, c) for c in VISITS}
            p["float"] = {c: p["readings"][VISITS[c][1]]["value"] - p["readings"][VISITS[c][0]]["value"]
                          for c in VISITS if p["avail"][c] == "both"}
        exp["availability"] = {**{c: {k: sum(p["avail"][c] == k for p in people) for k in
                                      ("both", "baseline_only", "week16_only", "neither")} for c in VISITS},
                               "all_four": sum(p["complete"] for p in people)}
        require(exp["availability"]["gait"]["both"] == design["complete_gait"] and exp["availability"]["all_four"] ==
                design["complete_gait_and_stain"], f"paired availability {exp['availability']} is not the registered "
                f"{design['complete_gait']}/{design['complete_gait_and_stain']} roster")
        exp["observed_median_change"] = {}
        for c in VISITS:
            observed = [p["bounds"][c][0] for p in people if p["avail"][c] == "both"]
            exp["observed_median_change"][c] = {"n": len(observed), "median_exact_decimal": str(median(observed)),
                                                "units": "m/s" if c == "gait" else "percentage points"}
        primary = (design["primary"]["gait_min"], design["primary"]["stain_max"])
        require(primary[0] in design["gait_m_s"] and primary[1] in design["stain_percentage_points"],
                "primary cell is not in the registered grid")
        exp["grid"] = {f"gait_min_{g}_stain_max_{s}": {"primary": (g, s) == primary,
                                                       **cell(people, Decimal(g), Decimal(s), n, ns)}
                       for g in design["gait_m_s"] for s in design["stain_percentage_points"]}
        key = f"gait_min_{primary[0]}_stain_max_{primary[1]}"
        rel = exp["grid"][key]["released"]
        exp["primary"] = {"cell": key, "registered_pattern": rel["pattern"],
                          "started_pattern": exp["grid"][key]["started"]["pattern"],
                          "population_interval": population(rel["proven_pass_L"], rel["possible_pass_U"], n)}
        exp["status"] = "completed"
    except Exception as exc:
        exp.update(status="failed", primary={"registered_pattern": "UNINTERPRETABLE"}, failure={
            "kind": "validation" if isinstance(exc, m156.Invalid) else "error",
            "reason": scrub(f"{type(exc).__name__}: {exc}"), "traceback": scrub(traceback.format_exc())})
        print(f"{EXP} failed: {exp['failure']['reason']}", file=sys.stderr, flush=True)
    exp["provenance"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    publish(output, exp)
    print(json.dumps({"experiment": EXP, "status": exp["status"], "output": str(output)}))
    return 0 if exp["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
