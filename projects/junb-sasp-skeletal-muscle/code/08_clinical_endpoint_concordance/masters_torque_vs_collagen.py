#!/usr/bin/env python3
"""exp_156_torque_collagen (H156A): week-16 minus week-4 knee-extension torque gain (N·m) versus baseline minus
week-16 Sirius Red reduction (percentage points) in the MASTERS placebo arm, one row per person of the 'for JMP'
sheet of Long et al.'s pinned workbook (Figshare 18450905 file 34825861).

Contract: experiments/batch_156/brief.md and design.yaml. Workbook conventions (header row located by the Study ID
cell, integral-number Study IDs compared as text, blank = None or whitespace, formula without cached value =
invalid, never missing) follow experiments/batch_125/measure.py; the partial-rank residualization, percentile
interval and plus-one permutation p follow experiments/batch_098/implement.py and batch_155/measure.py.
"""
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
import tempfile
import traceback
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from importlib import metadata
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"  # design.yaml compute: cpu 1; must precede the numpy import.
import numpy as np  # noqa: E402
import openpyxl  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
PRODUCTION = NAS / "project/runs/iteration_156/production"
OUTPUT_REL = Path("experiments/batch_156/results.json")
EXP, HYP, PURSUIT = "exp_156_torque_collagen", "H156A", "G3BB"
NAME = "MASTERS project muscle features placebo raw data for JAPPL.xlsx"
SOURCE = ROOT / "experiments/batch_125/storage/sources" / NAME
# design.yaml
SHA = "cd4f3c31154d2195c358531676f1dec4d2668b981de09584ad9935c937100b8c"
SHEET, GROUP, COHORT_N = "for JMP", "PLA", 48
SEXES = ("Female", "Male")
PRIMARY_N = {"Female": 15, "Male": 14}
MARGIN, ALPHA, B, MIN_VALID = 0.50, 0.05, 9999, 0.95
BOOT_SEED, PERM_SEED = 156, 157
# brief.md design clarifications and sources.md
GAIT_N = {"Female": 16, "Male": 15}
SITE_N = {"UABMAS": {"Female": 10, "Male": 9}, "UKMET": {"Female": 2, "Male": 1}, "missing": {"Female": 3, "Male": 4}}
AGE_CUTOFF, AGE_BELOW_N = 65, {"cohort": 2, "primary": 1}
SLOPE_PER = 10.0  # N·m, brief.md "per 10 N·m torque gain"
TOL = 1e-12  # permutation |r| equality tolerance, batch_142 design.yaml (as used in batch_155/measure.py)
SS_FLOOR = 1e-9  # residual sum of squares at or below this is a constant residual (ranks are O(1) to O(n))
FIELDS = {  # source header labels after stripping leading/trailing whitespace
    "id": "d Study ID", "group": "d Group", "rand": "d Rand Gr", "sex": "d Sex", "age": "d Age", "image": "Image ID",
    "torque_wk4": "y1 Biodex MVIC (N/m)_wk4", "torque_wk16": "Biodex MVIC (N/m)_wk16",
    "stain_base": "x1 %SR base", "stain_wk16": "% SR_wk16",
    "gait_base": "y1 gait_speed_m_s_base", "gait_wk16": "gait_speed_m_s_wk16",
}
DOMAINS = {  # registered physical domains: torque positive, stain in [0, 100], gait nonnegative
    "torque_wk4": ("> 0 N·m", lambda v: v > 0), "torque_wk16": ("> 0 N·m", lambda v: v > 0),
    "stain_base": ("0 to 100 %", lambda v: 0 <= v <= 100), "stain_wk16": ("0 to 100 %", lambda v: 0 <= v <= 100),
    "gait_base": (">= 0 m/s", lambda v: v >= 0), "gait_wk16": (">= 0 m/s", lambda v: v >= 0),
}
PRIMARY_FIELDS = ("torque_wk4", "torque_wk16", "stain_base", "stain_wk16")
GAIT_FIELDS = ("gait_base", "gait_wk16")
SITE = re.compile(r"(UABMAS|UKMET)")
ASSUMPTIONS = [
    "One person per 'd Study ID' row; torque, stain, gait, sex, age and Image ID are joined only within that row.",
    "Biodex MVIC is maximal isometric knee-extension torque in N·m (parent trial Table 2), despite the 'N/m' label.",
    "Changes are exact decimal differences of the stored cell values (shortest round-trip repr), so equal recorded "
    "differences tie exactly; float subtraction would split such ties by rounding.",
    "Sex is coded Male = 1, Female = 0 in the covariate; the partial coefficient does not depend on the coding.",
    "Bootstrap and permutation inference assume independent participants within fixed sex strata and, for the "
    "permutation, exchangeability of torque gain within sex under conditional independence.",
    "Percentile interval coverage is nominal only; strata of 14 to 16 people may under-cover.",
    "Subset analyses re-rank global midranks within the retained people.",
    "Site is the Image ID prefix only (UABMAS or UKMET); no site is inferred for a blank Image ID.",
    "design.yaml registers no separate gait bootstrap seed; the gait resamples use a new PCG64 generator seeded with "
    "the registered bootstrap seed 156.",
]


class Invalid(ValueError):
    """A registered source, roster, domain, count or variance check failed."""


def require(ok, message):
    if not ok:
        raise Invalid(message)


def on_nas(path):
    """Archival analysis module."""
    real = Path(path).resolve(strict=True)
    found = subprocess.run(["findmnt", "-rn", "-T", str(real), "-o", "TARGET,FSTYPE"], capture_output=True, text=True)
    fields = found.stdout.strip().splitlines()[-1].split() if found.returncode == 0 and found.stdout.strip() else []
    if not (real.is_relative_to(NAS) and fields in ([str(NAS), "cifs"], [str(NAS), "smb3"])):
        raise SystemExit(f"REFUSED: {real} is not on the mounted CIFS share {NAS} (findmnt: {found.stdout.strip()!r})")
    return real


def plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def publish(output, exp):
    data = json.dumps({EXP: exp}, indent=1, ensure_ascii=False, allow_nan=False, default=plain) + "\n"
    staged = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=output.parent, prefix=".results.json.", encoding="utf-8",
                                         delete=False) as tmp:
            staged = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(staged, output)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def failure(exc):
    return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- workbook

def blank(v):
    return v is None or isinstance(v, str) and not v.strip()


def cell(row, j):
    return row[j] if j < len(row) else None


def is_formula(f):
    return isinstance(f, str) and f.startswith("=") or type(f).__name__ in ("ArrayFormula", "DataTableFormula")


def is_one(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == 1


def key(v):
    """Study ID as text: trimmed text or an integral number; None when blank or ambiguous."""
    if isinstance(v, str):
        return v.strip() or None
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v == int(v):
        return str(int(v))
    return None


def text(v):
    return v if isinstance(v, str) or v is None else repr(v)


def reading(v, f, field=None):
    """One submitted cell: blank -> missing; formula without cached value, non-number, nonfinite or out-of-domain
    -> invalid with the raw value kept; otherwise valid. Never replaced by zero."""
    out = {"formula": True} if is_formula(f) else {}
    if out and v is None:
        return {**out, "status": "invalid", "reason": "formula without a cached value"}
    if blank(v):
        return {**out, "status": "missing"}
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return {**out, "status": "invalid", "raw": repr(v), "reason": f"non-numeric cell type {type(v).__name__}"}
    if not math.isfinite(v):
        return {**out, "status": "invalid", "raw": repr(v), "reason": "nonfinite"}
    if field in DOMAINS and not DOMAINS[field][1](v):
        return {**out, "status": "invalid", "raw": repr(v), "reason": f"outside registered domain {DOMAINS[field][0]}"}
    return {**out, "status": "valid", "value": v}


def read_sheet(data):
    """Cached values and a formula-aware pass of the same sheet, row-aligned."""
    books = [openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=d) for d in (True, False)]
    try:
        sheets = books[0].sheetnames
        require(SHEET in sheets, f"sheet {SHEET!r} absent; sheets {sheets}")
        values = [tuple(r) for r in books[0][SHEET].iter_rows(values_only=True)]
        formulas = [tuple(r) for r in books[1][SHEET].iter_rows(values_only=True)]
    finally:
        for b in books:
            b.close()
    require(len(values) == len(formulas), f"value and formula passes read {len(values)} and {len(formulas)} rows")
    return values, formulas, sheets


def roster(values, formulas, qc):
    """The 48 keyed rows, each PLA / randomization 1 / Female or Male / finite age; blank-ID rows must be trailing
    and content-free. Records the census in qc before raising on any defect."""
    is_label = lambda v, name: isinstance(v, str) and v.strip() == name  # noqa: E731
    heads = [i for i, r in enumerate(values) if any(is_label(v, FIELDS["id"]) for v in r)]
    require(len(heads) == 1, f"{len(heads)} rows hold a {FIELDS['id']!r} header cell")
    h = heads[0]
    cols = {}
    for k, name in FIELDS.items():
        hits = [j for j, v in enumerate(values[h]) if is_label(v, name)]
        require(len(hits) == 1, f"header {name!r} found at columns {[j + 1 for j in hits]}; exactly one required")
        cols[k] = hits[0]
    people, blanks, issues = [], [], []
    for i in range(h + 1, len(values)):
        r, f, pos = values[i], formulas[i], i + 1
        if blank(cell(r, cols["id"])):
            content = [j + 1 for j in range(max(len(r), len(f))) if not (blank(cell(r, j)) and blank(cell(f, j)))]
            if content:
                issues.append(f"row {pos}: blank Study ID with content in columns {content}")
            else:
                blanks.append(pos)
            continue
        if blanks:
            issues.append(f"row {pos}: keyed row after blank row {blanks[0]}; blank rows are not trailing")
        pid, group, rand, sex = (cell(r, cols[k]) for k in ("id", "group", "rand", "sex"))
        if key(pid) is None:
            issues.append(f"row {pos}: ambiguous Study ID {pid!r}")
        if group != GROUP:
            issues.append(f"row {pos}: {FIELDS['group']} is {text(group)!r}, not {GROUP!r}")
        if not is_one(rand):
            issues.append(f"row {pos}: {FIELDS['rand']} is {text(rand)!r}, not 1")
        if sex not in SEXES:
            issues.append(f"row {pos}: {FIELDS['sex']} is {text(sex)!r}, not one of {SEXES}")
        age = reading(cell(r, cols["age"]), cell(f, cols["age"]))
        if age["status"] != "valid":
            issues.append(f"row {pos}: {FIELDS['age']} {age['status']} {age.get('reason', '')}".rstrip())
        people.append({"study_id": key(pid) or repr(pid), "row_position": pos, "sex": text(sex),
                       "age": age.get("value"), "image_id": text(cell(r, cols["image"])),
                       "readings": {k: reading(cell(r, cols[k]), cell(f, cols[k]), k) for k in DOMAINS}})
    ids = Counter(p["study_id"] for p in people)
    issues += [f"Study ID {k} on {n} rows" for k, n in ids.items() if n > 1]
    if len(people) != COHORT_N or len(ids) != COHORT_N:
        issues.append(f"{len(people)} keyed rows with {len(ids)} distinct Study IDs; registered {COHORT_N}")
    ages = [p["age"] for p in people if p["age"] is not None]
    qc.update(header_row_position=h + 1, rows_read=len(values), rows_before_header=h,
              header_cells={k: values[h][j] for k, j in cols.items()}, header_columns={k: j + 1 for k, j in cols.items()},
              keyed_rows=len(people), distinct_study_ids=len(ids), trailing_blank_rows=len(blanks),
              trailing_blank_row_span=[blanks[0], blanks[-1]] if blanks else None,
              sex_counts=dict(Counter(p["sex"] for p in people)),
              age={"valid": len(ages), "min": min(ages, default=None), "max": max(ages, default=None),
                   f"below_{AGE_CUTOFF}": sorted(p["study_id"] for p in people if p["age"] is not None
                                                 and p["age"] < AGE_CUTOFF)},
              roster_issues=issues)
    require(not issues, "roster: " + "; ".join(issues))
    return people


def fields_census(people):
    out = {}
    for k in DOMAINS:
        c = Counter(p["readings"][k]["status"] for p in people)
        out[FIELDS[k]] = {"valid": c["valid"], "missing": c["missing"], "invalid": c["invalid"],
                          "formula_cells": sum("formula" in p["readings"][k] for p in people),
                          "invalid_cells": [{"study_id": p["study_id"], **p["readings"][k]} for p in people
                                            if p["readings"][k]["status"] == "invalid"]}
    return out


def complete(people, fields):
    return [p for p in people if all(p["readings"][k]["status"] == "valid" for k in fields)]


def change(p, later, earlier):
    """Exact decimal difference of the two stored cell values, returned as a double."""
    a, b = p["readings"][later]["value"], p["readings"][earlier]["value"]
    return float(Decimal(repr(a)) - Decimal(repr(b)))


# ---------------------------------------------------------------- statistics

def partial_rank(x, y, covariates=()):
    """Pearson correlation of the residuals of global midranks (average ties) of x and y after OLS on intercept +
    covariates. Returns (coefficient, None) or (nan, reason) for a rank-deficient design or constant residual."""
    n = len(x)
    rx, ry = rankdata(x), rankdata(y)
    z = np.column_stack([np.ones(n), *covariates])
    k = z.shape[1]
    if np.linalg.matrix_rank(z) < k or n - k < 2:
        return math.nan, f"design rank {int(np.linalg.matrix_rank(z))} of {k} columns or residual df {n - k} < 2"
    ex = rx - z @ np.linalg.lstsq(z, rx, rcond=None)[0]
    ey = ry - z @ np.linalg.lstsq(z, ry, rcond=None)[0]
    sx, sy = float(ex @ ex), float(ey @ ey)
    if sx <= SS_FLOOR or sy <= SS_FLOOR:
        return math.nan, "a residualized midrank vector is constant"
    return float(ex @ ey) / math.sqrt(sx * sy), None


def slope(x, y, male):
    """OLS coefficient of x in y ~ 1 + male + x, scaled to SLOPE_PER units of x; nan when rank-deficient."""
    z = np.column_stack([np.ones(len(x)), male, x])
    if np.linalg.matrix_rank(z) < 3:
        return math.nan
    return float(np.linalg.lstsq(z, y, rcond=None)[0][2]) * SLOPE_PER


def strata(sex):
    blocks = [np.flatnonzero(sex == s) for s in SEXES]
    require(all(len(b) for b in blocks), f"a sex stratum is empty: {[len(b) for b in blocks]}")
    return blocks


def resample_indices(blocks, seed):
    """B x n participant indices; within each draw, each sex stratum (SEXES order) is resampled with replacement
    at its observed size, so the sex composition is fixed. One Generator(PCG64(seed)) call per stratum."""
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.hstack([blk[rng.integers(0, len(blk), size=(B, len(blk)))] for blk in blocks])


def interval(draws):
    draws = np.asarray(draws, float)
    valid = draws[np.isfinite(draws)]
    fraction = len(valid) / len(draws)
    gate = fraction >= MIN_VALID
    return {"resamples": len(draws), "valid": len(valid), "invalid": len(draws) - len(valid),
            "valid_fraction": fraction, "minimum_valid_fraction": MIN_VALID, "gate_met": gate,
            "percentile_95": [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))] if gate else None}


def margin_decision(ci):
    lim = ci["percentile_95"]
    if lim is None:
        return "uninterpretable"
    return ("supports_strong_alignment" if lim[0] > MARGIN else "excludes_strong_alignment" if lim[1] < MARGIN
            else "unresolved")


def bootstrap_rank(x, y, male, idx):
    return np.array([partial_rank(x[i], y[i], [male[i]])[0] for i in idx])


def permutation(x, y, male, blocks, observed):
    """Two-sided test of conditional independence: torque gain permuted within sex, plus-one corrected."""
    rng = np.random.Generator(np.random.PCG64(PERM_SEED))
    order, perm = np.arange(len(x)), np.empty(B)
    for b in range(B):  # per draw, strata in SEXES order: Generator.permutation(block)
        for blk in blocks:
            order[blk] = rng.permutation(blk)
        perm[b] = partial_rank(x[order], y, [male])[0]
    finite = perm[np.isfinite(perm)]
    invalid = B - len(finite)
    exceed = int((np.abs(finite) >= abs(observed) - TOL).sum())
    p = None if invalid else (1 + exceed) / (B + 1)
    return {"permutations": B, "seed": PERM_SEED, "generator": "numpy PCG64", "permuted": "torque gain within sex",
            "invalid": invalid, "exceedances": exceed, "tie_tolerance": TOL, "two_sided_p_plus_one": p,
            "monte_carlo_se": None if p is None else math.sqrt(p * (1 - p) / B), "alpha": ALPHA,
            "p_below_alpha": None if p is None else p < ALPHA,
            "null": "independence of the sex-residualized ranks (zero), not the +0.50 margin",
            **({"reason": "undefined permuted coefficients; p withheld"} if invalid else {})}


def summary(v):
    v = np.asarray(v, float)
    return {"n": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())}


def ties(v):
    groups = {val: n for val, n in Counter(np.asarray(v, float).tolist()).items() if n > 1}
    return {"tied_value_groups": len(groups), "observations_in_ties": sum(groups.values()),
            "groups": [[val, n] for val, n in sorted(groups.items())]}


def sign(v):
    return "positive" if v > 0 else "negative" if v < 0 else "zero"


# ---------------------------------------------------------------- secondary sections

def descriptive(prim, x, y, male, idx, x_float, y_float):
    cells = Counter((sign(a), sign(b)) for a, b in zip(x, y))
    return {
        "torque_gain_nm": {**summary(x), "mean_interval": interval(x[idx].mean(axis=1)), **ties(x)},
        "stain_reduction_pp": {**summary(y), "mean_interval": interval(y[idx].mean(axis=1)), **ties(y)},
        "visits": {FIELDS[k]: summary([p["readings"][k]["value"] for p in prim]) for k in PRIMARY_FIELDS},
        "sign_combinations": {f"torque_gain_{a}/stain_reduction_{b}": cells[(a, b)]
                              for a in ("positive", "zero", "negative") for b in ("positive", "zero", "negative")},
        "sign_note": "stain_reduction_positive = lower stained fraction at week 16; direction only",
        "slope_stain_reduction_pp_per_10_nm": {
            "model": "OLS stain reduction ~ 1 + Male + torque gain; coefficient x 10",
            "estimate": slope(x, y, male), "interval": interval([slope(x[i], y[i], male[i]) for i in idx])},
        "float_subtraction_rank_differences": {
            "torque_gain": int((rankdata(x) != rankdata(x_float)).sum()),
            "stain_reduction": int((rankdata(y) != rankdata(y_float)).sum())},
    }


def leave_one_out(ids, x, y, male, observed):
    values = {}
    for i, sid in enumerate(ids):
        keep = np.arange(len(x)) != i
        r, _ = partial_rank(x[keep], y[keep], [male[keep]])
        values[sid] = r if math.isfinite(r) else None
    defined = [v for v in values.values() if v is not None]
    return {"coefficient_by_omitted_person": values, "undefined": len(values) - len(defined),
            "range": [min(defined), max(defined)] if defined else None,
            "below_margin": sorted(k for k, v in values.items() if v is not None and v < MARGIN),
            "at_or_above_margin": sorted(k for k, v in values.items() if v is not None and v >= MARGIN),
            "primary_meets_margin": observed >= MARGIN}


def age_exclusion(people, prim, x, y, male):
    young = [p["study_id"] for p in people if p["age"] < AGE_CUTOFF]
    young_prim = [p["study_id"] for p in prim if p["age"] < AGE_CUTOFF]
    require(len(young) == AGE_BELOW_N["cohort"] and len(young_prim) == AGE_BELOW_N["primary"],
            f"recorded age < {AGE_CUTOFF}: {len(young)} of cohort, {len(young_prim)} of primary; registered "
            f"{AGE_BELOW_N['cohort']} and {AGE_BELOW_N['primary']}")
    keep = np.array([p["study_id"] not in young_prim for p in prim])
    r, reason = partial_rank(x[keep], y[keep], [male[keep]])
    return {"cohort_below_cutoff": young, "omitted": young_prim, "n": int(keep.sum()),
            "coefficient": r if math.isfinite(r) else None, **({"reason": reason} if reason else {}),
            "meets_margin": None if reason else r >= MARGIN,
            "note": "same estimate as the leave-one-out entry for the omitted person; the primary keeps all 29"}


def site_prefix(prim, x, y, male):
    prefix = []
    for p in prim:
        v = p["image_id"]
        if blank(v):
            prefix.append("missing")
            continue
        m = SITE.match(v.strip()) if isinstance(v, str) else None
        require(m is not None, f"{p['study_id']}: Image ID {v!r} has neither UABMAS nor UKMET prefix")
        prefix.append(m.group(1))
    counts = {s: {sx: sum(1 for p, q in zip(prim, prefix) if q == s and p["sex"] == sx) for sx in SEXES}
              for s in SITE_N}
    require(counts == SITE_N, f"site-prefix by sex {counts} differs from registered {SITE_N}")
    known = np.array([q != "missing" for q in prefix])
    uk = np.array([q == "UKMET" for q in prefix], float)
    r, reason = partial_rank(x[known], y[known], [male[known], uk[known]])
    require(reason is None, f"site-adjusted coefficient undefined: {reason}")
    return {"prefix_by_sex": counts, "n": int(known.sum()), "covariates": ["intercept", "Male", "UKMET"],
            "coefficient": r, "meets_margin": r >= MARGIN,
            "unassigned": sorted(p["study_id"] for p, q in zip(prim, prefix) if q == "missing"),
            "note": "descriptive; no site inference for blank Image IDs; one UKMET man precludes site strata"}


def gait(people, prim_ids):
    bad = [(p["study_id"], k, p["readings"][k]) for p in people for k in GAIT_FIELDS
           if p["readings"][k]["status"] == "invalid"]
    require(not bad, f"invalid gait cells: {bad}")
    g = complete(people, (*GAIT_FIELDS, "stain_base", "stain_wk16"))
    by_sex = {s: sum(p["sex"] == s for p in g) for s in SEXES}
    require(by_sex == GAIT_N, f"gait complete cases by sex {by_sex} differ from registered {GAIT_N}")
    xg = np.array([change(p, "gait_wk16", "gait_base") for p in g])
    yg = np.array([change(p, "stain_base", "stain_wk16") for p in g])
    sex = np.array([p["sex"] for p in g])
    male = (sex == "Male").astype(float)
    r, reason = partial_rank(xg, yg, [male])
    require(reason is None, f"gait coefficient undefined: {reason}")
    idx = resample_indices(strata(sex), BOOT_SEED)
    ci = interval(bootstrap_rank(xg, yg, male, idx))
    return {"n": len(g), "n_by_sex": by_sex, "x": "week 16 minus baseline gait speed (m/s)",
            "y": "baseline minus week 16 Sirius Red (pp)", "coefficient": r, "meets_margin": r >= MARGIN,
            "bootstrap": {"seed": BOOT_SEED, "generator": "numpy PCG64", "strata": "sex", **ci},
            "gait_gain_m_s": {**summary(xg), **ties(xg)}, "stain_reduction_pp": {**summary(yg), **ties(yg)},
            "overlap_with_primary": sum(p["study_id"] in prim_ids for p in g),
            "participants": [{"study_id": p["study_id"], "sex": p["sex"], "gait_gain_m_s": float(a),
                              "stain_reduction_pp": float(b)} for p, a, b in zip(g, xg, yg)],
            "note": "sensitivity only; no hypothesis test"}


# ---------------------------------------------------------------- main

def main():
    started = datetime.now(timezone.utc).isoformat()
    if len(sys.argv) != 1:
        raise SystemExit("REFUSED: this registered entry point accepts no arguments")
    on_nas(NAS)
    cwd = Path.cwd().resolve()
    if cwd != PRODUCTION:
        raise SystemExit(f"REFUSED: cwd {cwd} is not the staged production folder {PRODUCTION}")
    on_nas(cwd)
    (cwd / OUTPUT_REL.parent).mkdir(parents=True, exist_ok=True)
    output = on_nas(cwd / OUTPUT_REL.parent) / OUTPUT_REL.name
    if os.path.lexists(output):
        raise SystemExit(f"REFUSED: {output} already exists; one registered run")
    source = on_nas(SOURCE)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    exp = {
        "status": "incomplete", "hypothesis": HYP, "pursuit": PURSUIT, "output": str(output),
        "assumptions": ASSUMPTIONS,
        "methods": {
            "x": "Biodex MVIC week 16 minus week 4 (N·m)", "y": "x1 %SR base minus % SR_wk16 (percentage points)",
            "primary": "Pearson of residuals after OLS of global midranks (average ties) of x and y on intercept + "
                       "Male indicator, among people with all four readings valid",
            "bootstrap": f"{B} sex-stratified paired-participant resamples, reranked and refitted per draw; "
                         f"percentile 2.5/97.5 of valid draws; withheld if valid fraction < {MIN_VALID}",
            "permutation": f"{B} within-sex permutations of torque gain; p = (1 + #|r_perm| >= |r_obs| - {TOL}) / "
                           f"({B} + 1)",
            "rule": "point >= +0.50 meets; lower > +0.50 supports strong alignment; upper < +0.50 excludes it; "
                    "otherwise unresolved",
            "operating_margin": MARGIN, "alpha": ALPHA, "domains": {FIELDS[k]: d for k, (d, _) in DOMAINS.items()}},
        "provenance": {
            "started_utc": started, "python": sys.version, "platform": platform.platform(),
            "packages": {k: metadata.version(k) for k in ("numpy", "scipy", "openpyxl")},
            "entry_command": shlex.join(sys.orig_argv), "cwd": str(cwd), "provider": "local",
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "gpu": None, "cuda": None, "network": "not used",
            "seeds": {"bootstrap": BOOT_SEED, "permutation": PERM_SEED, "gait_bootstrap": BOOT_SEED},
            "independent_runs": 1,
            "file_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in
                            (Path(__file__).resolve(), *(BATCH / n for n in ("design.yaml", "brief.md", "sources.md",
                                                                             "registration_ledger.md")))}},
        "cohort_qc": {},
    }
    save = lambda: publish(output, exp)  # noqa: E731
    save()
    try:
        data = source.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        exp["source"] = {"path": str(SOURCE.relative_to(ROOT)), "resolved": str(source), "bytes": len(data),
                         "sha256": digest, "expected_sha256": SHA, "sheet": SHEET}
        require(digest == SHA, "workbook SHA-256 differs from the registered digest")
        values, formulas, exp["source"]["sheets"] = read_sheet(data)
        people = roster(values, formulas, exp["cohort_qc"])
        qc = exp["cohort_qc"]
        qc["fields"] = fields_census(people)
        qc["primary_missing_patterns"] = {
            "order": [FIELDS[k] for k in PRIMARY_FIELDS],
            "counts": dict(Counter("".join(p["readings"][k]["status"][0] for k in PRIMARY_FIELDS) for p in people))}
        exp["participants"] = people
        bad = [f"{p['study_id']} {FIELDS[k]}: {p['readings'][k]}" for p in people for k in PRIMARY_FIELDS
               if p["readings"][k]["status"] == "invalid"]
        require(not bad, "invalid primary cells: " + "; ".join(bad))
        prim = complete(people, PRIMARY_FIELDS)
        by_sex = {s: sum(p["sex"] == s for p in prim) for s in SEXES}
        qc["primary_complete"] = {"n": len(prim), "by_sex": by_sex, "registered": PRIMARY_N}
        require(by_sex == PRIMARY_N and len(prim) == sum(PRIMARY_N.values()),
                f"primary complete cases {by_sex} differ from registered {PRIMARY_N}")
        save()  # roster and denominators recorded before any change is computed
        x = np.array([change(p, "torque_wk16", "torque_wk4") for p in prim])
        y = np.array([change(p, "stain_base", "stain_wk16") for p in prim])
        sex = np.array([p["sex"] for p in prim])
        male = (sex == "Male").astype(float)
        blocks = strata(sex)
        rho, reason = partial_rank(x, y, [male])
        require(reason is None, f"primary coefficient undefined: {reason}")
        for p, a, b, ra, rb in zip(prim, x, y, rankdata(x), rankdata(y), strict=True):
            p["primary"] = {"torque_gain_nm": float(a), "stain_reduction_pp": float(b),
                            "torque_gain_midrank": float(ra), "stain_reduction_midrank": float(rb)}
        exp["primary"] = {"status": "completed", "n": len(prim), "n_by_sex": by_sex,
                          "covariates": ["intercept", "Male"], "coefficient": rho, "operating_margin": MARGIN,
                          "sample_rule": "meets" if rho >= MARGIN else "misses",
                          "registered_pattern": "POSITIVE" if rho >= MARGIN else "NEGATIVE"}
    except Exception as exc:
        exp.update(status="failed", primary={"registered_pattern": "UNINTERPRETABLE", **failure(exc)})
        print(f"{EXP} primary failure: {exp['primary']['reason']}", file=sys.stderr, flush=True)
        save()
        return 1
    save()
    failed = []
    idx = resample_indices(blocks, BOOT_SEED)  # shared by the primary interval and the descriptive intervals
    try:
        ci = interval(bootstrap_rank(x, y, male, idx))
        exp["primary"]["bootstrap"] = {"seed": BOOT_SEED, "generator": "numpy PCG64", "strata": "sex", **ci}
        exp["primary"]["population_decision"] = margin_decision(ci)
        exp["primary"]["interval_excludes_zero"] = (None if ci["percentile_95"] is None else
                                                    bool(ci["percentile_95"][0] > 0 or ci["percentile_95"][1] < 0))
    except Exception as exc:
        exp["primary"]["bootstrap"] = failure(exc)
        exp["primary"]["population_decision"] = "uninterpretable"
        failed.append("primary.bootstrap")
    save()
    try:
        exp["primary"]["permutation"] = permutation(x, y, male, blocks, rho)
    except Exception as exc:
        exp["primary"]["permutation"] = failure(exc)
        failed.append("primary.permutation")
    save()
    ids = [p["study_id"] for p in prim]
    x_float = np.array([p["readings"]["torque_wk16"]["value"] - p["readings"]["torque_wk4"]["value"] for p in prim])
    y_float = np.array([p["readings"]["stain_base"]["value"] - p["readings"]["stain_wk16"]["value"] for p in prim])
    sections = {
        "descriptive": lambda: descriptive(prim, x, y, male, idx, x_float, y_float),
        "unadjusted_ranks": lambda: dict(zip(("coefficient", "reason"), partial_rank(x, y, []))),
        "baseline_adjusted_ranks": lambda: {
            "covariates": ["intercept", "Male", "midrank torque week 4", "midrank stain baseline"],
            **dict(zip(("coefficient", "reason"), partial_rank(x, y, [
                male, rankdata([p["readings"]["torque_wk4"]["value"] for p in prim]),
                rankdata([p["readings"]["stain_base"]["value"] for p in prim])])))},
        "leave_one_out": lambda: leave_one_out(ids, x, y, male, rho),
        "age_exclusion": lambda: age_exclusion(people, prim, x, y, male),
        "site_prefix": lambda: site_prefix(prim, x, y, male),
        "gait": lambda: gait(people, set(ids)),
    }
    exp["secondary"] = {}
    for name, fn in sections.items():
        try:
            out = fn()
            if "coefficient" in out and not (isinstance(out["coefficient"], float) and math.isfinite(out["coefficient"])):
                out["coefficient"] = None  # undefined estimate: reason kept, never coerced to zero
            if out.get("reason") is None:
                out.pop("reason", None)
            if name in ("unadjusted_ranks", "baseline_adjusted_ranks") and out["coefficient"] is not None:
                out["meets_margin"] = out["coefficient"] >= MARGIN
            exp["secondary"][name] = {"status": "completed" if out.get("coefficient", 0) is not None
                                      else "undefined", **out}
        except Exception as exc:
            exp["secondary"][name] = failure(exc)
            failed.append(name)
            print(f"{EXP} {name}: {exc}", file=sys.stderr, flush=True)
        save()
    exp["failed_sections"] = failed
    exp["status"] = "partial" if failed else "completed"
    exp["provenance"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()
    print(json.dumps({"experiment": EXP, "status": exp["status"], "output": str(output)}))
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
