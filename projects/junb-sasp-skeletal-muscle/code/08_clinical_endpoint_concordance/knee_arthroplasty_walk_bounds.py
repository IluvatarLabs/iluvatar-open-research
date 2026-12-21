#!/usr/bin/env python3
"""Question (experiments/batch_163/brief.md): across every admissible within-arm
baseline/follow-up covariance, can the common-slope baseline-adjusted six-week
six-minute-walk difference (EAA minus placebo) in Dreyer 2018 reach +26 m?

One deterministic analytic run from published arm-level summaries: no seeds, no
sampling, no participant data. Method: sufficient-statistics reconstruction of a
two-intercept, common-slope OLS ANCOVA (doi:10.1002/jrsm.1434).

    T(q) = d - h*q*sqrt(Syy/Sxx), |q| <= Q = C/sqrt(Sxx*Syy)
    SE(q) = sqrt((1/nE + 1/nP + h^2/Sxx) * Syy*(1-q^2) / (nE+nP-3))
"""
import datetime as dt
import decimal
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import traceback
from pathlib import Path

import bs4
import numpy as np
import scipy
import yaml
from bs4 import BeautifulSoup
from scipy import stats

EXP = "exp_163_walk_bounds"
NAS = "<DATA_ROOT>"
ARMS = ("EAA", "placebo")
REG_GROUP = {"EAA": "Essential Amino Acids (EAA)", "placebo": "Placebo (Alanine)"}
T4_HEAD = ("Placebo Group * (N = 20) EAA Group * (N = 19)",
           "Variable Baseline Postop. Baseline Postop. P Value †")
T4_VISIT, T4_LABEL = "6 weeks postop.", "6-min walk distance (m)"
T3_LABEL, T3_P = "Involved leg", "0.03 (0.04)"
ABSTRACT_ID = "abstract1"
ABSTRACT_TEXT = ("in the involved leg (−8.5% ± 2.5% compared with −13.4% ± 1.9%; "
                 "p = 0.033) and the contralateral leg")
WALK = {"title": "6-Minute Walk", "timeFrame": "6 weeks after baseline",
        "unitOfMeasure": "meters", "dispersionType": "Standard Deviation",
        "paramType": "MEAN", "pValue": ".48", "statisticalMethod": "ANCOVA"}
MRI = {"title": "MRI Quadriceps Involved Leg", "timeFrame": "6 weeks after baseline"}
NUM = r"[+-]?\d*\.?\d+"

_SPACE = re.compile(r"[\s\u00a0\u2000-\u200b\u202f\u205f\u3000]+")
_DASH = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})


def norm(s):
    return _SPACE.sub(" ", s).strip()


def key(s):
    """Whitespace-free, dash-normalised form for comparing registered strings."""
    return _SPACE.sub("", s).translate(_DASH)


def number(raw):
    """Parse a displayed number and keep its last displayed decimal (rounding guard)."""
    dec = decimal.Decimal(key(raw))
    if not dec.is_finite():
        raise ValueError(f"non-finite number {raw!r}")
    places = max(0, -dec.as_tuple().exponent)
    return {"raw": raw, "value": float(dec), "decimals": places, "half_unit": 0.5 * 10.0 ** -places}


def mean_sem(raw):
    m = re.fullmatch(rf"({NUM})±({NUM})", key(raw))
    if not m:
        raise ValueError(f"cell is not 'mean ± SEM': {raw!r}")
    return {"raw": raw, "mean": number(m[1]), "sem": number(m[2])}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cells(tr):
    return [norm(c.get_text(" ")) for c in tr.find_all(["td", "th"], recursive=False)]


def visit_heading(c):
    return bool(c) and c[0] != "" and not any(c[1:]) and bool(
        re.search(r"week|month|day|postop|preop|baseline", c[0], re.I))


def require_nas():
    with open("/proc/mounts", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            mp = re.sub(r"\\([0-7]{3})", lambda g: chr(int(g[1], 8)), parts[1])
            if mp == NAS and parts[2] in ("cifs", "smb3"):
                return parts[2]
    sys.exit(f"refusing to start: {NAS} is not a mounted CIFS filesystem")


# ---------------------------------------------------------------- source parsing
def table_iv(soup):
    found = []
    for tb in soup.select("#T4 table"):
        rows = tb.find_all("tr")
        if len(rows) < 2 or [key(" ".join(cells(r))) for r in rows[:2]] != [key(h) for h in T4_HEAD]:
            continue
        visits = [i for i, r in enumerate(rows)
                  if visit_heading(cells(r)) and key(cells(r)[0]) == key(T4_VISIT)]
        if len(visits) != 1:
            raise ValueError(f"Table IV has {len(visits)} '{T4_VISIT}' visit rows")
        row = None
        for r in rows[visits[0] + 1:]:
            c = cells(r)
            if visit_heading(c):
                break
            if c and key(c[0]) == key(T4_LABEL):
                row = c
                break
        if row is None or len(row) != 6:
            raise ValueError(f"'{T4_LABEL}' row under '{T4_VISIT}' missing or not 6 cells: {row}")
        note = norm(soup.find(id="T4").get_text(" "))
        if "standard error" not in note:
            raise ValueError("Table IV dispersion footnote is unavailable")
        found.append({"header_rows": [cells(r) for r in rows[:2]], "row": row,
                      "dispersion_label_evidence":
                          re.findall(r"[^.]*(?:\bSEM\b|standard error)[^.]*", note)[:3]})
    if not found:
        raise ValueError("Table IV with the registered header rows not found")
    if any(f["row"] != found[0]["row"] for f in found):
        raise ValueError("duplicate copies of Table IV disagree on the 6MWD row")
    return dict(found[0], copies_in_source=len(found))


def t3_involved(soup):
    rows = {tuple(c) for c in map(cells, soup.select("#T3 tr"))
            if c and key(c[0]) == key(T3_LABEL) and key(c[-1]) == key(T3_P)}
    if len(rows) != 1:
        raise ValueError(f"Table III '{T3_LABEL}' row with p '{T3_P}': {len(rows)} distinct matches")
    row = list(rows.pop())
    p = re.fullmatch(r"(\d*\.\d+)\((\d*\.\d+)\)", key(row[-1]))
    return {"row_raw": row, "p_cell_raw": row[-1], "p_first": float(p[1]),
            "p_parenthetical": float(p[2]),
            "note": "published ANCOVA on baseline-adjusted absolute AU outcome; the meaning of "
                    "each p is defined by the Table III footnote, recorded raw, not re-derived"}


def abstract_values(soup):
    ab = soup.find(id=ABSTRACT_ID)
    if ab is None:
        raise ValueError(f"#{ABSTRACT_ID} not found")
    text = norm(ab.get_text(" ")).translate(_DASH)
    hits = list(re.finditer(r"\s*".join(map(re.escape, key(ABSTRACT_TEXT))), text))
    if len(hits) != 1:
        raise ValueError(f"registered abstract passage found {len(hits)} times")
    g = re.search(rf"\(({NUM})%±({NUM})%comparedwith({NUM})%±({NUM})%;p=({NUM})\)", key(hits[0][0]))
    clause = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text[:hits[0].start()])[-1]
    eaa = re.search(r"\bEAA\b|essential amino acid", clause, re.I)
    plc = re.search(r"placebo", clause, re.I)
    first = "EAA" if eaa and (not plc or eaa.start() < plc.start()) else ("placebo" if plc else None)
    vals = [{"pct": number(g[1]), "se": number(g[2])}, {"pct": number(g[3]), "se": number(g[4])}]
    arms = None if first is None else dict(zip((first, "placebo" if first == "EAA" else "EAA"), vals))
    return {"passage": hits[0][0], "clause_before_passage": clause,
            "first_arm": first, "arm_identity_rule": "first arm named in the sentence before the "
            "passage owns the first value; audit against clause_before_passage",
            "values_in_order": vals, "arms": arms, "reported_p": number(g[5]),
            "se_label_evidence": re.findall(r"[^.]*(?:\bSEM?\b|standard error)[^.]*", text)[:3]}


def registry_outcome(reg, spec):
    oms = reg["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]
    hits = [o for o in oms if norm(o.get("title", "")) == spec["title"]
            and norm(o.get("timeFrame", "")) == spec["timeFrame"]]
    if len(hits) != 1:
        raise ValueError(f"registry outcome {spec['title']!r} at {spec['timeFrame']!r}: {len(hits)} matches")
    o = hits[0]
    counts = {c["groupId"]: c["value"] for c in o["denoms"][0]["counts"]}
    meas = {m["groupId"]: m for m in o["classes"][0]["categories"][0]["measurements"]}
    arms = {}
    for a in ARMS:
        ids = [g["id"] for g in o["groups"] if norm(g.get("title", "")) == REG_GROUP[a]]
        if len(ids) != 1:
            raise ValueError(f"registry group {REG_GROUP[a]!r}: {len(ids)} matches")
        arms[a] = {"group_id": ids[0], "denominator": int(counts[ids[0]]),
                   "measurement_raw": meas[ids[0]]}
    analyses = o.get("analyses") or []
    return {"outcome_raw": o, "arms": arms, "analysis_0": analyses[0] if analyses else None}


def registry_mri(reg, n):
    r = registry_outcome(reg, MRI)
    den = {a: r["arms"][a]["denominator"] for a in ARMS}
    return {"denominators": den, "denominators_match_design": den == n, **r}


# ---------------------------------------------------------------- statistics
def welch(diff, se1, n1, se2, n2, alpha):
    v1, v2 = se1 ** 2, se2 ** 2
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    se, tc = math.sqrt(v1 + v2), stats.t.ppf(1 - alpha / 2, df)
    return {"difference": diff, "se": se, "welch_df": df, "t_crit": tc,
            "ci": [diff - tc * se, diff + tc * se], "level": 1 - alpha}


def model(v, alpha):
    E, P = v["EAA"], v["placebo"]
    s = {a: v[a]["sem"]["value"] * math.sqrt(v[a]["n"]) for a in ARMS}
    u = {a: v[a]["u"]["value"] for a in ARMS}
    w = {a: v[a]["n"] - 1 for a in ARMS}
    Sxx = sum(w[a] * s[a] ** 2 for a in ARMS)
    Syy = sum(w[a] * u[a] ** 2 for a in ARMS)
    C = sum(w[a] * s[a] * u[a] for a in ARMS)
    d = E["y"]["value"] - P["y"]["value"]
    h = E["x"]["value"] - P["x"]["value"]
    df = E["n"] + P["n"] - 3
    K = math.sqrt((1 / E["n"] + 1 / P["n"] + h * h / Sxx) * Syy / df)
    return {"baseline_sd_from_sem": s, "followup_sd": u, "Sxx": Sxx, "Syy": Syy, "C": C,
            "Q": C / math.sqrt(Sxx * Syy), "d": d, "h": h, "a": h * math.sqrt(Syy / Sxx),
            "max_abs_slope": C / Sxx, "K": K, "df": df, "tcrit": stats.t.ppf(1 - alpha / 2, df),
            "level": 1 - alpha}


def p_at(m, q):
    se = m["K"] * math.sqrt(max(0.0, 1 - q * q))
    return 2 * stats.t.sf(abs(m["d"] - m["a"] * q) / se, m["df"]) if se > 0 else None


def envelope(m, q1, q2):
    """Exact extrema over q in [q1,q2]: T is linear; T+hw concave and T-hw convex in q,
    so endpoints plus the single analytic stationary point cover every extremum."""
    d, a, K, tc = m["d"], m["a"], m["K"], m["tcrit"]
    T = lambda q: d - a * q
    hw = lambda q: tc * K * math.sqrt(max(0.0, 1 - q * q))
    R = math.hypot(a, tc * K)
    inr = lambda *qs: [q for q in qs if q1 <= q <= q2]
    qU = max(inr(q1, q2, -a / R), key=lambda q: T(q) + hw(q))
    qL = min(inr(q1, q2, a / R), key=lambda q: T(q) - hw(q))
    qTmax, qTmin = max((q1, q2), key=T), min((q1, q2), key=T)
    qwide, qnarrow = min(max(0.0, q1), q2), max((q1, q2), key=abs)
    ci = lambda q: [T(q) - hw(q), T(q) + hw(q)]
    return {"q_range": [q1, q2], "T_min": T(qTmin), "q_at_T_min": qTmin,
            "T_max": T(qTmax), "q_at_T_max": qTmax,
            "ci_lower_envelope": T(qL) - hw(qL), "q_at_ci_lower_envelope": qL,
            "ci_upper_envelope": T(qU) + hw(qU), "q_at_ci_upper_envelope": qU,
            "half_width_max": hw(qwide), "q_at_half_width_max": qwide,
            "half_width_min": hw(qnarrow), "q_at_half_width_min": qnarrow,
            "ci_at_q_lo": ci(q1), "ci_at_q_hi": ci(q2), "level": m["level"]}


def rounding_bounds(v):
    """Outward half-unit of each displayed decimal; |slope| <= max C / min Sxx."""
    lo = lambda x: x["value"] - x["half_unit"]
    hi = lambda x: x["value"] + x["half_unit"]
    E, P = v["EAA"], v["placebo"]
    Sxx_min = sum((v[a]["n"] - 1) * (lo(v[a]["sem"]) * math.sqrt(v[a]["n"])) ** 2 for a in ARMS)
    C_max = sum((v[a]["n"] - 1) * hi(v[a]["sem"]) * math.sqrt(v[a]["n"]) * hi(v[a]["u"]) for a in ARMS)
    h_abs_max = max(abs(hi(E["x"]) - lo(P["x"])), abs(lo(E["x"]) - hi(P["x"])))
    # final means: hull of article and registry displays, which is never narrower than either
    y_hi = {a: max(hi(v[a]["y"]), hi(v[a]["y_article"])) for a in ARMS}
    y_lo = {a: min(lo(v[a]["y"]), lo(v[a]["y_article"])) for a in ARMS}
    d_hi, d_lo = y_hi["EAA"] - y_lo["placebo"], y_lo["EAA"] - y_hi["placebo"]
    slope = C_max / Sxx_min
    return {"Sxx_min": Sxx_min, "C_max": C_max, "max_abs_slope_bound": slope,
            "h_abs_max": h_abs_max, "d_max": d_hi, "d_min": d_lo,
            "T_max_upper_bound": d_hi + h_abs_max * slope,
            "T_min_lower_bound": d_lo - h_abs_max * slope,
            "decimals_observed": {a: {k: v[a][k]["decimals"] for k in ("x", "sem", "y", "y_article", "u")}
                                  for a in ARMS}}


def margin_report(m, env, rb, margin):
    q_star = (m["d"] - margin) / m["a"] if m["a"] else None
    if env["T_max"] >= margin:
        point = "max_reaches_margin"
    elif rb is not None and rb["T_max_upper_bound"] >= margin:
        point = "rounding_ambiguous"
    else:
        point = "excluded_rounding_protected" if rb is not None else "excluded_nominal"
    if env["ci_upper_envelope"] < margin:
        pop = "margin_excluded_by_upper_confidence_envelope"
    elif env["ci_lower_envelope"] >= margin:
        pop = "envelope_entirely_at_or_above_margin"
    else:
        pop = "unresolved_envelope_spans_margin"
    out = {"margin_m": margin, "T_max_minus_margin_m": env["T_max"] - margin,
           "q_where_T_equals_margin": q_star,
           "q_where_T_equals_margin_feasible": q_star is not None and abs(q_star) <= m["Q"],
           "baseline_slope_needed": (m["d"] - margin) / m["h"] if m["h"] else None,
           "max_abs_feasible_slope": m["max_abs_slope"],
           "whole_range_at_or_above_margin": env["T_min"] >= margin,
           "point_set": point, "population": pop}
    if rb is not None:
        out["rounding_protected_T_max_minus_margin_m"] = rb["T_max_upper_bound"] - margin
        out["whole_range_at_or_above_margin_rounding_protected"] = rb["T_min_lower_bound"] >= margin
    return out


def p_inversion(m, p_lo, p_hi):
    """All q with p(q) in [p_lo, p_hi]. |T|/SE = c squares to an exact quadratic in q,
    so every boundary crossing is a closed-form root; segments are tested between roots."""
    Q, d, a, K = m["Q"], m["d"], m["a"], m["K"]
    inside = lambda q, tol: (p := p_at(m, q)) is not None and p_lo - tol <= p <= p_hi + tol
    roots, quad = [], []
    for p in (p_lo, p_hi):
        c = stats.t.isf(p / 2, m["df"])
        A, B, Cq = a * a + c * c * K * K, -2 * a * d, d * d - c * c * K * K
        disc = B * B - 4 * A * Cq
        found = [] if disc < 0 else sorted({(-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)})
        quad.append({"p": p, "abs_t": c, "discriminant": disc, "roots": found,
                     "p_at_roots": [p_at(m, r) for r in found if abs(r) < 1]})
        roots += [r for r in found if -Q <= r <= Q]
    pts = sorted({-Q, Q, *roots})
    elems = []
    for i, q in enumerate(pts):
        elems.append((q, q, inside(q, 1e-9)))
        if i + 1 < len(pts):
            elems.append((q, pts[i + 1], inside((q + pts[i + 1]) / 2, 0.0)))
    ranges, cur = [], None
    for lo, hi, ok in elems:
        if ok:
            cur = [cur[0] if cur else lo, hi]
        elif cur:
            ranges.append(cur)
            cur = None
    if cur:
        ranges.append(cur)
    out = [{"q_range": r, "p_at_ends": [p_at(m, r[0]), p_at(m, r[1])], **envelope(m, r[0], r[1])}
           for r in ranges]
    res = {"p_interval": [p_lo, p_hi], "quadratics": quad,
           "degenerate_perfect_fit_limit": 1 - Q < 1e-12, "ranges": out,
           "status": "compatible" if out else "incompatible_with_reconstruction"}
    if out:
        res["union"] = {"T_min": min(r["T_min"] for r in out), "T_max": max(r["T_max"] for r in out),
                        "ci_lower_envelope": min(r["ci_lower_envelope"] for r in out),
                        "ci_upper_envelope": max(r["ci_upper_envelope"] for r in out)}
    return res


def muscle(soup, mri_reg, n, alpha):
    ab = abstract_values(soup)
    out = {"abstract": ab, "source": "article #abstract1 (original abstract)",
           "pilot_context": "NOT SCORED: the pilot paper is not a registered input of this scorer",
           "sign_convention": "percent change from baseline; EAA minus placebo > 0 means less loss with EAA"}
    if ab["arms"] is None:
        out["status_detail"] = "arm identity unresolved from abstract sentence; no difference computed"
        return out
    E, P = ab["arms"]["EAA"], ab["arms"]["placebo"]
    diff = E["pct"]["value"] - P["pct"]["value"]
    hu = E["pct"]["half_unit"] + P["pct"]["half_unit"]
    out["difference_pp_EAA_minus_placebo"] = diff
    out["difference_rounding_interval_pp"] = [diff - hu, diff + hu]
    out["sign"] = "positive" if diff - hu > 0 else ("nonpositive" if diff + hu <= 0 else "borderline_sign")
    if mri_reg.get("status") != "ok" or not mri_reg.get("denominators_match_design"):
        out["descriptive_welch"] = {"status": "not_computed",
                                    "reason": "registry MRI denominators not verified equal to design"}
    else:
        out["descriptive_welch"] = welch(diff, E["se"]["value"], n["EAA"], P["se"]["value"], n["placebo"], alpha)
        out["descriptive_welch"]["dispersion_basis"] = ("reported SE per registration; label evidence in "
                                                         "abstract.se_label_evidence")
    return out


def optional(fn):
    try:
        return {"status": "ok", **fn()}
    except Exception:
        return {"status": "failed", "error": traceback.format_exc()}


# ---------------------------------------------------------------- scoring
def score(proj, rec):
    dpath = proj / "experiments" / "batch_163" / "design.yaml"
    design = yaml.safe_load(dpath.read_text(encoding="utf-8"))
    rec["design"] = {"path": str(dpath), "sha256": sha256(dpath),
                     "content": json.loads(json.dumps(design, default=str))}
    if design.get("experiment_id") != EXP:
        raise ValueError(f"design experiment_id {design.get('experiment_id')!r} != {EXP!r}")
    n = {a: int(design["sample_sizes"][a]) for a in ARMS}
    alpha = float(design["alpha"])
    p_lo, p_hi = (float(x) for x in design["p_round_interval"])
    margins = (float(design["margin_m"]), float(design["sensitivity_margin_m"]))
    rec["sources"] = {}
    for name in ("article", "registry"):
        path = proj / design[name]
        src = {"path": design[name], "resolved": str(path.resolve()),
               "sha256_registered": design[f"{name}_sha256"], "sha256_observed": sha256(path)}
        rec["sources"][name] = src
        if src["sha256_observed"] != src["sha256_registered"]:
            raise ValueError(f"{name} digest mismatch")
    soup = BeautifulSoup((proj / design["article"]).read_bytes(), "html.parser")
    reg = json.loads((proj / design["registry"]).read_text(encoding="utf-8"))

    # ---- primary inputs (any structural failure here is a primary failure)
    t4 = table_iv(soup)
    _, pb, pp, eb, ep, pcell = t4["row"]
    art = {"placebo": (mean_sem(pb), mean_sem(pp)), "EAA": (mean_sem(eb), mean_sem(ep))}
    walk = registry_outcome(reg, WALK)
    o, an = walk["outcome_raw"], walk["analysis_0"] or {}
    v = {}
    for a in ARMS:
        mr = walk["arms"][a]["measurement_raw"]
        if not mr.get("spread"):
            raise ValueError(f"registry 6MWD SD missing for {a}")
        base, post = art[a]
        v[a] = {"n": n[a], "x": base["mean"], "sem": base["sem"], "y": number(mr["value"]),
                "y_article": post["mean"], "sem_post_article": post["sem"], "u": number(mr["spread"])}
        if v[a]["u"]["value"] <= 0 or v[a]["sem"]["value"] - v[a]["sem"]["half_unit"] <= 0:
            raise ValueError(f"nonpositive dispersion, or zero within rounding, for {a}")
    rec["inputs"] = {"table_iv": {**t4, "parsed_cells": art, "p_cell_raw": pcell},
                     "registry_6mwd": walk, "analysis_arms": v}

    # ---- interpretability checks (failures classify UNINTERPRETABLE; calculation retained)
    checks = []
    check = lambda name, ok, obs, exp: checks.append(
        {"name": name, "passed": bool(ok), "observed": obs, "expected": exp})
    hdr_n = {("EAA" if g == "EAA" else "placebo"): int(k) for g, k in
             re.findall(r"(Placebo|EAA)Group\*?\(N=(\d+)\)", key(" ".join(t4["header_rows"][0])))}
    check("table_iv_header_arm_N", hdr_n == n, hdr_n, n)
    for f in ("unitOfMeasure", "dispersionType", "paramType"):
        check(f"registry_6mwd_{f}", norm(o.get(f, "")) == WALK[f], o.get(f), WALK[f])
    den = {a: walk["arms"][a]["denominator"] for a in ARMS}
    check("registry_6mwd_denominators", den == n, den, n)
    gids = sorted(walk["arms"][a]["group_id"] for a in ARMS)
    check("registry_6mwd_analysis_groupIds", set(gids) <= set(an.get("groupIds", [])), an.get("groupIds"), gids)
    check("registry_6mwd_pValue", an.get("pValue") == WALK["pValue"], an.get("pValue"), WALK["pValue"])
    check("registry_6mwd_statisticalMethod", norm(an.get("statisticalMethod", "")) == WALK["statisticalMethod"],
          an.get("statisticalMethod"), WALK["statisticalMethod"])
    for a in ARMS:
        y, ya = v[a]["y"], v[a]["y_article"]
        check(f"final_mean_article_vs_registry_{a}",
              abs(y["value"] - ya["value"]) <= y["half_unit"] + ya["half_unit"] + 1e-12,
              {"article": ya["raw"], "registry": y["raw"]}, "agree within displayed rounding")
    gating_ok = all(c["passed"] for c in checks)
    rec["checks"] = checks

    # ---- descriptive
    m = model(v, alpha)
    se_reg = {a: v[a]["u"]["value"] / math.sqrt(n[a]) for a in ARMS}
    rec["descriptive"] = {
        "post_difference_d": m["d"],
        "post_difference_d_article_means": v["EAA"]["y_article"]["value"] - v["placebo"]["y_article"]["value"],
        "post_unadjusted_welch": welch(m["d"], se_reg["EAA"], n["EAA"], se_reg["placebo"], n["placebo"], alpha),
        "baseline_difference_h": m["h"],
        "difference_of_marginal_mean_changes": m["d"] - m["h"],
        "marginal_mean_change": {a: v[a]["y"]["value"] - v[a]["x"]["value"] for a in ARMS},
        "marginal_change_note": "equals mean paired-change difference only on identical within-arm rosters",
        "followup_sd_ratio_EAA_over_placebo": m["followup_sd"]["EAA"] / m["followup_sd"]["placebo"],
        "post_sem_diagnostic": {a: {
            "article_post_sem": v[a]["sem_post_article"]["raw"],
            "registry_sd_over_sqrt_n": se_reg[a],
            "discordant_beyond_rounding": abs(v[a]["sem_post_article"]["value"] - se_reg[a]) >
            v[a]["sem_post_article"]["half_unit"] + v[a]["u"]["half_unit"] / math.sqrt(n[a])} for a in ARMS},
    }

    # ---- primary point set, rounding guard, precision
    full = envelope(m, -m["Q"], m["Q"])
    rb = rounding_bounds(v)
    if rb["T_max_upper_bound"] < full["T_max"] or rb["T_min_lower_bound"] > full["T_min"]:
        raise ArithmeticError("rounding-protected bounds are not outward of the nominal range")
    walk_margins = {f"{mg:g}": margin_report(m, full, rb, mg) for mg in margins}
    rec["primary"] = {
        "estimand": design.get("primary"), "model_moments": m,
        "pooled_correlation_range": [-m["Q"], m["Q"]],
        "T_at_q0": m["d"], "T_at_q_minus_Q": m["d"] + m["a"] * m["Q"], "T_at_q_plus_Q": m["d"] - m["a"] * m["Q"],
        "T_min": full["T_min"], "T_max": full["T_max"], "rounding_protection": rb,
        "p_at_q": {"minus_Q": p_at(m, -m["Q"]), "zero": p_at(m, 0.0), "plus_Q": p_at(m, m["Q"])},
        "margins": walk_margins}
    rec["precision"] = {"model": design.get("interval_model"), "full_interval_envelope": full}

    # ---- optional sensitivities and MRI (isolated: a failure stays visible, primary stands)
    rec["sensitivity_nonnegative_pooled_correlation"] = optional(lambda: {
        "envelope": (e := envelope(m, 0.0, m["Q"])),
        "margins": {f"{mg:g}": margin_report(m, e, None, mg) for mg in margins}})
    rec["sensitivity_p_inversion"] = optional(lambda: p_inversion(m, p_lo, p_hi))
    rec["mri_registry"] = optional(lambda: registry_mri(reg, n))
    rec["table_iii_involved_leg"] = optional(lambda: t3_involved(soup))
    rec["muscle"] = optional(lambda: muscle(soup, rec["mri_registry"], n, alpha))

    # ---- registered decision rule (mechanical; interpretation belongs to the research lead)
    w = walk_margins[f"{margins[0]:g}"]
    sign = rec["muscle"].get("sign", "unavailable")
    if w["point_set"] == "excluded_rounding_protected" or sign == "nonpositive":
        pat = "NEGATIVE"
    elif w["point_set"] == "rounding_ambiguous":
        pat = "ROUNDING_AMBIGUOUS"
    elif sign == "positive":
        pat = "POSITIVE_THROUGHOUT" if w["whole_range_at_or_above_margin"] else "POSITIVE_COMPATIBLE"
    else:
        pat = "MRI_COMPONENT_UNRESOLVED"
    rec["registered_pattern"] = {
        "pattern": pat if gating_ok else "UNINTERPRETABLE", "conditional_table_pattern": pat,
        "failed_checks": [c["name"] for c in checks if not c["passed"]],
        "walking_point_set": w["point_set"], "walking_population_precision": w["population"],
        "mri_percentage_sign": sign}
    rec["limitations"] = [
        "Arm-level summaries only; participant pairing unknown; full covariance support is conservative for exclusion.",
        "Intervals assume independent homoscedastic normal errors, one common slope, and identical complete-case "
        "rosters across visits; attrition is not addressed by covariance analysis.",
        "p inversion is a reconstruction from rounded summaries, not recovery of actual pairs.",
        "26 m and 55 m are 26-week within-person thresholds (Naylor), not validated six-week treatment margins.",
        "MRI percentage Welch interval is descriptive and differs from the Table III adjusted-AU ANCOVA estimand.",
        "One deterministic analytic run; no seeds; no biological replication."]


def write_atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".results.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, allow_nan=False, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main():
    fstype = require_nas()
    proj_env = os.environ.get("CLAUDE_PROJECT_DIR")
    if not proj_env:
        sys.exit("CLAUDE_PROJECT_DIR unset; run through tools/dispatch.py run")
    proj = Path(proj_env).resolve()
    expected = (Path(__file__).resolve().parent / "storage/production").resolve(strict=True)
    if proj != expected or not proj.is_relative_to(Path(NAS)):
        sys.exit("Production output must resolve to this batch on the mounted NAS")
    out = proj / "experiments" / "batch_163" / "results.json"
    existing = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    if not isinstance(existing, dict):
        sys.exit(f"{out} is not a JSON object; refusing to overwrite")
    if (existing.get(EXP) or {}).get("status") == "complete":
        sys.exit(f"{out} already holds a complete {EXP} record; refusing to overwrite a reported result")
    now = lambda: dt.datetime.now(dt.timezone.utc).isoformat()
    rec = {"experiment_id": EXP, "status": "failed", "started_utc": now(),
           "environment": {"python": sys.version, "platform": platform.platform(),
                           "numpy": np.__version__, "scipy": scipy.__version__,
                           "bs4": bs4.__version__, "pyyaml": yaml.__version__,
                           "gpu": "not used", "cuda": "not used", "seeds": [],
                           "script_sha256": sha256(Path(__file__)), "command": [sys.executable, *sys.argv], "cwd": os.getcwd(),
                           "project_dir": str(proj), "nas_fstype": fstype,
                           "output": str(out), "output_on_nas": str(out.resolve()).startswith(NAS + "/")}}
    try:
        score(Path(__file__).resolve().parents[2], rec)
        rec["status"] = "complete"
    except Exception:
        rec["error"] = traceback.format_exc()
        traceback.print_exc()
    rec["finished_utc"] = now()
    existing[EXP] = rec
    write_atomic(out, existing)
    if rec["status"] != "complete":
        print(f"{EXP}: PRIMARY FAILURE; record written to {out}", file=sys.stderr)
        return 1
    p = rec["primary"]
    print(f"{EXP}: complete; T range [{p['T_min']:.3f}, {p['T_max']:.3f}] m; "
          f"protected max {p['rounding_protection']['T_max_upper_bound']:.3f} m; "
          f"pattern {rec['registered_pattern']['pattern']}; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
