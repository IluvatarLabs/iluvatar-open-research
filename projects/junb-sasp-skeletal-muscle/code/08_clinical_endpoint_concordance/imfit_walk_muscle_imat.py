#!/usr/bin/env python3
"""exp_162_imfit (H162A): does adding caloric restriction to resistance training (I'M FIT, Nicklas et al. 2015,
PMC4409692, NCT01049698) give >= g s faster 400-m walking with no more than c cm3 adjusted thigh-muscle disadvantage?

Contract: experiments/batch_162/brief.md and design.yaml. Thresholds, anchors, the
torque planning magnitude, the admissible change-N ranges and both SHA-256 digests are read from design.yaml. Row
labels, the DOI and arm/column headers are identity checks of the frozen article; no scored value is hard-coded.
Every number is parsed from the pinned original NCBI HTML (#tbl2 unadjusted means +/- SD, #tbl3 adjusted ANCOVA
contrasts with 95% CIs). Sign convention throughout: RT minus RT+CR, as published.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one CPU, as registered
    os.environ.setdefault(_var, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from decimal import Decimal  # noqa: E402
from itertools import product  # noqa: E402
from pathlib import Path  # noqa: E402

import bs4  # noqa: E402
import scipy  # noqa: E402
import yaml  # noqa: E402
from bs4 import BeautifulSoup  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

EXP = "exp_162_imfit"
NAS = Path("<DATA_ROOT>")
BATCH = Path(__file__).resolve().parent
DESIGN = BATCH / "design.yaml"
INPUTS = BATCH / "storage/inputs"
OUTPUT = BATCH / "storage/production/experiments/batch_162/results.json"
DOI = "10.3945/ajcn.114.105270"
# Registered components: (Table 2 label, Table 3 label, unit). Labels are the article's text with <sup> spaced out.
ROWS = {
    "M": ("Thigh muscle volume, cm 3", "Thigh muscle volume, cm 3", "cm3"),
    "I": ("IMAT, cm 3", "Thigh IMAT, cm 3", "cm3"),
    "T": ("Thigh fat volume, cm 3", "Thigh fat volume, cm 3", "cm3"),
    "K": ("Knee extensor strength, Nm", "Knee extensor strength, Nm", "Nm"),
    "W": ("400-m walk time, s", "400-m walk time, s", "s"),
}
RAW = ("M", "I", "K", "W")  # brief ROBUSTNESS: Welch change contrasts for these four
NUM = r"[−-]?\d+(?:\.\d+)?"
PAIR = re.compile(rf"^({NUM}) ± ({NUM})\s*[*†]?$")  # Table 2 "mean ± SD" with optional within-group marker
DIFF = re.compile(rf"^({NUM}) \(({NUM}), ({NUM})\)$")  # Table 3 "estimate (lower, upper)"
NRANGE = re.compile(r"n = (\d+)–(\d+)")
METHODS = [
    "Source estimates: Table 3 RT - RT+CR adjusted differences (ANCOVA on post values, adjusted for age, sex and "
    "baseline) and their published two-sided 95% CIs; each limit expanded outward by half its last displayed unit.",
    "Primary (g, c): the benchmark is excluded when lower(M) > c OR upper(W) < g. Under conventional equal-tailed "
    "intervals each one-sided bound has >= 97.5% coverage, so the pair has >= 95% by the union bound regardless of "
    "endpoint covariance. Equality is compatible; a non-excluded rectangle leaves compatibility unresolved.",
    "D = M - I with directional lower bound lower(M) - upper(I); conditional ratio lower(M)/upper(I) only when I > 0, "
    "upper(I) > 0 and lower(M) > 0; upper(I)/lower(T) only when lower(T) > 0 and upper(I) >= 0. Separate marginal "
    "models need not be additive.",
    "R = 100[I/sI - M/sM], sI and sM = arithmetic means of the two arms' Table 2 baseline means (fixed descriptive "
    "scales). Outer limits pair opposing expanded endpoints: each >= 95% one-sided, jointly >= 90%.",
    "K is compared with the trial's 10 Nm planning difference using the nominal printed 95% CI only; not an "
    "equivalence margin.",
    "Robustness: Table 2 change contrasts (RT change - RT+CR change) with 95% Welch-Satterthwaite intervals at the "
    "printed SDs for every admissible (n_RT, n_RTCR) pair; outer envelope uses means rounded outward, SDs at their "
    "maximum rounding-compatible value and t with min(n1-1, n2-1) df. The authors used 1-factor ANOVA; this is an "
    "independent reconstruction of the same people, not replication.",
    "Feasibility: for registered Table 3 rows, the rounding ranges of (RT - RT+CR LS means), the printed estimate and "
    "the interval midpoint must intersect, and the estimate must lie inside its printed interval.",
]


class CheckFailed(Exception):
    pass


def check(log, name, ok, detail=None):
    log.append({"check": name, "passed": bool(ok), **({"detail": detail} if detail is not None else {})})
    if not ok:
        raise CheckFailed(f"{name}: {detail}")


def on_nas(path):
    real = Path(path).resolve(strict=True)
    if not (os.path.ismount(NAS) and real.is_relative_to(NAS)):
        raise SystemExit(f"REFUSED: {real} is not beneath the mounted NAS {NAS}")
    return real


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def num(text):
    d = Decimal(text.replace("−", "-"))
    if not d.is_finite():
        raise CheckFailed(f"non-finite number {text!r}")
    return d


def half(d):
    """Half of the last displayed unit of a decimal printed as d (rounding to nearest)."""
    return Decimal(1).scaleb(d.as_tuple().exponent) / 2


def clean(el):
    return " ".join(el.get_text(" ", strip=True).split())


def read_table(soup, tid, log):
    found = soup.find_all(id=tid)
    check(log, f"{tid} present once", len(found) == 1, len(found))
    sec = found[0]
    tbl = sec.find("table")
    head = [[clean(c) for c in tr.find_all(["td", "th"])] for tr in tbl.find("thead").find_all("tr")]
    body = [[clean(c) for c in tr.find_all(["td", "th"])] for tbody in tbl.find_all("tbody")
            for tr in tbody.find_all("tr")]
    labels = [r[0] for r in body]
    check(log, f"{tid} row labels unique", len(set(labels)) == len(labels), labels)
    return {"caption": clean(sec.find(class_="caption")), "head": head, "body": body,
            "footnotes": [clean(f) for f in sec.find_all(class_="fn")]}


def feasibility(rt, cr, est, lo, hi):
    """Do the rounding ranges of the LS-mean difference, the estimate and the CI midpoint share a value?"""
    ranges = {"arm_difference": ((rt - half(rt)) - (cr + half(cr)), (rt + half(rt)) - (cr - half(cr))),
              "estimate": (est - half(est), est + half(est)),
              "midpoint": ((lo - half(lo) + hi - half(hi)) / 2, (lo + half(lo) + hi + half(hi)) / 2)}
    common = (max(r[0] for r in ranges.values()), min(r[1] for r in ranges.values()))
    return {**{k: [float(a), float(b)] for k, (a, b) in ranges.items()},
            "common": [float(common[0]), float(common[1])] if common[0] <= common[1] else None,
            "estimate_inside_interval": lo <= est <= hi, "ok": common[0] <= common[1] and lo <= est <= hi and lo < hi}


def welch(d_lo, d_hi, s1, n1, s2, n2, df=None):
    v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
    if df is None:
        df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))  # Welch-Satterthwaite
    q = float(student_t.ppf(0.975, df))
    se = (v1 + v2) ** 0.5
    return {"n_rt": n1, "n_rtcr": n2, "df": df, "lower": d_lo - q * se, "upper": d_hi + q * se}


def envelope(rows):
    return {"lower": min(r["lower"] for r in rows), "upper": max(r["upper"] for r in rows)}


def score(design, log):
    art_path, reg_path = INPUTS / f"{design['source']['article']}.original", INPUTS / f"{design['source']['registry']}.json"
    sources = []
    for path, key in ((art_path, "article_sha256"), (reg_path, "registry_sha256")):
        digest = sha256(on_nas(path))
        sources.append({"path": str(path), "resolved": str(path.resolve()), "sha256": digest})
        check(log, f"{path.name} SHA-256 matches design.yaml", digest == design[key], digest)

    registry = json.loads(reg_path.read_text(encoding="utf-8"))["protocolSection"]
    check(log, "registry NCT identity", registry["identificationModule"]["nctId"] == design["source"]["registry"],
          registry["identificationModule"]["nctId"])
    check(log, "registry actual enrollment 126", registry["designModule"]["enrollmentInfo"] == {"count": 126,
          "type": "ACTUAL"}, registry["designModule"]["enrollmentInfo"])
    check(log, "registry has two arms", len(registry["armsInterventionsModule"]["armGroups"]) == 2,
          [a["label"] for a in registry["armsInterventionsModule"]["armGroups"]])

    soup = BeautifulSoup(art_path.read_text(encoding="utf-8"), "html.parser")
    text = " ".join(soup.get_text(" ").split())
    meta = {m["name"]: m.get("content") for m in soup.find_all("meta") if m.get("name", "").startswith("citation_")}
    check(log, "article DOI", meta.get("citation_doi") == DOI, meta.get("citation_doi"))
    check(log, "article names PMC id and registry",
          design["source"]["article"] in text and design["source"]["registry"] in text, None)
    check(log, "article describes a 5-mo intervention", "5-mo" in text, None)
    tail_stated = bool(re.search(r"two-sided|two-tailed|one-sided|one-tailed", text))
    software = sorted(set(re.findall(r"SPSS software \(version \d+", text)))

    t2, t3 = read_table(soup, "tbl2", log), read_table(soup, "tbl3", log)
    check(log, "tbl2 arm header", t2["head"][0] == ["", "RT", "RT+CR", ""], t2["head"][0])
    h2 = t2["head"][1]
    check(log, "tbl2 column header", len(h2) == 6 and h2[1].startswith("Baseline") and h2[3].startswith("Baseline")
          and h2[2].startswith("Changes relative to baseline") and h2[4].startswith("Changes relative to baseline"), h2)
    n_hdr = {arm: [int(x) for x in NRANGE.search(h2[col]).groups()] for arm, col in (("RT", 2), ("RT_CR", 4))}
    for arm, (a, b) in n_hdr.items():
        check(log, f"tbl2 {arm} change n range matches design", list(range(a, b + 1)) == design["raw_change_n"][arm],
              h2[2 if arm == "RT" else 4])
    check(log, "tbl2 means ± SD caption/footnote", "Unadjusted" in t2["caption"] and
          any("All values are means ± SDs" in f for f in t2["footnotes"]), t2["caption"])
    check(log, "tbl3 header and arm order", t3["head"] == [["Postintervention values", "RT", "RT+CR",
          "RT – RT+CR differences", "P"]], t3["head"])
    n3 = NRANGE.search(t3["footnotes"][0]) if t3["footnotes"] else None
    check(log, "tbl3 footnote n range and ANCOVA", n3 is not None and "ANCOVA" in t3["footnotes"][0]
          and "adjusted for age, sex, and the baseline value" in t3["footnotes"][0], t3["footnotes"][:1])
    check(log, "tbl3 caption: postintervention 95% CIs", "postintervention" in t3["caption"]
          and "(95% CIs)" in t3["caption"], t3["caption"])
    for name, tbl, width in (("tbl2", t2, 6), ("tbl3", t3, 5)):
        check(log, f"{name} every row has {width} cells", all(len(r) == width for r in tbl["body"]),
              [r[0] for r in tbl["body"] if len(r) != width])

    by2, by3 = {r[0]: r for r in t2["body"]}, {r[0]: r for r in t3["body"]}
    comp, raw = {}, {}
    for key, (lab2, lab3, unit) in ROWS.items():
        check(log, f"{key} row present in both tables", lab2 in by2 and lab3 in by3, [lab2, lab3])
        r3 = by3[lab3]
        m = DIFF.match(r3[3])
        check(log, f"{key} tbl3 cell parses", m is not None and r3[1] and r3[2], r3)
        est, lo, hi = (num(x) for x in m.groups())
        rt, cr = num(r3[1]), num(r3[2])
        feas = feasibility(rt, cr, est, lo, hi)
        check(log, f"{key} tbl3 rounding feasibility", feas["ok"], feas)
        comp[key] = {"unit": unit, "label_tbl3": lab3, "cells": r3, "ls_mean_rt": float(rt), "ls_mean_rtcr": float(cr),
                     "estimate": float(est), "nominal_95ci": [float(lo), float(hi)],
                     "half_unit": {"estimate": float(half(est)), "lower": float(half(lo)), "upper": float(half(hi))},
                     "expanded_95ci": [float(lo - half(lo)), float(hi + half(hi))], "feasibility": feas,
                     "_lo": lo - half(lo), "_hi": hi + half(hi), "_est": est}
        r2 = by2[lab2]
        cells = [PAIR.match(c) for c in r2[1:5]]
        check(log, f"{key} tbl2 mean ± SD cells parse", all(cells), r2)
        (b_rt, _), (c_rt, s_rt), (b_cr, _), (c_cr, s_cr) = [(num(c[1]), num(c[2])) for c in cells]
        check(log, f"{key} tbl2 SDs positive", s_rt > 0 and s_cr > 0, [str(s_rt), str(s_cr)])
        raw[key] = {"label_tbl2": lab2, "cells": r2, "baseline_mean_rt": float(b_rt), "baseline_mean_rtcr": float(b_cr),
                    "change_rt": [float(c_rt), float(s_rt)], "change_rtcr": [float(c_cr), float(s_cr)],
                    "_b": (b_rt + b_cr) / 2, "_c": (c_rt, s_rt, c_cr, s_cr)}

    # Non-gating: every other Table 3 row, so a known source error (grip quality) is logged, not generalized.
    other = []
    for r in t3["body"]:
        m = DIFF.match(r[3])
        if r[0] in {v[1] for v in ROWS.values()}:
            continue
        try:
            other.append({"label": r[0], **feasibility(num(r[1]), num(r[2]), *(num(x) for x in m.groups()))})
        except (AttributeError, ArithmeticError, CheckFailed) as err:
            other.append({"label": r[0], "unparsed": repr(err)})
    return sources, {"tail_construction_stated": tail_stated, "software": software}, t2, t3, comp, raw, other


def analyse(design, comp, raw):
    g, c = Decimal(str(design["primary"]["walking_gain_s"])), Decimal(str(design["primary"]["tolerated_muscle_disadvantage_cm3"]))
    M, I, T, K, W = (comp[k] for k in "MITKW")
    sM, sI = raw["M"]["_b"], raw["I"]["_b"]
    excluded_by = [n for n, hit in (("muscle: lower(M) > c", M["_lo"] > c), ("walk: upper(W) < g", W["_hi"] < g)) if hit]
    primary = {"g_s": float(g), "c_cm3": float(c), "lower_M_cm3": float(M["_lo"]), "upper_W_s": float(W["_hi"]),
               "excluded": bool(excluded_by), "excluded_by": excluded_by,
               "registered_pattern": "NEGATIVE" if excluded_by else "POSITIVE_COMPATIBLE",
               "H162A": "rejected" if excluded_by else "compatible (not established)"}
    frontier = {"rule": "excluded iff c < lower(M) or g > upper(W); compatible iff c >= lower(M) and g <= upper(W)",
                "min_compatible_c_cm3": float(M["_lo"]), "min_compatible_c_pct_of_baseline_muscle":
                float(100 * M["_lo"] / sM), "max_compatible_g_s": float(W["_hi"]),
                "walk_alone_excludes_g_above_s": float(W["_hi"]),
                "anchors": [{"g_s": a, "walk_alone_excludes": W["_hi"] < Decimal(str(a)),
                             "excluded_at_registered_c": M["_lo"] > c or W["_hi"] < Decimal(str(a))}
                            for a in design["walk_anchor_s"]]}
    pos_i = I["_est"] > 0 and I["_hi"] > 0 and M["_lo"] > 0
    tissue = {
        "D_M_minus_I_cm3": float(M["_est"] - I["_est"]), "D_lower_cm3": float(M["_lo"] - I["_hi"]),
        "I_expanded_interval_crosses_zero": I["_lo"] <= 0 <= I["_hi"],
        "conditional_lower_ratio_M_over_upper_I": float(M["_lo"] / I["_hi"]) if pos_i else "inapplicable",
        "upper_I_over_lower_T": float(I["_hi"] / T["_lo"]) if T["_lo"] > 0 and I["_hi"] >= 0 else "inapplicable",
        "scale_baseline_muscle_cm3": float(sM), "scale_baseline_IMAT_cm3": float(sI),
        "R_pct_points": float(100 * (I["_est"] / sI - M["_est"] / sM)),
        "R_lower_pct_points": float(100 * (I["_lo"] / sI - M["_hi"] / sM)),
        "R_upper_pct_points": float(100 * (I["_hi"] / sI - M["_lo"] / sM)),
    }
    plan = design["torque_planning_magnitude_nm"]
    torque = {"planning_magnitude_nm": plan, "estimate_nm": K["estimate"], "nominal_95ci": K["nominal_95ci"],
              "nominal_lower_above_minus_planning": K["nominal_95ci"][0] > -plan,
              "nominal_upper_below_planning": K["nominal_95ci"][1] < plan}
    fixed_scale = {k: {"scale": float(raw[k]["_b"]), "estimate_pct": float(100 * comp[k]["_est"] / raw[k]["_b"]),
                       "expanded_95ci_pct": [float(100 * comp[k]["_lo"] / raw[k]["_b"]),
                                             float(100 * comp[k]["_hi"] / raw[k]["_b"])]} for k in ("M", "I")}
    pairs = list(product(design["raw_change_n"]["RT"], design["raw_change_n"]["RT_CR"]))
    rawc = {}
    for k in RAW:
        c_rt, s_rt, c_cr, s_cr = raw[k]["_c"]
        d = float(c_rt - c_cr)
        d_lo, d_hi = float((c_rt - half(c_rt)) - (c_cr + half(c_cr))), float((c_rt + half(c_rt)) - (c_cr - half(c_cr)))
        s1, s2 = float(s_rt + half(s_rt)), float(s_cr + half(s_cr))
        printed = [welch(d, d, float(s_rt), n1, float(s_cr), n2) for n1, n2 in pairs]
        outer = [welch(d_lo, d_hi, s1, n1, s2, n2, df=min(n1, n2) - 1) for n1, n2 in pairs]
        rawc[k] = {"change_difference": d, "rounded_outward_difference": [d_lo, d_hi], "max_sds": [s1, s2],
                   "welch_by_n": printed, "welch_envelope": envelope(printed),
                   "outer_by_n": outer, "outer_envelope": envelope(outer)}
    oM, oI, oW, oK = (rawc[k]["outer_envelope"] for k in "MIWK")
    robustness = {
        "fixed_scale": fixed_scale, "raw_change_contrasts": rawc,
        "raw_directions": {k: ("positive" if rawc[k]["change_difference"] > 0 else "negative"
                               if rawc[k]["change_difference"] < 0 else "zero") for k in ("M", "I")},
        "outer_primary": {"lower_M_cm3": oM["lower"], "upper_W_s": oW["upper"],
                          "excluded_by": [n for n, hit in (("muscle", oM["lower"] > float(c)),
                                                           ("walk", oW["upper"] < float(g))) if hit]},
        "outer_D_lower_cm3": oM["lower"] - oI["upper"],
        "outer_torque": {"envelope": oK, "lower_above_minus_planning": oK["lower"] > -plan,
                         "upper_below_planning": oK["upper"] < plan},
    }
    return primary, frontier, tissue, torque, robustness


def publish(exp):
    data = json.dumps({EXP: exp}, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=OUTPUT.parent, prefix=".results.json.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
        os.replace(tmp, OUTPUT)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def main():
    if not os.path.ismount(NAS):
        raise SystemExit(f"REFUSED: {NAS} is not mounted")
    on_nas(BATCH / "storage")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    on_nas(OUTPUT.parent)
    log = []
    exp = {"status": "incomplete", "experiment": EXP, "hypothesis": "H162A", "contrast": "RT minus RT+CR",
           "output": str(OUTPUT), "methods": METHODS, "provenance": {
               "started_utc": datetime.now(timezone.utc).isoformat(), "command": shlex.join(sys.orig_argv),
               "design_yaml_sha256": sha256(DESIGN), "script_sha256": sha256(Path(__file__)),
               "versions": {"python": platform.python_version(), "beautifulsoup4": bs4.__version__,
                            "scipy": scipy.__version__, "pyyaml": yaml.__version__},
               "host": platform.node(), "provider": "local", "cpu_affinity": len(os.sched_getaffinity(0)),
               "runs": 1, "seeds": []}}
    try:
        design = yaml.safe_load(DESIGN.read_text(encoding="utf-8"))
        check(log, "design identity", design["experiment"] == EXP and design["contrast"] == "RT minus RT+CR",
              design.get("experiment"))
        sources, interval_note, t2, t3, comp, raw, other = score(design, log)
        primary, frontier, tissue, torque, robustness = analyse(design, comp, raw)
        exp.update(
            status="completed", sources=sources, checks=log,
            interval_coverage=("conditional: published intervals assumed conventional equal-tailed t-based ANCOVA "
                               "intervals" + ("" if interval_note["tail_construction_stated"] else
                                              "; the article does not state the tail construction")),
            interval_source_note=interval_note,
            components={k: {x: y for x, y in v.items() if not x.startswith("_")} for k, v in comp.items()},
            table2_registered={k: {x: y for x, y in v.items() if not x.startswith("_")} for k, v in raw.items()},
            native_tables={"tbl2": t2, "tbl3": t3}, tbl3_other_rows_feasibility_nongating=other,
            primary=primary, frontier=frontier, tissue_specificity=tissue, torque=torque, robustness=robustness)
    except Exception as err:  # every failure is reported, never converted into numbers
        exp.update(status="failed", checks=log, primary={"registered_pattern": "UNINTERPRETABLE"},
                   failure={"error": f"{type(err).__name__}: {err}", "traceback": traceback.format_exc()})
    exp["provenance"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    publish(exp)
    print(json.dumps({"experiment": EXP, "status": exp["status"], "output": str(OUTPUT)}))
    return 0 if exp["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
