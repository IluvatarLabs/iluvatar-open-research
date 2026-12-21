#!/usr/bin/env python3
"""H095A. One deterministic census as registered, batch_095/brief.md and design.yaml.
"""
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from fractions import Fraction
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from statistics import fmean, stdev

from bs4 import BeautifulSoup
from openpyxl import load_workbook
from scipy.stats import t

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
OUTPUT = BATCH / "run" / "results.json"
EXP = "exp_095_cd36"
MANIFEST_HASH = "aa54562cb9d9076fe0bda9e5dd071ec7c5bf468a14c0b26a9dbb91f6e51bd8b6"
ARMS = ("IgA Ab", "anti-CD36")
# Worksheet coordinates, native contrast units and census sizes from the registration.
ENDPOINTS = {
    "csa": ("G", "eMHC+ fibers analysis", "HI", "HIJK", 6, 45, "µm²"),
    "sirius_red": ("A", "Sirius Red analysis", "BC", "BCDE", 8, 105, "percentage points"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def on_nas(path):
    real = path.resolve(strict=True)
    mount = subprocess.check_output(["findmnt", "-rnT", str(real), "-o", "TARGET,FSTYPE"], text=True)
    require(real.is_relative_to(NAS) and mount.splitlines()[-1].split() in
            ([str(NAS), "cifs"], [str(NAS), "smb3"]), f"Live NAS required for {real}: {mount.strip()}")
    return real


def save(result):
    directory = on_nas(OUTPUT.parent)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False, encoding="utf-8") as tmp:
        try:
            json.dump({EXP: result}, tmp, indent=2, allow_nan=False, ensure_ascii=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, directory / OUTPUT.name)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def attempt(func, *args):
    try:
        return {"status": "completed", **func(*args)}
    except Exception as exc:
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}


def pinned_inputs(records):
    raw = {}
    manifest = (BATCH / "inputs.sha256").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST_HASH, "Manifest differs from 92cb62b")
    for line in manifest.decode().splitlines():
        digest, path = line.split(None, 1)
        name = Path(path).name
        record = records[name] = {"path": path, "expected_sha256": digest}
        try:
            blob = on_nas(ROOT / path).read_bytes()
            record["sha256"] = hashlib.sha256(blob).hexdigest()
            require(record["sha256"] == digest, f"Wrong digest for {path}")
            raw[name] = blob
            record["status"] = "verified"
        except Exception as exc:
            record.update(status="failed", reason=str(exc))
    return raw


def cells(raw, book, sheet, last_row=None, last_col=None):
    workbook = load_workbook(io.BytesIO(raw[book]), read_only=True, data_only=False)
    try:
        return {c.coordinate: c for row in workbook[sheet].iter_rows(max_row=last_row, max_col=last_col)
                for c in row if c.value is not None}
    finally:
        workbook.close()


def labels(table, expected):
    actual = {c: table[c].value if c in table else None for c in expected}
    for c, value in expected.items():
        require(actual[c] == value, f"{c}: expected {value!r}, read {actual[c]!r}")
    return actual


def finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def article(raw):
    return BeautifulSoup(raw["nature.html"], "html.parser")


def passage(element):
    return " ".join(" ".join(element.stripped_strings).split())


def contains(text, *fragments):
    for part in fragments:
        require(part in text, f"Missing source evidence: {part!r}")


def histology(raw):
    table = cells(raw, "fig6.xlsx", "Fig. 6f", 17, 15)
    labels(table, {"A1": "Analysis of eMHC and Sirius Red in regenerating tissue of old IgA Ab- or "
                          "anti-CD36-treated animals at 7 DPI"})
    # In the frozen release these positions surrounding both measurement blocks are empty.
    # Any unexpected identifier there suspends the unkeyed analysis for both endpoints.
    for cell in table.values():
        if 5 <= cell.row <= 13 and cell.column_letter not in "BCHINO":
            require(cell.coordinate in ("A5", "G5", "M5"), f"Qualify possible specimen key at {cell.coordinate}")
    legend = passage(article(raw).find(id="Fig6").find_parent("figure"))
    contains(legend, "of 7 d.p.i. TA from old mice treated with anti-CD36-antibody antibodies or control IgA")
    require("fig6_full.png" in raw, "Unverified Figure 6f axes (native measurement units)")
    return table, legend


def pairings(rows):
    """Anchor each pair on the first remaining row to enumerate each unlabelled pairing once."""
    if not rows:
        yield ()
        return
    for i in range(1, len(rows)):
        for rest in pairings(rows[1:i] + rows[i + 1:]):
            yield ((rows[0], rows[i]),) + rest


def arm_primary(table, name, arm_index, legend, partitions):
    marker, label, cols, denom, n, count, _ = ENDPOINTS[name]
    col = cols[arm_index]
    muscle, mouse = denom[2 * arm_index:2 * arm_index + 2]
    arm = ARMS[arm_index]
    expected = {marker+"5": label, col+"5": arm, marker+"15": "N of each column:",
                muscle+"16": "Muscles", mouse+"16": "Mice", muscle+"17": n, mouse+"17": 4}
    # H15 is empty in the CSA denominator block; H5 and the both-groups legend identify control.
    expected[muscle+"15"] = None if muscle == "H" else arm
    raw_labels = labels(table, expected)
    contains(legend, ("MYH3 + fibre size ( n = 6 TA from 4 mice for both groups)" if name == "csa"
                      else "Sirius Red staining ( n = 8 TA from 4 mice for both groups)"))
    values, formats = [], set()
    for row in range(6, 15):
        address = f"{col}{row}"
        if row >= 6 + n:
            require(address not in table, f"Additional observation at {address}")
            continue
        cell = table.get(address)
        require(cell is not None and finite(cell.value), f"Missing or nonfinite numeric TA at {address}")
        v = cell.value
        require(v > 0 if name == "csa" else 0 <= v <= 100, f"Outside registered domain at {address}")
        values.append(Fraction(str(v)))  # exact arithmetic on decimal readings for attained zero
        formats.add(cell.number_format)
    rows = tuple(range(n))
    means = []
    for singles in combinations(rows, 8 - n):  # four represented animals, at most two TA per animal
        for pairs in pairings(tuple(i for i in rows if i not in singles)):
            mice = tuple(values[i] for i in singles) + tuple((values[i]+values[j])/2 for i, j in pairs)
            means.append(mice)
    require(len(means) == count, f"Enumerated {len(means)} partitions; expected {count}")
    estimates = [sum(mice)/4 for mice in means]
    bounds = (min(estimates), max(estimates))
    ordered = sorted(values)
    analytic = ([(sum(values)+sum(s))/8 for s in (ordered[:2], ordered[-2:])]
                if n == 6 else [sum(values)/n]*2)
    require(all(abs(a-b) <= Fraction("1e-9") for a, b in zip(bounds, analytic)), "Analytic extrema disagree")
    partitions[arm] = (means, set(estimates))
    return {"source_cells": raw_labels, "range": f"{col}6:{col}{5+n}", "excel_number_formats": sorted(formats),
            "TA_count": n, "mouse_count": 4, "TA_mean": float(sum(values)/n), "partition_count": len(means),
            "mouse_mean_extrema": list(map(float, bounds)), "analytic_extrema": list(map(float, analytic)),
            "analytic_check": "passed"}


def conditional_arm(means):
    # Frozen Bonferroni arm coverage 97.5%, df = 4 - 1. No random sampling of assignments.
    scale = float(t.ppf(0.9875, df=3)) / math.sqrt(4)
    require(math.isfinite(scale), "Nonfinite t quantile")
    lower, upper = [], []
    for mice in means:
        x = list(map(float, mice))
        center, radius = fmean(x), scale * stdev(x)
        lower.append(center-radius)
        upper.append(center+radius)
    require(all(map(math.isfinite, lower+upper)), "Nonfinite conditional interval")
    return {"partition_count": len(means), "outer_limits": [min(lower), max(upper)]}


def endpoint(raw, name):
    table, legend = histology(raw)
    partitions = {}
    arms = {arm: attempt(arm_primary, table, name, i, legend, partitions) for i, arm in enumerate(ARMS)}
    primary = {"status": "uninterpretable", "arms": arms}
    if all(arm in partitions for arm in ARMS):
        control, treated = (partitions[a][1] for a in ARMS)
        lo, hi = min(treated)-max(control), max(treated)-min(control)
        primary.update(status="completed", contrast_extrema=[float(lo), float(hi)],
                       TA_mean_difference=arms[ARMS[1]]["TA_mean"]-arms[ARMS[0]]["TA_mean"],
                       strict_direction=lo > 0 if name == "csa" else hi < 0,
                       reversal_attained=lo < 0 if name == "csa" else hi > 0,
                       tie_attained=bool(treated & control))
    secondary = {arm: attempt(conditional_arm, partitions[arm][0]) if arm in partitions else
                 {"status": "unavailable", "reason": arms[arm]["reason"]} for arm in ARMS}
    envelope = {"status": "unavailable", "arms": secondary}
    if all(a["status"] == "completed" for a in secondary.values()):
        c, t_ = (secondary[a]["outer_limits"] for a in ARMS)
        envelope.update(status="completed", contrast_outer_limits=[t_[0]-c[1], t_[1]-c[0]])
    return {"status": "completed" if envelope["status"] == primary["status"] == "completed" else "partial",
            "primary": primary, "secondary": envelope, "unit": ENDPOINTS[name][-1],
            "measurement_unit": "µm²" if name == "csa" else "%", "unit_source": "Fig. 6f axes",
            "source_heading": table["A1"].value}


def secretory(raw):
    table = cells(raw, "ed12.xlsx", "Ext.Fig.12d")
    meta = labels(table, {"C4": "anti-CD36", "D4": "IgA Ab", "G4": "anti-CD36", "H4": "IgA Ab",
                          "G5": "Pool of 4 mice", "H5": "Pool of 4 mice", "A2": "Normalised to IgA Ab cells secretion"})
    title = table["A1"].value
    contains(title, "SPiDER+ cells secretion", "old mice at 7 DPI")
    legend = passage(article(raw).find(id="Fig18"))
    contains(legend, "old mice at 7 d.p.i. were cultured for 24 h", "reduced by 30%", "pool of 4 mice/group")
    names = set()
    for row in sorted({c.row for c in table.values() if c.column_letter in "BCD" and c.row >= 5}):
        protein, treated, control = (table.get(f"{col}{row}") for col in "BCD")
        if (protein and isinstance(protein.value, str) and protein.value.strip() and
                treated and finite(treated.value) and control and finite(control.value)):
            names.add(protein.value.strip())
    require(names, "No named analyte has two finite readings")
    return {"heading": title, "source_cells": meta, "unique_released_paired_analytes": len(names),
            "culture_hours": 24, "pools_per_arm": 1, "mice_per_pool": 4,
            "selection": "Article describes selection by 30% reduction; count covers the released profile.",
            "inference": "One normalized pool per arm precludes between-animal intervals or linkage to histology."}


def scope_sources(raw):
    def panel_scope():
        doc = article(raw)
        fig6 = passage(doc.find(id="Fig6").find_parent("figure"))
        contains(fig6, "d , SA-β-gal + cells in the injured TA area", "e , The overlap between SASP-upregulated genes")
        ed12 = passage(doc.find(id="Fig18"))
        contains(ed12, "e ) Cytokine array analysis of whole muscle secretome", "pool of 3 mice for anti-CD36",
                 "pool of 2 mice for the rest of the groups")
        return {"6d": "SA-β-gal staining", "6e": "List overlap",
                "12e": "Whole-muscle secretome; three mice in the anti-CD36 pool and two in the IgA pool."}

    def methods():
        text = passage(article(raw))
        contains(text, "4 days (starting at 3 d.p.i.)", "20 µg in old mice", "equal dose of IgA",
                 "Experiments were not randomized", "Mice were randomly allocated", "28-month-old mice and older")
        return {"geriatric_age_months_min": 28, "dose": "20 µg anti-CD36 i.p.; equal-dose control IgA",
                "schedule": "4 days starting at 3 DPI", "allocation": "Animal methods say random; statistics say not randomized."}

    def reporting():
        text = subprocess.run(["pdftotext", "-layout", "-", "-"], input=raw["reporting.pdf"],
                              capture_output=True, check=True).stdout.decode()
        contains(" ".join(text.split()), "Mice were randomly allocated", "Investigators were not blinded",
                 "Preliminary experiments were performed to determine the sample size")
        return {"allocation": "Random allocation reported", "assessment": "Unblinded",
                "sizing": "Based on prior experiments"}

    def sheet_scope(book, sheet, address, *phrases):
        title = cells(raw, book, sheet, int(address[1:]), 1)[address].value
        contains(title, *phrases)
        return {"sheet": sheet, "cell": address, "text": title}

    return {"figure_legends": attempt(panel_scope), "article_methods": attempt(methods), "reporting_summary": attempt(reporting),
            "worksheet_schedule": attempt(sheet_scope, "fig6.xlsx", "Fig. 6f", "A3", "for 7 days"),
            "force": attempt(sheet_scope, "fig6.xlsx", "Fig. 6g", "A1", "EDL", "old mice at 10 DPI"),
            "whole_muscle": attempt(sheet_scope, "ed12.xlsx", "Ext.Fig.12e", "A1", "whole muscle", "young mice at 7 DPI")}


def decision(endpoints):
    signs = [record.get("primary", {}).get("strict_direction") for record in endpoints.values()]
    if False in signs:
        return "REFUTED"
    return "HOLDS" if signs == [True, True] else "UNINTERPRETABLE"


def main():
    on_nas(OUTPUT.parent)
    result = {"status": "incomplete", "hypothesis": "H095A", "registration": "92cb62b",
              "inputs": {}, "endpoints": {}, "runs": 1, "seeds": [], "output": str(OUTPUT),
              "environment": {"python": sys.version, "platform": platform.platform(), "command": [sys.executable, *sys.argv],
                              "packages": {p: version(p) for p in ("openpyxl", "scipy", "beautifulsoup4")},
                              "gpu": "unused (CPU census)", "cuda": "unused"},
              "contrast": "anti-CD36 minus IgA, equal weight per contributing mouse",
              "sampling_model": "Per endpoint: outer envelope from 97.5% two-sided arm t intervals (df 3, q=.9875). "
              "At least nominal 95% under independent normal equal-precision mouse means within arms. Four mice "
              "cannot establish these assumptions; one versus two TA may change precision. No joint endpoint coverage.",
              "linkage_scope": "The registered releases identify treatment arms and aggregate counts only. Each "
              "partition assumes four represented mice and one TA per side. Mouse/limb assignments, common rosters, "
              "individual co-response and pool-to-histology links are unidentified. G3I only; G1, G2 and human "
              "specificity are unassessed."}
    try:
        raw = pinned_inputs(result["inputs"])
        for name in ENDPOINTS:
            result["endpoints"][name] = attempt(endpoint, raw, name)
            result["finite_conjunction"] = decision(result["endpoints"])
            save(result)
        result["secretory"] = attempt(secretory, raw)
        result["source_scope"] = scope_sources(raw)
        scope = result["source_scope"]
        if scope["article_methods"]["status"] == scope["worksheet_schedule"]["status"] == "completed":
            scope["worksheet_schedule"]["reconciliation"] = "Day-7 harvest; actual dosing dates unresolved."
        if scope["article_methods"]["status"] == scope["reporting_summary"]["status"] == "completed":
            scope["reporting_summary"]["reconciliation"] = "Actual treatment randomization unresolved."
        parts = [result["secretory"], *scope.values()]
        for ep in result["endpoints"].values():
            parts.extend([ep.get("primary", ep), ep.get("secondary", ep)])
        result["status"] = "completed" if all(x["status"] == "completed" for x in parts) else "partial"
    except Exception as exc:
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    result["finite_conjunction"] = decision(result["endpoints"])
    save(result)
    print(json.dumps({"experiment": EXP, "status": result["status"], "output": str(OUTPUT)}))
    return {"completed": 0, "partial": 2, "failed": 1}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
