r"""As in batch 147 the ledger directory selects the mode and the matching results.json.
Dependencies: Linux CIFS, Git, Python >=3.11, PyYAML, openpyxl and SciPy >=1.11.
One deterministic run: no seeds, resampling or randomization inference.
"""
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction
from importlib.metadata import version
from itertools import combinations, product
from pathlib import Path
from statistics import fmean, stdev
from tempfile import NamedTemporaryFile

ROOT = Path(os.environ.get("MARVIN_PROJECT_DIR") or Path.cwd()).resolve()
BATCH = "experiments/batch_148"
PIN = "96b877253c6a9428f34c5ff3c85402a3e293260d"
EXP = "exp_148_dq_repair"
NAS = Path("<DATA_ROOT>")
HISTOLOGY = "41586_2022_5535_MOESM10_ESM.xlsx"
FORCE = "41586_2022_5535_MOESM4_ESM.xlsx"
ARTICLE = "PMC9812788.xml"
ARMS = ("vehicle", "treated")
# Worksheet labels from the registered source qualification (brief.md, sources.md).
TITLE_2I = ("Analysis of SA-b-gal, Sirius Red and eMHC in regenerating muscle of vehicle- and "
            "D+Q-treated geriatric mice at 7 DPI.")
TITLE_2C = ("Force-frequency measurements in EDL muscles from vehicle- and D+Q-treated young and "
            "geriatric mice at 10 DPI")
ENDPOINT_LABELS = {
    # name: (block heading cell, heading, table-analyzed cell, label, denominator columns, unit)
    "csa": ("M3", "CSA of eMHC+ fibers analysis", "N16", "MEAN data eMHC", "NOPQ", "µm²"),
    "sirius_red": ("G3", "Sirius Red analysis", "H16", "Sirius Red", "HIJK", "percentage points"),
}
FORCE_LABELS = {"A1": TITLE_2C, "A5": "Frequency (Hz)", "Q5": "Vehicle (Geriatric)", "V5": "Q+D (Geriatric)",
                "F19": "Vehicle (Geriatric)", "H19": "D+Q (Geriatric)", "F20": "Muscles", "G20": "Mice",
                "H20": "Muscles", "I20": "Mice"}
LEGEND = ("Sirius Red quantification in TA cryosections from old WT mice ( n = 5 mice/group)",
          "Treatments were administered from 3 to 7 d.p.i. in b , g , and i",
          "old ( n = 5 EDL from 3 mice (vehicle) and n = 7 EDL from 5 mice (D+Q group)) mice at 10 d.p.i.",
          "specific force (mN mm −2 )")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def destination():
    dev = NAS.stat().st_dev  # Trigger autofs, then require its actual backing CIFS mount.
    mounts = (s.split() for s in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == f"{os.major(dev)}:{os.minor(dev)}" and m[4] == str(NAS)
                and m[m.index("-") + 1] == "cifs" for m in mounts), f"{NAS} requires a mounted CIFS share")
    storage = (ROOT / "data/runs/iteration_148").resolve(strict=True)
    ledger = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve(strict=True)
    require(storage.is_relative_to(NAS) and storage.stat().st_dev == dev and ledger.parent == storage
            and ledger.name in {"production", "smoke"}, "Expected the iteration_148 production or smoke ledger")
    out = ledger / BATCH
    require(out.resolve(strict=True) == out and out.stat().st_dev == dev, f"Invalid output directory {out}")
    return out, ledger.name


def save(out, record):
    with NamedTemporaryFile("w", dir=out, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            json.dump({EXP: record}, stream, indent=2, allow_nan=False, ensure_ascii=False)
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


def verify_inputs(out, mode, rec):
    """Hash every registered source. Components later demand only the files they read."""
    paths = {}
    for line in registered("inputs.sha256").splitlines():
        digest, rel = line.split()
        entry = rec["inputs"][rel] = {"expected_sha256": digest}
        if mode == "smoke" and Path(rel).name == FORCE:
            entry.update(status="withheld", error=f"Smoke intentionally withholds {FORCE}")
            continue
        try:
            path = (ROOT / rel).resolve(strict=True)
            require(path.is_relative_to(NAS) and path.stat().st_dev == out.stat().st_dev,
                    f"Input outside mounted NAS: {rel}")
            with path.open("rb") as stream:
                entry["observed_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            require(entry["observed_sha256"] == digest, f"SHA-256 mismatch for {rel}")
            entry["status"] = "verified"
            paths[Path(rel).name] = path
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")

    def get(name):
        if name not in paths:
            entry = next(v for k, v in rec["inputs"].items() if Path(k).name == name)
            raise FileNotFoundError(entry.get("error", f"{name} not verified"))
        return paths[name]
    return get


def cells(path, sheet):
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=False)  # formulas stay strings and fail below
    try:
        return {c.coordinate: c for row in wb[sheet].iter_rows() for c in row if c.value is not None}
    finally:
        wb.close()


def labels(table, expected):
    for address, value in expected.items():
        actual = table[address].value if address in table else None
        require(actual == value, f"{address}: expected {value!r}, read {actual!r}")
    return expected


def column(table, ref, domain):
    """Read one registered range as exact source readings; ordinary numeric formats only."""
    from openpyxl.utils import get_column_letter, range_boundaries

    c0, r0, c1, r1 = range_boundaries(ref)
    span = [f"{get_column_letter(c)}{r}" for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    if c0 == c1:  # a vertical block must end before its next row (row 9 in Ext.Fig.2i)
        require(f"{get_column_letter(c0)}{r1 + 1}" not in table, f"Additional value at row {r1 + 1}")
    readings = {}
    for address in span:
        c = table.get(address)
        require(c is not None and type(c.value) in (int, float) and math.isfinite(c.value),
                f"Missing or nonfinite number at {address}")
        require(c.number_format == "General" or c.number_format.strip("0.") == "",
                f"Unexpected number format {c.number_format!r} at {c.coordinate}")
        require(domain(c.value), f"Outside registered domain at {c.coordinate}")
        readings[c.coordinate] = c.value
    return readings


def exact(readings):
    return [Fraction(str(v)) for v in readings.values()]  # exact decimals for inclusive margins


def describe(readings):
    x = list(readings.values())
    return {"values": readings, "n": len(x), "mean": fmean(x), "sd": stdev(x), "min": min(x), "max": max(x),
            "zero_variance": len(set(exact(readings))) == 1}


def welch(treated, vehicle, confidence):
    from scipy.stats import ttest_ind

    if len(set(treated)) == 1 and len(set(vehicle)) == 1:
        return None  # degenerate: both arms have zero variance, so the Welch SE is zero
    r = ttest_ind(treated, vehicle, equal_var=False)
    ci = r.confidence_interval(confidence)
    out = {"t": float(r.statistic), "df": float(r.df), "p_two_sided": float(r.pvalue), "confidence": confidence,
           "low": float(ci.low), "high": float(ci.high), "half_width": float(ci.high - ci.low) / 2}
    require(all(map(math.isfinite, out.values())), "Nonfinite Welch result")
    return out


def histology_arm(table, name, arm, design):
    marker, heading, analysed, label, denom, _ = ENDPOINT_LABELS[name]
    h, n = design["histology"], design["histology"]["n_per_arm"]
    i = ARMS.index(arm)
    head = chr(ord(marker[0]) + 1 + i) + "3"
    muscle, mouse = denom[2 * i:2 * i + 2]
    source = labels(table, {"A1": TITLE_2I, marker: heading, head: ("Vehicle", "D+Q")[i], analysed: label,
                            denom[0] + "10": "Vehicle", denom[2] + "10": "D+Q", muscle + "11": "Muscle",
                            mouse + "11": "Mice", muscle + "12": n, mouse + "12": n})
    domain = (lambda v: v > 0) if name == "csa" else (lambda v: 0 <= v <= 100)
    readings = column(table, h[name][arm], domain)
    require(len(readings) == n, f"Expected {n} readings")
    return dict(describe(readings), status="read", source_cells=source, range=h[name][arm])


def margin_rule(name, design):
    if name == "csa":
        m = design["histology"]["csa"]["meaningful_difference_um2"]
        return m, (lambda d: d >= m), (lambda d: d < 0)
    m = design["histology"]["sirius_red"]["meaningful_difference_pp"]
    return m, (lambda d: d <= m), (lambda d: d > 0)


def contrast(name, arms, design, confidence):
    v, t = arms["vehicle"], arms["treated"]
    margin, meets, opposite = margin_rule(name, design)
    result = {"unit": ENDPOINT_LABELS[name][-1], "margin": margin}
    if name == "sirius_red":
        # Published Extended Data Fig. 2i bars lie between 10 and 40 percent; no scale repair.
        ok = all(10 <= a["mean"] <= 40 for a in (v, t))
        result["scale_check_10_40_percent"] = ok
        if not ok:
            return dict(result, status="uninterpretable", reason="Arm mean outside the published 10–40 percent axis")
    xv, xt = exact(v["values"]), exact(t["values"])
    d = sum(xt) / len(xt) - sum(xv) / len(xv)  # exact, so inclusive margins hold at equality
    finite = "met" if meets(d) else ("opposite_direction" if opposite(d) else
                                     "zero_difference" if d == 0 else "insufficient_magnitude")
    fv, ft = list(v["values"].values()), list(t["values"].values())
    loo = {}  # delete one mouse from either arm
    for k, cell in enumerate(v["values"]):
        loo[cell] = fmean(ft) - fmean(fv[:k] + fv[k + 1:])
    for k, cell in enumerate(t["values"]):
        loo[cell] = fmean(ft[:k] + ft[k + 1:]) - fmean(fv)
    result.update(status="completed", difference=float(d), finite_margin=finite,
                  percent_change_vs_vehicle=float(100 * d / (sum(xv) / len(xv))) if sum(xv) else None,
                  leave_one_out=loo, leave_one_out_extrema=[min(loo.values()), max(loo.values())],
                  degenerate_variance=v["zero_variance"] or t["zero_variance"])
    w = welch(ft, fv, confidence)
    result["welch"] = w
    if w is None:
        result["population"] = None
        return result
    beyond = w["low"] > margin if name == "csa" else w["high"] < margin
    short = w["high"] < margin if name == "csa" else w["low"] > margin
    result["population"] = "beyond_margin" if beyond else "margin_excluded" if short else "unresolved"
    return result


def holm(p):
    order = sorted(p, key=p.get)
    adjusted, running = {}, 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[name]))
        adjusted[name] = running
    return adjusted


def histology(get, design):
    table = cells(get(HISTOLOGY), "Ext.Fig.2i")
    confidence = 1 - design["histology"]["interval_family_alpha"] / 2  # Bonferroni over two endpoints
    endpoints = {}
    for name in ENDPOINT_LABELS:
        arms = {arm: section(histology_arm, table, name, arm, design) for arm in ARMS}
        record = {"arms": arms}
        if all(a.get("status") == "read" for a in arms.values()):
            record.update(section(contrast, name, arms, design, confidence))
        else:
            record.update(status="uninterpretable", reason="An arm failed source verification")
        endpoints[name] = record
    return endpoints


def decide(endpoints):
    done = {k: e for k, e in endpoints.items() if e.get("status") == "completed"}
    if len(done) < len(ENDPOINT_LABELS):
        finite = "withheld_missing_primary_endpoint"
    else:
        finite = "supported" if all(e["finite_margin"] == "met" for e in done.values()) else "refuted"
    p = {k: e["welch"]["p_two_sided"] for k, e in done.items() if e.get("welch")}
    pop = [e.get("population") for e in endpoints.values()]
    population = (None if None in pop else "joint_magnitude_supported" if set(pop) == {"beyond_margin"}
                  else "margin_excluded" if "margin_excluded" in pop else "unresolved")
    return {"finite_H148A": finite, "population_per_endpoint": dict(zip(endpoints, pop)),
            "population_joint": population, "holm_zero_null": holm(p) if len(p) == len(ENDPOINT_LABELS) else None}


def profile_counts(endpoints, design):
    """Treated profiles beyond the vehicle mean; sharp overlap bounds need identical rosters."""
    counts = {}
    for name in ENDPOINT_LABELS:
        e = endpoints[name]
        if e.get("status") != "completed":
            counts[name] = None
            continue
        _, meets, _ = margin_rule(name, design)
        xv = exact(e["arms"]["vehicle"]["values"])
        ref = sum(xv) / len(xv)
        counts[name] = sum(meets(x - ref) for x in exact(e["arms"]["treated"]["values"]))
    a, b = counts["csa"], counts["sirius_red"]
    n = design["histology"]["n_per_arm"]
    both = a is not None and b is not None
    return {"A_csa": a, "B_sirius_red": b,
            "conditional_on_identical_rosters": [max(0, a + b - n), min(a, b)] if both else None,
            "without_roster_verification": [0, min(a, b)] if both else None,
            "scope": "Identification bounds on observed profiles; no test, sampling interval or row pairing."}


def pairings(rows):
    """Anchor each pair on the first remaining row to enumerate each unlabelled pairing once."""
    if not rows:
        yield ()
        return
    for i in range(1, len(rows)):
        for rest in pairings(rows[1:i] + rows[i + 1:]):
            yield ((rows[0], rows[i]),) + rest


def allocations(values, mice):
    """Mouse means for every unlabelled assignment of muscles to mice with one or two EDL each."""
    rows = tuple(range(len(values)))
    for singles in combinations(rows, 2 * mice - len(values)):
        for pairs in pairings(tuple(i for i in rows if i not in singles)):
            yield [values[i] for i in singles] + [(values[i] + values[j]) / 2 for i, j in pairs]


def force(get, design):
    f = design["force"]
    table = cells(get(FORCE), "Fig. 2c")
    source = labels(table, dict(FORCE_LABELS, A15=f["frequency_Hz"], F21=f["vehicle"]["muscles"],
                                G21=f["vehicle"]["mice"], H21=f["treated"]["muscles"], I21=f["treated"]["mice"]))
    require("AC15" not in table, "Additional geriatric value at AC15")
    arms, partitions = {}, {}
    for arm in ARMS:
        readings = column(table, f[arm]["range"], lambda x: x >= 0)
        require(len(readings) == f[arm]["muscles"], f"Expected {f[arm]['muscles']} {arm} muscles")
        mice = list(allocations(list(readings.values()), f[arm]["mice"]))
        partitions[arm] = ([fmean(m) for m in mice], mice)
        arms[arm] = {"values": readings, "muscle_weighted_mean": fmean(readings.values()), "partitions": len(mice),
                     "mouse_weighted_mean_range": [min(partitions[arm][0]), max(partitions[arm][0])]}
    require((arms["vehicle"]["partitions"], arms["treated"]["partitions"]) == (15, 105), "Unexpected partition count")
    diffs, lows, highs, degenerate = [], [], [], 0
    for (mv, pv), (mt, pt) in product(zip(*partitions["vehicle"]), zip(*partitions["treated"])):
        diffs.append(mt - mv)
        w = welch(pt, pv, 0.95)
        if w is None:
            degenerate += 1
            continue
        lows.append(w["low"])
        highs.append(w["high"])
    operational = f["operational_difference_mN_per_mm2"]
    envelope = None
    if not degenerate:
        envelope = {"low": min(lows), "high": max(highs), "half_width": (max(highs) - min(lows)) / 2,
                    "relation_to_operational": "all_intervals_above" if min(lows) > operational else
                    "all_intervals_below" if max(highs) < operational else "unresolved"}
    return {"status": "completed", "source_cells": source, "unit": "mN/mm²", "frequency_Hz": f["frequency_Hz"],
            "arms": arms, "muscle_weighted_difference": arms["treated"]["muscle_weighted_mean"]
            - arms["vehicle"]["muscle_weighted_mean"], "partition_pairs": len(diffs),
            "mouse_weighted_difference_range": [min(diffs), max(diffs)], "degenerate_partition_pairs": degenerate,
            "welch_95_outer_envelope": envelope, "operational_difference": operational,
            "scope": "Conditional on independent mice and the bilateral-allocation model; descriptive, no p values."}


def article(get):
    text = " ".join(" ".join(ET.parse(get(ARTICLE)).getroot().itertext()).split())
    missing = [p for p in LEGEND if p not in text]
    require(not missing, f"Missing article evidence: {missing}")
    return {"status": "verified", "fragments": list(LEGEND)}


def measure(out, mode, rec):
    import yaml

    design = yaml.safe_load(registered("design.yaml"))
    get = verify_inputs(out, mode, rec)
    save(out, rec)
    hist = rec["histology"] = section(histology, get, design)
    endpoints = hist if "status" not in hist else {k: {"status": "failed"} for k in ENDPOINT_LABELS}
    rec["primary"] = decide(endpoints)
    rec["secondary_profile_counts"] = profile_counts(endpoints, design)
    save(out, rec)
    before = json.loads((out / "results.json").read_text())[EXP] if mode == "smoke" else None
    rec["article_context"] = section(article, get)
    rec["force"] = section(force, get, design)
    save(out, rec)

    failed = [k for k, v in rec["inputs"].items() if v["status"] != "verified"]
    failed = ["force" if Path(k).name == FORCE else k for k in failed]
    if "status" in hist:
        failed.append("histology")
    else:  # an uninterpretable (e.g. off-scale) endpoint is a result, not a code failure
        for k, e in hist.items():
            failed += [f"histology_{k}_{a}" for a, r in e["arms"].items() if r.get("status") == "failed"]
            failed += [f"histology_{k}"] if e.get("status") == "failed" else []
    failed += [k for k in ("article_context", "force") if rec[k].get("status") == "failed" and k not in failed]
    rec["failed_sections"] = failed
    if mode == "smoke":
        disk = json.loads((out / "results.json").read_text())[EXP]
        require(failed == ["force"], f"Expected only the withheld force workbook to fail, observed {failed}")
        require(disk["primary"] == before["primary"] and disk["histology"] == before["histology"]
                and disk["force"]["error"].startswith("FileNotFoundError: Smoke intentionally"),
                "Primary checkpoint or intended failure missing")
        return "smoke_verified"
    return "partial_failure" if failed else "completed"


def main():
    out, mode = destination()
    rec = {"status": "running", "mode": mode, "hypothesis": "H148A", "registration": PIN, "inputs": {},
           "runs": 1, "seeds": [],
           "environment": {"python": sys.version, "platform": platform.platform(), "command": [sys.executable, *sys.argv],
                           "packages": {p: version(p) for p in ("openpyxl", "scipy", "PyYAML")},
                           "gpu": "unused (CPU census)", "cuda": "unused"},
           "contrast": "D+Q minus vehicle; one sampled muscle per mouse per histology endpoint",
           "sampling": "Histology: Welch intervals at 97.5% per endpoint (Bonferroni, familywise >=95%), Holm across "
                       "the two zero-null p values. Independent animals and approximate t sampling are assumptions.",
           "linkage": "Row positions do not identify mice across endpoints; no force measurement shares the day-7 harvest."}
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
