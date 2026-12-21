"""Archival analysis module."""
import hashlib
import io
import json
import math
import os
import platform
import shlex
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, median

EXP = "exp_190_myobundle"
NAS = Path("<DATA_ROOT>")
BATCH = Path("experiments/batch_190")
ARCHIVE = Path("experiments/batch_189/storage/discovery/oliver-data.zip")
ARCHIVE_HASH = "1059b049e0f3cf74a2964d0bc8da593ba1ce5335915bbd47d66ed9b0c07932dc"
REGISTRATION = {
    "brief.md": "e6142de302adcbc14a361232947ac41203ec5b9a257b7e502b841607fae2611f",
    "design.yaml": "822fed1bbef6da89faf353493f158be20cc5c19c9add03d10e74af03d7f88851",
    "workbook.md": "de0cbd746f6aeecb02719710245d4ec545055ca65bdc6cd0cb2e98a3350e764b",
}
# All coordinates, cutoffs and counts come from the registration and its labeled sheets.
DONORS = ("C107", "C109", "C111")
ARMS = ("untreated", "exposed")
LABEL = {"untreated": "No treatment", "exposed": "5 ng/mL IFN-γ"}
FORCE = "raw_force_mN"
AREA = "area_mm2"
SPEC = "specific_force_mN_per_mm2"
NUC = "nuclear_fraction_change_pp"
METRICS = (FORCE, AREA, SPEC)
FORMS = {2: "Fig 1B Tetanus", 3: "Suppl Fig 3"}
NUCLEAR_SHEET = "Suppl Fig 6"
REL_TOL, ABS_TOL = 1e-7, 1e-9
FORCE_LOSS_PERCENT, NUCLEAR_LOSS_PP = 10, 5
CONFIDENCE = 0.95


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(cell):
    value = cell.value
    require(type(value) in (float, int) and math.isfinite(value),
            f"{cell.parent.title}!{cell.coordinate}: missing or nonfinite numeric value ({value!r})")
    return value


def label(cell, expected):
    actual = " ".join(str(cell.value).split())
    require(actual == expected, f"{cell.parent.title}!{cell.coordinate}: expected {expected!r}, got {actual!r}")


def agree(a, b, where):
    require(math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL),
            f"{where}: {a!r} disagrees with {b!r}")


def checked(errors, what, read):
    """Keep independent cells and endpoints when a registered validation fails."""
    try:
        return read()
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        errors.append(f"{what}: {exc}")
        return None


def load_sheets(archive, result):
    from openpyxl import load_workbook

    sheets = {}
    for n, sheet_name in FORMS.items():
        member = f"Supplementary Data/Supplementary Data {n}.xlsx"
        data = checked(result["errors"], member, lambda: archive.read(member))
        if data is None:
            continue
        result["provenance"]["members_sha256"][member] = hashlib.sha256(data).hexdigest()
        for cached in ([True, False] if n == 2 else [True]):
            # In-memory workbooks permit direct coordinate access, including physically blank headers.
            wb = checked(result["errors"], member, lambda: load_workbook(io.BytesIO(data), data_only=cached))
            if wb is not None:
                for title in ([sheet_name, NUCLEAR_SHEET] if n == 3 else [sheet_name]):
                    sheets[n, title, cached] = checked(result["errors"], member, lambda: wb[title])
    return sheets


def force_block(sheets, n, index, arm, errors):
    donor = DONORS[index]
    ws = sheets.get((n, FORMS[n], True))
    formulas = sheets.get((2, FORMS[2], False))
    if ws is None:
        raise ValueError(f"Data {n} / {FORMS[n]} unavailable")
    primary = n == 2
    col = (1 + index * 6) if primary else (16 + index * 5)
    first = (4 if primary else 6) if arm == "untreated" else (13 if primary else 17)
    stop = first + (5 if arm == "untreated" else 4)
    head = 2 if primary else 4
    prep = ("1.6.21", "2.25.20", "1.28.20")[index]
    if primary and index == 0:  # Data 2 splits this donor and preparation date across A1:B1.
        label(ws["A1"], donor)
        label(ws["B1"], prep)
    else:
        label(ws.cell(1, col), f"{prep} {donor}")
    label(ws.cell(first - 1, col), LABEL[arm])
    if not primary and arm == "untreated":
        label(ws.cell(3, col), LABEL[arm])
    label(ws.cell(head, col), "Row")
    label(ws.cell(stop, col), "mean")

    names = ("Tetanus (mN)" if primary else "Tetanus force (mN)",
             "Cross-sectional area (mm^2)", "Specific force (mN/mm^2)")
    block = {"sheet": f"Data {n} / {ws.title}", "bundle_rows": {}, "source_mean": {}, "means": {}}
    for row in range(first, stop):
        id_cell = ws.cell(row, col)
        value = id_cell.value
        require((type(value) is int or (isinstance(value, str) and value.strip())),
                f"{id_cell.coordinate}: invalid bundle ID {value!r}")
        key = str(value).strip()
        require(key not in block["bundle_rows"], f"{id_cell.coordinate}: duplicate bundle ID {key!r}")
        block["bundle_rows"][key] = {"id_cell": id_cell.coordinate, "id": value, "cells": {}, "values": {}}

    def read_column(offset, metric, header):
        # J2 and P2 are blank. Their same-row formulas and the independently labeled
        # companion columns supply the unit, with D2 explicitly defining it in Data 2.
        h = ws.cell(head, col + offset)
        if primary and metric == SPEC and index > 0 and h.value is None:
            h = ws["D2"]
        label(h, header)
        values = []
        for row, bundle in enumerate(block["bundle_rows"].values(), first):
            cell = ws.cell(row, col + offset)
            bundle["cells"][metric] = cell.coordinate
            value = number(cell)
            bundle["values"][metric] = value
            if metric == AREA:
                require(value > 0, f"{cell.coordinate}: nonpositive area {value}")
            if metric == SPEC:
                raw, area = (ws.cell(row, col + i) for i in (1, 2))
                if primary:
                    require(formulas is not None, "primary formula sheet unavailable")
                    formula = formulas[cell.coordinate].value
                    bundle["ratio_formula"] = formula
                    require(formula == f"={raw.coordinate}/{area.coordinate}",
                            f"{cell.coordinate}: unexpected ratio formula {formula!r}")
                require(number(area) > 0, f"{area.coordinate}: nonpositive area")
                agree(value, number(raw) / number(area), f"{cell.coordinate} versus force/area")
            values.append(value)
        mean = fmean(values)
        src = ws.cell(stop, col + offset)
        source = block["source_mean"][metric] = {"cell": src.coordinate}
        if metric == SPEC:
            if primary:
                formula = formulas[src.coordinate].value
                source["formula"] = formula
                require(formula == f"=AVERAGE({ws.cell(first, col + offset).coordinate}:"
                                   f"{ws.cell(stop - 1, col + offset).coordinate})",
                        f"{src.coordinate}: unexpected mean formula {formula!r}")
            source["value"] = number(src)
            agree(mean, source["value"], f"{src.coordinate} versus mean of bundle-specific forces")
        else:
            # These diagnostic summaries are transcribed. The registered source-mean
            # agreement criterion applies to the primary mean of bundle-specific ratios.
            source["value"] = checked(errors, f"{donor}/{arm}/Data {n}", lambda: number(src))
        return mean

    for i, (metric, header) in enumerate(zip(METRICS, names), 1):
        block["means"][metric] = checked(errors, f"{donor}/{arm}/Data {n}/{metric}",
                                         lambda: read_column(i, metric, header))
    return block


def match_metric(blocks, metric):
    a, b = blocks
    require(a is not None and b is not None, "force block unavailable")
    first, second = a["bundle_rows"], b["bundle_rows"]
    require(first.keys() == second.keys(), f"bundle ID sets disagree: {list(first)} versus {list(second)}")
    require(all(block["means"][metric] is not None for block in blocks), "unverified source values")
    for key, row in first.items():
        other = second[key]
        agree(row["values"][metric], other["values"][metric],
              f"bundle {key}, Data 2!{row['cells'][metric]} versus Data 3!{other['cells'][metric]}")
    return a["means"][metric]


def nuclear(sheets, index, arm):
    ws = sheets.get((3, NUCLEAR_SHEET, True))
    require(ws is not None, f"{NUCLEAR_SHEET} unavailable")
    col, row = 2 + index, 11 if arm == "untreated" else 12
    label(ws["A1"], "Fraction nuclei in sAA+ myofibers")
    label(ws["B2"], "Age-matched control")
    label(ws["B9"], "Individual Donors")
    label(ws.cell(10, col), DONORS[index])
    label(ws.cell(row, 1), LABEL[arm])
    cell = ws.cell(row, col)
    value = number(cell)
    require(0 <= value <= 1, f"{cell.coordinate}: nuclear fraction {value} outside [0, 1]")
    return {"sheet": f"Data 3 / {ws.title}", "cell": cell.coordinate, "fraction": value}


def sign(value):
    if value is None:
        return None
    return "decrease" if value < 0 else "increase" if value > 0 else "tie"


def donor_result(sheets, index, errors):
    donor = DONORS[index]
    arms = {}
    for arm in ARMS:
        where = f"{donor}/{arm}"
        blocks = [checked(errors, f"{where}/Data {n}", lambda: force_block(sheets, n, index, arm, errors))
                  for n in FORMS]
        means = {m: checked(errors, f"{where}/{m}", lambda: match_metric(blocks, m)) for m in METRICS}
        if means[FORCE] is None or means[AREA] is None:
            means[SPEC] = None  # The registered ratio requires corroborated raw force and area.
        fraction = checked(errors, f"{where}/nuclear", lambda: nuclear(sheets, index, arm))
        arms[arm] = {"force_sources": blocks, "verified_means": means, "nuclear": fraction}

    control, treated = (arms[a] for a in ARMS)
    changes = {}
    for metric in METRICS:
        c, t = (x["verified_means"][metric] for x in (control, treated))
        changes[metric] = t - c if None not in (c, t) else None
    changes[NUC] = None
    if control["nuclear"] is not None and treated["nuclear"] is not None:
        changes[NUC] = 100 * (treated["nuclear"]["fraction"] - control["nuclear"]["fraction"])
    directions = {m: sign(v) for m, v in changes.items()}
    sf, sn = directions[SPEC], directions[NUC]
    result = {"arms": arms, "exposed_minus_untreated": changes, "directions": directions,
              "sign_pair_force_then_nuclear": [sf, sn], "evaluable_pair": None not in (sf, sn),
              "verified_counterexample": any(s in ("tie", "increase") for s in (sf, sn)),
              "sensitivity": {}}
    sensitivity = result["sensitivity"]
    sensitivity.update(median_force_change=None, median_sign_matches_primary=None, omissions=None,
                       omission_range=None, all_omission_signs_match_primary=None,
                       force_change_percent=None, threshold_joint_loss=None)
    if sf is not None:
        bundles = {a: arms[a]["force_sources"][0]["bundle_rows"] for a in ARMS}
        ratios = {a: [r["values"][SPEC] for r in rows.values()] for a, rows in bundles.items()}
        delta = median(ratios["exposed"]) - median(ratios["untreated"])
        sensitivity.update(median_force_change=delta, median_sign_matches_primary=(sign(delta) == sf))
        omissions = []
        for arm in ARMS:
            for i, key in enumerate(bundles[arm]):
                means = {a: arms[a]["verified_means"][SPEC] for a in ARMS}
                means[arm] = fmean(ratios[arm][:i] + ratios[arm][i + 1:])
                delta = means["exposed"] - means["untreated"]
                omissions.append({"omitted_arm": arm, "omitted_id": key, "force_change": delta,
                                  "sign": sign(delta), "matches_primary": sign(delta) == sf})
        values = [r["force_change"] for r in omissions]
        sensitivity.update(omissions=omissions, omission_range=[min(values), max(values)],
                           all_omission_signs_match_primary=all(r["matches_primary"] for r in omissions))
        baseline = control["verified_means"][SPEC]
        if baseline > 0:
            pct = 100 * changes[SPEC] / baseline
            sensitivity["force_change_percent"] = pct
            if sn is not None:
                sensitivity["threshold_joint_loss"] = pct <= -FORCE_LOSS_PERCENT and changes[NUC] <= -NUCLEAR_LOSS_PP
        else:
            errors.append(f"{donor}: relative force threshold unavailable with nonpositive untreated mean")
    return result


def summarize(result):
    donors = result["donors"]
    pairs = {d: v["sign_pair_force_then_nuclear"] for d, v in donors.items() if v["evaluable_pair"]}
    complete = len(pairs) == len(DONORS)
    signs = ("decrease", "increase", "tie")
    table = {a: {b: sum(p == [a, b] for p in pairs.values()) for b in signs} for a in signs}
    loss, gain = table["decrease"]["decrease"], table["increase"]["increase"]
    opposing = table["decrease"]["increase"] + table["increase"]["decrease"]
    counterexamples = [d for d, v in donors.items() if v["verified_counterexample"]]
    if counterexamples:
        decision = "refuted"
    elif complete:
        decision = "supported"
    else:
        decision = "uninterpretable"
    primary = {
        "decision": decision,
        "verified_pairs": list(pairs), "unresolved_donors": [d for d in DONORS if d not in pairs],
        "verified_counterexamples": counterexamples,
        "verified_pairs_only": {"force_then_nuclear_sign_counts": table, "joint_losses": loss,
                                "joint_increases": gain, "strict_agreement": loss + gain, "opposing": opposing,
                                "ties": len(pairs) - loss - gain - opposing},
        "roster_joint_loss_count": loss if complete else None,
        "roster_joint_loss_fraction": loss / len(DONORS) if complete else None,
        "clopper_pearson_95": None,
        "interval_scope": "Hypothetical independent exchangeable donors and error-free signs. "
                          "The released roster is a census with no population sampling design.",
    }
    if complete:
        from scipy.stats import beta
        n, tail = len(DONORS), (1 - CONFIDENCE) / 2
        primary["clopper_pearson_95"] = [
            float(beta.ppf(tail, loss, n - loss + 1)) if loss else 0.0,
            float(beta.ppf(1 - tail, loss + 1, n - loss)) if loss < n else 1.0,
        ]
    result["primary"] = primary
    result["equal_donor_contrasts"] = {}
    for metric in (*METRICS, NUC):
        vals = {d: v["exposed_minus_untreated"][metric] for d, v in donors.items()
                if v["exposed_minus_untreated"][metric] is not None}
        result["equal_donor_contrasts"][metric] = {
            "verified_donors": list(vals), "mean": fmean(vals.values()) if vals else None,
            "observed_range": [min(vals.values()), max(vals.values())] if vals else None,
        }
    thresholds = {d: v["sensitivity"]["threshold_joint_loss"] for d, v in donors.items()}
    eligible = [d for d, v in thresholds.items() if v is not None]
    result["threshold_sensitivity"] = {"verified_donors": eligible, "joint_loss_donors": [
        d for d in eligible if thresholds[d]], "roster_count": (
            sum(thresholds.values()) if len(eligible) == len(DONORS) else None)}


def collect(root, result):
    prov = result["provenance"]
    for name, expected in REGISTRATION.items():
        digest = hashlib.sha256((root / BATCH / name).read_bytes()).hexdigest()
        prov["registration_sha256"][name] = digest
        require(digest == expected, f"{name}: registration SHA-256 mismatch, expected {expected}, got {digest}")
    source = (root / ARCHIVE).resolve(strict=True)
    prov["resolved_archive"] = str(source)
    require(source.is_relative_to(NAS), "registered archive resolves outside the NAS")
    data = source.read_bytes()
    digest = prov["archive_sha256"] = hashlib.sha256(data).hexdigest()
    require(digest == ARCHIVE_HASH, f"archive SHA-256 mismatch, expected {ARCHIVE_HASH}, got {digest}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        sheets = load_sheets(archive, result)
    for index, donor in enumerate(DONORS):
        result["donors"][donor] = donor_result(sheets, index, result["errors"])


def main():
    require(NAS.is_mount(), f"{NAS} is not mounted")
    out = Path(os.environ["OLIVER190_OUTPUT"]).resolve(strict=True)
    require(out.is_relative_to(NAS) and out != NAS and out.is_dir() and not any(out.iterdir()),
            "OLIVER190_OUTPUT must be a pre-created empty directory on the mounted NAS")
    path = out / "results.json"
    result = {
        "hypothesis": "H190A", "status": "crashed", "donors": {}, "errors": [],
        "environment": {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
                        "machine": platform.machine(), "device": "local CPU", "gpu_used": None,
                        "cuda_version_used": None, "seeds": [], "command": shlex.join(sys.orig_argv)},
        "provenance": {"registration": "16b3abb", "registration_sha256": {}, "members_sha256": {},
                       "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       "archive": str(ARCHIVE), "expected_archive_sha256": ARCHIVE_HASH, "result": str(path)},
        "design": {"unit": "donor", "donors": DONORS, "condition_labels": LABEL, "day": 14,
                   "force_statistic": "arithmetic mean of individual unscaled specific tetanic forces",
                   "contrast": "exposed minus untreated", "tolerances": {"relative": REL_TOL, "absolute": ABS_TOL},
                   "thresholds": {"force_loss_percent": FORCE_LOSS_PERCENT, "nuclear_loss_pp": NUCLEAR_LOSS_PP},
                   "threshold_scope": "Descriptive cutoffs without validated materiality or assay-error limits.",
                   "limitations": "Unlinked bundles across arms and assays. One deposited nuclear fraction per donor-arm "
                                  "precludes image-level sensitivity. Three pairs cannot give a finite two-sided "
                                  "distribution-free 95% population median interval."},
    }
    try:
        root = Path(os.environ["OLIVER190_ROOT"]).resolve(strict=True)
        result["provenance"]["root"] = str(root)
        result["environment"]["versions"] = {p: version(p) for p in ("openpyxl", "scipy", "numpy")}
        collect(root, result)
        result["status"] = "incomplete" if result["errors"] else "completed"
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    summarize(result)
    payload = json.dumps({EXP: result}, allow_nan=False, indent=2, ensure_ascii=False)
    staged = out / ".results.json.tmp"
    with staged.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    staged.replace(path)
    print(f"{EXP} {result['status']}: {path}")
    return int(result["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
