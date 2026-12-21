"""H191A. Run only through the audited local CPU dispatch, with OLIVER191_ROOT/OUTPUT."""
import hashlib
import io
import json
import math
import os
import platform
import shlex
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

EXP = "exp_191_recurrence"
NAS = Path("<DATA_ROOT>")
BATCH = Path("experiments/batch_191")
ARCHIVE = Path("experiments/batch_189/storage/discovery/oliver-data.zip")
ARCHIVE_HASH = "1059b049e0f3cf74a2964d0bc8da593ba1ce5335915bbd47d66ed9b0c07932dc"
MEMBERS = {2: "1ded5d5b2a0b31358b1f765ef7592486e91ea19d20fe3577bfa51005eda2943e",
           3: "c78450a2385d40e9223238065dc72cd7bbaafa9dcac3fae410613a004a0386ac"}
REGISTRATION = {"brief.md": "186a2ac640c656b2f3bc2d01f5a0623532b338c721891ab0e5c623ad0ef8e048",
                "design.yaml": "2cb21a1834cd36b47be6bb57bc33b83523628c008e9673cd71c0d21b642269f2",
                "source_map.md": "05ce23c8e318125211d0607873d66f761d4cf2136c424220423c0e2376a165dd"}
# All cell selections, tolerances and cutoffs follow the pinned 191 registration.
DONORS = ("C107", "C109", "C111")
PREP = ("1.6.21", "2.25.20", "1.28.20")
CONTROL, IFN, IL6 = ARMS = ("untreated", "IFN", "IL6")
LABEL = dict(zip(ARMS, ("No treatment", "5 ng/mL IFN-γ", "5 ng/mL IL-6")))
COUNTS = dict(zip(ARMS, (5, 4, 4)))
SHEET = {2: "Fig 1B Tetanus", 3: "Suppl Fig 3"}
MICRO = "Suppl Fig 6"
RAW, CSA, SPEC = FORCE = ("raw_force_mN", "live_cross_section_mm2", "specific_force_mN_per_mm2")
NUC, SAA = "nuclear_fraction", "longitudinal_SAA_area_mm2"
PP = "nuclear_change_pp"
CONTRASTS = ((IFN, CONTROL), (IL6, CONTROL), (IL6, IFN))
RTOL, ATOL = 1e-7, 1e-9
# F190_51 / 190 analysis: specific force decreased in all three, nuclear fraction rose only in C111.
PRIOR = {d: {SPEC: "decrease", PP: "increase" if d == "C111" else "decrease"} for d in DONORS}


def require(condition, why):
    if not condition:
        raise ValueError(why)


def checked(errors, where, fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        errors.append(f"{where}: {type(exc).__name__}: {exc}")
        return None


def finite(value, where):
    require(type(value) in (float, int) and math.isfinite(value), f"{where}: invalid number {value!r}")
    return value


def agree(actual, expected, where):
    require(math.isclose(actual, expected, rel_tol=RTOL, abs_tol=ATOL),
            f"{where}: {actual!r} versus {expected!r}")


def label(cell, expected):
    require(" ".join(str(cell.value).split()) == expected,
            f"{cell.parent.title}!{cell.coordinate}: expected {expected!r}, found {cell.value!r}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_sources(root, prov, errors):
    from openpyxl import load_workbook

    for name, expected in REGISTRATION.items():
        actual = prov["registration_sha256"][name] = digest((root / BATCH / name).read_bytes())
        require(actual == expected, f"{name}: registration digest {actual} differs from {expected}")
    path = (root / ARCHIVE).resolve(strict=True)
    require(path.is_relative_to(NAS), "source archive outside NAS")
    prov["archive"] = str(path)
    data = path.read_bytes()
    actual = prov["archive_sha256"] = digest(data)
    require(actual == ARCHIVE_HASH, f"archive digest {actual} differs from {ARCHIVE_HASH}")
    members = {}
    with ZipFile(io.BytesIO(data)) as archive:
        for n, expected in MEMBERS.items():
            name = f"Supplementary Data/Supplementary Data {n}.xlsx"
            require(archive.namelist().count(name) == 1, f"ambiguous or missing member {name}")
            members[n] = archive.read(name)
            actual = prov["member_sha256"][name] = digest(members[n])
            require(actual == expected, f"{name}: digest {actual} differs from {expected}")
    prov["source_identity_verified"] = True
    sheets = {}
    for n, data in members.items():
        for cached in ((True, False) if n == 2 else (True,)):
            book = checked(errors, f"Data {n} cached={cached}", load_workbook,
                           io.BytesIO(data), False, False, cached)
            if book is not None:
                for title in ([SHEET[n], MICRO] if n == 3 else [SHEET[n]]):
                    sheets[n, title, cached] = checked(errors, f"Data {n}/{title}", book.__getitem__, title)
    return sheets


def force_block(sheets, n, i, arm, errors):
    """Reconstruct batch 190's unscaled force blocks with the added registered IL-6 rows."""
    where = f"{DONORS[i]}/{arm}/Data {n}/{SHEET[n]}"
    ws = sheets[n, SHEET[n], True]
    main = n == 2
    col = 1 + 6*i if main else 16 + 5*i
    head = 2 if main else 4
    start = ((4, 13, 22) if main else (6, 17, 26))[ARMS.index(arm)]
    end = start + COUNTS[arm]
    if main and i == 0:
        label(ws["A1"], DONORS[i])
        label(ws["B1"], PREP[i])
    else:
        label(ws.cell(1, col), f"{PREP[i]} {DONORS[i]}")
    label(ws.cell(start - 1, col), LABEL[arm])
    if not main and arm == CONTROL:
        label(ws.cell(3, col), LABEL[arm])
    label(ws.cell(head, col), "Row")
    label(ws.cell(end, col), "mean")

    rows = {}
    for r in range(start, end):
        cell = ws.cell(r, col)
        value = cell.value
        require(type(value) is int or (isinstance(value, str) and value.strip()), f"{cell.coordinate}: invalid ID")
        key = str(value).strip()
        require(key not in rows, f"{cell.coordinate}: duplicate bundle ID {key!r}")
        rows[key] = {"id_cell": cell.coordinate, "cells": {}, "values": {}}
    source_means = {}
    means = {}
    headers = ("Tetanus (mN)" if main else "Tetanus force (mN)",
               "Cross-sectional area (mm^2)", "Specific force (mN/mm^2)")

    def read_column(offset, metric):
        c = col + offset
        header = ws.cell(head, c)
        if main and i > 0 and metric == SPEC and header.value is None:
            header = ws["D2"]  # J2/P2 lack labels; ratio formula and Data 3 header are checked too.
        label(header, headers[offset - 1])
        values = []
        for r, entry in enumerate(rows.values(), start):
            cell = ws.cell(r, c)
            entry["cells"][metric] = cell.coordinate
            value = entry["values"][metric] = finite(cell.value, cell.coordinate)
            if metric == CSA:
                require(value > 0, f"{cell.coordinate}: nonpositive denominator")
            if metric == SPEC:
                raw, area = ws.cell(r, col + 1), ws.cell(r, col + 2)
                require(finite(area.value, area.coordinate) > 0, f"{area.coordinate}: nonpositive denominator")
                ratio = finite(finite(raw.value, raw.coordinate) / area.value, cell.coordinate)
                if main:
                    formula = sheets[n, SHEET[n], False][cell.coordinate].value
                    entry["specific_formula"] = formula
                    require(formula == f"={raw.coordinate}/{area.coordinate}", f"{cell.coordinate}: wrong ratio formula")
                agree(value, ratio, cell.coordinate)
                entry["force_over_area"] = value = ratio
            values.append(value)
        mean = finite(fmean(values), metric)
        if metric == SPEC:
            src = ws.cell(end, c)
            source = source_means[metric] = {"cell": src.coordinate, "value": finite(src.value, src.coordinate)}
            if main:
                formula = source["formula"] = sheets[n, SHEET[n], False][src.coordinate].value
                require(formula == f"=AVERAGE({ws.cell(start, c).coordinate}:{ws.cell(end-1, c).coordinate})",
                        f"{src.coordinate}: wrong source mean formula")
            agree(source["value"], mean, src.coordinate)
        return mean

    for offset, metric in enumerate(FORCE, 1):
        means[metric] = checked(errors, f"{where}/{metric}", read_column, offset, metric)
    return {"sheet": SHEET[n], "bundle_rows": rows, "means": means, "source_means": source_means}


def match(blocks, metric):
    a, b = blocks
    require(all(block and block["means"][metric] is not None for block in blocks), "unverified source column")
    first, second = a["bundle_rows"], b["bundle_rows"]
    require(first.keys() == second.keys(), f"bundle rosters differ: {list(first)} versus {list(second)}")
    for key, entry in first.items():
        other = second[key]
        agree(entry["values"][metric], other["values"][metric],
              f"ID {key} Data 2!{entry['cells'][metric]} / Data 3!{other['cells'][metric]}")
    return a["means"][metric]


def microscopy(sheets, i, arm, metric, audit):
    ws = sheets[3, MICRO, True]
    title, group, individual, donors = (1, 2, 9, 10) if metric == NUC else (16, 17, 25, 26)
    r = donors + 1 + ARMS.index(arm)
    cell = ws.cell(r, 2+i)
    audit[metric] = {"sheet": MICRO, "cell": cell.coordinate}
    label(ws.cell(title, 1), "Fraction nuclei in sAA+ myofibers" if metric == NUC else "SAA+ Area")
    label(ws.cell(group, 2), "Age-matched control")
    label(ws.cell(individual, 2), "Individual Donors")
    label(ws.cell(donors, 2+i), DONORS[i])
    label(ws.cell(r, 1), LABEL[arm])
    value = finite(cell.value, cell.coordinate)
    if metric == NUC:
        require(0 <= value <= 1, f"{cell.coordinate}: fraction outside [0,1]")
    return value


def arm_levels(sheets, i, arm, errors):
    where = f"{DONORS[i]}/{arm}"
    blocks = [checked(errors, f"{where}/Data {n}", force_block, sheets, n, i, arm, errors) for n in SHEET]
    levels = {m: checked(errors, f"{where}/{m}", match, blocks, m) for m in FORCE}
    if levels[RAW] is None or levels[CSA] is None:
        levels[SPEC] = None  # A ratio requires corroborated same-bundle numerator and denominator.
    cells = {}
    for m in (NUC, SAA):
        levels[m] = checked(errors, f"{where}/{m}", microscopy, sheets, i, arm, m, cells)
    return {"levels": levels, "force_sources": blocks, "microscopy_cells": cells}


def conjunction(conditions):
    """A verified false condition settles the conjunction even when another is unknown."""
    return False if False in conditions else None if None in conditions else True


def direction(value):
    if value is None:
        return None
    return "increase" if value > 0 else "decrease" if value < 0 else "tie"


def contrast(a, b, scale):
    return None if a is None or b is None else finite((a-b)*scale, "contrast")


def omissions(arms, exposed):
    results = []
    for omitted, other in ((exposed, CONTROL), (CONTROL, exposed)):
        rows = arms[omitted]["force_sources"][0]["bundle_rows"]
        other_mean = arms[other]["levels"][SPEC]
        for key in rows:
            mean = fmean(v["force_over_area"] for k, v in rows.items() if k != key)
            change = mean - other_mean if omitted == exposed else other_mean - mean
            results.append({"arm": omitted, "bundle": key, "change": finite(change, "omission contrast")})
    values = [r["change"] for r in results]
    return {"omissions": results, "range_mN_per_mm2": [min(values), max(values)]}


def percent_loss_change(change, untreated):
    require(untreated > 0, "nonpositive untreated specific force")
    return finite(100*(change/untreated), "specific force change percent")


def donor_profile(sheets, i, errors):
    donor = DONORS[i]
    arms = {arm: arm_levels(sheets, i, arm, errors) for arm in ARMS}
    changes, tests, large, influence = {}, {}, {}, {}
    for a, b in CONTRASTS:
        name = f"{a}_minus_{b}"
        delta = changes[name] = {}
        for m in (*FORCE, NUC, SAA):
            key = PP if m == NUC else m
            delta[key] = checked(errors, f"{donor}/{name}/{key}", contrast, arms[a]["levels"][m],
                                 arms[b]["levels"][m], 100 if m == NUC else 1)
        if b != CONTROL:
            continue
        force, nuclei = delta[SPEC], delta[PP]
        signs = {SPEC: direction(force), PP: direction(nuclei)}
        qualifies = conjunction([None if force is None else force < 0, None if nuclei is None else nuclei > 0])
        tests[a] = {"signs": signs, "qualifies": qualifies}
        pct = None
        influence[a] = None
        if force is not None:
            pct = checked(errors, f"{donor}/{a}/relative force", percent_loss_change, force, arms[b]["levels"][SPEC])
            influence[a] = checked(errors, f"{donor}/{a}/omissions", omissions, arms, a)
        large[a] = {"specific_force_change_percent": pct, PP: nuclei, "qualifies": conjunction([
            None if pct is None else pct <= -10, None if nuclei is None else nuclei >= 5])}

    prior_match = {m: None if s is None else s == PRIOR[donor][m] for m, s in tests[IFN]["signs"].items()}
    if False in prior_match.values():
        errors.append(f"{donor}: reconstructed IFN signs disagree with batch 190; reconcile attribution")
    return {"arms": arms, "contrasts": changes, "primary_by_arm": tests,
            "recurs": conjunction([tests[a]["qualifies"] for a in (IFN, IL6)]),
            "prior_IFN_expected": PRIOR[donor], "prior_IFN_matches": prior_match,
            "larger_change_by_arm": large, "larger_change_both": conjunction([large[a]["qualifies"] for a in (IFN, IL6)]),
            "single_bundle_influence": influence}


def bounds(states):
    yes = [d for d, state in states.items() if state is True]
    no = [d for d, state in states.items() if state is False]
    unknown = [d for d, state in states.items() if state is None]
    low, high = len(yes), len(yes) + len(unknown)
    return {"confirmed": yes, "excluded": no, "unresolved": unknown, "bounds": [low, high],
            "exact_count": low if low == high else None}


def interval(k):
    from scipy.stats import binomtest
    ci = binomtest(k, len(DONORS)).proportion_ci(confidence_level=0.95, method="exact")
    return [finite(float(v), "Clopper-Pearson") for v in ci]


def summarize(result):
    profiles, errors = result["donors"], result["errors"]
    primary = result["primary"] = bounds({d: profiles[d]["recurs"] if d in profiles else None for d in DONORS})
    low, high = primary["bounds"]
    primary["decision"] = "positive" if low >= 1 else "negative" if high == 0 else "inconclusive"
    prior = conjunction([profiles[d]["prior_IFN_matches"][m] if d in profiles else None
                         for d in DONORS for m in (SPEC, PP)])
    primary["prior_IFN_reconstruction_matches"] = prior
    primary["C111_recurrence_with_prior_reproduced"] = profiles["C111"]["recurs"] if prior is True else None
    primary["complete_primary_measurements"] = all(
        d in profiles and all(v is not None for v in profiles[d]["primary_by_arm"][a]["signs"].values())
        for d in DONORS for a in (IFN, IL6))
    primary["clopper_pearson_95"] = (checked(errors, "conditional interval", interval, low)
                                    if primary["complete_primary_measurements"] else None)
    primary["interval_scope"] = "Hypothetical independent exchangeable donors with error-free classifications."
    primary["roster_fraction"] = low/len(DONORS) if low == high else None
    large = result["larger_change_counts"] = {}
    for a in (IFN, IL6, "both"):
        large[a] = bounds({d: None if d not in profiles else profiles[d]["larger_change_both"] if a == "both"
                          else profiles[d]["larger_change_by_arm"][a]["qualifies"] for d in DONORS})
    contrasts = result["equal_donor_contrasts"] = {}
    for a, b in CONTRASTS:
        name = f"{a}_minus_{b}"
        contrasts[name] = {}
        for metric in (*FORCE, PP, SAA):
            vals = {d: p["contrasts"][name][metric] for d, p in profiles.items()
                    if p["contrasts"][name][metric] is not None}
            mean = checked(errors, f"{name}/{metric}/mean", lambda: finite(fmean(vals.values()), "mean")) if vals else None
            contrasts[name][metric] = {"verified_donors": list(vals), "verified_donor_mean": mean,
                                       "roster_mean": mean if len(vals) == len(DONORS) else None,
                                       "observed_range": [min(vals.values()), max(vals.values())] if vals else None}


def main():
    require(NAS.is_mount(), f"{NAS} is not mounted")
    out = Path(os.environ["OLIVER191_OUTPUT"]).resolve(strict=True)
    require(out.is_relative_to(NAS) and out != NAS and out.is_dir() and not any(out.iterdir()),
            "OLIVER191_OUTPUT must be a new empty directory on the mounted NAS")
    path = out / "results.json"
    errors = []
    prov = {"registration_sha256": {}, "member_sha256": {}, "source_identity_verified": False,
            "script_sha256": digest(Path(__file__).read_bytes()), "result": str(path)}
    env = {"python": sys.version, "platform": platform.platform(), "executable": sys.executable,
           "command": shlex.join(sys.orig_argv), "device": "local CPU", "gpu_used": None,
           "cuda_used": None, "seeds": [], "requested_runs": 1, "versions": {}}
    result = {"hypothesis": "H191A", "provenance": prov, "environment": env, "errors": errors, "donors": {},
              "design": {"unit": "donor", "day": 14, "roster": DONORS, "arms": LABEL, "bundles_per_donor": COUNTS,
                         "rtol": RTOL, "atol": ATOL, "larger_change_loss_percent": 10, "larger_change_rise_pp": 5,
                         "influence": "Within-donor omission of one force bundle from one arm at a time.",
                         "pairing": "Shared untreated reference; no cross-arm or force-to-image bundle pairing."}}
    for pkg in ("openpyxl", "scipy", "numpy"):
        env["versions"][pkg] = checked(errors, f"version/{pkg}", version, pkg)
    try:
        root = Path(os.environ["OLIVER191_ROOT"]).resolve(strict=True)
        prov["root"] = str(root)
        sheets = load_sources(root, prov, errors)
        for i, donor in enumerate(DONORS):
            profile = checked(errors, donor, donor_profile, sheets, i, errors)
            if profile is not None:
                result["donors"][donor] = profile
    except Exception as exc:
        errors.append(f"source loading: {type(exc).__name__}: {exc}")
    checked(errors, "roster summary", summarize, result)
    result["status"] = "incomplete" if errors else "completed"
    staged = out / ".results.json.tmp"
    with staged.open("x", encoding="utf-8") as stream:
        json.dump({EXP: result}, stream, allow_nan=False, ensure_ascii=False, indent=2)
        stream.write("\n")
    staged.replace(path)
    print(f"{EXP} {result['status']}: {path}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
