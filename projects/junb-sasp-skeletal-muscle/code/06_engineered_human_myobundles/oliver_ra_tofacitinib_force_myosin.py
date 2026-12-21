"""Oliver day-14 myobundle measurements, frozen (brief.md/design.yaml).

Local CPU dispatch uses --output-dir "$BUNDLE184_OUTPUT" and --cpu 1. As in
batch 183, each attempt needs its own empty directory on the mounted NAS.
BUNDLE184_SOURCE changes the input path for the missing-source smoke, never
the required release digest. The workbook is read in memory, including Excel's
stored formula results.
"""

import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from statistics import fmean
from unicodedata import normalize
from zipfile import ZipFile

import openpyxl
import scipy
from scipy.stats import beta


EXP = "exp_184_myobundle"
NAS = Path("<DATA_ROOT>")
BATCH = Path(__file__).resolve().parent
SOURCE = BATCH.parent / "batch_183/storage/myobundles_source_data.zip"
SHA256 = "1059b049e0f3cf74a2964d0bc8da593ba1ce5335915bbd47d66ed9b0c07932dc"
MEMBER = "Supplementary Data/Supplementary Data 2.xlsx"
FORCE = "Fig 6A 6B 6C 6D"
MYH = "Fig 7b 7C 7E"
RNA = "Fig 8A 8B 8C 8D"
DONORS = ("RA107", "RA108", "RA109")
ARMS = ("U", "I", "T")
LONG = ("No treatment", "5 ng/mL IFN-γ", "5 ng/mL IFN-γ + 1 μM TOF")
SHORT = ("NT", "5 IFN", "5 IFN + TOF")
RNA_ARMS = ("NT", "IFN", "IFN+TOF")
GENES = ("IFN", "IL-1beta", "IL-6", "TNF")
# brief.md, MEASUREMENT and EFFECTIVE N. The tolerance applies to scale/mean
# reconstruction only. Compare unrounded ratios to the two literal cutoffs.
TOL = 1e-8
REFERENCE, SENSITIVITY, CONFIDENCE = 1.0, 0.9, 0.95
# fields.md Fig 6. Each interval starts at its condition heading and ends
# before the next condition or global summary. Only the tetanus 'mean' ends data.
FORCE_BLOCKS = {
    "RA107": ("AE", "AO", "AP", "AQ", ((3, 15), (15, 26), (48, 61))),
    "RA108": ("A", "K", "L", "M", ((3, 19), (19, 30), (52, 61))),
    "RA109": ("P", "Z", "AA", "AB", ((3, 17), (17, 28), (51, 61))),
}


def nas_target(path):
    return subprocess.check_output(
        ["findmnt", "-rn", "-T", str(path), "-t", "cifs", "-o", "TARGET"], text=True
    ).strip() == str(NAS)


def output_directory():
    mounts = subprocess.check_output(
        ["findmnt", "-rn", "-M", str(NAS), "-t", "cifs", "-o", "TARGET"], text=True
    ).splitlines()
    if str(NAS) not in mounts:
        raise ValueError(f"The configured CIFS NAS must be mounted at {NAS}")
    requested = Path(os.environ["BUNDLE184_OUTPUT"])
    out = requested.resolve()
    if not requested.is_absolute() or NAS not in out.parents:
        raise ValueError("BUNDLE184_OUTPUT must be an absolute directory on the NAS")
    existing = next(p for p in (out, *out.parents) if p.exists())
    if not nas_target(existing):
        raise ValueError(f"Output is outside the configured NAS mount: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Attempt directory must be fresh: {out}")
    return out


def workbook(path, provenance):
    real = path.resolve(strict=True)
    provenance["resolved_path"] = str(real)
    if NAS not in real.parents or not nas_target(real):
        raise ValueError(f"Source is outside the configured NAS mount: {real}")
    data = real.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    provenance.update(sha256=digest, bytes=len(data))
    if digest != SHA256:
        raise ValueError(f"Expected SHA-256 {SHA256}, got {digest}")
    with ZipFile(BytesIO(data)) as archive:
        if archive.namelist().count(MEMBER) != 1:
            raise ValueError(f"Expected exactly one archive member named {MEMBER!r}")
        return openpyxl.load_workbook(BytesIO(archive.read(MEMBER)), data_only=True)


def label(value):
    return normalize("NFKC", str(value)).strip() if value is not None else ""


def expect(cell, *allowed):
    if label(cell.value) not in [label(v) for v in allowed]:
        raise ValueError(f"{cell.parent.title}!{cell.coordinate}: expected {allowed}, got {cell.value!r}")


def aliases(donor):
    return donor, donor.replace("RA", "RAME", 1)


def unique(cells, *allowed):
    matches = [c for c in cells if label(c.value) in [label(v) for v in allowed]]
    if len(matches) != 1:
        raise ValueError(f"Expected one {allowed} in {cells[0].coordinate}:{cells[-1].coordinate}, "
                         f"found {[c.coordinate for c in matches]}")
    return matches[0]


def observation(cell, *, positive=False, **identity):
    value = cell.value
    reason = None
    if value is None:
        reason = "blank or unavailable cached value"
    elif type(value) not in (int, float) or not math.isfinite(value):
        reason = f"non-finite or nonnumeric value {value!r}"
    elif positive and value <= 0:
        reason = f"nonpositive value {value!r}"
    return {"cell": cell.coordinate, **identity, "value": value if reason is None else None,
            "missing_reason": reason}


def measurement(observations):
    values = [o["value"] for o in observations if o["value"] is not None]
    return {"value": fmean(values) if values else None, "n": len(values),
            "source_cells": observations,
            "missing_cells": [o["cell"] for o in observations if o["missing_reason"]]}


def capture(read, *args):
    """Keep a structural failure local to the measurement whose keys failed."""
    try:
        return read(*args)
    except (KeyError, ValueError, IndexError) as exc:
        return {"value": None, "n": None, "error": f"{type(exc).__name__}: {exc}"}


def agrees(a, b):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=TOL, abs_tol=TOL)


def force_arm(book, donor, index, specific):
    s = book[FORCE]
    head, ids, absolute_col, specific_col, bounds = FORCE_BLOCKS[donor]
    col = specific_col if specific else absolute_col
    start, stop = bounds[index]
    expect(s[f"{head}2"], *aliases(donor))
    expect(s[f"{head}{start}"], LONG[index])
    expect(s[f"{ids}4"], "Row")
    expect(s[f"{col}4"], "Specific tetanus force (mN/mm^2)" if specific else "Tetanus force (mN)")
    # Row 4 contains unit headers in the untreated block only. Interior blank
    # rows are recorded. The twitch block may reach its mean on a different row.
    rows = range(max(5, start + 1), stop)
    mean_label = unique([s[f"{ids}{r}"] for r in rows], "mean")
    observations = []
    for r in range(rows.start, mean_label.row):
        rid = s[f"{ids}{r}"]
        if label(rid.value) in ("std dev", "std error"):
            raise ValueError(f"{s.title}!{rid.coordinate}: summary before mean")
        observations.append(observation(s[f"{col}{r}"], row_id=rid.value, row_id_cell=rid.coordinate))
    result = measurement(observations)
    result.update(donor_cell=f"{head}2", condition_cell=f"{head}{start}", unit_cell=f"{col}4",
                  mean_label_cell=mean_label.coordinate)
    if specific:
        summary = observation(s[f"{col}{mean_label.row}"])
        ok = agrees(result["value"], summary["value"])
        result.update(reconstructed_mean=result["value"], sheet_mean=summary, agrees_with_sheet=ok)
        if not ok:
            result.update(value=None, error="Specific tetanus mean failed workbook reconstruction")
    return result


def myh_arm(book, donor, index, read):
    s = book[MYH]
    expect(s["K1"], "MYH")
    expect(s["K2"], "Normalized to β-actin")
    if read in ("final", "multiplier"):
        h = 33 if read == "final" else 29
        donor_cell = unique([s[f"{col}{h}"] for col in "JKL"], *aliases(donor))
        row = 34 + index if read == "final" else 32
        cond = s[f"I{row}"]
        expect(cond, SHORT[index] if read == "final" else "ratio")
        cell = s.cell(row, donor_cell.column)
    else:
        expect(s["I2"], "Donor")
        expect(s["J2"], "Treatment")
        initial = read == "initial"
        starts = (3, 6, 9) if initial else (14, 17, 20)
        donor_cell = unique([s[f"I{r}"] for r in starts], *aliases(donor))
        row = donor_cell.row + index
        cond = s[f"J{row}"]
        expect(cond, (LONG if initial else SHORT)[index])
        # Some dated-block I cells annotate the lane under the donor heading.
        if index:
            expect(s[f"I{row}"], "", "same lane as β-actin")
        col = {"initial": "K", "5.05.2023": "K", "5.10.2023": "L", "combined": "N"}[read]
        if read in ("5.05.2023", "5.10.2023"):
            expect(s[f"{col}13"], read)
        cell = s[f"{col}{row}"]
    result = measurement([observation(cell, positive=(read == "multiplier"))])
    result.update(donor_cell=donor_cell.coordinate, label_cell=cond.coordinate)
    return result


def rna_bundle(book, donor, index, gene, header):
    s = book[RNA]
    expect(s["B3"], "2^-ddCq values")
    # The three labelled blocks have separate raw and globally scaled columns.
    donor_cell = unique([s[f"{col}{header}"] for col in "BLV"], *aliases(donor))
    col = donor_cell.column
    bundle = s.cell(header, col + 1)
    expect(bundle, f"bundle {(header - 5) // 8 + 1}")
    gene_cell = unique([s.cell(header + 1, col + j) for j in range(1, 5)], gene)
    cond = unique([s.cell(r, col) for r in range(header + 2, header + 7)], RNA_ARMS[index])
    return observation(s.cell(cond.row, gene_cell.column), positive=True, bundle=bundle.value,
                       donor_cell=donor_cell.coordinate, gene_cell=gene_cell.coordinate,
                       condition_cell=cond.coordinate)


def rna_arm(book, donor, index, gene):
    observations = []
    for header in (5, 13, 21):
        try:
            observations.append(rna_bundle(book, donor, index, gene, header))
        except (KeyError, ValueError, IndexError) as exc:
            observations.append({"cell": None, "value": None, "bundle_header_row": header,
                                 "missing_reason": str(exc)})
    return measurement(observations)


def ratio(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


def direction(a, b):
    return (a > b) - (a < b) if a is not None and b is not None else None


def contrasts(arms):
    u, i, t = (arms[key]["value"] for key in ARMS)
    return {"T_minus_I": t - i if None not in (t, i) else None,
            "T_minus_U": t - u if None not in (t, u) else None,
            "T_over_U": ratio(t, u), "T_over_I": ratio(t, i),
            "I_below_U": i < u if None not in (i, u) else None,
            "T_above_I": t > i if None not in (t, i) else None}


def endpoint(arms, unit):
    return {"unit": unit, "arms": arms, **contrasts(arms)}


def myh_measurements(book, donor):
    reads = {}
    for read in ("initial", "5.05.2023", "5.10.2023", "combined", "final"):
        arms = {arm: capture(myh_arm, book, donor, j, read) for j, arm in enumerate(ARMS)}
        reads[read] = endpoint(arms, "β-actin-normalized arbitrary units")
    multiplier = capture(myh_arm, book, donor, 0, "multiplier")
    combined, final = reads["combined"], reads.pop("final")
    qualified = {}
    for arm in ARMS:
        raw = combined["arms"][arm]["value"]
        factor = multiplier["value"]
        expected = raw * factor if None not in (raw, factor) else None
        entry = final["arms"][arm]
        ok = agrees(entry["value"], expected)
        qualified[arm] = {**entry, "workbook_value": entry["value"], "combined_times_multiplier": expected,
                          "scale_agrees": ok, "value": entry["value"] if ok else None}
        if not ok:
            qualified[arm].setdefault("error", "Cannot reconstruct final MYH on the registered scale")
    final_verified = endpoint(qualified, final["unit"])
    checks = {}
    # Recheck the pair itself. A tolerance on the two individual cached values
    # alone cannot establish a ratio match or resolve a direction at the cutoff.
    for a, b in (("T", "U"), ("T", "I"), ("I", "U")):
        pair = a + "_" + b
        x, y = (final["arms"][k]["value"] for k in (a, b))
        cx, cy = (combined["arms"][k]["value"] for k in (a, b))
        d, cd = direction(x, y), direction(cx, cy)
        directions_match = d == cd if None not in (d, cd) else None
        r, cr = ratio(x, y), ratio(cx, cy)
        ratio_match = agrees(r, cr) if None not in (r, cr) else None
        checks[pair] = {"final_ratio": r, "combined_ratio": cr, "ratio_agrees": ratio_match,
                        "final_direction": d, "combined_direction": cd,
                        "direction_agrees": directions_match}
        if directions_match is False:
            if pair == "I_U":
                final_verified["I_below_U"] = None
            else:
                for key in (a + "_minus_" + b, a + "_over_" + b):
                    final_verified[key] = None
                if pair == "T_I":
                    final_verified["T_above_I"] = None
        if pair in ("T_U", "T_I") and ratio_match is not True:
            # Withhold the ratio without erasing a separately verified raw
            # difference when a denominator is unavailable or nonpositive.
            final_verified[a + "_over_" + b] = None
    final_verified.update(scale_checks=checks, donor_multiplier=multiplier,
                          independent_pools_per_available_arm=1, bundles_per_pool=4)
    return final_verified, reads


def both(a, b):
    if a is False or b is False:
        return False
    return None if None in (a, b) else True


def at_least(value, cutoff):
    return value >= cutoff if value is not None else None


def donor_measurements(book, donor):
    force = {}
    for key, specific, unit in (("specific_tetanus", True, "mN/mm²"), ("absolute_tetanus", False, "mN")):
        arms = {a: capture(force_arm, book, donor, j, specific) for j, a in enumerate(ARMS)}
        force[key] = endpoint(arms, unit)
    specific, absolute = force["specific_tetanus"], force["absolute_tetanus"]
    myh, reads = myh_measurements(book, donor)
    rna = {gene: endpoint({a: rna_arm(book, donor, j, gene) for j, a in enumerate(ARMS)},
                          "2^-ddCq") for gene in GENES}
    for assay in (specific, myh, absolute):
        r = assay["T_over_U"]
        assay["at_reference"] = at_least(r, REFERENCE)
        assay["full_return_after_loss"] = both(assay["I_below_U"], assay["at_reference"])
        assay["shortfall_fraction_of_U"] = max(0.0, REFERENCE - r) if r is not None else None
    for key in ("T_minus_I", "T_minus_U"):
        first, second = specific[key], absolute[key]
        absolute[f"{key}_direction_matches_specific"] = (
            direction(first, 0) == direction(second, 0) if None not in (first, second) else None)
    f, m = specific["at_reference"], myh["at_reference"]
    limiting = min(specific["T_over_U"], myh["T_over_U"]) if None not in (f, m) else None
    category = None if None in (f, m) else {
        (True, True): "both", (True, False): "force_only",
        (False, True): "MYH_only", (False, False): "neither"}[f, m]
    return {**force, "final_MYH": myh, "MYH_assay_reads": reads, "transcripts": rna,
            "joint": {"category": category, "limiting_ratio": limiting, "at_reference": both(f, m),
                      "at_90_percent": both(at_least(specific["T_over_U"], SENSITIVITY),
                                            at_least(myh["T_over_U"], SENSITIVITY)),
                      "both_increased_from_IFN": both(specific["T_above_I"], myh["T_above_I"])}}


def primary(donors):
    categories = {name: [] for name in ("both", "force_only", "MYH_only", "neither")}
    below = []
    for donor, record in donors.items():
        group = record["joint"]["category"]
        if group is not None:
            categories[group].append(donor)
        for key in ("specific_tetanus", "final_MYH"):
            if record[key]["at_reference"] is False:
                below.append({"donor": donor, "endpoint": key, "T_over_U": record[key]["T_over_U"]})
    n = len(DONORS)
    evaluable_n = sum(map(len, categories.values()))
    complete = evaluable_n == n
    k = len(categories["both"]) if complete else None
    ci = None
    if complete:
        # Equal-tailed Clopper–Pearson via beta quantiles. Boundary counts
        # have one fixed endpoint. No null success probability or test is needed.
        tail = (1 - CONFIDENCE) / 2
        ci = [0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1)),
              1.0 if k == n else float(beta.isf(tail, k + 1, n - k))]
    return {"scenario": ("POSITIVE" if k == len(DONORS) else "NEGATIVE") if complete else "UNINTERPRETABLE",
            "universal_proposition": "falsified" if below else ("attained" if complete else "unadjudicated"),
            "evaluable": complete, "registered_n": n, "n_evaluable": evaluable_n, "n_joint_at_reference": k,
            "n_joint_at_90_percent": sum(r["joint"]["at_90_percent"] for r in donors.values()) if complete else None,
            "unadjusted_95pct_Clopper_Pearson": ci,
            "interval_scope": "Reference only, conditional on hypothetical independent, exchangeable donors",
            "verified_counterexamples": below, "classified_donors": categories,
            "category_counts": {key: len(value) for key, value in categories.items()} if complete else None,
            "unevaluable_donors": [d for d in DONORS if d not in donors or donors[d]["joint"]["category"] is None]}


def change_ranges(donors):
    result = {}
    for key in ("specific_tetanus", "final_MYH", "absolute_tetanus"):
        result[key] = {}
        for diff in ("T_minus_I", "T_minus_U"):
            values = {d: r[key][diff] for d, r in donors.items() if r[key][diff] is not None}
            result[key][diff] = {"donors": list(values), "n_observed": len(values),
                                 "range": [min(values.values()), max(values.values())] if values else None}
    return result


def measurement_issues(donors):
    issues = {}
    for donor, r in donors.items():
        assays = {k: r[k] for k in ("specific_tetanus", "absolute_tetanus", "final_MYH")}
        assays.update({f"MYH_{k}": v for k, v in r["MYH_assay_reads"].items()})
        assays.update(r["transcripts"])
        for name, assay in assays.items():
            for arm, entry in assay["arms"].items():
                if entry.get("error") or entry.get("missing_cells") or entry["value"] is None:
                    issues[f"{donor}/{name}/{arm}"] = {
                        "error": entry.get("error"), "missing": [
                            obs for obs in entry.get("source_cells", []) if obs["missing_reason"]],
                        "n_used": entry["n"]}
            for pair in ("T_over_U", "T_over_I"):
                if assay[pair] is None:
                    issues[f"{donor}/{name}/{pair}"] = "Unavailable numerator, positive denominator or scale check"
        for key, check in r["final_MYH"]["scale_checks"].items():
            if check["direction_agrees"] is False or check["ratio_agrees"] is False:
                issues[f"{donor}/final_MYH/scale/{key}"] = check
    return issues


def generate(out):
    path = Path(os.environ.get("BUNDLE184_SOURCE", SOURCE))
    source = {"path": str(path), "expected_sha256": SHA256, "sha256": None, "member": MEMBER,
              "sheets": {"specific_and_absolute_tetanus": FORCE, "MYH": MYH, "transcripts": RNA}}
    record = {"hypothesis": "H184A", "registration": "7454bf5", "result_path": str(out / "results.json"),
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source": source, "donors": {}, "errors": {},
              "design": {"day": 14, "donor_order": DONORS, "unit": "donor", "arms": dict(zip(ARMS, LONG)),
                         "primary_ratio_cutoff": REFERENCE, "sensitivity_ratio_cutoff": SENSITIVITY,
                         "reconstruction_rel_and_abs_tol": TOL, "confidence_level": CONFIDENCE,
                         "parameter_source": "batch_184/brief.md and design.yaml at 7454bf5"},
              "environment": {"python": platform.python_version(), "openpyxl": openpyxl.__version__,
                              "scipy": scipy.__version__, "platform": platform.platform(), "compute": "local CPU",
                              "gpu": None, "cuda": None, "deterministic": True, "seeds": [],
                              "command": shlex.join(sys.orig_argv), "cwd": str(Path.cwd())}}
    try:
        book = workbook(path, source)
    except Exception as exc:
        record["errors"]["source"] = f"{type(exc).__name__}: {exc}"
    else:
        try:
            for donor in DONORS:
                record["donors"][donor] = donor_measurements(book, donor)
        finally:
            book.close()
    donors = record["donors"]
    record["primary"] = primary(donors)
    record["observed_change_ranges"] = change_ranges(donors) if donors else None
    record["measurement_issues"] = measurement_issues(donors)
    if not record["primary"]["evaluable"] and not record["errors"]:
        record["errors"]["primary"] = "Incomplete verified T/U roster; complete counts and interval withheld"
    record["status"] = "failed" if record["errors"] else "completed"
    return record


def main():
    out = output_directory()
    tmp = out / "results.tmp"
    with tmp.open("x", encoding="utf-8") as handle:
        if any(p != tmp for p in out.iterdir()):
            raise FileExistsError(f"Attempt directory already occupied: {out}")
        record = generate(out)
        json.dump({EXP: record}, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    target = out / "results.json"
    tmp.replace(target)
    print(f"{EXP} {record['status']} | {record['primary']['scenario']} | {target}", flush=True)
    for key in ("errors", "measurement_issues"):
        if record[key]:
            print(f"{key}: {json.dumps(record[key], ensure_ascii=False)}", file=sys.stderr)
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
