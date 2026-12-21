"""Independent donor-level reader for the Oliver workbook registered."""

import hashlib
import json
import math
import os
import subprocess
from io import BytesIO
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from openpyxl import load_workbook


BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
ARCHIVE = BATCH.parent / "batch_183/storage/myobundles_source_data.zip"
MEMBER = "Supplementary Data/Supplementary Data 2.xlsx"
SHA256 = "1059b049e0f3cf74a2964d0bc8da593ba1ce5335915bbd47d66ed9b0c07932dc"
FIG6, FIG7, FIG8 = "Fig 6A 6B 6C 6D", "Fig 7b 7C 7E", "Fig 8A 8B 8C 8D"
# Fig 6 donor heading, tetanus row ID, absolute, specific, then (heading, mean)
# for U/I/T. The RA109 IFN tetanus mean precedes the twitch mean by one row.
FORCE = {
    "RA107": ("AE", "AO", "AP", "AQ", ((3, 9), (15, 20), (48, 53))),
    "RA108": ("A", "K", "L", "M", ((3, 13), (19, 24), (52, 57))),
    "RA109": ("P", "Z", "AA", "AB", ((3, 11), (17, 21), (51, 56))),
}
FORCE_LABELS = ("No treatment", "5 ng/mL IFN-γ", "5 ng/mL IFN-γ + 1 μM TOF")
BLOT_LABELS = ("NT", "5 IFN", "5 IFN + TOF")
RNA_LABELS = ("NT", "IFN", "IFN+TOF")


def label(cell, expected):
    if str(cell.value).strip() != expected:
        raise ValueError(f"{cell.parent.title}!{cell.coordinate}: expected {expected!r}, got {cell.value!r}")


def number(cell):
    value = cell.value
    return value if type(value) in (int, float) and math.isfinite(value) else None


def agrees(a, b):
    # The registration allows this tolerance only for numerical reconstruction.
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)


def ratio(a, b):
    return a / b if a is not None and b is not None and b > 0 else None


def endpoint(values, trace):
    u, i, t = (values[k] for k in "UIT")
    return {**values, "T/U": ratio(t, u), "T/I": ratio(t, i),
            "T-U": None if None in (t, u) else t - u,
            "T-I": None if None in (t, i) else t - i,
            "I<U": None if None in (i, u) else i < u,
            "T>I": None if None in (t, i) else t > i, "source": trace}


def force(sheet, donor):
    head, row_id, absolute, specific, blocks = FORCE[donor]
    label(sheet[head + "2"], donor)
    label(sheet[row_id + "4"], "Row")
    result = {}
    for key, col, unit in (("specific_tetanus", specific, "Specific tetanus force (mN/mm^2)"),
                           ("absolute_tetanus", absolute, "Tetanus force (mN)")):
        label(sheet[col + "4"], unit)
        values, trace = {}, {}
        for arm, condition, (start, stop) in zip("UIT", FORCE_LABELS, blocks, strict=True):
            label(sheet[f"{head}{start}"], condition)
            label(sheet[f"{row_id}{stop}"], "mean")
            # Row 4 holds headers. Interior blanks do not terminate a condition.
            cells = [sheet[f"{col}{r}"] for r in range(max(5, start + 1), stop)]
            used = {c.coordinate: number(c) for c in cells if number(c) is not None}
            mean_cell = sheet[f"{col}{stop}"]
            cached = number(mean_cell)
            matched = bool(used) and agrees(fmean(used.values()), cached)
            values[arm] = cached if matched else None
            trace[arm] = {"sheet_mean_cell": mean_cell.coordinate, "sheet_mean": cached,
                          "cells_used": list(used), "n": len(used), "mean_agrees": matched}
        result[key] = {"unit": unit.split("(")[1].rstrip(")"), **endpoint(values, trace)}
    return result


def myh(sheet, donor):
    alias = donor.replace("RA", "RAME", 1)
    label(sheet["K1"], "MYH")
    label(sheet["K2"], "Normalized to β-actin")
    col, = [c.column_letter for c in sheet["J33:L33"][0] if c.value == alias]
    start, = [r for r in (14, 17, 20) if sheet[f"I{r}"].value == alias]
    multiplier_cell = sheet[col + "32"]
    scale = number(multiplier_cell)
    values, trace = {}, {}
    for offset, (arm, condition) in enumerate(zip("UIT", BLOT_LABELS, strict=True)):
        r, raw_row = 34 + offset, start + offset
        label(sheet[f"I{r}"], condition)
        label(sheet[f"J{raw_row}"], condition)
        final, raw = sheet[f"{col}{r}"], sheet[f"N{raw_row}"]
        published, combined = number(final), number(raw)
        matched = (combined is not None and scale is not None and scale > 0
                   and agrees(published, combined * scale))
        values[arm] = published if matched else None
        trace[arm] = {"final_cell": final.coordinate, "published": published, "combined_cell": raw.coordinate,
                      "combined": combined, "scale_cell": multiplier_cell.coordinate,
                      "scale": scale, "scale_agrees": matched}
    return {"unit": "scaled MYH / β-actin (arbitrary units)", **endpoint(values, trace)}


def transcripts(sheet, donor):
    # Independently read the three labelled bundle blocks and the authors' summary.
    # A positive donor/gene multiplier cancels between conditions with identical coverage.
    label(sheet["B3"], "2^-ddCq values")
    base, = [c.column for c in sheet[5] if str(c.value).strip() == donor]
    summary_donor = sheet.cell(30, base + 4)
    label(summary_donor, ("RAME107" if donor == "RA107" else donor) + " average")
    result = {}
    for offset, gene in enumerate(("IFN", "IL-1beta", "IL-6", "TNF"), 1):
        raw_col, norm_col = base + offset, base + offset + 4
        label(sheet.cell(30, norm_col), "Norm " + gene)
        means, scaled, trace = {}, {}, {}
        for arm, condition, skip, summary in zip("UIT", RNA_LABELS, (2, 3, 6), (31, 32, 35), strict=True):
            used, excluded = {}, []
            for bundle, top in enumerate((5, 13, 21), 1):
                label(sheet.cell(top, base), donor)
                label(sheet.cell(top, base + 1), f"bundle {bundle}")
                label(sheet.cell(top + 1, raw_col), gene)
                label(sheet.cell(top + skip, base), condition)
                cell = sheet.cell(top + skip, raw_col)
                value = number(cell)
                if value is not None and value > 0:
                    used[cell.coordinate] = value
                else:
                    excluded.append(cell.coordinate)
            means[arm] = fmean(used.values()) if used else None
            label(sheet.cell(summary, base + 4), condition)
            cached = sheet.cell(summary, norm_col)
            scaled[arm] = number(cached)
            trace[arm] = {"n": len(used), "cells_used": list(used), "excluded_cells": excluded,
                          "published_scaled_mean_cell": cached.coordinate}
        record = endpoint(means, trace)
        for ref in "UI":
            published = ratio(scaled["T"], scaled[ref])
            comparable = all(trace[a]["n"] == 3 for a in ("T", ref)) and published is not None
            record[f"published_T/{ref}"] = published
            record[f"T/{ref}_agrees"] = agrees(record[f"T/{ref}"], published) if comparable else None
        result[gene] = record
    return result


def verify():
    path = on_nas(ARCHIVE)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise ValueError(f"Source SHA-256 mismatch at {path}")
    with ZipFile(BytesIO(source)) as archive:
        book = load_workbook(BytesIO(archive.read(MEMBER)), data_only=True)
    donors, counterexamples = {}, []
    for donor in FORCE:
        data = force(book[FIG6], donor)
        data["MYH"] = myh(book[FIG7], donor)
        primary = (data["specific_tetanus"], data["MYH"])
        ratios = [item["T/U"] for item in primary]
        if any(r is not None and r < 1 for r in ratios):
            counterexamples.append(donor)
        limiting = min(ratios) if None not in ratios else None
        increases = [item["T>I"] for item in primary]
        data.update(limiting_ratio=limiting, joint_100=None if limiting is None else limiting >= 1,
                    joint_90=None if limiting is None else limiting >= 0.9,
                    both_increased=None if None in increases else all(increases))
        # A missing transcript sheet or an unrecognised RNA label affects only this diagnostic.
        try:
            data["transcripts"] = transcripts(book[FIG8], donor)
        except (KeyError, ValueError) as exc:
            data["transcripts"] = {"error": str(exc)}
        donors[donor] = data
    book.close()
    complete = all(d["joint_100"] is not None for d in donors.values())
    counts = {k: sum(d[k] for d in donors.values()) if complete else None for k in ("joint_100", "joint_90")}
    verdict = ("NEGATIVE" if counterexamples else "POSITIVE") if complete else "UNINTERPRETABLE"
    return {"registration": "7454bf5", "archive_sha256": SHA256, "member": MEMBER,
            "sheets": [FIG6, FIG7, FIG8], "donors": donors, "counts": counts,
            "verified_counterexamples": counterexamples, "verdict": verdict}


def on_nas(path):
    path = path.resolve(strict=True)
    mount = subprocess.check_output(["findmnt", "-nro", "TARGET,FSTYPE", "-t", "cifs", "-T", path], text=True)
    if not path.is_relative_to(NAS) or mount.split() != [str(NAS), "cifs"]:
        raise ValueError(f"Expected the mounted NAS at {path}")
    return path


def main():
    output = Path(os.environ["BUNDLE184_OUTPUT"]).resolve()
    if not output.exists():
        on_nas(output.parent)
        output.mkdir()
    output = on_nas(output)
    if any(output.iterdir()):
        raise FileExistsError(f"Expected a fresh verification directory: {output}")
    try:
        result = verify()
    except Exception as exc:
        result = {"registration": "7454bf5", "verdict": "UNINTERPRETABLE",
                  "error": f"{type(exc).__name__}: {exc}"}
    payload = json.dumps({"exp_184_verification": result}, allow_nan=False)
    pending = output / ".results.json.tmp"
    with pending.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(output / "results.json")
    print(payload)
    return int(result["verdict"] == "UNINTERPRETABLE")


if __name__ == "__main__":
    raise SystemExit(main())
