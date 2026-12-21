"""Independent deterministic reader of the Pavia release."""

import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from io import BytesIO
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import openpyxl
from openpyxl.utils import column_index_from_string


BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
DOCX_SHA = "1097c5bb8327f545b2b977b0a526556ecef9c6e4cf0ef9e74baa7cd02fd5970c"
XLSX_SHA = "c692b29ead644202ec8d1e3e18bd60666bce2e1053c9ae93b672c384e94d87a4"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# Offsets are zero-based and checked against the native column headings.
HEADERS = {
    1: {0: "Patient, sex", 3: "Age at ERT start (disease duration at start ERT)"},
    3: {0: "Pt, sex, motor/ respiratory function at baseline", 1: "ERT start (year)",
        3: "MWT T0 (meters)"},
    4: {0: "Pt", 1: "ERT start (year)", 2: "MWT T0 (m)", 3: "MWT T1 (m)",
        5: "MWT T3 (m)", 6: "MWT T6 (m)", 8: "MWT T8/9 (m)", 9: "MWT T11/12 (m)"},
}
FIELDS = {"A": "sex", "AT": "6MWT T0 metres", "M": "AgeERTStart", "J": "ERT",
          "CT": "MRI Ant T0", "CU": "MRI Med T0", "CV": "MRI post T0"}


def on_nas(path):
    path = path.resolve(strict=True)
    mount = subprocess.check_output(
        ["findmnt", "-nro", "TARGET,FSTYPE", "-t", "cifs", "-T", path], text=True)
    if not path.is_relative_to(NAS) or mount.split() != [str(NAS), "cifs"]:
        raise ValueError(f"Expected the mounted NAS at {path}")
    return path


def pinned(path, expected):
    data = on_nas(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return BytesIO(data)


def number(value):
    # Full cell only. A dash, nonambulation label or annotated grade is not zero.
    text = str(value).strip()
    if re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", text):
        return Decimal(text.replace(",", "."))
    return None


def supplement(stream):
    with ZipFile(stream) as source:
        tables = ET.fromstring(source.read("word/document.xml")).findall(f".//{W}tbl")
    result = {}
    for table, headers in HEADERS.items():
        people = defaultdict(list)
        for row_no, row in enumerate(tables[table - 1].findall(W + "tr"), 1):
            cells = row.findall(W + "tc")
            fields = {}
            for col in headers:
                paragraphs = ("".join(t.text or "" for t in p.iter(W + "t"))
                              for p in cells[col].findall(W + "p"))
                fields[col] = " ".join(" ".join(paragraphs).split())
            if row_no == 1:
                if fields != headers:
                    raise ValueError(f"Unexpected S{table} headings: {fields}")
                continue
            # S3 has '10 F' as well as '6, F #'. Family and severity marks are footnotes.
            pattern = r"(\d+)" if table == 4 else r"(\d+)(?:\s*,?\s*([MF]))?[\s°*#,]*"
            match = re.fullmatch(pattern, fields[0])
            if not match:
                raise ValueError(f"Unresolved Pt identifier at S{table} row {row_no}")
            people[int(match[1])].append({
                **fields, "row": row_no, "sex": match[2] if table != 4 else None})
        result[table] = people
    return result


def workbook(stream):
    book = openpyxl.load_workbook(stream, read_only=True, data_only=False)
    try:
        rows = book["data"].values
        header = next(rows)
        columns = {k: column_index_from_string(k) - 1 for k in FIELDS}
        if any(str(header[i]).strip() != FIELDS[k] for k, i in columns.items()):
            raise ValueError("Unexpected data worksheet headings")
        return {row: {k: values[i] for k, i in columns.items()}
                for row, values in enumerate(rows, 2) if any(v is not None for v in values)}
    finally:
        book.close()


def roster(tables, sheet):
    by_key = defaultdict(list)
    for row, cells in sheet.items():
        sex = {1: "M", 2: "F"}.get(number(cells["A"]))
        walk = number(cells["AT"])
        if sex and walk is not None:
            by_key[sex, walk].append(row)

    people, claimants = [], defaultdict(list)
    for pt in sorted(tables[4]):
        reasons, records, locations = [], {}, {}
        for table in HEADERS:
            matches = tables[table].get(pt, [])
            records[table] = matches[0] if len(matches) == 1 else {}
            locations[f"S{table}"] = [r["row"] for r in matches]
            if len(matches) != 1:
                reasons.append(f"S{table}_" + ("duplicate_Pt" if matches else "missing_Pt"))
        s1, s3, s4 = (records[i] for i in (1, 3, 4))
        sex, s1_sex = s3.get("sex"), s1.get("sex")
        age = number(s1.get(3, "").partition("(")[0])
        t0, t6, baseline = number(s4.get(2)), number(s4.get(6)), number(s3.get(3))
        year3, year4 = number(s3.get(1)), number(s4.get(1))
        if not sex:
            reasons.append("S3_missing_sex")
        if sex and s1_sex and sex != s1_sex:
            reasons.append("S1_S3_sex_conflict")
        if year3 is not None and year4 is not None and year3 != year4:
            reasons.append("S3_S4_ERT_year_conflict")
        if baseline is None or t0 is None:
            reasons.append("S3_S4_baseline_missing")
        elif baseline != t0:
            reasons.append("S3_S4_baseline_conflict")
        if age is None:
            reasons.append("S1_ERT_age_missing")
        # Build the reverse index before age, ERT, MRI or follow-up filtering.
        candidates = []
        if sex and t0 is not None and baseline == t0:
            candidates = by_key[sex, t0]
            if not candidates:
                reasons.append("no_workbook_sex_walk_match")
            elif len(candidates) > 1:
                reasons.append("multiple_workbook_sex_walk_matches")
            for row in candidates:
                claimants[row].append(pt)
        people.append(dict(pt=pt, source_rows=locations, s1_sex=s1_sex, s3_sex=sex,
                           s1_ert_age=age, s3_ert_year=year3, s4_ert_year=year4,
                           s3_baseline_m=baseline, t0_m=t0, t6_m=t6, t6_cell=s4.get(6),
                           candidate_rows=candidates, reasons=reasons))

    for p in people:
        reasons, candidates = p["reasons"], p["candidate_rows"]
        if any(len(claimants[r]) != 1 for r in candidates):
            reasons.append("workbook_row_claimed_by_multiple_Pt")
        row = candidates[0] if len(candidates) == 1 else None
        cells = sheet.get(row, {})
        age, ert = number(cells.get("M")), number(cells.get("J"))
        if row is not None:
            if age is None:
                reasons.append("workbook_ERT_age_missing")
            elif p["s1_ert_age"] is not None and age != p["s1_ert_age"]:
                reasons.append("S1_workbook_ERT_age_conflict")
            if ert != 1:
                reasons.append("workbook_ERT_missing" if ert is None else "workbook_ERT_not_1")
        p.update(candidate_sex_code=number(cells.get("A")), candidate_t0_m=number(cells.get("AT")),
                 candidate_ert_code=ert, candidate_ert_age=age,
                 qualified_workbook_row=row if not reasons else None)
        grades = {k: cells.get(k) for k in ("CT", "CU", "CV")}
        scores = [number(v) for v in grades.values()]
        score = None
        if p["qualified_workbook_row"] is not None:
            if None in scores:
                reasons.extend(f"{k}_missing_or_nonnumeric" for k, v in grades.items()
                               if number(v) is None)
            else:
                score = sum(scores)
        t0, t6 = p["t0_m"], p["t6_m"]
        if t0 is None or t0 <= 0:
            reasons.append("T0_missing_or_nonpositive")
        if t6 is None or t6 < 0:
            reasons.append("T6_unmeasured_or_invalid")
        loss = t0 - t6 if t0 is not None and t0 > 0 and t6 is not None and t6 >= 0 else None
        p.update(candidate_regional_grades=grades, mri_score=score, loss_m=loss,
                 loss_gt_30_m=None if loss is None else loss > 30,
                 loss_gt_10_percent=None if loss is None else 10 * loss > t0,
                 decline=None if loss is None else loss > 30 or 10 * loss > t0,
                 included=not reasons)
    return people


def comparison(people):
    positive = [p for p in people if p["decline"]]
    negative = [p for p in people if not p["decline"]]
    pairs = len(positive) * len(negative)
    result = dict(decline_pt=[p["pt"] for p in positive], other_pt=[p["pt"] for p in negative],
                  n_decline=len(positive), n_other=len(negative), cross_class_pairs=pairs)
    credits = {}
    for name, key, direction in (("mri", "mri_score", 1), ("shorter_walk", "t0_m", -1)):
        counts = Counter()
        for a, b in product(positive, negative):
            delta = (a[key] - b[key]) * direction
            counts[(delta > 0) - (delta < 0)] += 1
        credits[name] = 2 * counts[1] + counts[0]
        result[name] = dict(concordant=counts[1], tied=counts[0], reversed=counts[-1],
                            auc=credits[name] / (2 * pairs) if pairs else None)
    # Twice the constant score's pair credit equals the number of pairs.
    margin = credits["mri"] - max(pairs, credits["shorter_walk"])
    # This arithmetic comparison remains descriptive below the registered class minimum.
    conditional = ("POSITIVE" if margin > 0 else "NEGATIVE") if pairs else None
    sufficient = min(len(positive), len(negative)) >= 2
    result.update(constant_reference_auc=0.5,
                  mri_minus_constant=(credits["mri"] - pairs) / (2 * pairs) if pairs else None,
                  mri_minus_shorter_walk=(credits["mri"] - credits["shorter_walk"]) / (2 * pairs)
                  if pairs else None, margin_half_pairs=margin if pairs else None,
                  margin_vs_stronger_reference=margin / (2 * pairs) if pairs else None,
                  conditional_verdict=conditional, meets_class_minimum=sufficient,
                  verdict=conditional if sufficient else "INCONCLUSIVE")
    return result


def verify():
    docx = Path(os.environ.get("PAVIA_DOCX", BATCH / "storage/DataSheet1.docx"))
    xlsx = BATCH.parent / "batch_182/storage/sources/pavia_pompe_5814909.xlsx"
    tables = supplement(pinned(docx, DOCX_SHA))
    sheet = workbook(pinned(xlsx, XLSX_SHA))
    people = roster(tables, sheet)
    kept = [p for p in people if p["included"]]
    excluded = [p for p in people if not p["included"]]
    s4 = [rows[0] for rows in tables[4].values() if len(rows) == 1]
    visits = {HEADERS[4][col]: sum(v is not None and v >= 0 for v in
                                   (number(row[col]) for row in s4)) for col in (2, 3, 5, 6, 8, 9)}
    omissions = [{"omitted_pt": p["pt"], **comparison([q for q in kept if q["pt"] != p["pt"]])}
                 for p in kept]
    margins = [o["margin_vs_stronger_reference"] for o in omissions if o["cross_class_pairs"]]
    return dict(registration="e5fe7f2", reader="independent", unit="numbered S4 participant",
                sources={"DataSheet1.docx": DOCX_SHA, xlsx.name: XLSX_SHA},
                versions={"python": sys.version.split()[0], "openpyxl": openpyxl.__version__},
                crosswalk="Conditional on accurate recording of baseline linkage fields.",
                coverage=dict(numbered_pt={f"S{k}": sorted(t) for k, t in tables.items()},
                              workbook_participant_rows=sorted(sheet), n_workbook=len(sheet),
                              measured_walk_n_by_visit=visits,
                              n_qualified_links=sum(p["qualified_workbook_row"] is not None for p in people),
                              n_s4=len(people), n_included=len(kept), n_excluded=len(excluded)),
                measurement_notes="Force units (newtons) come from supplementary Figure 2A. "
                "Workbook BV–BY walking codes lack a decoding key. Last MRI has no common dated visit.",
                participants=people, excluded_pt=[p["pt"] for p in excluded],
                exclusions_by_reason=Counter(k for p in excluded for k in p["reasons"]),
                primary=comparison(kept), leave_one_out=omissions,
                leave_one_out_margin_range=[min(margins), max(margins)] if margins else None)


def json_number(value):
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def main():
    output = Path(os.environ["PAVIA_OUTPUT"])
    if not output.is_absolute():
        raise ValueError("PAVIA_OUTPUT must be absolute")
    output = on_nas(output)
    if any(output.iterdir()):
        raise ValueError("PAVIA_OUTPUT must be an empty attempt directory")
    result = verify()
    pending = output / ".results.json.tmp"
    stream = pending.open("x", encoding="utf-8")
    try:
        with stream:
            if any(path != pending for path in output.iterdir()):
                raise FileExistsError("Attempt directory is no longer empty")
            json.dump({"exp_183_pavia": result}, stream, default=json_number,
                      allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(output / "results.json")
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
    print(f"Independent exp_183_pavia verification completed: {output / 'results.json'}")


if __name__ == "__main__":
    main()
