"""Finite Pavia cohort tabulation. All analysis choices are frozen.

Run through the project dispatcher on local CPU with PAVIA_OUTPUT set to an
absolute, empty attempt directory on the mounted NAS. PAVIA_DOCX may select a
different path, but cannot change the registered bytes required for analysis.
"""

import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import openpyxl
from openpyxl.utils import get_column_letter


EXP = "exp_183_pavia"
BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
DOCX = BATCH / "storage/DataSheet1.docx"
XLSX = BATCH.parent / "batch_182/storage/sources/pavia_pompe_5814909.xlsx"
HASHES = {
    "docx": "1097c5bb8327f545b2b977b0a526556ecef9c6e4cf0ef9e74baa7cd02fd5970c",
    "xlsx": "c692b29ead644202ec8d1e3e18bd60666bce2e1053c9ae93b672c384e94d87a4",
}
WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
NUMBER = r"[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)"
MISSING = {"", "-", "–", "—"}
# brief.md, MEASUREMENT and EFFECTIVE N PER CELL; no learned parameters.
LOSS_METRES = Decimal("30")
LOSS_PROPORTION = Decimal("0.10")
MIN_PER_CLASS = 2
MRI = ("CT", "CU", "CV")
SEX = {Decimal(1): "M", Decimal(2): "F"}  # workbook legend!B2
ERT = Decimal(1)  # legend!B11: 1 yes, 0 no, 2 very severe

# Bind the clinical columns to the source's own labels, including its spelling.
WORD_HEADERS = {
    "S1": ("Patient, sex", "ERT duration (y)", "Age at symptom onset",
           "Age at ERT start (disease duration at start ERT)", "Actual age/age of death#",
           "Walton score at the start of ERT", "Respiratory support at the start of ERT",
           "Walking support at the start of ERT"),
    "S3": ("Pt, sex, motor/ respiratory function at baseline", "ERT start (year)",
           "MWT T0 %", "MWT T0 (meters)", "FVC upright T0 %", "FVC upright T0 (liters)",
           "Outcome/event during ERT and timing (year)"),
    "S4": ("Pt", "ERT start (year)", "MWT T0 (m)", "MWT T1 (m)", "MWT T3 (m)",
           "MWT T6 (m)", "MWT T8/9 (m)", "MWT T11/12 (m)", "Final MWT (m, year)"),
}
XLSX_KEYS = {"A": "sex", "J": "ERT", "M": "AgeERTStart", "AT": "6MWT T0 metres",
             "CT": "MRI Ant T0", "CU": "MRI Med T0", "CV": "MRI post T0"}


def output_directory():
    mounts = subprocess.check_output(
        ["findmnt", "-rn", "-t", "cifs", "-M", str(NAS), "-o", "TARGET"], text=True
    ).splitlines()
    if str(NAS) not in mounts:
        raise ValueError("The CIFS NAS is required")
    requested = Path(os.environ["PAVIA_OUTPUT"])
    out = requested.resolve()
    if not requested.is_absolute() or out == NAS or not out.is_relative_to(NAS):
        raise ValueError("PAVIA_OUTPUT must be an absolute directory under the NAS")
    # Check the effective mount too, before creating anything under a nested mount.
    parent = next(p for p in (out, *out.parents) if p.exists())
    target = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(parent), "-t", "cifs", "-o", "TARGET"], text=True
    ).strip()
    if target != str(NAS):
        raise ValueError("PAVIA_OUTPUT must use the configured NAS mount")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("PAVIA_OUTPUT must be empty")
    return out


def source_bytes(path, source, provenance):
    real = path.resolve(strict=True)
    if not real.is_relative_to(NAS):
        raise ValueError(f"{source} input must be on the NAS")
    data = real.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    provenance.update(resolved_path=str(real), sha256=digest, bytes=len(data))
    if digest != HASHES[source]:
        raise ValueError(f"{source} SHA-256 differs from brief.md")
    return data


def number(value):
    """Accept a whole numeric literal only. Never extract a number from a narrative."""
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, str) and re.fullmatch(NUMBER, value.strip()):
        return Decimal(value.strip().replace(",", "."))
    return None


def missing(value):
    return value is None or (isinstance(value, str) and value.strip() in MISSING)


def text(element):
    return " ".join("".join(node.text or "" for node in p.iter(WORD + "t"))
                    for p in element.iter(WORD + "p"))


def normalized(value):
    return " ".join(value.split())


def pt_and_sex(label, table):
    if table == "S4":
        return (int(label), None) if re.fullmatch(r"[1-9][0-9]*", label) else (None, None)
    # Sex belongs to the leading ID cell. °, # and * annotate relatives or aids.
    match = re.fullmatch(r"([1-9][0-9]*)(?=[\s,]|$)[\s,]*(.*)", label)
    if not match:
        return None, None
    suffix = re.fullmatch(r"([MF])[\s°#*,]*", match[2])
    return int(match[1]), suffix[1] if suffix else None


def ert_age(value):
    # S1's parenthesis contains duration, even in cells of the form '- (duration)'.
    match = re.fullmatch(rf"({NUMBER})(?:\s*\(\s*{NUMBER}\s*\))?", value)
    return number(match[1]) if match else None


def read_docx(data):
    with ZipFile(BytesIO(data)) as archive:
        body = ET.fromstring(archive.read("word/document.xml")).find(WORD + "body")
    tables = {}
    label = None
    for element in body:
        if element.tag == WORD + "p":
            heading = re.match(r"Supplementary Table (\d+)\s*:", normalized(text(element)))
            if heading:
                label = "S" + heading[1]
        elif element.tag == WORD + "tbl":
            if label in WORD_HEADERS:
                if label in tables:
                    raise ValueError(f"Duplicate {label} caption/table")
                native = element.findall(WORD + "tr")
                headers = [normalized(text(c)) for c in native[0].findall(WORD + "tc")]
                required = WORD_HEADERS[label]
                if any(headers.count(h) != 1 for h in required):
                    raise ValueError(f"{label} clinical headers missing or ambiguous: {headers}")
                columns = {h: headers.index(h) for h in required}
                rows = []
                for row_no, tr in enumerate(native[1:], 2):
                    cells = tr.findall(WORD + "tc")
                    if len(cells) != len(headers):
                        raise ValueError(f"{label} row {row_no} has an unexpected layout")
                    values = {h: normalized(text(cells[i])) for h, i in columns.items()}
                    pt, sex = pt_and_sex(values[required[0]], label)
                    rows.append({"row": row_no, "pt": pt, "sex": sex, "fields": values})
                tables[label] = rows
            label = None
    if tables.keys() != WORD_HEADERS.keys():
        raise ValueError("Required S1, S3 or S4 table missing")
    if not tables["S4"] or len(tables["S4"]) > 12:
        raise ValueError("S4 roster outside the registered size")
    return tables


def read_xlsx(data):
    book = openpyxl.load_workbook(BytesIO(data), read_only=True, data_only=False)
    try:
        sheet = book["data"]
        legend = {str(a).strip(): str(b).strip() for a, b in book["legend"].values if b}
        # openpyxl resolves the sheet and cell types. Read original XML literals
        # for numeric cells to avoid binary rounding or Excel display rounding.
        with ZipFile(BytesIO(data)) as archive:
            xml = ET.fromstring(archive.read(sheet._worksheet_path))
        literals = {c.get("r"): c.findtext(SHEET + "v") for c in xml.iter(SHEET + "c")
                    if c.get("t", "n") == "n" and c.find(SHEET + "v") is not None}
        source = iter(sheet.rows)
        headers = {get_column_letter(i): (c.value or "").strip()
                   for i, c in enumerate(next(source), 1)}
        if any(headers.get(col) != name for col, name in XLSX_KEYS.items()):
            raise ValueError("Workbook key or baseline MRI headers differ from registration")
        rows = {}
        blank_rows = []
        for n, cells in enumerate(source, 2):
            values = {}
            for col, cell in zip(headers, cells, strict=True):
                value = cell.value
                if value is not None and cell.data_type == "n":
                    value = Decimal(literals[cell.coordinate])
                values[col] = value
            if all(missing(v) for v in values.values()):
                blank_rows.append(n)
            else:
                # No filter on sex, ERT, age, follow-up, or completeness here.
                rows[n] = values
        if not rows:
            raise ValueError("Empty workbook roster")
        return headers, rows, blank_rows, legend
    finally:
        book.close()


def field_counts(values):
    vals = list(values)
    n_blank = sum(missing(v) for v in vals)
    numeric = [n for v in vals if (n := number(v)) is not None]
    return {"n": len(vals), "missing": n_blank, "present": len(vals) - n_blank,
            "numeric": len(numeric), "numeric_zero": numeric.count(0),
            "other_present": len(vals) - n_blank - len(numeric)}


def group_by(records, key):
    result = defaultdict(list)
    for record in records:
        result[key(record)].append(record)
    return result


def docx_coverage(tables):
    enrollment = {r["pt"] for r in tables["S4"] if r["pt"] is not None}
    report = {}
    for name, rows in tables.items():
        groups = {"all": rows, "in_S4": [r for r in rows if r["pt"] in enrollment],
                  "outside_S4": [r for r in rows if r["pt"] not in enrollment]}
        entry = {}
        for scope, members in groups.items():
            fields = {h: field_counts(r["fields"][h] for r in members)
                      for h in WORD_HEADERS[name][1:]}
            if name == "S1":
                fields["parsed age at ERT start (years)"] = field_counts(
                    ert_age(r["fields"][WORD_HEADERS["S1"][3]]) for r in members)
            if name == "S4":
                # Final is a distance paired with its own visit year, outside T6.
                final = [re.fullmatch(rf"({NUMBER})\s*\(T([0-9]+)\)",
                                      r["fields"]["Final MWT (m, year)"]) for r in members]
                fields["final measured metres"] = field_counts(m[1] if m else None for m in final)
                fields["final follow-up years"] = dict(Counter(m[2] for m in final if m))
            entry[scope] = {"n_rows": len(members), "published_pts": [r["pt"] for r in members],
                            "fields": fields}
        report[name] = entry
    return report


def workbook_coverage(headers, rows, blank_rows, legend):
    def inventory(members):
        return {c: field_counts(r[c] for r in members) for c in headers}

    by_ert = group_by(rows.values(), lambda r: "missing" if missing(r["J"]) else str(r["J"]))
    return {"n_participants": len(rows), "worksheet_rows": list(rows),
            "ignored_empty_or_formatting_rows": blank_rows, "headers": headers, "legend": legend,
            "all_participants": inventory(rows.values()),
            "by_workbook_ERT_code": {k: {"n": len(v), "fields": inventory(v)}
                                     for k, v in by_ert.items()},
            "measurement_notes": [
                "A is sex, J is ERT code, M is age at ERT start in years, AT is baseline walk in metres. N is baseline percent predicted.",
                "CT/CU/CV are anterior/medial/posterior baseline regional Mercuri scores; CW/CX/CY refer to the last scan. Individual scan dates and a common last-scan year are unavailable.",
                "CZ/DA/DB are knee extensors (unlabelled/T1/T15); DC/DD/DE are medial thigh (unlabelled/T6/T15); DF/DG/DH are posterior thigh (T0/T6/T15). Figure 2A gives newtons and labels the intermediate force visit T1 for all regions; workbook force headers omit units. Individual alignment is unknown.",
                "BV combines T1–T3; BW/BX/BY label T9/T12/T15. Units and category decoding are unspecified. AU responder codes apply only to AU. Only S4 supplies the primary T6 metres.",
                "B/C refer to motor or respiratory worsening and time in years; C is not a scan or force visit. S1 legend numbering of severe exclusions differs from the numbered tables. S4 defines the longitudinal roster.",
            ]}


def unique_table_row(index, table, pt, reasons):
    entries = index.get(pt, []) if pt is not None else []
    if len(entries) == 1:
        return entries[0]
    reasons.append(f"{table}_Pt_" + ("duplicated" if entries else "missing"))
    return None


def index_publication(tables, workbook):
    """Build *all* forward and reverse edges before any eligibility exclusions."""
    workbook_keys = defaultdict(list)
    for n, row in workbook.items():
        sex, metres = SEX.get(number(row["A"])), number(row["AT"])
        if sex is not None and metres is not None:
            workbook_keys[sex, metres].append(n)
    numbered = {t: group_by(rows, lambda r: r["pt"]) for t, rows in tables.items()}
    candidates = []
    reverse = defaultdict(list)
    for s4 in tables["S4"]:
        pt, reasons = s4["pt"], []
        if pt is None:
            reasons.append("S4_Pt_missing_or_invalid")
        elif len(numbered["S4"][pt]) != 1:
            reasons.append("S4_Pt_duplicated")
        s3 = unique_table_row(numbered["S3"], "S3", pt, reasons)
        s1 = unique_table_row(numbered["S1"], "S1", pt, reasons)
        f3 = s3["fields"] if s3 else {}
        f1 = s1["fields"] if s1 else {}
        f4 = s4["fields"]
        sex3, sex1 = s3["sex"] if s3 else None, s1["sex"] if s1 else None
        baseline = number(f4["MWT T0 (m)"])
        baseline3 = number(f3.get("MWT T0 (meters)"))
        age_text = f1.get(WORD_HEADERS["S1"][3], "")
        year3, year4 = f3.get("ERT start (year)"), f4["ERT start (year)"]
        possible = workbook_keys.get((sex3, baseline), [])
        for n in possible:
            reverse[n].append(s4["row"])
        if s3 and sex3 is None:
            reasons.append("S3_sex_missing_or_invalid")
        if s1 and not sex1 and re.search(r"[A-Za-z]", f1[WORD_HEADERS["S1"][0]]):
            reasons.append("S1_sex_uninterpretable")
        if sex1 and sex3 and sex1 != sex3:
            reasons.append("S1_S3_sex_conflict")
        if s3 and baseline3 is None:
            reasons.append("S3_baseline_missing_or_nonmeasurement")
        if baseline is None:
            reasons.append("S4_baseline_missing_or_nonmeasurement")
        if baseline is not None and baseline3 is not None and baseline != baseline3:
            reasons.append("S3_S4_baseline_conflict")
        if not missing(year3) and not missing(year4):
            if number(year3) is None or number(year4) is None:
                reasons.append("ERT_start_year_uninterpretable")
            elif number(year3) != number(year4):
                reasons.append("S3_S4_ERT_start_year_conflict")
        if s1 and ert_age(age_text) is None:
            reasons.append("S1_ERT_start_age_missing_or_uninterpretable")
        if sex3 and baseline is not None and not possible:
            reasons.append("workbook_sex_baseline_unmatched")
        if len(possible) > 1:
            reasons.append("workbook_sex_baseline_ambiguous")
        candidates.append({"pt": pt, "S4_row": s4["row"], "S1_rows": [r["row"] for r in numbered["S1"].get(pt, [])],
                           "S3_rows": [r["row"] for r in numbered["S3"].get(pt, [])],
                           "S1_sex": sex1, "S3_sex": sex3, "S1_ERT_start_age_raw": age_text,
                           "S1_ERT_start_age": ert_age(age_text), "S3_ERT_start_year": year3,
                           "S4_ERT_start_year": year4, "S3_T0_raw": f3.get("MWT T0 (meters)"),
                           "S3_T0_m": baseline3, "S4_T0_raw": f4["MWT T0 (m)"], "T0_m": baseline,
                           "S4_T6_raw": f4["MWT T6 (m)"], "T6_m": number(f4["MWT T6 (m)"]),
                           "candidate_workbook_rows": possible, "exclusion_reasons": reasons})
    return candidates, reverse


def qualify_records(tables, workbook):
    candidates, reverse = index_publication(tables, workbook)
    for p in candidates:
        reasons = p["exclusion_reasons"]
        possible = p["candidate_workbook_rows"]
        p["reused_candidate_rows"] = [n for n in possible if len(reverse[n]) > 1]
        if p["reused_candidate_rows"]:
            reasons.append("workbook_candidate_reused")
        n = possible[0] if len(possible) == 1 and not p["reused_candidate_rows"] else None
        p.update(unique_candidate_row=n, qualified_workbook_row=None, workbook_ERT_code=None,
                 workbook_ERT_start_age=None, MRI_components=None, MRI_sum=None)
        if n is not None:
            row = workbook[n]
            p.update(workbook_ERT_code=row["J"], workbook_ERT_start_age=row["M"])
            if number(row["M"]) is None:
                reasons.append("workbook_ERT_start_age_missing_or_uninterpretable")
            elif p["S1_ERT_start_age"] is not None and p["S1_ERT_start_age"] != number(row["M"]):
                reasons.append("S1_workbook_ERT_start_age_conflict")
            if number(row["J"]) is None:
                reasons.append("workbook_ERT_missing_or_uninterpretable")
            elif number(row["J"]) != ERT:
                reasons.append("workbook_ERT_conflicts_with_S4_treated_cohort")
            if not reasons:
                p["qualified_workbook_row"] = n
                p["MRI_components"] = {c: row[c] for c in MRI}
                grades = [number(row[c]) for c in MRI]
                for c, grade in zip(MRI, grades):
                    if grade is None or grade < 0:
                        issue = "missing" if missing(row[c]) else "uninterpretable"
                        reasons.append(f"{c}_baseline_MRI_{issue}")
                if not reasons:
                    p["MRI_sum"] = sum(grades)
        t0, t6 = p["T0_m"], p["T6_m"]
        p.update(change_T6_minus_T0_m=None, loss_m=None, loss_gt_30m=None,
                 loss_gt_10pct=None, decline=None)
        if t0 is not None and t0 <= 0:
            reasons.append("S4_baseline_nonpositive")
        if t6 is None or t6 < 0:
            reasons.append("S4_T6_missing_or_nonmeasurement")
        if t0 is not None and t0 > 0 and t6 is not None and t6 >= 0:
            loss = t0 - t6
            absolute = loss > LOSS_METRES
            relative = loss > LOSS_PROPORTION * t0
            p.update(change_T6_minus_T0_m=-loss, loss_m=loss, loss_gt_30m=absolute,
                     loss_gt_10pct=relative, decline=absolute or relative)
        p["included"] = not reasons
    ledger = []
    s4_by_row = {p["S4_row"]: p for p in candidates}
    for n, row in workbook.items():
        proposers = [s4_by_row[i] for i in reverse.get(n, [])]
        if not proposers:
            reasons = []
            if number(row["A"]) not in SEX:
                reasons.append("workbook_sex_missing_or_unknown")
            if number(row["AT"]) is None:
                reasons.append("workbook_T0_missing_or_nonmeasurement")
            reasons = reasons or ["no_S4_candidate_with_this_sex_and_T0"]
        else:
            reasons = sorted({reason for p in proposers for reason in p["exclusion_reasons"]})
        ledger.append({"worksheet_row": n, "sex_code": row["A"], "baseline_m": row["AT"],
                       "ERT_code": row["J"], "ERT_start_age": row["M"],
                       "candidate_Pts": [p["pt"] for p in proposers],
                       "candidate_S4_rows": [p["S4_row"] for p in proposers],
                       "included": any(p["included"] for p in proposers), "reasons": reasons})
    return candidates, ledger


def pair_counts(pairs, field, shorter=False):
    concordant = tied = reversed_pairs = 0
    for decline, other in pairs:
        a, b = decline[field], other[field]
        if a == b:
            tied += 1
        elif (a < b if shorter else a > b):
            concordant += 1
        else:
            reversed_pairs += 1
    return {"concordant": concordant, "tied": tied, "reversed": reversed_pairs}


def enumerate_ranks(people):
    decliners = [p for p in people if p["decline"]]
    others = [p for p in people if not p["decline"]]
    pairs = list(product(decliners, others))
    n = len(pairs)
    counts = {"MRI": pair_counts(pairs, "MRI_sum"),
              "shorter_baseline_walk": pair_counts(pairs, "T0_m", shorter=True),
              "constant": {"concordant": 0, "tied": n, "reversed": 0}}
    aucs = {}
    for name, c in counts.items():
        numerator = 2 * c["concordant"] + c["tied"]
        aucs[name] = Fraction(numerator, 2 * n) if n else None
        c.update(half_pair_credits=numerator, AUC=aucs[name])
    result = {"n_decline": len(decliners), "n_other": len(others), "n_pairs": n,
              "rankings": counts, "half_pair_AUC_increment": Fraction(1, 2*n) if n else None,
              "MRI_minus_constant": None, "MRI_minus_walk": None,
              "stronger_reference_AUC": None, "MRI_minus_stronger_reference": None}
    if n:
        reference = max(aucs["constant"], aucs["shorter_baseline_walk"])
        result.update(MRI_minus_constant=aucs["MRI"] - aucs["constant"],
                      MRI_minus_walk=aucs["MRI"] - aucs["shorter_baseline_walk"],
                      stronger_reference_AUC=reference, MRI_minus_stronger_reference=aucs["MRI"] - reference)
    return result


def primary_analysis(participants):
    people = [p for p in participants if p["included"]]
    ranks = enumerate_ranks(people)
    margin = ranks["MRI_minus_stronger_reference"]
    adequate = min(ranks["n_decline"], ranks["n_other"]) >= MIN_PER_CLASS
    scenario, verdict = "UNINTERPRETABLE", "INCONCLUSIVE"
    if adequate:
        if margin >= ranks["half_pair_AUC_increment"]:
            scenario, verdict = "POSITIVE", "SUPPORTS_H183A_ON_MEASURED_ROSTER"
        else:
            scenario, verdict = "NEGATIVE", "REFUTES_H183A_ON_MEASURED_ROSTER"
    deletions, margins = [], []
    for p in people:
        deletion = enumerate_ranks([r for r in people if r["pt"] != p["pt"]])
        delta = deletion["MRI_minus_stronger_reference"]
        change = None
        sign_changed = None
        if delta is not None:
            margins.append(delta)
            change = delta - margin
            sign_changed = ((delta > 0) - (delta < 0)) != ((margin > 0) - (margin < 0))
        deletions.append({"omitted_pt": p["pt"], **deletion, "change_in_margin": change,
                          "margin_sign_changed": sign_changed,
                          "status": "computed" if delta is not None else "one_or_both_classes_absent"})
    return {"scenario": scenario, "verdict": verdict, "evaluable": adequate,
            "gate_reasons": [f"{key}_below_{MIN_PER_CLASS}" for key in ("n_decline", "n_other")
                             if ranks[key] < MIN_PER_CLASS],
            "scope": "Finite measured S4 roster conditional on correctly recorded baseline crosswalk. Baseline distance also enters the decline definition.",
            "n_included": len(people), "decline_Pts": [p["pt"] for p in people if p["decline"]],
            "other_Pts": [p["pt"] for p in people if not p["decline"]], **ranks,
            "leave_one_out": deletions,
            "leave_one_out_margin_range": [min(margins), max(margins)] if margins else None}


def roster_summary(people, ledger):
    excluded = [p for p in people if not p["included"]]
    reasons = defaultdict(list)
    for p in excluded:
        for reason in p["exclusion_reasons"]:
            reasons[reason].append(p["pt"])
    matches = [p for p in people if p["unique_candidate_row"] is not None]
    return {"S4_rows": len(people), "workbook_rows": len(ledger), "unique_candidates": len(matches),
            "unique_candidate_ERT_counts": dict(Counter(str(p["workbook_ERT_code"]) for p in matches)),
            "qualified_matches": sum(p["qualified_workbook_row"] is not None for p in people),
            "included": len(people) - len(excluded), "excluded": len(excluded),
            "excluded_Pts": [p["pt"] for p in excluded],
            "exclusions_by_reason_nonexclusive": {k: {"n": len(v), "Pts": v} for k, v in reasons.items()},
            "workbook_rows_by_reason_nonexclusive": dict(Counter(r for w in ledger for r in w["reasons"]))}


def json_number(value):
    # Pair counts preserve the exact fraction; the AUC is also a JSON number.
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, Decimal) and value.is_finite():
        return int(value) if value == value.to_integral_value() else float(value)
    raise TypeError(f"Unserializable measurement type: {type(value).__name__}")


def generate(out):
    paths = {"xlsx": XLSX, "docx": Path(os.environ.get("PAVIA_DOCX", DOCX))}
    record = {"hypothesis": "H183A", "registration": "e5fe7f2", "result_path": str(out / "results.json"),
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "environment": {"python": platform.python_version(), "openpyxl": openpyxl.__version__,
                              "platform": platform.platform(), "compute": "local CPU", "gpu": None,
                              "cuda": None, "deterministic": True, "seeds": [],
                              "command": shlex.join(sys.orig_argv), "cwd": str(Path.cwd())},
              "sources": {}, "source_coverage": {}, "errors": {}}
    for name, path in paths.items():
        provenance = {"path": str(path), "expected_sha256": HASHES[name], "sha256": None}
        record["sources"][name] = provenance
        try:
            data = source_bytes(path, name, provenance)
            if name == "xlsx":
                headers, workbook, blanks, legend = read_xlsx(data)
                coverage = workbook_coverage(headers, workbook, blanks, legend)
            else:
                tables = read_docx(data)
                coverage = docx_coverage(tables)
            record["source_coverage"][name] = coverage
        except Exception as exc:
            record["errors"][name] = f"{type(exc).__name__}: {exc}"
    if not record["errors"]:
        try:
            participants, ledger = qualify_records(tables, workbook)
            record.update(participants=participants, workbook_roster=ledger,
                          roster=roster_summary(participants, ledger))
            record["primary"] = primary_analysis(participants)
        except Exception as exc:
            record["errors"]["tabulation"] = f"{type(exc).__name__}: {exc}"
    if record["errors"]:
        record.update(status="failed", primary={"scenario": "UNINTERPRETABLE", "verdict": "INCONCLUSIVE",
                      "evaluable": False, "gate_reasons": list(record["errors"]), "n_decline": None,
                      "n_other": None, "n_pairs": None})
    else:
        record["status"] = "completed"
    return record


def main():
    out = output_directory()
    tmp = out / "results.tmp"
    # An exclusive temporary file also reserves this attempt until atomic rename.
    with tmp.open("x", encoding="utf-8") as handle:
        if any(path != tmp for path in out.iterdir()):
            raise FileExistsError("PAVIA_OUTPUT is already occupied")
        record = generate(out)
        json.dump({EXP: record}, handle, default=json_number, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(out / "results.json")
    print(f"{EXP} {record['status']} | {record['primary']['verdict']} | {out / 'results.json'}", flush=True)
    if record["errors"]:
        print(json.dumps(record["errors"]), file=sys.stderr)
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
