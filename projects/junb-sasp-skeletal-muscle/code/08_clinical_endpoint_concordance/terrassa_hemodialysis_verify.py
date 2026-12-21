"""Independent H181A enumeration against the registered Terrassa v1 workbook."""

import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from io import BytesIO
from pathlib import Path

from openpyxl import load_workbook


STORE = Path(__file__).resolve().parents[2] / "data/runs/iteration_181"
SHA256 = "5e28939db330126a9293a4b75efb1b13353fd4c21128f7975d68b6ce267aa64c"
HEADERS = {
    "A5": "CPE", "A16": "Out of study", "A22": "NIVR",
    "C1": "Edad (años)", "G1": "Grupo",
    "R1": "Initial measurement", "BP1": "Final measurement",
    "AE3": "TUG (Segundos)", "CC3": "TUG (Segundos)",
    "AF4": "KES (Kg)", "CD4": "Fuerza de extensión máxima del cuádriceps (Kg)",
    "AI4": "Promedio", "CG4": "Promedio",
    "AW3": "Ecografía muscular", "CU3": "Ecografía muscular",
    "AX4": "Grosor (mm)", "CV4": "Grosor (mm)",
}


def number(value):
    if type(value) in (int, float):
        value = str(value)
    elif isinstance(value, str) and re.fullmatch(r"[+-]?(?:[0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)", value.strip()):
        value = value.strip().replace(",", ".")
    else:
        return None
    result = Decimal(value)
    return result if result.is_finite() else None


def enumerate_primary(sheet):
    for address, label in HEADERS.items():
        if str(sheet[address].value).strip() != label:
            raise ValueError(f"Workbook field mapping differs at {address}")

    keys = set()
    enrolled, older, components = Counter(), Counter(), Counter()
    complete = crossers = 0
    for row in (*range(6, 16), *range(17, 20), *range(23, 34)):
        key, age, arm = (number(sheet[f"{col}{row}"].value) for col in ("A", "C", "G"))
        if key is None or key in keys or age is None or age <= 0:
            raise ValueError("Missing or duplicate participant key, or invalid age")
        if arm not in (1, 2) or (row <= 15 and arm != 2) or (row >= 23 and arm != 1):
            raise ValueError("Regimen code disagrees with registered blocks")
        keys.add(key)
        enrolled[arm] += 1
        if age < 65:
            continue
        older[arm] += 1
        readings = []
        for col in ("AE", "CC", "AI", "CG", "AX", "CV"):
            value = number(sheet[f"{col}{row}"].value)
            if value is None or value < 0 or (value == 0 and col not in ("AI", "CG")):
                break
            readings.append(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        if len(readings) != 6:
            continue
        complete += 1
        tug0, tug1, kes0, kes1, thick0, thick1 = readings
        if tug0 - tug1 >= Decimal("2.90"):
            crossers += 1
            components[kes1 < kes0, thick1 < thick0] += 1

    if len(keys) != 24 or enrolled != {1: 12, 2: 12} or older != {1: 9, 2: 9}:
        raise ValueError("Distinct key count or enrollment by regimen and age differs")
    kes, thickness, both = (components[pair] for pair in ((True, False), (False, True), (True, True)))
    cases = kes + thickness + both
    return {
        "enrolled_older": older.total(), "complete_older": complete, "crossers": crossers,
        "cases": cases, "kes_only": kes, "thickness_only": thickness, "both_declined": both,
        "bounds": [cases, cases + older.total() - complete],
        "verdict": "uninterpretable" if complete == 0 else ("positive" if cases else "negative"),
    }


def verdict_class(value):
    # Accept the decision label with an optional hypothesis prefix and explanatory suffix.
    words = re.findall(r"[a-z0-9]+", str(value).lower())
    if words[:1] == ["h181a"]:
        words = words[1:]
    for label, forms in (
        ("positive", ("positive", "support", "supported", "supports")),
        ("negative", ("negative", "refute", "refuted", "refutes")),
        ("uninterpretable", ("uninterpretable", "unassessable")),
    ):
        if words and words[0] in forms:
            return label
    return None


def main():
    root = STORE.resolve(strict=True)
    source = (root / "terrassa.xlsx").resolve(strict=True)
    paths = [Path(os.environ[key]) for key in ("CLAUDE_PROJECT_DIR", "TERRASSA_OUTPUT", "TERRASSA_PRODUCTION")]
    if not all(p.is_absolute() for p in paths):
        raise ValueError("Attempt, output and producer paths must be absolute")
    attempt, output, producer = (p.resolve(strict=True) for p in paths)
    if (source.parent != root or not attempt.is_relative_to(root) or attempt == root
            or output != attempt / "experiments/batch_181" or not producer.is_relative_to(root)
            or producer.is_relative_to(attempt) or not producer.is_file()):
        raise ValueError("Expected separate producer input and verifier output under batch storage")
    for path in (source, producer, output):
        mount = subprocess.check_output(["findmnt", "-nro", "TARGET,FSTYPE", "-T", str(path)], text=True)
        if mount.splitlines()[-1].split() != ["<DATA_ROOT>", "cifs"]:
            raise ValueError("Required mounted CIFS share unavailable")
    if any(output.iterdir()):
        raise ValueError("Verifier output directory must be fresh")

    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Workbook SHA-256 differs from registration")
    book = load_workbook(BytesIO(data), data_only=True)
    try:
        if book.sheetnames != ["Data"] or book["Data"].sheet_state != "visible":
            raise ValueError("Expected the single visible Data worksheet")
        primary = enumerate_primary(book["Data"])
    finally:
        book.close()

    reported = json.loads(producer.read_bytes())["exp_181_terrassa"]["primary"]
    mismatches = []
    for key, expected in primary.items():
        actual = reported.get(key)
        if key == "verdict":
            matches = verdict_class(actual) == expected
        elif key == "bounds":
            matches = isinstance(actual, list) and all(type(n) in (int, float) for n in actual) and actual == expected
        else:
            matches = type(actual) in (int, float) and actual == expected
        if not matches:
            mismatches.append(key)
    summary = {"matched": not mismatches, "mismatches": mismatches, "primary": primary, "workbook_sha256": SHA256}
    with (output / "results.json").open("x", encoding="utf-8") as handle:
        json.dump({"exp_181_verification": summary}, handle, indent=2, allow_nan=False)
        handle.write("\n")
    if mismatches:
        raise ValueError(f"H181A production disagreement on {', '.join(mismatches)}")


if __name__ == "__main__":
    main()
