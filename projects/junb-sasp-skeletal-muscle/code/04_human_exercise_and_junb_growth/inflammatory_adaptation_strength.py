"""H172A. Registered in batch_172/brief.md and design.yaml."""

from contextlib import closing
from math import atanh, isfinite, sqrt, tanh
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.stats import beta, norm
from statsmodels.stats.multitest import multipletests


# All analysis settings below come from brief.md and MEASUREMENT.
TARGETS = ("IL1B", "IL10", "IL1RN")
CANDIDATE_N = np.arange(4, 19)
ALPHA = 0.05
RTOL, ATOL = 1e-5, 1e-12
HEADERS = {
    "D4": "Gene Name",
    "G3": "Extension Force", "G4": "r", "H4": "pvalue",
    "I3": "Flexion Force", "I4": "r", "J4": "pvalue",
}


def _number(value, name, lower, issues):
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = None
    if number is not None and not isinstance(value, bool) and isfinite(number) and lower <= number <= 1:
        return number
    issues.append(f"Expected a numeric {name} in [{lower}, 1], received {value!r}.")
    return None


def _interval(r, n, alpha):
    center = atanh(r)
    margin = norm.isf(alpha / 2) / sqrt(n - 3)
    return [tanh(center - margin), tanh(center + margin)]


def _endpoint(raw_r, raw_p, *, primary):
    issues = []
    r = _number(raw_r, "Pearson r", -1, issues)
    p = _number(raw_p, "unadjusted p", 0, issues)
    result = {
        "r": r, "p": p, "compatible_n": [], "inferred_n": None,
        "fisher_ci95": None, "precision_status": "unavailable", "issues": issues,
    }
    if primary:
        result.update(holm_p=None, bonferroni_simultaneous_ci95=None)
    if r is None or p is None:
        return result

    # Under the Pearson null, (1 + r)/2 has the symmetric beta distribution.
    shape = (CANDIDATE_N - 2) / 2
    expected_p = 2 * beta.cdf((1 - abs(r)) / 2, shape, shape)
    compatible = CANDIDATE_N[np.isclose(expected_p, p, rtol=RTOL, atol=ATOL)].tolist()
    result["compatible_n"] = compatible
    if len(compatible) != 1:
        result["precision_status"] = "ambiguous_n" if compatible else "inconsistent_r_p"
        issues.append(f"Expected exactly one compatible n in 4..18, found {compatible}.")
        return result

    n = compatible[0]
    result.update(inferred_n=n, precision_status="unique_n", fisher_ci95=_interval(r, n, ALPHA))
    if primary:
        result["bonferroni_simultaneous_ci95"] = _interval(r, n, ALPHA / len(TARGETS))
    return result


def measure(source: Path, output_dir: Path) -> dict:
    """Read S5 at stored precision. The caller verifies paths/SHA and persists the result."""
    validation = {"sheet": "Sheet1", "headers_valid": False, "errors": []}
    genes = {}
    result = {
        "experiment_id": "exp_172_strength_rna", "hypothesis": "H172A",
        "validation": validation, "genes": genes,
        "scientific_status": "UNINTERPRETABLE", "verdict": "UNRESOLVED",
    }
    matched_rows = {gene: [] for gene in TARGETS}
    with closing(load_workbook(source, read_only=True, data_only=True)) as book:
        if "Sheet1" not in book.sheetnames:
            validation["errors"].append(f"Required Sheet1 is missing. Found {book.sheetnames!r}.")
            return result
        sheet = book["Sheet1"]
        for address, expected in HEADERS.items():
            actual = sheet[address].value
            if actual != expected:
                validation["errors"].append(f"Sheet1!{address}: expected {expected!r}, got {actual!r}.")
        if validation["errors"]:
            return result
        validation["headers_valid"] = True
        for index, row in enumerate(sheet.iter_rows(min_row=5, min_col=4, max_col=10,
                                                   values_only=True), start=5):
            symbol = row[0].strip() if isinstance(row[0], str) else None
            if symbol in matched_rows:
                matched_rows[symbol].append((index, row[3:7]))  # G/H extension, I/J flexion

    for gene, matches in matched_rows.items():
        record = genes[gene] = {
            "match_rows": [index for index, _ in matches], "extension": None, "flexion": None,
        }
        if len(matches) != 1:
            record["identity_status"] = "missing" if not matches else "ambiguous"
            record["reason"] = f"Expected one exact {gene} match in Sheet1 column D, found {len(matches)}."
            continue
        record["identity_status"] = "unique"
        ext_r, ext_p, flex_r, flex_p = matches[0][1]
        record["extension"] = _endpoint(ext_r, ext_p, primary=True)
        record["flexion"] = _endpoint(flex_r, flex_p, primary=False)

    extension = {gene: genes[gene]["extension"] for gene in TARGETS}
    signs = {gene: e["r"] for gene, e in extension.items() if e and e["r"] is not None}
    tested = {gene: extension[gene]["p"] for gene in signs if extension[gene]["p"] is not None}
    padded = [tested.get(gene, 1.0) for gene in TARGETS]
    adjusted = multipletests(padded, alpha=ALPHA, method="holm")[1]
    for gene, p_adj in zip(TARGETS, adjusted):
        if gene in tested:
            extension[gene]["holm_p"] = float(p_adj)
    validation["holm_padding_only"] = [gene for gene in TARGETS if gene not in tested]
    result["precision_basis"] = "Fisher intervals are conditional on a unique n inferred from released r and p."

    nonnegative = [gene for gene, r in signs.items() if r >= 0]
    if nonnegative:
        result.update(scientific_status="INTERPRETABLE", verdict="NEGATIVE",
                      reason=f"Nonnegative extension r for {', '.join(nonnegative)}.")
    elif len(signs) == len(TARGETS):
        result.update(scientific_status="INTERPRETABLE", verdict="POSITIVE",
                      reason="All three released extension coefficients are strictly negative.")
    else:
        missing = [gene for gene in TARGETS if gene not in signs]
        result["reason"] = f"No nonnegative extension r observed. Direction is unknown for {', '.join(missing)}."
    return result
