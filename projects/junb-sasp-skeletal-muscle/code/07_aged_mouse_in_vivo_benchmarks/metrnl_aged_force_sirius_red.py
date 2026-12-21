"""H201A. Lee et al., Source Data Figs. 3j and 6k.."""

import argparse
import hashlib
import io
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from decimal import Decimal
from fractions import Fraction
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean, stdev, variance
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np
import yaml
from scipy.stats import t


EXP = "exp_201_metrnl"
PIN = "3802d44ff3340f1ceea0ca59d43e80c871c3a006"
BATCH = Path("experiments/batch_201")
NAS = Path("<DATA_ROOT>")
REGISTRATION = {
    "brief.md": "e63125ac597adf33594294c7f1c87e203b7573592528c404a99dcd942f801b54",
    "design.yaml": "c940a97db29329bed18e93e24cdfe63b86dd57c793ed54021df478dd7a409768",
}
HEADERS = {"3j": ("Young", "Old", "Old rMETRNL"),
           "6k": ("Old", "Old + rMetrnl", "Old + rMetrnl + Etanercept")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nas_path(path):
    path = path.resolve()
    require(NAS in path.parents, f"Expected a path on the NAS, got {path}")
    ancestor = next(p for p in (path, *path.parents) if p.exists())
    mounts = subprocess.check_output(["findmnt", "-rnT", ancestor, "-o", "TARGET,FSTYPE"], text=True)
    require(f"{NAS} cifs" in mounts.splitlines(), f"NAS share is not mounted for {path}")
    return path


def job_output():
    # Native local dispatch launches the script directly from the _job worker.
    out = Path(os.environ.get("MUSCLE201_OUTPUT", ""))
    require(out.is_absolute(), "Set MUSCLE201_OUTPUT to the absolute, fresh NAS output directory")
    out = nas_path(out)
    pid = os.getppid()
    parent = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    require(len(parent) >= 3 and parent[-2] == b"_job" and re.fullmatch(rb"[0-9a-f]{12}", parent[-1]),
            "Expected a native local dispatch worker")
    index = Path(os.environ.get("CLAUDE_PROJECT_DIR", ""))
    if not (index.is_absolute() and index.is_dir()):
        index = Path.cwd()
    job = json.loads((index / ".marvin/dispatch-jobs" / (parent[-1].decode() + ".json")).read_bytes())
    require(job["pid"] == pid and job["state"] == "running", "Dispatch worker mismatch")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--output-dir")
    submitted, _ = parser.parse_known_args(job["argv"])
    require(submitted.cpu == 1, "Registration requires a one-core CPU dispatch (--cpu 1)")
    require(submitted.output_dir and Path(job["output_dir"]) == out,
            "MUSCLE201_OUTPUT must match explicit --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), f"Expected a fresh, empty output directory: {out}")
    return job, out


def pinned(path, expected, files):
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    files[path.name] = dict(path=str(path), sha256=digest, expected_sha256=expected)
    require(digest == expected, f"SHA-256 mismatch for {path}: expected {expected}, got {digest}")
    return data


def worksheet(book, spec, counts):
    """Read exact XLSX decimal literals. Formatted cells and binary floats lose digits."""
    sheet = spec["sheet"]
    sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
    matches = [s for s in sheets if s.get("name") == sheet]
    require(len(matches) == 1, f"Expected exactly one worksheet named {sheet!r}")
    relation = matches[0].attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
    rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
    target, = [r.attrib["Target"] for r in rels if r.get("Id") == relation]
    member = target.lstrip("/") if target.startswith("/") else "xl/" + target
    strings = ["".join(e.text or "" for e in item.iterfind(".//{*}t"))
               for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
    cells = {}
    for cell in ET.fromstring(book.read(member)).iterfind(".//{*}sheetData/{*}row/{*}c"):
        addr = cell.attrib["r"]
        require(cell.find("{*}f") is None, f"{sheet}!{addr}: unexpected formula")
        if cell.find("{*}v") is not None or cell.find("{*}is") is not None:
            require(addr not in cells, f"{sheet}!{addr}: repeated cell")
            cells[addr] = (cell.get("t", "n"), cell.findtext("{*}v"))

    arms = {}
    for col, arm, header, n in zip("ABC", spec["arm_order"], HEADERS[sheet], counts, strict=True):
        kind, value = cells.pop(col + "1", (None, None))
        require(kind == "s" and strings[int(value)] == header, f"{sheet}!{col}1: expected {header!r}")
        rows = {}
        literals = {}
        for row in range(2, n + 2):
            addr = f"{col}{row}"
            kind, literal = cells.pop(addr, (None, None))
            require(kind == "n" and literal, f"{sheet}!{addr}: missing or nonnumeric measurement")
            value = Decimal(literal)
            require(value.is_finite(), f"{sheet}!{addr}: nonfinite measurement")
            if sheet == "6k":
                require(0 <= value <= 100, f"{sheet}!{addr}: invalid percentage")
            rows[row] = Fraction(value)
            literals[row] = literal
        arms[arm] = (rows, dict(column=col, worksheet_label=header, original_decimal_by_row=literals,
                                mean=mean(rows.values()), sample_sd=stdev(rows.values()),
                                range=[min(rows.values()), max(rows.values())]))
    require(not cells, f"{sheet}: unexpected populated cells {sorted(cells)}")
    return arms


def welch(estimate, terms, sizes, confidence):
    """terms are independent c_i² s_i² / n_i; arrays broadcast over allocations."""
    total = sum(terms)
    denominator = sum(term**2 / (n - 1) for term, n in zip(terms, sizes, strict=True))
    df = np.divide(total**2, denominator, out=np.full(np.shape(total), np.nan), where=denominator > 0)
    radius = t.ppf((1 + confidence) / 2, df) * np.sqrt(total)
    require(np.all(np.isfinite(radius) | (total == 0)), "Nonfinite Welch interval at positive variance")
    return estimate - radius, estimate + radius, df


def force(book, config):
    spec = config["force"]
    sizes = spec["independent_mice"]
    arms = worksheet(book, spec, sizes)
    groups = [rows for rows, summary in arms.values()]
    means = [mean(rows.values()) for rows in groups]
    variances = [variance(rows.values()) for rows in groups]
    young, old, treated = means
    gap, gain = young - old, treated - old
    half = Fraction(str(spec["recovery_fraction"]))
    midpoint = old + half * gap
    margin = treated - midpoint
    contrasts = {}
    for label, estimate, coefficients in [
        ("young_minus_old", gap, [1, -1, 0]),
        ("treated_minus_old", gain, [0, -1, 1]),
        ("treated_minus_midpoint", margin, [-half, half - 1, 1]),
    ]:
        terms = [float(c**2 * v / n) for c, v, n in zip(coefficients, variances, sizes, strict=True)]
        lo, hi, df = welch(float(estimate), terms, sizes, config["uncertainty"]["confidence"])
        defined = bool(np.isfinite(df))
        contrasts[label] = dict(estimate=estimate, exact=str(estimate), coefficients=coefficients,
                                welch_interval=[lo, hi] if defined else None,
                                degrees_of_freedom=float(df) if defined else None)

    omissions = []
    for index, (arm, rows, n) in enumerate(zip(arms, groups, sizes, strict=True)):
        for row, value in rows.items():
            remaining = means.copy()
            remaining[index] = (n * means[index] - value) / (n - 1)
            y, o, tr = remaining
            m = tr - (o + half * (y - o))
            omissions.append(dict(arm=arm, worksheet_row=row, margin=m, age_gap=y - o,
                                  midpoint_met=(m >= 0) if y > o else None))
    met = (margin >= 0) if gap > 0 else None
    return dict(status="completed", sheet=spec["sheet"], day=spec["days"], units=spec["units"],
                arms={arm: dict(**summary, mice=len(rows)) for arm, (rows, summary) in arms.items()},
                midpoint=midpoint, contrasts=contrasts, recovered_fraction=gain / gap if gap > 0 else None,
                midpoint_met=met, positive_age_gap=gap > 0,
                leave_one_mouse_out=dict(margin_range=[min(x["margin"] for x in omissions),
                                                       max(x["margin"] for x in omissions)], omissions=omissions),
                diagnostic_flags=dict(nonpositive_age_gap=gap <= 0, exactly_at_midpoint=margin == 0,
                                      omission_changes_midpoint_decision=any(x["midpoint_met"] != met for x in omissions),
                                      undefined_welch=[k for k, v in contrasts.items() if v["welch_interval"] is None]))


class Allocation(NamedTuple):
    rows: tuple
    mean: Fraction
    variance_of_mean: float


def allocations(rows, mice):
    # A missing enumeration dependency must leave the independent force result available.
    from more_itertools import set_partitions
    from scipy.special import stirling2

    @cache
    def mouse_mean(block):
        return mean(rows[r] for r in block)

    result = []
    for partition in set_partitions(rows, k=mice):
        blocks = tuple(map(tuple, partition))
        values = [mouse_mean(b) for b in blocks]
        avg = mean(values)
        result.append(Allocation(blocks, avg, float(variance(values, xbar=avg) / mice)))
    require(len(result) == stirling2(len(rows), mice, exact=True), "Incomplete unrestricted partition count")
    return result


def witness(allocation, rows):
    return dict(worksheet_rows_by_mouse=allocation.rows,
                mouse_means=[mean(rows[r] for r in block) for block in allocation.rows],
                equal_mouse_mean=allocation.mean, exact_mean=str(allocation.mean))


def collagen_bounds(old, treated, old_rows, treated_rows, confidence):
    def pair(o, tr):
        return dict(old_vehicle=witness(o, old_rows), old_metrnl=witness(tr, treated_rows))

    def extremes(group):
        return min(group, key=lambda p: p.mean), max(group, key=lambda p: p.mean)

    o_min, o_max = extremes(old)
    t_min, t_max = extremes(treated)
    lower, upper = t_min.mean - o_max.mean, t_max.mean - o_min.mean
    if upper < 0:
        sign = "strictly_lower_for_all"
    elif lower >= 0:
        sign = "nonlower_for_all"
    else:
        sign = "partially_identified"

    # One broadcast call evaluates every control-by-treatment pair, including ties.
    control = np.array([float(p.mean) for p in old])[:, None]
    treatment = np.array([float(p.mean) for p in treated])
    vo = np.array([p.variance_of_mean for p in old])[:, None]
    vt = np.array([p.variance_of_mean for p in treated])
    lo, hi, df = welch(treatment - control, [vo, vt], [len(o_min.rows), len(t_min.rows)], confidence)
    undefined = int(np.isnan(df).sum())
    envelope = dict(undefined_zero_variance_pairs=undefined, bounds_pp=None)
    if undefined < df.size:
        limits, certificates = [], {}
        for end, idx in (("lower", np.nanargmin(lo)), ("upper", np.nanargmax(hi))):
            i, j = np.unravel_index(idx, df.shape)
            limits.append(lo[i, j] if end == "lower" else hi[i, j])
            certificates[end] = dict(**pair(old[i], treated[j]), degrees_of_freedom=df[i, j],
                                     conditional_interval_pp=[lo[i, j], hi[i, j]])
        envelope["witnesses"] = certificates
        envelope["defined_pairs_only_bounds_pp" if undefined else "bounds_pp"] = limits
    return dict(partitions=dict(old_vehicle=len(old), old_metrnl=len(treated), pairs=len(old) * len(treated)),
                equal_mouse_mean_ranges=dict(old_vehicle=[o_min.mean, o_max.mean], old_metrnl=[t_min.mean, t_max.mean]),
                sharp_bounds_pp=[lower, upper], exact_bounds_pp=[str(lower), str(upper)],
                sharp_witnesses=dict(lower=pair(o_max, t_min), upper=pair(o_min, t_max)),
                actual_collagen_sign=sign, strictly_lower_for_every_grouping=upper < 0,
                conditional_welch_envelope=envelope)


def collagen(book, config, checkpoint):
    spec = config["collagen"]
    arms = worksheet(book, spec, spec["sections"])
    summaries = {}
    for (name, (rows, summary)), mice in zip(arms.items(), spec["represented_mice"], strict=True):
        summaries[name] = dict(**summary, summary_unit="section", sections=len(rows), represented_mice=mice,
                               role="primary" if summary["column"] in spec["primary_columns"] else "source context only")
    old_rows = arms["old_vehicle"][0]
    treated_rows = arms["old_metrnl"][0]
    old_n, treated_n, _ = spec["represented_mice"]
    old = allocations(old_rows, old_n)
    treated = allocations(treated_rows, treated_n)
    cap = spec["sensitivity_max_sections_per_mouse"]

    def capped(group, n, mice):
        subset = [p for p in group if all(len(b) <= cap for b in p.rows)]
        # With blocks of size one or two, exactly n-mice blocks must be pairs.
        doubles = n - mice
        expected = math.factorial(n) // (2**doubles * math.factorial(doubles) * math.factorial(mice - doubles))
        require(cap == 2 and len(subset) == expected, "Incomplete two-section partition count")
        return subset

    args = old_rows, treated_rows, config["uncertainty"]["confidence"]
    unrestricted = collagen_bounds(old, treated, *args)
    section_mean = mean(treated_rows.values())
    lower, upper = unrestricted["sharp_bounds_pp"]
    flags = dict(section_to_mouse_key_missing=True, lower_bound_equals_zero=lower == 0,
                 upper_bound_equals_zero=upper == 0, sign_unresolved=lower < 0 <= upper,
                 undefined_welch_pairs=unrestricted["conditional_welch_envelope"]["undefined_zero_variance_pairs"])
    result = dict(status="completed", sheet=spec["sheet"], day=spec["days"], units=spec["units"],
                  contrast_units="percentage points", arms=summaries,
                  section_weighted_contrast_pp=section_mean - mean(old_rows.values()),
                  unrestricted=unrestricted, sensitivity_max_sections_per_mouse=cap, diagnostic_flags=flags)
    checkpoint("collagen_primary", result)
    try:
        sensitivity = collagen_bounds(capped(old, len(old_rows), old_n),
                                      capped(treated, len(treated_rows), treated_n), *args)
        require(sensitivity["equal_mouse_mean_ranges"]["old_metrnl"] == [section_mean, section_mean],
                "Two sections per treated mouse must reproduce the section-weighted mean")
        result["capped"] = sensitivity
        flags["capped_treated_mean_equals_section_mean"] = True
        flags["cap_changes_sign_decision"] = sensitivity["actual_collagen_sign"] != unrestricted["actual_collagen_sign"]
    except Exception as exc:
        result["status"] = "failed"
        result["capped"] = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(f"collagen sensitivity: {exc}", file=sys.stderr)
    return result


def decisions(f, c):
    """The positive age gap qualifies both joint rules. A failed margin suffices on its own."""
    if f.get("positive_age_gap") is not True:
        return "uninterpretable", "uninterpretable"
    if not f["midpoint_met"]:
        return "refuted", "refuted"
    if "unrestricted" not in c:
        return "uninterpretable", "uninterpretable"
    sign = c["unrestricted"]["actual_collagen_sign"]
    if sign == "strictly_lower_for_all":
        return "supported", "supported"
    if sign == "nonlower_for_all":
        return "refuted", "refuted"
    return "inconclusive", "refuted"


def main():
    job, out = job_output()
    root = Path(os.environ.get("MUSCLE201_ROOT") or Path(__file__).resolve().parents[2]).resolve()
    output = out / "results.json"
    files = {}
    packages = {}
    for package in ("numpy", "scipy", "more-itertools", "PyYAML"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "unavailable"
    record = dict(hypothesis="H201A", registration_commit=PIN, source_files=files, artifact_path=str(output),
                  environment=dict(provider="local", gpu="unused", cuda="unused", platform=platform.platform(),
                                   python=sys.version, packages=packages, stochastic_seeds=[], cpu_request=1,
                                   command=shlex.join(sys.orig_argv), dispatch_job_id=job["id"],
                                   dispatch_command=shlex.join(["python3", "tools/dispatch.py", *job["argv"]]),
                                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    # Dispatch unlinks results.json before starting the script. This exclusive NAS
    # journal preserves completed endpoints and makes a reused attempt detectable.
    with (out / "endpoints.jsonl").open("x", encoding="utf-8") as journal:
        def checkpoint(name, payload):
            entry = {"dispatch_job_id": job["id"], "source_files": files, name: payload}
            journal.write(json.dumps(entry, default=float, allow_nan=False) + "\n")
            journal.flush()
            os.fsync(journal.fileno())

        try:
            registration = {name: pinned(root / BATCH / name, digest, files) for name, digest in REGISTRATION.items()}
            config, = yaml.safe_load(registration["design.yaml"])["experiments"]
            require(config["id"] == EXP, "Experiment ID mismatch")
            record.update(registered_config=config, assumptions=[
                "The registered figure captions and Methods supply units, days and independent mouse counts. "
                "The workbook supplies the arm labels and measurements. The exact METRNL dose is unverified.",
                "The project-defined half-gap is measured against injured vehicle controls. Force contrasts share "
                "old controls. Intervals are nominal, marginal and conditional on independent, approximately normal mice.",
                "Each section belongs to one of five represented mice per arm. Each mouse receives equal weight. "
                "The actual mouse key is missing and the source supplies no probabilities over allocations.",
                "The two-section cap is illustrative. Sharp bounds describe these animals. The Welch envelope spans "
                "sampling intervals conditional on each allocation. The bounds have no sampling p-value.",
                "Separate terminal cohorts preclude individual co-response. Day-5 stained area includes wound matrix."])
            source = pinned(nas_path(root / config["source"]), config["sha256"], files)
            with ZipFile(io.BytesIO(source)) as book:
                for name, measure in (("force", force), ("collagen", collagen)):
                    try:
                        record[name] = measure(book, config, checkpoint) if name == "collagen" else measure(book, config)
                    except Exception as exc:
                        record[name] = dict(status="failed", error=f"{type(exc).__name__}: {exc}")
                        print(f"{name}: {record[name]['error']}", file=sys.stderr)
                    checkpoint(name, record[name])
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(record["error"], file=sys.stderr)
        for name in ("force", "collagen"):
            if name not in record:
                record[name] = dict(status="failed", error=record["error"])
        record["measured_conjunction"], record["for_every_grouping_prediction"] = decisions(record["force"], record["collagen"])
        ok = "error" not in record and all(record[k]["status"] == "completed" for k in ("force", "collagen"))
        record["status"] = "completed" if ok else "failed"
        journal.write(json.dumps({k: v for k, v in record.items() if k not in ("force", "collagen")}) + "\n")
    # Readers see the result only after the journal and complete payload close successfully.
    pending = out / "results.pending"
    with pending.open("x", encoding="utf-8") as result:
        json.dump({EXP: record}, result, indent=2, allow_nan=False, default=float)
        result.write("\n")
    pending.replace(output)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
