"""H202A, Muraine et al. Figure 5E/F. Frozen specification and sources."""

import hashlib
import io
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import traceback
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import yaml


EXP = "exp_202_col6_fusion"
BATCH = Path("experiments/batch_202")
NAS = Path("<DATA_ROOT>")
PIN = "16bc0eb2fdc566d2463d06c4687d6a317a87bf2c"
REGISTRATION = {
    "brief.md": "05d60210dcc5a9ece1c30ca5e8f71b738e001ea7bfc9d76376197446afc72128",
    "design.yaml": "6c07457fb4a78ddadddb9889b7875d9ec5e80420d4ae9627110c30e22364e120",
    "source_identity.md": "5d2a96f7468a1da29a4aa7619b796fe6b5035acadca7e51abe7e6de57b5c2c38",
}
ARMS = ("R", "C", "T")  # Myoblast-only reference, non-targeting control, targeted co-culture.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nas_path(path):
    path = path.resolve()
    require(NAS in path.parents, f"Expected a NAS path, got {path}")
    existing = next(p for p in (path, *path.parents) if p.exists())
    mount = subprocess.check_output(["findmnt", "-rnT", existing, "-o", "TARGET,FSTYPE"], text=True)
    require(f"{NAS} cifs" in mount.splitlines(), f"No active NAS share for {path}: {mount.strip()}")
    return path


def native_attempt(root):
    out = Path(os.environ["MUSCLE202_OUTPUT"])
    require(out.is_absolute(), "MUSCLE202_OUTPUT must be absolute")
    out = nas_path(out)
    index = Path(os.environ["CLAUDE_PROJECT_DIR"])
    require(index.is_absolute() and index.is_dir(), "Expected an absolute native job-index directory")
    pid = os.getppid()
    parent = Path(f"/proc/{pid}/cmdline").read_bytes().decode().rstrip("\0").split("\0")
    require(len(parent) >= 4 and parent[-2] == "_job" and re.fullmatch("[0-9a-f]{12}", parent[-1])
            and Path(parent[-3]).resolve() == root / "tools/dispatch.py", "Expected the native local worker")
    receipt = index / ".marvin/dispatch-jobs" / f"{parent[-1]}.json"
    job = json.loads(receipt.read_bytes())
    require((job["id"], job["pid"], job["state"]) == (parent[-1], pid, "running"),
            f"Native worker and job record disagree: {receipt}")
    # Parse the actual submission exactly as the parent worker did.
    sys.path.insert(0, str(root))
    from tools.dispatch.cli import _parse

    args = _parse(job["argv"])
    require(args.command == "run" and args.script and Path(args.script).resolve() == Path(__file__).resolve()
            and Path(job["output_dir"]) == out, "Native submission, running script or output mismatch")
    out.mkdir(parents=True, exist_ok=True)
    entries = set(out.iterdir())
    if index.resolve() == out:
        entries.discard(out / ".marvin")  # Dispatch has already created its own receipt here.
    require(not entries, f"Output directory must be fresh: {out}")
    return out, receipt, job, args


def checked(data, expected, sources, name):
    digest = hashlib.sha256(data).hexdigest()
    sources[name] = dict(expected_sha256=expected, sha256=digest)
    require(digest == expected, f"{name}: expected SHA-256 {expected}, found {digest}")
    return data


def worksheet(data, sheet):
    """Read the pinned single-sheet layout, preserving literal decimal text and structural blanks."""
    with ZipFile(io.BytesIO(data)) as book:
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        require([s.get("name") for s in sheets] == [sheet], f"Expected only worksheet {sheet}")
        strings = ["".join(t.text or "" for t in item.iterfind(".//{*}t"))
                   for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        xml = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    cells = {}
    for cell in xml.iterfind(".//{*}sheetData/{*}row/{*}c"):
        addr, kind, raw = cell.attrib["r"], cell.get("t", "n"), cell.findtext("{*}v")
        require(addr not in cells, f"Duplicate worksheet address {addr}")
        if cell.find("{*}f") is not None:
            kind, raw = "formula", cell.findtext("{*}f")
        elif kind == "s":
            raw = strings[int(raw)]
        elif kind == "inlineStr":
            raw = "".join(t.text or "" for t in cell.iterfind(".//{*}t"))
        cells[addr] = (kind, raw)
    return cells


def read_panel(archive, design, name, panel, sources):
    spec = design[name]
    member = spec["member"]
    data = checked(archive.read(member), spec["sha256"], sources, member)
    cells = worksheet(data, design["sheet"])
    rows = design["measurement_rows"]
    header_row = design["header_row"]
    labels = {"A1", *(f"{c}{header_row}" for c in "ABC")}
    allowed = labels | {f"{c}{r}" for c in "ABC" for r in rows}
    extra = [a for a, (_, raw) in cells.items() if a not in allowed and raw is not None]
    require(not extra, f"Unexpected populated cells: {extra}")
    require(cells.get("A1") == ("s", spec["header"]), f"A1: expected {spec['header']!r}")
    groups = {}
    for col, arm, label, count in zip("ABC", ARMS, design["arm_headers"], spec["numeric_per_arm"], strict=True):
        header = cells.get(f"{col}{header_row}")
        errors = []
        if header != ("s", label):
            errors.append(f"{col}{header_row}: expected {label!r}, found {header!r}")
        original, values = {}, {}
        for i, row in enumerate(rows):
            addr = f"{col}{row}"
            kind, raw = cells.get(addr, ("n", None))
            original[addr] = raw
            # source_identity.md locates the blanks at the end of the reference column.
            if i >= count:
                if raw is not None or kind != "n":
                    errors.append(f"{addr}: expected a blank, found {kind} {raw!r}")
                continue
            try:
                require(kind == "n" and raw is not None, f"expected a number, found {kind} {raw!r}")
                value = Decimal(raw)
                require(value.is_finite() and value >= 0, f"invalid {spec['unit']}: {raw}")
                require(name != "fusion" or value <= 100, f"percentage exceeds 100: {raw}")
                values[addr] = Fraction(value)
            except (ValueError, InvalidOperation) as exc:
                errors.append(f"{addr}: {exc}")
        summary = dict(label=label, observed_header=header, original_cells=original,
                       valid_numeric_count=len(values), expected_count=count, errors=errors)
        panel["arms"][arm] = summary
        if errors:
            panel["errors"].extend(errors)
        else:
            groups[arm] = values
            summary.update(mean=mean(values.values()), min=min(values.values()), max=max(values.values()))
    return groups


def difference(left, right):
    return left - right if left is not None and right is not None else None


def contrasts(name, groups):
    r, c, t = (mean(groups[a].values()) if a in groups else None for a in ARMS)
    gain = difference(t, c)
    if name == "protein":
        ratio = t / c if gain is not None and c > 0 else None
        return dict(T_minus_C_relative_signal=gain, T_over_C=ratio,
                    percent_reduction=100 * (1 - ratio) if ratio is not None else None,
                    protein_lower=gain < 0 if gain is not None else None)
    gap = difference(r, c)
    margin = t - (r + c) / 2 if None not in (r, c, t) else None
    eligible = gap is not None and gap > 0 and margin is not None
    return dict(T_minus_C_pp=gain, R_minus_C_pp=gap, R_minus_T_pp=difference(r, t),
                half_gap_margin_pp=margin, recovered_fraction=gain / gap if eligible else None,
                positive_reference_gap=gap > 0 if gap is not None else None,
                half_gap_met=margin >= 0 if eligible else None)


def fourth_reference(groups, protein_lower, domain):
    """R4 is increasing and M4 decreasing, so their endpoints and roots suffice on the continuum."""
    total = sum(groups["R"].values())
    c, t = (mean(groups[a].values()) for a in ("C", "T"))
    lo, hi = domain
    gap_lo, gap_hi = ((total + x) / 4 - c for x in domain)
    gain = t - c
    zero = 4 * c - total             # gap > 0 exactly when x > zero.
    tip = zero + 8 * gain            # margin >= 0 exactly when x <= tip.
    lower = max(lo, zero)
    include_lower = lo > zero
    positive = passing_half = None
    if hi > zero:
        positive = dict(lower=lower, lower_inclusive=include_lower, upper=hi, upper_inclusive=True)
        upper = min(hi, tip)
        if upper > lower or (include_lower and upper == lower):
            passing_half = dict(positive, upper=upper)

    if positive is None:
        coverage = "no_positive_gap"
    elif protein_lower is None:
        coverage = "uninterpretable"
    elif not protein_lower or passing_half is None:
        coverage = "nowhere"
    else:
        coverage = "throughout" if passing_half == positive else "part"

    fraction_range = None
    if gap_lo > 0:
        fraction_range = sorted((gain / gap_lo, gain / gap_hi))
        ratio_status = "defined_over_full_interval"
    elif gap_hi <= 0:
        ratio_status = "no_positive_gap"
    elif gain == 0:
        ratio_status = "undefined_at_zero_gap_zero_at_every_positive_gap"
    else:
        ratio_status = "unbounded_above_near_zero_gap" if gain > 0 else "unbounded_below_near_zero_gap"
    return dict(hypothetical_x_percent=domain, reference_sum=total, gap_bounds_pp=[gap_lo, gap_hi],
                margin_bounds_pp=[gain - gap_hi / 2, gain - gap_lo / 2], positive_gap_x=positive,
                zero_gap_x=zero, zero_gap_in_domain=lo <= zero <= hi, zero_margin_x=tip,
                zero_margin_in_domain=lo <= tip <= hi, half_gap_met_on_positive_gap_x=passing_half,
                unchanged_protein_lower=protein_lower, conjunction_on_positive_gap=coverage,
                recovered_fraction_range=fraction_range, recovered_fraction_status=ratio_status)


def leave_one_out(groups):
    margins = {}
    means = {arm: mean(cells.values()) for arm, cells in groups.items()}
    for arm, cells in groups.items():
        for addr, value in cells.items():
            remaining = means.copy()
            remaining[arm] = (len(cells) * means[arm] - value) / (len(cells) - 1)
            margins[addr] = remaining["T"] - (remaining["R"] + remaining["C"]) / 2
    return dict(deletions=len(margins), margin_pp_by_omitted_cell=margins,
                margin_range_pp=[min(margins.values()), max(margins.values())])


def json_number(value):
    if isinstance(value, Fraction):
        return {"value": float(value), "exact": str(value)}
    raise TypeError(f"Cannot encode {type(value).__name__}")


def save(output, record):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / output.name
        with pending.open("x", encoding="utf-8") as f:
            json.dump({EXP: record}, f, indent=2, default=json_number, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        pending.replace(output)


def main():
    root = Path(os.environ["MUSCLE202_ROOT"]).resolve(strict=True)
    out, receipt, job, args = native_attempt(root)
    output = out / "results.json"
    sources, panels, errors = {}, {}, []
    record = dict(experiment_id=EXP, hypothesis="H202A", registration_commit=PIN, status="incomplete",
                  artifact_path=str(output), sources=sources, panels=panels, errors=errors,
                  conjunction="uninterpretable", sensitivities={},
                  estimand="Day-3 condition means of released technical readings. Donor and well keys unknown.",
                  environment=dict(provider="local", cpu_request=args.cpu, timeout_seconds=args.timeout,
                                   gpu_type="unused (CPU only)", cuda_version="not applicable",
                                   stochastic_seeds=[], python=sys.version, platform=platform.platform(),
                                   packages={"PyYAML": version("PyYAML")}, cwd=os.getcwd(), repo=str(root),
                                   command=shlex.join(sys.orig_argv), dispatch_job_id=job["id"],
                                   dispatch_record=str(receipt), worker_pid=job["pid"],
                                   dispatch_command=shlex.join(["python3", "tools/dispatch.py", *job["argv"]]),
                                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    try:
        docs = {name: checked((root / BATCH / name).read_bytes(), digest, sources, str(BATCH / name))
                for name, digest in REGISTRATION.items()}
        design, = yaml.safe_load(docs["design.yaml"])["experiments"]
        require(design["id"] == EXP, "Experiment ID disagrees with the registration")
        record["registered_config"] = design
        run = design["run"]
        require(args.cpu == run["cpus"] and args.timeout == run["timeout_seconds"] and not args.gpu_type
                and args.provider in (None, run["provider"]), "Submission differs from the frozen CPU run")
        path = nas_path(root / design["archive"])
        data = checked(path.read_bytes(), design["archive_sha256"], sources, str(path))
        groups = {}
        with ZipFile(io.BytesIO(data)) as archive:
            for name in ("fusion", "protein"):
                panel = panels[name] = dict(sheet=design["sheet"], header=design[name]["header"],
                                            unit=design[name]["unit"], arms={}, errors=[])
                groups[name] = {}
                try:
                    groups[name] = read_panel(archive, design, name, panel, sources)
                except Exception as exc:
                    panel["errors"].append(f"{type(exc).__name__}: {exc}")
                panel["contrasts"] = contrasts(name, groups[name])
                panel["status"] = "failed" if panel["errors"] else "completed"
                errors.extend(f"{name}: {msg}" for msg in panel["errors"])
                save(output, record)

        fusion = panels["fusion"]["contrasts"]
        lower = panels["protein"]["contrasts"]["protein_lower"]
        if not errors and fusion["positive_reference_gap"]:
            record["conjunction"] = "pass" if fusion["half_gap_met"] and lower else "fail"
        save(output, record)

        sensitivities = record["sensitivities"]
        if len(groups["fusion"]) == len(ARMS):
            domain = design["sensitivity"]["hypothetical_fourth_reference_percent"]
            for key, calculate, extra in (
                ("fourth_reference", fourth_reference, (lower if not panels["protein"]["errors"] else None, domain)),
                ("leave_one_out", leave_one_out, ()),
            ):
                try:
                    sensitivities[key] = calculate(groups["fusion"], *extra)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    sensitivities[key] = dict(status="failed", error=message)
                    errors.append(f"{key}: {message}")
                save(output, record)
        else:
            sensitivities.update(status="unavailable", reason="The full set of registered fusion arms is required.")
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        errors.append(f"{type(exc).__name__}: {exc}")
    record["status"] = "failed" if errors else "completed"
    for message in errors:
        print(message, file=sys.stderr, flush=True)
    save(output, record)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
