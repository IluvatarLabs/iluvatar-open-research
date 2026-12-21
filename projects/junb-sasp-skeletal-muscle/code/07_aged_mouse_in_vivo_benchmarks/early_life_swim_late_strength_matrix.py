"""Native one-CPU scorer for the five fixed Feng Fig. 4 contrasts in batch 160.
"""
import hashlib
import io
import json
import math
import os
import platform
import shlex
import statistics
import sys
import tempfile
import traceback
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"  # design.yaml compute.cpu, before numerical imports

import yaml
from openpyxl import load_workbook
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
EXP = "exp_160_feng"
REGISTRATION = "d21a152"
REGISTERED = {
    "brief.md": "809944c9cf535f0be4da83c092a929069be895f9cf6e070286e6eaba385ba8b7",
    "design.yaml": "09c257db50f6af8f7573b26b0bf635c5d3c3516f3031ea49812a5bec5d8f13fa",
    "inputs.sha256": "3762fac4bdf6d007369fe5a7af785f348a0c6223478731c6d3d825e7b56b576b",
}
ENDPOINTS = ("grip_female", "grip_male", "matrix_female", "matrix_male", "specific_force_male")
HYPOTHESES = {"H160A": ("grip_female", "matrix_female"), "H160B": ("grip_male", "matrix_male")}
SEX = {"female": "♀", "male": "♂"}
ARMS = (("sedentary", "SED"), ("exercise", "EXE"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one(items, label):
    require(len(items) == 1, f"Expected one {label}, got {len(items)}")
    return items[0]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def destination():
    # Validate the live backing device, including the common autofs + CIFS mount.
    device = NAS.stat().st_dev
    dev = f"{os.major(device)}:{os.minor(device)}"
    mounts = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    require(any(m[2] == dev and m[4] == str(NAS) and m[m.index("-") + 1] in ("cifs", "smb3")
                for m in mounts), f"{NAS} must be mounted via CIFS")
    run = (ROOT / "data/runs/iteration_160").resolve(strict=True)
    require(run.is_relative_to(NAS) and run.stat().st_dev == device
            and (BATCH / "storage").resolve(strict=True) == run, "Wrong batch storage")
    cwd = Path.cwd()
    require(cwd == run / "production" and cwd.stat().st_dev == device,
            f"Run from the native production directory {run / 'production'}")
    out = cwd / "experiments" / BATCH.name
    require(out.resolve() == out, f"Unexpected output redirect: {out}")
    out.mkdir(parents=True, exist_ok=True)
    require(out.stat().st_dev == device, "Output is not on the batch storage device")
    return run / "inputs", out / "results.json"


def save(path, record):
    """Atomic replace: results.json always holds one complete JSON checkpoint."""
    payload = json.dumps({EXP: record}, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload + "\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def failure(exc):
    return {"status": "failed", "decision": "UNINTERPRETABLE", "p_zero": None,
            "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def unavailable(reason):
    return {"status": "not_run", "decision": "UNINTERPRETABLE", "p_zero": None, "reason": reason}


def stage(func, *args):
    try:
        result = {"status": "completed", **func(*args)}
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return failure(exc)


def checked_inputs(inputs, record):
    specs = {}
    for name, expected in REGISTERED.items():
        raw = (BATCH / name).read_bytes()
        record["registration_sha256"][name] = actual = digest(raw)
        require(actual == expected, f"Registration {name}: expected {expected}, got {actual}")
        specs[name] = raw
    design = yaml.safe_load(specs["design.yaml"])
    verified = {}
    for line in specs["inputs.sha256"].decode().splitlines():
        expected, registered_name = line.split()
        path = BATCH / registered_name
        receipt = record["inputs"][path.name] = {"source": registered_name, "expected_sha256": expected}
        try:
            resolved = path.resolve(strict=True)
            require(resolved == inputs / path.name and inputs.resolve(strict=True) == inputs
                    and resolved.stat().st_dev == NAS.stat().st_dev, f"Unexpected input location: {resolved}")
            raw = resolved.read_bytes()
            receipt.update(path=str(resolved), bytes=len(raw), sha256=digest(raw))
            require(receipt["sha256"] == expected, f"SHA-256 mismatch for {path.name}")
            verified[registered_name] = raw
            receipt["status"] = "verified"
        except Exception as exc:
            receipt.update(failure(exc))
    return design, verified


def check_design(design):
    eps, fam = design["endpoints"], design["family"]
    require(design["experiment"] == EXP and tuple(eps) == ENDPOINTS, "design.yaml endpoints differ from scorer")
    require(fam["comparisons"] == len(ENDPOINTS) and fam["alpha"] == 0.05
            and math.isclose(fam["omission_interval_coverage"], 1 - fam["alpha"] / fam["comparisons"]),
            "design.yaml family differs from five-contrast Bonferroni 99%")
    return fam["alpha"], fam["comparisons"]


def open_workbook(raw, design):
    archive = raw.get(design["input_archive"])
    require(archive is not None, f"{design['input_archive']} missing or failed verification (see inputs)")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        require(z.testzip() is None, "Corrupt member in source archive")
        book = z.read(design["member"])
    wb = load_workbook(io.BytesIO(book), data_only=False)  # formulas stay visible, not cached values
    formulas = [f"{ws.title}!{c.coordinate}" for ws in wb for row in ws.iter_rows() for c in row
                if c.data_type == "f"]
    require(not formulas, f"Formula cells instead of deposited values: {formulas[:5]}")
    return wb, {"archive": design["input_archive"], "member": design["member"],
                "member_bytes": len(book), "member_sha256": digest(book)}


def text(cell):
    return cell.value.strip() if isinstance(cell.value, str) else cell.value


def number(cell):
    v = cell.value
    require(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
            f"{cell.parent.title}!{cell.coordinate}: nonnumeric or nonfinite entry {v!r}")
    return float(v)


def entries(cells, n, label):
    """Contiguous numeric cells; trailing blanks end the row, interior blanks are errors."""
    cells = list(cells)
    while cells and cells[-1].value is None:
        cells.pop()
    values = [{"cell": f"{c.parent.title}!{c.coordinate}", "value": number(c)} for c in cells]
    require(len(values) == n, f"{label}: {len(values)} entries, registered n={n}")
    return values


def grip_cells(ws, sex, spec):
    require(text(ws["A1"]) == "Fig.4b" and "(N/g)" in text(ws["B1"]) and text(ws["A3"]) == "Age (mo)",
            "Fig.4b title, unit or age header differs")
    labels = {text(r[1]): r[1].row for r in ws.iter_rows(min_row=3) if isinstance(text(r[1]), str)}
    require(set(labels) == {a + s for _, a in ARMS for s in SEX.values()}, f"Fig.4b arm labels {sorted(labels)}")
    bounds = sorted(labels.values()) + [ws.max_row + 1]
    arms = {}
    for arm, code in ARMS:
        start = labels[code + SEX[sex]]
        stop = bounds[bounds.index(start) + 1]
        rows = [r for r in ws.iter_rows(min_row=start + 1, max_row=stop - 1)
                if r[0].value is not None and number(r[0]) == spec["age_months"]]
        row = one(rows, f"{code}{SEX[sex]} {spec['age_months']}-month row")
        arms[arm] = entries(row[1:], spec[f"{arm}_n"], f"Fig.4b {code}{SEX[sex]} {spec['age_months']} mo")
    return arms, {"unit_label": text(ws["B1"]), "age_source": "Fig.4b column A", "sex_source": "Fig.4b block label"}


def matrix_cells(ws, sex, spec):
    require(text(ws["A1"]) == "Fig.4g" and "Collagen" in text(ws["A2"]) and "(%)" in text(ws["A2"]),
            "Fig.4g title or unit differs")
    arms = {}
    for arm, code in ARMS:
        row = one([r for r in ws.iter_rows() if text(r[0]) == code + SEX[sex]], f"Fig.4g {code}{SEX[sex]} row")
        arms[arm] = entries(row[1:], spec[f"{arm}_n"], f"Fig.4g {code}{SEX[sex]}")
    return arms, {"unit_label": text(ws["A2"]), "sex_source": "Fig.4g row label",
                  "age_source": f"design.yaml ({spec['age_months']} mo) from the Fig. 4g panel label; "
                                "the worksheet carries no age"}


def force_cells(ws, sex, spec):
    require(sex == "male" and text(ws["A1"]) == "Fig.4d" and "(N/cm2)" in text(ws["B1"])
            and text(ws["A2"]) == "Frequency (Hz)", "Fig.4d title, unit or frequency header differs")
    header = [c for c in ws[2][1:] if c.value is not None]
    require([text(c) for c in header] == ["SED♂", "EXE♂"], f"Fig.4d arm headers {[c.value for c in header]}")
    row = one([r for r in ws.iter_rows(min_row=3) if r[0].value is not None
               and number(r[0]) == spec["frequency_hz"]], f"Fig.4d {spec['frequency_hz']} Hz row")
    spans = {"sedentary": (header[0].column, header[1].column), "exercise": (header[1].column, ws.max_column + 1)}
    arms = {arm: entries(row[lo - 1:hi - 1], spec[f"{arm}_n"], f"Fig.4d {arm} {spec['frequency_hz']} Hz")
            for arm, (lo, hi) in spans.items()}
    return arms, {"unit_label": text(ws["B1"]), "frequency_hz": spec["frequency_hz"], "sex_source": "Fig.4d header",
                  "age_source": f"design.yaml ({spec['age_months']} mo); the worksheet carries no age"}


READERS = {"Fig.4b": grip_cells, "Fig.4g": matrix_cells, "Fig.4d": force_cells}


def describe(values):
    return {"n": len(values), "mean": statistics.mean(values), "sd": statistics.stdev(values),
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def welch(exe, sed, levels):
    """SciPy Welch t: exercise minus sedentary, Welch-Satterthwaite df."""
    r = ttest_ind(exe, sed, equal_var=False)
    d = statistics.mean(exe) - statistics.mean(sed)
    se = math.sqrt(statistics.variance(exe) / len(exe) + statistics.variance(sed) / len(sed))
    require(math.isfinite(se) and se > 0 and math.isfinite(float(r.df)), "Unestimable Welch SE or df")
    out = {"difference": d, "se": se, "df": float(r.df), "t": float(r.statistic), "p_zero": float(r.pvalue)}
    for key, level in levels.items():
        ci = r.confidence_interval(confidence_level=level)
        out[key] = [float(ci.low), float(ci.high)]
    return out


def rule(lo, hi, margin, aim):
    """Strict margin rule from brief.md DECISION RULE; touching a margin is unresolved."""
    if aim == "above":
        return "SUPPORTS" if lo > margin else "EXCLUDES" if hi < margin else "UNRESOLVED"
    return "SUPPORTS" if hi < margin else "EXCLUDES" if lo > margin else "UNRESOLVED"


def score(wb, name, spec, alpha, family):
    sex = name.rsplit("_", 1)[1]
    cells, labels = READERS[spec["sheet"]](wb[spec["sheet"]], sex, spec)
    values = {arm: [c["value"] for c in cells[arm]] for arm in cells}
    arms = {arm: {**describe(values[arm]), "entries": cells[arm]} for arm, _ in ARMS}
    coverage = 1 - alpha / family
    est = welch(values["exercise"], values["sedentary"], {"ci95": 1 - alpha, "ci_bonferroni": coverage})
    margin, aim = spec["margin"], spec["aim"]
    lo, hi = est["ci_bonferroni"]
    sed_mean = arms["sedentary"]["mean"]
    pct = (lambda x: 100 * x / sed_mean) if sed_mean != 0 else (lambda x: None)
    half95 = (est["ci95"][1] - est["ci95"][0]) / 2
    half = (hi - lo) / 2
    omissions = []
    for arm, _ in ARMS:
        for i, entry in enumerate(cells[arm]):
            kept = dict(values)
            kept[arm] = values[arm][:i] + values[arm][i + 1:]
            o = {"omitted_arm": arm, **entry}
            try:
                w = welch(kept["exercise"], kept["sedentary"], {"ci_bonferroni": coverage})
                o.update(difference=w["difference"], df=w["df"], ci_bonferroni=w["ci_bonferroni"],
                         decision=rule(*w["ci_bonferroni"], margin, aim))
            except Exception as exc:
                o.update(failure(exc))
            omissions.append(o)
    ok = [o for o in omissions if o.get("status") != "failed"]
    decision = rule(lo, hi, margin, aim)
    return {"sheet": spec["sheet"], "sex": sex, "age_months": spec["age_months"], "unit": spec["unit"],
            **labels, "contextual": bool(spec.get("contextual")), "arms": arms,
            **est, "difference_percent_of_sedentary_mean": pct(est["difference"]),
            "bonferroni_coverage": coverage, "half_width_95": half95, "half_width_bonferroni": half,
            "half_width_bonferroni_percent_of_sedentary_mean": pct(half),
            "margin": margin, "aim": aim, "margin_percent_of_sedentary_mean": pct(margin),
            "decision": decision, "decision_interval": "two-sided Bonferroni Welch, strict margin",
            "point_margin_met": est["difference"] > margin if aim == "above" else est["difference"] < margin,
            "single_entry_omission": {
                "coverage": coverage, "n_omissions": len(omissions), "n_failed": len(omissions) - len(ok),
                "difference_min": min((o["difference"] for o in ok), default=None),
                "difference_max": max((o["difference"] for o in ok), default=None),
                "decision_changes": [{k: o[k] for k in ("omitted_arm", "cell", "value", "decision")}
                                     for o in ok if o["decision"] != decision],
                "runs": omissions}}


def conjunction(parts):
    """Brief DECISION RULE: a valid exclusion suffices; support needs both components."""
    valid = [p for p in parts.values() if p["status"] == "completed"]
    if any(p["decision"] == "EXCLUDES" for p in valid):
        decision = "EXCLUDED"
    elif len(valid) < len(parts):
        decision = "UNINTERPRETABLE"
    else:
        decision = "SUPPORTED" if all(p["decision"] == "SUPPORTS" for p in valid) else "UNRESOLVED"
    points = [p["point_margin_met"] for p in valid]
    point = False if False in points else True if len(points) == len(parts) else None
    return {"decision": decision, "components": {k: p["decision"] for k, p in parts.items()},
            "both_point_margins": point}


def family_results(endpoints, alpha, family):
    raw = {k: endpoints[k].get("p_zero") for k in ENDPOINTS}
    # Holm with the original five; a missing test takes p=1 internally and stays null here.
    adjusted = multipletests([1.0 if p is None else p for p in raw.values()], alpha=alpha, method="holm")[1]
    return {"size": family, "alpha": alpha, "simultaneous_confidence_per_contrast": 1 - alpha / family,
            "method": "Holm for two-sided zero-null Welch tests; two-sided Bonferroni Welch intervals for margins",
            "endpoints": {k: {"p_zero": p, "p_holm": None if p is None else float(q)}
                          for (k, p), q in zip(raw.items(), adjusted, strict=True)}}


def issues(record, path=""):
    """Paths to technical failures; a valid but margin-crossing interval is a result."""
    if isinstance(record, dict):
        if str(record.get("status", "")).lower() in ("failed", "error", "partial_failure", "not_run"):
            yield path
        for name, value in record.items():
            yield from issues(value, f"{path}.{name}" if path else name)
    elif isinstance(record, list):
        for i, value in enumerate(record):
            yield from issues(value, f"{path}[{i}]")


def session(output):
    packages = {}
    for name in ("numpy", "scipy", "statsmodels", "openpyxl", "PyYAML"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"started_utc": datetime.now(timezone.utc).isoformat(), "entry_command": shlex.join(sys.orig_argv),
            "registered_dispatch_command": shlex.join(["python3", str(ROOT / "tools/dispatch.py"), "run",
                                                      str(BATCH / "measure.py"), "--cpu", "1", "--output-dir",
                                                      str(output.parent)]),
            "provider": "local", "cwd": str(Path.cwd()), "output": str(output), "python": sys.version,
            "platform": platform.platform(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "gpu": "unused (CPU only)", "cuda": "unused (CPU only)", "packages": packages,
            "source_sha256": {"measure.py": digest((BATCH / "measure.py").read_bytes())},
            "seeds": [], "runs": 1, "deterministic": True}


def main():
    require(len(sys.argv) == 1, "The scorer takes no script arguments; --output-dir belongs to dispatch.py")
    inputs, out = destination()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    pending = "Stage has not run"
    endpoints = {k: unavailable(pending) for k in ENDPOINTS}
    record = {"status": "running", "hypotheses": list(HYPOTHESES), "registration": REGISTRATION,
              "registration_sha256": {}, "inputs": {}, "session": session(out), "workbook": unavailable(pending),
              "endpoints": endpoints,
              "preconditions": {
                  "storage": "CIFS-backed native production cwd and output",
                  "unit": "One deposited entry per reported biological replicate (grip: mouse mean of five pulls); "
                          "intervals are conditional on independent animals per entry. Tank, cage, litter and "
                          "cross-assay identity are unknown. No outlier exclusion or imputation.",
                  "cells": "Workbook positions identify arms only; no cross-panel or cross-age pairing."}}

    def checkpoint():
        save(out, record)

    checkpoint()
    alpha, family = 0.05, len(ENDPOINTS)
    try:
        design, raw = checked_inputs(inputs, record)
        record["design"] = design
        alpha, family = check_design(design)
        wb, record["workbook"] = open_workbook(raw, design)
        record["workbook"]["status"] = "completed"
        checkpoint()
        for name in ENDPOINTS:
            endpoints[name] = stage(score, wb, name, design["endpoints"][name], alpha, family)
            checkpoint()
    except Exception as exc:
        record["error"] = failure(exc)
    record["family"] = stage(family_results, endpoints, alpha, family)
    record["decisions"] = {h: conjunction({k: endpoints[k] for k in parts}) for h, parts in HYPOTHESES.items()}
    force = endpoints["specific_force_male"]
    record["decisions"]["specific_force_male_context"] = {
        "decision": force["decision"], "point_margin_met": force.get("point_margin_met"),
        "affects_primary_hypotheses": False}
    record["unavailable_tests"] = [k for k in ENDPOINTS if endpoints[k].get("p_zero") is None]
    failed = list(issues(record))
    record["failed_stages"] = failed
    if not failed:
        record["status"] = "completed"
    else:
        record["status"] = "failed" if len(record["unavailable_tests"]) == family else "partial_failure"
    record["session"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint()
    print(json.dumps({"status": record["status"], "results": str(out)}), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
