"""Registered batch 090. Dispatch with --cpu 1 --timeout 300 --output-dir experiments/batch_090/run."""

import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from statistics import fmean

import yaml


BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
REGISTRATION = "2f299d79a2dd85a7c6f5f2b7bc551f44062e5704"
# Hashes of the two machine-readable contracts in the registration commit.
DESIGN_SHA = "8021b21b089e7453fe49aaaa44ee96ed63cfe2071ffcee66a370d966903c6554"
MANIFEST_SHA = "25b24765cd35710c29e1421fb95d32d516a4a5522ade30111174fd0546eefbf5"
GROUPS = ("negative_control", "siATF3")
RETINAL_OUTPUTS = ("contrasts", "literal_prediction", "downstream_given_reduction",
                   "leave_one_library_out", "leave_one_panel_gene_out")
TRAINING_DEPS = {
    "geo_eligibility": ("training_counts", "training_geo"),
    "training_key": ("training_counts", "training_geo", "author_html"),
    "unstratified": ("training_counts", "training_geo", "hgnc"),
    "class_summaries": ("training_counts", "training_geo", "hgnc", "author_html"),
    "fixed_mix_interval": ("training_counts", "training_geo", "hgnc", "author_html"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def on_nas(path, within=NAS):
    """Resolve the actual file or directory, including symlinks and nested mounts."""
    real = path.resolve(strict=True)
    require(real.is_relative_to(within), f"{real} is outside {within}")
    mount = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(real), "-o", "TARGET,FSTYPE"], text=True
    ).splitlines()
    # autofs can list its trigger before the effective CIFS mount at the same path.
    require(mount and mount[-1].split() in ([str(NAS), "cifs"], [str(NAS), "smb3"]),
            f"expected live CIFS NAS for {real}, observed {mount}")
    return real


def verified_inputs(design, data_root):
    manifest = ROOT / design["input_manifest"]
    try:
        raw = manifest.read_bytes()
        observed = hashlib.sha256(raw).hexdigest()
        require(observed == MANIFEST_SHA, f"manifest digest {observed} != {MANIFEST_SHA}")
        pairs = (line.split(None, 1) for line in raw.decode().splitlines())
        entries = {relative: sha for sha, relative in pairs}
        require(set(entries) == set(design["inputs"].values()), "manifest and design paths differ")
        manifest_error = None
    except (OSError, ValueError) as exc:
        entries, manifest_error = {}, str(exc)

    paths, records = {}, {}
    for key, relative in design["inputs"].items():
        rec = records[key] = {"path": relative, "expected_sha256": entries.get(relative)}
        paths[key] = None
        try:
            if manifest_error is not None:
                raise ValueError(manifest_error)
            path = on_nas(ROOT / relative, within=data_root)
            require(path.is_file(), f"{path} is not a regular input file")
            rec.update(resolved_path=str(path), bytes=path.stat().st_size, sha256=digest(path))
            require(rec["sha256"] == entries[relative],
                    f"{key} digest {rec['sha256']} != {entries[relative]}")
            paths[key] = path
            rec["status"] = "verified"
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            rec.update(status="failed", reason=str(exc))
    return paths, records


def retinal_geo(path, groups):
    expected = {alias: (gsm, group) for group in GROUPS for alias, gsm in groups[group].items()}
    records, titles = {}, set()
    for block in re.split(r"(?m)(?=^\^)", path.read_text(encoding="utf-8")):
        if not block.startswith("^SAMPLE"):
            continue
        lines = block.splitlines()
        accession = re.fullmatch(r"\^SAMPLE = (GSM\d+)", lines[0])
        require(accession, f"malformed SOFT record {lines[0]!r}")
        gsm = accession[1]
        fields = {}
        for field in ("description", "title", "geo_accession"):
            prefix = f"!Sample_{field} = "
            matches = [line[len(prefix):] for line in lines if line.startswith(prefix)]
            require(len(matches) == 1, f"{gsm}: expected one {field}, got {matches}")
            fields[field] = matches[0]
        alias, title = fields["description"], fields["title"]
        label = re.fullmatch(r"HRMECs,(siNC|siATF3),rep([1-4])", title)
        require(label, f"{gsm}: invalid condition or replicate in {title!r}")
        group = "negative_control" if label[1] == "siNC" else "siATF3"
        require(fields["geo_accession"] == gsm and expected.get(alias) == (gsm, group),
                f"SOFT disagrees with registration: {(alias, gsm, group)}")
        require(alias not in records and title not in titles, f"duplicate library {alias} / {title}")
        records[alias] = {"gsm": gsm, "title": title, "condition": group, "replicate": int(label[2])}
        titles.add(title)
    require(records.keys() == expected.keys(), f"missing retinal records: {expected.keys() - records.keys()}")
    return records


def retinal_counts(path, records, ids):
    from openpyxl import load_workbook  # A missing Excel reader affects only this arm.

    raw, rows = {}, []
    with closing(load_workbook(path, read_only=True, data_only=True)) as book:
        require(len(book.worksheets) == 1, f"expected one count sheet, got {book.sheetnames}")
        sheet = book.worksheets[0]
        it = sheet.values
        banner, header = next(it), next(it)
        require(banner[0] == "fastp-siATF3_HRMEC_GeneExpressionMatrix.count"
                and all(v is None for v in banner[1:]), f"unexpected matrix banner {banner}")
        require(header[0] is None and all(isinstance(v, str) and v.endswith(".genes.results")
                for v in header[1:]), f"invalid library header {header}")
        columns = [v.removesuffix(".genes.results") for v in header[1:]]
        require(len(columns) == len(records) and set(columns) == records.keys(),
                f"workbook libraries do not match registered GEO records: {columns}")
        totals, detected = [0.0] * len(columns), [0] * len(columns)
        stable_ids = set(ids.values())
        for number, (row_id, *counts) in enumerate(it, 3):
            require(isinstance(row_id, str) and row_id, f"missing feature ID at Excel row {number}")
            require(len(counts) == len(columns), f"wrong number of counts at row {number}")
            for j, value in enumerate(counts):
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid count at {row_id}, {columns[j]}: {value!r}")
                totals[j] += value
                detected[j] += value > 0
            rows.append(row_id)
            stable, _, symbol = row_id.partition("_")
            if stable in stable_ids or symbol in ids:
                require(ids.get(symbol) == stable and symbol not in raw,
                        f"ambiguous, duplicate or discordant HGNC row {row_id}")
                raw[symbol] = counts
    require(raw.keys() == ids.keys(), f"missing registered rows: {sorted(ids.keys() - raw.keys())}")
    require(all(math.isfinite(v) and v > 0 for v in totals), f"invalid column totals {totals}")
    inventory = {"sheet": sheet.title, "banner": banner[0], "columns": list(header[1:]),
                 "n_rows": len(rows), "n_libraries": len(columns), "row_ids": rows}
    return columns, totals, detected, raw, inventory


def run_retinal(design, inputs):
    groups, panel = design["retinal"], design["panel"]
    symbols = [*design["readouts"], *panel]
    ids = json.loads(inputs["hgnc"].read_text(encoding="utf-8"))
    require(isinstance(ids, dict) and ids.keys() == set(symbols)
            and all(isinstance(v, str) and re.fullmatch(r"ENSG\d{11}", v) for v in ids.values())
            and len(set(ids.values())) == len(symbols), "invalid or ambiguous HGNC stable-ID mapping")
    samples = retinal_geo(inputs["retinal_geo"], groups)
    columns, totals, detected, raw, inventory = retinal_counts(inputs["retinal_counts"], samples, ids)
    for j, alias in enumerate(columns):
        values = {s: raw[s][j] for s in symbols}
        expression = {s: math.log2(1 + 1_000_000 * v / totals[j]) for s, v in values.items()}
        expression["panel"] = fmean(expression[s] for s in panel)
        samples[alias].update(total=totals[j], detected_features=detected[j],
                              raw_counts=values, readouts=expression)

    def contrast(values, omit=None):
        means = [fmean(values[a] for a in groups[g] if a != omit) for g in GROUPS]
        return means[1] - means[0]

    readouts = {s: {a: samples[a]["readouts"][s] for a in columns} for s in [*symbols, "panel"]}
    contrasts = {s: contrast(x) for s, x in readouts.items()}
    directions = {s: "negative" if v < 0 else "positive" if v > 0 else "zero" for s, v in contrasts.items()}
    summaries = {}
    for g in GROUPS:
        summaries[g] = {}
        for s, values in readouts.items():
            arm = [values[a] for a in groups[g]]
            summaries[g][s] = {"mean": fmean(arm), "min": min(arm), "max": max(arm)}

    by_library = {s: {a: contrast(readouts[s], omit=a) for a in columns} for s in ("JUNB", "panel")}
    by_gene = {}
    for omit in panel:
        reduced = {a: fmean(readouts[s][a] for s in panel if s != omit) for a in columns}
        by_gene[omit] = contrast(reduced)
    nonnegative = [s for s in ("ATF3", "JUNB", "panel") if contrasts[s] >= 0]
    verdict = "refuted" if nonnegative else "supported"
    why = f"nonnegative contrasts: {', '.join(nonnegative)}" if nonnegative else "all three contrasts are negative"
    reduced_target = contrasts["ATF3"] < 0
    outputs = {
        "contrasts": {"status": "completed", "direction": groups["direction"], "values": contrasts,
                      "signs": directions, "within_group": summaries},
        "literal_prediction": {"status": "completed", "verdict": verdict, "reason": why},
        "downstream_given_reduction": {"status": "completed", "verdict": verdict if reduced_target else "uninterpretable",
                                       "reason": why if reduced_target else "ATF3 contrast is nonnegative"},
        "leave_one_library_out": {"status": "completed", "values_by_omitted_library": by_library,
                                  "ranges": {s: [min(v.values()), max(v.values())] for s, v in by_library.items()}},
        "leave_one_panel_gene_out": {"status": "completed", "values_by_omitted_gene": by_gene,
                                     "range": [min(by_gene.values()), max(by_gene.values())]},
    }
    return {"status": "completed", "hypothesis": design["hypotheses"]["retinal"], "outputs": outputs,
            "scale": design["scale"], "panel": panel, "stable_ids": ids, "matrix": inventory, "samples": samples,
            "unit": "released library", "n_by_group": {g: len(groups[g]) for g in GROUPS},
            "scope": "Independent donor N and processing blocks are unknown. Sensitivities are descriptive."}


def write_result(path, result, data_root):
    directory = on_nas(path.parent, within=data_root)
    fd, staged = tempfile.mkstemp(dir=directory, prefix=".results.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            json.dump(result, tmp, allow_nan=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(staged, path)
    finally:
        Path(staged).unlink(missing_ok=True)


def main():
    started = datetime.now(timezone.utc).isoformat()
    data_root = on_nas(ROOT / "data")
    source = (BATCH / "design.yaml").read_bytes()
    require(hashlib.sha256(source).hexdigest() == DESIGN_SHA, "design differs from registration")
    design = yaml.safe_load(source)
    dest = ROOT / design["output"]
    dest = on_nas(dest.parent, within=data_root) / dest.name
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(design["compute"]["cpu"])
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limits = [n for n in (soft, hard, 70 * 1024**3) if n != resource.RLIM_INFINITY]
    resource.setrlimit(resource.RLIMIT_AS, (min(limits), hard))

    inputs, records = verified_inputs(design, data_root)
    versions = {}
    for package in ("PyYAML", "openpyxl", "numpy", "scipy", "lxml"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    provenance = {"registration": REGISTRATION, "design_sha256": DESIGN_SHA,
                  "registered_manifest_sha256": MANIFEST_SHA, "run_py_sha256": digest(Path(__file__)),
                  "inputs": records, "python": sys.version, "packages": versions, "command": [sys.executable, *sys.argv],
                  "compute": design["compute"], "address_space_limit_bytes": min(limits), "seeds": [],
                  "started_utc": started, "data_root": str(data_root), "output": str(dest)}
    retinal, training = design["experiments"]
    result = {"status": "running", "provenance": provenance,
              retinal: {"status": "not_run"}, training: {"status": "not_run"}}
    write_result(dest, result, data_root)
    for name in (retinal, training):
        dependencies = (dict.fromkeys(RETINAL_OUTPUTS, ("retinal_counts", "retinal_geo", "hgnc"))
                        if name == retinal else TRAINING_DEPS)
        errors = {output: {key: records[key]["reason"] for key in keys if inputs[key] is None}
                  for output, keys in dependencies.items()}
        errors = {output: failed for output, failed in errors.items() if failed}
        try:
            if name == retinal:
                require(not errors, f"unavailable retinal inputs: {errors.get('contrasts')}")
                arm = run_retinal(design, inputs)
            else:
                provenance["training_py_sha256"] = digest(BATCH / "training.py")
                from training import run_training
                arm = run_training(design, inputs)
            require(isinstance(arm, dict) and arm.get("status") in ("completed", "partial", "failed"),
                    f"{name} returned an invalid status")
            require(not (errors and arm["status"] == "completed"), f"{name} claimed completion with unavailable inputs")
            json.dumps(arm, allow_nan=False)  # A malformed return must not invalidate the other arm's JSON.
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            unavailable = {out: {"status": "failed", "reason": reason} for out in dependencies}
            if name == retinal:
                for out in ("literal_prediction", "downstream_given_reduction"):
                    unavailable[out]["verdict"] = "uninterpretable"
                arm = {"status": "failed", "reason": reason, "outputs": unavailable}
            else:
                unavailable["training_key"]["verdict"] = "unknown"
                arm = {"status": "failed", "reason": reason, **unavailable}
        outputs = arm["outputs"] if name == retinal else arm
        for out, failed in errors.items():
            if out in outputs:
                outputs[out]["input_errors"] = failed
        if errors:
            arm["input_errors_by_output"] = errors
        result[name] = arm
        if name == training:
            states = {result[n]["status"] for n in (retinal, training)}
            status = "completed" if states == {"completed"} else "failed" if states == {"failed"} else "partial"
            result.update(status=status, exit_code={"completed": 0, "partial": 2, "failed": 1}[status],
                          finished_utc=datetime.now(timezone.utc).isoformat())
        write_result(dest, result, data_root)
    summary = {"status": result["status"], "exit_code": result["exit_code"], "results": str(dest),
               "arms": {n: result[n]["status"] for n in (retinal, training)}}
    print(json.dumps(summary, allow_nan=False))
    return result["exit_code"]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"batch 090 failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
