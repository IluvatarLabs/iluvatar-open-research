"""Batch 146 entry point for configured local CPU dispatch.
"""

import argparse
import copy
import hashlib
import importlib
import io
import json
import os
import platform
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

# design.yaml registers two local CPUs. Set these before any numerical imports,
# including those in the helpers and their R subprocesses.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "2"
sys.dont_write_bytecode = True

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
STORAGE = BATCH / "storage"
SOURCES = STORAGE / "sources"
EXP = "exp_146_vascular_benchmark"
REGISTRATION = "fb01035498c2fe4301d6281439b57d70fa00ba6d"
# The committed design fixes sample assignments. The digest list then fixes
# the exact manifest, annotation, Hallmark collection and both atlases.
REGISTRATION_SHA = {
    "design.yaml": "151f618b950d275aa0808c19daef53a1b77cab82d3ff293fcf549ff8ca51f410",
    "inputs.sha256": "e3ef451d17c611ab0493c211368d5d1372a375dd7c688c4f706d7068d242f3ea",
}
ANNOTATION = SOURCES / "Homo_sapiens.gene_info.gz"
LAI = ROOT / "data/Vascular_scsn_RNA.h5ad"
KEDLIAN = ROOT / "data/NA_Endothelium_SMC.h5ad"
HALLMARK = SOURCES / "hallmark.gmt"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def nas_path(path):
    device = NAS.stat().st_dev  # Trigger autofs before checking its backing filesystem.
    devno = f"{os.major(device)}:{os.minor(device)}"
    mounts = (line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == devno and m[4] == str(NAS) and m[m.index("-") + 1] == "cifs" for m in mounts),
            f"{NAS} must be a live CIFS mount")
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(NAS) and resolved.stat().st_dev == device,
            f"Expected a path on the mounted NAS: {path} resolves to {resolved}")
    return resolved


def destination():
    storage = nas_path(STORAGE)
    require(storage == nas_path(ROOT / "data/runs/iteration_146"), f"Wrong batch storage: {storage}")
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ""))
    require(root.is_absolute() and root.is_dir() and root.name in {"smoke", "production"}
            and root.resolve() == storage / root.name,
            f"Set CLAUDE_PROJECT_DIR to the existing {storage}/smoke or {storage}/production ledger")
    out = storage / root.name / "experiments" / BATCH.name
    require(out.resolve() == out, f"Ledger output resolves outside its named directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return nas_path(out), root.name == "smoke"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected, receipts, *, on_nas=False):
    actual = sha256(nas_path(path) if on_nas else path)
    require(actual == expected, f"SHA-256 mismatch for {path}: expected {expected}, observed {actual}")
    receipts[str(path.relative_to(ROOT))] = actual


def registration(receipts):
    import yaml

    for name, digest in REGISTRATION_SHA.items():
        verify_file(BATCH / name, digest, receipts)
    pins = {}
    for line in (BATCH / "inputs.sha256").read_text().splitlines():
        digest, name = line.split()
        pins[ROOT / name] = digest
    manifest = BATCH / "inputs.tsv"
    verify_file(manifest, pins[manifest], receipts)

    def verify_input(path):
        # Pins and receipts use the repository spelling, even for NAS symlinks.
        verify_file(path, pins[path], receipts, on_nas=True)

    verify_input(ANNOTATION)
    return yaml.safe_load((BATCH / "design.yaml").read_text()), verify_input


def atomic_tsv(frame, path, **kwargs):
    path = Path(path)
    # Retain the destination suffix so pandas infers the same compression.
    with tempfile.NamedTemporaryFile(dir=nas_path(path.parent), suffix="-" + path.name, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        kwargs.setdefault("sep", "\t")
        frame.to_csv(tmp, **kwargs)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_libraries(config, out):
    import numpy as np
    import pandas as pd

    manifest = pd.read_csv(BATCH / "inputs.tsv", sep="\t", dtype=str, keep_default_na=False)
    require(len(manifest) == 34, "The registration requires 34 libraries")
    for key in ("sample", "biosample", "run"):
        require(manifest[key].ne("").all() and manifest[key].is_unique, f"Missing or duplicate {key}")
    expected = [(sample, spec["project"], contrast, arm)
                for contrast, spec in config["contrasts"].items()
                for arm in ("treated", "control") for sample in spec[arm]]
    actual = manifest[["sample", "project", "contrast", "arm"]].itertuples(index=False, name=None)
    require(sorted(expected) == sorted(actual), "Sample, project or arm membership disagrees with design.yaml")

    series = []
    inventory = None
    qc = []
    for row in manifest.itertuples(index=False):
        source = SOURCES / f"{row.run}.counts.tsv"
        entry = {**row._asdict(), "file": source.name}
        qc.append(entry)
        try:
            raw = nas_path(source).read_bytes()  # Parse the bytes that passed the manifest checksum.
            require(hashlib.sha256(raw).hexdigest() == row.sha256, f"Count SHA-256 mismatch: {source}")
            col = f"{row.run}_count"
            frame = pd.read_csv(io.BytesIO(raw), sep="\t", dtype={"Geneid": str, col: float},
                                keep_default_na=False, float_precision="round_trip")
            require(list(frame) == ["Geneid", col] and isinstance(frame.index, pd.RangeIndex),
                    f"Wrong count header or extra fields for {row.run}")
            counts = frame.set_index("Geneid", verify_integrity=True)[col].rename(row.sample)
            require(len(counts) and counts.index.str.fullmatch(r"[1-9][0-9]*").all(), f"Invalid GeneID: {source}")
            require(np.isfinite(counts).all() and counts.ge(0).all(), f"Invalid count: {source}")
            total = float(counts.sum())
            require(np.isfinite(total) and total > 0, f"Invalid library depth: {source}")
            if inventory is not None:
                require(len(counts) == len(inventory) and inventory.isin(counts.index).all(),
                        f"GeneID inventory differs: {source}")
            entry.update(status="completed", total=total, detections=int(counts.gt(0).sum()))
        except Exception as exc:
            entry.update(failure(exc))
            continue
        if inventory is None:
            inventory = counts.index
        series.append(counts)

    counts = pd.concat(series, axis=1) if series else pd.DataFrame()
    counts.index.name = "GeneID"
    name = "library_qc.tsv.gz"
    atomic_tsv(pd.DataFrame(qc), out / name, index=False)
    return counts, {"artifact": name, "libraries": qc, "genes": len(counts) if series else None,
                    "registered_libraries": len(manifest), "valid_libraries": len(series),
                    "failed_runs": [entry["run"] for entry in qc if entry["status"] == "failed"],
                    "arm_sizes": {contrast: {arm: sum(s in counts.columns for s in spec[arm])
                                             for arm in ("control", "treated")}
                                  for contrast, spec in config["contrasts"].items()}}


def load_symbols(inventory):
    import pandas as pd

    annotation = pd.read_csv(ANNOTATION, sep="\t", dtype=str, keep_default_na=False,
                             usecols=["#tax_id", "GeneID", "Symbol"])
    human = annotation.loc[annotation["#tax_id"] == "9606", ["GeneID", "Symbol"]]
    pairs = human.loc[~human.Symbol.isin(["", "-"])].drop_duplicates()
    require(pairs.GeneID.str.fullmatch(r"[1-9][0-9]*").all(), "Invalid GeneID in human NCBI symbol map")
    ambiguous = pairs.GeneID.duplicated(keep=False) | pairs.Symbol.duplicated(keep=False)
    symbols = pairs.loc[~ambiguous].set_index("GeneID")["Symbol"].rename("symbol")
    require(len(symbols) > 0, "No one-to-one human NCBI Symbol/GeneID mappings")
    matched = int(symbols.index.isin(inventory).sum())
    return symbols, {"symbol_column": "Symbol", "human_rows": len(human), "distinct_symbol_geneid_pairs": len(pairs),
                     "ambiguous_pairs": int(ambiguous.sum()), "one_to_one_reference": len(symbols),
                     "inventory_gene_ids": len(inventory), "matched_gene_ids": matched,
                     "unmapped_inventory_ids": len(inventory) - matched,
                     "reference_ids_absent_from_inventory": len(symbols) - matched}


def save(out, record):
    payload = json.dumps({EXP: record}, allow_nan=False, indent=2)
    with tempfile.NamedTemporaryFile("w", dir=out, prefix=".results.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(out / "results.json")
        finally:
            tmp.unlink(missing_ok=True)


def failure(exc):
    traceback.print_exc()
    return {"status": "failed", "exception": type(exc).__name__, "reason": str(exc)}


def failed_subarms(value):
    """Preserve partial estimates even when a helper reports a nested arm failure."""
    if isinstance(value, dict):
        status = str(value.get("status", "")).lower()
        if any(token in status for token in ("fail", "error", "partial", "incomplete")) or value.get("errors"):
            return True
        return any(failed_subarms(item) for item in value.values())
    return isinstance(value, list) and any(failed_subarms(item) for item in value)


class SmokeFault(RuntimeError):
    """Identifiable injected exception, distinct from any real verification failure."""


def run_arm(name, counts, symbols, config, verify_input, out, record, *, smoke=False):
    try:
        if smoke:
            raise SmokeFault("Induced secondary-stage exception after verified inputs")
        if name == "prediction":
            verify_input(LAI)
        source = BATCH / f"{name}.py"
        sources = (source, BATCH / "differential.R") if name == "expression" else (source,)
        for script in sources:
            record["sha256"][str(script.relative_to(ROOT))] = sha256(script)
        module = importlib.import_module(name)
        require(Path(module.__file__).resolve() == source, f"Wrong {name} helper: {module.__file__}")
        arm_config = copy.deepcopy(config)
        arm_config.update(_verify_input=verify_input, _atomic_tsv=atomic_tsv)
        result = module.run(counts.copy(), symbols.copy(), arm_config, out)
        require(isinstance(result, dict) and isinstance(result.get("status"), str), f"{name} omitted status")
        json.dumps(result, allow_nan=False)
        record[name] = result
        return result["status"].lower() in {"ok", "success", "complete", "completed"} and not failed_subarms(result)
    except Exception as exc:
        record[name] = failure(exc)
        return False
    finally:
        save(out, record)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    out, smoke = destination()
    sys.path.insert(0, str(BATCH))
    record = {"status": "running", "mode": "smoke" if smoke else "production", "registration": REGISTRATION,
              "source_root": str(ROOT), "out": str(out), "sha256": {}, "versions": {"python": platform.python_version()},
              "started_utc": datetime.now(timezone.utc).isoformat(), "inputs": {"status": "running"}}
    save(out, record)
    try:
        for pkg in ("pandas", "numpy", "PyYAML", "scipy", "h5py", "anndata"):
            try:
                record["versions"][pkg] = metadata.version(pkg)
            except metadata.PackageNotFoundError:
                record["versions"][pkg] = None
        record["sha256"][str((BATCH / "measure.py").relative_to(ROOT))] = sha256(BATCH / "measure.py")
        config, verify_input = registration(record["sha256"])
        counts, library_qc = load_libraries(config, out)
        record["inputs"]["library_qc"] = library_qc
        require(library_qc["valid_libraries"], "All registered count libraries failed verification")
        symbols, mapping_qc = load_symbols(counts.index)
        record["inputs"]["symbol_mapping"] = mapping_qc
        failed_runs = library_qc["failed_runs"]
        if smoke:
            require(not failed_runs, f"Smoke requires all registered count libraries; failed: {failed_runs}")
            for path in (LAI, HALLMARK, KEDLIAN):
                verify_input(path)
        record["inputs"]["status"] = "partial_failure" if failed_runs else "completed"
        save(out, record)
        if smoke:
            run_arm("expression", counts, symbols, config, verify_input, out, record, smoke=True)
            persisted = json.loads((out / "results.json").read_text())[EXP]
            require(persisted["inputs"] == record["inputs"] and persisted["expression"]["exception"] == "SmokeFault"
                    and persisted["expression"]["status"] == "failed", "Input checkpoint or expected exception missing")
            record["smoke_verification"] = {"status": "passed", "preserved": "inputs", "expected_failure": "expression",
                                            "biological_endpoints_run": False}
            record["status"] = "smoke_verified"
        else:
            failed = ["inputs"] if failed_runs else []
            for name in ("prediction", "expression"):
                if not run_arm(name, counts, symbols, config, verify_input, out, record):
                    failed.append(name)
            record["failed_stages"] = failed
            record["status"] = "partial_failure" if failed else "completed"
    except Exception as exc:
        if record["inputs"]["status"] == "running":
            record["inputs"]["status"] = "failed"
        record["error"] = failure(exc)
        record["status"] = "failed"
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save(out, record)
    print(f"{EXP} {record['status']}: {out / 'results.json'}", flush=True)
    return int(record["status"] not in {"completed", "smoke_verified"})


if __name__ == "__main__":
    sys.exit(main())
