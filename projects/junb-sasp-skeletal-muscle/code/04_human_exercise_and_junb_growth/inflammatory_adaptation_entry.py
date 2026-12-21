"""Verify and run the two registered clinical measurements in a native NAS attempt."""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from importlib import import_module, metadata
from pathlib import Path


BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
MANIFEST = BATCH / "inputs.sha256"
ARMS = (
    ("exp_172_strength_rna", "strength", "vonruff-S5.xlsx"),
    ("exp_172_older_cells", "cells", "aas/ahmadi-ku.pdf"),
)


def require_cifs(path: Path) -> Path:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(NAS):
        raise ValueError(f"Expected a path on the registered NAS: {resolved}")
    subprocess.run(
        ["findmnt", "-T", str(resolved), "-t", "cifs", "-n"],
        check=True, stdout=subprocess.DEVNULL,
    )
    return resolved


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_hash(manifest: str, source: str) -> str:
    # Select by the complete registered path. A bad sibling row belongs to its own arm.
    matches = []
    for line in manifest.splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2 and fields[1] == source:
            matches.append(fields[0])
    if len(matches) != 1 or not re.fullmatch(r"[0-9a-f]{64}", matches[0]):
        raise ValueError(f"Expected one SHA-256 entry for {source}")
    return matches[0]


def arm_package_versions(module_name: str) -> dict:
    packages = {
        "strength": ("numpy", "scipy", "statsmodels", "openpyxl"),
        "cells": ("numpy", "scipy", "pdfplumber", "pdfminer.six", "pypdfium2", "Pillow"),
    }
    versions = {}
    for name in packages[module_name]:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


def save_results(path: Path, records: dict) -> None:
    # A reader sees only whole checkpoints. The temporary file and result share a mount.
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> int:
    storage = require_cifs(BATCH / "storage")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve(strict=True)
    if attempt.parent != storage or not attempt.name.startswith("attempt."):
        raise ValueError("Expected a fresh batch 172 attempt under storage")
    output_dir = require_cifs(attempt / "experiments" / BATCH.name)
    if not output_dir.is_relative_to(attempt):
        raise ValueError("Output directory resolves outside this attempt")
    results = output_dir / "results.json"
    if os.path.lexists(results):
        raise FileExistsError(results)

    # The local adapter records the CPU request but does not pin the worker.
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    environment = {
        "python": sys.version, "platform": platform.platform(),
        "command": [sys.executable, *sys.argv], "provider": "local", "cpu": 1,
    }
    code_hashes = {name: sha256(BATCH / name) for name in ("measure.py", "submit.sh", "design.yaml")}
    records = {key: {"status": "pending"} for key, _, _ in ARMS}
    for key, module_name, filename in ARMS:
        source = BATCH / "storage" / "inputs" / filename
        source_name = source.relative_to(ROOT).as_posix()
        provenance = {"source": source_name, "environment": environment.copy(), "sha256": code_hashes.copy()}
        provenance["environment"]["packages"] = arm_package_versions(module_name)
        record = records[key]
        record.update(status="running", provenance=provenance, output_dir=key)
        save_results(results, records)
        try:
            manifest = MANIFEST.read_bytes()
            hashes = provenance["sha256"]
            hashes[MANIFEST.name] = hashlib.sha256(manifest).hexdigest()
            expected = expected_hash(manifest.decode("utf-8"), source_name)
            provenance["expected_source_sha256"] = expected
            source = require_cifs(source)
            hashes[source_name] = sha256(source)
            if hashes[source_name] != expected:
                raise ValueError(f"Input SHA-256 mismatch for {source_name}")

            module_file = BATCH / f"{module_name}.py"
            hashes[module_file.name] = sha256(module_file)
            module = import_module(module_name)
            arm_dir = output_dir / key
            arm_dir.mkdir()
            metrics = module.measure(source, arm_dir)
            if not isinstance(metrics, dict):
                raise TypeError(f"{module_name}.measure must return a dictionary")
            json.dumps(metrics, allow_nan=False)
            record.update(status="completed", scientific_status=metrics.get("scientific_status", metrics.get("verdict")), metrics=metrics)
        except (Exception, SystemExit) as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        except KeyboardInterrupt:
            record.update(status="failed", error="KeyboardInterrupt: measurement interrupted")
            save_results(results, records)
            raise
        save_results(results, records)
        print(key, record["status"], record.get("scientific_status", ""), record.get("error", ""), flush=True)
    return int(any(record["status"] != "completed" for record in records.values()))


if __name__ == "__main__":
    sys.exit(main())
