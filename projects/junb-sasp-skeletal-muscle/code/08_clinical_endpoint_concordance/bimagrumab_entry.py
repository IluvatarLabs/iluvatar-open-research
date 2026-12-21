"""Run the two registered clinical summaries with the project's local dispatcher."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version

import yaml


BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
SOURCES = BATCH / "storage" / "sources"
NAS = Path("<DATA_ROOT>")
ARMS = {
    "exp_169_joint_recovery": ("joint", ("community-bioc.xml", "pubmed.xml")),
    "exp_169_gait_margins": ("gait", ("NCT02333331.json", "NCT02152761.json")),
}


def main():
    design = yaml.safe_load((BATCH / "design.yaml").read_text())
    out = (ROOT / design["output"]).resolve()
    if not out.is_relative_to(NAS) or not SOURCES.resolve().is_relative_to(NAS):
        raise RuntimeError("Both sources and output must resolve to the mounted NAS")
    subprocess.run(["findmnt", "-T", str(out.parent), "-t", "cifs", "-n"],
                   check=True, stdout=subprocess.DEVNULL)
    if out.exists():
        raise FileExistsError(out)
    if [item["id"] for item in design["experiments"]] != list(ARMS):
        raise ValueError("Registered experiment IDs differ from the two scorers")
    manifest = {}
    for line in (ROOT / design["input_manifest"]).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        path = ROOT / name
        if path.parent != SOURCES or path.name in manifest:
            raise ValueError(f"Unexpected source path: {name}")
        manifest[path.name] = digest
    if set(manifest) != {name for _, files in ARMS.values() for name in files}:
        raise ValueError("Registered and required source files differ")
    environment = {
        "python": platform.python_version(),
        "statsmodels": version("statsmodels"),
        "provider": "local CPU", "cores_requested": 1, "seeds": [],
    }
    if environment["statsmodels"] != "0.14.6":
        raise RuntimeError("Installed interval implementation differs from registered version")
    from importlib import import_module

    results = {}
    for experiment, (module, files) in ARMS.items():
        record = results[experiment] = {"environment": environment, "inputs": {}}
        try:
            for name in files:
                actual = hashlib.sha256((SOURCES / name).read_bytes()).hexdigest()
                record["inputs"][name] = actual
                if actual != manifest[name]:
                    raise ValueError(f"Input hash mismatch: {name}")
            record["metrics"] = import_module(module).measure(SOURCES)
            json.dumps(record["metrics"], allow_nan=False)
            record["status"] = "completed"
        except Exception as exc:
            record.pop("metrics", None)
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as handle:
        json.dump(results, handle, allow_nan=False, indent=2)
        handle.write("\n")
    os.replace(handle.name, out)
    for experiment, record in results.items():
        print(experiment, record["status"], record.get("error", ""))
    return int(any(record["status"] != "completed" for record in results.values()))


if __name__ == "__main__":
    sys.exit(main())
