"""Score one previously issued predictor against the registered public arrays."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import yaml

sys.dont_write_bytecode = True
from array_inputs import load_arrays
from scoring import score_arrays

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    config_path = HERE / "design.yaml"
    config = yaml.safe_load(config_path.read_text())
    output = (ROOT / config["output"]).resolve()
    production = (HERE / "storage" / "production").resolve(strict=True)
    nas = Path("<DATA_ROOT>")
    mounts = subprocess.check_output(
        ["findmnt", "-rnT", str(production), "-o", "TARGET,FSTYPE"], text=True
    ).splitlines()
    if (f"{nas} cifs" not in mounts or not production.is_relative_to(nas)
            or Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve() != production
            or not output.is_relative_to(production)):
        raise RuntimeError("The registered production directory must be on the mounted CIFS share.")

    forecast = ROOT / config["forecast"]
    matrix = ROOT / config["matrix"]
    ledger = {path: sha for sha, path in (
        line.split(maxsplit=1) for line in (ROOT / config["freeze_manifest"]).read_text().splitlines()
    )}
    if ledger[config["forecast"]] != config["forecast_sha256"]:
        raise ValueError("The registered predictor does not match the original freeze.")
    for key, path in (("matrix", matrix), ("forecast", forecast)):
        if digest(path) != config[key + "_sha256"]:
            raise ValueError(f"Input digest mismatch for {key}")
    x, predictions, target, qc = load_arrays(matrix, forecast, config)
    scores = score_arrays(x, predictions, target, qc, config)
    experiment = config["experiments"][0]["id"]
    record = {
        "status": "completed", "hypothesis": config["hypothesis"], "series": config["series"],
        "samples": config["samples"], "run_count": 1, "seeds": [],
        "environment": {"python": platform.python_version(), **{
            name: version(name) for name in ("numpy", "pandas", "scipy", "PyYAML")
        }},
        "provenance": {"matrix_sha256": config["matrix_sha256"],
                       "forecast_sha256": config["forecast_sha256"],
                       "code_sha256": {p.name: digest(p) for p in
                           (Path(__file__), HERE / "array_inputs.py", HERE / "scoring.py", config_path)}},
        "qc": qc, "scores": scores
    }
    payload = json.dumps({experiment: record}, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as temp:
        temp.write(payload)
        saved = Path(temp.name)
    saved.replace(output)
    print(f"Collected {experiment} from {x.shape[0]} arrays and {x.shape[1]} complete features.")


if __name__ == "__main__":
    main()
