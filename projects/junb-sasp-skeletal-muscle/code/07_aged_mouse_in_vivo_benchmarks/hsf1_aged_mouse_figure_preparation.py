"""The two full-page PNGs and both independent reader files live in inputs/landmarks.
"""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


BATCH = Path(__file__).resolve().parent
REL = Path("experiments/batch_159")
NAS = Path("<DATA_ROOT>")
PDF = {"grip": "PMC12931205.1.pdf", "stain": "ADVS-13-e10368-s001.pdf"}
MANIFEST_SHA256 = "d64cc60b4e7900fbe406a87e3fed40ae562c90fec24bf639887e26378782d033"
PAGE, DPI = 10, 300


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mounted_stage(name):
    """Use batch 156's CWD contract and batch 158's live CIFS check under autofs."""
    store = (BATCH / "storage").resolve(strict=True)
    registered = (BATCH.parents[1] / "data/runs/iteration_159").resolve(strict=True)
    stage = Path.cwd().resolve()
    require(store == registered and store.is_relative_to(NAS) and stage == store / name,
            f"Expected the iteration_159/{name} CWD on {NAS}, got {stage}")
    mounts = subprocess.check_output(["findmnt", "-rnT", str(stage), "-o", "TARGET,FSTYPE"], text=True)
    require(f"{NAS} cifs" in mounts.splitlines(), f"Missing live CIFS mount for {stage}")
    inputs = store / "inputs"
    require(inputs.resolve(strict=True) == inputs and inputs.stat().st_dev == stage.stat().st_dev,
            f"Redirected inputs: {inputs}")
    return stage, inputs


def pdf_pins():
    path = BATCH / "inputs.sha256"
    manifest = path.read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA256, "Registered input manifest changed")
    entries = dict(line.split()[::-1] for line in manifest.decode().splitlines())
    return {k: entries[f"data/runs/iteration_159/inputs/{name}"] for k, name in PDF.items()}


def main():
    stage, inputs = mounted_stage("prepare")
    out, landmarks = stage / REL, inputs / "landmarks"
    pins = pdf_pins()
    for key, name in PDF.items():
        path = inputs / name
        require(path.resolve(strict=True) == path and digest(path) == pins[key],
                f"Original PDF failed verification: {path}")
    for folder in (out, landmarks):
        require(folder.resolve() == folder, f"Redirected directory: {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        require(folder.stat().st_dev == stage.stat().st_dev, f"Expected NAS directory: {folder}")

    version = subprocess.run(["pdftoppm", "-v"], capture_output=True, text=True, check=True)
    record = {"page": PAGE, "dpi": DPI, "page_box": "MediaBox", "origin": "top left, x right, y down",
              "renderer": (version.stderr or version.stdout).splitlines()[0], "images": {}}
    with tempfile.TemporaryDirectory(dir=landmarks) as tmp:
        for key, name in PDF.items():
            prefix = Path(tmp) / key
            image_path = prefix.with_suffix(".png")
            args = ["pdftoppm", "-f", str(PAGE), "-l", str(PAGE), "-singlefile", "-r", str(DPI), "-png"]
            entry = {"pdf": name, "pdf_sha256": pins[key], "render_options": args[1:],
                     "path": f"landmarks/{key}.png"}
            record["images"][key] = entry
            try:
                subprocess.run([*args, inputs / name, prefix], check=True)
                with Image.open(image_path) as im:
                    width, height = im.size
                    require(im.format == "PNG" and min(width, height) > 0, f"Invalid PNG: {key}")
                    im.verify()
                entry.update(sha256=digest(image_path), width_px=width, height_px=height)
                image_path.replace(landmarks / f"{key}.png")
                entry["status"] = "ok"
            except (OSError, ValueError, RuntimeError, SyntaxError, subprocess.CalledProcessError) as exc:
                entry.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    success = all(entry["status"] == "ok" for entry in record["images"].values())
    record["status"] = "ok" if success else "failed"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        result = Path(tmp) / "results.json"
        result.write_text(json.dumps({"exp_159_render": record}, indent=2, allow_nan=False) + "\n")
        result.replace(out / result.name)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
