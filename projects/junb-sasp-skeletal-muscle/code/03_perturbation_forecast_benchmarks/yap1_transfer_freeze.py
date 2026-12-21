"""Training-only H158A freeze. All model choices are in brief.md.
"""
import gzip
import hashlib
import importlib.util
import io
import json
import os
import platform
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
REL = Path("experiments") / BATCH.name
EXP = "exp_158_yap1_freeze"
REGISTRATION = "06ec570799a7957d799ae0d0a96a4e04a5bfb085"
REGISTERED = {
    "brief.md": "2aa1b63c6a1e78e634405a6f1cbb425d153a2c3b1f8072ea42001d931a0064c3",
    "design.yaml": "80ddd21216a03ff91746c8e16213d6e9271be21e2b2b48bae08baad435fdc596",
    "inputs.sha256": "2251123f3159645e63f828bd0f522d10bc6a7dcf814b4eece7f5c7b6ba301455",
}
HELPER = "experiments/batch_157/forecast.py"
ANCESTRY = "experiments/batch_157/frozen.sha256"
FORECAST, FREEZE = "forecast.tsv.gz", "freeze.json"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    require(actual == expected, f"{path}: expected {expected}, observed {actual}")
    return path


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def setup():
    for name, digest in REGISTERED.items():
        checked(BATCH / name, digest)
    pins = {name: digest for digest, name in
            (line.split() for line in (BATCH / "inputs.sha256").read_text().splitlines())}
    prior = module("forecast157", checked(ROOT / HELPER, pins[HELPER]))
    return yaml.safe_load((BATCH / "design.yaml").read_text()), pins, prior


def destination(mode):
    # Same live CIFS check as batch 157, including when autofs also reports a mount.
    from subprocess import check_output

    storage = (BATCH / "storage").resolve(strict=True)
    nas = Path("<DATA_ROOT>")
    mounts = check_output(["findmnt", "-rnT", str(storage), "-o", "TARGET,FSTYPE"], text=True)
    require(storage == (ROOT / "data/runs/iteration_158").resolve(strict=True)
            and storage.is_relative_to(nas) and f"{nas} cifs" in mounts.splitlines(),
            f"Batch 158 storage must be on the mounted CIFS share: {storage}")
    ledger = Path(os.environ["CLAUDE_PROJECT_DIR"])
    require(ledger.is_absolute() and ledger.resolve(strict=True) == storage / mode,
            f"Set CLAUDE_PROJECT_DIR to {storage / mode}")
    out = storage / mode / REL
    require(out.resolve() == out, f"Redirected batch output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def publish(path, data, *, immutable=False):
    """Publish complete bytes by same-directory rename. An identical freeze can resume."""
    digest = hashlib.sha256(data).hexdigest()
    if immutable and path.exists():
        checked(path, digest)
    else:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as fh:
            tmp = Path(fh.name)
            try:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
                fh.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return digest


def json_bytes(record):
    return (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()


def genes_from(raw):
    genes = pd.read_csv(io.BytesIO(raw), compression="gzip", sep="\t", usecols=["GeneID", "symbol"],
                        dtype=str, keep_default_na=False)
    require(genes["GeneID"].str.fullmatch("[1-9][0-9]*").all() and genes["GeneID"].is_unique
            and genes["symbol"].ne("").all() and genes["symbol"].is_unique, "Invalid frozen gene registry")
    return genes


def screen(path, digest, labels, genes):
    """Align by exact batch 157 source symbol; retain only registry rows and requested columns.

    Read the original header before pandas can mangle duplicate labels. The
    256-row parser block bounds temporary memory; it has no statistical effect.
    """
    symbols = pd.Index(genes["symbol"])
    seen = np.zeros(len(symbols), dtype=bool)
    result = np.empty((len(symbols), len(labels)), dtype=np.float64)
    with path.open("rb") as raw:
        actual = hashlib.file_digest(raw, "sha256").hexdigest()
        require(actual == digest, f"{path}: expected {digest}, observed {actual}")
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) as stream:
            header = stream.readline().decode().rstrip("\r\n").split("\t")
            require(header[1:2] == ["genes"], "Unexpected GSE210681 header")
            counts = Counter(header[2:])
            bad = [t for t in labels if counts[t] != 1]
            require(not bad, f"Missing or ambiguous perturbation columns: {bad}")
            positions = {t: i for i, t in enumerate(header[2:], 2)}
            cols = [positions[t] for t in labels]
            for block in pd.read_csv(stream, sep="\t", header=None, usecols=[1, *cols], chunksize=256,
                                     dtype={1: str, **dict.fromkeys(cols, np.float64)}):
                loc = symbols.get_indexer(block[1].str.rpartition(":")[0])
                rows = loc[loc >= 0]
                require(len(np.unique(rows)) == len(rows) and not seen[rows].any(),
                        "Ambiguous registered output symbol in the screen")
                result[rows] = block.loc[loc >= 0, cols].to_numpy()
                seen[rows] = True
    require(seen.all(), f"Registered symbols missing from screen: {symbols[~seen].tolist()}")
    return result


def freeze(out):
    design, pins, prior = setup()
    inputs = {}
    registry, roster = design["prior_registry"], design["prior_roster"]
    ledger = prior._manifest(checked(ROOT / ANCESTRY, pins[ANCESTRY]))
    for path in (HELPER, registry, roster):
        require(ledger[path] == pins[path], f"157 and 158 disagree on {path}")
    old = json.loads(prior._verified(roster, pins, inputs))
    require(old["sha256"] == pins[registry] and old["code_sha256"] == pins[HELPER],
            "157 freeze receipt does not match its registered code and registry")
    genes = genes_from(prior._verified(registry, pins, inputs))
    names, target = old["training"]["targets"], design["target"]["symbol"]
    require(len(genes) == old["output"]["genes"] == 11450 and len(set(names)) == len(names) == 1942
            and names.count(target) == 1 and not genes["symbol"].isin(names).any(),
            "157 registry or target roster disagrees with the registered design")
    train = [name for name in names if name != target]
    labels = ["mean_" + s for s in old["atlas"]["labels"]]
    table = pd.read_csv(io.BytesIO(prior._verified(design["atlas"], pins, inputs)), sep="\t", compression="gzip",
                        usecols=["symbol", *labels], dtype=str, keep_default_na=False)
    require(len(labels) == len(set(labels)) == 20, "Expected 20 distinct registered Lai coordinates")
    profiles, counts = prior._atlas(table["symbol"], table[labels].replace("NA", "nan").to_numpy(dtype=float))
    stages = prior._status(names, profiles, counts, training=True)
    require(stages.eq("eligible").all(), f"Invalid Lai target coordinates: {stages[stages != 'eligible'].to_dict()}")
    ranks = prior._ranks(profiles.loc[train, :].to_numpy())
    query = prior._ranks(profiles.loc[[target], :].to_numpy())[0]

    source = design["training"]
    path = prior._mounted(ROOT / source)
    values = screen(path, pins[source], [target, *train], genes)
    inputs[source] = {"sha256": pins[source], "resolved": str(path), "bytes": path.stat().st_size}
    require(np.isfinite(values[:, 1:]).all(), "Nonfinite control coefficient on the 157 registry")
    keep = np.isfinite(values[:, 0])
    require(keep.any(), "No finite direct YAP1 coefficients on the registered outputs")
    response = values[keep, 1:].T
    knn, details = prior._knn(ranks, query, train, response, design["neighbors"])
    model = Ridge(alpha=design["ridge_alpha"], fit_intercept=old["model"]["ridge"]["fit_intercept"])
    with threadpool_limits(limits=design["compute"]["cpu"]):
        model.fit(prior._units(ranks), response)
        ridge = model.predict(prior._units(query)[None, :])[0]
    forecast = genes.loc[keep, ["GeneID", "symbol"]].assign(
        direct=values[keep, 0], knn=knn, mean=response.mean(axis=0), ridge=ridge)
    require(np.isfinite(forecast.iloc[:, 2:].to_numpy()).all(), "Nonfinite forecast after fitting")
    data = prior._tsv(forecast)
    record = {
        "status": "frozen", "registration": REGISTRATION, "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": inputs, "genealogy": {name: pins[name] for name in (ANCESTRY, HELPER, registry, roster)},
        "target": target, "orientation": "depletion", "training": {"targets": train, "excluded": [target]},
        "neighbors": [entry["symbol"] for entry in details["neighbours"]], "neighbor_details": details,
        "parameters": {**old["model"], "neighbors": design["neighbors"], "ridge": {
            **old["model"]["ridge"], "alpha": model.alpha, "fit_intercept": model.fit_intercept},
            "lai_labels": old["atlas"]["labels"], "source": "batch_158/brief.md and design.yaml at " + REGISTRATION},
        "counts": {"prior_targets": len(names), "fitted_targets": len(train), "registered_genes": len(genes),
                   "nonfinite_direct_excluded": int((~keep).sum()), "issued_genes": len(forecast)},
        "excluded_direct_geneids": genes.loc[~keep, "GeneID"].tolist(),
        "file": FORECAST, "columns": list(forecast), "sha256": hashlib.sha256(data).hexdigest(),
    }
    receipt = json_bytes(record)
    publish(out / FORECAST, data, immutable=True)
    publish(out / FREEZE, receipt, immutable=True)
    return record


def kedlian(out, frozen):
    """Production-only portability. Any failure leaves the primary receipt alone."""
    dest = destination("production")
    require(Path(out).resolve(strict=True) == dest, "Unexpected Kedlian output directory")
    frozen = Path(frozen).resolve(strict=True)
    require(frozen == (BATCH / "storage").resolve() / "freeze" / REL, "Unexpected frozen input directory")
    report = {}
    try:
        design, pins, prior = setup()
        record = json.loads((frozen / FREEZE).read_bytes())
        raw = (frozen / FORECAST).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == record["sha256"], "Issued forecast checksum mismatch")
        genes = genes_from(raw)
        target, k = design["target"]["symbol"], design["neighbors"]
        source = design["training"]
        prior_roster = json.loads(prior._verified(design["prior_roster"], pins, {}))
        train = [s for s in prior_roster["training"]["targets"] if s != target]
        require(record["training"]["targets"] == train, "Frozen training roster differs from 157 minus YAP1")
        batch146 = ROOT / "experiments/batch_146"
        atlas_pins = prior._manifest(checked(batch146 / "inputs.sha256",
            "e3ef451d17c611ab0493c211368d5d1372a375dd7c688c4f706d7068d242f3ea"))
        config = yaml.safe_load(checked(ROOT / prior.DESIGN_146,
            prior_roster["inputs"][prior.DESIGN_146]["sha256"]).read_bytes())
        atlas_path = checked(prior._mounted(ROOT / prior.KEDLIAN_H5AD), atlas_pins[prior.KEDLIAN_H5AD])
        atlas = module("prediction146", checked(batch146 / "prediction.py",
            "e07e9a10649c37d6d8c1807ab0a868caa2a6fa529d0058525f2bd989c3c76b06"))
        report.update(frozen_sha256=record["sha256"], atlas_sha256=atlas_pins[prior.KEDLIAN_H5AD],
                      training_sha256=pins[source], frozen_genes=len(genes), atlas={})
        _, symbols, means = atlas._atlas_means("kedlian", config, report["atlas"])
        require(report["atlas"]["file"] == str(atlas_path), "Kedlian reader used a different atlas")
        symbols = symbols.mask(symbols.isna() | symbols.str.strip().isin(["", "-"]))
        profiles, counts = prior._atlas(symbols, means.to_numpy().T)
        stages = prior._status(train, profiles, counts, training=True)
        eligible = stages.index[stages.eq("eligible")].tolist()
        query_stage = str(prior._status([target], profiles, counts, training=False)[target])
        report.update(target_profile=query_stage, frozen_targets=len(train), eligible_targets=eligible,
                      excluded_targets=stages[stages != "eligible"].to_dict())
        require(query_stage == "eligible" and len(eligible) >= k,
                f"Kedlian YAP1 stage {query_stage}, {len(eligible)} eligible training targets, {k} required")
        response = screen(prior._mounted(ROOT / source), pins[source], eligible, genes).T
        require(np.isfinite(response).all(), "Nonfinite Kedlian training response on frozen genes")
        knn, details = prior._knn(prior._ranks(profiles.loc[eligible].to_numpy()),
                                  prior._ranks(profiles.loc[[target]].to_numpy())[0], eligible, response, k)
        require(np.isfinite(knn).all(), "Nonfinite Kedlian forecast")
        series = pd.Series(knn, index=pd.Index(genes["GeneID"]), name="knn")
        neighbors = [entry["symbol"] for entry in details["neighbours"]]
        report.update(status="completed", neighbors=neighbors, neighbor_details=details,
                      shared_with_lai=sorted(set(neighbors).intersection(record["neighbors"])),
                      issued_genes=len(series), file="kedlian.tsv.gz")
        report["sha256"] = publish(dest / report["file"], prior._tsv(series.reset_index()))
    except Exception as exc:
        report.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        publish(dest / "kedlian.json", json_bytes(report))
        raise
    publish(dest / "kedlian.json", json_bytes(report))
    return series


def main():
    out = destination("freeze")
    result = {"hypothesis": "H158A", "mode": "freeze", "registration": REGISTRATION,
              "seeds": [], "deterministic": True, "runs": 1}
    try:
        result["environment"] = {"command": [sys.executable, *sys.argv], "python": platform.python_version(),
                                 "platform": platform.platform(), "cwd": str(Path.cwd()), "output": str(out),
                                 "device": "local CPU", "gpu": None, "cuda": None,
                                 "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn",
                                                                      "PyYAML", "threadpoolctl")}}
        record = freeze(out)
        result.update(status="completed", sha256=record["sha256"], counts=record["counts"],
                      receipts={FORECAST: record["sha256"], FREEZE: hashlib.sha256(json_bytes(record)).hexdigest()})
    except Exception as exc:
        result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        publish(out / "results.json", json_bytes({EXP: result}))


if __name__ == "__main__":
    main()
