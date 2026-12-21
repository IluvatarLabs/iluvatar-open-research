r"""Batch 150, H150A: frozen KLF2 forecast scored on the GSE267813 (PRJNA1113163) holdout.

Smoke verifies the registration, every training and metadata input and the holdout roster,
calls model.fit_and_freeze(out), and records the coefficients, forecast receipts and training-universe
separation d. It then proves that the first holdout stage fails on withheld counts without altering
that checkpoint; no holdout count file is opened. Production never trains: it verifies the smoke
receipts and model.py source, then scores the registered comparison, diagnostics and sensitivities
(brief.md). It calls model.kedlian_forecast(smoke output, out/kedlian) only when the transfer gate
passes. One deterministic run per mode: no seeds, resampling or random draws. Count parsing follows
experiments/batch_146/measure.py; ledger, persistence, Welch and Holm follow batch_149/measure.py.
Dependencies: Linux CIFS, Git, Python >= 3.11, NumPy, pandas, SciPy, PyYAML, openpyxl.
"""
import csv
import hashlib
import importlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

# design.yaml registers two local CPUs; cap BLAS threads before numerical imports (batch 146 measure.py:23-27).
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = "2"
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
REL = "experiments/batch_150"
PIN = "e272a521adebffdd9e7e96b72f499296d0273762"
EXP = "exp_150_klf2_forecast"
NAS = Path("<DATA_ROOT>")
FORECAST = "forecast.tsv.gz"
COLUMNS = ("GeneID", "symbol", "q", "x", "candidate", "prior_only", "calibrated_mean", "external_mean", "no_change")
MODELS = COLUMNS[4:]
COMPARATORS = MODELS[1:]
GENEID = r"[1-9][0-9]*"
LAI, SOFT, RUNINFO = "lai_features.tsv.gz", "GSE267813-family.soft", "klf-runs.csv"
GEO, WORKBOOK = "GSE267813_ncbi.tsv.gz", "GSE267813_counts.xlsx"
TITLE_ARM = {"CTL": "control", "KLF": "treated"}  # GEO sample titles siCTL-k and siKLF-k
WORKBOOK_ARM = {"control": "siCtrl", "treated": "siKLF2"}  # submitter workbook count headers
WITHHELD = "Smoke withholds holdout counts"
SENSITIVITIES = {"geo_seven": ("geo", True), "workbook_eight": ("workbook", False), "workbook_seven": ("workbook", True)}
STAGES = ("roster", "frozen", "libraries", "target_rna", "primary", "diagnostics", "kedlian")
SOURCES = {
    "sra": "NCBI SRA RNA-seq run-level gene counts, one file per run; object names and MD5/SHA-256 in holdout.tsv",
    "geo": "NCBI GEO-generated combined count matrix; GEO rounds counts and this matrix omits GSM8279202 (sources.md)",
    "workbook": "Submitter workbook; GEO processing notes describe HISAT2/HTSeq raw counts on GRCh38; units checked here",
}
MEASURE = ("y = mean log2(1 + CPM) depleted minus control per gene, CPM from each full library total before any gene "
           "filter. Equal-gene MSE per model; gain = baseline MSE - candidate MSE; relative gain = gain / baseline MSE.")
DECISION = ("Finite (these libraries and genes): every gain >= 0.01 passes, any gain < 0.01 fails. Conditional (library "
            "preparation sampling model), per comparator on 98.75% Bonferroni Welch intervals: upper < 0.01 "
            "operating_gain_excluded, lower >= 0.01 magnitude_supported, otherwise unresolved. Kedlian transfer requires "
            "an interpretable primary, lower KLF2 RNA and all four lower bounds strictly above 0.01.")
SAMPLING = ("Intervals are conditional on independent, approximately normal library preparations. HUVECs were pooled "
            "from donors; preparations, donors and pairing are unknown. Genes are response coordinates, not replicates. "
            "No donor-population inference.")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def need(S, *keys):
    missing = [k for k in keys if k not in S]
    require(not missing, f"Unavailable after an earlier failed stage: {missing}")
    return [S[k] for k in keys]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def destination():
    """Archival analysis module."""
    dev = NAS.stat().st_dev  # Trigger autofs, then require its backing CIFS mount (batch 149 measure.py:60-77).
    mounts = (s.split() for s in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == f"{os.major(dev)}:{os.minor(dev)}" and m[4] == str(NAS) and m[m.index("-") + 1] == "cifs"
                for m in mounts), f"{NAS} requires a mounted CIFS share")
    storage = (ROOT / "data/runs/iteration_150").resolve(strict=True)
    require(storage == (BATCH / "storage").resolve(strict=True) and storage.is_relative_to(NAS)
            and storage.stat().st_dev == dev, f"Batch storage must be iteration_150 on {NAS}: {storage}")
    ledger = Path(os.environ.get("CLAUDE_PROJECT_DIR", ""))
    require(ledger.is_absolute() and ledger.parent == storage and ledger.name in {"smoke", "production"}
            and ledger.resolve(strict=True) == ledger and ledger.is_dir() and ledger.stat().st_dev == dev,
            f"Set CLAUDE_PROJECT_DIR to {storage}/smoke or {storage}/production")
    for directory in (ledger / ".marvin", ledger / ".marvin/dispatch-jobs"):  # Dispatch may create these.
        if directory.exists() or directory.is_symlink():
            require(directory.resolve(strict=True) == directory and directory.is_dir()
                    and directory.stat().st_dev == dev, f"Invalid job ledger directory {directory}")
    out = ledger / REL
    out.mkdir(parents=True, exist_ok=True)
    require(out.resolve(strict=True) == out and out.is_dir() and out.stat().st_dev == dev, f"Invalid output directory {out}")
    return out, ledger.name, storage


def save(out, record):
    with NamedTemporaryFile("w", dir=out, prefix=".results.", delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            json.dump({EXP: record}, stream, indent=2, allow_nan=False, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(out / "results.json")
        finally:
            tmp.unlink(missing_ok=True)


def section(fn, S, *args):
    """Run one stage. Its in-memory products enter S only when its record is complete and JSON-safe."""
    try:
        record, products = fn(S, *args)
        json.dumps(record, allow_nan=False)
    except Exception as exc:
        traceback.print_exc()
        error = f"{type(exc).__name__}: {exc}"
        print(f"FAILED {fn.__name__}: {error}", file=sys.stderr, flush=True)
        return {"status": "failed", "error": error}
    S.update(products)
    return record


def registered(rel):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{PIN}:{rel}"], text=True)


def write_table(frame, stem, out):
    path = out / f"{stem}.tsv.gz"
    with NamedTemporaryFile(dir=out, prefix=f".{stem}.", suffix=".tsv.gz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        frame.to_csv(tmp, sep="\t", index=False, na_rep="NA", compression={"method": "gzip", "compresslevel": 1})
        digest = sha256(tmp.read_bytes())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return {"file": path.name, "sha256": digest}


def receipts(directory):
    return {p.relative_to(directory).as_posix(): sha256(p.read_bytes()) for p in sorted(directory.rglob("*"))
            if p.is_file() and p.name != "results.json" and not p.name.startswith(".")}


def registration(rec, mode):
    """Registered design and manifests, and a reader that returns only digest-verified bytes."""
    texts = {key: registered(path) for key, path in (("design", f"{REL}/design.yaml"), ("holdout", f"{REL}/holdout.tsv"),
                                                    ("inputs", f"{REL}/inputs.sha256"))}
    design = yaml.safe_load(texts["design"])
    require(design["holdout_manifest"] == f"{REL}/holdout.tsv" and design["input_checksums"] == f"{REL}/inputs.sha256",
            "design.yaml names different manifests")
    texts["training_design"] = registered(design["training"])
    rec["hashes"].update({f"{k}_sha256": sha256(v.encode()) for k, v in texts.items()})
    holdout = list(csv.DictReader(io.StringIO(texts["holdout"]), delimiter="\t"))
    require(design["experiment"] == EXP and design["hypothesis"] == "H150A" and tuple(design["models"]) == MODELS
            and len(design["control"]) == len(design["treated"]) == 4 and not set(design["control"]) & set(design["treated"])
            and design["geo_sensitivity_excludes"] in design["treated"],
            "Registered design does not match the H150A 4+4 five-model registration")
    expected = {}
    for line in texts["inputs"].splitlines():
        digest, rel = line.split()
        expected[rel] = {"sha256": digest}
    for row in holdout:
        expected[row["path"]] = {"sha256": row["sha256"], "md5": row["md5"]}
    names = {Path(rel).name: rel for rel in expected}
    require(len(names) == len(expected), "Pinned input file names must be unique")
    withheld = {row["path"] for row in holdout} | {names[GEO], names[WORKBOOK]}
    cache, dev = {}, NAS.stat().st_dev

    def read(rel):
        if rel in cache:
            return cache[rel]
        entry = rec["inputs"].setdefault(rel, {"expected": expected[rel]})
        if mode == "smoke" and rel in withheld:
            entry["status"] = "withheld"
            raise FileNotFoundError(f"{WITHHELD}: {rel}")
        try:
            path = (ROOT / rel).resolve(strict=True)
            require(path.is_relative_to(NAS) and path.stat().st_dev == dev, f"Input outside the mounted NAS: {rel}")
            raw = path.read_bytes()
            entry["observed"] = {k: hashlib.new(k, raw, usedforsecurity=False).hexdigest() for k in expected[rel]}
            require(entry["observed"] == expected[rel], f"Digest mismatch for {rel}")
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        entry["status"] = "verified"
        cache[rel] = raw
        return raw

    for rel in expected:
        try:
            read(rel)
        except Exception:  # Recorded in rec["inputs"] and failed_sections; the consuming stage raises again.
            pass
    training = yaml.safe_load(texts["training_design"])
    tfs = sorted({c["target"] for c in training["contrasts"].values()} | {design["target"]})  # brief: all four TFs
    return design, {"read": read, "rel": names, "withheld": withheld, "holdout": holdout, "tfs": tfs}


def lai_features(S):
    if "lai" not in S:
        S["lai"] = pd.read_csv(io.BytesIO(S["read"](S["rel"][LAI])), sep="\t", compression="gzip", dtype=str,
                               keep_default_na=False, usecols=["symbol", "GeneID", "stage"])
    return S["lai"]


def eligible(S):
    lai = lai_features(S)
    return set(lai.loc[lai["stage"] == "eligible", "GeneID"])


def target_id(S, design):
    lai = lai_features(S)
    rows = lai[lai["symbol"] == design["target"]]
    require(len(rows) == 1 and re.fullmatch(GENEID, rows["GeneID"].iloc[0]),
            f"{design['target']} needs one {LAI} symbol row with an NCBI GeneID; found {rows.to_dict('records')}")
    return rows["GeneID"].iloc[0], rows["stage"].iloc[0]


def roster(S, design):
    """Accessions and arms: design.yaml, holdout.tsv, SRA RunInfo and GEO titles must agree. No expression is read."""
    holdout, read, rel = S["holdout"], S["read"], S["rel"]
    arms = {a: sorted(r["gsm"] for r in holdout if r["arm"] == a) for a in ("control", "treated")}
    require(len(holdout) == 8 and len({r["gsm"] for r in holdout}) == len({r["run"] for r in holdout}) == 8
            and arms == {a: sorted(design[a]) for a in arms}, "holdout.tsv accessions or arms disagree with design.yaml")
    runinfo = pd.read_csv(io.BytesIO(read(rel[RUNINFO])), dtype=str, keep_default_na=False)
    project = runinfo[runinfo["BioProject"] == design["holdout"]]
    require(sorted(project["Run"]) == sorted(r["run"] for r in holdout),
            f"SRA RunInfo runs for {design['holdout']} differ from holdout.tsv")
    for r in holdout:
        hit = project[project["Run"] == r["run"]]
        require(len(hit) == 1 and hit["SampleName"].iloc[0] == r["gsm"] and hit["BioSample"].iloc[0] == r["biosample"],
                f"{r['run']} RunInfo does not name {r['gsm']} / {r['biosample']}")
    titles, current = {}, None  # Family SOFT parsing as in batch 149 measure.py:153-167.
    for line in read(rel[SOFT]).decode("utf-8", errors="replace").splitlines():
        if line.startswith("^"):
            m = re.fullmatch(r"\^SAMPLE = (GSM\d+)\s*", line)
            current = m.group(1) if m else None
            if current:
                titles.setdefault(current, [])
        elif current and line.startswith("!Sample_title = "):
            titles[current].append(line[len("!Sample_title = "):].strip())
    columns = {}
    for r in holdout:
        title = titles.get(r["gsm"], [])
        m = re.fullmatch(r"si(CTL|KLF)-([1-4])", title[0]) if len(title) == 1 else None
        require(m is not None and TITLE_ARM[m.group(1)] == r["arm"], f"{r['gsm']} GEO title {title} does not name arm {r['arm']}")
        columns[r["gsm"]] = f"{WORKBOOK_ARM[r['arm']]}-{m.group(2)}"
    require(len(set(columns.values())) == 8, f"GEO titles do not give distinct replicate numbers: {columns}")
    record = {"status": "verified", "arms": {a: list(design[a]) for a in ("control", "treated")},
              "runs": {r["gsm"]: r["run"] for r in holdout}, "geo_titles": {g: titles[g][0] for g in columns},
              "workbook_columns": columns,
              "workbook_rule": "GEO titles siCTL-k/siKLF-k map to workbook headers siCtrl-k/siKLF2-k by replicate number. "
                               "The spellings differ and no expression was used. The eight-library roster depends only on "
                               "the arm prefixes; the seven-library roster drops the header mapped to the excluded GSM."}
    return record, {"roster": record}


def load_model(expected=None):
    path = BATCH / "model.py"
    digest = sha256(path.read_bytes())
    require(expected is None or digest == expected, "model.py differs from the source that produced the frozen forecast")
    if str(BATCH) not in sys.path:
        sys.path.insert(0, str(BATCH))
    module = importlib.import_module("model")
    require(Path(module.__file__).resolve() == path, f"Imported the wrong model module: {module.__file__}")
    return module, digest


def parse_forecast(raw):
    return pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", dtype={"GeneID": str, "symbol": str},
                       keep_default_na=False, float_precision="round_trip")


def validate(F, tfs, allowed):
    """The registered forecast contract; returns numeric predictions indexed by GeneID."""
    require(isinstance(F, pd.DataFrame) and sorted(map(str, F.columns)) == sorted(COLUMNS),
            f"Forecast columns must be {COLUMNS}; found {list(getattr(F, 'columns', []))}")
    F = F.reset_index(drop=True)
    ids, symbols = F["GeneID"], F["symbol"]
    require(ids.map(lambda v: isinstance(v, str) and re.fullmatch(GENEID, v) is not None).all() and ids.is_unique,
            "Forecast GeneIDs must be unique NCBI GeneID strings")
    require(symbols.map(lambda v: isinstance(v, str) and v != "").all() and symbols.is_unique,
            "Forecast symbols must be unique nonempty strings")
    values = F[list(COLUMNS[2:])].apply(pd.to_numeric, errors="coerce").astype(float)
    bad = {c: int(n) for c, n in (~np.isfinite(values)).sum().items() if n}
    require(not bad, f"Nonfinite forecast values {bad}: a failed model prevents common scoring (brief.md)")
    require(not symbols.isin(tfs).any(), f"Forecast includes excluded TFs {sorted(set(symbols) & set(tfs))}")
    require(values["no_change"].eq(0).all(), "no_change must be identically zero")
    outside = int((~ids.isin(allowed)).sum())
    require(not outside, f"{outside} forecast GeneIDs fall outside the permitted training universe")
    return pd.concat([F[["GeneID", "symbol"]], values], axis=1).set_index("GeneID")


def training(S, design, out):
    """Smoke only: fit and freeze through model.py, then record what scoring will need before any holdout read."""
    model, digest = load_model()
    info = model.fit_and_freeze(out)
    require(isinstance(info, dict) and isinstance(info.get("forecast_sha256"), str),
            "fit_and_freeze must return a dict with forecast_sha256")
    require(not re.search(r"fail|error|partial|uninterpretable", str(info.get("status", "")), re.I),
            f"fit_and_freeze reported status {info.get('status')!r}")
    raw = (out / FORECAST).read_bytes()
    require(sha256(raw) == info["forecast_sha256"], f"{FORECAST} differs from the returned forecast_sha256")
    F = validate(parse_forecast(raw), S["tfs"], eligible(S))
    th, candidate, q = design["minimum_gain"], F["candidate"].to_numpy(), F["q"]
    separation = {}
    for b in COMPARATORS:
        d = float(np.sqrt(np.mean((candidate - F[b].to_numpy()) ** 2)))
        separation[b] = {"rms_distance_d": d, "required_baseline_rmse": (th + d * d) / (2 * d) if d else None,
                         **({} if d else {"note": "d = 0: a positive gain is impossible"})}
    record = {"status": "completed", "model_sha256": digest, "model": info,
              "forecast": {"file": FORECAST, "sha256": info["forecast_sha256"], "genes": len(F),
                           "signed_targets": {"total": int(q.ne(0).sum()), "positive_q": int(q.gt(0).sum()),
                                              "negative_q": int(q.lt(0).sum())}},
              "separation_training_universe": separation,
              "separation_rule": "A gain >= 0.01 requires baseline RMSE >= (0.01 + d^2) / (2d) (brief.md)",
              "receipts": receipts(out)}
    return record, {"forecast": F}


def frozen(S, design, storage):
    """Production only: the smoke forecast, unchanged, from the unchanged model.py source. Never retrains."""
    source = storage / "smoke" / REL
    require(source.resolve(strict=True) == source and source.is_dir(), f"Invalid smoke output directory {source}")
    smoke = json.loads((source / "results.json").read_text(encoding="utf-8"))[EXP]
    train = smoke.get("training") or {}
    require(smoke.get("status") == "smoke_verified" and smoke.get("mode") == "smoke" and smoke.get("registration") == PIN
            and train.get("status") == "completed", "The smoke ledger holds no verified training freeze for this registration")
    model = sha256((BATCH / "model.py").read_bytes())
    require(model == train["model_sha256"], "model.py differs from the source that produced the frozen forecast")
    now = receipts(source)
    changed = sorted(k for k, v in train["receipts"].items() if now.get(k) != v)
    require(not changed, f"Frozen training files changed or vanished since smoke: {changed}")
    raw = (source / FORECAST).read_bytes()
    digest = sha256(raw)
    require(digest == train["forecast"]["sha256"] == train["model"]["forecast_sha256"], "Frozen forecast digest mismatch")
    F = validate(parse_forecast(raw), S["tfs"], eligible(S))
    record = {"status": "verified", "source": str(source / FORECAST), "forecast_sha256": digest, "model_sha256": model,
              "measure_unchanged_since_smoke": smoke["hashes"]["script_sha256"] == sha256(Path(__file__).read_bytes()),
              "files_added_since_smoke": sorted(set(now) - set(train["receipts"])), "genes": len(F), "training": train}
    return record, {"forecast": F, "smoke_out": source, "model_sha256": model}


def libraries(S, design, out):
    """Batch 146 run-level parser (measure.py:140-166) on bytes that passed both pins; full-library CPM."""
    need(S, "roster")
    by_gsm = {r["gsm"]: r for r in S["holdout"]}
    series, qc, inventory = [], [], None
    for arm in ("control", "treated"):
        for gsm in design[arm]:
            r = by_gsm[gsm]
            raw, col = S["read"](r["path"]), f"{r['run']}_count"
            frame = pd.read_csv(io.BytesIO(raw), sep="\t", dtype={"Geneid": str, col: float}, keep_default_na=False,
                                float_precision="round_trip")
            require(list(frame) == ["Geneid", col], f"Wrong count header for {r['run']}: {list(frame)}")
            counts = frame.set_index("Geneid", verify_integrity=True)[col].rename(gsm)
            require(len(counts) and counts.index.str.fullmatch(GENEID).all(), f"Invalid GeneID in {r['run']}")
            require(np.isfinite(counts).all() and counts.ge(0).all(), f"Invalid count in {r['run']}")
            total = float(counts.sum())
            require(total > 0, f"Zero library depth in {r['run']}")
            if inventory is not None:
                require(len(counts) == len(inventory) and inventory.isin(counts.index).all(),
                        f"GeneID inventory differs in {r['run']}")
            inventory = counts.index if inventory is None else inventory
            series.append(counts)
            qc.append({"gsm": gsm, "run": r["run"], "arm": arm, "library_total": total,
                       "detected_genes": int(counts.gt(0).sum()), "noninteger_values": int((counts != np.floor(counts)).sum())})
    counts = pd.concat(series, axis=1)
    expr = np.log2(1 + counts / counts.sum(axis=0) * 1e6)  # Full-library denominator before any gene filter.
    noninteger = [q["gsm"] for q in qc if q["noninteger_values"]]
    if noninteger:
        print(f"WARNING: noninteger SRA run-level counts in {noninteger}", file=sys.stderr, flush=True)
    record = {"status": "completed", "source": SOURCES["sra"], "geneids": len(counts), "libraries": qc,
              "noninteger_libraries": noninteger, "artifact": write_table(pd.DataFrame(qc), "library_qc", out)}
    return record, {"counts": counts, "E": expr}


def welch(a, b, levels, shift=0.0):
    """shift + mean(a) - mean(b); Welch-Satterthwaite df; a zero-variance arm adds zero (batch 149 measure.py:261-275)."""
    require(a.size >= 2 and b.size >= 2, "Each arm needs at least two libraries")
    terms = [float(v.var(ddof=1)) / v.size if np.ptp(v) else 0.0 for v in (a, b)]
    estimate, se = float(shift + a.mean() - b.mean()), math.sqrt(sum(terms))
    out = {"estimate": estimate, "se": se, "n": [int(a.size), int(b.size)]}
    if se == 0:
        return dict(out, df=None, intervals=None, p_two_sided=None,
                    degenerate="Values constant within both arms: deterministic estimate, no interval or test")
    df = sum(terms) ** 2 / sum(v * v / (x.size - 1) for v, x in zip(terms, (a, b)) if v > 0)
    intervals = {}
    for name, level in levels.items():
        half = float(student_t.ppf(1 - (1 - level) / 2, df)) * se
        intervals[name] = {"confidence": level, "low": estimate - half, "high": estimate + half, "half_width": half}
    return dict(out, df=df, intervals=intervals, p_two_sided=float(2 * student_t.sf(abs(estimate) / se, df)), degenerate=None)


def holm(p):  # batch 149 measure.py:278-284
    order = sorted(p, key=p.get)
    adjusted, running = {}, 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[name]))
        adjusted[name] = running
    return adjusted


def contrast(values, arms, alpha):
    """Depleted minus control mean of one per-library value, with an ordinary Welch interval."""
    treated, control = (np.array([float(values[g]) for g in arms[a]]) for a in ("treated", "control"))
    return dict(welch(treated, control, {"ordinary": 1 - alpha}),
                libraries={g: float(values[g]) for g in arms["control"] + arms["treated"]})


def matrix(E, genes, arms):
    treated, control = (E.loc[genes, arms[a]].to_numpy(dtype=float) for a in ("treated", "control"))
    require(np.isfinite(treated).all() and np.isfinite(control).all(), "Nonfinite expression on the scored genes")
    return treated, control


def response(E, genes, arms):
    treated, control = matrix(E, genes, arms)
    return treated.mean(axis=1) - control.mean(axis=1)


def summary(r):
    q = np.quantile(r, [0, 0.05, 0.5, 0.95, 1])
    return {"mean": float(r.mean()), "sd_population": float(r.std()), "min": float(q[0]), "q05": float(q[1]),
            "median": float(q[2]), "q95": float(q[3]), "max": float(q[4])}


def score(E, genes, arms, F, design):
    """Equal-gene MSE of every model, the four gains and their per-library projections (brief.md)."""
    require(len(genes) > 0, "No genes to score")
    treated, control = matrix(E, genes, arms)
    y, n, th, alpha = treated.mean(axis=1) - control.mean(axis=1), len(genes), design["minimum_gain"], design["alpha"]
    pred = {m: F.loc[genes, m].to_numpy(dtype=float) for m in MODELS}
    models = {}
    for m, p in pred.items():
        mse = float(np.mean((y - p) ** 2))
        models[m] = {"mse": mse, "rmse": math.sqrt(mse), "residual": summary(y - p)}
    levels = {"ordinary": 1 - alpha, "simultaneous": 1 - alpha / len(COMPARATORS)}
    comparisons = {}
    for b in COMPARATORS:
        p, q = pred["candidate"], pred[b]
        gain = models[b]["mse"] - models["candidate"]["mse"]
        # gain = mean(b^2 - p^2) + mean_T(z) - mean_C(z), z = 2 * mean_g((p - b) * expression) per library.
        offset = float(np.mean(q * q - p * p))
        zt, zc = 2 * (p - q) @ treated / n, 2 * (p - q) @ control / n
        w = welch(zt, zc, levels, offset)
        require(math.isclose(w["estimate"], gain, rel_tol=1e-9, abs_tol=1e-12), f"Projection does not reproduce the {b} gain")
        d, rmse = float(np.sqrt(np.mean((p - q) ** 2))), models[b]["rmse"]
        bound = 2 * d * rmse - d * d
        comparisons[b] = {"gain": gain, "relative_gain": gain / models[b]["mse"] if models[b]["mse"] else None,
                          "at_least_minimum": gain >= th, "projection_offset": offset,
                          "library_projections": dict(zip(arms["treated"] + arms["control"], [*zt.tolist(), *zc.tolist()])),
                          "welch": w, "rms_distance_d": d, "attainable_gain_bound": bound, "bound_minus_gain": bound - gain,
                          "required_baseline_rmse": (th + d * d) / (2 * d) if d else None}
    return {"genes": n, "arms": arms, "models": models, "comparisons": comparisons}


def decide(scores, target, coverage, design):
    th, comps = design["minimum_gain"], scores["comparisons"]
    sims = {b: (c["welch"]["intervals"] or {}).get("simultaneous") for b, c in comps.items()}
    conditional = {b: "degenerate" if s is None else "operating_gain_excluded" if s["high"] < th
                   else "magnitude_supported" if s["low"] >= th else "unresolved" for b, s in sims.items()}
    p = {b: c["welch"]["p_two_sided"] for b, c in comps.items()}
    reasons = []
    if target.get("status") != "completed":
        reasons.append(f"{design['target']} RNA measurement unavailable: {target.get('error')}")
    elif not target["lower_in_depletion"]:
        reasons.append(f"{design['target']} mean difference is not below zero")
    if coverage["evaluation_genes"] < design["minimum_genes"]:
        reasons.append(f"{coverage['evaluation_genes']} matched outcome genes; minimum {design['minimum_genes']}")
    if coverage["signed_targets"]["evaluation"] < design["minimum_regulon_targets"]:
        reasons.append(f"{coverage['signed_targets']['evaluation']} signed {design['target']} targets; "
                       f"minimum {design['minimum_regulon_targets']}")
    finite = "pass" if all(c["gain"] >= th for c in comps.values()) else "fail"
    precision = all(s is not None and s["low"] > th for s in sims.values())
    return {"minimum_gain": th, "finite_control": finite, "conditional": conditional,
            "pattern": "uninterpretable" if reasons else "positive" if finite == "pass" else "negative",
            "uninterpretable_reasons": reasons, "holm_two_sided": holm(p) if None not in p.values() else None,
            "holm_note": None if None not in p.values() else "A degenerate test leaves the Holm family incomplete",
            "precision_qualified_pass": precision, "transfer_triggered": precision and not reasons}


def target_rna(S, design):
    counts, E = need(S, "counts", "E")
    gid, stage = target_id(S, design)
    require(gid in E.index, f"{design['target']} GeneID {gid} is absent from the SRA run-level counts")
    c = contrast(E.loc[gid], {a: list(design[a]) for a in ("control", "treated")}, design["alpha"])
    record = {"status": "completed", "symbol": design["target"], "GeneID": gid, "lai_features_stage": stage,
              "scale": "log2(1 + CPM), full-library CPM", "counts": {g: float(counts.at[gid, g]) for g in counts.columns},
              "contrast": c, "lower_in_depletion": c["estimate"] < 0}
    return record, {"target_id": gid}


def primary(S, design, out, target):
    F, E, counts, _ = need(S, "forecast", "E", "counts", "roster")
    arms = {a: list(design[a]) for a in ("control", "treated")}
    genes = F.index[F.index.isin(E.index)]
    q = F.loc[genes, "q"]
    detected = counts.loc[genes, arms["control"] + arms["treated"]].gt(0)
    coverage = {"forecast_genes": len(F), "sra_geneids": len(E), "evaluation_genes": len(genes),
                "forecast_genes_absent_from_sra": len(F) - len(genes), "evaluation_share": len(genes) / len(F),
                "zero_in_all_libraries": int((~detected.any(axis=1)).sum()),
                "zero_in_any_library": int((~detected.all(axis=1)).sum()),
                "signed_targets": {"forecast": int(F["q"].ne(0).sum()), "evaluation": int(q.ne(0).sum()),
                                   "positive_q": int(q.gt(0).sum()), "negative_q": int(q.lt(0).sum()),
                                   "detected_in_any_library": int((q.ne(0) & detected.any(axis=1)).sum())}}
    scores = score(E, genes, arms, F, design)
    treated, control = matrix(E, genes, arms)
    table = pd.DataFrame({"GeneID": genes, "symbol": F.loc[genes, "symbol"].to_numpy(), "q": q.to_numpy(),
                          "x": F.loc[genes, "x"].to_numpy(), "mean_control": control.mean(axis=1),
                          "mean_treated": treated.mean(axis=1), "observed": treated.mean(axis=1) - control.mean(axis=1),
                          **{m: F.loc[genes, m].to_numpy() for m in MODELS}})
    record = {"status": "completed", "measure": MEASURE, "decision_rule": DECISION, "sampling": SAMPLING,
              "coverage": coverage, **scores, "decision": decide(scores, target, coverage, design),
              "artifact": write_table(table, "scores", out)}
    return record, {"genes": genes, "arms": arms}


def diagnostics(S, design):
    """Signed-target strata and leave-one-library-out ranges on the fixed evaluation universe; descriptive."""
    F, E, genes, arms = need(S, "forecast", "E", "genes", "arms")
    signed = F.loc[genes, "q"].ne(0).to_numpy()
    strata = {name: score(E, genes[mask], arms, F, design) if mask.any() else {"status": "unavailable", "reason": "empty"}
              for name, mask in (("signed_targets", signed), ("remaining_genes", ~signed))}
    drops = {}
    for library in arms["control"] + arms["treated"]:
        subset = {a: [g for g in v if g != library] for a, v in arms.items()}
        drops[library] = {b: c["gain"] for b, c in score(E, genes, subset, F, design)["comparisons"].items()}
    th = design["minimum_gain"]
    ranges = {b: {"min": min(d[b] for d in drops.values()), "max": max(d[b] for d in drops.values()),
                  "all_at_least_minimum": all(d[b] >= th for d in drops.values())} for b in COMPARATORS}
    return {"status": "completed", "strata": strata, "strata_rule": "signed_targets: q != 0; remaining_genes: q == 0",
            "leave_one_library_out": {"gains": drops, "ranges": ranges}}, {}


def kedlian(S, design, out, primary_record):
    """Conditional atlas-feature substitution on the same held-out culture (brief.md); unchanged coefficients."""
    if not (primary_record.get("decision") or {}).get("transfer_triggered"):
        return {"status": "not_triggered", "primary_status": primary_record.get("status"),
                "reason": "Requires an interpretable primary, lower KLF2 RNA and all four simultaneous lower bounds "
                          "strictly above the minimum gain"}, {}
    F, E, genes, arms, source, model_sha = need(S, "forecast", "E", "genes", "arms", "smoke_out", "model_sha256")
    model, _ = load_model(model_sha)
    target = out / "kedlian"
    target.mkdir(exist_ok=True)
    frame, meta = model.kedlian_forecast(source, target)
    json.dumps(meta, allow_nan=False)
    K = validate(frame, S["tfs"], set(F.index))
    shared = genes[genes.isin(K.index)]
    require(len(shared) >= design["minimum_genes"], f"{len(shared)} shared genes; minimum {design['minimum_genes']}")
    fixed = ["q", *COMPARATORS]
    drift = float(np.abs(K.loc[shared, fixed].to_numpy() - F.loc[shared, fixed].to_numpy()).max())
    require(drift <= 1e-12, f"Kedlian prior or comparator forecasts differ from the frozen Lai values (max {drift})")
    lai, ked = score(E, shared, arms, F, design), score(E, shared, arms, K, design)
    table = pd.DataFrame({"GeneID": shared, "symbol": F.loc[shared, "symbol"].to_numpy(),
                          "observed": response(E, shared, arms), "q": F.loc[shared, "q"].to_numpy(),
                          "x_lai": F.loc[shared, "x"].to_numpy(), "x_kedlian": K.loc[shared, "x"].to_numpy(),
                          "candidate_lai": F.loc[shared, "candidate"].to_numpy(),
                          "candidate_kedlian": K.loc[shared, "candidate"].to_numpy()})
    record = {"status": "completed", "label": "Atlas-feature substitution evaluated on the same held-out culture, not "
                                              "independent biological replication",
              "metadata": meta, "model_outputs": receipts(target), "evaluation_genes": len(genes),
              "kedlian_genes": len(K), "shared_genes": len(shared), "lai": lai, "kedlian": ked,
              "gain_difference_kedlian_minus_lai": {b: ked["comparisons"][b]["gain"] - lai["comparisons"][b]["gain"]
                                                    for b in COMPARATORS},
              "artifact": write_table(table, "kedlian_scores", out)}
    return record, {}


def units(counts, label):
    """Raw-count sensitivities need finite nonnegative integers and positive full-library totals (brief.md)."""
    v = counts.to_numpy(dtype=float)
    finite = np.isfinite(v)
    with np.errstate(invalid="ignore"):
        negative, noninteger = finite & (v < 0), finite & (v != np.floor(v))
    meta = {"rows": int(v.shape[0]), "libraries": {str(c): {"nonfinite": int((~finite[:, j]).sum()),
                                                           "negative": int(negative[:, j].sum()),
                                                           "noninteger": int(noninteger[:, j].sum())}
                                                  for j, c in enumerate(counts.columns)}}
    totals = np.where(finite, v, 0).sum(axis=0)
    if finite.all() and not negative.any() and not noninteger.any() and (totals > 0).all():
        meta.update(raw_count_units_verified=True, library_totals=dict(zip(map(str, counts.columns), totals.tolist())))
        return meta, np.log2(1 + counts.astype(float) / totals * 1e6)
    meta.update(raw_count_units_verified=False,
                discrepancy=f"{label} values are not all finite nonnegative integers with positive library totals; "
                            "reported, not scored as a raw-count sensitivity")
    return meta, None


def geo_source(S, design):
    df = pd.read_csv(io.BytesIO(S["read"](S["rel"][GEO])), sep="\t", compression="gzip", dtype={"GeneID": str},
                     keep_default_na=False)
    libs = [g for g in (*design["control"], *design["treated"]) if g != design["geo_sensitivity_excludes"]]
    require(list(df.columns[:1]) == ["GeneID"] and sorted(df.columns[1:]) == sorted(libs) and df.columns.is_unique,
            f"GEO columns {list(df.columns)} are not GeneID plus {libs}")
    require(df["GeneID"].str.fullmatch(GENEID).all() and df["GeneID"].is_unique, "GEO GeneIDs must be unique NCBI GeneIDs")
    meta, E = units(df.set_index("GeneID")[libs].apply(pd.to_numeric, errors="coerce"), "GEO combined matrix")
    meta["source"] = SOURCES["geo"]
    tid = S.get("target_id")
    return meta, E, (E.loc[tid] if E is not None and tid in E.index else None)


def workbook_source(S, design):
    """Count columns only; primary genes matched by unique exact symbols; library totals over every workbook row."""
    roster, F, genes = need(S, "roster", "forecast", "genes")
    with pd.ExcelFile(io.BytesIO(S["read"](S["rel"][WORKBOOK])), engine="openpyxl") as book:
        require(len(book.sheet_names) == 1, f"Expected one workbook sheet, found {book.sheet_names}")
        sheet = book.sheet_names[0]
        df = book.parse(sheet, keep_default_na=False)
    gsm_of = {column: gsm for gsm, column in roster["workbook_columns"].items()}
    for column in ("gene_name", *gsm_of):
        hits = [str(c) for c in df.columns if str(c) == column or str(c).startswith(column + ".")]
        require(hits == [column], f"Workbook column {column!r} must occur exactly once; found {hits}")
    meta, E = units(df[list(gsm_of)].apply(pd.to_numeric, errors="coerce").rename(columns=gsm_of), "Submitter workbook")
    names = df["gene_name"].map(lambda v: v if isinstance(v, str) else "")
    unique = names[names.ne("") & ~names.duplicated(keep=False)]
    row_of = pd.Series(unique.index, index=unique.to_numpy())
    meta.update(source=SOURCES["workbook"], sheet=sheet, columns=gsm_of, named_rows=int(names.ne("").sum()),
                unique_gene_names=len(unique), column_rule=roster["workbook_rule"])
    if E is None:
        return meta, None, None
    rows = F.loc[genes, "symbol"].map(row_of)
    hit = rows.notna().to_numpy()
    matched = E.loc[rows[hit].astype(int).to_numpy()].set_axis(genes[hit], axis=0)
    tid = row_of.get(design["target"])
    return meta, matched, (E.loc[int(tid)] if tid is not None else None)


def sensitivity(S, design, out, name):
    """Secondary count source, scored with its SRA counterpart on identical genes and an identical arm roster."""
    F, E_sra, genes = need(S, "forecast", "E", "genes")
    kind, seven = SENSITIVITIES[name]
    meta, E, target = (geo_source if kind == "geo" else workbook_source)(S, design)
    drop = design["geo_sensitivity_excludes"] if seven else None
    arms = {"control": list(design["control"]), "treated": [g for g in design["treated"] if g != drop]}
    record = {"status": "unscored", "kind": kind, "arms": arms, "units": meta}
    if E is None:
        print(f"UNSCORED {name}: {meta['discrepancy']}", file=sys.stderr, flush=True)
        return record, {}
    matched = genes[genes.isin(E.index)]
    matched = matched[np.isfinite(E.loc[matched, arms["control"] + arms["treated"]].to_numpy(dtype=float)).all(axis=1)]
    src, sra = score(E, matched, arms, F, design), score(E_sra, matched, arms, F, design)
    tid, alpha = S.get("target_id"), design["alpha"]
    table = pd.DataFrame({"GeneID": matched, "symbol": F.loc[matched, "symbol"].to_numpy(),
                          "observed_source": response(E, matched, arms), "observed_sra": response(E_sra, matched, arms)})
    record.update(status="completed", label="Secondary processing sensitivity; never promoted over the primary",
                  primary_genes=len(genes), matched_genes=len(matched), finite_share=len(matched) / len(genes),
                  source_scores=src, sra_same_genes_and_roster=sra,
                  gain_difference_source_minus_sra={b: src["comparisons"][b]["gain"] - sra["comparisons"][b]["gain"]
                                                    for b in COMPARATORS},
                  target_rna={"source": contrast(target, arms, alpha) if target is not None else None,
                              "sra": contrast(E_sra.loc[tid], arms, alpha) if tid is not None else None},
                  artifact=write_table(table, f"sensitivity_{name}", out))
    return record, {}


def smoke(out, rec, S, design):
    require(rec["roster"]["status"] == "verified", f"Roster failed: {rec['roster'].get('error')}")
    pending = {k: v.get("status") for k, v in rec["inputs"].items() if k not in S["withheld"] and v.get("status") != "verified"}
    require(not pending, f"Training and metadata inputs must verify before training: {pending}")
    rec["training"] = section(training, S, design, out)
    save(out, rec)
    require(rec["training"]["status"] == "completed", f"Training failed: {rec['training'].get('error')}")
    before = json.loads((out / "results.json").read_text(encoding="utf-8"))[EXP]
    rec["libraries"] = section(libraries, S, design, out)  # Must fail on the first withheld count file.
    save(out, rec)
    disk = json.loads((out / "results.json").read_text(encoding="utf-8"))[EXP]
    require(disk["training"] == before["training"] and receipts(out) == rec["training"]["receipts"],
            "The training checkpoint changed during the withheld holdout stage")
    require(disk["libraries"].get("status") == "failed" and WITHHELD in disk["libraries"].get("error", ""),
            "The holdout stage did not fail on the withheld counts")
    opened = sorted(k for k in S["withheld"] if rec["inputs"][k]["status"] != "withheld")
    require(not opened, f"Holdout count inputs were opened in smoke: {opened}")
    rec["smoke_verification"] = {"status": "passed", "preserved": ["training", "training receipts"],
                                 "expected_failure": "libraries", "holdout_counts_opened": False,
                                 "biological_endpoints_run": False}
    return "smoke_verified"


def measure(out, mode, storage, rec):
    design, S = registration(rec, mode)
    rec["design"] = design
    rec["roster"] = section(roster, S, design)
    save(out, rec)
    if mode == "smoke":
        return smoke(out, rec, S, design)
    rec["frozen"] = section(frozen, S, design, storage)
    save(out, rec)
    require(rec["frozen"]["status"] == "verified", "No holdout counts are parsed without a verified frozen forecast")
    rec["libraries"] = section(libraries, S, design, out)
    rec["target_rna"] = section(target_rna, S, design)
    rec["primary"] = section(primary, S, design, out, rec["target_rna"])
    save(out, rec)  # The primary persists before any diagnostic or sensitivity stage runs.
    rec["diagnostics"] = section(diagnostics, S, design)
    save(out, rec)
    rec["kedlian"] = section(kedlian, S, design, out, rec["primary"])
    save(out, rec)
    sens = rec["sensitivities"] = {}
    for name in SENSITIVITIES:
        sens[name] = section(sensitivity, S, design, out, name)
        save(out, rec)
    failed = [f"input:{k}" for k, v in rec["inputs"].items() if v.get("status") != "verified"]
    failed += [k for k in STAGES if rec[k]["status"] == "failed"]
    failed += [f"sensitivity:{k}" for k, v in sens.items() if v["status"] == "failed"]
    rec["failed_sections"] = failed
    rec["unscored_sensitivities"] = {k: v["units"]["discrepancy"] for k, v in sens.items() if v["status"] == "unscored"}
    if failed:
        print(f"PARTIAL FAILURE in {failed}", file=sys.stderr, flush=True)
    return "partial_failure" if failed else "completed"


def main():
    out, mode, storage = destination()
    rec = {"status": "running", "mode": mode, "hypothesis": "H150A", "registration": PIN, "inputs": {},
           "runs": 1, "seeds": [], "random_draws": 0,
           "hashes": {"script_sha256": sha256(Path(__file__).read_bytes()),
                      "git_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()},
           "environment": {"python": sys.version, "platform": platform.platform(), "command": [sys.executable, *sys.argv],
                           "cwd": str(Path.cwd()), "cpu_affinity": sorted(os.sched_getaffinity(0)), "blas_threads": 2,
                           "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "PyYAML", "openpyxl")},
                           "gpu": "unused", "cuda": "unused"}}
    save(out, rec)
    try:
        rec["status"] = measure(out, mode, storage, rec)
    except Exception as exc:
        traceback.print_exc()
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    save(out, rec)
    print(f"{EXP} {rec['status']}: {out / 'results.json'}", flush=True)
    return int(rec["status"] not in {"completed", "smoke_verified"})


if __name__ == "__main__":
    sys.exit(main())
