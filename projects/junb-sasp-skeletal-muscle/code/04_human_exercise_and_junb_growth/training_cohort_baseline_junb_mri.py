#!/usr/bin/env python3
"""exp_143_baseline_junb: baseline JUNB CPM versus MRI response class in GSE277819 (H143A).

Registered: experiments/batch_143/brief.md, design.yaml, inputs.sha256 and sources.md define every
estimand, gate and decision boundary. The pinned batch_090 training.py (digest in inputs.sha256) is executed from
its verified bytes for the GEO/raw-column key, both author design tables and the full-file count reader; the
batch_090 archive (same manifest) is the concordance reference.

Exit 0 when every section ran, including a registered UNINTERPRETABLE outcome (CPM floor shortfall or a
constant residual rank vector), which is reported without any association. Exit 1 when any identity,
provenance or computational check raised; the error is recorded and completed sections are kept.
"""
import hashlib
import json
import os
import platform
import resource
import shlex
import subprocess
import sys
import tempfile
import types
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"  # design.yaml compute: cpu 1; set before numpy loads.
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

BATCH = Path(__file__).resolve().parent
REPO = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
PIN = "e7298d2a4c687a8abafb37ca731ebfab2ad3c31b"
EXP = "exp_143_baseline_junb"
DOCS = ("brief.md", "design.yaml", "inputs.sha256", "sources.md")
# Manifest roles; the first four are the input keys training.py reads (batch_090/design.yaml:6-11).
INPUTS = {"training_geo": "data/runs/iteration_089/sources/GSE277819_gsm.soft",
          "training_counts": "data/runs/iteration_090/sources/GSE277819_raw_counts.txt.gz",
          "author_html": "data/runs/iteration_090/sources/DE_PLIER_analysis.html",
          "hgnc": "data/runs/iteration_090/sources/hgnc_ids.json",
          "training_py": "experiments/batch_090/training.py",
          "archive": "experiments/batch_090/results.json"}
CONDITIONS = ["Baseline", "1set", "4set"]  # GEO condition values, batch_090/design.yaml:22.
PHENOTYPE = {  # brief.md:17, sources.md:5. Low/medium/high order is the design class order.
    "L1_L4": ("low", "neither trained leg exceeded the authors' 3.27% MRI threshold"),
    "L1_H4": ("medium", "only the four-set leg exceeded the threshold"),
    "H1_H4": ("high", "both legs exceeded the threshold and the between-dose gap exceeded 3.27 percentage points")}
SENSITIVITIES = ["unadjusted_rank", "within_sex_rank", "leave_one_participant_out_reranked"]
ALPHA = 0.05  # brief.md:19: one primary test, two-sided alpha 0.05.
MEMORY = 70 * 1024**3  # Owner compute ceiling: local 70 GB.
D = T090 = None  # The pinned design.yaml and batch_090 training.py module, set in registered().


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sign(value):
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


# ---------------------------------------------------------------- destination and writer (batch_142 pattern)

def destination():
    """Archival analysis module."""
    dev = NAS.stat().st_dev  # Also triggers the autofs mount.
    device = f"{os.major(dev)}:{os.minor(dev)}"
    mounts = (line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == device and m[4] == str(NAS) and m[m.index("-") + 1] == "cifs" for m in mounts),
            f"{NAS} is not mounted as CIFS")
    storage = (BATCH / "storage").resolve(strict=True)
    require(storage == (REPO / "data/runs/iteration_143").resolve(strict=True)
            and storage.is_relative_to(NAS) and storage.stat().st_dev == dev, f"wrong batch storage {storage}")
    root = storage / "production"
    out = root / "experiments/batch_143/results.json"
    require(os.environ.get("CLAUDE_PROJECT_DIR") == str(root)
            and out.parent.resolve(strict=True) == out.parent and out.parent.stat().st_dev == dev
            and not out.is_symlink(), f"expected CLAUDE_PROJECT_DIR={root} and an existing real {out.parent}")
    return out


def checkpoint(out, record):
    def refuse(value):
        raise TypeError(f"cannot serialize {type(value).__name__}")

    with tempfile.NamedTemporaryFile("w", dir=out.parent, prefix=".results.", suffix=".tmp", delete=False,
                                     encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump({EXP: record}, f, default=refuse, allow_nan=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)


class Run:
    """Independent sections, each checkpointed: a completed section survives any later failure.
    A section may return its own status (undefined) for a registered non-estimate."""

    def __init__(self, out, record):
        self.out, self.record = out, record

    def save(self):
        checkpoint(self.out, self.record)

    def arm(self, name, fn, *args):
        try:
            data = fn(*args)
            json.dumps(data, allow_nan=False)  # A non-finite or unserializable value fails this section only.
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.record["errors"][name] = error
            self.record["arms"][name] = {"status": "failed", "error": error}
            print(f"{EXP} {name}: {error}", file=sys.stderr, flush=True)
            data = None
        else:
            self.record["arms"][name] = {"status": "completed", **data}
        self.save()
        return data

    def skip(self, names, reason):
        for name in names:
            self.record["arms"][name] = {"status": "unassessed", "reason": reason}
        self.save()

    def finish(self, pattern):
        record = self.record
        record["registered_pattern"] = pattern
        record["finite_decision"] = {"POSITIVE": "supported", "NEGATIVE": "refuted"}.get(pattern, "not_estimated")
        record["status"] = "completed"
        if record["errors"]:
            done = any(a["status"] == "completed" for a in record["arms"].values())
            record["status"] = "partial_failure" if done else "failed"
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        self.save()
        print(json.dumps({"experiment": EXP, "status": record["status"], "output": str(self.out),
                          "errors": record["errors"]}), flush=True)
        return int(record["status"] != "completed")


# ---------------------------------------------------------------- registration and inputs

def registered(record, out):
    """Pinned documents and design, NAS inputs matching the pinned manifest, batch_090 code from verified bytes."""
    global D, T090
    import yaml

    docs = {}
    for name in DOCS:
        rel = f"experiments/batch_143/{name}"
        docs[name] = subprocess.check_output(["git", "-C", str(REPO), "show", f"{PIN}:{rel}"])
        require((REPO / rel).read_bytes() == docs[name], f"{rel} differs from {PIN}")
    D = yaml.safe_load(docs["design.yaml"])
    perm, boot, gen = D["permutation"], D["bootstrap"], D["random_generator"]
    require(D["experiment"] == EXP and D["hypothesis"] == "H143A"
            and D["input_digests"] == "experiments/batch_143/inputs.sha256" and D["baseline_per_person"] == 1
            and D["profiles"] == 3 * D["participants"] and D["classes"] == list(PHENOTYPE)
            and D["class_codes"] == [0, 1, 2] and D["sex_codes"] == ["1", "2"]
            and D["target"] == {"symbol": "JUNB", "ensembl": "ENSG00000171223"}
            and D["required_above_or_equal"] == D["participants"]
            and [sum(row) for row in D["class_sex_counts"]] == [boot["sample_size_each"]] * 3
            and perm["stratification"] == "sex" and perm["sidedness"] == "two" and perm["plus_one"] is True
            and boot["stratification"] == "response_class" and boot["interval"] == [2.5, 97.5]
            and boot["percentile_method"] == "linear" and gen["family"] == "PCG64"
            and gen["independent_initialization_per_procedure"] is True and D["sensitivities"] == SENSITIVITIES
            and D["compute"]["provider_order"] == ["local"] and D["compute"]["cpu"] == 1
            and (REPO / D["results_file"]).resolve() == out,
            "design.yaml differs from what this script implements")
    record["registration_sha256"] = {name: hashlib.sha256(blob).hexdigest() for name, blob in docs.items()}
    record["design"] = D

    manifest = [line.split(None, 1) for line in docs["inputs.sha256"].decode().splitlines()]
    require(sorted(rel for _, rel in manifest) == sorted(INPUTS.values()), f"unexpected manifest {manifest}")
    role = {rel: key for key, rel in INPUTS.items()}
    nas_dev, paths, blobs = NAS.stat().st_dev, {}, {}
    for digest, rel in manifest:
        path = (REPO / rel).resolve(strict=True)
        on_nas = path.is_relative_to(NAS) and path.stat().st_dev == nas_dev
        require(on_nas or not rel.startswith("data/"), f"data input outside the CIFS share: {path}")
        blob = path.read_bytes()
        actual = hashlib.sha256(blob).hexdigest()
        record["inputs"][role[rel]] = {"path": rel, "resolved": str(path), "on_cifs": on_nas, "bytes": len(blob),
                                       "expected_sha256": digest, "sha256": actual}
        require(actual == digest, f"{rel}: SHA-256 {actual} differs from manifest")
        paths[role[rel]] = path
        blobs[role[rel]] = blob
    module = types.ModuleType("batch_090_training")
    module.__file__ = str(paths["training_py"])
    exec(compile(blobs["training_py"], module.__file__, "exec"), module.__dict__)  # Exactly the verified bytes.
    T090 = module
    # training.py re-opens these paths after hashing, as batch_090/run.py did; the archive is parsed from its bytes.
    return {k: paths[k] for k in ("training_geo", "training_counts", "author_html", "hgnc")}, blobs["archive"]


def environment(out):
    versions = {}
    for package in ("numpy", "scipy", "lxml", "PyYAML"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    command = ["python3", "tools/dispatch.py", "run", "experiments/batch_143/measure.py", "--cpu", "1",
               "--output-dir", str(out.parent)]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return {"provider": "local", "cpu_requested": 1, "affinity": sorted(os.sched_getaffinity(0)),
            "address_space_limit_bytes": resource.getrlimit(resource.RLIMIT_AS)[0],
            "gpu": "unused", "cuda": "unused", "python": sys.version, "executable": sys.executable,
            "versions": versions, "platform": platform.platform(), "repo_head": head.stdout.strip() or None,
            "script": str(Path(__file__).resolve().relative_to(REPO)),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "output": str(out), "worker_command": shlex.join([sys.executable, *sys.argv]),
            "registered_dispatch": f"CLAUDE_PROJECT_DIR={shlex.quote(str(out.parents[2]))} {shlex.join(command)}"}


# ---------------------------------------------------------------- qualification sections

def key(paths):
    """batch_090 GEO and author-table key, plus author sex coding and the registered class-by-sex margins.
    training.py enforces: 81 unique raw columns all GEO-linked (:84-120); 27 participants each with A, BD and BE
    (:121-129); A prefix if and only if GEO Baseline (:111); every author design table row equal to table 1,
    whole rows including Sex (:161-168); one class and one D/E side pair per person; Baseline = author pre, Set 1
    (:172-192)."""
    cfg = {"expected_profiles": D["profiles"], "expected_participants": D["participants"],
           "conditions": CONDITIONS, "classes": D["classes"]}
    geo, author = {}, {}
    columns, samples, by_person = T090._geo_key(paths, cfg, geo)
    groups = T090._author_key(paths["author_html"], samples, cfg, author)
    require(author["design_table_row_counts"] == [D["profiles"]] * 2,
            f"author design tables with rows {author['design_table_row_counts']}; registered two of {D['profiles']}")
    rows = author["author_rows"]
    require(all("Sex" in r for r in rows.values()), "author design tables lack a Sex column")
    code = dict(zip(D["classes"], D["class_codes"]))
    people = []
    for pid in sorted(by_person, key=int):
        legs = by_person[pid]
        sexes = sorted({rows[k]["Sex"] for k in legs.values()})
        require(len(sexes) == 1 and sexes[0] in D["sex_codes"], f"participant {pid}: author sex codes {sexes}")
        base = legs["Baseline"]
        people.append({"participant_id": pid, "baseline": base, "gsm": samples[base]["gsm"],
                       "post": {c: legs[c] for c in CONDITIONS[1:]}, "class": groups[pid],
                       "label": PHENOTYPE[groups[pid]][0], "class_code": code[groups[pid]], "sex_code": sexes[0]})
    margins = [[sum(p["class"] == c and p["sex_code"] == s for p in people) for s in D["sex_codes"]]
               for c in D["classes"]]
    require(margins == D["class_sex_counts"], f"class-by-sex counts {margins}; registered {D['class_sex_counts']}")
    return {"raw_profiles": geo["raw_profiles"], "geo_profiles": geo["geo_profiles"],
            "participants_n": geo["participants"], "author_table_rows": author["design_table_row_counts"],
            "effective_n": {"participants": len(people), "baseline_libraries_in_endpoint": len(people),
                            "post_training_libraries_in_endpoint": 0,
                            "by_class_and_sex": {c: dict(zip(D["sex_codes"], m)) for c, m in zip(D["classes"], margins)}},
            "participants": people, "columns": columns, "samples": samples}


def counts(paths, k):
    """training.py _measure over the full file: finite nonnegative values on every row (:213-221), full-column
    totals (:222, :233-235), one row per registered HGNC stable ID after stripping a numeric version (:225-232)."""
    symbol, ensembl = D["target"]["symbol"], D["target"]["ensembl"]
    mapping = json.loads(paths["hgnc"].read_text(encoding="utf-8"))
    require(mapping.get(symbol) == ensembl, f"HGNC mapping {symbol} -> {mapping.get(symbol)!r}; registered {ensembl}")
    # The reader takes every mapped symbol, as in batch_090; only the JUNB count and totals are used here.
    m = T090._measure(paths, {"readouts": [symbol], "panel": [s for s in mapping if s != symbol]},
                      k["columns"], k["samples"])
    libs = m["libraries"]
    return {"target": {"symbol": symbol, "ensembl": ensembl, "row": m["target_rows"][symbol]},
            "feature_rows": m["row_count"], "library_columns": m["column_count"],
            "denominator": "sum over every deposited feature row of the library column",
            "baseline": {p["baseline"]: {"junb_count": libs[p["baseline"]]["raw_target_counts"][symbol],
                                         "total_counts": libs[p["baseline"]]["total_counts"],
                                         "detected_features": libs[p["baseline"]]["detected_features"]}
                         for p in k["participants"]}}


def archive(blob, k, c):
    """Exact agreement with the batch_090 archive (same input bytes, same reader) for every baseline library."""
    a = json.loads(blob)["exp_090_training"]
    require(a["status"] == "completed" and a["training_key"]["verdict"] == "supported",
            f"archived training status {a['status']!r}, key verdict {a['training_key']['verdict']!r}")
    classes = a["training_key"]["participant_classes"]
    require(classes == {p["participant_id"]: p["class"] for p in k["participants"]},
            "archived participant class mapping differs from the rebuilt key")
    symbol = D["target"]["symbol"]
    require(a["unstratified"]["target_rows"][symbol] == c["target"]["row"], "archived JUNB row differs")
    geo, rows, libs = (a["geo_eligibility"]["samples"], a["training_key"]["author_rows"],
                       a["unstratified"]["libraries"])
    fields, bad = ("gsm", "sex_code", "junb_count", "total_counts"), []
    for p in k["participants"]:
        b = p["baseline"]
        pairs = zip(fields, (geo[b]["gsm"], rows[b]["Sex"], libs[b]["raw_target_counts"][symbol],
                             libs[b]["total_counts"]),
                    (p["gsm"], p["sex_code"], c["baseline"][b]["junb_count"], c["baseline"][b]["total_counts"]))
        bad += [f"{b} {f}: archived {old!r}, primary {new!r}" for f, old, new in pairs if old != new]
    require(not bad, f"archive disagreement: {bad}")
    return {"baseline_libraries_compared": len(k["participants"]), "fields_exactly_equal": list(fields),
            "class_mapping_participants_equal": len(classes), "target_row_equal": True, "mismatches": 0}


def coverage(k, c):
    rows = []
    for p in k["participants"]:
        lib = c["baseline"][p["baseline"]]
        cpm = 1e6 * lib["junb_count"] / lib["total_counts"]
        rows.append({f: p[f] for f in ("participant_id", "baseline", "gsm", "class", "label", "class_code", "sex_code")}
                    | {"junb_count": lib["junb_count"], "total_counts": lib["total_counts"], "cpm": cpm,
                       "at_or_above_floor": cpm >= D["floor_cpm"]})
    by_class = {cls: {"n": sum(r["class"] == cls for r in rows),
                      "at_or_above_floor": sum(r["class"] == cls and r["at_or_above_floor"] for r in rows),
                      "min_cpm": min(r["cpm"] for r in rows if r["class"] == cls)} for cls in D["classes"]}
    qualified = sum(r["at_or_above_floor"] for r in rows)
    return {"floor_cpm": D["floor_cpm"], "rule": "CPM = 1e6 * JUNB count / full-column total >= floor for every "
            "baseline library; a value below the floor stays reported", "participants": rows,
            "qualified_n": qualified, "required_n": D["required_above_or_equal"], "by_class": by_class,
            "min_cpm": min(r["cpm"] for r in rows),
            "all_qualified": qualified == D["required_above_or_equal"] == len(rows)}


# ---------------------------------------------------------------- association sections (after qualification)

def arrays(cov):
    rows = cov["participants"]
    ids = [int(r["participant_id"]) for r in rows]
    require(ids == sorted(ids), "participants are not in ascending numeric ID order")
    sex = np.array([r["sex_code"] for r in rows])
    return {"ids": [r["participant_id"] for r in rows], "x": np.array([r["cpm"] for r in rows]),
            "y": np.array([r["class_code"] for r in rows], dtype=float), "cls": np.array([r["class"] for r in rows]),
            "sex": sex, "s2": sex == D["sex_codes"][1]}


def residual(ranks, s2):
    """Each row's ranks minus the mean rank of that row's members of the same sex stratum."""
    with np.errstate(invalid="ignore", divide="ignore"):  # An empty stratum's mean is never selected.
        means = [(ranks * m).sum(1, keepdims=True) / m.sum(1, keepdims=True) for m in (s2, ~s2)]
    return ranks - np.where(s2, *means)


def coefficients(x, y, s2):
    """Per row: average-tie ranks of x and y, minus sex-stratum mean ranks, then Pearson. NaN when either residual
    vector is constant; a constant vector's residuals are exactly zero (half-integer ranks), so no tolerance."""
    x, y, s2 = np.atleast_2d(x), np.atleast_2d(y), np.atleast_2d(s2)
    ex, ey = (residual(rankdata(v, axis=1), s2) for v in (x, y))
    sxx, syy = (ex * ex).sum(1), (ey * ey).sum(1)
    ok = (sxx > 0) & (syy > 0)
    r = np.full(len(ex), np.nan)
    r[ok] = (ex * ey).sum(1)[ok] / np.sqrt(sxx[ok] * syy[ok])
    return r, sxx, syy


def estimate(a, keep, adjust=True):
    """One coefficient on a subset, reranked; an undefined value keeps its reason and denominator."""
    s2 = a["s2"][keep] if adjust else np.zeros(int(keep.sum()), dtype=bool)
    r, sxx, syy = (float(v[0]) for v in coefficients(a["x"][keep], a["y"][keep], s2))
    out = {"n": int(keep.sum())}
    if np.isfinite(r):
        return out | {"coefficient": r, "sign": sign(r)}
    constant = [name for name, ss in (("CPM", sxx), ("class", syy)) if ss == 0]
    return out | {"status": "undefined", "coefficient": None, "reason": f"constant {' and '.join(constant)} rank residuals"}


def primary(a):
    keep = np.ones(len(a["x"]), dtype=bool)
    r, sxx, syy = (float(v[0]) for v in coefficients(a["x"], a["y"], a["s2"]))
    ranks = {"cpm": rankdata(a["x"]), "class": rankdata(a["y"])}
    resid = {name: residual(v[None], a["s2"][None])[0] for name, v in ranks.items()}
    out = {"n": int(keep.sum()), "residual_sum_of_squares": {"cpm": sxx, "class": syy},
           "statistic": "Pearson correlation of midranked baseline CPM and midranked class code, each minus its "
                        "recorded-sex stratum mean rank",
           "participants": {pid: {"cpm_midrank": float(ranks["cpm"][i]), "class_midrank": float(ranks["class"][i]),
                                  "cpm_residual": float(resid["cpm"][i]), "class_residual": float(resid["class"][i])}
                            for i, pid in enumerate(a["ids"])}}
    if not np.isfinite(r):
        return out | {"status": "undefined", "coefficient": None, "registered_pattern": "UNINTERPRETABLE",
                      "reason": estimate(a, keep)["reason"] + "; the registered association is blocked"}
    meets = r >= D["finite_threshold"]
    return out | {"coefficient": r, "sign": sign(r), "finite_threshold": D["finite_threshold"],
                  "finite_prediction": "supported" if meets else "refuted",
                  "registered_pattern": "POSITIVE" if meets else "NEGATIVE"}


def permutation(a, observed):
    """Class labels shuffled within sex (ascending code, ascending ID within), reranked; fresh PCG64(seed)."""
    n, tol = D["permutation"]["draws"], D["permutation"]["absolute_tie_tolerance"]
    rng = np.random.Generator(np.random.PCG64(D["random_generator"]["seed"]))
    blocks = [np.flatnonzero(a["sex"] == code) for code in D["sex_codes"]]
    order = np.hstack(blocks)
    y = np.hstack([rng.permuted(np.tile(a["y"][b], (n, 1)), axis=1) for b in blocks])
    stats = coefficients(np.tile(a["x"][order], (n, 1)), y, np.tile(a["s2"][order], (n, 1)))[0]
    require(np.isfinite(stats).all(), "a within-sex permutation produced an undefined coefficient")
    exceed = int((np.abs(stats) >= abs(observed) - tol).sum())
    return {"two_sided_p": (1 + exceed) / (n + 1), "exceedances": exceed, "permutations": n,
            "seed": D["random_generator"]["seed"], "tie_tolerance": tol,
            "null": "exchangeability of class and baseline CPM within recorded sex at the observed margins"}


def bootstrap(a):
    """People resampled with replacement within class (low, medium, high; ascending ID); fresh PCG64(seed).
    The coefficient interval and the high-minus-low CPM interval use the same draws."""
    n, each = D["bootstrap"]["draws"], D["bootstrap"]["sample_size_each"]
    rng = np.random.Generator(np.random.PCG64(D["random_generator"]["seed"]))
    blocks = [np.flatnonzero(a["cls"] == cls) for cls in D["classes"]]
    require([len(b) for b in blocks] == [each] * 3, f"class sizes {[len(b) for b in blocks]}")
    idx = np.hstack([b[rng.integers(0, each, size=(n, each))] for b in blocks])
    s2 = a["s2"][idx]
    both = s2.any(1) & (~s2).any(1)
    r = coefficients(a["x"][idx], a["y"][idx], s2)[0]
    r[~both] = np.nan  # brief.md:19: a bootstrap coefficient requires both sex codes.
    valid = r[np.isfinite(r)]
    withheld = valid.size < D["bootstrap"]["minimum_valid_fraction"] * n
    ci = None if withheld else [float(q) for q in np.percentile(valid, D["bootstrap"]["interval"], method="linear")]
    diff = a["x"][idx[:, 2 * each:]].mean(1) - a["x"][idx[:, :each]].mean(1)
    point = float(a["x"][a["cls"] == D["classes"][2]].mean() - a["x"][a["cls"] == D["classes"][0]].mean())
    return {"draws": n, "seed": D["random_generator"]["seed"],
            "coefficient_interval": {"percentile_2_5_97_5": ci, "valid_draws": int(valid.size),
                                     "invalid_single_sex": int((~both).sum()),
                                     "invalid_constant_residual": int((both & ~np.isfinite(r)).sum()),
                                     "withheld_under_95pct_valid": bool(withheld)},
            "high_minus_low_mean_cpm": {"estimate": point, "sign": sign(point),
                                        "percentile_2_5_97_5": [float(q) for q in np.percentile(
                                            diff, D["bootstrap"]["interval"], method="linear")]},
            "scope": "approximate participant percentile interval conditional on the three sampled classes; "
                     "sex composition varies; may under-cover"}


def class_summaries(a):
    out = {}
    for cls in D["classes"]:
        v = a["x"][a["cls"] == cls]
        out[cls] = {"label": PHENOTYPE[cls][0], "n": int(v.size), "mean_cpm": float(v.mean()),
                    "median_cpm": float(np.median(v)), "min_cpm": float(v.min()), "max_cpm": float(v.max())}
    return {"cpm_by_class": out, "scope": "descriptive; no test or significance label"}


def sensitivities(a):
    n = len(a["x"])
    loo = {pid: estimate(a, np.arange(n) != i) for i, pid in enumerate(a["ids"])}
    defined = [v["coefficient"] for v in loo.values() if v["coefficient"] is not None]
    return {"unadjusted_rank": estimate(a, np.ones(n, dtype=bool), adjust=False),
            "within_sex_rank": {code: estimate(a, a["sex"] == code, adjust=False) for code in D["sex_codes"]},
            "leave_one_participant_out_reranked": {
                "coefficient_by_omitted_participant": loo, "defined": len(defined), "omissions": n,
                "range": [min(defined), max(defined)] if defined else None},
            "scope": "descriptive; omissions and resamples add no participants"}


def decision(prim, perm, boot):
    ci = boot["coefficient_interval"]["percentile_2_5_97_5"]
    out = {"coefficient": prim["coefficient"], "finite_threshold": D["finite_threshold"],
           "finite_prediction": prim["finite_prediction"], "two_sided_p": perm["two_sided_p"], "alpha": ALPHA,
           "permutation_rejects_zero": perm["two_sided_p"] < ALPHA}
    if ci is None:
        return out | {"interval": "withheld", "interval_test_disagreement": None}
    excludes_zero = not ci[0] <= 0 <= ci[1]
    return out | {"interval": ci, "interval_includes_zero": not excludes_zero,
                  "interval_includes_threshold": ci[0] <= D["finite_threshold"] <= ci[1],
                  "interval_test_disagreement": excludes_zero != out["permutation_rejects_zero"]}


# ---------------------------------------------------------------- orchestration

def main(out):
    record = {"id": EXP, "hypothesis": "H143A", "registration": PIN, "study": "GSE277819", "mode": "production",
              "unit": "participant with one pretraining biopsy and a two-leg response class",
              "phenotype": {cls: {"label": label, "definition": text} for cls, (label, text) in PHENOTYPE.items()},
              "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "runs": 1,
              "seed_note": "reproducibility setting; adds zero biological replicates",
              "registered_pattern": None, "inputs": {}, "arms": {}, "errors": {}}
    run = Run(out, record)
    try:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = min(n for n in (soft, hard, MEMORY) if n != resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
        record["environment"] = environment(out)
        run.save()
        paths, archived = registered(record, out)
        record["seeds"] = [D["random_generator"]["seed"]]
        record["class_codes"] = dict(zip(D["classes"], D["class_codes"]))
        record["sex_codes"] = {"values": D["sex_codes"], "source": "author design table Sex column"}
        run.save()
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["setup"] = f"{type(exc).__name__}: {exc}"
        return run.finish("UNINTERPRETABLE")
    later = ("primary", "permutation", "bootstrap", "class_summaries", "sensitivities", "decision")
    try:
        k = run.arm("key", key, paths)
        if k:
            record["effective_n"] = k["effective_n"]
        c = k and run.arm("counts", counts, paths, k)
        arch = c and run.arm("archive", archive, archived, k, c)
        cov = arch and run.arm("coverage", coverage, k, c)
        if not cov:
            gates = ("key", "counts", "archive", "coverage")
            failed = next(n for n in gates if record["arms"][n]["status"] == "failed")
            run.skip((*gates[gates.index(failed) + 1:], *later), f"{failed} failed; the registered association is barred")
            return run.finish("UNINTERPRETABLE")
        if not cov["all_qualified"]:
            run.skip(later, f"baseline coverage {cov['qualified_n']}/{cov['required_n']} at >= {D['floor_cpm']} CPM; "
                            "the registered association is barred")
            return run.finish("UNINTERPRETABLE")
        a = arrays(cov)
        prim = run.arm("primary", primary, a)
        if not (prim and prim.get("coefficient") is not None):
            run.skip(later[1:], "primary coefficient failed or undefined")
            return run.finish("UNINTERPRETABLE")
        perm = run.arm("permutation", permutation, a, prim["coefficient"])
        boot = run.arm("bootstrap", bootstrap, a)
        run.arm("class_summaries", class_summaries, a)
        run.arm("sensitivities", sensitivities, a)
        if perm and boot:
            run.arm("decision", decision, prim, perm, boot)
        else:
            run.skip(["decision"], "permutation or bootstrap failed")
        return run.finish(prim["registered_pattern"])
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["experiment"] = f"{type(exc).__name__}: {exc}"
        return run.finish("UNINTERPRETABLE")


if __name__ == "__main__":
    require(not sys.argv[1:], "measure.py takes no arguments; see the module docstring")
    sys.exit(main(destination()))  # destination() refuses an unmounted NAS or a wrong root before any write.
