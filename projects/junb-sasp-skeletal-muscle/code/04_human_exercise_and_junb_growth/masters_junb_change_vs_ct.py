#!/usr/bin/env python3
"""exp_142_masters_junb: paired JUNB coverage and CT-area association, MASTERS placebo (GSE157585).

Registered: experiments/batch_142/brief.md, design.yaml, inputs.sha256, sources.md define every
estimand, gate and decision boundary. The pinned batch_098 implement.py is imported (from its verified bytes)
for the GEO, notebook, subject/GSM/SeqID/visit crosswalk with its 0.01 cm2 CT tolerance and the rank helpers.

1. Writer smoke: no empirical data, distinct NAS root, before production.

2. Production: once, after independent code review.
"""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import types
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True  # Importing batch_098 must not write into a prior batch.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"  # design.yaml compute: cpu 1; set before numpy loads.
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

BATCH = Path(__file__).resolve().parent
REPO = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
PIN = "be23a601425c0e1949e488a36dd74e25546da25a"
EXP = "exp_142_masters_junb"
REUSED = "experiments/batch_098/implement.py"
COUNTS, SOFT, HTML = "counts.txt.gz", "GSE157585_family.soft.gz", "masters.html"
FEATURE, STABLE = "ENSG00000171223.5_JUNB", "ENSG00000171223"
LABEL = re.compile(r"ENSG\d{11}\.\d+_.+")
HEADER_LIBRARIES = 136
ROSTER = {"UAB": 11, "UK": 9}
SITE_ORDER = ("UAB", "UK")  # Sampling order; lexical SubjectID order within each site.
VISITS = {"w0": "biopsy_1", "w16": "biopsy_3"}  # batch_098 keys -> GEO biopsy 1 and 3.
FLOOR = 1.0  # CPM at both visits: brief.md pragmatic reporting floor (batch 139), not a detection limit.
INFLUENCE = {"UABMAS012": "P_012_1", "UKMET36": "P_36_1"}  # Exact SubjectID -> required baseline alias.
AGE_MIN = 65
THRESHOLD, TOL, B, SEED, MAX_INVALID = 0.50, 1e-12, 9999, 142, 0.01
SMOKE_FLAG = "MARVIN_142_SMOKE"
B098 = None  # The pinned batch_098 module, loaded from verified bytes in registered().


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sign(value):
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


# ---------------------------------------------------------------- destination and writer

def destination(mode):
    """Archival analysis module."""
    dev = NAS.stat().st_dev  # Also triggers the autofs mount.
    device = f"{os.major(dev)}:{os.minor(dev)}"
    mounts = (line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == device and m[4] == str(NAS) and m[m.index("-") + 1] == "cifs" for m in mounts),
            f"{NAS} is not mounted as CIFS")
    storage = (BATCH / "storage").resolve(strict=True)
    require(storage == (REPO / "data/runs/iteration_142").resolve(strict=True)
            and storage.is_relative_to(NAS) and storage.stat().st_dev == dev, f"wrong batch storage {storage}")
    root = storage / mode
    out = root / "experiments/batch_142/results.json"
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
    A section may return its own status (undefined, unassessed, withheld) for a registered non-estimate."""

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

    def skip(self, name, reason):
        self.record["arms"][name] = {"status": "unassessed", "reason": reason}
        self.save()

    def finish(self, pattern=None):
        record = self.record
        record["registered_pattern"] = pattern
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

def git_show(path):
    return subprocess.check_output(["git", "-C", str(REPO), "show", f"{PIN}:{path}"])


def registered(record):
    """Pinned documents, pinned reused code, and NAS input bytes that match the pinned manifest."""
    global B098
    import yaml

    docs = {}
    for name in ("brief.md", "design.yaml", "inputs.sha256", "sources.md"):
        rel = f"experiments/batch_142/{name}"
        docs[name] = git_show(rel)
        require((REPO / rel).read_bytes() == docs[name], f"{rel} differs from {PIN}")
    code = git_show(REUSED)
    require((REPO / REUSED).read_bytes() == code, f"{REUSED} differs from {PIN}")
    module = types.ModuleType("batch_098_implement")
    module.__file__ = str(REPO / REUSED)
    exec(compile(code, str(REPO / REUSED), "exec"), module.__dict__)  # Execute exactly the verified bytes.
    B098 = module
    record["registration_sha256"] = {**{k: hashlib.sha256(v).hexdigest() for k, v in docs.items()},
                                     REUSED: hashlib.sha256(code).hexdigest()}
    design = yaml.safe_load(docs["design.yaml"])
    exp, = design["experiments"]
    inf = design["inference"]
    require(exp["id"] == EXP and exp["hypothesis"] == "H142A" and design["study"] == "GSE157585"
            and design["feature"] == FEATURE and design["visits"] == [1, 3] and design["arm"] == "plaPRT"
            and design["roster"] == ROSTER and design["shortlist_threshold"] == THRESHOLD
            and inf["interval"] == [0.025, 0.975] and inf["max_invalid_fraction"] == MAX_INVALID
            and inf["equality_tolerance"] == TOL and inf["resamples_each"] == B
            and inf["generator"] == "PCG64" and inf["seed_each"] == SEED
            and B098.CT_TOL == 0.01 and B098.EXPECTED_SITES == ROSTER,
            "design.yaml or reused code differs from the constants this script implements")
    record["design"] = design
    blobs, nas_dev = {}, NAS.stat().st_dev
    for line in docs["inputs.sha256"].decode().splitlines():
        digest, rel = line.split(None, 1)
        path = (REPO / rel).resolve(strict=True)
        require(path.is_relative_to(NAS) and path.stat().st_dev == nas_dev, f"input outside CIFS: {path}")
        blob = path.read_bytes()  # Parse the same bytes that pass the digest check.
        actual = hashlib.sha256(blob).hexdigest()
        record["inputs"][Path(rel).name] = {"path": rel, "resolved": str(path), "bytes": len(blob),
                                            "expected_sha256": digest, "sha256": actual}
        require(actual == digest, f"{rel}: SHA-256 {actual} differs from manifest")
        blobs[Path(rel).name] = blob
    require(set(blobs) == {COUNTS, SOFT, HTML}, f"unexpected manifest inputs {sorted(blobs)}")
    return blobs


def environment(out):
    versions = {}
    for package in ("numpy", "scipy", "beautifulsoup4", "PyYAML"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    command = ["python3", "tools/dispatch.py", "run", "experiments/batch_142/measure.py", "--cpu", "1",
               "--output-dir", str(out.parent)]
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return {"provider": "local", "cpu_requested": 1, "affinity": sorted(os.sched_getaffinity(0)),
            "gpu": "unused", "cuda": "unused", "python": sys.version, "executable": sys.executable,
            "versions": versions, "platform": platform.platform(), "repo_head": head.stdout.strip() or None,
            "script": str(Path(__file__).resolve().relative_to(REPO)),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "output": str(out), "worker_command": shlex.join([sys.executable, *sys.argv]),
            "registered_dispatch": f"CLAUDE_PROJECT_DIR={shlex.quote(str(out.parents[2]))} {shlex.join(command)}"}


# ---------------------------------------------------------------- census sections

def crosswalk(blobs):
    """The batch_098 20-person crosswalk rebuilt from the pinned GEO family, count header and notebook."""
    libraries = B098.geo(blobs[SOFT])
    tables, positions = B098.notebook(blobs[HTML])
    with gzip.open(io.BytesIO(blobs[COUNTS]), "rt", encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t", strict=True))
    require(len(header) == HEADER_LIBRARIES == len(set(header)) and set(header) == set(libraries),
            f"count header: {len(header)} names, {len(set(header))} unique; GEO short codes {len(libraries)}; "
            f"missing={sorted(set(libraries) - set(header))} unexpected={sorted(set(header) - set(libraries))}")
    eligible, excluded = B098.crosswalk(tables, libraries, set(header))
    sites = dict(Counter(p["site"] for p in eligible))
    require(len(eligible) == sum(ROSTER.values()) and sites == ROSTER, f"eligible {len(eligible)} by site {sites}")
    design = B098.unique(tables["design"], "SubjectID", "design table")
    eligible.sort(key=lambda p: p["SubjectID"])
    for p in eligible:
        p["notebook_age"] = design[p["SubjectID"]]["Age"]
    return {"participants": eligible, "n": len(eligible), "by_site": sites, "count_header": header,
            "census": {"notebook_tables": {k: {"position": positions[k], "rows": len(tables[k])} for k in tables},
                       **B098.roster(libraries, eligible, excluded)}}


def release_counts(blob, header0, wanted):
    """Every value numeric, finite, nonnegative (fractional RSEM allowed); one exact and stable JUNB row."""
    labels, rows = [], []
    with gzip.open(io.BytesIO(blob), "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        header = next(reader)
        require(header == header0, "count header changed between reads")
        for row in reader:
            require(len(row) == 1 + len(header), f"count line {reader.line_num}: {len(row)} fields")
            require(LABEL.fullmatch(row[0]) is not None, f"count line {reader.line_num}: label {row[0]!r}")
            try:
                values = np.array(row[1:], dtype=float)
            except ValueError as exc:
                raise ValueError(f"count line {reader.line_num} ({row[0]}): non-numeric value") from exc
            require(np.isfinite(values).all() and (values >= 0).all(),
                    f"count line {reader.line_num} ({row[0]}): nonfinite or negative value")
            labels.append(row[0])
            rows.append(values)
    matrix = np.vstack(rows)
    exact = [i for i, label in enumerate(labels) if label == FEATURE]
    stable = [i for i, label in enumerate(labels) if label.split(".", 1)[0] == STABLE]
    require(len(exact) == 1 and stable == exact, f"{FEATURE}: {len(exact)} exact rows; {STABLE}: {len(stable)} rows")
    column = {name: j for j, name in enumerate(header)}
    ids = Counter(label.split(".", 1)[0] for label in labels)
    libs = {s: {"junb_count": float(matrix[exact[0], column[s]]),
                "library_total": math.fsum(matrix[:, column[s]].tolist())} for s in wanted}
    return {"header_libraries": len(header), "feature_rows": len(labels),
            "duplicated_labels": sum(n > 1 for n in Counter(labels).values()),
            "version_stripped_ids_with_multiple_rows": sum(n > 1 for n in ids.values()),
            "fractional_values_present": bool((matrix != np.floor(matrix)).any()),
            "target": {"label": FEATURE, "stable_id": STABLE, "data_row": exact[0] + 1, "rows_for_stable_id": 1},
            "denominator": "exact sum (math.fsum) over all deposited feature rows of the same library column",
            "libraries": libs}


def coverage(people, libs):
    """Count-only census: no direction is computed here."""
    persons, below = [], []
    for p in people:
        visits = {}
        for key, visit in VISITS.items():
            b = p["biopsies"][key]
            count, total = libs[b["SeqID"]]["junb_count"], libs[b["SeqID"]]["library_total"]
            require(total > 0, f"{p['SubjectID']} {b['SeqID']}: nonpositive library total {total}")
            cpm = 1e6 * count / total
            ok = cpm >= FLOOR
            visits[visit] = {"SeqID": b["SeqID"], "GSM": b["GSM"], "junb_count": count, "library_total": total,
                             "cpm": cpm, "at_or_above_floor": ok}
            if not ok:
                below.append({"SubjectID": p["SubjectID"], "site": p["site"], "visit": visit,
                              "SeqID": b["SeqID"], "junb_count": count, "cpm": cpm})
        persons.append({"SubjectID": p["SubjectID"], "site": p["site"],
                        "qualified": all(v["at_or_above_floor"] for v in visits.values()), "visits": visits})
    by_site = {s: {"participants": sum(q["site"] == s for q in persons),
                   "qualified": sum(q["site"] == s and q["qualified"] for q in persons),
                   "below_floor_biopsies": {v: sum(b["site"] == s and b["visit"] == v for b in below)
                                            for v in VISITS.values()}} for s in ROSTER}
    qualified = sum(q["qualified"] for q in persons)
    return {"floor_cpm": FLOOR, "rule": "CPM = 1e6 * JUNB count / library total >= 1 at both "
            "visits for every participant; a count below the floor stays reported", "participants": persons,
            "qualified_n": qualified, "by_site": by_site, "below_floor_biopsies": below,
            "all_qualified": qualified == len(persons) == sum(ROSTER.values())
            and all(by_site[s]["qualified"] == n for s, n in ROSTER.items())}


# ---------------------------------------------------------------- directional sections (after the floor)

def pairs(people, cov):
    rows = []
    for p, c in zip(people, cov["participants"], strict=True):
        require(p["SubjectID"] == c["SubjectID"], "participant order differs between sections")
        b1, b3 = c["visits"]["biopsy_1"], c["visits"]["biopsy_3"]
        source = {VISITS[k]: p["biopsies"][k]["ct_avg_area_cm2_wide_source"] for k in VISITS}
        area = {k: Decimal(str(v)) for k, v in source.items()}
        require(all(a.is_finite() for a in area.values()), f"{p['SubjectID']}: nonfinite CT")
        change = area["biopsy_3"] - area["biopsy_1"]  # At the displayed decimal precision.
        rows.append({"SubjectID": p["SubjectID"], "site": p["site"], "sex_code": p["sex_code"],
                     "notebook_age": p["notebook_age"], "cpm": {"biopsy_1": b1["cpm"], "biopsy_3": b3["cpm"]},
                     "cpm_change": b3["cpm"] - b1["cpm"], "log2_cpm_ratio": math.log2(b3["cpm"] / b1["cpm"]),
                     "ct_avg_area_cm2_wide_source": source, "ct_change_cm2_decimal": str(change),
                     "ct_change_cm2": float(change)})
    x = np.array([r["log2_cpm_ratio"] for r in rows])
    y = np.array([r["ct_change_cm2"] for r in rows])
    require(np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite paired change")
    uab = np.array([r["site"] == "UAB" for r in rows])
    rx, ry = rankdata(x), rankdata(y)
    ex, ey = (residual_ranks(r[None], uab[None])[0] for r in (rx, ry))
    for r, *v in zip(rows, rx, ry, ex, ey, strict=True):
        r["global_midrank"] = {"log2_cpm_ratio": float(v[0]), "ct_change": float(v[1])}
        r["site_residual_midrank"] = {"log2_cpm_ratio": float(v[2]), "ct_change": float(v[3])}
    return {"order": "lexical SubjectID", "x": "log2(CPM biopsy 3 / CPM biopsy 1)",
            "y": "wide avg_area_w16 minus avg_area_w0, cm2", "participants": rows}


def arrays(pair_record):
    rows = pair_record["participants"]
    return {"ids": np.array([r["SubjectID"] for r in rows]), "site": np.array([r["site"] for r in rows]),
            "uab": np.array([r["site"] == "UAB" for r in rows]), "sex": np.array([str(r["sex_code"]) for r in rows]),
            "x": np.array([r["log2_cpm_ratio"] for r in rows]), "y": np.array([r["ct_change_cm2"] for r in rows]),
            "cpm": np.array([r["cpm_change"] for r in rows]), "age": [r["notebook_age"] for r in rows]}


def residual_ranks(ranks, uab):
    """Each row's ranks minus the mean rank of that row's own site members."""
    with np.errstate(invalid="ignore", divide="ignore"):
        means = [(ranks * m).sum(1, keepdims=True) / m.sum(1, keepdims=True) for m in (uab, ~uab)]
    return ranks - np.where(uab, *means)


def site_partial(x, y, uab):
    """Primary statistic for each row: global average-tie ranks, minus site rank means, then Pearson.
    NaN marks a constant residual rank vector (sum of squares <= 1e-12)."""
    x, y, uab = np.atleast_2d(x), np.atleast_2d(y), np.atleast_2d(uab)
    ex, ey = (residual_ranks(rankdata(v, axis=1), uab) for v in (x, y))
    sxx, syy, sxy = (ex * ex).sum(1), (ey * ey).sum(1), (ex * ey).sum(1)
    ok = (sxx > TOL) & (syy > TOL)
    out = np.full(len(ex), np.nan)
    out[ok] = sxy[ok] / np.sqrt(sxx[ok] * syy[ok])
    return out


def primary(a):
    observed = float(site_partial(a["x"], a["y"], a["uab"])[0])
    if not math.isfinite(observed):
        return {"status": "undefined", "coefficient": None, "registered_pattern": "UNINTERPRETABLE",
                "reason": "a site-residualized rank vector is constant; the coefficient cannot be computed"}
    check = B098.partial(rankdata(a["x"]), rankdata(a["y"]), [(~a["uab"]).astype(float)], ["site UK indicator"])
    require(check["status"] == "completed" and abs(check["partial_rank_correlation"] - observed) <= TOL,
            f"site-mean residual coefficient {observed} differs from least-squares residual {check}")
    meets = observed >= THRESHOLD
    return {"n": len(a["x"]), "coefficient": observed, "sign": sign(observed),
            "statistic": "partial Spearman controlling for site: Pearson of global average-tie ranks minus "
                         "site-specific rank means", "shortlist_threshold": THRESHOLD,
            "finite_cohort_prediction": "met" if meets else "missed",
            "registered_pattern": "POSITIVE" if meets else "NEGATIVE"}


def draws(site):
    """Fresh Generator(PCG64(142)); people resampled with replacement within site, UAB block then UK."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    blocks = [np.flatnonzero(site == s) for s in SITE_ORDER]
    return np.hstack([blk[rng.integers(0, len(blk), size=(B, len(blk)))] for blk in blocks])


def interval(values):
    valid = values[np.isfinite(values)]
    invalid = int(B - valid.size)
    withheld = invalid > MAX_INVALID * B
    return {"percentile_2_5_97_5": None if withheld else [float(q) for q in np.percentile(valid, [2.5, 97.5])],
            "valid_draws": int(valid.size), "invalid_draws": invalid, "withheld_over_1pct_invalid": bool(withheld)}


def bootstrap(a):
    idx = draws(a["site"])
    ci = interval(site_partial(a["x"][idx], a["y"][idx], a["uab"][idx]))
    out = {"resamples": B, "seed": SEED, "coefficient_interval": ci,
           "scope": "approximate percentile interval, conditional on independent participants within the two "
                    "fixed sites; nominal coverage uncertain at site sizes 11 and 9"}
    if ci["percentile_2_5_97_5"] is None:
        return {**out, "status": "withheld", "population_decision": None,
                "reason": "more than 1% of resamples had a constant residual rank vector"}
    lo, hi = ci["percentile_2_5_97_5"]
    decision = ("supports_large_positive" if lo > THRESHOLD else
                "excludes_large_positive" if hi < THRESHOLD else "inconclusive")
    return {**out, "population_decision": decision, "interval_includes_zero": bool(lo <= 0 <= hi),
            "rule": "lower > 0.50 supports; upper < 0.50 excludes; otherwise, including equality, inconclusive"}


def mean_changes(a):
    idx = draws(a["site"])  # The same seed gives the same draws as the coefficient interval.
    return {name: {"mean": float(v.mean()), "sign": sign(float(v.mean())), "bootstrap": interval(v[idx].mean(axis=1))}
            for name, v in (("cpm_change", a["cpm"]), ("ct_change_cm2", a["y"]))}


def permutation(a, observed):
    rng = np.random.Generator(np.random.PCG64(SEED))  # Fresh, separate from the bootstrap.
    blocks = [np.flatnonzero(a["site"] == s) for s in SITE_ORDER]
    order = np.hstack(blocks)
    y = np.hstack([rng.permuted(np.tile(a["y"][blk], (B, 1)), axis=1) for blk in blocks])
    stats = site_partial(np.tile(a["x"][order], (B, 1)), y, np.tile(a["uab"][order], (B, 1)))
    require(np.isfinite(stats).all(), "a within-site permutation produced an undefined coefficient")
    exceed = int((np.abs(stats) >= abs(observed) - TOL).sum())
    p = (1 + exceed) / (B + 1)
    return {"two_sided_p": p, "exceedances": exceed, "permutations": B, "seed": SEED,
            "monte_carlo_se": math.sqrt(p * (1 - p) / B),
            "null": "CT change shuffled within site; reranked each draw with average ties",
            "scope": "tests zero association only; it cannot establish magnitude"}


def subset(a, keep):
    value = float(site_partial(a["x"][keep], a["y"][keep], a["uab"][keep])[0])
    out = {"n": int(keep.sum()), "n_by_site": {s: int((keep & (a["site"] == s)).sum()) for s in SITE_ORDER}}
    if not math.isfinite(value):
        return {**out, "status": "undefined", "coefficient": None, "reason": "a site-residualized rank vector is constant"}
    return {**out, "coefficient": value, "sign": sign(value)}


def leave_one_out(a, observed):
    n = len(a["x"])
    keep = np.array([np.delete(np.arange(n), i) for i in range(n)])
    values = site_partial(a["x"][keep], a["y"][keep], a["uab"][keep])
    by = {str(s): float(v) if math.isfinite(v) else None for s, v in zip(a["ids"], values)}
    defined = [v for v in by.values() if v is not None]
    signs = sorted({sign(v) for v in defined})
    return {"coefficient_by_omitted_participant": by, "undefined": n - len(defined),
            "range": [min(defined), max(defined)] if defined else None, "signs": signs,
            "all_retain_primary_sign": signs == [sign(observed)]}


def influence(a, people):
    alias = {p["SubjectID"]: p["biopsies"]["w0"]["SeqID"] for p in people}
    identity = {s: {"required_baseline_alias": want, "observed_baseline_alias": alias.get(s),
                    "verified": alias.get(s) == want} for s, want in INFLUENCE.items()}
    if not all(v["verified"] for v in identity.values()):
        return {"status": "unassessed", "identity": identity, "reason": "an exact subject identity failed"}
    return {"identity": identity, "omitted": sorted(INFLUENCE), **subset(a, ~np.isin(a["ids"], list(INFLUENCE)))}


def age_restricted(a):
    ages = [B098.number(v, f"{s} notebook Age") for s, v in zip(a["ids"], a["age"])]
    keep = np.array([age >= AGE_MIN for age in ages])
    return {"rule": f"notebook Age >= {AGE_MIN}",
            "excluded": {str(s): age for s, age, k in zip(a["ids"], ages, keep) if not k}, **subset(a, keep)}


def site_sex(a):
    codes = sorted(set(a["sex"]))
    sex = (a["sex"] == codes[-1]).astype(float)
    result = B098.partial(rankdata(a["x"]), rankdata(a["y"]), [(~a["uab"]).astype(float), sex],
                          ["site UK indicator", f"sex code {codes[-1]} indicator"])
    return {"sex_codes": codes, "scope": "descriptive; site also identifies sequencing batch and scanner", **result}


def pooled(a):
    value = B098.rho(a["x"], a["y"])
    return {"spearman_rho": value, "scope": "descriptive",
            **({} if value is not None else {"status": "undefined", "reason": "constant change vector"})}


def robustness(arms):
    s0 = sign(arms["primary"]["coefficient"])
    site, loo = arms["site_spearman"], arms["leave_one_out"]
    undefined = [s for s in SITE_ORDER if site[s]["spearman_rho"] is None]
    disagree = [s for s in SITE_ORDER if s not in undefined and sign(site[s]["spearman_rho"]) != s0]
    return {"primary_sign": s0, "site_sign_disagreement": disagree, "site_undefined": undefined,
            "leave_one_out_sign_disagreement": not loo["all_retain_primary_sign"],
            "robustness_limited": bool(disagree or not loo["all_retain_primary_sign"]),
            "rule": "a site coefficient or leave-one-out sign disagreement limits robustness (brief.md)"}


# ---------------------------------------------------------------- orchestration

def main(out):
    record = {"id": EXP, "hypothesis": "H142A", "registration": PIN, "study": "GSE157585", "mode": "production",
              "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "runs": 1,
              "seeds": [SEED], "seed_note": "reproducibility setting; adds zero biological replicates",
              "registered_pattern": None, "inputs": {}, "arms": {}, "errors": {}}
    run = Run(out, record)
    try:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        record["environment"] = environment(out)
        run.save()
        blobs = registered(record)
        run.save()
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["setup"] = f"{type(exc).__name__}: {exc}"
        return run.finish("UNINTERPRETABLE")
    try:
        cw = run.arm("crosswalk", crosswalk, blobs)
        counts = cov = None
        if cw:
            people = cw["participants"]
            counts = run.arm("release_counts", release_counts, blobs[COUNTS], cw["count_header"],
                             [p["biopsies"][k]["SeqID"] for p in people for k in VISITS])
        else:
            run.skip("release_counts", "crosswalk failed")
        del blobs
        if counts:
            cov = run.arm("coverage", coverage, people, counts["libraries"])
        else:
            run.skip("coverage", "crosswalk or release counts failed")
        directional = ("primary", "bootstrap_interval", "permutation", "mean_changes", "pooled_spearman",
                       "site_spearman", "leave_one_out", "influence_P012_P36", "age_65_plus",
                       "site_sex_adjusted", "robustness")
        if not (cov and cov["all_qualified"]):
            for name in ("pairs", *directional):
                run.skip(name, "coverage census unavailable or not every participant at or above the floor; "
                               "the registered association is barred")
            return run.finish("UNINTERPRETABLE")
        pr = run.arm("pairs", pairs, people, cov)
        a = pr and arrays(pr)
        prim = a and run.arm("primary", primary, a)
        if not (prim and prim.get("coefficient") is not None):
            for name in directional[1:]:
                run.skip(name, "primary coefficient failed or undefined")
            return run.finish("UNINTERPRETABLE")
        obs = prim["coefficient"]
        run.arm("bootstrap_interval", bootstrap, a)
        run.arm("permutation", permutation, a, obs)
        run.arm("mean_changes", mean_changes, a)
        run.arm("pooled_spearman", pooled, a)
        run.arm("site_spearman", B098.site_split, pr["participants"], a["x"], a["y"])
        run.arm("leave_one_out", leave_one_out, a, obs)
        run.arm("influence_P012_P36", influence, a, people)
        run.arm("age_65_plus", age_restricted, a)
        run.arm("site_sex_adjusted", site_sex, a)
        if all(record["arms"][k]["status"] == "completed" for k in ("site_spearman", "leave_one_out")):
            run.arm("robustness", robustness, record["arms"])
        else:
            run.skip("robustness", "site or leave-one-out section failed")
        return run.finish(prim["registered_pattern"])
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["experiment"] = f"{type(exc).__name__}: {exc}"
        return run.finish("UNINTERPRETABLE")


def smoke(out):
    """No empirical data: drive the production writer and section wrapper through injected faults on the NAS."""
    record = {"id": EXP, "mode": "writer_smoke", "empirical_data_read": False, "status": "running",
              "arms": {}, "errors": {}, "environment": environment(out)}
    run = Run(out, record)
    run.save()
    run.arm("intact_section", lambda: {"value": 1.5})
    run.arm("injected_exception", lambda: 1 / 0)
    after_fault = json.loads(out.read_text(encoding="utf-8"))[EXP]
    run.arm("injected_non_finite", lambda: {"value": float("nan")})
    run.skip("dependent_section", "injected upstream failure")
    code = run.finish("UNINTERPRETABLE")
    saved = json.loads(out.read_text(encoding="utf-8"))[EXP]
    require(code == 1 and after_fault["arms"]["intact_section"] == {"status": "completed", "value": 1.5}
            and after_fault["arms"]["injected_exception"]["status"] == "failed"
            and saved["status"] == "partial_failure" and "finished_utc" in saved
            and saved["arms"]["intact_section"] == {"status": "completed", "value": 1.5}
            and saved["arms"]["injected_non_finite"]["status"] == "failed"
            and saved["arms"]["dependent_section"]["status"] == "unassessed"
            and set(saved["errors"]) == {"injected_exception", "injected_non_finite"}
            and not any(p.name.startswith(".results.") for p in out.parent.iterdir()), "writer smoke failed")
    print(f"writer smoke passed at {out}: completed section kept after injected faults; no temporary files")
    return 0


if __name__ == "__main__":
    require(not sys.argv[1:], "measure.py takes no arguments; see the module docstring")
    flag = os.environ.get(SMOKE_FLAG, "0")
    require(flag in ("0", "1"), f"{SMOKE_FLAG} must be unset, 0 or 1; got {flag!r}")
    target = destination("smoke" if flag == "1" else "production")  # Refuses an unmounted NAS before any write.
    sys.exit(smoke(target) if flag == "1" else main(target))
