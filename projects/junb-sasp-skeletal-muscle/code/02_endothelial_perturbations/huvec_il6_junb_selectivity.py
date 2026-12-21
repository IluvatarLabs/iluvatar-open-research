r"""As in batch 148 the ledger directory selects the mode and holds its own results.json. The design and
the batch 089 input manifest are read from the registration commit. Parsers and the submitted
title-to-column mapping follow experiments/batch_089/run.py. One deterministic run per mode: no seeds,
resampling or random draws. Dependencies: Linux CIFS, Git, Python >=3.11, NumPy, pandas, PyYAML, SciPy.
"""
import gzip
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path
from statistics import fmean, stdev, variance
from tempfile import NamedTemporaryFile

ROOT = Path(os.environ.get("MARVIN_PROJECT_DIR") or Path.cwd()).resolve()
BATCH = "experiments/batch_149"
PIN = "a49f22ff9d834ac2fb3c49055a441dab0d3a1bd5"
EXP = "exp_149_junb_selectivity"
NAS = Path("<DATA_ROOT>")
ARCHS4, SOFT, CSV = ("archs4.zip", "GSE299261_family.soft.gz",
                     "GSE299261_counts_per_sample_allsamples-siJUnB72hrs.csv.gz")
CELLS = ("nts_PBS", "nts_IL6", "sijunb_PBS", "sijunb_IL6")
SMOKE_FAILS = ["submitter_counts"]  # smoke withholds only the submitter CSV; everything else must complete
TITLE, TREATMENT = "!Sample_title = ", "!Sample_characteristics_ch1 = treatment:"  # batch 089 run.py:41-42
COMPONENTS = {"R_control": {"nts_PBS": -1, "nts_IL6": 1}, "R_knockdown": {"sijunb_PBS": -1, "sijunb_IL6": 1}}
TARGET_CONTRASTS = {"knockdown_minus_control_PBS": {"nts_PBS": -1, "sijunb_PBS": 1},
                    "knockdown_minus_control_IL6": {"nts_IL6": -1, "sijunb_IL6": 1}}
MEASURE = ("x = log2((count + 0.5) * 1e6 / ARCHS4 full-matrix library total); primary S(g) is the four-cell "
           "contrast of log2((count_g + 0.5) / (count_SOCS3 + 0.5)), so depth cancels. Expression is relative "
           "to sequenced RNA; 2**S is a ratio of fold changes, not a transcript change per cell.")
DECISION = ("Finite, on the 11 fixed libraries: both S >= 0.50 supported; either S <= 0 refuted; otherwise "
            "intermediate. Conditional, on 97.5% Bonferroni intervals: both lower limits >= 0.50 "
            "magnitude_supported; any upper limit < 0.50 conjunction_excluded; otherwise unresolved.")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def destination():
    dev = NAS.stat().st_dev  # Trigger autofs, then require its actual backing CIFS mount (batch 148).
    mounts = (s.split() for s in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == f"{os.major(dev)}:{os.minor(dev)}" and m[4] == str(NAS)
                and m[m.index("-") + 1] == "cifs" for m in mounts), f"{NAS} requires a mounted CIFS share")
    storage = (ROOT / "data/runs/iteration_149").resolve(strict=True)
    ledger = Path(os.environ["CLAUDE_PROJECT_DIR"])
    require(storage.is_relative_to(NAS) and storage.stat().st_dev == dev and ledger.parent == storage
            and ledger.name in {"production", "smoke"} and ledger.resolve(strict=True) == ledger
            and ledger.is_dir() and ledger.stat().st_dev == dev, "Expected the iteration_149 production or smoke ledger")
    # Dispatch may create these directories. Any existing part must already be on this ledger.
    for directory in (ledger / ".marvin", ledger / ".marvin/dispatch-jobs"):
        if directory.exists() or directory.is_symlink():
            require(directory.resolve(strict=True) == directory and directory.is_dir() and directory.stat().st_dev == dev,
                    f"Invalid job ledger directory {directory}")
    out = ledger / BATCH
    require(out.resolve(strict=True) == out and out.is_dir() and out.stat().st_dev == dev, f"Invalid output directory {out}")
    return out, ledger.name


def save(out, record):
    with NamedTemporaryFile("w", dir=out, delete=False, encoding="utf-8") as stream:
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


def section(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        print(f"{fn.__name__}: {error}", file=sys.stderr, flush=True)
        return {"status": "failed", "error": error}


def registered(rel):
    return subprocess.check_output(["git", "-C", ROOT, "show", f"{PIN}:{rel}"], text=True)


def verify_inputs(out, mode, rec, design):
    """Hash every registered source. Sections later demand only the files they read."""
    paths, manifest = {}, registered(design["input_sha256_manifest"])
    rec["hashes"]["input_manifest_sha256"] = hashlib.sha256(manifest.encode()).hexdigest()
    for line in manifest.splitlines():
        digest, rel = line.split()
        entry = rec["inputs"][rel] = {"expected_sha256": digest}
        if mode == "smoke" and Path(rel).name == CSV:
            entry.update(status="withheld", error=f"Smoke intentionally withholds {CSV}")
            continue
        try:
            path = (ROOT / rel).resolve(strict=True)
            require(path.is_relative_to(NAS) and path.stat().st_dev == out.stat().st_dev,
                    f"Input outside mounted NAS: {rel}")
            with path.open("rb") as stream:
                entry["observed_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            require(entry["observed_sha256"] == digest, f"SHA-256 mismatch for {rel}")
            entry["status"] = "verified"
            paths[Path(rel).name] = path
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")

    def get(name):
        if name in paths:
            return paths[name]
        entry = next((v for k, v in rec["inputs"].items() if Path(k).name == name), {})
        raise FileNotFoundError(entry.get("error", f"{name} is not a verified manifest input"))
    return get


def label_key(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())  # batch 089 run.py:103-105


def title_tokens(title):
    return set(re.split(r"[-_.]", title.lower()))


def title_cell(title):
    """Cell named by a submitted title ('IL6-NTS-exp1' -> nts_IL6); None unless both labels are explicit."""
    tokens = title_tokens(title)
    exposure = [e for e in ("PBS", "IL6") if e.lower() in tokens]
    sirna = [s for s in ("nts", "sijunb") if s in tokens]
    return f"{sirna[0]}_{exposure[0]}" if len(exposure) == len(sirna) == 1 else None


def parse_soft(path):
    """Batch 089 parser (run.py:196-210): titles and treatment characteristics per ^SAMPLE block."""
    samples, current = {}, None
    for line in gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace").splitlines():
        if line.startswith("^"):
            m = re.fullmatch(r"\^SAMPLE = (GSM\d+)\s*", line)
            current = m.group(1) if m else None
            if current:
                samples.setdefault(current, {"titles": [], "treatments": []})
        elif current and line.startswith(TITLE):
            samples[current]["titles"].append(line[len(TITLE):].strip())
        elif current and line.startswith(TREATMENT):
            samples[current]["treatments"].append(line[len(TREATMENT):].strip())
    require(samples, "No ^SAMPLE blocks in the family SOFT")
    return samples


def metadata(get, design):
    """Each uncontested library needs its GEO treatment and its title to name its registered cell.
    The disputed library is never assigned from expression; its registered title/treatment conflict is checked."""
    soft = parse_soft(get(SOFT))
    cell_of = {g: c for c in CELLS for g in design["primary_groups"][c]}
    by_key = {label_key(c): c for c in CELLS}
    samples, problems = {}, []
    for gsm in [*cell_of, design["disputed"]]:
        s = soft.get(gsm, {"titles": [], "treatments": []})
        r = samples[gsm] = dict(s)
        if len(s["titles"]) != 1 or len(s["treatments"]) != 1:
            problems.append(f"{gsm} needs exactly one title and one treatment; found {s}")
            continue
        r.update(title=s["titles"][0], treatment=s["treatments"][0], title_cell=title_cell(s["titles"][0]),
                 treatment_cell=by_key.get(label_key(s["treatments"][0])))
    for gsm, cell in cell_of.items():
        r = samples[gsm]
        r.update(registered_cell=cell, identity_confirmed=r.get("title_cell") == r.get("treatment_cell") == cell)
        if not r["identity_confirmed"]:
            problems.append(f"{gsm} title/treatment do not both name registered cell {cell}")
    d = samples[design["disputed"]]
    tokens = title_tokens(d.get("title", ""))
    d["conflict_as_registered"] = (d.get("treatment_cell") == "nts_PBS" and {"pbs", "si1"} <= tokens
                                   and "nts" not in tokens)
    return {"status": "failed" if problems else "verified", "problems": problems, "samples": samples,
            "soft_samples": sorted(soft), "registered_cells": cell_of,
            "disputed_rule": f"{design['disputed']} excluded from the primary; both PBS assignments are sensitivities"}


def archs4(get, design):
    """Batch 089 parser (run.py:185-193, 275-299): one .tsv member, symbol rows, exact GSM columns."""
    import numpy as np
    import pandas as pd

    with zipfile.ZipFile(get(ARCHS4)) as zf:
        members = zf.namelist()
        tsv = [m for m in members if m.lower().endswith(".tsv")]
        require(len(tsv) == 1, f"Expected exactly one .tsv member, found {members}")
        with zf.open(tsv[0]) as fh:
            df = pd.read_csv(fh, sep="\t", index_col=0, dtype=str, keep_default_na=False)
    ref, offset = design["reference"], design["offset_counts"]
    genes = [*design["genes"], ref, design["target"]]
    symbols = np.asarray(df.index, dtype=object)
    rows = {g: np.flatnonzero(symbols == g) for g in genes}
    problems = [f"{g} occurs in {len(r)} rows" for g, r in rows.items() if len(r) != 1]
    libs = [g for c in CELLS for g in design["primary_groups"][c]]
    libraries = {}
    for gsm in [*libs, design["disputed"]]:
        hits = [str(c) for c in df.columns if str(c) == gsm or str(c).startswith(gsm + ".")]
        if hits != [gsm]:
            problems.append(f"column {gsm} must occur exactly once; found {hits}")
            continue
        v = pd.to_numeric(df[gsm], errors="coerce").to_numpy(dtype=float)
        fin = v[np.isfinite(v)]
        lib = libraries[gsm] = {"nonfinite_or_nonnumeric": int(len(v) - len(fin)), "negative": int((fin < 0).sum()),
                                "noninteger": int((fin != np.floor(fin)).sum())}
        if lib["nonfinite_or_nonnumeric"] or lib["negative"] or lib["noninteger"]:
            problems.append(f"{gsm} counts are not all finite nonnegative integers")
            continue
        total = int(v.astype(np.int64).sum())
        lib["library_size"] = total
        if total <= 0:
            problems.append(f"{gsm} has a zero library sum")
            continue
        if any(len(r) != 1 for r in rows.values()):
            continue
        c = lib["counts"] = {g: int(v[rows[g][0]]) for g in genes}
        lib["x"] = {g: math.log2((c[g] + offset) * 1e6 / total) for g in genes}
        lib["log2_ratio_to_reference"] = {g: math.log2((c[g] + offset) / (c[ref] + offset)) for g in design["genes"]}
    rec = {"status": "failed" if problems else "verified", "problems": problems, "zip_members": members,
           "feature_rows": int(len(df)), "columns": [str(c) for c in df.columns],
           "gene_rows": {g: int(len(r)) for g, r in rows.items()}, "offset_counts": offset, "libraries": libraries}
    if not problems:
        rec["min_counts"] = {g: {"primary_11": min(libraries[s]["counts"][g] for s in libs),
                                 "all_12": min(lib["counts"][g] for lib in libraries.values())} for g in genes}
    return rec


def describe(values):
    x = list(values.values())
    return {"values": values, "n": len(x), "mean": fmean(x), "sd": stdev(x) if len(x) > 1 else None}


def interval(est, se, df, confidence):
    from scipy.stats import t

    half = float(t.ppf(1 - (1 - confidence) / 2, df)) * se
    return {"confidence": confidence, "low": est - half, "high": est + half, "half_width": half,
            "includes_zero": est - half <= 0 <= est + half}


def contrast(cells, coef, levels=None):
    """sum_c k_c mean_c over independent cells; SE^2 = sum k_c^2 s_c^2 / n_c; Welch-Satterthwaite df.
    Zero-variance cells contribute zero; an all-zero SE leaves intervals unestimable (brief.md)."""
    levels = levels or {"ordinary": 0.95}
    require(all(len(cells[c]) >= 2 for c in coef), "A cell has fewer than two usable libraries")
    est = float(sum(k * fmean(cells[c].values()) for c, k in coef.items()))
    terms = {c: k * k * variance(cells[c].values()) / len(cells[c]) for c, k in coef.items()}
    require(math.isfinite(est) and all(map(math.isfinite, terms.values())), "Nonfinite contrast")
    se = math.sqrt(sum(terms.values()))
    out = {"coefficients": coef, "estimate": est, "se": se,
           "zero_variance_cells": [c for c, v in terms.items() if v == 0]}
    if se == 0:
        return dict(out, df=None, intervals=None, unestimable="Every variance term is zero")
    df = sum(terms.values()) ** 2 / sum(v * v / (len(cells[c]) - 1) for c, v in terms.items() if v > 0)
    return dict(out, df=df, intervals={name: interval(est, se, df, lvl) for name, lvl in levels.items()})


def holm(p):  # batch 148 measure.py:251-257
    order = sorted(p, key=p.get)
    adjusted, running = {}, 0.0
    for k, name in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[name]))
        adjusted[name] = running
    return adjusted


def pair(groups, value, design, genes, levels=None):
    """Describe each estimable S(g) and classify the finite pair when both genes are available."""
    th = design["threshold_log2"]
    out = {"groups": groups, "genes": {}}
    for g in genes:
        cells = {c: {s: value(s, g) for s in groups[c]} for c in CELLS}
        est = contrast(cells, design["primary_coefficients"], levels)
        for i in (est["intervals"] or {}).values():
            i.update(ratio_low=2 ** i["low"], ratio_high=2 ** i["high"])
        s = est["estimate"]
        out["genes"][g] = {"cells": {c: describe(v) for c, v in cells.items()}, **est, "ratio": 2 ** s,
                           "position": "at_or_above_threshold" if s >= th else "at_or_below_zero" if s <= 0
                           else "between_zero_and_threshold"}
    if list(genes) != list(design["genes"]):
        return dict(out, finite_classification=None, pair_reason="The registered pair needs both genes")
    S = [out["genes"][g]["estimate"] for g in genes]
    finite = "supported" if all(s >= th for s in S) else "refuted" if any(s <= 0 for s in S) else "intermediate"
    return dict(out, finite_classification=finite, both_estimates_positive=all(s > 0 for s in S))


def ready(meta, mat):
    require(meta.get("status") == "verified", f"Metadata not verified: {meta.get('problems') or meta.get('error')}")
    require(mat.get("status") == "verified", f"ARCHS4 not verified: {mat.get('problems') or mat.get('error')}")


def primary(meta, mat, design):
    from scipy.stats import t

    ready(meta, mat)
    levels = {"ordinary": 0.95, "simultaneous": 1 - design["family_alpha"] / design["primary_family_size"]}
    rec = pair(design["primary_groups"], lambda s, g: mat["libraries"][s]["log2_ratio_to_reference"][g],
               design, design["genes"], levels)
    p, sim = {}, []
    for g, est in rec["genes"].items():
        est["p_two_sided"] = float(2 * t.sf(abs(est["estimate"]) / est["se"], est["df"])) if est["se"] else None
        p[g] = est["p_two_sided"]
        sim.append((est["intervals"] or {}).get("simultaneous"))
    th = design["threshold_log2"]
    conditional = ("conjunction_excluded" if any(i and i["high"] < th for i in sim) else "unestimable"
                   if None in sim else "magnitude_supported" if all(i["low"] >= th for i in sim) else "unresolved")
    return dict(rec, status="completed", decision_rule=DECISION, measure=MEASURE, conditional_classification=conditional,
                holm_two_sided=holm(p) if None not in p.values() else None)


def components(meta, mat, design):
    """Within-arm induction R, attenuation A on x, and JUNB knockdown minus control; descriptive."""
    ready(meta, mat)
    groups, ref, target, genes = design["primary_groups"], design["reference"], design["target"], design["genes"]
    out = {}
    for g in [*genes, ref, target]:
        cells = {c: {s: mat["libraries"][s]["x"][g] for s in groups[c]} for c in CELLS}
        extra = TARGET_CONTRASTS if g == target else {}
        out[g] = {"cells": {c: describe(v) for c, v in cells.items()},
                  **{n: contrast(cells, k) for n, k in {**COMPONENTS, "A": design["primary_coefficients"],
                                                        **extra}.items()}}
    signs = {"control_induction_positive": {g: out[g]["R_control"]["estimate"] > 0 for g in genes},
             "attenuation_positive": {g: out[g]["A"]["estimate"] > 0 for g in genes},
             "reference_induction_positive": {a: out[ref][f"R_{a}"]["estimate"] > 0 for a in ("control", "knockdown")},
             "target_lower_in_knockdown": {e: out[target][f"knockdown_minus_control_{e}"]["estimate"] < 0
                                           for e in ("PBS", "IL6")}}
    signs["all_concordant"] = all(v for d in signs.values() for v in d.values())
    return {"status": "completed", "scale": "x", "genes": out, "directional_signs": signs,
            "scope": "Descriptive; signs allow residual induction and establish neither abrogation, equal SOCS3 "
                     "induction nor JUNB protein loss."}


def disputed(meta, mat, design, cell):
    ready(meta, mat)
    d = design["disputed"]
    require(meta["samples"][d].get("conflict_as_registered"), f"{d} metadata conflict is not as registered")
    groups = {c: [*v, d] if c == cell else list(v) for c, v in design["primary_groups"].items()}
    rec = pair(groups, lambda s, g: mat["libraries"][s]["log2_ratio_to_reference"][g], design, design["genes"])
    return dict(rec, status="completed", assignment=f"{d} in {cell}")


def zero_offset(meta, mat, design):
    """No-offset pair, per gene only where that gene's and SOCS3 counts are positive in all 11 libraries."""
    ready(meta, mat)
    groups, ref = design["primary_groups"], design["reference"]
    counts = lambda s, g: mat["libraries"][s]["counts"][g]
    libs = [s for c in CELLS for s in groups[c]]
    ok = [g for g in design["genes"] if all(counts(s, g) > 0 and counts(s, ref) > 0 for s in libs)]
    rec = {"status": "completed", "computable_genes": ok,
           "not_computable": {g: f"a {g} or {ref} count is zero" for g in design["genes"] if g not in ok}}
    if ok:
        rec.update(pair(groups, lambda s, g: math.log2(counts(s, g) / counts(s, ref)), design, ok))
    return rec


def submitter(get, meta, design):
    """Primary pair on the submitter CSV: exact SYMBOL rows, batch 089 title-to-column map (run.py:459)."""
    import numpy as np
    import pandas as pd

    require(meta.get("status") == "verified", "Metadata not verified")
    df = pd.read_csv(get(CSV), compression="gzip", index_col=0, dtype=str, keep_default_na=False)
    require("SYMBOL" in df.columns, "Submitter CSV lacks a SYMBOL column")
    symbols = df["SYMBOL"].to_numpy(dtype=object)
    genes, ref, offset = [*design["genes"], design["reference"]], design["reference"], design["offset_counts"]
    rows = {g: np.flatnonzero(symbols == g) for g in genes}
    require(all(len(r) == 1 for r in rows.values()), f"Gene rows not unique: { {g: len(r) for g, r in rows.items()} }")
    columns = {}
    for gsm, s in meta["samples"].items():
        require("title" in s, f"{gsm} has no unique title")
        col = columns[gsm] = s["title"].replace("-", ".") + ".BAM"
        hits = [str(c) for c in df.columns if str(c) == col or str(c).startswith(col + ".")]
        require(hits == [col], f"Column {col!r} must occur exactly once; found {hits}")
    require(len(set(columns.values())) == len(columns), f"Title-to-column map is not one-to-one: {columns}")
    groups = design["primary_groups"]
    counts = {s: {g: float(df[columns[s]].iloc[rows[g][0]]) for g in genes} for c in CELLS for s in groups[c]}
    require(all(math.isfinite(v) and v >= 0 for c in counts.values() for v in c.values()),
            "Submitter counts must be finite and nonnegative")
    rec = pair(groups, lambda s, g: math.log2((counts[s][g] + offset) / (counts[s][ref] + offset)), design,
               design["genes"])
    return dict(rec, status="completed", columns=columns, counts=counts,
                integer_valued=all(v == math.floor(v) for c in counts.values() for v in c.values()))


def dependency(rec):
    p, out = rec["primary"], {}
    key = "finite_classification"
    for name, s in rec["sensitivities"].items():
        if p.get("status") != "completed" or s.get(key) is None:
            out[name] = None
            continue
        out[name] = {key: {"primary": p[key], "sensitivity": s[key], "changed": p[key] != s[key]}}
    return out


def measure(out, mode, rec):
    import yaml

    text = registered(f"{BATCH}/design.yaml")
    design = rec["design"] = yaml.safe_load(text)
    rec["hashes"]["design_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    primary_libs = [g for c in CELLS for g in design["primary_groups"][c]]
    require(design["experiment"] == EXP and design["hypothesis"] == "H149A"
            and list(design["primary_groups"]) == list(CELLS) and len(set(primary_libs)) == len(primary_libs) == 11
            and design["disputed"] not in primary_libs and len(design["genes"]) == design["primary_family_size"],
            "Registered design does not match the 11-library, two-gene H149A registration")
    get = verify_inputs(out, mode, rec, design)
    save(out, rec)
    meta = rec["metadata"] = section(metadata, get, design)
    mat = rec["archs4"] = section(archs4, get, design)
    rec["primary"] = section(primary, meta, mat, design)
    rec["components"] = section(components, meta, mat, design)
    sens = rec["sensitivities"] = {"disputed_as_control": section(disputed, meta, mat, design, "nts_PBS"),
                                   "disputed_as_knockdown": section(disputed, meta, mat, design, "sijunb_PBS"),
                                   "zero_offset": section(zero_offset, meta, mat, design)}
    save(out, rec)
    before = json.loads((out / "results.json").read_text())[EXP] if mode == "smoke" else None
    sens["submitter_counts"] = section(submitter, get, meta, design)
    rec["classification_dependency"] = dependency(rec)
    failed = [f"input:{Path(k).name}" for k, v in rec["inputs"].items() if v["status"] == "failed"]
    failed += [k for k in ("metadata", "archs4", "primary", "components") if rec[k].get("status") == "failed"]
    failed += [k for k, v in sens.items() if v.get("status") == "failed"]
    rec["failed_sections"] = failed
    save(out, rec)
    if mode == "smoke":
        disk = json.loads((out / "results.json").read_text())[EXP]
        require(failed == rec["smoke_expected_failures"], f"Expected only {SMOKE_FAILS} to fail, observed {failed}")
        require(all(disk[k] == before[k] for k in ("metadata", "archs4", "primary", "components"))
                and {k: v for k, v in disk["sensitivities"].items() if k != "submitter_counts"} == before["sensitivities"]
                and disk["sensitivities"]["submitter_counts"]["error"].startswith("FileNotFoundError: Smoke intentionally"),
                "Checkpointed sections changed or the intended failure is missing")
        return "smoke_verified"
    return "partial_failure" if failed else "completed"


def main():
    out, mode = destination()
    script = Path(__file__).resolve()
    affinity = sorted(os.sched_getaffinity(0))
    rec = {"status": "running", "mode": mode, "hypothesis": "H149A", "registration": PIN, "inputs": {},
           "runs": 1, "seeds": [], "random_draws": 0, "smoke_expected_failures": SMOKE_FAILS if mode == "smoke" else [],
           "hashes": {"script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
                      "git_head": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()},
           "environment": {"python": sys.version, "platform": platform.platform(), "command": [sys.executable, *sys.argv],
                           "cwd": str(ROOT), "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "PyYAML")},
                           "cpu": len(affinity), "cpu_affinity": affinity, "gpu": "unused", "cuda": "unused"},
           "sampling": "Intervals assume independent, approximately normal library-level observations per cell. "
                       "Donors, pairing and preparations are unknown; genes and reads add no independent samples."}
    save(out, rec)
    try:
        require(len(affinity) == 1, f"Expected one permitted CPU, observed affinity {affinity}")
        rec["status"] = measure(out, mode, rec)
    except Exception as exc:
        rec.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    save(out, rec)
    print(f"{EXP} {rec['status']}: {out / 'results.json'}", flush=True)
    return int(rec["status"] not in {"completed", "smoke_verified"})


if __name__ == "__main__":
    sys.exit(main())
