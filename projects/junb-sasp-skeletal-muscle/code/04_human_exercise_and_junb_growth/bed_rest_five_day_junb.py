#!/usr/bin/env python3
"""The pinned brief defines the estimands, exact decision boundaries and tie policy.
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
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True
BATCH = Path(__file__).resolve().parent
REPO = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
PIN = "7f4e3842531e72bc5c2d58482f6acf2f7adc5fd5"
EXP = "exp_140_bedrest_junb"
CPM = 1_000_000


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def destination():
    # Check the visible device as well as the mountpoint (an autofs entry can coexist).
    dev = NAS.stat().st_dev
    device = f"{os.major(dev)}:{os.minor(dev)}"
    mounts = (line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines())
    require(any(m[2] == device and m[4] == str(NAS) and m[m.index("-") + 1] == "cifs"
                for m in mounts), f"{NAS} is not mounted as CIFS")
    storage = (BATCH / "storage").resolve(strict=True)
    require(storage == (REPO / "data/runs/iteration_140").resolve(strict=True)
            and storage.is_relative_to(NAS) and storage.stat().st_dev == dev, "wrong batch storage")
    root = storage / "production"
    out = root / "experiments/batch_140/results.json"
    require(os.environ.get("CLAUDE_PROJECT_DIR") == str(root)
            and out.parent.resolve(strict=True) == out.parent and out.parent.stat().st_dev == dev
            and not out.is_symlink(), f"expected native output under the real production root {root}")
    return out


def checkpoint(out, record):
    def display(value):
        if isinstance(value, Fraction):
            return float(value)
        raise TypeError(f"cannot serialize {type(value).__name__}")

    with tempfile.NamedTemporaryFile("w", dir=out.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump({EXP: record}, f, default=display, allow_nan=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)


def registered_inputs(record):
    import yaml

    docs = {}
    for name in ("brief.md", "design.yaml"):
        path = BATCH / name
        blob = subprocess.check_output(["git", "-C", str(REPO), "show", f"{PIN}:{path.relative_to(REPO)}"])
        require(path.read_bytes() == blob, f"{name} differs from {PIN}")
        docs[name] = blob
    design = yaml.safe_load(docs["design.yaml"])
    record.update(design=design, hypothesis=design["hypothesis"],
                  document_sha256={k: hashlib.sha256(v).hexdigest() for k, v in docs.items()})
    require(design["experiment"] == EXP, "unexpected registered experiment")
    blobs = {}
    for name, spec in design["inputs"].items():
        path = (REPO / spec["path"]).resolve(strict=True)
        require(path.is_relative_to(NAS) and path.stat().st_dev == NAS.stat().st_dev, f"input outside CIFS: {path}")
        blob = path.read_bytes()  # Parse the same bytes that passed the digest check.
        digest = hashlib.sha256(blob).hexdigest()
        record["inputs"][name] = dict(path=str(path), bytes=len(blob), expected_sha256=spec["sha256"], sha256=digest)
        require(digest == spec["sha256"], f"{name} SHA-256 mismatch: {digest}")
        blobs[name] = blob
    return design, blobs


def keyed(rows, field):
    result = {r[field]: r for r in rows}
    require(len(result) == len(rows) and all(result), f"duplicate or empty census key: {field}")
    return result


def read_matrix(blob, census, design):
    import numpy as np
    import pandas as pd

    ref = census["matrix"]
    stable = design["feature"]["ensembl"]
    require(census["status"] == "completed" and census["geo"]["series"] == "GSE113165"
            and census["ensembl"]["id"] == ref["registered_stable_id"] == stable
            and census["ensembl"]["display_name"] == design["feature"]["symbol"],
            "census, series or target identity mismatch")
    with gzip.open(io.BytesIO(blob), "rt", encoding="utf-8", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t", strict=True))
        require(header[0] == "geneid" and len(set(header)) == len(header) and all(header), "invalid matrix header")
        counts = pd.read_csv(stream, sep="\t", header=None, names=header, index_col="geneid", keep_default_na=False)
    libraries = keyed(ref["libraries"], "hci_id")
    geo = keyed(census["geo"]["samples"], "gsm")
    hci = keyed(list(geo.values()), "hci_id")
    n = design["primary"]["n"] + design["younger"]["n"]
    require(set(counts.columns) == set(hci) == set(libraries) and len(libraries) == 2 * n
            and len(census["roster"]["participants"]) == n, "matrix/GEO/roster library inventory mismatch")
    matches = [gene for gene in counts.index.unique() if re.fullmatch(re.escape(stable) + r"(?:\.\d+)?", gene)]
    require(matches == ref["target_keys"] and len(matches) == 1
            and (counts.index == matches[0]).sum() == 1 and len(counts) == ref["gene_rows"],
            "matrix row count or unique registered JUNB row disagrees with census")
    values = counts.to_numpy()
    require(np.issubdtype(values.dtype, np.signedinteger) and values.min() >= 0
            and int(values.max()) * len(counts) <= np.iinfo(np.int64).max, "invalid integer counts or unsafe column sum")
    # Only positional information checked is the original column number. Every join uses its identifier.
    columns = {label: i for i, label in enumerate(counts.columns, 1)}
    return counts, matches[0], counts.sum(axis=0), columns, libraries, geo


def paired_change(before, after):
    require(before > 0 and after > 0, "nonpositive paired measurement")
    ratio, delta = after / before, after - before
    log = math.log2(ratio)
    require(all(math.isfinite(v) for v in (before, after, ratio, log, delta))
            and (ratio > 1) == (delta > 0) and (ratio == 1) == (delta == 0), "invalid paired arithmetic")
    return {"fold": ratio, "fold_exact": str(ratio), "log2_fold": log, "additive_change": delta}


def direction(fold):
    return "increase" if fold > 1 else "decrease" if fold < 1 else "tie"


def magnitude(lower, upper, margins):
    low, high = margins
    if lower >= high:
        return "material_increase"
    if upper <= low:
        return "material_decrease"
    if lower > low and upper < high:
        return "material_shift_excluded"
    return "inconclusive"


def half_binomial_cdf(n, last):
    return Fraction(sum(math.comb(n, j) for j in range(last + 1)), 2**n)


def summarize(people, margins, spec, confidence):
    n = len(people)
    require(n == spec["n"] and n > 0, "unexpected number of independent people")
    folds = sorted(p["fold"] for p in people.values())
    diffs = sorted(p["additive_change"] for p in people.values())
    left, right = folds[(n - 1) // 2], folds[n // 2]
    # Even n: the sign of the geometric midpoint relative to 1 is exact before taking a square root.
    product = left * right
    point = float(left) if left == right else math.sqrt(product)
    signs = {"positive": sum(r > 1 for r in folds), "negative": sum(r < 1 for r in folds), "ties": folds.count(1)}
    require(sum(signs.values()) == n and math.isfinite(point) and point > 0, "invalid fold or sign count")
    fold = {"median": point, "central_ratios_exact": [str(left), str(right)]}
    result = {"n_people": n, "subjects": sorted(people), "fold": fold, "point_direction": direction(product),
              "signs": signs, "log2_fold": {"median": math.log2(product) / 2},
              "percent_change": {"median": 100 * (point - 1)}}
    if "ranks" not in spec:  # Prefixes are exclusively descriptive.
        return result

    coverage = {k: 1 - 2 * half_binomial_cdf(n, k - 1) for k in range(1, (n + 1) // 2 + 1)}
    k = max(k for k, value in coverage.items() if value >= confidence)
    require([k, n - k + 1] == spec["ranks"], "calculated interval ranks differ from registration")
    lower, upper = folds[k - 1], folds[n - k]
    lo_delta, hi_delta = diffs[k - 1], diffs[n - k]
    delta = statistics.median(diffs)
    require(lower <= left <= right <= upper and lo_delta <= delta <= hi_delta, "rank interval misses its median")
    fold.update(interval=[lower, upper], interval_exact=[str(lower), str(upper)])
    result["log2_fold"]["interval"] = [math.log2(r) for r in (lower, upper)]
    result["percent_change"]["interval"] = [100 * (r - 1) for r in (lower, upper)]
    result.update(additive_change={"median": delta, "interval": [lo_delta, hi_delta],
                                   "median_exact": str(delta), "interval_exact": [str(lo_delta), str(hi_delta)]},
                  order_ranks_one_based=spec["ranks"], nominal_coverage=confidence,
                  continuous_binomial_reference_coverage=coverage[k], coverage_exact=str(coverage[k]),
                  interval_direction="increase" if lower > 1 else "decrease" if upper < 1 else "includes_null",
                  magnitude_class=magnitude(lower, upper, margins),
                  at_or_below_lower_margin=sum(r <= margins[0] for r in folds),
                  at_or_above_upper_margin=sum(r >= margins[1] for r in folds))
    return result


def cohort(census, matrix, spec, design, margins, confidence, *, primary):
    counts, target, totals, columns, libraries, geo = matrix
    age = spec["age"]
    qualified = census[age]
    roster = {s: p for s, p in census["roster"]["participants"].items() if p["age"] == age}
    people, used = {}, set()
    visits = design["primary"]["visits"]
    require(qualified["deposited_eligibility"] == "complete" and set(qualified["participants"]) == set(roster)
            and len(roster) == spec["n"], f"unexpected {age} roster or qualification")
    for subject, p in qualified["participants"].items():
        person = roster[subject]
        require(set(p["visits"]) == set(person["visits"]) == set(visits)
                and p["sex"] == person["sex"] and p["cpm_pass_both"] is True, f"invalid pair for {subject}")
        samples = {}
        for visit in visits:
            entry, = p["visits"][visit]
            gsm, lab = entry["gsm"], entry["hci_id"]
            sample, library = geo[gsm], libraries[lab]
            require(person["visits"][visit] == [gsm] and sample["accession"] == gsm and
                    (sample["subject"], sample["visit"], sample["age"], sample["sex"], sample["hci_id"])
                    == (subject, visit, age, p["sex"], lab) and lab not in used, f"specimen mismatch: {subject}/{visit}")
            used.add(lab)
            count, total = int(counts.at[target, lab]), int(totals.at[lab])
            require(count == library["feature_count"] == entry["junb_count"] and total == entry["total"] == library["total"]
                    and columns[lab] == library["column"] == entry["column"] and total > 0,
                    f"count, column or total disagrees with census: {lab}")
            cpm = Fraction(CPM * count, total)
            require(cpm >= design["primary"]["floor_cpm"] and entry["meets_floor"] is True
                    and library["meets_floor"] is True and float(cpm) == entry["cpm"] == library["cpm"],
                    f"census CPM or floor mismatch: {lab}")
            samples[visit] = dict(gsm=gsm, hci_id=lab, column=columns[lab], junb_count=count, total=total, cpm=cpm)
        people[subject] = {"age": age, "sex": p["sex"], "visits": samples,
                           **paired_change(samples["pre"]["cpm"], samples["post"]["cpm"])}
    require(used == {s["hci_id"] for s in geo.values() if s["age"] == age}, f"incomplete {age} specimen coverage")
    stats = summarize(people, margins, spec, confidence)
    if primary:
        signs = stats["signs"]
        n = len(people)
        # Symmetry: Pr(Bin(n,1/2) >= max sign count), with all ties retained in n.
        p = min(Fraction(1), 2 * half_binomial_cdf(n, n - max(signs["positive"], signs["negative"])))
        stats.update(two_sided_sign_p=p, sign_p_exact=str(p), sign_test_n_including_ties=n)
    return {**stats, "age": age, "unit": "CPM", "people": people,
            "sex_counts": dict(Counter(p["sex"] for p in people.values())),
            "interval_scope": "pointwise central order statistics under independent people with a common median"}


def comparison(alt, primary):
    return {"point_direction_changed": alt["point_direction"] != primary["point_direction"],
            "point_direction_reversed": {alt["point_direction"], primary["point_direction"]} == {"increase", "decrease"},
            "interval_direction_changed": alt["interval_direction"] != primary["interval_direction"],
            "magnitude_class_changed": alt["magnitude_class"] != primary["magnitude_class"]}


def omissions(primary, census, spec, margins, confidence):
    people = primary["people"]
    ids = spec["people"]
    pub = census["publication"]
    require(len(ids) == len(set(ids)) and set(ids) == set(pub["possible_omitted_subject_ids"])
            and set(ids) <= people.keys(), "omission IDs differ from registered census")
    scenarios = {}
    for omitted in ids:
        retained = {s: row for s, row in people.items() if s != omitted}
        require(Counter(p["sex"] for p in retained.values()) == pub["published_older_sex_counts"],
                f"omission fails to match published sex counts: {omitted}")
        stats = summarize(retained, margins, spec, confidence)
        scenarios[omitted] = {**stats, **comparison(stats, primary)}
    return {"by_omitted_subject": scenarios,
            "fold_median_range": [f(r["fold"]["median"] for r in scenarios.values()) for f in (min, max)],
            "absolute_cpm_median_range": [f(r["additive_change"]["median"] for r in scenarios.values()) for f in (min, max)],
            **{f"any_{key}": any(r[key] for r in scenarios.values()) for key in comparison(primary, primary)},
            "interval_scope": "eight unweighted conditional rosters; each rank interval is pointwise"}


def blocks(primary, spec, margins, confidence):
    grouped = {prefix: {} for prefix in spec}
    for s, p in primary["people"].items():
        prefixes = {row["hci_id"].partition("X")[0] for row in p["visits"].values()}
        require(len(prefixes) == 1 and prefixes <= grouped.keys(), f"unexpected or mixed acquisition prefix for {s}")
        grouped[prefixes.pop()][s] = p
    estimates = {prefix: summarize(rows, margins, {"n": spec[prefix]}, confidence) for prefix, rows in grouped.items()}
    opposite = {r["point_direction"] for r in estimates.values()} == {"increase", "decrease"}
    return {"by_prefix": estimates, "pooled_median_fold": primary["fold"]["median"],
            "opposite_prefix_median_signs": opposite, "pooled_sign_specific_to_observed_mix": opposite,
            "scope": "technical identifiers; parent trial and treatment membership unverified"}


def normalization(primary, counts, target, design, margins, confidence):
    import numpy as np
    import pandas as pd
    from pydeseq2.preprocessing import deseq2_norm_fit, deseq2_norm_transform

    people = primary["people"]
    labels = [v["hci_id"] for p in people.values() for v in p["visits"].values()]
    require(len(set(labels)) == len(labels) == design["normalization"]["libraries"], "older fit library mismatch")
    older = counts.loc[:, labels].T
    samples = older.to_numpy()
    means, use = deseq2_norm_fit(samples)
    require(use.any() and np.array_equal(use, (samples > 0).all(axis=0)), "invalid positive-in-all reference genes")
    normalized, factors = deseq2_norm_transform(samples, means, use)
    require(factors.shape == (len(older),) and np.isfinite(factors).all() and (factors > 0).all(),
            "invalid PyDESeq2 factors")
    # The package returns arrays in its input order; restore that exact labeled index before any pairing.
    factors = pd.Series(factors, index=older.index)
    normalized_target = pd.Series(normalized[:, older.columns.get_loc(target)], index=older.index)
    pairs = {}
    for subject, person in people.items():
        values = {}
        for visit, row in person["visits"].items():
            lab = row["hci_id"]
            value = Fraction(row["junb_count"]) / Fraction.from_float(float(factors.at[lab]))
            require(float(value) == normalized_target.at[lab], f"normalized target/size factor mismatch: {lab}")
            values[visit] = value
        pairs[subject] = {"normalized_counts": values, **paired_change(values["pre"], values["post"])}
    stats = summarize(pairs, margins, design["primary"], confidence)
    return {**stats, **comparison(stats, primary), "people": pairs, "unit": "JUNB count divided by fitted size factor",
            "reference_gene_count": int(use.sum()), "size_factors_by_hci_id": factors.to_dict(),
            "cpm_magnitude_class": primary["magnitude_class"], "cpm_point_direction": primary["point_direction"],
            "denominator_sensitive": stats["magnitude_class"] != primary["magnitude_class"],
            "interval_scope": "descriptive rank envelope; the 38 older libraries share fitted size factors"}


def main():
    out = destination()  # Never write a checkpoint to a fallback disk or an alternate output root.
    record = dict(id=EXP, registration=PIN, started_utc=datetime.now(timezone.utc).isoformat(),
                  status="running", runs=1, seeds=[], across_seed_sd=None, inputs={}, arms={}, errors={})
    arms = record["arms"]

    def arm(name, fn, *args, **kwargs):
        try:
            data = fn(*args, **kwargs)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            record["errors"][name] = error
            arms[name] = dict(status="failed", error=error)
            data = None
        else:
            arms[name] = dict(status="completed", **data)
        checkpoint(out, record)
        return data

    try:
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[env] = "1"
        command = ["python3", "tools/dispatch.py", "run", "experiments/batch_140/measure.py", "--cpu", "1",
                   "--output-dir", str(out.parent)]
        versions = {}
        for package in ("PyYAML", "numpy", "pandas", "pydeseq2"):
            try:
                versions[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                versions[package] = "not installed"
        record["environment"] = dict(provider="local", cpu_requested=1, affinity=sorted(os.sched_getaffinity(0)),
                                     gpu="unused", cuda="unused", python=sys.version, versions=versions,
                                     platform=platform.platform(), output=str(out),
                                     script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     worker_command=shlex.join([sys.executable, *sys.argv]),
                                     registered_dispatch=f"CLAUDE_PROJECT_DIR={shlex.quote(str(out.parents[2]))} "
                                                         f"{shlex.join(command)}")
        checkpoint(out, record)
        design, blobs = registered_inputs(record)
        census = json.loads(blobs["census"])["exp_139_bedrest_coverage"]
        matrix = read_matrix(blobs["matrix"], census, design)
        record["matrix"] = dict(target_row=matrix[1], gene_rows=len(matrix[0]), library_count=len(matrix[3]))
        spec = design["primary"]
        confidence = Fraction(str(spec["nominal_coverage"]))
        margins = tuple(Fraction(str(x)) for x in spec["fold_margins"])
        record["scope"] = ("Within-person relative RNA abundance during bed rest. Independent, exchangeable people "
                           "are required for population inference. Age interaction, individual treatment membership "
                           "and the original older publication roster are unverified.")
        primary = arm("primary_cpm", cohort, census, matrix, spec, design, margins, confidence, primary=True)
        arm("younger_cpm", cohort, census, matrix, design["younger"], design, margins, confidence, primary=False)
        if primary is not None:
            arm("roster_omissions", omissions, primary, census, design["omissions"], margins, confidence)
            arm("acquisition_blocks", blocks, primary, design["blocks"], margins, confidence)
            arm("median_of_ratios", normalization, primary, matrix[0], matrix[1], design, margins, confidence)
        else:
            for name in ("roster_omissions", "acquisition_blocks", "median_of_ratios"):
                arms[name] = dict(status="unassessed", reason="validated older pairs unavailable")
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["experiment"] = f"{type(exc).__name__}: {exc}"
    record["status"] = "completed"
    if record["errors"]:
        record["status"] = "partial_failure" if any(a["status"] == "completed" for a in arms.values()) else "failed"
        print(json.dumps(record["errors"]), file=sys.stderr, flush=True)
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint(out, record)
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
