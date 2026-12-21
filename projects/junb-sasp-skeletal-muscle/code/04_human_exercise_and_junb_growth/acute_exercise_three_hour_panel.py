"""Batch 091, exp_091_exercise (H091A): paired acute-exercise change in the fixed twelve-gene panel, GSE249921.

Registered (brief.md, design.yaml, inputs.sha256). One deterministic CPU pass: no seeds, no p-values.
Dispatch from the repository root with the explicit output directory; the dispatcher's default (this folder)
would unlink the tracked experiments/batch_091/results.json symlink before routing:

Writes {"exp_091_exercise": {...}} atomically to run/results.json on the NAS and prints one status line, never
a scientific value. Exit 0 = completed, 1 = failed. A failure after the mount check is recorded with its stage.
"""

import gzip
import hashlib
import io
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

EXPERIMENT = "exp_091_exercise"
BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
OUTPUT = BATCH / "run" / "results.json"
REGISTRATION = "e848f483c2b634717d4319a7f2d844cbb82122ae"
FROZEN = {  # sha256 of each registered contract as committed in REGISTRATION
    "brief.md": "a3fd372e0f818e72c24194be90fd3cd6a9feacc68577e073cde475a290682d99",
    "design.yaml": "163bec544848d6c6de4bd0d5e4ace903232f1c1e60ba4fc2eba51aaa185f2d4e",
    "inputs.sha256": "8ca749205f30e490599d9149c8033ed2d8dc172197e4da5b31db1b8e76c4f3e6",
}
INPUTS = {  # project-relative paths exactly as listed in inputs.sha256
    "counts": "data/runs/iteration_091/sources/exercise_counts.tsv.gz",
    "series": "data/runs/iteration_089/sources/GSE249921.soft",
    "samples": "data/runs/iteration_089/sources/GSE249921_gsm.soft",
    "hgnc": "data/runs/iteration_090/sources/hgnc_ids.json",
    "article": "data/runs/iteration_091/sources/exercise_article.xml",  # pinned provenance; hash-verified, not parsed
}
SUFFIXES = ("1B", "2B", "3B")  # title suffixes of design times [rest, 3hr_post, 48hr_post]
LIMITS = [
    "Intervals are two-sided 95% working Student t intervals for a paired mean (participant SD, n-1 df). They "
    "assume independent participants and approximately normal sampling distributions of the means; the 13- and "
    "12-participant three-visit subsets give weaker support. No hypothesis-test p-values are computed.",
    "Zero is the finite-file directional boundary; no clinical minimum or variance was registered.",
    "The deposited scale is disputed (GEO calls the matrix raw counts and describes TMM normalization). Closing "
    "each column to one million cancels a column-wide multiplier, not a feature-specific transform. Integral "
    "entries alone do not establish raw scale.",
    "Rank fractions preserve within-library order under monotone transforms but share the compositional "
    "denominator and cannot establish absolute expression.",
    "GEO supplies age, sex, tissue and time but no processing batch. Recorded participant labels cannot establish "
    "molecular identity; no sex-marker exclusion or substitution was applied.",
    "The rest biopsy is from the contralateral leg. Clock time, continued fasting, repeated sampling, systemic "
    "response, tissue composition and trial visit are not separated from exercise; there is no time-matched "
    "nonexercise arm. The 48-hour substudy is selected. Young/old differences include cohort differences.",
    "No sign, interval or sensitivity establishes tissue senescence, its specificity, or an isolated effect of exercise.",
    "Quartiles use numpy.percentile method 'linear' (Hyndman-Fan type 7).",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def on_nas(path, within=NAS):
    """Resolve symlinks and require the live CIFS NAS mount, not only its autofs trigger."""
    real = path.resolve(strict=True)
    require(real.is_relative_to(within), f"{real} is outside {within}")
    mounts = subprocess.check_output(["findmnt", "-rn", "-T", str(real), "-o", "TARGET,FSTYPE"], text=True)
    mounts = mounts.splitlines()  # autofs can list its trigger before the effective CIFS mount at the same path
    require(mounts and mounts[-1].split() in ([str(NAS), "cifs"], [str(NAS), "smb3"]),
            f"expected live CIFS NAS for {real}, observed {mounts}")
    return real


def load_inputs(manifest, data_root, records):
    """Read each pinned input once; the bytes hashed are the bytes parsed."""
    entries = {}
    for line in manifest.splitlines():
        digest, relative = line.split(None, 1)
        require(relative not in entries, f"duplicate manifest path {relative}")
        entries[relative] = digest
    require(set(entries) == set(INPUTS.values()), f"manifest paths differ from the registered inputs: {sorted(entries)}")
    data = {}
    for key, relative in INPUTS.items():
        record = records[key] = {"path": relative, "expected_sha256": entries[relative]}
        try:
            real = on_nas(ROOT / relative, within=data_root)  # mount checked immediately before this read
            require(real.is_file(), f"{real} is not a regular file")
            raw = real.read_bytes()
            record.update(resolved=str(real), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            require(record["sha256"] == record["expected_sha256"], "sha256 differs from the manifest")
            record["status"], data[key] = "verified", raw
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
    failed = [key for key, record in records.items() if record["status"] != "verified"]
    require(not failed, f"unverified inputs: {failed}")
    return data


def crosswalk(series_text, sample_text, design):
    """Join SOFT sample records to the series accession list; return libraries by title and participants."""
    times, ages = design["times"], (design["primary_age"], design["secondary_age"])
    series_lines = series_text.splitlines()
    require("^SERIES = GSE249921" in series_lines, "series SOFT is not GSE249921")
    listed = [line.removeprefix("!Series_sample_id = ") for line in series_lines
              if line.startswith("!Series_sample_id = ")]
    require(len(listed) == len(set(listed)) == design["expected_libraries"],
            f"series lists {len(listed)} accessions, {len(set(listed))} unique")
    libraries = {}
    for block in re.split(r"(?m)^(?=\^)", sample_text):
        lines = block.splitlines()
        if not lines or not lines[0].startswith("^SAMPLE"):
            continue
        head = re.fullmatch(r"\^SAMPLE = (GSM\d+)", lines[0])
        require(head, f"malformed SOFT record header {lines[0]!r}")
        gsm = head[1]

        def values(field):
            prefix = f"!Sample_{field} = "
            return [line.removeprefix(prefix) for line in lines if line.startswith(prefix)]

        titles = values("title")
        require(len(titles) == 1 and values("geo_accession") == [gsm], f"{gsm}: needs one title and its own accession")
        require("GSE249921" in values("series_id"), f"{gsm}: not a GSE249921 sample")
        pairs = [value.partition(": ") for value in values("characteristics_ch1")]
        traits = {key: value for key, sep, value in pairs if sep}
        require(len(traits) == len(pairs) and traits.keys() == {"tissue", "age", "Sex", "training time_point"},
                f"{gsm}: needs exactly one tissue, age, Sex and training time_point characteristic")
        title = titles[0]
        participant, hyphen, suffix = title.rpartition("-")
        visit, age = traits["training time_point"], traits["age"]
        require(hyphen and participant, f"{gsm}: title {title!r} has no participant code")
        require(visit in times and suffix == SUFFIXES[times.index(visit)],
                f"{gsm}: title suffix {suffix!r} disagrees with recorded visit {visit!r}")
        require(age in ages, f"{gsm}: unregistered age group {age!r}")
        require(title not in libraries, f"duplicate title {title}")
        libraries[title] = {"gsm": gsm, "participant": participant, "visit": visit, "age": age,
                            "sex": traits["Sex"], "tissue": traits["tissue"]}
    require(sorted(lib["gsm"] for lib in libraries.values()) == sorted(listed),
            "SOFT sample records differ from the series accession list")

    people = {}
    for title in sorted(libraries):
        lib = libraries[title]
        person = people.setdefault(lib["participant"], {"age": lib["age"], "sex": lib["sex"], "libraries": {}})
        require((person["age"], person["sex"]) == (lib["age"], lib["sex"]),
                f"{lib['participant']}: age group or sex differs between visits")
        require(lib["visit"] not in person["libraries"], f"{lib['participant']}: repeated {lib['visit']} library")
        person["libraries"][lib["visit"]] = title
    for pid, person in people.items():
        require(set(person["libraries"]) in (set(times[:2]), set(times)),
                f"{pid}: visits {sorted(person['libraries'])} are not rest and 3hr_post with optional 48hr_post")
    for age in ages:
        group = [person for person in people.values() if person["age"] == age]
        late = sum(times[2] in person["libraries"] for person in group)
        require(len(group) == design["expected_participants"][age] and late == design["expected_three_visits"][age],
                f"{age}: {len(group)} paired and {late} three-visit participants differ from registration")
    return libraries, dict(sorted(people.items()))


def read_matrix(raw, titles):
    """Return sample columns, unique gene-row keys and a validated finite nonnegative rows x libraries array."""
    with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline().rstrip("\r\n").split("\t")
    columns = header[2:]
    require(header[:2] == ["Gene_Index", "Length"], f"unexpected leading columns {header[:2]}")
    require(len(columns) == len(set(columns)), "duplicate sample column names")
    require(set(columns) == set(titles), "matrix sample columns differ from SOFT titles")
    dtypes = {"Gene_Index": str, "Length": str, **dict.fromkeys(columns, "float64")}
    frame = pd.read_csv(io.BytesIO(raw), sep="\t", compression="gzip", dtype=dtypes, keep_default_na=False)
    require(list(frame.columns) == header, "parsed header differs from the raw header")
    keys = frame["Gene_Index"].tolist()
    require(all(keys) and len(set(keys)) == len(keys), "Gene_Index keys must be non-empty and unique")
    values = frame[columns].to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(values) | (values < 0)
    if bad.any():
        row, col = np.argwhere(bad)[0]
        raise ValueError(f"{int(bad.sum())} non-finite or negative entries; first at {keys[row]} in {columns[col]}")
    return columns, keys, values


def panel_rows(keys, ids):
    """Each panel gene must own exactly one row whose first two @-fields are its pinned Ensembl ID and symbol."""
    by_id, by_symbol = {}, {}
    for row, key in enumerate(keys):
        fields = key.split("@")
        by_id.setdefault(fields[0], []).append(row)
        if len(fields) > 1:
            by_symbol.setdefault(fields[1], []).append(row)
    rows = {}
    for symbol, stable in ids.items():
        found = by_id.get(stable, [])
        require(len(found) == 1 and by_symbol.get(symbol) == found,
                f"{symbol}/{stable}: rows by ID {found} and by symbol {by_symbol.get(symbol, [])} are not one shared row")
        rows[symbol] = found[0]
    return rows


def paired(diff):
    """Descriptive summary and two-sided 95% working t interval of participant-level paired differences."""
    n = int(diff.size)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1)) * sd / n ** 0.5
    q1, median, q3 = (float(q) for q in np.percentile(diff, [25, 50, 75]))
    return {"n": n, "mean": mean, "sd": sd, "ci95": [mean - half, mean + half], "median": median,
            "quartiles": [q1, q3], "range": [float(diff.min()), float(diff.max())],
            "signs": {"positive": int((diff > 0).sum()), "negative": int((diff < 0).sum()),
                      "zero": int((diff == 0).sum())}}


def analyse(design, data, progress):
    times, genes = design["times"], design["genes"]
    rest, three, late = times
    primary, secondary = design["primary_age"], design["secondary_age"]

    progress["stage"] = "crosswalk"
    libraries, people = crosswalk(data["series"].decode(), data["samples"].decode(), design)
    groups = {age: [pid for pid, person in people.items() if person["age"] == age] for age in (primary, secondary)}

    progress["stage"] = "panel_map"
    pinned = json.loads(data["hgnc"])
    ids = {gene: pinned.get(gene) for gene in genes}
    require(len(genes) == len(set(genes)) == 12 and len(set(ids.values())) == 12
            and all(isinstance(v, str) and re.fullmatch(r"ENSG\d{11}", v) for v in ids.values()),
            "the pinned HGNC map lacks twelve unique panel Ensembl IDs")

    progress["stage"] = "matrix"
    columns, keys, counts = read_matrix(data["counts"], libraries)
    rows = panel_rows(keys, ids)
    sums, detected = counts.sum(axis=0), (counts > 0).sum(axis=0)
    require(np.isfinite(sums).all() and (sums > 0).all(), "every library needs a positive finite column sum")

    progress["stage"] = "scores"
    col = {title: j for j, title in enumerate(columns)}
    panel = [rows[gene] for gene in genes]
    gene_log = np.log2(1 + 1e6 * counts[panel] / sums)  # genes x libraries; zeroes stay zero
    score = gene_log.mean(axis=0)

    def at(values, pids, visit):
        return np.array([values[col[people[pid]["libraries"][visit]]] for pid in pids])

    def change(values, pids, after, before):
        return at(values, pids, after) - at(values, pids, before)

    rest_to_3h = {age: {"mean_score": {rest: float(at(score, pids, rest).mean()),
                                       three: float(at(score, pids, three).mean())},
                        "change": paired(change(score, pids, three, rest))} for age, pids in groups.items()}

    older = groups[primary]
    diff = change(score, older, three, rest)
    drop_one = [float(np.delete(diff, i).mean()) for i in range(diff.size)]
    drop_gene = {gene: float(change(np.delete(gene_log, j, axis=0).mean(axis=0), older, three, rest).mean())
                 for j, gene in enumerate(genes)}
    gene_change = {gene: float(change(gene_log[j], older, three, rest).mean()) for j, gene in enumerate(genes)}
    ranked = [col[people[pid]["libraries"][visit]] for pid in older for visit in (rest, three)]
    rank_score = np.full(len(columns), np.nan)  # filled only for the registered older rest/3hr_post libraries
    rank_score[ranked] = (stats.rankdata(counts[:, ranked], method="average", axis=0)[panel]
                          / counts.shape[0]).mean(axis=0)
    rank_change = float(change(rank_score, older, three, rest).mean())

    subsets = {}
    for age, pids in groups.items():
        subset = [pid for pid in pids if late in people[pid]["libraries"]]
        subsets[age] = {"participants": subset, "mean_score": {t: float(at(score, subset, t).mean()) for t in times},
                        "changes": {f"{b}-{a}": paired(change(score, subset, b, a))
                                    for a, b in ((rest, three), (rest, late), (three, late))}}

    mean = rest_to_3h[primary]["change"]["mean"]
    lower, upper = rest_to_3h[primary]["change"]["ci95"]
    direction = ("rise_supported" if lower > 0 and rank_change > 0 else
                 "rise_contradicted" if upper < 0 and rank_change < 0 else "inconclusive")

    participants = {}
    for pid, person in people.items():
        entry = participants[pid] = {"age": person["age"], "sex": person["sex"], "libraries": person["libraries"],
                                     "score": {v: float(score[col[t]]) for v, t in person["libraries"].items()}}
        if person["age"] == primary:
            entry["rank_score"] = {v: float(rank_score[col[person["libraries"][v]]]) for v in (rest, three)}

    return {
        "hypothesis": "H091A",
        "unit": "participant",
        "crosswalk": {
            "libraries": len(libraries),
            "title_suffix_visit": dict(zip(SUFFIXES, times)),
            "libraries_by_age_visit": {age: {t: sum(lib["age"] == age and lib["visit"] == t
                                                    for lib in libraries.values()) for t in times} for age in groups},
            "participants_by_age": {age: len(pids) for age, pids in groups.items()},
            "three_visit_participants_by_age": {age: len(s["participants"]) for age, s in subsets.items()},
            "participant_sex_by_age": {age: {sex: sum(people[pid]["sex"] == sex for pid in pids)
                                             for sex in sorted({people[pid]["sex"] for pid in pids})}
                                       for age, pids in groups.items()},
            "tissue": sorted({lib["tissue"] for lib in libraries.values()}),
            "processing_batch": "not recorded by GEO",
        },
        "matrix": {
            "rows": counts.shape[0], "libraries": counts.shape[1], "entries": int(counts.size),
            "excluded_columns": ["Gene_Index", "Length"],
            "nonintegral_entries": int(np.count_nonzero(counts != np.floor(counts))),
            "zero_entries": int(np.count_nonzero(counts == 0)), "max_entry": float(counts.max()),
            "column_sum_range": [float(sums.min()), float(sums.max())],
            "detected_rows_range": [int(detected.min()), int(detected.max())],
            "panel_rows": {gene: keys[rows[gene]] for gene in genes},
        },
        "outputs": {
            "score": "mean over the twelve genes of log2(1 + 1e6 * value / full column sum)",
            "rest_to_3hr_post": rest_to_3h,
            f"{primary}_minus_{secondary}_mean_change":
                rest_to_3h[primary]["change"]["mean"] - rest_to_3h[secondary]["change"]["mean"],
            "primary_sensitivity": {
                "leave_one_participant_out_range": [min(drop_one), max(drop_one)],
                "leave_one_gene_out": {"by_omitted_gene": drop_gene,
                                       "range": [min(drop_gene.values()), max(drop_gene.values())]},
                "gene_mean_changes": gene_change,
                "rank_fraction": {"n": int(diff.size), "rows_ranked": counts.shape[0], "mean_change": rank_change},
            },
            "three_visit_subsets": subsets,
            "decision": {
                "primary": f"{primary} mean {three} minus {rest} panel change",
                "literal_sign": "positive" if mean > 0 else "negative" if mean < 0 else "zero",
                "finite_file_prediction": "met" if mean > 0 else "failed",
                "ci95": [lower, upper], "rank_mean_change": rank_change, "cohort_direction": direction,
            },
        },
        "participants": participants,
        "libraries": {title: {"gsm": libraries[title]["gsm"], "column_sum": float(sums[j]),
                              "detected_rows": int(detected[j]), "panel": counts[panel, j].tolist()}
                      for title, j in col.items()},
        "panel_order": genes,
        "limits": LIMITS,
    }


def write_atomic(text, data_root):
    directory = on_nas(OUTPUT.parent, within=data_root)  # mount re-checked immediately before writing
    fd, staged = tempfile.mkstemp(dir=directory, prefix=".results.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(text + "\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(staged, directory / OUTPUT.name)
    finally:
        Path(staged).unlink(missing_ok=True)


def main():
    started = now()
    data_root = on_nas(ROOT / "data")  # refuse to start without the NAS
    destination = on_nas(OUTPUT.parent, within=data_root) / OUTPUT.name
    provenance = {
        "registration": REGISTRATION, "frozen_sha256": FROZEN,
        "implement_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs": {}, "data_root": str(data_root), "output": str(destination),
        "command": [sys.executable, *sys.argv], "started_utc": started,
        "environment": {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
                        "packages": {p: metadata.version(p) for p in ("numpy", "pandas", "scipy", "PyYAML")},
                        "gpu": "not used", "cuda": "not used", "seeds": "none; deterministic calculation"},
    }
    progress = {"stage": "design"}
    try:
        frozen = {name: (BATCH / name).read_bytes() for name in FROZEN}
        for name, raw in frozen.items():
            require(hashlib.sha256(raw).hexdigest() == FROZEN[name], f"{name} differs from registration {REGISTRATION}")
        design = yaml.safe_load(frozen["design.yaml"])
        require(design["experiments"][0]["id"] == EXPERIMENT and ROOT / design["output"] == OUTPUT
                and design["input_manifest"] == "experiments/batch_091/inputs.sha256",
                "design experiment, output or manifest path differs from this script")
        progress["stage"] = "inputs"
        data = load_inputs(frozen["inputs.sha256"].decode(), data_root, provenance["inputs"])
        result = {"status": "completed", **analyse(design, data, progress)}
    except Exception as exc:
        result = {"status": "failed", "failure_stage": progress["stage"], "reason": f"{type(exc).__name__}: {exc}"}
    provenance["finished_utc"] = now()
    result["provenance"] = provenance
    try:
        text = json.dumps({EXPERIMENT: result}, allow_nan=False)
    except (TypeError, ValueError) as exc:
        result = {"status": "failed", "failure_stage": "serialization",
                  "reason": f"{type(exc).__name__}: {exc}", "provenance": provenance}
        text = json.dumps({EXPERIMENT: result}, allow_nan=False)
    write_atomic(text, data_root)
    code = 0 if result["status"] == "completed" else 1
    status = {"experiment": EXPERIMENT, "status": result["status"], "exit_code": code, "results": str(destination)}
    if code:
        status["failure_stage"] = result["failure_stage"]
    print(json.dumps(status))
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"{EXPERIMENT} failed before a result could be written: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
