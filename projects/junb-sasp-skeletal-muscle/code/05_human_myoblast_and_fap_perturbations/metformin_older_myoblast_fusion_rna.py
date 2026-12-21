"""H189A. Anonymous fusion margins and within-donor inflammatory RNA changes."""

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
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from tempfile import NamedTemporaryFile

EXP = "exp_189_metformin"
PIN = "7f396ff4ae27fd9f16cf9096e464e840fc356818"
BATCH = Path("experiments/batch_189")
NAS = Path("<DATA_ROOT>")
# Fingerprints of the registered documents at PIN. The script can run outside a Git checkout.
DOCS = {
    "brief.md": "54321ccf0820d330542ece2a43d0df9111f36b72ec32b82f7e412b9870db430f",
    "design.yaml": "dde8b2865fb932e881d4189628cd4cbbd95e66ba3ef9cb17407b0ca05d4a94a9",
    "inputs.sha256": "7ad4024a231a0e1a705c65bde1b3a3c01816d01984d0b90fc7b0ac630b653daa",
}
# These post-registration source transcriptions were adjudicated before numerical execution.
READINGS = {
    "fusion-reading.json": "98ae2b9f9d977eb220eca3cf4f56ff268a99f9d1a74145fa08a06e62a1e5fcf3",
    "figure-A.md": "2baf0381d340847d8237e5a12663ce257a2383c0367c0613ede9a46ffaace1fb",
    "figure-B.md": "dc39c87f795bca68e78854d205787cc7e0d9bed559e33c4862d3887b4a899714",
}
MATRIX = "GSE153953_counts_raw_17738R.txt.gz"
SOFT = "GSE153953_family.soft.gz"
IMAGE = "ajpcell.00469.2020_f001.jpg"
GTF = "Homo_sapiens.GRCh38.98.gtf.gz"
HALLMARK = "hallmark.json"
HGNC = "hgnc_ids.json"
# brief.md and design.yaml prescribe all genes, exclusions, thresholds and denominators.
PANEL = "CCL2 CXCL1 CXCL2 CXCL3 CXCL6 IL6 CXCL8 SERPINE1 MMP1 MMP3 PLAU PLAUR".split()
EXCLUDED = {"METF008", "METF017"}
ROSTER = 8
MILLION = 1_000_000
GENE = re.compile(r"ENSG[0-9]{11}")
DIRECTIONS = ("increase", "decrease", "tie")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def absolute_env(name):
    raw = os.environ.get(name, "")
    require(Path(raw).is_absolute(), f"{name} must specify an absolute path")
    return Path(raw).resolve()


def output_path():
    directory = absolute_env("MET189_OUTPUT")
    require(NAS in directory.parents, f"Output must be below {NAS}: {directory}")
    existing = next(p for p in (directory, *directory.parents) if p.exists())
    mount = subprocess.check_output(
        ["findmnt", "-T", str(existing), "-n", "-t", "cifs", "-o", "TARGET"], text=True
    ).strip()
    require(mount == str(NAS), f"Expected {NAS} mounted as CIFS, found {mount!r}")
    directory.mkdir(parents=True, exist_ok=True)
    require(not any(directory.iterdir()), f"Output directory must be fresh: {directory}")
    return directory / "results.json"


def write_result(path, record):
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump({EXP: record}, out, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
            out.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_inputs(root, record):
    docs = {name: (root / BATCH / name).read_bytes() for name in DOCS}
    require({n: sha(b) for n, b in docs.items()} == DOCS, "Registration integrity failure")
    files = {}
    for line in docs["inputs.sha256"].decode("ascii").splitlines():
        expected, rel = line.split(None, 1)
        path = root / rel
        name = path.name
        require(name not in files, f"Duplicate manifest name {name}")
        info = record["inputs"][name] = {"path": rel, "expected_sha256": expected}
        try:
            blob = path.read_bytes()
            info.update(bytes=len(blob), sha256=sha(blob))
            require(info["sha256"] == expected, f"SHA-256 mismatch: {rel}")
            files[name] = blob
        except (OSError, ValueError) as exc:
            files[name] = None
            info["error"] = str(exc)
            record["errors"][name] = str(exc)
    require(set(files) == {MATRIX, SOFT, IMAGE, GTF, HALLMARK, HGNC}, "Unexpected manifest files")
    return files


def text_gzip(blob):
    return gzip.open(io.BytesIO(blob), "rt", encoding="utf-8", newline="")


def sample_key(blob):
    samples = {}
    active = None
    with text_gzip(blob) as stream:
        for line in stream:
            key, sep, value = line.rstrip("\r\n").partition(" = ")
            if key.startswith("^"):
                active = None
                if key == "^SAMPLE":
                    require(re.fullmatch(r"GSM[0-9]+", value) and value not in samples,
                            f"Invalid or duplicated SOFT accession {value!r}")
                    active = samples[value] = {}
            elif active is not None and key in {
                "!Sample_geo_accession", "!Sample_title", "!Sample_characteristics_ch1"
            }:
                require(sep, f"Missing SOFT field value in {line!r}")
                if key == "!Sample_characteristics_ch1":
                    key, sep, value = value.partition(": ")
                    require(sep, f"Invalid SOFT characteristic {line!r}")
                require(key not in active and value.strip(), f"Repeated/empty SOFT field {key!r}")
                active[key] = value.strip()
    libraries, people = {}, defaultdict(dict)
    for gsm, s in samples.items():
        pid, age, visit, sex, hci = (s[k] for k in ("subject", "age", "time point", "Sex", "hci_id"))
        require(age in {"Old", "Young"} and sex in {"Female", "Male"} and s["tissue"] == "myoblasts",
                f"{gsm}: invalid study characteristics")
        require((age, visit) in {("Young", "N.A."), ("Old", "Pre"), ("Old", "Post")},
                f"{gsm}: age/visit mismatch")
        title = [hci, age, *([visit] if age == "Old" else []), sex, pid]
        require(s["!Sample_title"].split() == title and s["!Sample_geo_accession"] == gsm,
                f"{gsm}: SOFT title, accession and characteristics disagree")
        require(hci not in libraries and visit not in people[pid], f"{gsm}: repeated library or visit")
        libraries[hci] = dict(gsm=gsm, subject=pid, age=age, visit=visit, sex=sex, title=s["!Sample_title"])
        people[pid][visit] = hci
    older, young = {}, []
    for pid, visits in people.items():
        if set(visits) == {"N.A."}:
            young.append(pid)
        else:
            require(set(visits) == {"Pre", "Post"}, f"Incomplete visit pair: {pid}")
            require(len({libraries[h]["sex"] for h in visits.values()}) == 1, f"Conflicting sex: {pid}")
            older[pid] = visits
    require(len(samples) == len(libraries) == 24 and len(young) == len(older) == ROSTER,
            "Expected 24 libraries, eight young singletons and eight older pairs")
    # RNA Methods name these HCI libraries, independently of the subject-level exclusions.
    require(older["METF008"]["Pre"] == "17738X5" and older["METF017"]["Post"] == "17738X14",
            "Published QC exclusions disagree with SOFT")
    require(Counter(libraries[v["Pre"]]["sex"] for v in older.values()) == {"Female": 4, "Male": 4},
            "Older RNA roster disagrees with the documented fusion cohort")
    return libraries, older, sorted(young)


def count_matrix(blob, libraries):
    rows_by_id = {}
    with text_gzip(blob) as stream:
        rows = csv.reader(stream, delimiter="\t", strict=True)
        id_field, *columns = next(rows)
        require(id_field == "geneid" and len(columns) == 24 and set(columns) == libraries.keys(),
                "Count matrix header must match each of the 24 HCI library IDs once")
        totals, zeros = [0] * len(columns), [0] * len(columns)
        for number, row in enumerate(rows, 2):
            require(len(row) == len(columns) + 1, f"Count row {number}: incorrect width")
            gene = row[0]
            require(GENE.fullmatch(gene) and gene not in rows_by_id, f"Invalid/duplicate feature {gene!r}")
            require(all(x.isascii() and x.isdecimal() for x in row[1:]), f"{gene}: invalid raw count")
            values = list(map(int, row[1:]))
            rows_by_id[gene] = values
            for i, value in enumerate(values):
                totals[i] += value
                zeros[i] += value == 0
    require(all(math.isfinite(t) and t > 0 for t in totals), "Invalid library total")
    return rows_by_id, columns, totals, zeros


def fusion_reading(root, image):
    sources = {name: (root / BATCH / name).read_bytes() for name in READINGS}
    digests = {name: sha(blob) for name, blob in sources.items()}
    for name, expected in READINGS.items():
        require(digests[name] == expected, f"{name}: expected SHA-256 {expected}, observed {digests[name]}")
    reading = json.loads(sources["fusion-reading.json"])
    require(type(reading["roster"]) is int and reading["roster"] == ROSTER, "Invalid fusion roster")
    require(reading["source_sha256"] == sha(image), "Fusion reading refers to a different image")
    require(reading["notes"], "Missing adjudication notes")
    for name in ("fusion_positive", "fusion_gt5"):
        lo, hi = (reading[f"{name}_{key}"] for key in ("min", "max"))
        require(type(lo) is int and type(hi) is int and 0 <= lo <= hi <= ROSTER,
                f"Invalid {name} count interval")
    require(all(reading[f"fusion_gt5_{k}"] <= reading[f"fusion_positive_{k}"] for k in ("min", "max")),
            "Fusion threshold bounds must be nested in direction")
    return {"file": str(BATCH / "fusion-reading.json"), "sha256": digests["fusion-reading.json"],
            "source_files_sha256": digests, "reading": reading}


def hallmark_map(gtf, reference, observed):
    entry = json.loads(reference)["HALLMARK_INFLAMMATORY_RESPONSE"]
    names = entry["geneSymbols"]
    require(entry["systematicName"] == "M5932" and names and len(names) == len(set(names)),
            "Invalid Hallmark M5932 reference")
    candidates = {name: set() for name in names}
    with text_gzip(gtf) as gtf_lines:
        for line in gtf_lines:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\r\n").split("\t")
            require(len(fields) == 9, "Invalid Ensembl 98 GTF row")
            if fields[2] != "gene":
                continue
            attrs = dict(re.findall(r'(?:^|;\s*)(gene_id|gene_name) "([^"]+)"', fields[8]))
            name = attrs.get("gene_name")
            if name in candidates:
                candidates[name].add(attrs["gene_id"])
    matched, ambiguous, missing = {}, {}, {}
    for name, ids in candidates.items():
        if len(ids) > 1:
            ambiguous[name] = sorted(ids)
        elif not ids:
            missing[name] = "No exact Ensembl 98 gene name"
        else:
            gene = next(iter(ids))
            if gene in observed:
                matched[name] = gene
            else:
                missing[name] = f"Absent count row: {gene}"
    require(len(set(matched.values())) == len(matched), "Hallmark names map to a repeated count row")
    return dict(reference="M5932", total=len(names), matched=matched, missing=missing, ambiguous=ambiguous,
                unique_coverage=len(matched)/len(names), eligible=10*len(matched) >= 9*len(names))


def paired_changes(gene_ids, matrix, indices, totals, people):
    """Integer products give exact decisions at equality for both registered strict cutoffs."""
    n = len(gene_ids)
    results = {}
    for pid, visits in sorted(people.items()):
        scores, products, sizes = {}, {}, {}
        for visit, hci in visits.items():
            i = indices[hci]
            total = totals[i]
            values = [matrix[gene][i] for gene in gene_ids]
            scores[visit] = fmean(math.log2(1 + MILLION * count / total) for count in values)
            products[visit] = math.prod(total + MILLION * count for count in values)
            sizes[visit] = total
        # The product of (1+CPM) is a rational number with denominator total**n.
        post = products["Post"] * sizes["Pre"]**n
        pre = products["Pre"] * sizes["Post"]**n
        direction = "increase" if post > pre else "decrease" if post < pre else "tie"
        delta = scores["Post"] - scores["Pre"]
        if direction == "tie":
            delta = 0.0
        elif abs(delta) < 1e-10:
            # Stable subtraction near equality. This threshold affects display precision only.
            delta = math.log1p((post - pre) / pre) / (n * math.log(2))
        results[pid] = dict(pre_hci=visits["Pre"], post_hci=visits["Post"],
                            pre_score=scores["Pre"], post_score=scores["Post"], change=delta,
                            direction=direction, above_log2_1_25=4**n * post > 5**n * pre)
    return results


def summarize(pairs):
    changes = [p["change"] for p in pairs.values()]
    counts = Counter(p["direction"] for p in pairs.values())
    return dict(n=len(pairs), counts={s: counts[s] for s in DIRECTIONS},
                above_log2_1_25=sum(p["above_log2_1_25"] for p in pairs.values()),
                median_change=median(changes), range_change=[min(changes), max(changes)])


def panel_analysis(hgnc, matrix, columns, totals, people):
    pinned = json.loads(hgnc)
    panel = {name: pinned[name] for name in PANEL}
    require(len(set(panel.values())) == len(PANEL) and all(g in matrix for g in panel.values()),
            "Twelve distinct pinned panel genes must match twelve observed count rows")
    indices = {hci: i for i, hci in enumerate(columns)}
    pairs = paired_changes(panel.values(), matrix, indices, totals, people)
    primary = {p: pair for p, pair in pairs.items() if p not in EXCLUDED}
    require(len(primary) == 6, "Expected six QC-retained older pairs")
    omissions = {}
    for omitted in PANEL:
        ids = [gene for name, gene in panel.items() if name != omitted]
        changed = paired_changes(ids, matrix, indices, totals, {p: people[p] for p in primary})
        same = [p for p in primary if changed[p]["direction"] == primary[p]["direction"]]
        omissions[omitted] = dict(retain_direction=len(same), retained_subjects=same, pairs=changed)
    summary = summarize(primary)
    return dict(panel_ids=panel, source_counts={name: dict(zip(columns, matrix[gene], strict=True))
                                               for name, gene in panel.items()},
                zero_libraries_by_gene={name: matrix[gene].count(0) for name, gene in panel.items()},
                older_pairs=pairs, primary_subjects=sorted(primary), primary=summary,
                full_eight=summarize(pairs), excluded_subjects=sorted(EXCLUDED),
                omit_one_gene=omissions,
                median_interval={"limits": summary["range_change"], "coverage": 1-2/2**len(primary),
                                 "assumptions": "Independent, continuous, identically distributed donor changes. "
                                                "QC and cohort selection limit transport."})


def bound(flo, fhi, rlo, rhi):
    # The full eight-person roster is the assignment universe, including for the six-person endpoint.
    return [max(0, flo + rlo - ROSTER), min(fhi, rhi)]


def joint_result(rna, reading):
    flo, fhi = (reading[f"fusion_positive_{k}"] for k in ("min", "max"))
    def joint_counts(summary, unknown):
        return {s: bound(flo, fhi, n, n + unknown) for s, n in summary["counts"].items()}
    primary = joint_counts(rna["primary"], 0)
    lo, hi = primary["increase"]
    r = rna["primary"]["above_log2_1_25"]
    return {
        "assignment_roster": ROSTER, "primary_n": 6, "primary": primary,
        "decision": ("necessary_overlap_supported" if lo > 0 else "zero_overlap_required" if hi == 0
                     else "necessary_overlap_fails_actual_overlap_inconclusive"),
        "full_eight_measured": joint_counts(rna["full_eight"], 0),
        "full_eight_flagged_rna_unknown": joint_counts(rna["primary"], len(EXCLUDED)),
        "strict_threshold_sensitivity": {"n": 6, "fusion_cutoff_percentage_points": 5,
            "rna_cutoff_log2_units": math.log2(1.25), "retained_rna_above": r,
            "joint": bound(reading["fusion_gt5_min"], reading["fusion_gt5_max"], r, r)},
        "meaning": "Sharp identification ranges for anonymous fusion increases with each RNA category. "
                   "The unknown-sign margins apply separately to each RNA category.",
    }


def main():
    root, out = absolute_env("MET189_ROOT"), output_path()
    record = dict(experiment_id=EXP, hypothesis="H189A", status="running", registration=PIN,
                  registration_sha256=DOCS, inputs={}, errors={}, unit="participant",
                  environment=dict(provider="local", cpu_requested=1, gpu="unused", cuda="unused",
                                   runs=1, seeds=[], python=sys.version, platform=platform.platform(),
                                   packages="Python standard library only", command=shlex.join(sys.orig_argv),
                                   root=str(root), output=str(out), script_sha256=sha(Path(__file__).read_bytes())))
    def section(label, operation):
        try:
            return operation()
        except Exception as exc:
            record["errors"][label] = f"{type(exc).__name__}: {exc}"
            return None

    try:
        files = read_inputs(root, record)
        if files[IMAGE] is not None:
            fusion = section("fusion", lambda: fusion_reading(root, files[IMAGE]))
            if fusion is not None:
                record["fusion"] = fusion
        key = section("sample_key", lambda: sample_key(files[SOFT])) if files[SOFT] is not None else None
        if key is not None:
            libraries, people, young = key
            record["sample_key"] = dict(libraries=libraries, older_pairs=people, young_singletons=young)
            matrix_data = (section("count_matrix", lambda: count_matrix(files[MATRIX], libraries))
                           if files[MATRIX] is not None else None)
            if matrix_data is not None:
                matrix, columns, totals, zeros = matrix_data
                record["matrix"] = dict(shape=[len(matrix), len(columns)], columns=columns,
                                        library_totals=dict(zip(columns, totals, strict=True)),
                                        zero_counts_by_library=dict(zip(columns, zeros, strict=True)),
                                        total_zero_entries=sum(zeros))
                if files[HGNC] is not None:
                    rna = section("primary_rna", lambda: panel_analysis(files[HGNC], matrix, columns, totals, people))
                    if rna is not None:
                        record["rna"] = rna
                        if "fusion" in record:
                            record["joint"] = joint_result(rna, record["fusion"]["reading"])
                if files[GTF] is not None and files[HALLMARK] is not None:
                    mapping = section("hallmark_mapping", lambda: hallmark_map(files[GTF], files[HALLMARK], matrix))
                    if mapping is not None:
                        record["hallmark"] = mapping
                        if mapping["eligible"]:
                            indices = {h: i for i, h in enumerate(columns)}
                            pairs = section("hallmark_pairs", lambda: paired_changes(
                                mapping["matched"].values(), matrix, indices, totals, people))
                            if pairs is not None:
                                kept = {p: pair for p, pair in pairs.items() if p not in EXCLUDED}
                                mapping.update(status="completed", older_pairs=pairs, primary=summarize(kept))
                            else:
                                mapping["status"] = "unmeasured"
                        else:
                            mapping.update(status="unmeasured", reason="Fewer than 90% uniquely matched")
        if "joint" not in record:
            record["joint"] = {"status": "unmeasured", "reason": "Required fusion or primary RNA margin unavailable"}
        record["status"] = "incomplete" if record["errors"] else "completed"
    except Exception as exc:
        record["errors"]["experiment"] = f"{type(exc).__name__}: {exc}"
        record["status"] = "incomplete"
    write_result(out, record)
    print(json.dumps({"experiment": EXP, "status": record["status"], "output": str(out), "errors": record["errors"]}))
    return int(record["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
