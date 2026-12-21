"""GSE18664 finite array census. All scientific choices are frozen.
"""
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shlex
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

# Native local dispatch launches one worker. Limit numerical-library threads too.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

BATCH = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")
EXP = "exp_136_muscle_arrays"
PIN = "f3fa8c183bb8cc303e946b048d8c5124fb8b76fa"
DIGESTS = {
    "design.yaml": "192f79a793c95ae24fd9b41adb01eac8b08bf5c15e13b227c3f08e1ec1b86be7",
    "brief.md": "7d2900b46fd4096383bfc46190a5f59b1a3e79e203db65b4157342efe6372fb4",
    "inputs.sha256": "d75caf1871a10fbc880bdbb160020523127fc3d45f82e11cbbe08c38e07da767",
    "search.md": "1afc3315bba72ea1f451c8c08bca1a7a060e3d5fecb825ba9adb8ecbe3a959a7",
}
# design.yaml: registered order, denominators, treatment assignment and detection.
PANEL = "CCL2 CXCL1 CXCL2 CXCL3 CXCL6 IL6 CXCL8 SERPINE1 MMP1 MMP3 PLAU PLAUR".split()
TARGET = "JUNB"
ARMS = {"scramble": ["GSM463622", "GSM463623", "GSM463626", "GSM463627"],
        "rnai": ["GSM463628", "GSM463629", "GSM463630", "GSM463631"]}
ARRAYS = ARMS["scramble"] + ARMS["rnai"]
MIN_DETECTED = 6


def require(condition, why):
    if not condition:
        raise ValueError(why)


def production_path():
    """Validate the visible device, share and native destination before any write."""
    dev = NAS.stat().st_dev
    visible = f"{os.major(dev)}:{os.minor(dev)}"
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        mount, filesystem = line.split(" - ")
        fields = mount.split()
        if (fields[2] == visible and fields[4] == str(NAS)
                and filesystem.split()[:2] == ["cifs", "<DATA_ROOT>"]):
            break
    else:
        raise ValueError(f"{NAS} is not the configured CIFS share")
    storage = (BATCH / "storage").resolve(strict=True)
    require(storage == (BATCH.parents[1] / "data/runs/iteration_136").resolve(strict=True)
            and storage.is_relative_to(NAS) and storage.stat().st_dev == dev, "wrong batch storage")
    root = storage / "production"
    out = root / "experiments/batch_136/results.json"
    require(os.environ.get("CLAUDE_PROJECT_DIR") == str(root), f"expected CLAUDE_PROJECT_DIR={root}")
    require(out.parent.resolve(strict=True) == out.parent and out.parent.stat().st_dev == dev
            and not any(out.parent.iterdir()), f"expected empty native NAS output directory {out.parent}")
    return out


def save(out, record):
    # Serialize before replacing the last checkpoint, including on partial failure.
    encoded = json.dumps({EXP: record}, allow_nan=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile("w", dir=out.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(encoded)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def frozen_inputs(storage, result, attempt):
    files = {}
    for name, digest in DIGESTS.items():
        data = (BATCH / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f"registration mismatch: {name}")
        files[name] = data
    manifest = dict(line.split()[::-1] for line in files["inputs.sha256"].decode().splitlines())
    require(len(manifest) == 39, "expected 39 registered sources")
    src = storage / "sources"
    require(src.resolve(strict=True) == src and src.stat().st_dev == NAS.stat().st_dev, "wrong source directory")
    inputs = result["inputs"] = {}
    blobs = {}
    for name, digest in manifest.items():
        entry = inputs[name] = {"expected_sha256": digest}

        def read():
            path = src / name
            require(path.resolve(strict=True) == path and path.stat().st_dev == NAS.stat().st_dev,
                    f"wrong source path: {path}")
            data = path.read_bytes()
            entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            require(entry["sha256"] == digest, f"SHA-256 mismatch: {name}")
            return data

        blob = attempt(name, read)
        entry["status"] = "unavailable" if blob is None else "verified"
        if blob is not None:
            blobs[name] = blob
    return blobs


def compressed(data):
    return gzip.open(io.BytesIO(data), "rt", encoding="utf-8", newline=None)


def geo_table(data, section, id_name, fields):
    """Extract the declared SOFT table, retaining exact spot spelling and numeric IDs."""
    with compressed(data) as stream:
        for line in stream:
            if line.rstrip() == f"!{section}_table_begin":
                break
        else:
            raise ValueError(f"missing {section} table start")
        header = next(stream).rstrip("\n").replace('"', '').split("\t")
        require(all(header.count(f) == 1 for f in [id_name, *fields]), f"bad {section} header: {header}")
        if id_name == "ID_REF":
            require(set(header) == {id_name, *ARRAYS}, f"unexpected matrix accessions: {header}")
        indices = [header.index(f) for f in [id_name, *fields]]
        rows = []
        for line in stream:
            if line.rstrip() == f"!{section}_table_end":
                break
            row = line.rstrip("\n").split("\t")
            require(len(row) == len(header), f"bad {section} row width for {row[0]}")
            rows.append([row[i] for i in indices])
        else:
            raise ValueError(f"missing {section} table end")
    frame = pd.DataFrame(rows, columns=[id_name, *fields])
    require(not frame.empty and frame[id_name].str.fullmatch(r"[0-9]+").all(), f"bad {id_name}")
    frame.index = frame.pop(id_name).astype("int64")
    return frame


def sample_metadata(data):
    records = {}
    with compressed(data) as f:
        accession = None
        for line in f:
            key, sep, value = line.rstrip("\n").partition(" = ")
            if key == "^SAMPLE":
                require(value not in records, f"duplicate accession {value}")
                accession = value
                records[value] = {}
            elif accession is not None and sep and key.startswith("!Sample_"):
                field = key.removeprefix("!Sample_")
                if field == "characteristics_ch1":
                    field, sep, value = value.partition(": ")
                    require(sep, f"malformed characteristic for {accession}")
                elif field not in {"geo_accession", "title", "platform_id", "supplementary_file"}:
                    continue
                require(field not in records[accession], f"duplicate {accession} {field}")
                records[accession][field] = value
    require(set(records) == set(ARRAYS), f"unexpected SOFT accessions: {list(records)}")
    return records


def validate_arm(gsm, row):
    require(row["geo_accession"] == gsm and row["platform_id"] == "GPL4134"
            and Path(row["supplementary_file"]).name == f"{gsm}.txt.gz", f"identity mismatch for {gsm}")
    protocol = row["transfection protocol"].lower()
    labels = [arm for arm, marker in (("rnai", "junb rnai"), ("scramble", "scramble")) if marker in protocol]
    require(len(labels) == 1 and gsm in ARMS[labels[0]] and "12 days" in protocol,
            f"unverified arm or time for {gsm}: {protocol}")
    return labels[0]


def raw_header(data):
    with compressed(data) as f:
        header = next(line for line in f if line.startswith("FEPARAMS\t")).rstrip("\n").split("\t")
        row = next(f).rstrip("\n").split("\t")
    require(row[0] == "DATA" and len(header) == len(row), "malformed FEPARAMS record")
    fe = dict(zip(header, row))
    barcode = fe["FeatureExtractor_Barcode"]
    match = re.fullmatch(r"(\d+)_(\d+)_(\d+)", barcode)
    require(match and fe["Scan_Date"].strip(), f"unusable barcode or scan time: {barcode!r}")
    slide, grid_row, grid_col = match.groups()
    return {"barcode": barcode, "slide": slide, "position": [int(grid_row), int(grid_col)],
            "scan_time_deposited": fe["Scan_Date"]}


def raw_features(data):
    with compressed(data) as f:
        header = next(line for line in f if line.startswith("FEATURES\t")).rstrip("\n").split("\t")
        fields = ["FeatureNum", "ProbeName", "gIsPosAndSignif"]
        require(all(header.count(key) == 1 for key in fields), f"bad FEATURES header: {header}")
        i, j, k = (header.index(key) for key in fields)
        records = []
        for line in f:
            cells = line.rstrip("\n").split("\t")
            require(cells[0] == "DATA" and len(cells) == len(header), "malformed FEATURES row")
            records.append((int(cells[i]), cells[j], cells[k]))
    require(records, "empty FEATURES table")
    return pd.DataFrame(records, columns=["id", "probe", "flag"]).set_index("id")


def unique_rows(frame, qc):
    duplicate = frame.index.duplicated(keep=False)
    qc.update(rows=len(frame), duplicate_ids=sorted(set(frame.index[duplicate].tolist())))
    return frame.loc[~duplicate]


def slide_design(samples):
    rows = []
    for gsm in ARRAYS:
        raw = samples[gsm]["scanner"]
        rows.append((samples[gsm]["arm"], raw["slide"], raw["barcode"]))
    design = pd.DataFrame(rows, columns=["arm", "slide", "barcode"], index=ARRAYS)
    require(design.barcode.is_unique, "multiple accessions assigned the same slide position")
    table = pd.crosstab(design.arm, design.slide).reindex(index=ARMS, fill_value=0)
    indicators = pd.get_dummies(design.slide, drop_first=True, dtype=float)
    x = np.column_stack((np.ones(len(design)), indicators))
    r0 = int(np.linalg.matrix_rank(x))
    r1 = int(np.linalg.matrix_rank(np.column_stack((x, design.arm.eq("rnai")))))
    return {"arm_by_slide": table.to_dict(orient="index"), "reference_slide": sorted(design.slide)[0],
            "rank_without_arm": r0, "rank_with_arm": r1, "increment": r1-r0,
            "arm_identifiable_after_slide": bool(r1 > r0)}


def mgi_map(data):
    cols = ["DB Class Key", "NCBI Taxon ID", "Symbol", "EntrezGene ID"]
    df = pd.read_csv(io.BytesIO(data), sep="\t", dtype=str, keep_default_na=False,
                     usecols=cols)[cols]
    classes = defaultdict(lambda: defaultdict(set))
    membership = defaultdict(set)
    symbol_classes = defaultdict(set)
    for key, taxon, symbol, gene in df.itertuples(index=False, name=None):
        if taxon in ("9606", "10090"):
            classes[key][taxon].add((gene, symbol))
            membership[taxon, gene].add(key)
            if taxon == "9606":
                symbol_classes[symbol].add(key)
    answer = {}
    for symbol in [*PANEL, TARGET]:
        direct = symbol_classes[symbol]
        # Look up each gene in the full report. A singleton class on one line can
        # hide additional classes for the same human or mouse Entrez identifier.
        related = set(direct)
        for key in direct:
            for taxon, entries in classes[key].items():
                for gene, _ in entries:
                    if gene:
                        related.update(membership[taxon, gene])
        alternatives = {key: {taxon: sorted(rows) for taxon, rows in classes[key].items()}
                        for key in sorted(related)}
        mapping = answer[symbol] = {"direct_classes": sorted(direct), "class_alternatives": alternatives}
        if not direct:
            mapping["exclusion"] = "human symbol absent from MGI report"
        elif len(related) != 1:
            mapping["exclusion"] = "ambiguous class assignment"
        else:
            cl = classes[next(iter(direct))]
            human, mouse = ({gene for gene, _ in cl[t]} for t in ("9606", "10090"))
            if len(human) == len(mouse) == 1 and all(g.isdecimal() for g in human | mouse):
                mapping["mouse_entrez"] = next(iter(mouse))
            else:
                mapping["exclusion"] = "class lacks a single identified gene in each species"
    return answer


def ensembl_map(blobs, symbol, manifest):
    require(json.loads(blobs["ensembl-release.json"]) == {"releases": [116]}, "wrong Ensembl release")
    sources = json.loads(blobs[f"ensembl-{symbol}.json"])["data"]
    if len(sources) != 1:
        return {"exclusion": "absent or ambiguous human source", "sources": sources}
    source, = sources
    hits = [h for h in source["homologies"] if h["species"] == "mus_musculus"]
    mapping = {"human_id": source["id"], "mouse_relationships": hits}
    # A one-to-many relationship never becomes one-to-one through xref filtering.
    if len(hits) != 1 or hits[0]["type"] != "ortholog_one2one":
        return dict(mapping, exclusion="no unique one-to-one mouse ortholog")
    name = f"xref-{hits[0]['id']}.json"
    if name not in manifest:
        return dict(mapping, xref_file=name, exclusion="no cross-reference in the pinned release inputs")
    refs = json.loads(blobs[name])
    ids = sorted({x["primary_id"] for x in refs if x["dbname"] == "EntrezGene"})
    mapping.update(xref_file=name, entrez_alternatives=ids)
    if len(ids) != 1 or not ids[0].isdecimal():
        return dict(mapping, exclusion="absent or ambiguous Entrez cross-reference")
    return dict(mapping, mouse_entrez=ids[0])


def contrast(values, omit=()):
    means = {arm: float(values.loc[[s for s in group if s not in omit]].mean())
             for arm, group in ARMS.items()}
    delta = means["rnai"] - means["scramble"]
    return {"arm_means_log2": means, "rnai_minus_scramble_log2": delta,
            "proportional_change": 2.0 ** delta - 1.0}


def measurement(values, arms_ok, sensitivity=False):
    require(list(values.index) == ARRAYS and np.isfinite(values).all(), "incomplete per-array values")
    record = {"per_array_log2": values.to_dict()}
    if not arms_ok:
        return dict(record, contrast_status="unavailable: arm metadata failed")
    record.update(contrast(values), contrast_status="complete")
    if sensitivity:
        omissions = [{"omitted_scramble": a, "omitted_rnai": b, **contrast(values, (a, b))}
                     for a, b in product(ARMS["scramble"], ARMS["rnai"])]
        deltas = [o["rnai_minus_scramble_log2"] for o in omissions]
        record.update(omissions=omissions, omission_range_log2=[min(deltas), max(deltas)])
    return record


def feature_counts(rows):
    return {"spots": len(rows), "distinct_probes": len({r["gpl_probe"] for r in rows if r["gpl_probe"]})}


def assay_gene(mapping, annotation, gpl, signals, raw, arms_ok, sensitivity):
    if "exclusion" in mapping:
        return {"status": "excluded", "reason": mapping["exclusion"]}
    gene = mapping["mouse_entrez"]
    # Match whole identifiers inside the NCBI field to expose discarded multi-gene spots.
    candidate = annotation[annotation["Gene ID"].str.contains(rf"(?<![0-9]){gene}(?![0-9])")]
    stages = ["annotation_candidate", "singleton_entrez", "noncontrol", "id_and_probe_match",
              "positive_finite_all_arrays", "detected_at_least_six"]
    passed = {stage: [] for stage in stages}
    spots = []
    for fid, anno in candidate.iterrows():
        fid = int(fid)
        aligned = fid in gpl.index
        probe = gpl.at[fid, "SPOT_ID"] if aligned else None
        spot = {"id": fid, "gene_id_field": anno["Gene ID"], "annotation_probe": anno["Platform_SPOTID"],
                "gpl_probe": probe, "gpl_control_type": gpl.at[fid, "CONTROL_TYPE"] if aligned else None}
        spots.append(spot)
        flags, wrong, missing = {}, {}, []
        for gsm in ARRAYS:
            array = raw[gsm]
            if fid not in array.index:
                missing.append(gsm)
                continue
            name, flag = array.loc[fid, ["probe", "flag"]]
            if name != probe:
                wrong[gsm] = name
            flags[gsm] = int(flag) if flag in ("0", "1") else None
        invalid_flags = [gsm for gsm, flag in flags.items() if flag is None]
        available = fid in signals.index
        invalid_signal = []
        if available:
            v = signals.loc[fid]
            invalid_signal = v.index[~(np.isfinite(v) & v.gt(0))].tolist()
        count = sum(f for f in flags.values() if f is not None)
        spot.update(raw_flags=flags, raw_detected_arrays=count, valid_flag_count=len(flags)-len(invalid_flags),
                    annotation_id_unique=bool(anno["unique_id"]), raw_missing_ids=missing,
                    raw_probe_mismatches=wrong, missing_or_nonpositive_signals=invalid_signal,
                    matrix_id_present=available)
        checks = [
            (True, ""),
            (anno["Gene ID"].strip() == gene, "non-singleton NCBI Entrez field"),
            (aligned and spot["gpl_control_type"] == "FALSE", "absent/ambiguous GPL ID or control spot"),
            (anno["unique_id"] and available and bool(probe) and probe == anno["Platform_SPOTID"]
             and not missing and not wrong,
             "missing/ambiguous numeric feature ID or mismatched probe name"),
            (available and not invalid_signal, "missing, nonfinite or nonpositive matrix signal"),
            (not missing and not invalid_flags and count >= MIN_DETECTED, "incomplete or insufficient raw detection"),
        ]
        spot["exclusions"] = [reason for ok, reason in checks if not ok]
        for stage, (ok, _) in zip(stages, checks):
            if not ok:
                break
            passed[stage].append(spot)
    kept = passed[stages[-1]]
    record = {"stages": {k: feature_counts(v) for k, v in passed.items()}, "spots": spots}
    if not kept:
        first_empty = next(stage for stage in stages if not passed[stage])
        return dict(record, status="excluded", reason=f"no spots at stage {first_empty}")
    logged = np.log2(signals.loc[[r["id"] for r in kept]])
    probes = logged.groupby(pd.Index([r["gpl_probe"] for r in kept], name="probe")).median()
    values = probes.median(axis=0)
    return dict(record, status="measured", probe_medians_log2=probes.to_dict(orient="index"),
                **measurement(values, arms_ok, sensitivity))


def summarize_panel(members, arms_ok):
    measured = [s for s in PANEL if members[s]["status"] == "measured"]
    unknown = [s for s in PANEL if members[s]["status"] == "unavailable"]
    n = len(measured)
    record = {"denominator": len(PANEL), "verified_members": measured,
              "exclusions": {s: members[s]["reason"] for s in PANEL if members[s]["status"] == "excluded"},
              "unresolved": unknown, "verified_count": n}
    if unknown:
        return dict(record, coverage=None, score_status="unavailable: incomplete qualification")
    label = "full" if n == len(PANEL) else "partial" if n >= 2 else "singleton" if n else "none"
    record.update(coverage=n, coverage_class=label)
    if n < 2:
        return dict(record, score_status="not defined below two qualifying members")
    matrix = pd.DataFrame({s: members[s]["per_array_log2"] for s in measured}, index=ARRAYS)
    return dict(record, score_name=f"{label} panel ({', '.join(measured)})", score_status="measured",
                **measurement(matrix.mean(axis=1), arms_ok, sensitivity=True))


def matrix_data(blob, qc):
    frame = unique_rows(geo_table(blob, "series_matrix", "ID_REF", ARRAYS), qc)
    # "null" is GEO's missing-value token in this release. Other unparseable
    # strings raise instead of silently turning a malformed measurement into NA.
    frame = frame.replace({"null": None, "": None}).astype(float)
    finite = np.isfinite(frame)
    positive = finite & frame.gt(0)
    qc.update(per_array={s: {"missing": int(frame[s].isna().sum()),
                             "infinite": int(np.isinf(frame[s]).sum()),
                             "nonpositive_finite": int((finite[s] & frame[s].le(0)).sum()),
                             "positive_finite": int(positive[s].sum())} for s in ARRAYS},
              all_eight_finite=int(finite.all(axis=1).sum()),
              all_eight_positive_finite=int(positive.all(axis=1).sum()))
    return frame


def raw_data(blob, qc):
    frame = unique_rows(raw_features(blob), qc)
    valid = frame.flag.isin(["0", "1"])
    detected = frame.flag.eq("1")
    qc.update(flag_field="gIsPosAndSignif", invalid_flags=frame.loc[~valid, "flag"].to_dict(),
              detected_spots=int(detected.sum()), undetected_spots=int(frame.flag.eq("0").sum()),
              distinct_probes=int(frame.probe.nunique()), detected_distinct_probes=int(frame.probe[detected].nunique()))
    return frame


def raw_universe(raw, matrix):
    # Union keeps missing numeric IDs visible. Only fully observed flags enter
    # the published six-of-eight diagnostic, even outside the panel.
    all_flags = pd.DataFrame({s: raw[s].flag for s in ARRAYS})
    complete = all_flags.isin(["0", "1"]).all(axis=1)
    counts = all_flags.eq("1").sum(axis=1)
    passed = complete & counts.ge(MIN_DETECTED)
    qc = {"raw_union_ids": len(counts), "raw_ids_with_eight_valid_flags": int(complete.sum()),
          "raw_ids_with_incomplete_flags": counts.index[~complete].tolist(),
          "raw_detection_histogram_0_to_8": counts[complete].value_counts().reindex(range(9), fill_value=0).to_dict(),
          "raw_six_of_eight_spots": int(passed.sum())}
    if matrix is not None:
        positive = (np.isfinite(matrix) & matrix.gt(0)).all(axis=1)
        joined = passed.reindex(matrix.index, fill_value=False)
        qc.update(matrix_ids_absent_from_raw_union=matrix.index.difference(counts.index).tolist(),
                  raw_ids_absent_from_matrix=counts.index.difference(matrix.index).tolist(),
                  matrix_ids_with_eight_valid_flags=int(complete.reindex(matrix.index, fill_value=False).sum()),
                  matrix_ids_passing_raw_detection=int(joined.sum()),
                  matrix_ids_positive_finite_and_flag_pass=int((positive & joined).sum()))
    return qc


# Source qualification, independent of array processing. A published summary
# is identifiable from the caption/text without a paired RNA-histology key.
FIGURE_1D = {
    "source": "Raffaello et al., doi:10.1083/jcb.201001136, Results and Fig. 1D",
    "archive": "experiments/batch_135/storage/sources/raffaello.xml",
    "archive_sha256_at_source_inspection": "e1a8d981ac7d2892f21fba778c5324a72d089b3f832d392c74f8e23416649a65",
    "provenance": "Previously published group summary transcribed from the archived article",
    "tissue": "adult mouse tibialis anterior", "time_days": 12,
    "outcome": "mean cross-sectional area of expressing muscle fibres",
    "published_change_vs_scramble_percent": -20, "caption_fibres": 500,
    "caption_n": 4, "caption_error_bars": "SEM", "observation": "fibres nested within muscles",
    "individual_mouse_ids": None, "matched_array_to_histology_ids": None,
    "linkage_status": "unverified; group and duration agree, but no individual cross-assay key was established",
}


def main():
    out = production_path()
    storage = out.parents[3]
    command = ("python3 tools/dispatch.py run experiments/batch_136/measure.py --cpu 1 "
               "--output-dir experiments/batch_136/storage/production/experiments/batch_136")
    result = {"id": EXP, "hypothesis": "H136A", "status": "running",
              "started_utc": datetime.now(timezone.utc).isoformat(), "registration": PIN,
              "registered_documents_sha256": DIGESTS, "panel": PANEL, "independent_target": TARGET,
              "parameters": {"source": "registered design.yaml and brief.md at " + PIN, "arms": ARMS,
                             "detection_field": "gIsPosAndSignif", "minimum_detected_arrays": MIN_DETECTED,
                             "aggregation": "log2 positive finite matrix; median spots/probe, median probes/gene, mean genes",
                             "sensitivity": "fixed features and genes; omit one accession per arm; range is descriptive"},
              "scope": {"population": "eight deposited muscle arrays, GSE18664/GPL4134",
                        "unit": "accessioned muscle specimen", "independent_mice_per_arm": None,
                        "mouse_overlap_across_arms": None, "population_intervals_and_p_values": "undefined",
                        "inference": "finite array differences; no animal assignment or cross-assay covariance"},
              "figure_1D": FIGURE_1D, "runs": 1, "seeds": [], "across_seed_sd": None,
              "environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                              "platform": platform.platform(), "provider": "local", "cpu_requested": 1,
                              "gpu": "unused", "cuda": "unused", "seed_policy": "deterministic census",
                              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              "worker_command": shlex.join([sys.executable, *sys.argv]),
                              "registered_dispatch": f"CLAUDE_PROJECT_DIR={shlex.quote(str(out.parents[2]))} {command}",
                              "sources": str(storage / "sources"), "output": str(out)},
              "errors": {}, "mappings": {}}
    errors = result["errors"]

    def attempt(label, fn, *args):
        try:
            return fn(*args)
        except Exception as exc:
            errors[label] = f"{type(exc).__name__}: {exc}"
            print(f"{label}: {errors[label]}", file=sys.stderr, flush=True)
            return None

    save(out, result)
    try:
        blobs = frozen_inputs(storage, result, attempt)
        qc = result["input_universe"] = {"matrix": {}, "gpl": {}, "annotation": {}}
        matrix = attempt("matrix", lambda: matrix_data(blobs["matrix.gz"], qc["matrix"]))
        gpl = attempt("GPL4134", lambda: unique_rows(geo_table(
            blobs["family.gz"], "platform", "ID", ["SPOT_ID", "CONTROL_TYPE"]), qc["gpl"]))
        annotation = attempt("annotation", lambda: geo_table(
            blobs["annot.gz"], "platform", "ID", ["Gene ID", "Platform_SPOTID"]))
        if annotation is not None:
            dup = annotation.index.duplicated(keep=False)
            qc["annotation"].update(rows=len(annotation), duplicate_ids=sorted(set(annotation.index[dup].tolist())))
            annotation["unique_id"] = ~dup
        family = attempt("sample_metadata", lambda: sample_metadata(blobs["family.gz"]))
        samples = result["samples"] = {}
        raw = {}
        for gsm in ARRAYS:
            sc = samples[gsm] = {"accession": gsm, "raw_features": {}}
            if family is not None:
                sc["deposited"] = family[gsm]
                sc["arm"] = attempt(f"{gsm}/arm", validate_arm, gsm, family[gsm])
            name = f"{gsm}.txt.gz"
            sc["scanner"] = attempt(f"{gsm}/FEPARAMS", lambda: raw_header(blobs[name]))
            raw[gsm] = attempt(f"{gsm}/FEATURES", lambda: raw_data(blobs[name], sc["raw_features"]))
            sc["raw_features"]["status"] = "verified" if raw[gsm] is not None else "unavailable"
        arms_ok = all(samples[s].get("arm") for s in ARRAYS)
        scanners_ok = all(samples[s]["scanner"] is not None for s in ARRAYS)
        barcodes = [s["scanner"]["barcode"] for s in samples.values() if s["scanner"] is not None]
        unique_positions = len(barcodes) == len(set(barcodes))
        if not unique_positions:
            errors["physical_identity"] = "repeated physical slide position among the accessioned arrays"
        if arms_ok and scanners_ok:
            result["slide_design"] = attempt("arm_by_slide", slide_design, samples)
        if result.get("slide_design") is None:
            result["slide_design"] = {"status": "unavailable", "reason": "see sample identity and scanner errors"}
        else:
            result["slide_design"]["status"] = "complete"
        raw_ok = all(frame is not None for frame in raw.values())
        if raw_ok:
            qc["raw_detection"] = attempt("raw_detection", raw_universe, raw, matrix)
        else:
            qc["raw_detection"] = {"status": "unavailable", "unusable_arrays": [s for s in ARRAYS if raw[s] is None]}
        save(out, result)

        mgi = attempt("MGI", lambda: mgi_map(blobs["orthology.tsv"]))
        dependencies = [key for key, ok in (("NCBI annotation", annotation is not None),
                        ("GPL features", gpl is not None), ("matrix", matrix is not None),
                        ("eight FEATURES tables", raw_ok), ("distinct physical arrays", unique_positions)) if not ok]
        for route in ("MGI_single_class_one_to_one", "Ensembl_116_one_to_one"):
            section = result["mappings"][route] = {"panel_members": {}, "target": None}
            for symbol in [*PANEL, TARGET]:
                key = f"{route}/{symbol}"
                if route == "MGI_single_class_one_to_one":
                    mapping = mgi[symbol] if mgi is not None else None
                else:
                    mapping = attempt(key + "/orthology", ensembl_map, blobs, symbol, result["inputs"])
                if mapping is None:
                    row = {"status": "unavailable", "reason": errors.get(key + "/orthology", errors.get("MGI"))}
                elif dependencies and "exclusion" not in mapping:
                    row = {"status": "unavailable", "reason": "unavailable inputs: " + ", ".join(dependencies)}
                else:
                    row = attempt(key, assay_gene, mapping, annotation, gpl, matrix, raw, arms_ok, symbol == TARGET)
                    if row is None:
                        row = {"status": "unavailable", "reason": errors[key]}
                row["mapping"] = mapping
                if symbol == TARGET:
                    section["target"] = {"symbol": TARGET, **row}
                else:
                    section["panel_members"][symbol] = row
            section["panel"] = attempt(route + "/panel", summarize_panel, section["panel_members"], arms_ok)
            save(out, result)
        result["status"] = "partial_failure" if errors else "completed"
    except Exception as exc:
        result["status"] = "failed"
        errors["experiment"] = f"{type(exc).__name__}: {exc}"
        print(errors["experiment"], file=sys.stderr, flush=True)
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save(out, result)
    return int(result["status"] != "completed")


if __name__ == "__main__":
    sys.exit(main())
