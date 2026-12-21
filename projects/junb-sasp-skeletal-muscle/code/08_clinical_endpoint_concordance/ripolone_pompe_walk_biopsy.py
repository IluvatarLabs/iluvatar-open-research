"""H200A, Ripolone et al. Table 1 and Tables S1, S3 and S4. Local CPU dispatch."""

import hashlib
import io
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import yaml


EXP = "exp_200_pompe"
BATCH = Path("experiments/batch_200")
NAS = Path("<DATA_ROOT>")
PIN = "0d34f841b78e73b2c777304a76c639f5fab78511"
REGISTRATION = {
    "brief.md": "88defb363d81980cec9d8ef50be222550ed4830f4f104621596225ae726a23d2",
    "design.yaml": "adaf48d809aea6a9e980209b18d7ec4b91db984b74e2736208f88f1af886199f",
}
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MET, FAILED, UNKNOWN = "met", "did not meet", "undetermined"
WALK, VAC, CT, NEC = ("Six-minute walk gain", "Lower total vacuolated-fibre percentage",
                      "Connective-tissue proliferation grade", "Fibre-necrosis grade")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def nas_path(path):
    path = path.resolve()
    require(NAS in path.parents, f"Expected a NAS path under {NAS}, got {path}")
    ancestor = next(p for p in (path, *path.parents) if p.exists())
    mounts = subprocess.check_output(["findmnt", "-rnT", ancestor, "-o", "TARGET,FSTYPE"], text=True)
    require(f"{NAS} cifs" in mounts.splitlines(), f"NAS share is not mounted for {path}")
    return path


def job_output():
    require(os.environ.get("MUSCLE200_OUTPUT"), "Set MUSCLE200_OUTPUT to a fresh NAS job directory")
    out = nas_path(Path(os.environ["MUSCLE200_OUTPUT"]))
    # The local adapter starts this process directly. Its worker record contains
    # the resolved --output-dir and the actual submission arguments.
    parent = Path(f"/proc/{os.getppid()}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
    require(len(parent) >= 3 and parent[-2] == b"_job"
            and re.fullmatch(rb"[0-9a-f]{12}", parent[-1]), "Expected a local dispatch worker")
    index_root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ""))
    if not (index_root.is_absolute() and index_root.is_dir()):
        index_root = Path.cwd()
    job = json.loads((index_root / ".marvin/dispatch-jobs" / (parent[-1].decode() + ".json")).read_bytes())
    require(job["pid"] == os.getppid() and job["state"] == "running", "Dispatch worker mismatch")
    require(any(a.split("=")[0] == "--output-dir" for a in job["argv"])
            and Path(job["output_dir"]) == out, "MUSCLE200_OUTPUT must match explicit --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), f"Job directory is already in use: {out}")
    return job, out / "results.json"


def pinned(path, expected, evidence):
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    evidence[path.name] = dict(path=str(path), sha256=actual, expected_sha256=expected)
    require(actual == expected, f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return data


def table_one(pdf, source):
    # Parse only the Table 1 page. A molecular entry wraps across P17/P18,
    # so collect each numbered patient's lines before reading the numeric tail.
    pages = subprocess.check_output(["pdftotext", "-layout", "-", "-"], input=pdf).decode().split("\f")
    matches = [p for p in pages if p.lstrip().startswith("Table 1. Summary of demographic, molecular")]
    require(len(matches) == 1, "Could not identify the unique demographic Table 1")
    table = matches[0].split("\nMean ", 1)[0]
    parts = re.split(r"(?m)^(\d+)[ \t]+[MF][ \t]+", table)
    require(all(k in parts[0] for k in ("Age at ERT", "(years)", "Months", "before", "after",
                                        "ERT start", "Timing of the first")), "Table 1 timing header changed")
    expected = {row[0]: row for row in source["table1"]}
    roster = set(range(1, source["denominator"] + 1))
    require(set(expected) == roster and len(source["table1"]) == len(roster), "Invalid registered roster")
    people = {}
    for key, lines in zip(parts[1::2], parts[2::2]):
        i = int(key)
        tail = re.findall(r"\b(\d+)[ \t]+\d+[ \t]+(Quadriceps|Biceps|Deltoid)"
                          r"[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]+(\d+)[ \t]*$", lines, re.M)
        require(len(tail) == 1 and i in roster and i not in people, f"Table 1 ambiguous row P{i}")
        age, muscle, age1, before, age2, after = tail[0]
        require([i, int(age), muscle, int(before), int(after)] == expected[i],
                f"Table 1 disagrees with registration for P{i}")
        people[i] = dict(patient=i, age_at_ert_start_years=int(age), muscle=muscle,
                         age_at_first_biopsy_years=int(age1), months_before_ert_start=int(before),
                         age_at_second_biopsy_years=int(age2), months_after_ert_start=int(after),
                         months_between_biopsies=int(before) + int(after))
    require(set(people) == roster, "Table 1 roster mismatch")
    return people


def word_text(node):
    paragraphs = [node] if node.tag == W + "p" else node.findall(W + "p")
    return " ".join(" ".join("".join(t.text or "" for t in p.iter(W + "t"))
                             for p in paragraphs).split())


def supplement_tables(doc):
    with ZipFile(io.BytesIO(doc)) as z:
        body = ET.fromstring(z.read("word/document.xml")).find(W + "body")
    tables, notes = {}, {}
    section = None
    for node in body:
        if node.tag == W + "p":
            line = word_text(node)
            caption = re.match(r"Supplementary - Table (S[1-4])\.", line)
            if caption:
                section = caption[1]
                require(section not in notes, f"Duplicate caption {section}")
                notes[section] = []
            elif section and line:
                notes[section].append(line)
        elif node.tag == W + "tbl":
            require(section and section not in tables, "Unidentified or duplicate supplementary table")
            tables[section] = [[word_text(c) for c in row.findall(W + "tc")]
                               for row in node.findall(W + "tr")]
    require(set(tables) == {"S1", "S2", "S3", "S4"}, "Supplement table roster mismatch")
    s1 = " ".join(notes["S1"])
    for label in ("T1: at the time of the first biopsy (before ERT)",
                  "T2: at the time of the second biopsy (after ERT)",
                  "6min walk test (meters)", "NA: not available"):
        require(label in s1, f"S1 lacks visit, unit or missing-value definition: {label}")
    s3 = " ".join(notes["S3"])
    require("m= months" in s3 and "none (absent), minimal, mild, moderate or marked" in s3,
            "S3 time unit or ordered grading scale mismatch")
    return tables


def identity(label, people, seen, table):
    number, muscle = label.split("/")
    i = int(number)
    require(i in people and i not in seen and muscle.strip() == people[i]["muscle"],
            f"{table}: unknown or repeated patient or mismatched muscle: {label}")
    seen.add(i)
    return i


def value(cell, unit, label):
    require(re.fullmatch(r"\d+(?:\.\d+)?", cell), f"{label}: expected {unit}, got {cell!r}")
    number = Decimal(cell)
    require(unit != "%" or number <= 100, f"{label}: percentage above 100")
    return number


def join_tables(people, tables, source, grades):
    s1 = tables["S1"]
    require(s1[0] == ["Patient", "Use of ventilatory support (hours/day)", "sitting FVC (%)",
                       "Use of walking device", "6MWT", "BMI"] and s1[1] == [""] + ["T1", "T2"] * 5,
            "S1 clinical columns or visit order changed")
    seen = set()
    for row in s1[2:]:
        if row[0] in {"Mean", "Mean (SD)"}:
            continue
        i = int(row[0])
        require(len(row) == 11 and i in people and i not in seen, f"S1 invalid row P{i}")
        seen.add(i)
        walk = [None if s == "NA" else value(s, "m", f"S1 P{i}") for s in row[7:9]]
        require(all((v is None) == (i in source["missing_walk_ids"]) for v in walk),
                f"S1 P{i}: missingness differs from the registration")
        people[i].update(walk_m=walk, walking_device=row[5:7], ventilation_hours_per_day_as_printed=row[1:3])
    require(seen == people.keys(), "S1 roster mismatch")

    s3 = tables["S3"]
    header = s3[0]
    require(header[:2] == ["Patient/Muscle", "Pre- and post-ERT biopsies"]
            and len(s3) == 1 + 2 * len(people), "S3 biopsy identity, visit header or count changed")
    ct, nec = header.index("Connective tissue proliferation"), header.index("Fiber necrosis")
    seen = set()
    for first, second in zip(s3[1::2], s3[2::2]):
        i = identity(first[0], people, seen, "S3")
        month = re.fullmatch(r"(\d+) m(?: after ERT)?", second[1])
        require(len(first) == len(second) == len(header) and second[0] == ""
                and first[1].lower() == "baseline" and month
                and int(month[1]) == people[i]["months_after_ert_start"], f"S3 P{i}: biopsy visit mismatch")
        for column, key in ((ct, "connective_tissue_proliferation"), (nec, "fibre_necrosis")):
            pair = [first[column], second[column]]
            require(all(g in grades for g in pair), f"S3 P{i}: unknown grade for {key}: {pair}")
            people[i][key] = pair
    require(seen == people.keys(), "S3 roster mismatch")

    s4 = tables["S4"]
    fields = ["Vacuolated fibers (%)", "Type1 vacuolated fibers (%)", "Type2 vacuolated fibers (%)"]
    require(s4[0] == ["Patient/Muscle", "Pre-ERT biopsy", "Post-ERT biopsy"]
            and s4[1] == [""] + fields * 2, "S4 total percentage or biopsy header mismatch")
    seen = set()
    for row in s4[2:]:
        i = identity(row[0], people, seen, "S4")
        require(len(row) == 7, f"S4 P{i}: unexpected cell count")
        people[i]["total_vacuolated_fibres_percent"] = [value(row[k], "%", f"S4 P{i}") for k in (1, 4)]
    require(seen == people.keys(), "S4 roster mismatch")


def span(values):
    return [min(values), max(values)]


def characterize(people, grades):
    rows = list(people.values())
    result = dict(patient_ids=sorted(people), persons=len(rows),
                  biopsy_muscle_counts=dict(Counter(p["muscle"] for p in rows)))
    for key in ("age_at_ert_start_years", "months_before_ert_start", "months_after_ert_start",
                "months_between_biopsies"):
        result[key + "_range"] = span([p[key] for p in rows])
    for key in ("walk_m", "total_vacuolated_fibres_percent", "connective_tissue_proliferation", "fibre_necrosis"):
        result[key] = {}
        for visit, name in enumerate(("first_biopsy", "second_biopsy")):
            values = [p[key][visit] for p in rows if p[key][visit] is not None]
            missing = [p["patient"] for p in rows if p[key][visit] is None]
            entry = dict(observed_persons=len(values), missing_patient_ids=missing)
            if key in ("connective_tissue_proliferation", "fibre_necrosis"):
                entry["grade_counts"] = {g: values.count(g) for g in grades}
                if visit == 0:
                    entry["at_baseline_floor_none"] = values.count(grades[0])
            else:
                entry["observed_range"] = span(values)
            result[key][name] = entry
    return result


def classification(flags):
    if False in flags:
        return FAILED
    return UNKNOWN if None in flags else MET


def counts(statuses):
    groups = {k: sorted(i for i, s in statuses.items() if s == k) for k in (MET, FAILED, UNKNOWN)}
    n = len(statuses)
    lower, upper = len(groups[MET]), n - len(groups[FAILED])
    return dict(denominator_persons=n, confirmed_count=lower, possible_count_including_confirmed=upper,
                sharp_fraction_interval=[lower / n, upper / n], patient_ids_by_classification=groups)


def measure(people, config):
    grades = config["grades"]
    metrics = {"source_characterization": characterize(people, grades)}
    for p in people.values():
        w1, w2 = p["walk_m"]
        v1, v2 = p["total_vacuolated_fibres_percent"]
        p.update(walk_change_m=None if w1 is None or w2 is None else w2 - w1,
                 vacuolated_fibre_change_percentage_points=v2 - v1)
        for key in ("connective_tissue_proliferation", "fibre_necrosis"):
            first, second = p[key]
            p[key + "_change_categories"] = grades.index(second) - grades.index(first)

    def components(p, *, walk_min=config["primary_walk_gain_m"], strictly_positive_walk=False,
                   vac_drop=None, max_rise=config["primary_max_grade_rise"]):
        walk = p["walk_change_m"]
        vac = p["vacuolated_fibre_change_percentage_points"]
        return {WALK: None if walk is None else (walk > 0 if strictly_positive_walk else walk >= walk_min),
                VAC: vac < 0 if vac_drop is None else -vac >= vac_drop,
                CT: p["connective_tissue_proliferation_change_categories"] <= max_rise,
                NEC: p["fibre_necrosis_change_categories"] <= max_rise}

    for p in people.values():
        flags = components(p)
        p["primary_criteria_met"] = flags
        p["primary_joint_classification"] = classification(flags.values())
    primary = {i: p["primary_joint_classification"] for i, p in people.items()}
    joint = counts(primary)
    minimum = config["minimum_joint_count"]
    decision = "unresolved"
    if joint["confirmed_count"] >= minimum:
        decision = "supported"
    elif joint["possible_count_including_confirmed"] < minimum:
        decision = "refuted"
    metrics["primary_joint"] = dict(**joint, fixed_roster_majority_decision=decision)
    metrics["component_marginals"] = {}
    for key in (WALK, VAC, CT, NEC):
        vals = [p["primary_criteria_met"][key] for p in people.values()]
        metrics["component_marginals"][key] = dict(met=vals.count(True), failed=vals.count(False),
                                                  unknown=vals.count(None), observed=len(vals) - vals.count(None),
                                                  roster=len(vals))
    metrics["all_four_components_observed_ids"] = [
        i for i, p in people.items() if None not in p["primary_criteria_met"].values()]
    metrics["complete_pair_change_summaries"] = {}
    for key in ("walk_change_m", "vacuolated_fibre_change_percentage_points"):
        observed = {i: p[key] for i, p in people.items() if p[key] is not None}
        metrics["complete_pair_change_summaries"][key] = dict(
            paired_persons=len(observed), patient_ids=sorted(observed),
            median=median(observed.values()), observed_range=span(observed.values()))

    alternatives = {"Walking distance strictly increased": dict(strictly_positive_walk=True)}
    for threshold in config["sensitivity_walk_gain_m"]:
        alternatives[f"Walk gain of at least {threshold} m"] = dict(walk_min=Decimal(str(threshold)))
    drop = config["sensitivity_minimum_vacuolation_decrease_pp"]
    alternatives[f"Total vacuolated-fibre percentage fell by at least {drop} percentage point"] = dict(
        vac_drop=Decimal(str(drop)))
    rise = config["sensitivity_max_grade_rise_each"]
    alternatives[f"Each adverse grade may rise by up to {rise} category"] = dict(max_rise=rise)
    sensitivities = metrics["descriptive_joint_sensitivities"] = {}
    for label, changes in alternatives.items():
        statuses, switches = {}, []
        for i, p in people.items():
            flags = components(p, **changes)
            statuses[i] = classification(flags.values())
            if statuses[i] != primary[i]:
                switches.append(dict(patient=i, primary=primary[i], sensitivity=statuses[i],
                                     changed_criteria=[k for k in flags if flags[k] != p["primary_criteria_met"][k]]))
        sensitivities[label] = dict(**counts(statuses), changed_classifications=switches)
    muscle = config["anatomical_sensitivity"]
    sensitivities[f"{muscle} biopsies only, primary criteria"] = counts(
        {i: primary[i] for i, p in people.items() if p["muscle"] == muscle})
    metrics["participants"] = [people[i] for i in sorted(people)]
    metrics["older_initiators_individual_courses"] = [
        p for p in metrics["participants"] if p["age_at_ert_start_years"] >= config["age_description_min_years"]]
    return metrics


def main():
    job, output = job_output()
    root = Path(os.environ.get("MUSCLE200_ROOT") or Path(__file__).resolve().parents[2]).resolve()
    batch = root / BATCH
    files = {}
    record = dict(hypothesis="H200A", registration_commit=PIN, source_files=files, artifact_path=str(output))
    try:
        registration = {name: pinned(batch / name, digest, files) for name, digest in REGISTRATION.items()}
        design = yaml.safe_load(registration["design.yaml"])
        source, config = design["source"], design["analysis"]
        docs = {k: pinned(nas_path(batch / source[k]), source[k + "_sha256"], files)
                for k in ("manuscript", "supplement")}
        record["environment"] = dict(
            provider="local", compute="CPU", gpu="unused", cuda="unused", platform=platform.platform(),
            python=sys.version, pyyaml=yaml.__version__,
            pdftotext=subprocess.check_output(["pdftotext", "-v"], stderr=subprocess.STDOUT, text=True).splitlines()[0],
            command=shlex.join(sys.orig_argv), dispatch_command=shlex.join(["python3", "tools/dispatch.py", *job["argv"]]),
            dispatch_job_id=job["id"], root=str(root), output_directory=str(output.parent),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), runs=config["runs"], seeds=config["seeds"])
        people = table_one(docs["manuscript"], source)
        join_tables(people, supplement_tables(docs["supplement"]), source, config["grades"])
        record.update(
            status="completed", prediction=design["hypotheses"][0]["prediction"], registered_parameters=config,
            threshold_sources={
                "30 m": "Pompe series, doi:10.3389/fgene.2024.1309146",
                "23.7 and 57.2 m": "PROPEL overall estimates, doi:10.1186/s13023-024-03156-3",
                "Other criteria and sensitivities": "Registered brief.md and design.yaml. Ordered grades from Table S3."},
            visit_key="Pairs are ordered first biopsy before ERT, then contralateral second biopsy after ERT. Changes are second minus first.",
            classification_key="A known failed component rules out the joint criterion. Missing measurements leave it undetermined only if every observed component passes.",
            **measure(people, config))
        record["limitations"] = [
            "Outcome-informed secondary analysis of a partly retrospective repeat-biopsy cohort. Outcomes were visible during selection.",
            "Enrolment, repeat-biopsy selection and centre sampling do not define a probability sample. Only sharp fixed-roster bounds are reported. A population 95% interval is unidentified.",
            "No untreated comparison. Follow-up windows and muscles vary. Walking measures the whole person, while each biopsy samples one muscle on opposite sides at the two visits.",
            "P7 is recorded as 40 at ERT initiation and 41 at the baseline biopsy labelled 14 months before ERT. The table-specific visit labels determine ordering.",
            "Methods describe first biopsies six months to three years before ERT. Table 1 includes shorter intervals. The person-level offsets are retained.",
            "Histological repeatability is unknown. Strict declines describe printed percentages. The one-percentage-point and one-category sensitivities have no validated measurement-error interpretation.",
            "Grade 'none' is the floor. An unchanged grade passes the no-worsening rule. Walking thresholds do not establish individual clinical benefit.",
            "The authors reported 15/18 improved in walking and 15/18 by severity-weighted vacuolation (VWD), implying at least 12 overlapping under their definitions. H200A uses a different composite and the unweighted total vacuolated-fibre percentage.",
            "The two older initiators are individual descriptions. The design provides no age-group inference, causal effect, or evidence of repair from these endpoints alone."]
    except Exception as exc:
        record.update(status="failed", decision="uninterpretable", error=f"{type(exc).__name__}: {exc}")
        print(record["error"], file=sys.stderr)

    # Keep decimal precision through all threshold comparisons and medians.
    # Conversion is only for JSON numbers, after all scientific decisions.
    payload = json.dumps({EXP: record}, indent=2, allow_nan=False, default=float) + "\n"
    with output.open("x", encoding="utf-8") as f:
        f.write(payload)
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
