"""Native one-CPU scorer for the fixed contrasts in batch 159.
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
import sys
import tempfile
import traceback
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"  # design.yaml compute.cpu, before numerical imports

import numpy as np
import yaml
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
NAS = Path("<DATA_ROOT>")
EXP = "exp_159_hsf1"
REGISTERED = {
    "brief.md": "6460e849245bd6dcd71065119829e9e3a3670addc311f5fc73a46c3356616127",
    "design.yaml": "00db29ee4d8e0363cc8fe4329b4c76aa93cbf2d1c3f04a635555a10f4fb1a3bf",
    "inputs.sha256": "d64cc60b4e7900fbe406a87e3fed40ae562c90fec24bf639887e26378782d033",
}
# Each suffix is the literal title annotation in the corresponding pinned SOFT file.
SUFFIX = {"GSE111016": "sss", "GSE111006": "hss", "GSE111010": "jss"}
QC_BOOK = "41467_2019_13694_MOESM3_ESM.xlsx"
GRIP_BOOK = "41467_2019_13694_MOESM4_ESM.xlsx"
PDF = {"grip": "PMC12931205.1.pdf", "stain": "ADVS-13-e10368-s001.pdf"}
GROUPS = ("noncase", "case")
ALPHA, FAMILY = 0.05, 3  # design.yaml family; unchanged for every primary interval
ENDPOINTS = ("grip", "stain", "human")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def destination():
    # Validate the live backing device, including the common autofs + CIFS mount.
    device = NAS.stat().st_dev
    dev = f"{os.major(device)}:{os.minor(device)}"
    mounts = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    require(any(m[2] == dev and m[4] == str(NAS) and m[m.index("-") + 1] in ("cifs", "smb3")
                for m in mounts), f"{NAS} must be mounted via CIFS")
    run = (ROOT / "data/runs/iteration_159").resolve(strict=True)
    require(run.is_relative_to(NAS) and run.stat().st_dev == device
            and (BATCH / "storage").resolve(strict=True) == run, "Wrong batch storage")
    cwd = Path.cwd()
    require(cwd == run / "production" and cwd.stat().st_dev == device,
            f"Run from the native production directory {run / 'production'}")
    out = cwd / "experiments" / BATCH.name
    require(out.resolve() == out, f"Unexpected output redirect: {out}")
    out.mkdir(parents=True, exist_ok=True)
    require(out.stat().st_dev == device, "Output is not on the batch storage device")
    return run / "inputs", out / "results.json"


def save(path, record):
    payload = json.dumps({EXP: record}, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload + "\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def failure(exc):
    return {"status": "failed", "decision": "UNINTERPRETABLE", "p_zero": None,
            "reason": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}


def stage(func, *args):
    try:
        data = func(*args)
        result = {"status": "completed", **data}
        json.dumps(result, allow_nan=False)
        return result
    except Exception as exc:
        return failure(exc)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def checked_inputs(inputs, record):
    specs = {}
    for name, expected in REGISTERED.items():
        raw = (BATCH / name).read_bytes()
        actual = digest(raw)
        record["registration_sha256"][name] = actual
        require(actual == expected, f"Registration {name}: expected {expected}, got {actual}")
        specs[name] = raw
    design = yaml.safe_load(specs["design.yaml"])
    verified = {}
    for line in specs["inputs.sha256"].decode().splitlines():
        expected, registered_name = line.split()
        path = ROOT / registered_name
        name = path.name
        receipt = record["inputs"][name] = {"source": registered_name, "expected_sha256": expected}
        try:
            resolved = path.resolve(strict=True)
            require(resolved == inputs / name and inputs.resolve(strict=True) == inputs
                    and resolved.stat().st_dev == NAS.stat().st_dev, f"Unexpected input location: {resolved}")
            raw = resolved.read_bytes()
            receipt.update(path=str(resolved), bytes=len(raw), sha256=digest(raw))
            require(receipt["sha256"] == expected, f"SHA-256 mismatch for {name}")
            verified[name] = raw
            receipt["status"] = "verified"
        except Exception as exc:
            receipt.update(failure(exc))
    return design, verified


def source(raw, name):
    require(name in raw, f"{name} missing or failed verification (see inputs)")
    return raw[name]


def one(items, label):
    require(len(items) == 1, f"Expected one {label}, got {len(items)}")
    return items[0]


def phenotype(fields, study, suffix):
    gsm = one(fields["^SAMPLE"], "GSM")
    require(re.fullmatch(r"GSM\d+", gsm) and fields["!Sample_geo_accession"] == [gsm]
            and study in fields["!Sample_series_id"], f"Unexpected accession/series for {gsm}")
    title = one(fields["!Sample_title"], "SOFT title")
    match = re.fullmatch(r"(Sample [1-9]\d*) \[" + suffix + r"\]", title)
    require(match, f"{gsm}: unexpected {study} title {title!r}")
    traits = defaultdict(list)
    for entry in fields["!Sample_characteristics_ch1"]:
        key, value = entry.split(": ", 1)
        traits[key.lower()].append(value)
    age = float(one(traits["age (yr)"], "age"))
    sex, tissue = one(traits["sex"], "sex"), one(traits["tissue"], "tissue")
    require(math.isfinite(age) and age > 0 and sex == "male" and tissue == "vastus lateralis muscle"
            and fields["!Sample_organism_ch1"] == ["Homo sapiens"]
            and fields["!Sample_source_name_ch1"] == [tissue], f"{gsm}: invalid age, sex, species or tissue")
    status = one(traits["sarcopenia status"], "sarcopenia status")
    require(status in ("yes", "no"), f"{gsm}: unknown sarcopenia status {status!r}")
    ids = [v.rsplit("/", 1)[-1] for v in fields["!Sample_relation"] if v.startswith("BioSample: ")]
    biosample = one(ids, "BioSample accession")
    require(re.fullmatch(r"SAMN\d+", biosample), f"{gsm}: invalid BioSample {biosample!r}")
    return {"sample": match[1], "title": title, "gsm": gsm, "biosample": biosample, "sex": sex,
            "tissue": tissue, "age": age, "group": "case" if status == "yes" else "noncase"}


def distinct_people(rows):
    for key in ("gsm", "biosample"):
        require(len({r[key] for r in rows}) == len(rows), f"Duplicate {key} across retained samples")


def load_cohort(raw, study, human, qc):
    suffix = SUFFIX[study]
    soft = gzip.decompress(source(raw, f"{study}_family.soft.gz")).decode()
    rows = []
    for block in re.findall(r"(?ms)^\^SAMPLE = .*?(?=^\^|\Z)", soft):
        fields = defaultdict(list)
        for line in block.splitlines():
            if " = " in line:
                k, v = line.split(" = ", 1)
                fields[k].append(v)
        rows.append(phenotype(fields, study, suffix))
    distinct_people(rows)
    matrix = source(raw, f"{study}_lcpmy1_{suffix}_forGEO.csv.gz")
    with gzip.open(io.BytesIO(matrix), "rt", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        cols = header[1:]
        titles = [r["sample"] for r in rows]
        require(header[0] == "" and len(cols) == len(set(cols)) == len(rows)
                and len(set(titles)) == len(rows) and set(cols) == set(titles),
                f"{study}: matrix and exact SOFT titles do not match one to one")
        target = one([r[1:] for r in reader if r and r[0] == human["gene"]], human["gene"])
    require(len(target) == len(cols), f"{study}: incorrect number of target values")
    expected = list(human["primary_noncase_case"][study])
    exclude = None
    if study == "GSE111016":
        expected[1] += 1  # registered full-deposit sensitivity restores the one excluded case
        exclude = one([r for r in rows if r["gsm"] == human["exclude"]], "Singapore QC exclusion")
        require(qc["status"] == "completed", f"Unconfirmed Singapore QC exclusion: {qc.get('reason')}")
        note = one(qc["exclusions"], "QC workbook exclusion")
        require((note["sheet"], note["sample"], exclude["group"]) == (suffix.upper(), exclude["sample"], "case"),
                "Singapore SOFT participant differs from QC workbook exclusion")
    counts = [sum(r["group"] == g for r in rows) for g in GROUPS]
    require(counts == expected, f"{study}: deposited noncase/case counts {counts}, expected {expected}")
    expression = dict(zip(cols, target, strict=True))
    for r in rows:
        r["primary_included"] = r is not exclude
        token = expression[r["sample"]]
        if not r["primary_included"] and token == "NA":
            r.update(log2_cpm=None, log2_cpm_source_status="literal NA")
            continue
        invalid = f"{study} {r['sample']} ({r['gsm']}): invalid deposited target value {token!r}"
        try:
            value = float(token)
        except ValueError as exc:
            raise ValueError(invalid) from exc
        require(math.isfinite(value), invalid)
        r.update(log2_cpm=value, log2_cpm_source_status="finite")
    return {"participants": rows, "deposited_n": len(rows), "matrix_columns": cols, "target_id": human["gene"],
            "join": "Exact matrix column = SOFT title with only its cohort suffix removed",
            "finite_target_values": sum(r["log2_cpm"] is not None for r in rows),
            "unique_gsm": len(rows), "unique_biosample": len(rows)}


def qc_workbook(raw):
    from openpyxl import load_workbook
    with closing(load_workbook(io.BytesIO(source(raw, QC_BOOK)), read_only=True, data_only=True)) as wb:
        notes = []
        for sheet in SUFFIX.values():
            records = iter(wb[sheet.upper()].values)
            header = next(records)
            for row in records:
                for note in row[4:]:
                    if note is not None and "exclud" in str(note).lower():
                        notes.append({"sheet": sheet.upper(), "sample": row[0], "note": note,
                                      "read_counts": dict(zip(header[1:4], row[1:4], strict=True))})
        exclusion = one(notes, "annotated workbook exclusion")
        require((exclusion["sheet"], exclusion["sample"]) == ("SSS", "Sample 3"), "QC workbook exclusion differs")
        return {"source": QC_BOOK, "exclusions": notes}


def singapore_grip(raw, gene):
    from openpyxl import load_workbook
    with closing(load_workbook(io.BytesIO(source(raw, GRIP_BOOK)), read_only=True, data_only=True)) as wb:
        rows = iter(wb["Grip Strength"].values)
        header = next(rows)
        target = one([r for r in rows if r[0] == gene], f"{gene} in Grip Strength")
        labels = ("coef_grip", "modt_grip", "pval_grip", "adjp_grip")
        require(target[header.index("gene_name")] == "HSF1", "Workbook Ensembl/symbol mismatch")
        values = {k: float(target[header.index(k)]) for k in labels}
        require(all(map(math.isfinite, values.values())) and all(0 <= values[k] <= 1 for k in labels[2:]),
                "Nonfinite estimate or invalid published p-value")
    return {"source": GRIP_BOOK, "sheet": "Grip Strength", "gene": gene, **values, "family_member": False,
            "model": "Singapore, 39 overlapping people; limma moderated t, genome-wide BH (paper Fig. 4/Methods)",
            "coefficient_scale": "Published log2 expression change per unit of grip predictor (Fig. 4a). "
                                 "Predictor scaling in the fitted design matrix is unverified.",
            "moderated_df": None, "df_reason": "Workbook does not give the moderated model degrees of freedom."}


def describe(values):
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "sd": statistics.stdev(values), "min": min(values), "max": max(values)}


def group_summary(rows):
    split = {g: [r for r in rows if r["group"] == g] for g in GROUPS}
    groups = {g: {"n": len(arm), "age_years": describe([r["age"] for r in arm]),
                  "log2_cpm": describe([r["log2_cpm"] for r in arm])} for g, arm in split.items()}
    non, case = (groups[g]["age_years"] for g in GROUPS)
    lo, hi = max(non["min"], case["min"]), min(non["max"], case["max"])
    outside = {g: sum(not lo <= r["age"] <= hi for r in arm) for g, arm in split.items()}
    return {"groups": groups, "age_noncase_minus_case_years": non["mean"] - case["mean"],
            "age_overlap_years": [lo, hi] if lo <= hi else None, "outside_age_overlap": outside,
            "extrapolation_flag": any(outside.values()),
            "zero_dispersion_groups": [g for g in GROUPS if groups[g]["log2_cpm"]["sd"] == 0]}


def weights(counts):
    h = {s: a*b/(a+b) for s, (a, b) in counts.items()}
    return {s: v / sum(h.values()) for s, v in h.items()}


def uncertainty(terms):
    """Each term is (variance contribution including squared weight, its degrees of freedom)."""
    v = sum(part for part, _ in terms)
    require(math.isfinite(v) and v > 0, "No positive finite sampling variance")
    df = v*v / sum(part*part / dof for part, dof in terms)
    return math.sqrt(v), df


def contrast(effect, terms):
    se, df = uncertainty(terms)
    def interval(alpha):
        half = float(t.isf(alpha/2, df)) * se
        return [effect-half, effect+half]
    nominal, simultaneous = interval(ALPHA), interval(ALPHA/FAMILY)
    return {"noncase_minus_case_log2_cpm": effect, "se": se, "df": df, "ci95": nominal,
            "bonferroni_ci": simultaneous, "geometric_mean_ratio": 2**effect,
            "ratio_ci95": [2**x for x in nominal], "ratio_bonferroni_ci": [2**x for x in simultaneous],
            "p_zero": float(2*t.sf(abs(effect)/se, df))}


def age_model(rows):
    from statsmodels.regression.linear_model import OLS
    age = np.array([r["age"] for r in rows])
    x = np.column_stack((np.ones(len(rows)), [r["group"] == "noncase" for r in rows], age-age.mean()))
    require(np.linalg.matrix_rank(x) == x.shape[1], "Nonidentifiable cohort age/case model")
    model = OLS([r["log2_cpm"] for r in rows], x).fit()
    leverage = model.get_influence().hat_matrix_diag
    require(np.all(1 - leverage > np.finfo(float).eps * len(rows)), "HC3 undefined at unit leverage")
    robust = model.get_robustcov_results(cov_type="HC3", use_t=True)
    effect, se, df = float(robust.params[1]), float(robust.bse[1]), float(robust.df_resid)
    result = contrast(effect, [(se*se, df)])
    return {**result, "age_slope_log2_cpm_per_year": float(robust.params[2]),
            "age_slope_ci95": robust.conf_int(alpha=ALPHA)[2].tolist(), "maximum_leverage": float(max(leverage)),
            "model": "OLS intercept + noncase + centered age (years), within cohort; HC3 covariance"}


def full_deposit_unestimable(rows, reason):
    return {"status": "not_estimable", "decision": "NOT ESTIMABLE", "reason": reason,
            "registered_n": len(rows), "finite_target_values": sum(r["log2_cpm"] is not None for r in rows),
            "noncase_minus_case_log2_cpm": None, "p_zero": None}


def pool(cohorts, studies, population, adjusted=False):
    """An explicit list of required cohorts prevents complete-case pooling over a smaller set."""
    deposited, groups, models = [], {}, {}
    missing_reason = None
    for study in studies:
        cohort = cohorts[study]
        require(cohort["status"] == "completed", f"{study} unavailable: {cohort.get('reason')}")
        subset = cohort[population]
        deposited.extend(cohort["participants"])
        if population == "full_deposit" and subset["status"] == "not_estimable":
            missing_reason = subset["reason"]
            continue
        require(subset["status"] == "completed", f"{study} {population}: {subset.get('reason')}")
        groups[study] = subset["groups"]
        if adjusted:
            models[study] = subset["age_adjusted"]
            require(models[study]["status"] == "completed", f"{study} HC3: {models[study].get('reason')}")
    distinct_people(deposited)  # include the Singapore QC exclusion in the identity check
    if missing_reason is not None:
        return full_deposit_unestimable(deposited, missing_reason)
    counts = {s: [g[a]["n"] for a in GROUPS] for s, g in groups.items()}
    w = weights(counts)
    terms, effects = [], {}
    for s, arms in groups.items():
        if adjusted:
            model = models[s]
            effects[s] = model["noncase_minus_case_log2_cpm"]
            terms.append((w[s]**2 * model["se"]**2, model["df"]))
        else:
            non, case = (arms[a]["log2_cpm"]["mean"] for a in GROUPS)
            effects[s] = non - case
            for arm in arms.values():
                terms.append((w[s]**2 * arm["log2_cpm"]["sd"]**2 / arm["n"], arm["n"]-1))
    effect = sum(w[s] * effects[s] for s in studies)
    return {**contrast(effect, terms), "n": sum(sum(pair) for pair in counts.values()), "noncase_case": counts, "weights": w,
            "cohort_differences": effects, "variance_contributions_and_df": terms,
            "df_method": ("Satterthwaite approximation using independent cohort HC3 contrast variances "
                          "and cohort residual df" if adjusted else "Satterthwaite across independent arm variances")}


def human_results(raw, design, qc, result, checkpoint):
    spec = design["human"]
    studies = list(spec["primary_noncase_case"])
    cohorts = result["cohorts"] = {}
    for s in studies:
        cohorts[s] = stage(load_cohort, raw, s, spec, qc)
        checkpoint()

    def deposited_qc():
        missing = [s for s in studies if cohorts[s]["status"] != "completed"]
        require(not missing, f"Cannot validate the full deposit; unavailable cohorts: {missing}")
        people = [r for c in cohorts.values() for r in c["participants"]]
        distinct_people(people)
        require(len(people) == spec["full_deposit_sensitivity"], "Unexpected deposited participant total")
        exclusion = one([r for r in people if r["gsm"] == spec["exclude"]], "registered QC exclusion")
        return {"deposited_n": len(people), "unique_gsms": len({r["gsm"] for r in people}),
                "unique_biosamples": len({r["biosample"] for r in people}),
                "primary_n": sum(r["primary_included"] for r in people),
                "finite_target_values": sum(c["finite_target_values"] for c in cohorts.values()),
                "excluded": {k: exclusion[k] for k in ("gsm", "biosample", "title", "group", "log2_cpm",
                                                       "log2_cpm_source_status", "primary_included")}}

    result["deposited_qc"] = stage(deposited_qc)
    checkpoint()
    for s, c in cohorts.items():
        if c["status"] != "completed":
            continue
        for pop in ("primary", "full_deposit"):
            rows = [r for r in c["participants"] if pop == "full_deposit" or r["primary_included"]]
            if pop == "full_deposit" and c["finite_target_values"] < len(rows):
                reason = f"{s} Sample 3 ({spec['exclude']}) has literal NA for deposited {spec['gene']} log2 CPM."
                c[pop] = full_deposit_unestimable(rows, reason)
                continue
            subset = c[pop] = stage(group_summary, rows)
            if subset["status"] == "completed":
                subset["gsms"] = [r["gsm"] for r in rows]
                subset["contrast"] = stage(pool, cohorts, [s], pop)
        checkpoint()
    primary = result["primary"] = stage(pool, cohorts, studies, "primary")
    if primary["status"] == "completed":
        lo, hi = primary["bonferroni_ci"]
        margin = math.log2(spec["normalized_geometric_mean_ratio_margin"])
        primary.update(margin_log2_cpm=margin, margin_strictly_below_which_supported=lo,
                       margin_strictly_above_which_refuted=hi,
                       decision="SUPPORTED" if lo > margin else "REFUTED" if hi < margin else "INCONCLUSIVE")
    checkpoint()
    result["full_deposit_119"] = stage(pool, cohorts, studies, "full_deposit")
    result["leave_one_cohort_out"] = {
        s: stage(pool, cohorts, [other for other in studies if other != s], "primary") for s in studies}
    checkpoint()
    for c in cohorts.values():
        if c.get("primary", {}).get("status") == "completed":
            rows = [r for r in c["participants"] if r["primary_included"]]
            c["primary"]["age_adjusted"] = stage(age_model, rows)
            checkpoint()
    result["age_adjusted"] = stage(pool, cohorts, studies, "primary", True)
    checkpoint()


def planning(design):
    mouse, human = design["mouse"], design["human"]
    n1, n2 = mouse["arm_sizes"]
    per_sd = math.sqrt(1/n1 + 1/n2)
    grip_sd = 22.8  # Owendoff et al., doi:10.1002/jcsm.13300; brief.md "MEASUREMENT AND PRECISION"
    result = {}
    for label, df in (("mouse_equal_sd", n1+n2-2), ("mouse_graphical_before_reading_error", mouse["graphical_bound_df"])):
        width = float(t.isf(ALPHA/(2*FAMILY), df)) * per_sd
        result[label] = {"df": df, "grip_reference_sd_gf": grip_sd, "grip_half_width_gf": width*grip_sd,
                         "grip_gain_must_exceed_gf": mouse["grip_gf_margin"] + width*grip_sd,
                         "stain_half_width_at_1_pp_sd": width, "stain_sd_must_be_below_pp_at_zero":
                         mouse["quadriceps_area_pp_maximum_increase"]/width}
    counts = human["primary_noncase_case"]
    w = weights(counts)
    se, df = uncertainty([(w[s]**2/n, n-1) for s, sizes in counts.items() for n in sizes])
    width = se * float(t.isf(ALPHA/(2*FAMILY), df))
    margin = math.log2(human["normalized_geometric_mean_ratio_margin"])
    result["human_equal_sd"] = {"noncase_case": counts, "weights": w, "design_df": df, "se_per_common_sd": se,
                                "half_width_log2_cpm_at_1_log2_cpm_sd": width,
                                "sd_must_be_below_log2_cpm_at_zero": margin/width, "margin_log2_cpm": margin}
    return result


def mouse_results(inputs, raw):
    # The reader files are separate from the registered PDF inputs. The mouse module
    # verifies render/reader identity for each panel. Retain its full audit record.
    import mouse
    data = mouse.score(BATCH, inputs)
    require(isinstance(data, dict), "mouse.score did not return a record")
    changed = False
    for endpoint, name in PDF.items():
        try:
            source(raw, name)
            rec = data[endpoint]
            require(isinstance(rec, dict) and rec.get("decision") and "p_zero" in rec,
                    f"{endpoint}: missing endpoint decision or zero-null test")
            p = rec["p_zero"]
            require(p is None or math.isfinite(p) and 0 <= p <= 1, f"{endpoint}: invalid p_zero")
            json.dumps(rec, allow_nan=False)
        except Exception as exc:
            data[endpoint] = failure(exc)
            changed = True
    if changed:
        # A verified miss still decides an AND when the other component is missing.
        arms = [data[k] for k in PDF]
        joint = "REFUTED" if any(a["decision"] == "REFUTED" for a in arms) else "INCONCLUSIVE"
        point = False if any(a.get("point_margin_met") is False for a in arms) else None
        fixed_miss = any(a.get("possible_point_pass") is False for a in arms)
        return {**data, "decision": joint, "both_point_margins": point,
                "reading_error_changes_joint_point_decision": False if fixed_miss else None,
                "status": "partial_failure"}
    require(data.get("decision"), "mouse.score did not return a joint decision")
    return data


def family_results(mouse, primary):
    raw = {"grip": mouse["grip"]["p_zero"], "stain": mouse["stain"]["p_zero"], "human": primary["p_zero"]}
    # Holm with the original n=3. Missing tests take trailing ranks only, exactly
    # as in batch 158. Their raw and adjusted values remain null in the record.
    adjusted = multipletests([1.0 if p is None else p for p in raw.values()], alpha=ALPHA, method="holm")[1]
    return {"size": FAMILY, "alpha": ALPHA, "simultaneous_confidence_per_contrast": 1-ALPHA/FAMILY,
            "method": "Holm for two-sided zero-null tests; two-sided Bonferroni intervals for margin decisions",
            "endpoints": {k: {"p_zero": p, "p_holm": None if p is None else float(q)}
                          for (k, p), q in zip(raw.items(), adjusted, strict=True)}}


def unavailable(reason):
    return {"status": "not_run", "p_zero": None, "decision": "UNINTERPRETABLE", "reason": reason}


def issues(record, path=""):
    """Paths to technical failures; a valid but margin-crossing interval is a result."""
    if isinstance(record, dict):
        if str(record.get("status", "")).lower() in ("failed", "error", "partial_failure", "not_run"):
            yield path
        for name, value in record.items():
            yield from issues(value, f"{path}.{name}" if path else name)


def session(output):
    packages = {}
    for name in ("numpy", "scipy", "statsmodels", "openpyxl", "PyYAML", "Pillow", "pandas"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {"started_utc": datetime.now(timezone.utc).isoformat(), "entry_command": shlex.join(sys.orig_argv),
            "registered_dispatch_command": shlex.join(["python3", str(ROOT / "tools/dispatch.py"), "run",
                                                      str(BATCH / "measure.py"), "--cpu", "1", "--output-dir",
                                                      str(output.parent)]),
            "provider": "local", "cwd": str(Path.cwd()), "output": str(output), "python": sys.version,
            "platform": platform.platform(), "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "gpu": "unused (CPU only)", "cuda": "unused (CPU only)", "packages": packages,
            "source_sha256": {p.name: digest(p.read_bytes()) for p in
                              (BATCH / "measure.py", BATCH / "mouse.py", BATCH / "prepare.py") if p.is_file()},
            "seeds": [], "runs": 1, "deterministic": True}


def main():
    require(len(sys.argv) == 1, "The scorer takes no script arguments; --output-dir belongs to dispatch.py")
    inputs, out = destination()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    pending = "Stage has not run"
    human = {"primary": unavailable(pending), "cohorts": {}, "age_adjusted": unavailable(pending),
             "full_deposit_119": unavailable(pending), "leave_one_cohort_out": unavailable(pending)}
    record = {"status": "running", "hypotheses": ["H159A", "H159B"], "registration": "016cf86",
              "registration_sha256": {}, "inputs": {}, "session": session(out),
              "human": human, "mouse": {**{k: unavailable(pending) for k in PDF}, "decision": "INCONCLUSIVE"},
              "planning": unavailable(pending), "qc_workbook": unavailable(pending),
              "singapore_grip": unavailable(pending),
              "preconditions": {"storage": "CIFS-backed native production cwd and output",
                                "human": "Independent biopsied participants within and across three fixed cohorts. "
                                         "QC checks sample identifiers, phenotype, matrix joins and dispersion. "
                                         "Case definitions differ; bulk RNA is not a measure of nuclear activity.",
                                "age": "Within each cohort the case and noncase groups share a linear age slope. "
                                       "Outside-overlap counts flag reliance on extrapolation.",
                                "mouse": "Independent arms, 8 mice each per endpoint, animal matching across "
                                         "endpoints unknown. SEM and reading uncertainty from two readers. "
                                         "Randomization and blinding unknown."}}

    def checkpoint():
        save(out, record)

    checkpoint()
    try:
        design, raw = checked_inputs(inputs, record)
        record["design"] = design
        record["planning"] = stage(planning, design)
        checkpoint()
        record["qc_workbook"] = stage(qc_workbook, raw)
        checkpoint()
        try:
            human_results(raw, design, record["qc_workbook"], human, checkpoint)
        except Exception as exc:
            human["error"] = failure(exc)
        checkpoint()
        record["singapore_grip"] = stage(singapore_grip, raw, design["human"]["gene"])
        checkpoint()
        m = stage(mouse_results, inputs, raw)
        if "grip" not in m or "stain" not in m:
            reason = m.get("reason", "Mouse module returned incomplete results")
            for k in PDF:
                m.setdefault(k, unavailable(reason))
            m["decision"] = "INCONCLUSIVE"
        record["mouse"] = m
        checkpoint()
    except Exception as exc:
        record["error"] = failure(exc)
    record["family"] = stage(family_results, record["mouse"], human["primary"])
    record["decisions"] = {"H159A": record["mouse"]["decision"], "H159B": human["primary"]["decision"]}
    record["unavailable_primary_tests"] = [
        k for k in ENDPOINTS if record["family"].get("endpoints", {}).get(k, {}).get("p_zero") is None]
    failed = list(issues(record))
    record["failed_stages"] = failed
    if not failed:
        record["status"] = "completed"
    else:
        record["status"] = "failed" if len(record["unavailable_primary_tests"]) == FAMILY else "partial_failure"
    record["session"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    checkpoint()
    print(json.dumps({"status": record["status"], "results": str(out)}), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
