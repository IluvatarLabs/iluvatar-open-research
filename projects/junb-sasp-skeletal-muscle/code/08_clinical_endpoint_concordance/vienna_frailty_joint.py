"""H165A: joint SPPB, muscle-mass and IL-6 response in the Vienna frailty trial (iteration 165).
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import traceback
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import yaml
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
NAS = Path("<DATA_ROOT>")

# SPSS dictionary names and codes from the two publisher supplements in sources.md.
ID, VISIT = "id", "Visiten"            # Visiten: 1.0 'Visit 1', 2.0 'Visit 2'
TREATED = "V0_Group_PerProtocol"       # Vienna, treatment received: 0 control, 1 intervention
ASSIGNED = "V0_group"                  # companion, randomized arm: 0 SS, 1 PTN
ATTENDED = "V0_DropOut_without_V2"     # companion: 0 'no' = attended visit 2
TREATED_LABELS = {0.0: "control", 1.0: "intervention"}
ASSIGNED_LABELS = {0.0: "SS", 1.0: "PTN"}
ARMS = {1: "training", 0: "social_support"}
BASELINE_PAIRS = {"V0_Age": "V0_age", "V0_Sex": "V0_sex", "V0_Groesse": "V0_height",
                  "V0_weight": "V0_Body_weight"}  # Vienna field -> companion field
PARENT_SPPB, PARENT_MASS = "SPPB_Ges", "ASMM_WS"
LINK_TOLERANCE = 1e-8
# Printed aggregates: Table 1 (storage/inputs/vienna.xml:384-385, 402-403) and the brief's
# advisory diagnostics. Tolerances are inclusive; the 1e-9 slack absorbs binary representation.
PRINTED_SPPB_MEAN = {1: 5.2, 0: 4.3}
PRINTED_IL6_MEDIAN = 2.6
ADVISORY_RISES, ADVISORY_SOCIAL_V2_MEDIAN = 36, 3.0
TOLERANCE = 0.05
CRITERIA = ["sppb_gain", "mass", "il6"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def num(value):
    return None if pd.isna(value) else float(value)


def native(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def within(value, target):
    return bool(abs(value - target) <= TOLERANCE + 1e-9)


def valid_sppb(values):
    """Finite integer totals in [0, 12]; anything else is unknown."""
    return values.where(np.isfinite(values) & (values % 1 == 0) & values.between(0, 12))


def valid_positive(values):
    return values.where(np.isfinite(values) & (values > 0))


def secondary(compute):
    """Run an independent secondary; a failure is recorded and never removes the primary."""
    try:
        return compute()
    except Exception as error:
        traceback.print_exc()
        return {"status": "failed", "error_type": type(error).__name__, "detail": "traceback in job stderr"}


def guard_storage(config):
    production = (HERE / "storage" / "production").resolve(strict=True)
    output = (HERE / config["output"]).resolve()
    mounts = subprocess.check_output(
        ["findmnt", "-rnT", str(production), "-o", "TARGET,FSTYPE"], text=True
    ).splitlines()
    if (f"{NAS} cifs" not in mounts or not production.is_relative_to(NAS)
            or Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve() != production
            or not output.is_relative_to(production)):
        raise RuntimeError("The registered production directory must be on the mounted CIFS share.")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def read(path, columns):
    """Read only the registered columns; user-defined missing values arrive as NaN."""
    frame, meta = pyreadstat.read_sav(str(path), usecols=columns, user_missing=False)
    absent = sorted(set(columns) - set(frame.columns))
    if absent:
        raise RuntimeError(f"{path.name} lacks registered columns {absent}")
    return frame, meta


def check_fields(meta, m, visits):
    formats, labels = meta.original_variable_types, meta.variable_value_labels
    observed = {
        "mass_display_format": formats[m["mass"]],
        "il6_display_format": formats[m["il6"]],
        "treatment_labels": {str(k): v for k, v in labels.get(TREATED, {}).items()},
        "visit_labels": {str(k): labels.get(VISIT, {}).get(float(k)) for k in visits},
    }
    if (not formats[m["mass"]].endswith(f".{m['mass_decimals']}")
            or not formats[m["il6"]].endswith(f".{m['il6_decimals']}")
            or labels.get(TREATED) != TREATED_LABELS
            or any(labels.get(VISIT, {}).get(float(k)) != f"Visit {k}" for k in visits)):
        raise RuntimeError(f"Registered field definitions do not match the dictionary: {observed}")
    return observed


def check_roster(v, r):
    n = r["received_training"] + r["received_social"]
    observed = {
        "rows": len(v),
        "ids": int(v[ID].nunique()),
        "missing_ids": int(v[ID].isna().sum()),
        "rows_outside_registered_visits": int((~v[VISIT].isin(r["visits"])).sum()),
        "duplicate_id_visit_rows": int(v.duplicated([ID, VISIT]).sum()),
        "ids_with_changing_treatment": int((v.groupby(ID)[TREATED].nunique(dropna=False) != 1).sum()),
        "treatment_values_outside_0_1": int((~v[TREATED].isin(list(ARMS))).sum()),
        "per_visit": {f"visit{k}": {label: int(((v[VISIT] == k) & (v[TREATED] == arm)).sum())
                                    for arm, label in ARMS.items()} for k in r["visits"]},
    }
    expected = {
        "rows": 2 * n, "ids": n, "missing_ids": 0, "rows_outside_registered_visits": 0,
        "duplicate_id_visit_rows": 0, "ids_with_changing_treatment": 0, "treatment_values_outside_0_1": 0,
        "per_visit": {f"visit{k}": {"training": r["received_training"], "social_support": r["received_social"]}
                      for k in r["visits"]},
    }
    if observed != expected:
        raise RuntimeError(f"Roster check failed: observed {observed}, expected {expected}")
    return observed


def person_frame(base, follow, m):
    p = pd.DataFrame({"arm": base[TREATED]})
    for column, valid in ((m["sppb"], valid_sppb), (m["alternative"], valid_sppb),
                          (m["mass"], valid_positive), (m["il6"], valid_positive)):
        p[f"{column}_v1"], p[f"{column}_v2"] = valid(base[column]), valid(follow[column])
    return p


def source_checks(base, m):
    sppb = {}
    for field in (m["sppb"], m["alternative"]):
        arms = {}
        for arm, printed in PRINTED_SPPB_MEAN.items():
            values = valid_sppb(base.loc[base[TREATED] == arm, field]).dropna()
            arms[ARMS[arm]] = {"printed_mean": printed, "file_mean": num(values.mean()),
                               "values_available": len(values), "within_tolerance": within(values.mean(), printed)}
        sppb[field] = {**arms, "source_compatible": all(a["within_tolerance"] for a in arms.values())}
    il6 = {}
    for arm, label in ARMS.items():
        values = valid_positive(base.loc[base[TREATED] == arm, m["il6"]]).dropna()
        il6[label] = {"printed_median": PRINTED_IL6_MEDIAN, "file_median": num(values.median()),
                      "values_available": len(values), "within_tolerance": within(values.median(), PRINTED_IL6_MEDIAN)}
    il6["passed"] = all(il6[label]["within_tolerance"] for label in ARMS.values())
    return sppb, il6


def met(change, passed):
    """1 met, 0 failed, NaN unknown."""
    return pd.Series(np.where(change.notna(), passed, np.nan), index=change.index)


def statuses(p, sppb, config, display=True, strict=False, floor_unknown=False):
    m, rule = config["measurement"], config["primary"]
    mass1, mass2 = p[f"{m['mass']}_v1"], p[f"{m['mass']}_v2"]
    il1, il2 = p[f"{m['il6']}_v1"], p[f"{m['il6']}_v2"]
    if display:  # stored display precision, half to even on each visit before comparing
        mass1, mass2 = mass1.round(m["mass_decimals"]), mass2.round(m["mass_decimals"])
        il1, il2 = il1.round(m["il6_decimals"]), il2.round(m["il6_decimals"])
    gain, mass, il6 = p[f"{sppb}_v2"] - p[f"{sppb}_v1"], mass2 - mass1, il2 - il1
    s = pd.DataFrame({
        "sppb_gain": met(gain, gain >= rule["sppb_gain"]),
        "mass": met(mass, mass > 0 if strict else mass >= rule["min_asmm_change_kg"]),
        "il6": met(il6, il6 < 0 if strict else il6 <= rule["max_il6_change_pg_ml"]),
    })
    if floor_unknown:
        floor = m["floor_sensitivity"]
        s.loc[(il1 == floor) & (il2 == floor), "il6"] = np.nan
    known = s[CRITERIA]
    s["joint"] = np.where((known == 0).any(axis=1), 0.0, np.where((known == 1).all(axis=1), 1.0, np.nan))
    return s


def summarize(s, alpha):
    n, joint = len(s), s["joint"]
    lower, unknown = int((joint == 1).sum()), int(joint.isna().sum())
    upper = lower + unknown
    gainers = joint[s["sppb_gain"] == 1]
    return {
        "recipients": n,
        "definite_joint_successes": lower,
        "definite_joint_failures": int((joint == 0).sum()),
        "unknown_joint_status": unknown,
        "possible_joint_successes": upper,
        "proportion_range": [lower / n, upper / n],
        "clopper_pearson_envelope": {
            "confidence": 1 - alpha,
            "lower_limit_at_definite_count": binomtest(lower, n).proportion_ci(1 - alpha, "exact").low,
            "upper_limit_at_possible_count": binomtest(upper, n).proportion_ci(1 - alpha, "exact").high,
            "note": "conditional descriptive interval for comparable independent recipients only"},
        "components": {c: {"met": int((s[c] == 1).sum()), "failed": int((s[c] == 0).sum()),
                           "unknown": int(s[c].isna().sum())} for c in CRITERIA},
        "complete_binary_patterns": {
            ",".join(f"{c}={bit}" for c, bit in zip(CRITERIA, bits)):
                int(s[CRITERIA].eq(list(bits), axis=1).all(axis=1).sum())
            for bits in product((1, 0), repeat=3)},
        "incomplete_patterns": int(s[CRITERIA].isna().any(axis=1).sum()),
        "sppb_gainers": {"n": len(gainers), "joint_met": int((gainers == 1).sum()),
                         "joint_failed": int((gainers == 0).sum()), "joint_unknown": int(gainers.isna().sum())},
    }


def classify(summary, threshold):
    if summary["definite_joint_successes"] >= threshold:
        return "positive"
    if summary["possible_joint_successes"] < threshold:
        return "negative"
    return "inconclusive"


def analysis(p, sppb, config, definition, **options):
    s = statuses(p, sppb, config, **options)
    arms = {label: summarize(s[p["arm"] == arm], config["precision"]["alpha"]) for arm, label in ARMS.items()}
    t, c = arms["training"]["proportion_range"], arms["social_support"]["proportion_range"]
    return s, {
        "definition": definition, "sppb_field": sppb,
        "training_classification": classify(arms["training"], config["primary"]["strict_majority_count"]),
        **arms,
        "released_absolute_difference_range": [t[0] - c[1], t[1] - c[0]],
    }


def floor_sensitivity(p, sppb, config, primary_status):
    s, out = analysis(p, sppb, config, "primary with IL-6 at the 2.0 floor on both visits treated as unknown",
                      floor_unknown=True)
    only_by_floor = (primary_status["joint"] == 1) & s["joint"].isna()
    out["triple_only_by_double_floor_tie"] = {label: int((only_by_floor & (p["arm"] == arm)).sum())
                                              for arm, label in ARMS.items()}
    return out


def direction_counts(change, prefix):
    return {f"{prefix}_increase": int((change > 0).sum()), f"{prefix}_tie": int((change == 0).sum()),
            f"{prefix}_decrease": int((change < 0).sum())}


def changes_and_ties(p, m):
    out = {}
    for arm, label in ARMS.items():
        q = p[p["arm"] == arm]
        out[label] = {}
        for key in ("mass", "il6"):
            before, after, d = q[f"{m[key]}_v1"], q[f"{m[key]}_v2"], m[f"{key}_decimals"]
            raw, shown = after - before, after.round(d) - before.round(d)
            out[label][m[key]] = {
                "pairs_known": int(raw.notna().sum()), "pairs_unknown": int(raw.isna().sum()),
                **direction_counts(shown, "display"), **direction_counts(raw, "full_precision"),
                "full_precision_increases_tied_at_display": int(((raw > 0) & (shown == 0)).sum()),
                "full_precision_decreases_tied_at_display": int(((raw < 0) & (shown == 0)).sum()),
            }
        floor, d = m["floor_sensitivity"], m["il6_decimals"]
        il1, il2 = q[f"{m['il6']}_v1"].round(d), q[f"{m['il6']}_v2"].round(d)
        out[label]["il6_floor"] = {
            "floor_pg_ml": floor, "visit1_at_floor": int((il1 == floor).sum()),
            "visit2_at_floor": int((il2 == floor).sum()), "visit1_below_floor": int((il1 < floor).sum()),
            "visit2_below_floor": int((il2 < floor).sum()),
            "both_visits_at_floor": int(((il1 == floor) & (il2 == floor)).sum()),
        }
    return out


def sppb_agreement(v, m, visits):
    out = {}
    for k in visits:
        rows = v[v[VISIT] == k]
        a, b = rows[m["sppb"]], rows[m["alternative"]]
        both = a.notna() & b.notna()
        out[f"visit{k}"] = {
            "both_present": int(both.sum()), "disagreements": int((a[both] != b[both]).sum()),
            f"only_{m['sppb']}_present": int((a.notna() & b.isna()).sum()),
            f"only_{m['alternative']}_present": int((a.isna() & b.notna()).sum()),
            "both_missing": int((a.isna() & b.isna()).sum()),
        }
    return out


def missingness(v, m, visits):
    fields = {m["sppb"]: valid_sppb, m["alternative"]: valid_sppb, m["mass"]: valid_positive, m["il6"]: valid_positive}
    out = {}
    for arm, label in ARMS.items():
        for k in visits:
            rows = v[(v[TREATED] == arm) & (v[VISIT] == k)]
            out[f"{label}_visit{k}"] = {
                field: {"rows": len(rows), "missing": int(rows[field].isna().sum()),
                        "malformed_treated_as_unknown": int(rows[field].notna().sum() - valid(rows[field]).notna().sum())}
                for field, valid in fields.items()}
    return out


def resolution(values):
    values = values[np.isfinite(values)]
    places = next((d for d in range(7) if np.allclose(values, values.round(d), rtol=0, atol=1e-9)), None)
    return {"finite_values": len(values), "decimal_places_needed": "more than 6" if places is None else places}


def advisory(base, follow, m):
    before, after, d = base[m["il6"]], follow[m["il6"]], m["il6_decimals"]
    raw, shown = after - before, after.round(d) - before.round(d)
    rises = {"published": ADVISORY_RISES, "pairs_compared": int(raw.notna().sum()),
             "full_precision": int((raw > 0).sum()), "display_precision": int((shown > 0).sum()),
             "full_precision_rises_tied_at_display": int(((raw > 0) & (shown == 0)).sum())}
    rises["mismatches"] = [scale for scale in ("full_precision", "display_precision") if rises[scale] != ADVISORY_RISES]
    social = after[base[TREATED] == 0].dropna()
    return {
        "note": "advisory comparisons with published aggregates; not gates",
        "il6_rises_all_released": rises,
        "social_support_visit2_il6_median": {
            "published": ADVISORY_SOCIAL_V2_MEDIAN, "file": num(social.median()), "values_available": len(social),
            "within_tolerance": within(social.median(), ADVISORY_SOCIAL_V2_MEDIAN)},
    }


def assigned_bounds(c2, p, joint, config, borrowed=None):
    deaths = config["roster"]["deaths_per_arm"]
    arms = {}
    for arm, label in ARMS.items():
        members = c2.index[(c2[ASSIGNED] == arm).to_numpy()]
        released = joint.reindex(members[members.isin(p.index)])
        unreleased = int((~members.isin(p.index)).sum())
        extra = 0 if borrowed is None else borrowed[label]
        if unreleased < deaths + extra:
            raise RuntimeError(f"Assigned {label} arm cannot hold its recorded deaths outside the release")
        lower = int((released == 1).sum())
        upper = lower + int(released.isna().sum()) + unreleased - deaths - extra
        arms[label] = {
            "assigned": len(members), "released": len(released), "released_definite_successes": lower,
            "released_definite_failures": int((released == 0).sum()), "released_unknown": int(released.isna().sum()),
            "unreleased": unreleased, "deaths_fixed_as_failures": deaths, "borrowed_definite_failures": extra,
            "unreleased_either_value": unreleased - deaths - extra,
            "minimum_successes": lower, "maximum_successes": upper,
            "proportion_bounds": [lower / len(members), upper / len(members)],
        }
    t, s = arms["training"]["proportion_bounds"], arms["social_support"]["proportion_bounds"]
    low, high = t[0] - s[1], t[1] - s[0]
    arms["training_minus_social_support"] = {
        "lower": low, "upper": high, "width": high - low,
        "direction": "favorable" if low > 0 else "adverse" if high < 0 else "open",
        "note": "identification interval for this randomized sample; not a confidence interval or population effect"}
    return arms


def assigned_link(c, c_meta, p, follow, config):
    r = config["roster"]
    n = r["received_training"] + r["received_social"]
    v2 = c[c[VISIT] == 2]
    if v2[ID].isna().any() or not v2[ID].is_unique:
        return None, {"failed_checks": ["companion visit-2 keys are missing or duplicated"]}
    c2 = v2.set_index(ID)
    linked = c2.reindex(p.index)
    observed = {
        "assigned_labels": {str(k): v for k, v in c_meta.variable_value_labels.get(ASSIGNED, {}).items()},
        "visit2_keys": len(c2),
        "assigned_training": int((c2[ASSIGNED] == 1).sum()),
        "assigned_social_support": int((c2[ASSIGNED] == 0).sum()),
        "released_ids_linked": int(p.index.isin(c2.index).sum()),
        **{f"baseline_agreement_{a}_{b}": int(((follow[a] - linked[b]).abs() <= LINK_TOLERANCE).sum())
           for a, b in BASELINE_PAIRS.items()},
        **{f"treated_{ARMS[t]}_assigned_{ARMS[a]}": int(((p["arm"] == t) & (linked[ASSIGNED] == a)).sum())
           for t in ARMS for a in ARMS},
    }
    expected = {
        "assigned_labels": {str(k): v for k, v in ASSIGNED_LABELS.items()},
        "visit2_keys": r["assigned_training"] + r["assigned_social"],
        "assigned_training": r["assigned_training"], "assigned_social_support": r["assigned_social"],
        "released_ids_linked": n,
        **{f"baseline_agreement_{a}_{b}": n for a, b in BASELINE_PAIRS.items()},
        "treated_training_assigned_training": r["received_training"] - r["crossovers"],
        "treated_training_assigned_social_support": r["crossovers"],
        "treated_social_support_assigned_training": 0,
        "treated_social_support_assigned_social_support": r["received_social"],
    }
    failed = sorted(key for key in expected if observed[key] != expected[key])
    v1 = c[c[VISIT] == 1]
    link = {"observed": observed, "expected": expected, "failed_checks": failed,
            "companion_visit1_rows": len(v1),
            "visit1_rows_outside_visit2_roster_discarded": int((~v1[ID].isin(c2.index)).sum())}
    return (None if failed else c2), link


def parent_partials(c, c_meta, c2, p, base, follow, joint, sppb, config):
    """Conservative tightening from authenticated companion visit-specific SPPB and ASMM."""
    m, deaths = config["measurement"], config["roster"]["deaths_per_arm"]
    v1 = c[(c[VISIT] == 1) & c[ID].isin(c2.index)]
    if not v1[ID].is_unique:
        return {"status": "not applied; unrestricted bounds retained",
                "reason": "companion visit-1 rows are not one per assigned key"}
    if c_meta.variable_value_labels.get(ATTENDED, {}).get(0.0) != "no":
        return {"status": "not applied; unrestricted bounds retained", "reason": f"{ATTENDED}=0 is not labelled 'no'"}
    c1 = v1.set_index(ID).reindex(c2.index)
    measures = {"sppb": (sppb, PARENT_SPPB, 0, valid_sppb),
                "mass": (m["mass"], PARENT_MASS, m["mass_decimals"], valid_positive)}
    eligibility, decrease = {}, {}
    for name, (ours_field, parent_field, d, valid) in measures.items():
        visits = {}
        for k, ours_frame, parent_frame in ((1, base, c1), (2, follow, c2)):
            ours = valid(ours_frame[ours_field]).round(d)
            theirs = valid(parent_frame[parent_field].reindex(ours_frame.index)).round(d)
            both = ours.notna() & theirs.notna()
            visits[f"visit{k}"] = {"mutually_observed": int(both.sum()),
                                   "disagreements": int((ours[both] != theirs[both]).sum())}
        borrowable = all(x["mutually_observed"] > 0 and x["disagreements"] == 0 for x in visits.values())
        eligibility[name] = {"vienna_field": ours_field, "parent_field": parent_field, "display_decimals": d,
                             **visits, "borrowable": borrowable}
        decrease[name] = (valid(c2[parent_field]).round(d) < valid(c1[parent_field]).round(d)) & borrowable
    attending = c2[ATTENDED] == 0
    failure = attending & (decrease["sppb"] | decrease["mass"])
    released = c2.index.isin(p.index)
    per_arm = {}
    for arm, label in ARMS.items():
        out = (c2[ASSIGNED] == arm) & ~released
        per_arm[label] = {
            "unreleased": int(out.sum()),
            "flagged_attending_visit2": int((out & attending).sum()),
            "not_flagged_attending_visit2": int((out & ~attending).sum()),
            "borrowed_definite_failures": int((out & failure).sum()),
            "sppb_decrease_only": int((out & failure & decrease["sppb"] & ~decrease["mass"]).sum()),
            "mass_decrease_only": int((out & failure & decrease["mass"] & ~decrease["sppb"]).sum()),
            "both_decreased": int((out & failure & decrease["sppb"] & decrease["mass"]).sum()),
        }
    report = {"component_eligibility": eligibility, "unreleased_by_assigned_arm": per_arm,
              "released_flagged_attending_visit2": int((attending & released).sum()), "released": int(released.sum())}
    if any(a["not_flagged_attending_visit2"] < deaths for a in per_arm.values()):
        return {"status": "not applied; unrestricted bounds retained",
                "reason": "a recorded death would have to be a participant flagged as attending visit 2", **report}
    borrowed = {label: a["borrowed_definite_failures"] for label, a in per_arm.items()}
    return {"status": "applied", **report, "bounds": assigned_bounds(c2, p, joint, config, borrowed)}


def assigned_analysis(config, companion_ok, p, base, follow, joint, sppb):
    if not companion_ok:
        return {"status": "invalid", "reason": "companion digest mismatch"}
    c, c_meta = read(HERE / config["files"]["assignment"]["path"],
                     [ID, VISIT, ASSIGNED, ATTENDED, PARENT_SPPB, PARENT_MASS, *BASELINE_PAIRS.values()])
    c2, link = assigned_link(c, c_meta, p, follow, config)
    if c2 is None:
        return {"status": "invalid", "link": link}
    return {
        "status": "completed", "endpoint": "survival with all three registered criteria at 12 weeks",
        "link": link, "unrestricted": assigned_bounds(c2, p, joint, config),
        "with_parent_partials": secondary(
            lambda: parent_partials(c, c_meta, c2, p, base, follow, joint, sppb, config)),
    }


def main():
    config = yaml.safe_load((HERE / "design.yaml").read_text())
    output = guard_storage(config)
    m, r, files = config["measurement"], config["roster"], config["files"]
    if digest(HERE / files["inflammation"]["path"]) != files["inflammation"]["sha256"]:
        raise RuntimeError("Input digest mismatch for the Vienna release")
    try:
        companion_digest = digest(HERE / files["assignment"]["path"])
    except OSError:
        traceback.print_exc()
        companion_digest = None
    companion_ok = companion_digest == files["assignment"]["sha256"]
    v, v_meta = read(HERE / files["inflammation"]["path"],
                     [ID, VISIT, TREATED, m["sppb"], m["alternative"], m["mass"], m["il6"], *BASELINE_PAIRS])
    fields = check_fields(v_meta, m, r["visits"])
    roster = check_roster(v, r)
    base = v[v[VISIT] == 1].set_index(ID)
    follow = v[v[VISIT] == 2].set_index(ID).reindex(base.index)
    p = person_frame(base, follow, m)

    sppb_checks, il6_check = source_checks(base, m)
    ges_ok = sppb_checks[m["sppb"]]["source_compatible"]
    score_ok = sppb_checks[m["alternative"]]["source_compatible"]
    sppb = m["sppb"] if ges_ok else m["alternative"] if score_ok else None
    alternate = m["alternative"] if ges_ok and score_ok else None
    record = {
        "status": "completed",
        "hypothesis": config["experiments"][0]["hypothesis"],
        "outcome": config["experiments"][0]["outcome"],
        "run_count": 1, "seeds": [],
        "source_checks_passed": sppb is not None and il6_check["passed"],
        "qc": {
            "fields": fields, "roster": roster, "companion_digest_matches": companion_ok,
            "sppb_source_checks": sppb_checks, "selected_sppb_total": sppb,
            "il6_visit1_median_check": il6_check,
            "sppb_total_agreement": secondary(lambda: sppb_agreement(v, m, r["visits"])),
            "missing_and_malformed": secondary(lambda: missingness(v, m, r["visits"])),
            "measurement_resolution": secondary(lambda: {
                f: resolution(v[f]) for f in (m["sppb"], m["alternative"], m["mass"], m["il6"])}),
        },
    }
    if not record["source_checks_passed"]:
        reason = ("neither SPPB total reproduces both printed baseline means" if sppb is None
                  else "baseline IL-6 medians do not match both published values")
        record["primary"] = {"classification": "uninterpretable", "reason": reason}
        record["sensitivities"] = record["assigned_arm"] = {"status": "not computed", "reason": reason}
    else:
        primary_status, primary = analysis(p, sppb, config, "registered primary at stored display precision")
        registered = primary["training_classification"]
        if alternate:
            primary["alternate_total"] = analysis(p, alternate, config, "registered primary with alternate total")[1]
            other = primary["alternate_total"]["training_classification"]
        else:
            primary["alternate_total"] = {"status": "not computed", "reason": "the other SPPB total is not source-compatible"}
            other = registered
        primary["classification"] = "unresolved" if other != registered else registered
        record["primary"] = primary
        record["sensitivities"] = {
            "full_precision": secondary(lambda: analysis(
                p, sppb, config, "primary criteria without display rounding", display=False)[1]),
            "strict_no_ties": secondary(lambda: analysis(
                p, sppb, config, "ASMM increase and IL-6 decrease required at display precision", strict=True)[1]),
            "double_floor_unknown": secondary(lambda: floor_sensitivity(p, sppb, config, primary_status)),
            "changes_and_ties": secondary(lambda: changes_and_ties(p, m)),
        }
        record["assigned_arm"] = secondary(lambda: assigned_analysis(
            config, companion_ok, p, base, follow, primary_status["joint"], sppb))
    record["advisory_publication_checks"] = secondary(lambda: advisory(base, follow, m))
    record["environment"] = {
        "python": platform.python_version(), "machine": platform.machine(), "device": "CPU only",
        **{name: version(name) for name in ("numpy", "pandas", "scipy", "PyYAML", "pyreadstat")},
        "command": [sys.executable, *sys.argv],
    }
    record["provenance"] = {
        "inputs_sha256": {"inflammation": files["inflammation"]["sha256"], "assignment": companion_digest},
        "code_sha256": {path.name: digest(path) for path in
                        (Path(__file__).resolve(), HERE / "design.yaml", HERE / "brief.md")},
    }

    experiment = config["experiments"][0]["id"]
    payload = json.dumps({experiment: record}, indent=2, allow_nan=False, default=native) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as temp:
        temp.write(payload)
    Path(temp.name).replace(output)
    summary = record["primary"]
    counts = (f"; training definite {summary['training']['definite_joint_successes']}, possible "
              f"{summary['training']['possible_joint_successes']} of {summary['training']['recipients']}"
              if "training" in summary else "")
    print(f"Collected {experiment}: classification {summary['classification']}{counts}.")


if __name__ == "__main__":
    main()
