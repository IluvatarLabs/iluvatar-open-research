"""H186A., experiments/batch_186/{brief.md,design.yaml}.

All roster, decision and interval choices below come from the registration.
Scale limits and column names come from Fionda et al., PMC9886642.1, Table 1.
"""

import hashlib
import json
import os
import platform
import re
import shlex
import sys
import tempfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import scipy
from scipy.stats import beta


NAS = Path("<DATA_ROOT>")
DIGEST = "2af34862a6d3b1fd9cc35a0dfe17ceedba493edd91da355ea6f5095fdf1e043f"
REPEAT = {1, 2, 3, 4, 5, 6, 12, 13, 16, 17, 18, 19, 20, 21}
PRIOR = {3, 5, 12, 16}
GROUPS = {"Early-BT": "Untreated", "Early-WT": "Treated", "Late": "Treated"}
TIMING = "Timing MRI from DO/btw MRIs (mo)"
MRC, STIR, T1 = "MRC BS/FU", "STIR%LB first/second", "T1-LB first/second"
HEADERS = {
    "Treatment", "Group", "FU MRI", "Pt", "Sex", "MSA", "Age (ys)", TIMING,
    STIR, "ΔSTIR", T1, "ΔT1", MRC, "CK onset/first MRI/FU end (UI/L)",
    "No. of treatments", "IVIG/delay (mo)", "Disease outcome", "Clinical outcome",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def nas_path(variable):
    value = os.environ.get(variable)
    require(value and value.strip(), f"{variable} must specify a path on the mounted NAS")
    path = Path(value).resolve()
    require(path.is_relative_to(NAS), f"{variable} resolves outside {NAS}")
    return path


def cells(row, tag):
    require(all(c.tag == tag and c.get("rowspan", "1") == c.get("colspan", "1") == "1"
                for c in row), "Unexpected Table 1 cell layout")
    return ["".join(c.itertext()) for c in row]


def numbers(raw, field, count, maximum=None, allow_missing=False):
    parts = raw[field].split("/")
    context = f"{raw['Pt']} {field}"
    require(len(parts) == count, f"{context}: expected {count} displayed value(s)")
    values = []
    for token in parts:
        if allow_missing and token == "n.a":
            values.append(None)
            continue
        require(re.fullmatch(r"[0-9]+", token), f"{context}: invalid numeric cell")
        value = int(token)
        require(maximum is None or value <= maximum, f"{context}: outside score range")
        values.append(value)
    return values


def measurement(values):
    first = values[0]
    last = values[1] if len(values) == 2 else None
    delta = last - first if first is not None and last is not None else None
    direction = None
    if delta is not None:
        direction = "rise" if delta > 0 else "fall" if delta < 0 else "tie"
    return {"first": first, "last": last, "change": delta, "direction": direction}


def patient(raw, treatment, group, fu):
    pt = raw["Pt"]
    require(re.fullmatch(r"P[1-9][0-9]*", pt), f"Invalid patient ID {pt!r}")
    number = int(pt[1:])
    expected_group = "Early-BT" if number <= 11 else "Early-WT" if number <= 15 else "Late"
    require(group == expected_group and treatment == GROUPS[group], f"{pt}: stage mismatch")
    require(fu in {"Yes", "No"}, f"{pt}: missing follow-up MRI group")
    repeat = fu == "Yes"
    require(repeat == (number in REPEAT), f"{pt}: repeat roster mismatch")
    n_scans = 2 if repeat else 1
    mrc = measurement(numbers(raw, MRC, 2, 60))
    stir = measurement(numbers(raw, STIR, n_scans, 100, allow_missing=not repeat))
    t1 = measurement(numbers(raw, T1, n_scans, 312, allow_missing=not repeat))
    months = numbers(raw, TIMING, n_scans)
    interval = months[1] if repeat else None
    require(interval is None or interval > 0, f"{pt}: invalid interscan interval")
    flags = []
    for label, score in (("STIR", stir), ("T1", t1)):
        if score["first"] is None:
            flags.append(f"{label} baseline unavailable; retained as unknown in the bounds.")
    if interval is not None and not 4 <= interval <= 30:
        flags.append("Printed interval outside the article's 4–30 month range; true interval uncertain.")
    if number == 22 and (raw["MSA"], raw["Age (ys)"]) == ("M", "–"):
        age = antibody = None
        flags.append("Ambiguous source cells: MSA prints M and age prints a dash. Both unclassified.")
    else:
        age, = numbers(raw, "Age (ys)", 1)
        antibody = raw["MSA"]
        require(antibody in {"HMGCR", "SRP", "–"}, f"{pt}: unrecognized antibody label")

    # The eight single scans have observed clinical pairs. Unknown MRI baselines
    # can take a compatible value. A known floor or ceiling can rule the event out.
    exclusions = []
    if mrc["change"] <= 0:
        exclusions.append("No recorded MRC gain")
    if stir["first"] == 0:
        exclusions.append("Baseline STIR is at its floor (0%)")
    if t1["first"] == 312:
        exclusions.append("Baseline T1 is at its ceiling (312)")
    event = None
    if repeat:
        event = (mrc["direction"], stir["direction"], t1["direction"]) == ("rise", "fall", "rise")
    possible = event if repeat else not exclusions
    return {
        "patient": pt, "raw_table_1": raw, "treatment": treatment, "group": group,
        "repeat_mri": repeat, "previously_examined": number in PRIOR,
        "listed_age_years": age, "antibody_label": antibody,
        "months_from_onset": months[0], "printed_interscan_months": interval,
        "source_flags": flags, "mrc": mrc, "stir": stir, "t1": t1,
        "triple": event, "all_22_lower": int(event is True), "all_22_upper": int(possible),
        "nonrepeater_exclusion_reasons": None if repeat else exclusions,
    }


def read_table(data):
    root = ET.fromstring(data)
    versions = root.findall('./front/article-meta/article-id[@pub-id-type="pmcid-ver"]')
    require([v.text for v in versions] == ["PMC9886642.1"], "Wrong article version")
    tables = [w for w in root.findall(".//table-wrap") if w.findtext("label") == "Table 1"]
    require(len(tables) == 1 and tables[0].get("id") == "Tab1", "Ambiguous Table 1 identity")
    header, = tables[0].findall("./table/thead/tr")
    names = [" ".join(name.split()) for name in cells(header, "th")]
    require(len(names) == len(HEADERS) and set(names) == HEADERS, "Invalid Table 1 column names")
    patients = {}
    treatment = group = fu = None
    for row in tables[0].findall("./table/tbody/tr"):
        values = cells(row, "td")
        require(len(values) == len(names), "Wrong Table 1 row width")
        raw = dict(zip(names, values))
        if not raw["Pt"]:
            used = {key for key, value in raw.items() if value}
            if used == {"Treatment"} and raw["Treatment"] in GROUPS.values():
                treatment, group, fu = raw["Treatment"], None, None
            elif used == {"Group"} and raw["Group"] in GROUPS and GROUPS[raw["Group"]] == treatment:
                group, fu = raw["Group"], None
            else:
                raise ValueError("Ambiguous Table 1 section row")
            continue
        require(not raw["Treatment"] and not raw["Group"], "Ambiguous patient group key")
        fu = raw["FU MRI"] or fu
        p = patient(raw, treatment, group, fu)
        require(p["patient"] not in patients, f"Duplicate {p['patient']}")
        patients[p["patient"]] = p
    ids = [f"P{i}" for i in range(1, 23)]
    require(set(patients) == set(ids), "Expected exactly P1 through P22")
    return [patients[pt] for pt in ids]


def proportion(k, n):
    return {"count": k, "denominator": n, "fraction": k / n if n else None}


def triples(rows):
    return proportion(sum(p["triple"] for p in rows), len(rows))


def breakdown(rows):
    def by(classify, levels):
        return {label: triples([p for p in rows if classify(p) == label]) for label in levels}

    signs = Counter(tuple(p[key]["direction"] for key in ("mrc", "stir", "t1")) for p in rows)
    return {
        "joint_directions": [
            {"mrc": m, "stir": s, "t1": t, **proportion(k, len(rows))}
            for (m, s, t), k in sorted(signs.items())
        ],
        "component_directions": {
            key: {d: proportion(sum(p[key]["direction"] == d for p in rows), len(rows))
                  for d in ("rise", "tie", "fall")} for key in ("mrc", "stir", "t1")
        },
        "by_first_scan_stage": by(lambda p: p["group"], GROUPS),
        "by_printed_antibody": by(lambda p: p["antibody_label"], ("HMGCR", "SRP", "–")),
        "by_listed_age": by(lambda p: "65+" if p["listed_age_years"] >= 65 else "<65", ("<65", "65+")),
        "by_baseline_stir": by(lambda p: "floor" if p["stir"]["first"] == 0 else "above_floor",
                               ("floor", "above_floor")),
        "by_baseline_mrc": by(lambda p: "60" if p["mrc"]["first"] == 60 else "<60", ("<60", "60")),
        "by_final_mrc": by(lambda p: "60" if p["mrc"]["last"] == 60 else "<60", ("<60", "60")),
    }


def agreement(rows):
    rules = {
        "stir_fall": lambda p: p["stir"]["change"] < 0,
        "no_t1_increase": lambda p: p["t1"]["change"] <= 0,
        "always_gain": lambda p: True,
        "always_no_gain": lambda p: False,
    }
    scores = {}
    for name, predict in rules.items():
        ct = Counter((p["mrc"]["change"] > 0, predict(p)) for p in rows)
        tp, tn = ct[True, True], ct[False, False]
        scores[name] = {
            "correct": proportion(tp + tn, len(rows)), "true_positive": tp, "true_negative": tn,
            "false_positive": ct[False, True], "false_negative": ct[True, False],
        }
    best = max(scores[k]["correct"]["count"] for k in ("always_gain", "always_no_gain"))
    for name in ("stir_fall", "no_t1_increase"):
        k = scores[name]["correct"]["count"]
        scores[name]["accuracy_difference_percentage_points"] = {
            label: 100 * (k - other) / len(rows)
            for label, other in (("vs_always_gain", scores["always_gain"]["correct"]["count"]),
                                 ("vs_always_no_gain", scores["always_no_gain"]["correct"]["count"]),
                                 ("vs_better_constant", best))
        }
    return scores


def analyze(patients):
    repeat = [p for p in patients if p["repeat_mri"]]
    single = [p for p in patients if not p["repeat_mri"]]
    prior = [p for p in repeat if p["previously_examined"]]
    new = [p for p in repeat if not p["previously_examined"]]
    require((len(repeat), len(new), len(prior), len(single)) == (14, 10, 4, 8), "Wrong denominators")
    primary = triples(new)
    k, n = primary["count"], primary["denominator"]
    # Equal-tailed 95% Clopper–Pearson interval from beta quantiles; no test.
    primary["hypothetical_iid_95pct_clopper_pearson"] = [
        0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    ]
    primary["registered_threshold_met"] = k >= 2
    primary["finite_prediction"] = "supported" if k >= 2 else "refuted"
    primary["patient_ids"] = [p["patient"] for p in new]
    observed = triples(repeat)
    lower = sum(p["all_22_lower"] for p in patients)
    upper = sum(p["all_22_upper"] for p in patients)
    leave_one_out = {}
    for omitted in repeat:
        kept = [p for p in repeat if p["patient"] != omitted["patient"]]
        leave_one_out[omitted["patient"]] = {
            "all_repeaters": triples(kept),
            "additional_repeaters": triples([p for p in kept if not p["previously_examined"]]),
            "mrc_gain_agreement": agreement(kept),
        }
    return {
        "version": "1.0.0", "experiment_id": "exp_186_fionda", "hypothesis": "H186A",
        "registration": "ba67181", "status": "completed",
        "summary": (f"{k}/{n} additional repeaters had higher MRC, lower STIR and higher T1. "
                    f"The registered two-patient threshold was {'' if k >= 2 else 'not '}met. "
                    f"Among all repeaters the count was {observed['count']}/14. "
                    f"The compatible count across all 22 is {lower} to {upper}."),
        "interpretable": ("The count is exact for these released records. The interval assumes "
                          "independent, equal-probability sampling. The ten additional patients "
                          "belong to the same retrospective cohort. Reader repeatability and "
                          "clinically important score changes are unknown."),
        "units": {"mrc": "MRC-60 points", "stir": "lower-body percentage points",
                  "t1": "lower-body ordinal score points", "change": "last minus first"},
        "primary": primary, "all_repeaters": observed, "previously_examined": triples(prior),
        "all_22_at_clinical_followup": {
            "lower": proportion(lower, len(patients)), "upper": proportion(upper, len(patients)),
            "without_repeat_mri": proportion(len(single), len(patients)),
            "without_repeat_mri_ids": [p["patient"] for p in single],
            "possible_among_without_repeat_mri": proportion(upper - lower, len(single)),
            "possible_additional_cases": [p["patient"] for p in single if p["all_22_upper"]],
            "ruled_out_without_repeat_mri": [p["patient"] for p in single if not p["all_22_upper"]],
            "basis": ("Missing MRI follow-ups may attain either direction if a baseline permits it. "
                      "A recorded MRC non-gain, baseline STIR of 0 or baseline T1 of 312 rules "
                      "out the triple. A missing MRI baseline can take a compatible value."),
        },
        "diagnostics": {"all_repeaters": breakdown(repeat), "additional_repeaters": breakdown(new),
                        "previously_examined": breakdown(prior)},
        "agreement_with_recorded_mrc_gain": agreement(repeat),
        "leave_one_repeater_out": leave_one_out,
        "timing": {"article_interval_range_months": [4, 30],
                   "P20_printed_interval_months": next(p["printed_interscan_months"] for p in repeat
                                                       if p["patient"] == "P20"),
                   "P20_omission": "See leave_one_repeater_out.P20. No changes are annualized."},
        "patients": patients,
    }


def main():
    require(NAS.is_mount(), f"Required NAS is not mounted at {NAS}")
    source = nas_path("FIONDA186_SOURCE")
    output = nas_path("FIONDA186_OUTPUT")
    data = source.read_bytes()
    require(hashlib.sha256(data).hexdigest() == DIGEST, "Registered source SHA-256 mismatch")
    result = analyze(read_table(data))
    destination = output / "results.json"
    result["source"] = {"article": "PMC9886642.1, Table 1", "doi": "10.1007/s00415-022-11447-7",
                        "path": str(source), "sha256": DIGEST}
    result["environment"] = {
        "python": platform.python_version(), "scipy": scipy.__version__, "platform": platform.platform(),
        "command": shlex.join(sys.orig_argv), "compute": "local CPU", "gpu": "unused",
        "cuda": "unused", "seeds": [], "execution": "deterministic finite enumeration",
        "results_path": str(destination),
    }
    payload = json.dumps({"exp_186_fionda": result}, indent=2, ensure_ascii=False, allow_nan=False)
    output.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=output, prefix=".results-", delete=False,
                                      mode="w", encoding="utf-8")
    path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(payload + "\n")
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
