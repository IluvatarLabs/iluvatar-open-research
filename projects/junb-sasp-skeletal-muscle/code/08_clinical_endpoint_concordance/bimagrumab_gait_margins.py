"""Iteration 169 gait margins (experiments/batch_169/brief.md, CONTINUOUS SENSITIVITY).

The code reads the registered 700 mg minus placebo adjusted gait-speed contrasts from two
ClinicalTrials.gov results snapshots. It keeps the two trials and populations separate.
It moves each printed upper 95% limit outward by half of its last printed digit.
It also reports descriptive community-weight mixtures. It does not pool the trials or
recompute anything from the arm rows. Each two-sided upper limit is a 97.5% one-sided bound.
By Bonferroni, both bounds hold together with at least 95% coverage under the trial models,
so the weighted envelope bounds every mixture.
"""
import json
import pathlib
import re
from decimal import Decimal

ACTIVE_TITLES = {"BYM338 700 mg", "Bimagrumab 700 mg"}
UNITS = {"m/sec", "meters per second"}
REFERENCES = (Decimal("0.05"), Decimal("0.10"))  # m/s reference values motivated by Perera 2006
COMMUNITY_WEIGHTS = (Decimal("0"), Decimal("0.5"), Decimal("1"))
# name: (snapshot, week, observed-visit class title, registered signed contrast, overall analyzed n active/placebo)
TRIALS = {
    "community": ("NCT02333331.json", 25, "Week 25", Decimal("0.03"), None),
    "hip_fracture": ("NCT02152761.json", 24, None, Decimal("-0.071"), (75, 72)),
}


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _one(items, what):
    items = list(items)
    _need(len(items) == 1, f"{what}: expected exactly one, found {len(items)}")
    return items[0]


def _printed(value):
    _need(isinstance(value, str), f"expected a printed string, got {value!r}")
    return Decimal(value)


def _text(d):
    return format(d, "f")


def _below(upper):
    # Strict inequality, as the decision rule requires.
    return {_text(r): upper < r for r in REFERENCES}


def _counts(denoms, ids):
    by_group = {c["groupId"]: int(c["value"]) for c in denoms[0]["counts"]}
    return {arm: by_group[gid] for arm, gid in ids.items()}


def _trial(path, week, visit, expected, analyzed_expected):
    doc = json.loads(path.read_text(encoding="utf-8"))
    measures = doc["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"]
    m = _one((o for o in measures if "Gait Speed" in o["title"]), f"{path.name} gait measure")
    when = f"{m['title']} {m.get('timeFrame', '')}"
    _need(re.search(rf"\bweek\s*{week}\b", when, re.I), f"{path.name}: week {week} not in {when!r}")
    _need(m["unitOfMeasure"] in UNITS, f"{path.name}: unit {m['unitOfMeasure']!r}")
    # Group ids change between endpoints in the registry, so map them within this measure only.
    groups = {
        "active": _one((g for g in m["groups"] if g["title"] in ACTIVE_TITLES), f"{path.name} 700 mg arm"),
        "placebo": _one((g for g in m["groups"] if g["title"] == "Placebo"), f"{path.name} placebo arm"),
    }
    ids = {arm: g["id"] for arm, g in groups.items()}
    a = _one(
        (x for x in m["analyses"] if set(x.get("groupIds", ())) == set(ids.values())),
        f"{path.name} 700 mg vs placebo analysis",
    )
    _need(a["groupIds"] == [ids["active"], ids["placebo"]], f"{path.name}: group order {a['groupIds']}")
    _need(
        (a["ciPctValue"], a["ciNumSides"]) == ("95", "TWO_SIDED"),
        f"{path.name}: CI {a['ciPctValue']} {a['ciNumSides']}",
    )
    point, lower, upper = (_printed(a[k]) for k in ("paramValue", "ciLowerLimit", "ciUpperLimit"))
    # Matching the registered sign confirms the active-minus-placebo orientation.
    _need(point == expected, f"{path.name}: signed contrast {point} != {expected}")
    _need(lower <= point <= upper, f"{path.name}: {point} outside [{lower}, {upper}]")
    unit = Decimal(1).scaleb(upper.as_tuple().exponent)  # value of the last printed digit
    adjusted = upper + unit / 2  # largest unrounded value that prints as this upper limit
    analyzed = _counts(m["denoms"], ids)
    if analyzed_expected is not None:
        _need((analyzed["active"], analyzed["placebo"]) == analyzed_expected, f"{path.name}: analyzed n {analyzed}")
    observed = None
    if visit is not None:
        cls = _one((c for c in m.get("classes", ()) if c.get("title") == visit), f"{path.name} {visit} class")
        observed = _counts(cls["denoms"], ids)
        _need(all(observed[k] <= analyzed[k] for k in ids), f"{path.name}: observed {observed} > analyzed {analyzed}")
    return {
        "nct_id": path.stem,
        "measure_title": m["title"],
        "time_frame": m.get("timeFrame"),
        "unit": m["unitOfMeasure"],
        "arms": {arm: {"id": g["id"], "title": g["title"]} for arm, g in groups.items()},
        "analysis_group_ids": a["groupIds"],
        "param_type": a.get("paramType"),
        "statistical_method": a.get("statisticalMethod"),
        "point_m_per_s": a["paramValue"],
        "ci95_lower_m_per_s": a["ciLowerLimit"],
        "ci95_upper_m_per_s": a["ciUpperLimit"],
        "upper_last_digit_m_per_s": _text(unit),
        "upper_adjusted_m_per_s": _text(adjusted),
        "raw_upper_below": _below(upper),
        "adjusted_upper_below": _below(adjusted),
        "overall_analyzed_n": analyzed,
        "observed_visit": visit,
        "observed_at_visit_n": observed,
    }, point, adjusted


def measure(sources: pathlib.Path) -> dict:
    trials, point, upper = {}, {}, {}
    for name, (snapshot, *spec) in TRIALS.items():
        trials[name], point[name], upper[name] = _trial(sources / snapshot, *spec)
    mixtures = {
        _text(w): {
            "point_m_per_s": _text(w * point["community"] + (1 - w) * point["hip_fracture"]),
            "upper_envelope_m_per_s": _text(w * upper["community"] + (1 - w) * upper["hip_fracture"]),
        }
        for w in COMMUNITY_WEIGHTS
    }
    # The envelope is linear in w, so its maximum over w in [0, 1] falls at an endpoint.
    top = max(upper.values())
    return {
        "trials": trials,
        "mixture_by_community_weight": mixtures,
        "max_upper_envelope_over_all_weights": {"m_per_s": _text(top), "below": _below(top)},
    }
