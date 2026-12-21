"""H165B: outer count interval for the recorded joint response in the released Vienna file (iteration 165).
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from measure import (ARMS, CRITERIA, ID, NAS, TREATED, VISIT, check_fields, check_roster, classify, digest,
                     native, person_frame, read, secondary, sppb_agreement, statuses, summarize, valid_positive)

HERE = Path(__file__).resolve().parent
RECEIPT_SHA256 = "7dc9803ce8e1f980ddfc2a0afe3b964a684ffbe215808676ce88ba35b44ece4e"
ORDER = ["forward_supported", "reverse_supported", "mixed_evidence", "no_discriminating_anchor"]
VERDICT = {"positive": "strict majority established under every admitted interpretation",
           "negative": "strict majority excluded", "inconclusive": "unresolved"}
ORDER_RULE = ("An anchor informs when the visit-2 repeated baseline and both measured visits are valid and positive, "
              "the measured visits differ, and the repeated value agrees with exactly one (weight within the "
              "registered tolerance; IL-6 and mass at display precision). Forward: a visit-1-only match and no "
              "visit-2-only match; reverse is the converse; mixed has both. Interpretable only if every arm has "
              "forward-supported people and fewer reverse- than forward-supported people.")
ENVELOPE_NOTE = ("Per person, a component is met only if favorable under every admitted interpretation (either SPPB "
                 "total used at both visits; display or full precision; IL-6 at 2.0 on both visits unknown) and "
                 "failed only if unfavorable under all; missing or invalid values are unknown. People without "
                 "forward-supported visit order are unknown on every component. Joint met needs all three met; "
                 "joint possible needs none failed. Counts sum person-level bounds; possible = met + unknown.")
NOMINAL_NOTE = ("One common policy for everyone, release visit labels as recorded, no visit-order qualification; "
                "IL-6 at 2.0 on both visits counts as stable. Descriptive only.")


def guard_storage(relative):
    """Archival analysis module."""
    stage = (HERE / "storage" / "release").resolve(strict=True)
    output = (HERE / relative).resolve()
    mounts = subprocess.check_output(["findmnt", "-rnT", str(stage), "-o", "TARGET,FSTYPE"], text=True).splitlines()
    if (f"{NAS} cifs" not in mounts or not stage.is_relative_to(NAS)
            or Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve() != stage or not output.is_relative_to(stage)):
        raise RuntimeError("The release stage must be on the mounted CIFS share and hold CLAUDE_PROJECT_DIR and output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def agree(a, b, decimals, tolerance):
    return (a - b).abs() <= tolerance if decimals is None else a.round(decimals) == b.round(decimals)


def orientation(base, follow, arm, design, m):
    decimals = {"weight": None, m["mass"]: m["mass_decimals"], m["il6"]: m["il6_decimals"]}
    first = second = pd.Series(0, index=base.index)
    for field, anchor in design["orientation_anchors"].items():
        d, tol = decimals[field], design["weight_tolerance"]
        repeated, one, two = (valid_positive(x) for x in (follow[anchor], base[field], follow[field]))
        to_one, to_two = agree(repeated, one, d, tol), agree(repeated, two, d, tol)
        informative = (repeated.notna() & one.notna() & two.notna() & ~agree(one, two, d, tol) & (to_one != to_two))
        first, second = first + (informative & to_one), second + (informative & to_two)
    kind = pd.Series(np.select([(first > 0) & (second == 0), (second > 0) & (first == 0), (first > 0) & (second > 0)],
                               ORDER[:3], ORDER[3]), index=base.index)
    counts = {label: {k: int((kind[arm == a] == k).sum()) for k in ORDER} for a, label in ARMS.items()}
    usable = all(c["forward_supported"] > 0 and c["reverse_supported"] < c["forward_supported"]
                 for c in counts.values())
    return kind == "forward_supported", counts, usable


def envelope(p, fields, config, forward):
    """Tri-state per person: 1 favorable under every interpretation, 0 under none, NaN otherwise.

    Lower bounds count 1s and upper bounds count non-0s, so bounds cannot invert by construction."""
    frames = [statuses(p, f, config, display=d, floor_unknown=True) for f in fields for d in (True, False)]
    s = pd.DataFrame(index=p.index)
    for c in CRITERIA:
        values = pd.concat([f[c] for f in frames], axis=1)
        s[c] = np.where(values.eq(1).all(axis=1), 1.0, np.where(values.eq(0).all(axis=1), 0.0, np.nan))
    s.loc[~forward, CRITERIA] = np.nan
    known = s[CRITERIA]
    s["joint"] = np.where(known.eq(0).any(axis=1), 0.0, np.where(known.eq(1).all(axis=1), 1.0, np.nan))
    return s


def describe(s, alpha):
    out = summarize(s, alpha)
    out["percent_range"] = [100 * x for x in out["proportion_range"]]
    for c in out["components"].values():
        c["possible"] = c["met"] + c["unknown"]
    return out


def tables(s, p, alpha):
    return {label: describe(s[p["arm"] == arm], alpha) for arm, label in ARMS.items()}


def receipt(path, key, input_sha, recomputed):
    """Premises the release brief takes from the H165A receipt; recorded, not a gate."""
    h, observed = json.loads(path.read_text())[key], digest(path)
    checks = {
        "digest_matches_preflight_record": observed == RECEIPT_SHA256,
        "same_input_file": h["provenance"]["inputs_sha256"]["inflammation"] == input_sha,
        "h165a_uninterpretable_without_joint_counts": (
            h["primary"].keys() == {"classification", "reason"} and h["primary"]["classification"] == "uninterpretable"
            and h["sensitivities"]["status"] == h["assigned_arm"]["status"] == "not computed"),
        "sppb_total_disagreements_reproduced": h["qc"]["sppb_total_agreement"] == recomputed,
    }
    return {"sha256": observed, "checks": checks, "all_hold": all(checks.values()), "sppb_total_agreement": recomputed}


def main():
    design = yaml.safe_load((HERE / "release_design.yaml").read_text())
    config = yaml.safe_load((HERE / design["base_config"]).read_text())
    output = guard_storage(design["output"])
    m, r, registered = config["measurement"], config["roster"], config["files"]["inflammation"]
    fields, anchors, exp = design["sppb_fields"], design["orientation_anchors"], design["experiments"][0]
    alpha = config["precision"]["alpha"]
    if ((design["input"], design["sha256"]) != (registered["path"], registered["sha256"])
            or fields != [m["sppb"], m["alternative"]]
            or design["arms"] != {"training": r["received_training"], "social_support": r["received_social"]}):
        raise RuntimeError("release_design.yaml disagrees with its base design")
    source = HERE / design["input"]
    if digest(source) != design["sha256"]:
        raise RuntimeError("Input digest mismatch for the Vienna release")
    v, meta = read(source, list(dict.fromkeys(
        [ID, VISIT, TREATED, *fields, m["mass"], m["il6"], *anchors, *anchors.values()])))
    qc = {"input_sha256": design["sha256"], "fields": check_fields(meta, m, r["visits"]), "roster": check_roster(v, r)}
    base = v[v[VISIT] == 1].set_index(ID)
    follow = v[v[VISIT] == 2].set_index(ID).reindex(base.index)
    p = person_frame(base, follow, m)
    forward, counts, usable = orientation(base, follow, p["arm"], design, m)
    record = {
        "status": "completed", "hypothesis": exp["hypothesis"], "outcome": exp["outcome"], "run_count": 1, "seeds": [],
        "input_checks": qc,
        "h165a_receipt": secondary(lambda: receipt(HERE / config["output"], config["experiments"][0]["id"],
                                                   design["sha256"], sppb_agreement(v, m, r["visits"]))),
        "visit_order": {"rule": ORDER_RULE, "by_arm": counts, "endpoint_interpretable": usable},
    }
    if not usable:
        reason = "visit-order qualification failed in at least one arm"
        record["conservative_envelope"] = {"classification": "uninterpretable", "reason": reason}
        record["nominal_release_labels"] = record["double_floor_unknown_sensitivity"] = {
            "status": "not computed", "reason": reason}
    else:
        env = envelope(p, fields, config, forward)
        arms = tables(env, p, alpha)
        record["conservative_envelope"] = {
            "classification": VERDICT[classify(arms["training"], design["minimum_joint_for_majority"])],
            "majority_threshold": design["minimum_joint_for_majority"], "note": ENVELOPE_NOTE,
            **arms, "whole_cohort": describe(env, alpha)}
        record["nominal_release_labels"] = secondary(lambda: {"note": NOMINAL_NOTE, **{
            f"{f}, {'display' if d else 'full'} precision": tables(statuses(p, f, config, display=d), p, alpha)
            for f in fields for d in (True, False)}})
        record["double_floor_unknown_sensitivity"] = secondary(lambda: {
            "note": "Nominal display-precision tables with IL-6 at 2.0 on both visits unknown.", **{
                f"{f}, display precision": tables(statuses(p, f, config, floor_unknown=True), p, alpha)
                for f in fields}})
    record["assigned_arm"] = {"status": "not computed", "reason": "H165A assigned-arm bounds stay not computed"}
    record["environment"] = {
        "python": platform.python_version(), "machine": platform.machine(), "device": "CPU only",
        **{name: version(name) for name in ("numpy", "pandas", "scipy", "PyYAML", "pyreadstat")},
        "command": [sys.executable, *sys.argv],
    }
    record["provenance"] = {"input_sha256": design["sha256"], "code_sha256": {path.name: digest(path) for path in (
        Path(__file__).resolve(), HERE / "measure.py", HERE / "release_design.yaml", HERE / "release_brief.md",
        HERE / design["base_config"])}}

    payload = json.dumps({exp["id"]: record}, indent=2, allow_nan=False, default=native) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as temp:
        temp.write(payload)
    Path(temp.name).replace(output)
    primary, held = record["conservative_envelope"], record["h165a_receipt"].get("all_hold")
    shown = (f"; training definite {primary['training']['definite_joint_successes']}, possible "
             f"{primary['training']['possible_joint_successes']} of {primary['training']['recipients']}"
             if "training" in primary else "")
    print(f"Collected {exp['id']}: {primary['classification']}{shown}; H165A receipt premises hold: {held}.")


if __name__ == "__main__":
    main()
