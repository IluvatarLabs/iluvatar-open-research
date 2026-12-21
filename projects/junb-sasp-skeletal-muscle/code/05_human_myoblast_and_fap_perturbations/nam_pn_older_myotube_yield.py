"""exp_132_myotube_yield, registered in batch_132/{brief.md,design.yaml}."""
import hashlib
import io
import json
import os
import platform
import shlex
import statistics
import sys
import tempfile
import zipfile
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import openpyxl
import yaml

BATCH = Path(__file__).resolve().parent
EXP = "exp_132_myotube_yield"
YIELDS = ("nuclei", "area")
DESIGN_SHA = "75c5444773dff217b7928e85e73d2a029957bbaa91203cd2a3b71bb3a03c0fba"
# Recorded in the pinned batch 131 results' provenance.script_sha256.
READER_SHA = "119f24559c5c0581fcd36cd9828577668b87d3b315a1b44938875474b56bbe52"


def pinned(path, digest):
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {digest}")
    return data


def status(records):
    states = {record["status"] for record in records}
    return next((s for s in ("invalid", "incomplete") if s in states), "complete")


def nas_path(path, reader):
    real = path.resolve()
    if not real.is_relative_to(reader.NAS):
        raise SystemExit(f"REFUSED: {path} resolves outside {reader.NAS}: {real}")
    # A missing input has a reportable status, but its nearest existing ancestor
    # must still be on the registered filesystem.
    ancestor = next(p for p in (real, *real.parents) if p.exists())
    reader.under_nas(ancestor, str(path))
    return real


def measure_panel(reader, ws, cells, layout, spec):
    arms, means, deleted = {}, {}, {}
    vehicle, treated, nv, nt = spec["columns"]
    for cond, col, count in zip(reader.CONDITIONS, (vehicle, treated), (nv, nt)):
        header = reader.check_header(ws, layout[cond], col, spec["age"], cond)
        obs, formulas = reader.read_column(ws, cells, col)
        if len(obs) != count:
            raise reader.ValidationError(f"{ws.title} {col}: {len(obs)} entries, expected {count}")
        xs = [x for _, _, x in obs]
        total = sum(xs)
        means[cond] = total / count
        arms[cond] = {"column": col, "header": header, "n": count, "mean": reader.q(means[cond]),
                      "sample_sd": statistics.stdev(xs), "cached_formula_cells": formulas,
                      "source_cells": [ref for ref, _, _ in obs]}
        # Removing the largest/smallest entry gives the smallest/largest remaining mean.
        deleted[cond] = ((total - max(xs)) / (count - 1), (total - min(xs)) / (count - 1))
    v, t = reader.CONDITIONS
    if means[v] <= 0:
        raise reader.ValidationError(f"{ws.title} {vehicle}: nonpositive vehicle mean")
    diff = means[t] - means[v]
    pct = 100 * diff / means[v]
    result = {"status": "complete", "arms": arms, "difference_treated_minus_vehicle": reader.q(diff),
              "percent_change_vs_own_vehicle": reader.q(pct)}
    bounds = None
    if deleted[v][0] > 0:
        # With nonnegative observations, the ratio is monotone in its numerator
        # and antitone in its positive denominator. The two arms vary independently.
        bounds = (100 * (deleted[t][0] / deleted[v][1] - 1),
                  100 * (deleted[t][1] / deleted[v][0] - 1))
        result["deletion_range_pct"] = {"status": "complete", "arm_pairs": nv * nt,
                                       "min": reader.q(bounds[0]), "max": reader.q(bounds[1])}
    else:
        result["deletion_range_pct"] = {"status": "invalid", "reason": "zero vehicle mean after deletion"}
    return result, pct, bounds


def archive_percent(archive, donor, endpoint, reader):
    record = archive["primary"]["donors"][donor][endpoint]
    v, t = (Fraction(record["arms"][arm]["mean"]["exact"]) for arm in reader.CONDITIONS)
    reported = Fraction(record["percent_change_vs_own_vehicle"]["exact"])
    if v <= 0 or reported != 100 * (t / v - 1):
        raise reader.ValidationError(f"archival {donor} {endpoint}: percent incompatible with arm means")
    return reported


def read_panels(values, design, donors, metrics, reader):
    with closing(openpyxl.load_workbook(io.BytesIO(values), read_only=True, data_only=True)) as roster, \
            closing(openpyxl.load_workbook(io.BytesIO(values), data_only=True)) as wb, \
            zipfile.ZipFile(io.BytesIO(values)) as source:
        for ep, name in design["sheets"].items():
            if name not in roster.sheetnames:
                for donor in donors.values():
                    donor["panels"][ep] = {"status": "incomplete", "reason": f"missing worksheet {name}"}
                continue
            ws = wb[name]
            try:
                cells = reader.xml_cells(source, roster[name]._worksheet_path)
                # S6 L, M and N all use the S6 fusion layout (A1 vehicle, G1 NAM/PN).
                layout = reader.sheet_layout(ws, "fusion")
            except reader.ValidationError as exc:
                for donor in donors.values():
                    donor["panels"][ep] = {"status": "invalid", "reason": str(exc)}
                continue
            for line, donor in donors.items():
                try:
                    panel, pct, bounds = measure_panel(reader, ws, cells, layout, design["mapping"][line])
                    metrics[line][ep] = (pct, bounds)
                except reader.ValidationError as exc:
                    panel = {"status": "invalid", "reason": str(exc)}
                donor["panels"][ep] = panel


def comparisons(line, donor, metrics, archive, prior_status, tol, reader):
    archived = {}
    for ep in (("fusion", "MYOD") if line == "F" else ("fusion",)):
        if archive is None:
            archived[ep] = prior_status
            continue
        try:
            archived[ep] = {"status": "complete", "pct": reader.q(archive_percent(archive, line, ep, reader))}
        except KeyError as exc:
            archived[ep] = {"status": "incomplete", "reason": f"missing archival field {exc}"}
        except (reader.ValidationError, ValueError, ZeroDivisionError, TypeError) as exc:
            archived[ep] = {"status": "invalid", "reason": str(exc)}
    donor["archive"] = archived
    panels = donor["panels"]
    readback = {"status": status([panels["fusion"], archived["fusion"]])}
    if readback["status"] == "complete":
        delta = metrics["fusion"][0] - Fraction(archived["fusion"]["pct"]["exact"])
        readback.update(delta_pp=reader.q(delta), tolerance_pp=reader.q(tol))
        if abs(delta) > tol:
            readback.update(status="invalid", reason="fusion readback exceeds registered tolerance")
    donor["fusion_readback"] = readback
    joint = donor["comparisons"] = {}
    if line == "F":
        donor["MYOD_benchmark"] = {}
    for ep in YIELDS:
        if line == "F":
            comparator = archived["MYOD"]
            secondary = {"status": status([panels[ep], comparator])}
            if secondary["status"] == "complete":
                gap = metrics[ep][0] - Fraction(comparator["pct"]["exact"])
                secondary.update(gap_pp=reader.q(gap), reaches_reference=gap >= 0)
            donor["MYOD_benchmark"][ep] = secondary
        entry = joint[ep] = {"status": status([panels[ep], readback])}
        if entry["status"] != "complete":
            continue
        y, ybounds = metrics[ep]
        n, nbounds = metrics["fusion"]
        threshold = max(0, n)
        entry.update(gap_vs_fusion_pp=reader.q(y - n), threshold_pct=reader.q(threshold),
                     margin_pp=reader.q(y - threshold), clears_threshold=y > threshold)
        if ybounds is None or nbounds is None:
            entry["independent_deletion_margin_pp"] = {"status": "invalid", "reason": "undefined deletion ratio"}
        else:
            low, high = ybounds[0] - max(0, nbounds[1]), ybounds[1] - max(0, nbounds[0])
            call = ("certified_exceedance" if low > 0 else
                    "certified_nonexceedance" if high <= 0 else "uncertified")
            entry["independent_deletion_margin_pp"] = {"status": "complete", "lower": reader.q(low),
                                                      "upper": reader.q(high), "classification": call}
    donor["joint_status"] = status(joint.values())
    if donor["joint_status"] == "complete":
        passed = [ep for ep in YIELDS if joint[ep]["clears_threshold"]]
        donor["call"] = {0: "neither", 1: "one", 2: "both"}[len(passed)]
        donor["endpoints_clearing_threshold"] = passed
    else:
        donor["call"] = "uninterpretable"


def atomic_json(path, obj):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, allow_nan=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    reader_path = BATCH.parent / "batch_131" / "measure.py"
    reader = ModuleType("registered_batch_131_reader")
    reader.__file__ = str(reader_path)
    exec(compile(pinned(reader_path, READER_SHA), str(reader_path), "exec"), vars(reader))
    reader.require_nas()
    production = nas_path(BATCH / "storage/production", reader)
    if Path(os.environ.get("CLAUDE_PROJECT_DIR", "")).resolve() != production:
        raise SystemExit("REFUSED: CLAUDE_PROJECT_DIR must resolve to batch_132/storage/production")
    output = production / "experiments/batch_132/results.json"
    if nas_path(output, reader) != output or not output.parent.is_dir():
        raise SystemExit(f"REFUSED: invalid registered output location {output}")
    design = yaml.safe_load(pinned(BATCH / "design.yaml", DESIGN_SHA))["experiments"][0]
    inputs, content = {}, {}
    for key, (rel, expected) in design["inputs"].items():
        path = nas_path(BATCH / rel, reader)
        entry = inputs[key] = {"path": str(path), "registered_sha256": expected}
        try:
            data = path.read_bytes()
            actual = hashlib.sha256(data).hexdigest()
        except FileNotFoundError:
            entry.update(status="incomplete", reason="missing registered input")
            continue
        entry["sha256"] = actual
        if actual != expected:
            entry.update(status="invalid", reason="digest mismatch")
        else:
            entry["status"] = "complete"
            if key in ("values", "prior"):
                content[key] = data

    core_status = status(inputs[k] for k in ("values", "donors", "supplement"))
    donors = {d: {"age": spec["age"], "panels": {}} for d, spec in design["mapping"].items()}
    metrics = {d: {} for d in donors}
    if core_status == "complete":
        read_panels(content["values"], design, donors, metrics, reader)
    else:
        for donor in donors.values():
            donor["panels"] = {ep: {"status": core_status, "reason": "see registered source checks"}
                               for ep in design["sheets"]}

    archive = None
    prior_status = inputs["prior"]
    if "prior" in content:
        prior = json.loads(content["prior"])["exp_131_donor_fusion"]
        same_sources = all(prior["provenance"]["inputs"][k]["sha256"] == inputs[k]["registered_sha256"]
                           for k in ("values", "donors", "supplement"))
        if prior["status"] == "complete" and same_sources:
            archive = prior
        else:
            prior_status = {"status": "invalid", "reason": "prior not complete or sources differ"}
    for line, donor in donors.items():
        comparisons(line, donor, metrics[line], archive, prior_status,
                    Fraction(str(design["fusion_readback_tolerance_pp"])), reader)
    pairs = [(d, ep, row) for d, donor in donors.items() for ep, row in donor["comparisons"].items()]
    primary_status = status(row for _, _, row in pairs)
    failures = [[d, ep] for d, ep, row in pairs if row.get("clears_threshold") is False]
    primary = {"status": primary_status, "outcome": "uninterpretable",
               "observed_nonexceedances": failures, "registered_rule": design["decision"]}
    if primary_status == "complete":
        margins = [Fraction(row["margin_pp"]["exact"]) for _, _, row in pairs]
        minimum = min(margins)
        primary.update(outcome="refuted" if failures else "supported", minimum_margin_pp=reader.q(minimum),
                       minimum_margin_at=[[d, ep] for (d, ep, _), m in zip(pairs, margins) if m == minimum])
        intervals = [row["independent_deletion_margin_pp"] for _, _, row in pairs]
        influence = primary["independent_deletion"] = {"status": status(intervals)}
        if influence["status"] == "complete":
            calls = {interval["classification"] for interval in intervals}
            if "certified_nonexceedance" in calls:
                influence["outcome"] = "certified_refutation"
            elif calls == {"certified_exceedance"}:
                influence["outcome"] = "certified_support"
            else:
                influence["outcome"] = "uncertified"
    audits = [primary, *donors["F"]["MYOD_benchmark"].values()]
    audits.extend(row["deletion_range_pct"] for donor in donors.values()
                  for row in donor["panels"].values() if row["status"] == "complete")
    result = {"status": status(audits), "hypothesis": design["hypothesis"], "pursuit": design["pursuit"],
              "unit": design["unit"], "donors": donors, "primary": primary,
              "units": "Each panel uses its own normalized young-vehicle scale. Gaps and margins are percentage points of own-vehicle change.",
              "influence": "Independent single deletions per arm and panel give outer bounds; well matching and population intervals are unavailable.",
              "provenance": {"registration": "ad5e35a", "design_sha256": DESIGN_SHA, "reader_sha256": READER_SHA,
                             "script_sha256": reader.sha256(__file__), "sheets": design["sheets"], "inputs": inputs,
                             "output": str(output), "python": sys.version, "platform": platform.platform(),
                             "openpyxl": openpyxl.__version__, "pyyaml": yaml.__version__,
                             "runs": design["runs"], "seeds": design["seeds"], "gpu": "unused", "cuda": "unused",
                             "worker_command": shlex.join([sys.executable, *sys.argv]),
                             "registered_dispatch": f"CLAUDE_PROJECT_DIR={shlex.quote(str(production))} python3 tools/dispatch.py run experiments/batch_132/measure.py --cpu 1 --output-dir experiments/batch_132/storage/production/experiments/batch_132"}}
    atomic_json(output, {EXP: result})
    print(f"{EXP}: {result['status']}; {output}")
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
