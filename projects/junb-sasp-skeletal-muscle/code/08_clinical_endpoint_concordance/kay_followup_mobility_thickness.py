"""Registered comparison of Kay mobility, strength and thickness (batch 180)."""

import hashlib
import itertools
import json
import os
import platform
import re
import resource
import runpy
import statistics
import sys
from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from fractions import Fraction
from importlib.metadata import version
from io import BytesIO
from pathlib import Path


BATCH = Path(__file__).resolve().parent
ROOT = BATCH.parents[1]
EXP = "exp_180_mobility"
REGISTRATION = "268e12150c7c6eb7134534a2d5240d87cdfcc972"
PINS = {
    "experiments/batch_180/brief.md": "a266ab592e8a589cb436196a9aca9f4f18cd10a52fde0b00018dd09889007c6b",
    "experiments/batch_180/design.yaml": "4bb90d604bc7785281178a35d2526af724a45e4d4c3ecb874c1f7e379359c38e",
    "experiments/batch_180/source.md": "683b092f68a700b9ea1ffb8234093a3c8f8ffd9ccb7ca6b33a7090f35fcc2d7b",
    "experiments/batch_179/measure.py": "8220f6dd30ade79b10582fd8f12b6499957059e751732759003e468a3b7b1465",
}
SOURCE = ROOT / "experiments/batch_179/storage/sources/Dataset.xlsx"
DIGEST = "08ec1bd99b1ee826cf9dfa4c82085f856ce99cc4d9e39153d7c2572fea6abd15"
# The order also identifies the bits in the three-endpoint gain tables.
BLOCKS = {
    "tug_s": (273, "TUG (s)", -1),
    "force_N": (243, "Strength (N)", 1),
    "thickness_mm": (363, "Muscle Thickness (mm)", 1),
}
BASES = ("pre1", "pre2")
VISITS = ("pre1", "pre2", "week1", "week8")
HEADERS = ("Subject", "Group", "Pre-training 1", "Pre-training 2", "Post-training", "8 weeks post-training")
PROXIES = ("force_N", "thickness_mm")
PRIOR = {"force_only": (2, 14, 16, 25, 27), "thickness_only": (1, 3, 4, 11, 23)}
ROSTER = {i: "ECCPF" if i <= 15 else "ECC" for i in range(1, 28)}
GROUPS = {"pooled": list(ROSTER), **{g: [i for i in ROSTER if ROSTER[i] == g] for g in ("ECCPF", "ECC")}}
LATE_MISSING = 24
CATEGORIES = ("ineligible", "missing_late", "neither", "tug_only", "proxy_only", "both")
ARMS = (*BLOCKS, "tug_retest", "joint_changes", *("pair_" + p for p in PROXIES), "prior_subgroups")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(out, record):
    path = out / "results.json"
    tmp = out / "results.tmp"
    payload = json.dumps({EXP: record}, indent=2, allow_nan=False) + "\n"
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def native_attempt(mounted):
    store = mounted(BATCH / "storage")
    if store != mounted(ROOT / "data") / "runs/iteration_180":
        raise ValueError(f"Unexpected storage {store}")
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"])
    if mounted(attempt) != attempt or attempt.parent != store or not re.fullmatch(r"attempt\.[\w-]+", attempt.name):
        raise ValueError(f"Unexpected attempt {attempt}")
    out = attempt / "experiments/batch_180"
    ledger, = (attempt / ".marvin/dispatch-jobs").glob("*.json")
    job = json.loads(ledger.read_bytes())
    if (mounted(ledger) != ledger or mounted(out) != out or any(out.iterdir()) or job["id"] != ledger.stem
            or job["state"] != "running" or job["pid"] != os.getppid() or job["output_dir"] != str(out)):
        raise ValueError("Expected a fresh output directory owned by its running native job")
    argv = job["argv"]
    if not any(argv[i:i + 2] == ["--cpu", "1"] for i in range(len(argv))):
        raise ValueError("One local CPU is required")
    return out, job


def get_input(receipt, mounted):
    for name, digest in PINS.items():
        if sha((ROOT / name).read_bytes()) != digest:
            raise ValueError(f"Registration or workbook reader changed: {name}")
    mode = receipt["mode"]
    if mode == "production":
        path = SOURCE
    elif mode == "smoke":
        path = SOURCE.with_name("deliberately-missing-kay.xlsx")
        if os.path.lexists(path):
            raise ValueError(f"Missing-input smoke fixture unexpectedly exists at {path}")
    else:
        raise ValueError("Set KAY_MODE to smoke or production")
    receipt["input_path"] = str(path)
    data = mounted(path).read_bytes()
    receipt.update(input_bytes=len(data), input_sha256=sha(data))
    if len(data) != 32100 or receipt["input_sha256"] != DIGEST:
        raise ValueError("Source differs from Northampton workbook asset 15508890")
    return data


def change(visits, base, when, sign):
    if visits[when] is None:
        return None
    return sign * (Fraction(visits[when]) - Fraction(visits[base]))


def decimal_text(value):
    # All signed differences and half-gain margins are terminating decimals.
    # Preserve every digit from the source literals, including equality at zero.
    if value is None:
        return None
    with localcontext() as context:
        # Up to log2(denominator) places suffice for denominators with factors 2 and 5.
        context.prec = len(str(abs(value.numerator))) + value.denominator.bit_length() + 2
        exact = Decimal(value.numerator) / Decimal(value.denominator)
        if Fraction(exact) != value:
            raise ArithmeticError("Nonterminating workbook decimal contrast")
        return format(exact, "f")


def read_block(cells, name):
    title_row, title, sign = BLOCKS[name]
    cells.check_text("A", title_row, title)
    for column, expected in zip("ABCDEF", HEADERS):
        cells.check_text(column, title_row + 1, expected)
    people = {}
    for person, group in ROSTER.items():
        row = title_row + 1 + person
        if Fraction(cells.number("A", row)) != person:
            raise ValueError(f"Unexpected participant ID at A{row}")
        cells.check_text("B", row, group)
        visits = {visit: cells.number(col, row, person == LATE_MISSING and visit == "week8")
                  for col, visit in zip("CDEF", VISITS)}
        changes = {base: {when: decimal_text(change(visits, base, when, sign))
                          for when in ("week1", "week8")} for base in BASES}
        people[person] = {"group": group, "source_row": row, "original": visits, "oriented_change": changes}
    summaries = {}
    for group, ids in GROUPS.items():
        summaries[group] = {}
        for base in BASES:
            summaries[group][base] = {}
            for when in ("week1", "week8"):
                values = [change(people[i]["original"], base, when, sign) for i in ids]
                measured = [v for v in values if v is not None]
                summaries[group][base][when] = {"n": len(measured),
                                                 "median": decimal_text(statistics.median(measured))}
    return {"people": people, "median_oriented_change": summaries}


def retest(tug, median_interval):
    diffs = {i: Fraction(p["original"]["pre2"]) - Fraction(p["original"]["pre1"]) for i, p in tug.items()}
    summaries = {}
    for group, ids in GROUPS.items():
        d = [diffs[i] for i in ids]
        summaries[group] = {"n": len(d), "mean_s": float(statistics.mean(d)),
                            "median_s": decimal_text(statistics.median(d)),
                            "range_s": [decimal_text(min(d)), decimal_text(max(d))],
                            "median_absolute_s": decimal_text(statistics.median(map(abs, d))),
                            "faster": sum(x < 0 for x in d), "tied": d.count(0), "slower": sum(x > 0 for x in d)}
        summaries[group]["original_baseline_s"] = {}
        for base in BASES:
            times = [Fraction(tug[i]["original"][base]) for i in ids]
            summaries[group]["original_baseline_s"][base] = {
                "mean_s": float(statistics.mean(times)), "median_s": decimal_text(statistics.median(times)),
                "range_s": [decimal_text(min(times)), decimal_text(max(times))],
            }
    interval = median_interval(sorted(diffs.values()))
    interval["assumption"] = "Independent participants representative of the population of interest; ties may make coverage conservative."
    return {"pre2_minus_pre1_s": {i: decimal_text(d) for i, d in diffs.items()},
            "by_group": summaries, "pooled_marginal_95pct_median_interval_s": interval}


def classified(people, person, base):
    changes = people[person]["oriented_change"][base]
    gain = Fraction(changes["week1"])
    if changes["week8"] is None:
        return gain > 0, None, None
    margin = Fraction(changes["week8"]) - gain / 2
    retained = margin >= 0 if gain > 0 else None
    return gain > 0, retained, decimal_text(margin)


def summarize_joint(endpoints):
    result = {}
    for group, ids in GROUPS.items():
        result[group] = {}
        for base in BASES:
            result[group][base] = {}
            for when in ("week1", "week8"):
                combinations = {"".join(bits): [] for bits in itertools.product("01", repeat=3)}
                missing = []
                for i in ids:
                    values = [endpoints[name][i]["oriented_change"][base][when] for name in BLOCKS]
                    if None in values:
                        missing.append(i)
                    else:
                        bits = "".join("1" if Fraction(x) > 0 else "0" for x in values)
                        combinations[bits].append(i)
                result[group][base][when] = {"n": len(ids) - len(missing), "missing_ids": missing,
                                              "cells": counted(combinations)}
    return {"bit_order": list(BLOCKS), "positive": "oriented change strictly above zero", "by_group": result}


def counted(cells):
    return {name: {"n": len(ids), "ids": ids} for name, ids in cells.items()}


def paired_state(tug, proxy):
    if not tug[0] or not proxy[0]:
        return "ineligible"
    if tug[1] is None or proxy[1] is None:
        return "missing_late"
    return { (False, False): "neither", (True, False): "tug_only",
             (False, True): "proxy_only", (True, True): "both" }[(tug[1], proxy[1])]


def summarize_pair(tug, proxy):
    records = {}
    for i in ROSTER:
        records[i] = {}
        for base in BASES:
            t, p = classified(tug, i, base), classified(proxy, i, base)
            records[i][base] = {"category": paired_state(t, p), "tug_margin_s": t[2], "proxy_margin_native": p[2]}
    groups = {}
    for group, ids in GROUPS.items():
        tables = {}
        for base in BASES:
            cells = {c: [i for i in ids if records[i][base]["category"] == c] for c in CATEGORIES}
            early = len(ids) - len(cells["ineligible"])
            tables[base] = {"roster_n": len(ids), "joint_early_gainers_n": early,
                            "observed_joint_gainers_n": early - len(cells["missing_late"]), "cells": counted(cells)}
        eligible, unresolved = [], []
        persistent = {"tug_only": [], "proxy_only": []}
        for i in ids:
            a, b = (records[i][base]["category"] for base in BASES)
            if "ineligible" in (a, b):
                continue
            if "missing_late" in (a, b):
                unresolved.append(i)
                continue
            eligible.append(i)
            if a == b and a in persistent:
                persistent[a].append(i)
        n = sum(map(len, persistent.values()))
        groups[group] = {"per_baseline": tables, "eligible_complete_n": len(eligible),
                         "eligible_complete_ids": eligible, "eligible_missing_late_ids": unresolved,
                         "persistent_by_direction": counted(persistent), "persistent_n": n,
                         "full_roster_outer_bounds_count": [n, n + len(unresolved)]}
    return {"by_group": groups, "people": records}


def subgroup_summary(endpoints):
    recomputed = {key: [] for key in PRIOR}
    for person in ROSTER:
        directions = []
        for base in BASES:
            f, t = (classified(endpoints[name], person, base) for name in PROXIES)
            directions.append((f[1], t[1]))
        if directions == [(True, False), (True, False)]:
            recomputed["force_only"].append(person)
        if directions == [(False, True), (False, True)]:
            recomputed["thickness_only"].append(person)
    if any(tuple(recomputed[key]) != ids for key, ids in PRIOR.items()):
        raise ValueError(f"Registered fixed subgroups did not reproduce from the release: {recomputed}")
    result = {}
    for label, ids in PRIOR.items():
        tables = {}
        for base in BASES:
            cells = {"retained": [], "lost_half": [], "no_initial_gain": []}
            for i in ids:
                gain, retained, _ = classified(endpoints["tug_s"], i, base)
                if not gain:
                    cells["no_initial_gain"].append(i)
                elif retained is None:
                    raise ValueError(f"Unexpected missing subgroup TUG for {i}")
                else:
                    cells["retained" if retained else "lost_half"].append(i)
            tables[base] = counted(cells)
        both = sorted(set(tables["pre1"]["retained"]["ids"]) & set(tables["pre2"]["retained"]["ids"]))
        result[label] = {"ids": ids, "per_baseline": tables, "retained_both_n": len(both), "retained_both_ids": both}
    return result


def main():
    record = {"status": "running", "hypothesis": "H180A", "decision": None,
              "arms": {name: {"status": "not_run"} for name in ARMS}, "errors": {}}
    out = None
    try:
        reader = ROOT / "experiments/batch_179/measure.py"
        if sha(reader.read_bytes()) != PINS["experiments/batch_179/measure.py"]:
            raise ValueError("Registered input reader changed")
        shared = runpy.run_path(str(reader))
        out, job = native_attempt(shared["mounted"])
        receipt = record["receipt"] = {
            "registration": REGISTRATION, "document_and_reader_sha256": PINS, "expected_input_sha256": DIGEST,
            "source_doi": "10.24339/655b814f-302e-4b43-a46f-769c5695553a",
            "article_doi": "10.1007/s00421-020-04466-7", "script_sha256": sha(Path(__file__).read_bytes()),
            "mode": os.environ.get("KAY_MODE"), "provider": "local", "cpu_requested": 1, "gpu_used": None,
            "stochastic": False, "seeds": [], "python": sys.version, "platform": platform.platform(),
            "job_id": job["id"], "output": str(out / "results.json"), "attempt": str(out.parent.parent),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "dispatch_command": ["python3", "tools/dispatch.py", *job["argv"]], "command": [sys.executable, *sys.argv],
        }
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        cap = min(n for n in (70_000_000_000, soft, hard) if n != resource.RLIM_INFINITY)
        resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
        receipt["address_space_limit_bytes"] = cap
        save(out, record)
        data = get_input(receipt, shared["mounted"])
        from openpyxl import load_workbook

        receipt["openpyxl"] = version("openpyxl")

        def arm(name, fn, *args):
            try:
                record["arms"][name] = {"status": "completed", **fn(*args)}
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                record["arms"][name] = {"status": "failed", "error": message}
                record["errors"][name] = message
            save(out, record)

        with closing(load_workbook(BytesIO(data), read_only=True, keep_links=False)) as book:
            if book.sheetnames != ["Sheet1"]:
                raise ValueError("Expected only Sheet1")
            cells = shared["Cells"](book["Sheet1"])
            for name in BLOCKS:
                arm(name, read_block, cells, name)
        endpoints = {key: record["arms"][key]["people"] for key in BLOCKS if record["arms"][key]["status"] == "completed"}
        work = [
            ("tug_retest", ("tug_s",), lambda: retest(endpoints["tug_s"], shared["median_interval"])),
            ("joint_changes", tuple(BLOCKS), lambda: summarize_joint(endpoints)),
            ("prior_subgroups", tuple(BLOCKS), lambda: subgroup_summary(endpoints)),
        ]
        for proxy in PROXIES:
            work.append(("pair_" + proxy, ("tug_s", proxy), lambda p=proxy: summarize_pair(endpoints["tug_s"], endpoints[p])))
        for name, dependencies, fn in work:
            missing = [p for p in dependencies if p not in endpoints]
            if missing:
                record["arms"][name] = {"status": "blocked", "unavailable_endpoints": missing}
                save(out, record)
            else:
                arm(name, fn)
    except (Exception, KeyboardInterrupt) as exc:
        record["errors"]["execution"] = f"{type(exc).__name__}: {exc}"
    if record["errors"]:
        record["status"] = "partial" if any(a["status"] == "completed" for a in record["arms"].values()) else "failed"
    else:
        record.update(status="completed", decision_status="requires_native_completion_and_registered_validity_checks")
    if "receipt" in record:
        record["receipt"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
    if out is not None:
        try:
            save(out, record)
        except (Exception, KeyboardInterrupt) as exc:
            record["status"] = "failed"
            record["errors"]["persist"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps({k: record[k] for k in ("status", "decision", "errors")}), flush=True)
    return int(bool(record["errors"]))


if __name__ == "__main__":
    sys.exit(main())
