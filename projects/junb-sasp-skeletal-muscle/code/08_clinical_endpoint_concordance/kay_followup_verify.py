"""Independent decimal calculation from the released Kay spreadsheet XML."""

import hashlib
import io
import json
import os
import subprocess
import zipfile
from decimal import Decimal
from pathlib import Path
from statistics import median
from xml.etree import ElementTree


BATCH = Path(__file__).resolve().parent
SOURCE = BATCH.parent / "batch_179/storage/sources/Dataset.xlsx"
DIGEST = "08ec1bd99b1ee826cf9dfa4c82085f856ce99cc4d9e39153d7c2572fea6abd15"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
PANEL = {"force": 243, "tug": 273, "thickness": 363}
OLD_GROUPS = {"force": [2, 14, 16, 25, 27], "thickness": [1, 3, 4, 11, 23]}


def receipt(attempt):
    entries = list((attempt / ".marvin/dispatch-jobs").glob("*.json"))
    if len(entries) != 1:
        raise ValueError(f"Expected one native job in {attempt}")
    job = json.loads(entries[0].read_text())
    if job["id"] != entries[0].stem:
        raise ValueError(f"Native job identifier differs from ledger name in {attempt}")
    return job


def observations(payload):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        strings = ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in item.iter(NS + "t")) for item in strings]
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    cells = {cell.get("r"): cell for cell in sheet.iter(NS + "c")}

    def value(address):
        cell = cells[address]
        text = cell.findtext(NS + "v")
        if text is None:
            return None
        return shared[int(text)] if cell.get("t") == "s" else Decimal(text)

    people = {}
    for endpoint, start in PANEL.items():
        seen = set()
        for row in range(start + 2, start + 29):
            person = value(f"A{row}")
            group = value(f"B{row}")
            if person != int(person) or person in seen or group != ("ECCPF" if person <= 15 else "ECC"):
                raise ValueError(f"Invalid subject or regimen at row {row}")
            seen.add(person)
            visits = [value(f"{column}{row}") for column in "CDEF"]
            expected_missing = [False, False, False, person == 24]
            if [v is None for v in visits] != expected_missing:
                raise ValueError(f"Unregistered missingness at row {row}")
            people.setdefault(int(person), {})[endpoint] = visits
        if seen != set(range(1, 28)):
            raise ValueError(f"Unexpected roster in {endpoint}")
    return people


def label(visits, baseline, sign):
    base, early, late = visits[baseline], visits[2], visits[3]
    if sign * (early - base) <= 0:
        return "no_gain", None
    if late is None:
        return "missing", None
    margin = sign * (late - (early + base) / 2)
    return ("retained" if margin >= 0 else "below_half"), margin


def compare(people, proxy):
    eligible = []
    missing_eligible = []
    exclusive = {"tug": [], "proxy": []}
    margins = {}
    for person, tests in people.items():
        states = [[label(tests["tug"], b, -1), label(tests[proxy], b, 1)] for b in (0, 1)]
        pairs = [[t[0] for t in by_visit] for by_visit in states]
        if any("no_gain" in pair for pair in pairs):
            continue
        if any("missing" in pair for pair in pairs):
            missing_eligible.append(person)
            continue
        eligible.append(person)
        if pairs[0] == pairs[1] and pairs[0][0] != pairs[0][1]:
            direction = "tug" if pairs[0][0] == "retained" else "proxy"
            exclusive[direction].append(person)
            margins[person] = [[t[1] for t in by_visit] for by_visit in states]
    count = sum(len(ids) for ids in exclusive.values())
    return {"eligible_ids": eligible, "missing_eligible_ids": missing_eligible,
            "persistent_ids": exclusive, "count": count,
            "roster_bounds": [count, count + len(missing_eligible)],
            "cutoff_margins_pre1_pre2_order_tug_proxy": margins}


def check_primary(arms, pairs, subgroups):
    for proxy, arm in (("force", "pair_force_N"), ("thickness", "pair_thickness_mm")):
        expected = pairs[proxy]
        observed = arms[arm]["by_group"]["pooled"]
        checks = [
            (sorted(observed["eligible_complete_ids"]), sorted(expected["eligible_ids"])),
            (observed["eligible_complete_n"], len(expected["eligible_ids"])),
            (sorted(observed["eligible_missing_late_ids"]), sorted(expected["missing_eligible_ids"])),
            (observed["persistent_n"], expected["count"]),
            (observed["full_roster_outer_bounds_count"], expected["roster_bounds"]),
        ]
        for direction, ids in expected["persistent_ids"].items():
            published = observed["persistent_by_direction"][direction + "_only"]
            checks.extend([(sorted(published["ids"]), sorted(ids)), (published["n"], len(ids))])
        subgroup = arms["prior_subgroups"][proxy + "_only"]
        joint_ids = subgroups[proxy]["tug_retained_both"]
        checks.extend([(sorted(subgroup["retained_both_ids"]), sorted(joint_ids)),
                       (subgroup["retained_both_n"], len(joint_ids))])
        if any(actual != wanted for actual, wanted in checks):
            raise ValueError(f"Independent {proxy} counts or IDs disagree: {checks}")


def verify():
    root = (BATCH / "storage").resolve(strict=True)
    attempt = Path(os.environ["CLAUDE_PROJECT_DIR"]).resolve(strict=True)
    native = Path(os.environ["KAY_RESULT"]).resolve(strict=True)
    output = attempt / "experiments/batch_180/results.json"
    if attempt.parent != root or native == output or not native.is_relative_to(root):
        raise ValueError("Verification requires separate NAS measurement and verification attempts")
    for path in [SOURCE.resolve(strict=True), attempt]:
        fs = subprocess.check_output(["findmnt", "-T", str(path), "-t", "cifs", "-n", "-o", "TARGET,FSTYPE"], text=True)
        if fs.split() != ["<DATA_ROOT>", "cifs"]:
            raise ValueError(f"Required NAS mount unavailable for {path}")
    own = receipt(attempt)
    prior = receipt(native.parents[2])
    if (own["pid"], own["state"], Path(own["output_dir"])) != (os.getppid(), "running", output.parent):
        raise ValueError("Verifier output is not owned by the active dispatcher")
    if (prior["state"], prior["status"], prior["exit_code"], Path(prior["output_dir"])) != (
            "finished", "completed", 0, native.parent):
        raise ValueError("Production input lacks a successful matching native receipt")
    source = SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Workbook digest differs from registration")
    prod = native.read_bytes()
    primary = json.loads(prod)
    if "exp_180_mobility" not in primary or native.name != "results.json":
        raise ValueError("Selected file is not the registered experiment result")
    measurement = primary["exp_180_mobility"]
    measured = measurement["receipt"]
    expected = {"job_id": prior["id"], "output": str(native), "mode": "production",
                "expected_input_sha256": DIGEST, "input_sha256": DIGEST,
                "script_sha256": hashlib.sha256((BATCH / "measure.py").read_bytes()).hexdigest()}
    if any(measured[key] != value for key, value in expected.items()):
        raise ValueError("Production payload and native job, source or runner do not match")
    if measurement["status"] != "completed" or measurement["errors"] or any(
            arm["status"] != "completed" for arm in measurement["arms"].values()):
        raise ValueError("Production measurement did not finish cleanly")
    people = observations(source)
    pairs = {p: compare(people, p) for p in OLD_GROUPS}
    retest = [x["tug"][1] - x["tug"][0] for x in people.values()]
    subgroups = {}
    for proxy, ids in OLD_GROUPS.items():
        other = "thickness" if proxy == "force" else "force"
        observed_ids = sorted(person for person, x in people.items()
                              if all(label(x[proxy], b, 1)[0] == "retained" and
                                     label(x[other], b, 1)[0] == "below_half" for b in (0, 1)))
        if observed_ids != ids:
            raise ValueError(f"Prior {proxy}-only membership differs from registration")
        labels = {person: [label(people[person]["tug"], b, -1)[0] for b in (0, 1)] for person in ids}
        subgroups[proxy] = {"tug_labels": labels, "tug_retained_both": [
            person for person, values in labels.items() if values == ["retained", "retained"]]}
    check_primary(measurement["arms"], pairs, subgroups)
    result = {"primary_counts_and_ids_match": True,
              "workbook_sha256": DIGEST, "production_sha256": hashlib.sha256(prod).hexdigest(),
              "production_job_id": prior["id"], "verification_job_id": own["id"],
              "pairs": pairs, "prior_groups": subgroups, "pre2_minus_pre1_tug_seconds": {
                  "n": len(retest), "mean": sum(retest) / len(retest), "median": median(retest),
                  "min": min(retest), "max": max(retest), "median_absolute": median(map(abs, retest)),
                  "faster": sum(x < 0 for x in retest), "tied": retest.count(0),
                  "slower": sum(x > 0 for x in retest)}}
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps({"exp_180_verification": result}, default=str, indent=2) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    verify()
