"""Complete the archived-table reference registered in reference_brief.md."""

import hashlib
import json
import os
from pathlib import Path


NAS = Path("<DATA_ROOT>")
SOURCE = Path("experiments/batch_192/results.json")
# reference_brief.md pins the primary output, the arm order and both roster sizes.
SHA256 = "b9219efa981aad01ea52373d31d751d3e95a371b2d453fc18d0967c06469cca4"
ARMS = ("IMT", "control")
PER_ARM = 15
RULE = "primary_5pct"
EXP = "exp_192_reference"


def archived_reference(root):
    source = (root / SOURCE).resolve(strict=True)
    if not source.is_relative_to(NAS):
        raise ValueError(f"Archived result must resolve beneath the mounted NAS: {source}")
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Primary result SHA-256 mismatch: expected {SHA256}, got {digest}")

    saved = json.loads(raw)["exp_192_training"]
    if saved["status"] != "completed":
        raise ValueError(f"Primary result status: {saved['status']}")
    primary = saved["primary"]
    if (saved["hypothesis"], primary["inference_status"], primary["verdict"]) != (
        "H192A", "withheld", "UNINTERPRETABLE"
    ):
        raise ValueError("Primary result does not record the withheld H192A inference")

    cohort = saved["cohorts"]["all_released"]
    if cohort["n"] != PER_ARM * len(ARMS) or set(cohort["arms"]) != set(ARMS):
        raise ValueError("Archived roster does not match the registered arms")
    table = []
    for name in ARMS:
        arm = cohort["arms"][name]
        joint = arm["responses"][RULE]["joint"]
        row = [joint["yes"], joint["no"]]
        if (any(type(count) is not int or count < 0 for count in row)
                or sum(row) != PER_ARM or arm["n"] != PER_ARM or joint["roster_n"] != PER_ARM
                or joint["known"] != PER_ARM or joint["unresolved"] != 0):
            raise ValueError(f"{name} must have {PER_ARM} known joint outcomes on its full roster")
        table.append(row)

    contrast = cohort["finite_source_contrasts"]["responses"][RULE]["joint"]
    from scipy.stats import fisher_exact

    return {
        "status": "completed",
        "source": {"file": str(source), "sha256": digest},
        "H192A": primary,
        "archived_reference": {
            "cohort": "all_released",
            "rule": RULE,
            "rows": ARMS,
            "columns": ["joint_yes", "joint_no"],
            "table": table,
            "roster_RD": contrast["roster_RD"],
            "nominal_Newcombe95_full_rosters": contrast["nominal_Newcombe95_full_rosters"],
            "Fisher_two_sided_p": float(fisher_exact(table, alternative="two-sided").pvalue),
            "scope": "Equality reference conditional on the archived table margins. "
                     "No inference about the 60–80 target population or preferential biological co-response.",
        },
    }


def main():
    if not NAS.is_mount():
        raise RuntimeError(f"Required NAS is unmounted: {NAS}")
    out = Path(os.environ["MUSCLE192_OUTPUT"]).resolve()
    if out == NAS or not out.is_relative_to(NAS):
        raise ValueError("MUSCLE192_OUTPUT must resolve beneath the mounted NAS")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"MUSCLE192_OUTPUT must be fresh: {out}")

    path = out / "results.json"
    staged = out / ".results.json.tmp"
    with staged.open("x", encoding="utf-8") as stream:
        if path.exists():
            raise FileExistsError(f"Output already published: {path}")
        try:
            result = archived_reference(Path(os.environ["MUSCLE192_ROOT"]).resolve(strict=True))
        except Exception as exc:
            result = {"status": "crashed", "error": f"{type(exc).__name__}: {exc}"}
        json.dump({EXP: result}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    staged.replace(path)
    if result["status"] == "crashed":
        raise SystemExit(f"{EXP} failed: {result['error']} (see {path})")
    print(f"{EXP} completed: {path}")


if __name__ == "__main__":
    main()
