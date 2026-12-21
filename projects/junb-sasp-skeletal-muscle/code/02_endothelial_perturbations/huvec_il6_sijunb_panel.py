#!/usr/bin/env python3
"""exp_089_huvec_panel (H089A): GSE299261 IL-6 siJUNB minus nontargeting transcript-panel contrast.

Implements the iteration 089 registration (experiments/batch_089/design.yaml):
  primary ARCHS4 log2(1 + CPM) twelve-gene panel score and JUNB readout,
             sijunb_IL6 mean minus nts_IL6 mean, literal zero sign boundary
  ancillary PBS contrasts with and without the ambiguous nts_PBS library; panel-gene and
             IL-6 library leave-one-out ranges; same-eleven fractional-rank check versus the
             submitter CSV
Deterministic arithmetic only: no seeds, fitted coefficients, intervals or hypothesis tests.
Writes the design output (experiments/batch_089/run/results.json, CIFS NAS) atomically.
Exit 0: primary computed. Exit 1: primary failed (recorded). Exit 2: NAS, design or output
location unverifiable (nothing written).
"""
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

NAS_MOUNT = "<DATA_ROOT>"
NAS_FSTYPES = {"cifs", "smb3"}
DESIGN = Path("experiments") / "batch_089" / "design.yaml"
GROUPS = ("nts_IL6", "sijunb_IL6", "nts_PBS", "sijunb_PBS")
IL6_CELLS = ("nts_IL6", "sijunb_IL6")
PBS_CELLS = ("nts_PBS", "sijunb_PBS")
TITLE = "!Sample_title = "
TREATMENT = "!Sample_characteristics_ch1 = treatment:"
NORMALIZATION = ("log2(1 + 1e6 * count / library_size); library_size sums every released ARCHS4 "
                 "feature row; panel score = unweighted mean over the 12 canonical genes")
DECISION_RULE = ("contrasts are sijunb_IL6 mean minus nts_IL6 mean; POSITIVE if target < 0 and panel < 0; "
                 "NEGATIVE if target < 0 and panel >= 0; UNINTERPRETABLE_FOR_PERTURBATION_ATTRIBUTION "
                 "if target >= 0")


class ArmError(Exception):
    """Registered invalidity: the affected arm is recorded as failed with this reason."""


class Ctx:
    """Registered configuration plus verified, parsed inputs shared by the arms."""

    def __init__(self, design):
        self.panel = [str(s) for s in design["canonical"]]
        self.target = str(design["target"])
        self.groups = {k: [str(g) for g in design["groups"][k]] for k in GROUPS}
        self.ambiguous = str(design["ambiguous_pbs"])
        self.parsed = {}
        self.libs = None
        self.archs4_rows = {}
        self.archs4_reason = "ARCHS4 matrix not built"

    def need(self, key):
        value, reason = self.parsed[key]
        if value is None:
            raise ArmError(f"{key} input unavailable: {reason}")
        return value


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def mean(values):
    return float(np.mean(np.asarray(list(values), dtype=float)))


def value_range(values):
    values = [float(v) for v in values]
    return {"min": min(values), "max": max(values)}


def summary(values):
    values = [float(v) for v in values]
    return {"mean": mean(values), **value_range(values)}


def sign(x):
    return "negative" if x < 0 else "positive" if x > 0 else "zero"


def sign_counts(contrasts):
    out = {"negative": [], "zero": [], "positive": []}
    for name, value in contrasts.items():
        out[sign(value)].append(name)
    return {k: {"n": len(v), "names": v} for k, v in out.items()}


def label_key(text):
    """Case- and punctuation-insensitive treatment label: 'siJUNB_IL-6' -> 'sijunbil6'."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def unique_column(columns, name):
    hits = [str(c) for c in columns if str(c) == name or str(c).startswith(name + ".")]
    if hits != [name]:
        raise ArmError(f"column {name!r} must occur exactly once; found {hits}")


def nas_location(path):
    resolved = path.resolve()
    proc = subprocess.run(["findmnt", "-n", "-T", str(resolved), "-t", "cifs,smb3", "-o", "TARGET,FSTYPE"],
                          capture_output=True, text=True, check=False)
    lines = proc.stdout.splitlines()
    fields = lines[0].rsplit(None, 1) if lines else []
    if proc.returncode != 0 or len(fields) != 2:
        raise ArmError(f"findmnt failed for {resolved}: rc={proc.returncode} {proc.stderr.strip()}")
    target, fstype = fields[0].strip(), fields[1]
    if target != NAS_MOUNT or fstype not in NAS_FSTYPES:
        raise ArmError(f"{resolved} is on {target} ({fstype}), not the CIFS mount {NAS_MOUNT}")
    return {"resolved_path": str(resolved), "mount_target": target, "mount_fstype": fstype}


def load_design(path):
    raw = path.read_bytes()
    d = yaml.safe_load(raw)
    for key in ("experiment", "hypothesis", "iteration", "input_manifest", "primary_source", "other_source",
                "metadata", "canonical", "target", "groups", "ambiguous_pbs", "output"):
        if key not in d:
            raise ValueError(f"design.yaml lacks {key!r}")
    panel, groups = list(d["canonical"]), d["groups"]
    if len(panel) != 12 or len(set(panel)) != 12 or "MMP3" not in panel or d["target"] in panel:
        raise ValueError("canonical must be 12 unique symbols including MMP3 and excluding the target")
    if (set(groups) != set(GROUPS) or any(len(groups[k]) != 3 or len(set(groups[k])) != 3 for k in GROUPS)
            or len({g for k in GROUPS for g in groups[k]}) != 12):
        raise ValueError("groups must be the four registered cells of three distinct libraries each")
    if d["ambiguous_pbs"] not in groups["nts_PBS"]:
        raise ValueError("ambiguous_pbs must belong to nts_PBS")
    return d, hashlib.sha256(raw).hexdigest()


def read_manifest(path):
    raw = path.read_bytes()
    entries = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            raise ArmError(f"malformed manifest line {line!r}")
        rel = parts[1].strip().lstrip("*")
        if Path(rel).name in entries:
            raise ArmError(f"duplicate manifest entry for {Path(rel).name}")
        entries[Path(rel).name] = (parts[0], rel)
    return entries, hashlib.sha256(raw).hexdigest()


def read_source(repo, manifest, name):
    """Return (provenance, bytes); bytes are None unless the file is on the NAS with the manifest digest."""
    info = {"file": name}
    try:
        if name not in manifest:
            raise ArmError(f"{name} is not listed in the input manifest")
        expected, rel = manifest[name]
        path = repo / rel
        info.update(manifest_path=rel, expected_sha256=expected)
        if not path.is_file():
            raise ArmError(f"input file missing: {path}")
        info.update(nas_location(path))
        raw = path.read_bytes()
        info.update(bytes=len(raw), observed_sha256=hashlib.sha256(raw).hexdigest())
        if info["observed_sha256"] != expected:
            raise ArmError(f"sha256 mismatch for {name}")
        info["status"] = "ok"
        return info, raw
    except (ArmError, OSError) as exc:
        info.update(status="failed", reason=str(exc))
        return info, None


def parse_archs4(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        members = zf.namelist()
        tsv = [m for m in members if m.lower().endswith(".tsv")]
        if len(tsv) != 1:
            raise ArmError(f"expected exactly one .tsv member, found {tsv} among {members}")
        with zf.open(tsv[0]) as fh:
            df = pd.read_csv(fh, sep="\t", index_col=0, dtype=str, keep_default_na=False)
    return df, members, tsv[0]


def parse_soft(raw):
    samples, current = {}, None
    for line in gzip.decompress(raw).decode("utf-8", errors="replace").splitlines():
        if line.startswith("^"):
            m = re.fullmatch(r"\^SAMPLE = (GSM\d+)\s*", line)
            current = m.group(1) if m else None
            if current:
                samples.setdefault(current, {"titles": [], "treatments": []})
        elif current and line.startswith(TITLE):
            samples[current]["titles"].append(line[len(TITLE):].strip())
        elif current and line.startswith(TREATMENT):
            samples[current]["treatments"].append(line[len(TREATMENT):].strip())
    if not samples:
        raise ArmError("no ^SAMPLE blocks in family SOFT")
    return samples


def parse_csv(raw):
    return pd.read_csv(io.BytesIO(raw), compression="gzip", index_col=0, dtype=str, keep_default_na=False)


def load_inputs(ctx, repo, design):
    manifest_rec = {"path": design["input_manifest"]}
    try:
        manifest, digest = read_manifest(repo / design["input_manifest"])
        manifest_rec.update(status="ok", sha256=digest)
    except (ArmError, OSError, ValueError) as exc:
        manifest = {}
        manifest_rec.update(status="failed", reason=str(exc))
    inputs = {}
    for key, field, parser in (("archs4", "primary_source", parse_archs4),
                               ("soft", "metadata", parse_soft),
                               ("csv", "other_source", parse_csv)):
        info, raw = read_source(repo, manifest, design[field])
        value, reason = None, info.get("reason")
        if raw is not None:
            try:
                value = parser(raw)
                info["parse_status"] = "ok"
            except Exception as exc:
                reason = f"parse failed: {type(exc).__name__}: {exc}"
                info.update(parse_status="failed", reason=reason)
        ctx.parsed[key] = (value, reason)
        inputs[key] = info
    return manifest_rec, inputs


def run_arm(fn, *args):
    """Run one arm; its failure is recorded without affecting other arms."""
    rec = {}
    try:
        fn(rec, *args)
        head = {"status": rec.pop("status", "ok")}
        if "reason" in rec:
            head["reason"] = rec.pop("reason")
    except ArmError as exc:
        head = {"status": "failed", "reason": str(exc)}
    except Exception as exc:
        head = {"status": "failed", "reason": f"unexpected {type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()}
    rec.pop("status", None)
    rec.pop("reason", None)
    return {**head, **rec}


def check_identity(ctx, cells):
    soft = ctx.need("soft")
    for cell in cells:
        for gsm in ctx.groups[cell]:
            s = soft.get(gsm)
            if s is None:
                raise ArmError(f"{gsm} absent from family SOFT")
            if len(s["titles"]) != 1 or len(s["treatments"]) != 1:
                raise ArmError(f"{gsm} needs exactly one title and one treatment; found {s}")
            if label_key(s["treatments"][0]) != label_key(cell):
                raise ArmError(f"{gsm} treatment {s['treatments'][0]!r} does not match registered cell {cell}")
    return soft


def archs4_library(df, gsm, rows, panel):
    """Validity diagnostics and log2(1 + CPM) values for one registered ARCHS4 library."""
    try:
        unique_column(df.columns, gsm)
    except ArmError as exc:
        return {"usable": False, "reason": str(exc)}
    v = pd.to_numeric(df[gsm], errors="coerce").to_numpy(dtype=float)
    fin = v[np.isfinite(v)]
    rec = {"empty_cells": int((df[gsm] == "").sum()),
           "nonfinite_or_nonnumeric_cells": int(len(v) - len(fin)),
           "negative_cells": int((fin < 0).sum()),
           "noninteger_cells": int((fin != np.floor(fin)).sum()),
           "nonzero_features": int((fin > 0).sum())}
    if rec["nonfinite_or_nonnumeric_cells"] or rec["negative_cells"] or rec["noninteger_cells"]:
        return {"usable": False, "reason": "counts are not all finite nonnegative integers", **rec}
    total = float(v.sum())
    rec["library_size"] = int(total)
    if total <= 0:
        return {"usable": False, "reason": "zero library sum", **rec}
    present = {s: int(p[0]) for s, p in rows.items() if len(p) == 1}
    rec["counts"] = {s: int(v[i]) for s, i in present.items()}
    rec["log2_cpm1"] = {s: math.log2(1.0 + 1e6 * float(v[i]) / total) for s, i in present.items()}
    if all(s in present for s in panel):
        rec["panel_score"] = mean(rec["log2_cpm1"][s] for s in panel)
    return {"usable": True, **rec}


def build_archs4(rec, ctx):
    df, members, member = ctx.need("archs4")
    symbols = np.asarray(df.index, dtype=object)
    index = pd.Index(symbols)
    ctx.archs4_rows = {s: np.flatnonzero(symbols == s) for s in ctx.panel + [ctx.target]}
    rec.update(zip_members=members, tsv_member=member, feature_rows=int(len(df)),
               columns=[str(c) for c in df.columns], unique_symbols=int(index.nunique()),
               duplicated_symbol_rows=int(index.duplicated(keep=False).sum()),
               blank_symbol_rows=int((symbols == "").sum()),
               canonical_and_target_rows={s: int(len(p)) for s, p in ctx.archs4_rows.items()})
    ctx.libs = {g: archs4_library(df, g, ctx.archs4_rows, ctx.panel) for k in GROUPS for g in ctx.groups[k]}
    rec["libraries"] = ctx.libs


def require_libraries(ctx, gsms):
    if ctx.libs is None:
        raise ArmError(ctx.archs4_reason)
    bad = {s: int(len(p)) for s, p in ctx.archs4_rows.items() if len(p) != 1}
    if bad:
        raise ArmError(f"required ARCHS4 symbols missing or ambiguous (row counts): {bad}")
    unusable = {g: ctx.libs[g]["reason"] for g in gsms if not ctx.libs[g]["usable"]}
    if unusable:
        raise ArmError(f"unusable ARCHS4 libraries: {unusable}")


def contrast(ctx, treat, ctrl):
    libs, panel, target = ctx.libs, ctx.panel, ctx.target

    def group(gsms):
        scores = {g: libs[g]["panel_score"] for g in gsms}
        readout = {g: libs[g]["log2_cpm1"][target] for g in gsms}
        return {"libraries": list(gsms),
                "panel_score": {**summary(scores.values()), "values": scores},
                "target_log2_cpm1": {**summary(readout.values()), "values": readout}}

    t, c = group(treat), group(ctrl)
    genes = {s: mean([libs[g]["log2_cpm1"][s] for g in treat]) - mean([libs[g]["log2_cpm1"][s] for g in ctrl])
             for s in panel}
    out = {"panel_contrast": t["panel_score"]["mean"] - c["panel_score"]["mean"],
           "target_contrast": t["target_log2_cpm1"]["mean"] - c["target_log2_cpm1"]["mean"],
           "treatment_group": t, "control_group": c,
           "gene_contrasts": genes, "gene_contrast_signs": sign_counts(genes)}
    if not all(math.isfinite(x) for x in [out["panel_contrast"], out["target_contrast"], *genes.values()]):
        raise ArmError("nonfinite contrast")
    return out


def il6_setup(ctx):
    treat, ctrl = ctx.groups["sijunb_IL6"], ctx.groups["nts_IL6"]
    check_identity(ctx, IL6_CELLS)
    require_libraries(ctx, treat + ctrl)
    return treat, ctrl


def primary_arm(rec, ctx):
    treat, ctrl = il6_setup(ctx)
    res = contrast(ctx, treat, ctrl)
    if res["target_contrast"] >= 0:
        cls = "UNINTERPRETABLE_FOR_PERTURBATION_ATTRIBUTION"
    elif res["panel_contrast"] < 0:
        cls = "POSITIVE"
    else:
        cls = "NEGATIVE"
    rec.update(classification=cls, comparison="sijunb_IL6 minus nts_IL6", decision_rule=DECISION_RULE,
               normalization=NORMALIZATION,
               scope="descriptive contrast of six frozen GEO libraries; no CI, p-value or population inference")
    rec.update(res)


def gene_loo_arm(rec, ctx):
    treat, ctrl = il6_setup(ctx)
    full = contrast(ctx, treat, ctrl)["panel_contrast"]
    log = {g: ctx.libs[g]["log2_cpm1"] for g in treat + ctrl}
    loo = {}
    for omit in ctx.panel:
        keep = [s for s in ctx.panel if s != omit]
        t = [mean([log[g][s] for s in keep]) for g in treat]
        c = [mean([log[g][s] for s in keep]) for g in ctrl]
        loo[omit] = mean(t) - mean(c)
    rec.update(full_panel_contrast=full, panel_contrast_omitting=loo, range=value_range(loo.values()),
               signs=sign_counts(loo), sign_reversals=[s for s, v in loo.items() if sign(v) != sign(full)],
               note="sensitivity only; does not alter the primary decision")


def library_loo_arm(rec, ctx):
    treat, ctrl = il6_setup(ctx)
    full = contrast(ctx, treat, ctrl)
    deletions = {}
    for gsm in treat + ctrl:
        res = contrast(ctx, [g for g in treat if g != gsm], [g for g in ctrl if g != gsm])
        deletions[gsm] = {"deleted_from": "sijunb_IL6" if gsm in treat else "nts_IL6",
                          "panel_contrast": res["panel_contrast"], "target_contrast": res["target_contrast"]}
    rec.update(full_panel_contrast=full["panel_contrast"], full_target_contrast=full["target_contrast"])
    for key in ("panel_contrast", "target_contrast"):
        rec[f"{key}_range"] = value_range(d[key] for d in deletions.values())
        rec[f"{key}_sign_reversals"] = [g for g, d in deletions.items() if sign(d[key]) != sign(full[key])]
    rec.update(deletions=deletions, note="arithmetic sensitivity ranges, not confidence intervals; "
                                         "a deletion may unbalance an unknown block")


def pbs_arm(rec, ctx):
    treat, ctrl, amb = ctx.groups["sijunb_PBS"], ctx.groups["nts_PBS"], ctx.ambiguous
    soft = check_identity(ctx, PBS_CELLS)
    require_libraries(ctx, treat + ctrl)
    rec.update(comparison="sijunb_PBS minus nts_PBS by treatment label; no reassignment or pairing",
               ambiguous_library={"gsm": amb, **soft[amb]})
    rec["all_treatment_labels"] = contrast(ctx, treat, ctrl)
    rec["omitting_ambiguous"] = contrast(ctx, treat, [g for g in ctrl if g != amb])


def rank_contrast(rec, arrays, rows, genes, treat, ctrl):
    """Ascending average ranks over every released row, (rank - 1) / (rows - 1), per library."""
    rec["missing_features"] = [s for s in genes if len(rows[s]) == 0]
    rec["ambiguous_features"] = [s for s in genes if len(rows[s]) > 1]
    if rec["missing_features"] or rec["ambiguous_features"]:
        raise ArmError("the same eleven features are not each present exactly once")
    libraries = {}
    for gsm in treat + ctrl:
        v = arrays[gsm]
        if len(v) < 2 or not np.isfinite(v).all():
            raise ArmError(f"{gsm}: ranks need at least two rows and all-finite values; no imputation")
        frac = (pd.Series(v).rank(method="average", ascending=True).to_numpy() - 1.0) / (len(v) - 1)
        per_gene = {s: float(frac[rows[s][0]]) for s in genes}
        libraries[gsm] = {"mean_rank_fraction": mean(per_gene.values()), "gene_rank_fraction": per_gene}
    t = mean(libraries[g]["mean_rank_fraction"] for g in treat)
    c = mean(libraries[g]["mean_rank_fraction"] for g in ctrl)
    gene_c = {s: mean(libraries[g]["gene_rank_fraction"][s] for g in treat)
              - mean(libraries[g]["gene_rank_fraction"][s] for g in ctrl) for s in genes}
    rec.update(treatment_mean_rank_fraction=t, control_mean_rank_fraction=c, contrast=t - c,
               direction=sign(t - c), gene_contrasts=gene_c, libraries=libraries)


def rank_archs4(rec, ctx, genes, treat, ctrl):
    check_identity(ctx, IL6_CELLS)
    df = ctx.need("archs4")[0]
    symbols = np.asarray(df.index, dtype=object)
    rec["universe_rows"] = int(len(df))
    arrays = {}
    for gsm in treat + ctrl:
        unique_column(df.columns, gsm)
        arrays[gsm] = pd.to_numeric(df[gsm], errors="coerce").to_numpy(dtype=float)
    rank_contrast(rec, arrays, {s: np.flatnonzero(symbols == s) for s in genes}, genes, treat, ctrl)


def rank_submitter(rec, ctx, genes, treat, ctrl):
    soft = check_identity(ctx, IL6_CELLS)
    df = ctx.need("csv")
    if "SYMBOL" not in df.columns:
        raise ArmError("submitter CSV lacks a SYMBOL column")
    symbols = df["SYMBOL"].to_numpy(dtype=object)
    blank = np.isin(symbols, ["", "NA"])
    rec.update(universe_rows=int(len(df)), columns=[str(c) for c in df.columns],
               blank_or_NA_symbol_rows=int(blank.sum()),
               duplicated_named_symbol_rows=int(pd.Index(symbols[~blank]).duplicated(keep=False).sum()),
               canonical_and_target_rows={s: int((symbols == s).sum()) for s in ctx.panel + [ctx.target]})
    columns, arrays, diagnostics = {}, {}, {}
    for gsm in treat + ctrl:
        col = soft[gsm]["titles"][0].replace("-", ".") + ".BAM"
        unique_column(df.columns, col)
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        fin = v[np.isfinite(v)]
        columns[gsm], arrays[gsm] = col, v
        diagnostics[gsm] = {"column": col, "nonfinite_or_nonnumeric_cells": int(len(v) - len(fin)),
                            "min": float(fin.min()) if len(fin) else None,
                            "max": float(fin.max()) if len(fin) else None,
                            "integer_valued": bool(np.all(fin == np.floor(fin))),
                            "nonzero_values": int((fin != 0).sum())}
    if len(set(columns.values())) != len(columns):
        raise ArmError(f"title-to-column mapping is not one-to-one: {columns}")
    rec["value_diagnostics"] = diagnostics
    rank_contrast(rec, arrays, {s: np.flatnonzero(symbols == s) for s in genes}, genes, treat, ctrl)


def rank_arm(rec, ctx):
    genes = [s for s in ctx.panel if s != "MMP3"]
    treat, ctrl = ctx.groups["sijunb_IL6"], ctx.groups["nts_IL6"]
    rec.update(features=genes, comparison="sijunb_IL6 minus nts_IL6",
               rank_convention="ascending average ranks over all released rows, (rank - 1) / (rows - 1), "
                               "per library and source; library value = mean over the eleven features",
               scope="composition/order sensitivity on the same libraries; not on the primary score scale "
                     "and not independent replication")
    rec["archs4"] = run_arm(rank_archs4, ctx, genes, treat, ctrl)
    rec["submitter_csv"] = run_arm(rank_submitter, ctx, genes, treat, ctrl)
    ok = [rec[k]["status"] == "ok" for k in ("archs4", "submitter_csv")]
    if all(ok):
        a, s = rec["archs4"]["contrast"], rec["submitter_csv"]["contrast"]
        rec["directions"] = {"archs4": sign(a), "submitter_csv": sign(s), "agree": sign(a) == sign(s)}
    else:
        rec["status"] = "partial" if any(ok) else "failed"
        rec["reason"] = "at least one rank source failed; see its status and reason"


def environment():
    return {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__, "pyyaml": yaml.__version__,
            "command": [sys.executable, *sys.argv], "cwd": os.getcwd(),
            "seeds": "none: deterministic arithmetic, no sampling or fitting",
            "gpu": "not used", "cuda": "not used"}


def write_atomic(path, text):
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def main():
    started = utc_now()
    script = Path(__file__).resolve()
    repo = script.parents[2]
    try:
        design, design_sha = load_design(repo / DESIGN)
        out_path = repo / design["output"]
        nas = {"data": nas_location(repo / "data")}
        out_dir = out_path.parent.resolve()
        if not str(out_dir).startswith(NAS_MOUNT + "/"):
            raise ArmError(f"output directory {out_dir} is not under {NAS_MOUNT}")
        out_dir.mkdir(parents=True, exist_ok=True)
        nas["output"] = nas_location(out_dir)
    except Exception as exc:
        print(f"refusing to start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    exp = {"status": "failed", "exit_code": 1, "failed_arms": [],
           "experiment": design["experiment"], "hypothesis": design["hypothesis"],
           "iteration": design["iteration"], "started_utc": started}
    try:
        ctx = Ctx(design)
        manifest, inputs = load_inputs(ctx, repo, design)
        archs4 = run_arm(build_archs4, ctx)
        if archs4["status"] != "ok":
            ctx.archs4_reason = f"ARCHS4 matrix unavailable: {archs4['reason']}"
        primary = run_arm(primary_arm, ctx)
        ancillary = {"pbs": run_arm(pbs_arm, ctx),
                     "gene_leave_one_out": run_arm(gene_loo_arm, ctx),
                     "library_leave_one_out": run_arm(library_loo_arm, ctx),
                     "rank_representation": run_arm(rank_arm, ctx)}
        failed = (([] if primary["status"] == "ok" else ["primary"])
                  + [f"ancillary.{k}" for k, v in ancillary.items() if v["status"] != "ok"])
        status = "failed" if primary["status"] != "ok" else "partial" if failed else "completed"
        exp.update(status=status, exit_code=1 if status == "failed" else 0, failed_arms=failed)
        if status == "failed":
            exp["reason"] = f"primary failed: {primary['reason']}"
        exp.update(primary=primary, ancillary=ancillary, inputs=inputs, input_manifest=manifest,
                   sample_metadata=ctx.parsed["soft"][0], archs4=archs4)
    except Exception as exc:
        exp.update(status="failed", exit_code=1, reason=f"unexpected {type(exc).__name__}: {exc}",
                   traceback=traceback.format_exc())
    exp.update(finished_utc=utc_now(),
               design={"path": str(DESIGN), "sha256": design_sha, "content": design},
               script={"path": str(script), "sha256": hashlib.sha256(script.read_bytes()).hexdigest()},
               nas=nas, environment=environment())

    code = exp["exit_code"]
    try:
        text = json.dumps({design["experiment"]: exp}, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        code = 1
        exp["status"] = "failed"
        text = json.dumps({design["experiment"]: {
            "status": "failed", "exit_code": 1, "reason": f"results are not finite JSON: {exc}",
            "started_utc": started, "finished_utc": exp["finished_utc"]}}, indent=2)
    write_atomic(out_path, text + "\n")

    p = exp.get("primary") or {}
    print(json.dumps({"experiment": design["experiment"], "status": exp["status"], "exit_code": code,
                      "classification": p.get("classification"), "panel_contrast": p.get("panel_contrast"),
                      "target_contrast": p.get("target_contrast"), "failed_arms": exp.get("failed_arms"),
                      "results": str(out_path)}))
    return code


if __name__ == "__main__":
    sys.exit(main())
