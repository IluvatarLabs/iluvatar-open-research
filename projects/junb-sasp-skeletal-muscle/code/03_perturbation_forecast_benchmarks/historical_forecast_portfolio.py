"""G1 historical fixed-benchmark synthesis for exp_168_historical_portfolio.

Protocol: experiments/batch_168/brief.md, section "G1 · Historical fixed-benchmark
synthesis" (registered). This module only reads existing result receipts
and returns a plain JSON-serializable dict. Writing, manifest checks and execution
belong to the batch entry point.

Every interval is "point +/- t critical x SE" with the source's own SE, degrees of
freedom and family size. Original intervals are reproduced at the source alpha
before any expansion. The expanded allocation gives each study two-sided 0.05/n,
split Bonferroni over the source family (m intervals): t.ppf(1 - 0.05/(2 n m), df).
"""
import json
import math
import pathlib

import yaml
from scipy import stats

EXPERIMENT = "exp_168_historical_portfolio"
REL_TOL = 1e-9   # receipt reproduction tolerance (floating-point reordering only)
ABS_TOL = 1e-12


# ---------------------------------------------------------------- basic helpers

def num(value, what):
    """A finite real number from a receipt, or a loud failure."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what}: expected a finite number, got {value!r}")
    return float(value)


def same(computed, recorded, what, checks):
    """Require a computed value (or interval) to reproduce the recorded one."""
    pairs = list(zip(computed, recorded)) if isinstance(computed, list) else [(computed, recorded)]
    if isinstance(computed, list) and len(computed) != len(recorded):
        raise ValueError(f"{what}: length mismatch {computed} vs {recorded}")
    for c, r in pairs:
        r = num(r, what)
        if not math.isclose(c, r, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            raise ValueError(f"{what}: computed {c!r} does not reproduce recorded {r!r}")
        checks.append(abs(c - r))


def crit(alpha, m, df):
    """Two-sided Bonferroni Student t critical value for m intervals."""
    value = float(stats.t.ppf(1 - alpha / (2 * m), df))
    if not math.isfinite(value):
        raise ValueError(f"nonfinite t critical value for alpha={alpha}, m={m}, df={df}")
    return value


def interval(center, se, df, alpha, m):
    h = crit(alpha, m, df) * se
    return [center - h, center + h]


def model(label, center, se, df):
    """One sampling model of one comparison. SE None or 0 = no population interval."""
    se = None if se is None else num(se, f"{label} se")
    if se is not None and se < 0:
        raise ValueError(f"{label}: negative standard error {se}")
    df = num(df, f"{label} df")
    if df <= 0:
        raise ValueError(f"{label}: nonpositive df {df}")
    return {"model": label, "center": num(center, f"{label} center"),
            "se": se if se else None, "df": df}


def mean(values):
    return sum(values) / len(values)


def load(root, batch):
    path = root / "experiments" / f"batch_{batch}" / "results.json"
    return json.loads(path.read_text())


# ------------------------------------------------- per-study receipt extractors
# Each returns the registered comparator family with gains and sampling models,
# after reproducing every recorded original interval at its source alpha.

def study_146(root, alpha):
    d = load(root, "146")["exp_146_vascular_benchmark"]
    pred = d["prediction"]
    dec = pred["decision"]
    if dec["contrast"] != "il6_junb" or dec["comparators"] != ["no_change", "external_mean", "mean_only"]:
        raise ValueError(f"146: unexpected primary roster {dec['contrast']} {dec['comparators']}")
    if num(dec["family_alpha"], "146 family_alpha") != alpha:
        raise ValueError("146: family alpha differs from the 168 alpha")
    c = pred["contrasts"]["il6_junb"]
    m, checks, comps = 3, [], {}
    for b in dec["comparators"]:  # atlas_only is a diagnostic column and is excluded
        r = c["comparisons"][b]
        mod = model(f"146 {b} Welch library projection", r["projected_gain"], r["projection_se"], r["welch_df"])
        gain = num(r["mse_gain"], f"146 {b} mse_gain")
        same(gain, mod["center"], f"146 {b} direct vs projected gain", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, 1), r["ci95"], f"146 {b} ci95", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, m), r["simultaneous_ci"],
             f"146 {b} simultaneous_ci", checks)
        comps[b] = {"gain": gain, "models": [mod], "original_ordinary_95": [float(x) for x in r["ci95"]]}
    return {
        "study": "146", "experiment": "exp_146_vascular_benchmark", "candidate": "signed within-atlas coexpression model (primary holdout il6_junb)",
        "method": "Welch interval on scalar library projections, Bonferroni over 3 comparators",
        "family_size": m,
        "units": {"treated_libraries": int(c["n_treated"]), "control_libraries": int(c["n_control"])},
        "genes": int(c["n_genes"]),
        "registered_margin": num(dec["minimum_gain"], "146 minimum_gain"),
        "receipt_status": {"experiment": d["status"], "prediction": pred["status"], "contrast": c["status"],
                           "recovery_source_status": d["recovery"]["source_status"]},
        "source_decision": dec["pattern"],
        "comparators": comps, "checks": checks,
    }


def study_150(root, alpha):
    d = load(root, "150")["exp_150_klf2_forecast"]
    p = d["primary"]
    names = ["no_change", "external_mean", "calibrated_mean", "prior_only"]
    if sorted(p["comparisons"]) != sorted(names):
        raise ValueError(f"150: unexpected comparator roster {sorted(p['comparisons'])}")
    m, checks, comps = 4, [], {}
    for b in names:
        r = p["comparisons"][b]
        w = r["welch"]
        if w["degenerate"] is not None:
            raise ValueError(f"150 {b}: degenerate variance recorded: {w['degenerate']}")
        mod = model(f"150 {b} Welch library projection", w["estimate"], w["se"], w["df"])
        gain = num(r["gain"], f"150 {b} gain")
        same(gain, mod["center"], f"150 {b} direct vs projected gain", checks)
        same(num(w["intervals"]["ordinary"]["confidence"], "150 conf"), 1 - alpha, f"150 {b} ordinary level", checks)
        same(num(w["intervals"]["simultaneous"]["confidence"], "150 conf"), 1 - alpha / m,
             f"150 {b} simultaneous level", checks)
        ordinary = [w["intervals"]["ordinary"]["low"], w["intervals"]["ordinary"]["high"]]
        same(interval(mod["center"], mod["se"], mod["df"], alpha, 1), ordinary, f"150 {b} ordinary", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, m),
             [w["intervals"]["simultaneous"]["low"], w["intervals"]["simultaneous"]["high"]],
             f"150 {b} simultaneous", checks)
        comps[b] = {"gain": gain, "models": [mod], "original_ordinary_95": [float(x) for x in ordinary]}
    return {
        "study": "150", "experiment": "exp_150_klf2_forecast", "candidate": "KLF2 signed-regulon atlas forecast",
        "method": "Welch interval on scalar library projections, Bonferroni over 4 comparators",
        "family_size": m,
        "units": {"treated_libraries": len(p["arms"]["treated"]), "control_libraries": len(p["arms"]["control"])},
        "genes": int(p["genes"]),
        "registered_margin": num(d["design"]["minimum_gain"], "150 minimum_gain"),
        "receipt_status": {"experiment": d["status"], "primary": p["status"]},
        "source_decision": p["decision"]["pattern"],
        "comparators": comps, "checks": checks,
    }


def study_153(root, alpha):
    d = load(root, "153")["exp_153_erg_forecast"]
    p = d["primary"]
    e = p["endpoints"]["direct_gain_over_zero"]
    m, checks = 2, []  # two registered endpoints: direct gain and excess over matched sets
    blocks = [num(x, "153 block") for x in e["blocks"]]
    if num(e["df"], "153 df") != len(blocks) - 1:
        raise ValueError("153: df does not equal paired blocks - 1")
    mod = model("153 zero paired t", e["estimate"], e["se"], e["df"])
    same(mean(blocks), mod["center"], "153 mean of block gains", checks)
    same(num(p["mse"]["direct"]["gain"], "153 mse gain"), mod["center"], "153 MSE identity", checks)
    same(num(e["intervals"]["simultaneous"]["confidence"], "153 conf"), 1 - alpha / m, "153 simultaneous level", checks)
    nominal = [e["intervals"]["nominal"]["lower"], e["intervals"]["nominal"]["upper"]]
    same(interval(mod["center"], mod["se"], mod["df"], alpha, 1), nominal, "153 nominal", checks)
    same(interval(mod["center"], mod["se"], mod["df"], alpha, m),
         [e["intervals"]["simultaneous"]["lower"], e["intervals"]["simultaneous"]["upper"]], "153 simultaneous", checks)
    x = p["endpoints"]["excess_gain_over_matched_sets"]
    specificity = {
        "estimate": num(x["estimate"], "153 excess"),
        "original_nominal_95": [num(x["intervals"]["nominal"]["lower"], "153 x"), num(x["intervals"]["nominal"]["upper"], "153 x")],
        "original_simultaneous_975": [num(x["intervals"]["simultaneous"]["lower"], "153 x"),
                                      num(x["intervals"]["simultaneous"]["upper"], "153 x")],
        "role": "separate specificity control; not a baseline and not in the portfolio",
    }
    return {
        "study": "153", "experiment": "exp_153_erg_forecast", "candidate": "signed direct-target ERG forecast",
        "method": "paired t over culture blocks, Bonferroni over 2 registered endpoints",
        "family_size": m,
        "units": {"paired_blocks": len(blocks)},
        "genes": int(p["mse"]["direct"]["genes"]),
        "registered_margin": num(d["design"]["mse_gain_margin"], "153 margin"),
        "receipt_status": {"experiment": d["status"], "primary": p["status"]},
        "source_decision": p["decision"]["pattern"],
        "comparators": {"zero": {"gain": mod["center"], "models": [mod],
                                 "original_ordinary_95": [float(v) for v in nominal]}},
        "checks": checks, "specificity_control": specificity,
    }


def study_157(root, alpha):
    d = load(root, "157")["exp_157_vascular_transfer"]
    p = d["primary"]
    dec = d["decision"]
    if dec["comparators"] != ["zero", "mean", "ridge"] or num(dec["family_alpha"], "157 alpha") != alpha:
        raise ValueError(f"157: unexpected comparator family {dec['comparators']}")
    m, checks, comps = 3, [], {}
    same(crit(alpha, m, int(p["paired_donors"]) - 1), p["precision"]["bonferroni_t"], "157 Bonferroni t", checks)
    for b in dec["comparators"]:
        r = p["scores"]["comparisons"][b]
        mod = model(f"157 {b} paired donor t", r["mean"], r["se"], r["df"])
        gain = num(r["mse_gain"], f"157 {b} mse_gain")
        same(gain, mod["center"], f"157 {b} direct vs donor-mean gain", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, 1), r["ci95"], f"157 {b} ci95", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, m), r["simultaneous_ci"],
             f"157 {b} simultaneous_ci", checks)
        comps[b] = {"gain": gain, "models": [mod], "original_ordinary_95": [float(x) for x in r["ci95"]]}
    return {
        "study": "157", "experiment": "exp_157_vascular_transfer", "candidate": "five-neighbour ERG atlas forecast",
        "method": "paired t over donors, Bonferroni over 3 comparators",
        "family_size": m,
        "units": {"paired_donors": int(p["paired_donors"])},
        "genes": int(p["scores"]["genes"]),
        "registered_margin": num(dec["margin"], "157 margin"),
        "receipt_status": {"experiment": d["status"], "primary": p["status"], "decision": dec["status"]},
        "source_decision": dec["pattern"],
        "comparators": comps, "checks": checks,
    }


def study_158(root, alpha, candidate):
    d = load(root, "158")["exp_158_yap1_transfer"]
    p = d["primary"]
    if num(d["config"]["alpha"], "158 alpha") != alpha:
        raise ValueError("158: alpha differs from the 168 alpha")
    m, checks, comps = 21, [], {}  # rectangular family over 7 comparisons x 3 arm means
    for b in ("zero", "mean", "ridge"):
        r = p["comparisons"][f"{candidate}_vs_{b}"]
        if r["candidate"] != candidate or r["baseline"] != b or r["family_arm_means"] != m or r["degenerate"]:
            raise ValueError(f"158 {candidate} vs {b}: unexpected comparison record")
        total = 0.0
        for arm_name, arm in r["arms"].items():
            n = int(arm["n"])
            if num(r["df"], "158 df") != n - 1:
                raise ValueError(f"158 {arm_name}: arm df differs from comparison df")
            se = num(arm["sd"], "158 sd") / math.sqrt(n)
            same(se, arm["se"], f"158 {candidate} {b} {arm_name} se", checks)
            total += abs(num(arm["weight"], "158 weight")) * se
        same(total, r["sum_abs_weight_se"], f"158 {candidate} {b} sum |w| SE", checks)
        same(crit(alpha, m, r["df"]), r["critical_t"], f"158 {candidate} {b} critical t", checks)
        mod = model(f"158 {candidate} {b} rectangular arm-mean bound", r["projected_gain"], total, r["df"])
        gain = num(r["mse_gain"], f"158 {candidate} {b} mse_gain")
        same(gain, mod["center"], f"158 {candidate} {b} direct vs projected gain", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, m), r["interval"], f"158 {candidate} {b} interval", checks)
        same(crit(alpha, m, r["df"]) * total, r["half_width"], f"158 {candidate} {b} half-width", checks)
        comps[b] = {"gain": gain, "models": [mod], "original_ordinary_95": None}
    return {
        "study": "158", "experiment": "exp_158_yap1_transfer", "candidate": ("directly measured YAP1 response" if candidate == "direct"
                      else "YAP1-excluded five-neighbour forecast (alternative registered candidate)"),
        "method": "rectangular Bonferroni t bound over 21 arm means (df 3), endpoints propagated with |weights|",
        "family_size": m,
        "units": {arm: int(v["n"]) for arm, v in p["comparisons"][f"{candidate}_vs_zero"]["arms"].items()},
        "genes": int(p["valid_genes"]),
        "registered_margin": num(d["config"]["margin"], "158 margin"),
        "receipt_status": {"experiment": d["status"], "primary": p["status"], "directional": p["directional_status"]},
        "source_decision": p["qualification"][candidate],
        "comparators": comps, "checks": checks,
    }


def study_164(root, alpha):
    d = load(root, "164")["exp_164_erg_transfer"]
    s = d["scores"]
    if sorted(s["comparisons"]) != ["mean", "ridge", "zero"] or num(s["alpha"], "164 alpha") != alpha:
        raise ValueError(f"164: unexpected comparator family {sorted(s['comparisons'])}")
    n_t, n_c = len(d["samples"]["treated"]), len(d["samples"]["control"])
    if n_t != n_c:
        raise ValueError("164: unequal arm sizes; the recorded single-df rectangle does not apply")
    df = n_t - 1
    m, checks, comps = 6, [], {}  # 3 comparators x 2 arm means
    for b in ("zero", "mean", "ridge"):
        r = s["comparisons"][b]
        iv = r["interval"]
        if iv["identifiable"] is not True:
            raise ValueError(f"164 {b}: interval not identifiable")
        se = num(iv["sd_treated"], "164 sd") / math.sqrt(n_t) + num(iv["sd_control"], "164 sd") / math.sqrt(n_c)
        same(se, iv["se_sum"], f"164 {b} SE sum", checks)
        same(crit(alpha, m, df), iv["t_quantile"], f"164 {b} t quantile", checks)
        mod = model(f"164 {b} rectangular arm-mean bound", iv["estimate"], se, df)
        gain = num(r["gain"], f"164 {b} gain")
        same(gain, mod["center"], f"164 {b} direct vs projected gain", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, m), [iv["lower"], iv["upper"]], f"164 {b} interval", checks)
        comps[b] = {"gain": gain, "models": [mod], "original_ordinary_95": None}
    return {
        "study": "164", "experiment": "exp_164_erg_transfer", "candidate": "five-neighbour ERG atlas forecast (unchanged from 157)",
        "method": "rectangular Bonferroni t bound over 6 arm means (df 2)",
        "family_size": m,
        "units": {"treated_arrays": n_t, "control_arrays": n_c},
        "genes": int(s["n_genes"]),
        "registered_margin": num(s["margin"], "164 margin"),
        "receipt_status": {"experiment": d["status"]},
        "source_decision": f"{s['finite_decision']}; {s['broader_decision']}",
        "comparators": comps, "checks": checks,
    }


def study_166(root, alpha):
    d = load(root, "166")["exp_166_isolate_transfer"]
    p = d["primary_24h"]
    if d["comparators"] != ["zero", "mean", "ridge", "knn"] or num(d["alpha"], "166 alpha") != alpha:
        raise ValueError(f"166: unexpected comparator family {d['comparators']}")
    m, checks, comps = 4, [], {}
    for b in d["comparators"]:
        gain = num(p["group_mean_gains"][b], f"166 {b} gain")
        mods, ordinary = [], []
        for j, pairing in enumerate(p["pairings"]):
            iv = pairing["comparisons"][b]["interval"]
            mod = model(f"166 {b} pairing {j + 1} paired t", iv["estimate"], iv["se"], iv["df"])
            same(gain, mod["center"], f"166 {b} pairing {j + 1} gain", checks)
            if mod["se"] is not None:
                same(interval(mod["center"], mod["se"], mod["df"], alpha, 1), iv["ordinary_95"], f"166 {b} p{j + 1} ordinary", checks)
                same(interval(mod["center"], mod["se"], mod["df"], alpha, m), iv["familywise_95"], f"166 {b} p{j + 1} familywise", checks)
                ordinary.append(iv["ordinary_95"])
            mods.append(mod)
        pop = p["population_by_comparator"][b]
        env = pop["pairing_envelope"]
        if env["defined_pairings"] == len(p["pairings"]):
            fam = [interval(x["center"], x["se"], x["df"], alpha, m) for x in mods]
            same([min(x[0] for x in fam), max(x[1] for x in fam)], env["familywise_95"], f"166 {b} pairing envelope", checks)
            same([min(x[0] for x in ordinary), max(x[1] for x in ordinary)], env["ordinary_95"], f"166 {b} pairing ordinary envelope", checks)
        w = pop["conditional_disjoint_welch"]
        wm = model(f"166 {b} conditional disjoint-arm Welch", w["estimate"], w["se"], w["df"])
        same(gain, wm["center"], f"166 {b} Welch gain", checks)
        if wm["se"] is not None:
            same(interval(wm["center"], wm["se"], wm["df"], alpha, 1), w["ordinary_95"], f"166 {b} Welch ordinary", checks)
            same(interval(wm["center"], wm["se"], wm["df"], alpha, m), w["familywise_95"], f"166 {b} Welch familywise", checks)
            ordinary.append(w["ordinary_95"])
        mods.append(wm)
        union = None
        if all(x["se"] is not None for x in mods):
            union = [min(num(x[0], "166 ordinary") for x in ordinary), max(num(x[1], "166 ordinary") for x in ordinary)]
        comps[b] = {"gain": gain, "models": mods, "original_ordinary_95": union}
    return {
        "study": "166", "experiment": "exp_166_isolate_transfer", "candidate": "unscaled three-donor aortic empirical ERG response (24 h external)",
        "method": ("union over all six one-to-one pairings (paired t, df 2) and the conditional disjoint-arm "
                   "Welch model, Bonferroni over 4 comparators per sampling model"),
        "family_size": m,
        "units": {"isolates_per_arm": len(p["pairings"][0]["treated_control_pairs"]), "pairings": len(p["pairings"])},
        "genes": int(p["coverage"]["scored_genes"]),
        "registered_margin": num(d["minimum_gain"], "166 minimum_gain"),
        "receipt_status": {"experiment": d["status"], "primary_24h": p["status"]},
        "source_decision": f"{p['finite_decision']}; population_qualified={p['population_qualified']}",
        "comparators": comps, "checks": checks,
    }


def study_167(root, alpha):
    doc = load(root, "167")
    d = doc["exp_167_tissue_transfer"]
    p = d["primary"]
    design = d["registration"]["design"]
    if design["comparators"] != ["zero", "aortic", "mean", "ridge", "knn"] or num(design["alpha"], "167 alpha") != alpha:
        raise ValueError(f"167: unexpected comparator family {design['comparators']}")
    if p["status"] != "completed":
        raise ValueError(f"167: primary record status {p['status']!r}")
    m, checks, comps = 5, [], {}
    for b in design["comparators"]:
        r = p["comparisons"][b]
        gains = [num(g, f"167 {b} donor gain") for g in r["donor_gains"].values()]
        if len(gains) != 2:
            raise ValueError(f"167 {b}: expected two donor gains")
        df = len(gains) - 1
        same(mean(gains), r["mean_gain"], f"167 {b} mean gain", checks)
        same(abs(gains[0] - gains[1]) / 2, r["se"], f"167 {b} SE", checks)
        mod = model(f"167 {b} paired donor t", r["mean_gain"], r["se"], df)
        bs = r["bonferroni_simultaneous_95"]
        same(crit(alpha, m, df), bs["t"], f"167 {b} t", checks)
        same(crit(alpha, m, df) * mod["se"], bs["half_width"], f"167 {b} half-width", checks)
        same(interval(mod["center"], mod["se"], mod["df"], alpha, m), [bs["lower"], bs["upper"]], f"167 {b} interval", checks)
        comps[b] = {"gain": mod["center"], "models": [mod], "original_ordinary_95": None}
    return {
        "study": "167", "experiment": "exp_167_tissue_transfer", "candidate": "unscaled 24 h umbilical-vein ERG response",
        "method": "paired t over two donors (df 1), Bonferroni over 5 comparators",
        "family_size": m,
        "units": {"paired_donors": 2},
        "genes": int(p["genes"]["scored"]),
        "registered_margin": num(design["minimum_gain"], "167 minimum_gain"),
        "receipt_status": {"experiment": d["status"], "primary": p["status"],
                           "collection": doc["collection"]["status"], "collection_note": doc["collection"]["note"]},
        "source_decision": p["classification"]["pattern"],
        "comparators": comps, "checks": checks,
    }


# ------------------------------------------------------------- bounds and pooling

def comparator_bounds(comp, m, alpha):
    """Widest union over the comparison's admissible sampling models; None if any lacks an SE."""
    if any(x["se"] is None for x in comp["models"]):
        return None
    ivs = [interval(x["center"], x["se"], x["df"], alpha, m) for x in comp["models"]]
    return [min(v[0] for v in ivs), max(v[1] for v in ivs)]


def envelope(study, alpha):
    """Selection-aware bound for min over comparators: [min lower, min upper]."""
    bounds = {b: comparator_bounds(c, study["family_size"], alpha) for b, c in study["comparators"].items()}
    if any(v is None for v in bounds.values()):
        return bounds, None
    return bounds, [min(v[0] for v in bounds.values()), min(v[1] for v in bounds.values())]


def best(study):
    name = min(study["comparators"], key=lambda b: study["comparators"][b]["gain"])
    return name, study["comparators"][name]["gain"]


def classify(bounds, margin):
    if bounds is None:
        return "UNAVAILABLE"
    if bounds[1] < margin:
        return "REFUTED"  # useful gain at the margin excluded for this conditional comparison
    if bounds[0] > margin:
        return "ESTABLISHED_GAIN"
    return "INCONCLUSIVE"


def study_row(study, alpha, n_studies, margin):
    alpha_study = alpha / n_studies
    original_bounds, original_env = envelope(study, alpha)
    expanded_bounds, expanded_env = envelope(study, alpha_study)
    name, gain = best(study)
    comps = {}
    for b, c in study["comparators"].items():
        e = expanded_bounds[b]
        comps[b] = {
            "gain": c["gain"],
            "sampling_models": len(c["models"]),
            "original_ordinary_95": c["original_ordinary_95"],
            "original_family_95": original_bounds[b],
            "expanded": e,
            "expanded_half_width": None if e is None else (e[1] - e[0]) / 2,
            "expanded_upper_below_margin": None if e is None else e[1] < margin,
        }
    best_exp = expanded_bounds[name]
    best_orig = original_bounds[name]
    row = {k: study[k] for k in ("study", "experiment", "candidate", "method", "family_size", "units", "genes",
                                 "registered_margin", "receipt_status", "source_decision")}
    row.update({
        "comparators": comps,
        "best_baseline": {"comparator": name, "gain": gain, "original_family_95": best_orig, "expanded": best_exp},
        "selection_aware_envelope": {"original": original_env, "expanded": expanded_env},
        "conditional_precision": {
            "best_comparator_original_half_width": None if best_orig is None else (best_orig[1] - best_orig[0]) / 2,
            "best_comparator_expanded_half_width": None if best_exp is None else (best_exp[1] - best_exp[0]) / 2,
            "expanded_envelope_width": None if expanded_env is None else expanded_env[1] - expanded_env[0],
            "expanded_two_sided_alpha_per_study": alpha_study,
            "expanded_two_sided_alpha_per_interval": alpha_study / study["family_size"],
        },
        "point_at_or_above_margin": gain >= margin,
        "expanded_upper_below_margin": None if expanded_env is None else expanded_env[1] < margin,
        "classification_at_margin": classify(expanded_env, margin),
        "reproduction": {"checks": len(study["checks"]), "max_abs_diff": max(study["checks"])},
    })
    return row


def portfolio(studies, alpha, margin):
    """Equal-benchmark mean of best-baseline gains with the averaged extremal bounds."""
    n = len(studies)
    envs = {s["study"]: envelope(s, alpha / n)[1] for s in studies}
    point = mean([best(s)[1] for s in studies])
    missing = sorted(k for k, v in envs.items() if v is None)
    bounds = None if missing else [mean([v[0] for v in envs.values()]), mean([v[1] for v in envs.values()])]
    if bounds is None:
        decision = f"interval unavailable: missing population components in {missing}"
    elif bounds[1] < margin:
        decision = "REFUTED: conditional upper limit below the margin for this historical portfolio"
    elif bounds[0] > margin:
        decision = "gain at the margin supported: conditional lower limit above the margin"
    else:
        decision = "INCONCLUSIVE: conditional interval crosses the margin"
    return {
        "studies": [s["study"] for s in studies],
        "n_studies": n,
        "two_sided_alpha_per_study": alpha / n,
        "mean_best_baseline_gain": point,
        "point_minus_margin": point - margin,
        "point_at_or_above_margin": point >= margin,
        "conditional_interval": bounds,
        "unavailable_studies": missing,
        "decision": decision,
    }


# ----------------------------------------------------------------------- summary

def summarize(root: pathlib.Path) -> dict:
    root = pathlib.Path(root)
    design = yaml.safe_load((root / "experiments" / "batch_168" / "design.yaml").read_text())
    alpha = num(design["alpha"], "168 alpha")
    margin = num(design["historical_margin"], "168 historical_margin")
    order = [str(x) for x in design["external_benchmarks"]]
    if order != ["146", "150", "153", "157", "158", "164", "166", "167"] or int(design["distinct_unperturbed_surrogate"]) != 77:
        raise ValueError(f"168 design roster differs from the registered brief: {order}")

    builders = {"146": study_146, "150": study_150, "153": study_153, "157": study_157,
                "158": lambda r, a: study_158(r, a, "direct"), "164": study_164,
                "166": study_166, "167": study_167}
    studies = [builders[s](root, alpha) for s in order]
    for s in studies:
        if s["registered_margin"] != margin:
            raise ValueError(f"{s['study']}: registered margin {s['registered_margin']} differs from {margin}")
    knn_158 = study_158(root, alpha, "knn")
    n = len(studies)
    rows = {s["study"]: study_row(s, alpha, n, margin) for s in studies}

    # Leave-one-benchmark-out: each 7-study portfolio carries its own 0.05/7 per-study allocation.
    loo = {s["study"]: portfolio([t for t in studies if t is not s], alpha, margin) for s in studies}
    loo_points = [v["mean_best_baseline_gain"] for v in loo.values()]
    loo_bounds = [v["conditional_interval"] for v in loo.values() if v["conditional_interval"] is not None]

    # 077: unperturbed sample-label MYOG surrogate, kept separate from the external portfolio.
    e077 = load(root, "077")["exp_077_myod1_linear"]
    r077 = e077["primary"]["targets"]["MYOG"]["R"]
    m077 = num(e077["parameters"]["min_median_R"], "077 min_median_R")
    s077 = {
        "experiment": "exp_077_myod1_linear",
        "role": "unperturbed sample-label folds with a relative-error margin; not a measured perturbation holdout",
        "median_relative_gain": num(r077["median"], "077 R median"),
        "fold_range_relative_gain": [num(r077["min"], "077 R min"), num(r077["max"], "077 R max")],
        "eligible_folds": int(e077["primary"]["targets"]["MYOG"]["eligible_folds"]),
        "registered_margin": m077,
        "source_classification": e077["primary"]["classification"],
        "note": "fold range is not a sampling interval; no interval is reported",
    }

    # 166 within-preparation repeatability: positive, non-external, separate.
    w166 = load(root, "166")["exp_166_donor_repeatability"]
    rep = w166["repeatability"]
    fold_gains = {k: num(v["gain_vs_zero"], f"166 within {k}") for k, v in rep["folds"].items()}
    checks = []
    same(mean(list(fold_gains.values())), rep["mean_gain"], "166 within mean", checks)
    same([min(fold_gains.values()), max(fold_gains.values())], rep["gain_range"], "166 within range", checks)
    within = {
        "experiment": "exp_166_donor_repeatability",
        "role": "within-preparation leave-one-donor-out repeatability against zero; positive and non-external",
        "donor_gains_vs_zero": fold_gains,
        "mean_gain": num(rep["mean_gain"], "166 within mean"),
        "gain_range": [float(x) for x in rep["gain_range"]],
        "registered_margin": num(w166["minimum_gain"], "166 within margin"),
        "source_decision": rep["finite_decision"],
        "population": rep["population"],
    }

    # Descriptive nine-test margin index (no interval: 077 supplies no sampling variance).
    index = {sid: rows[sid]["best_baseline"]["gain"] / rows[sid]["registered_margin"] for sid in order}
    index["077"] = s077["median_relative_gain"] / m077

    external_points = {sid: rows[sid]["best_baseline"]["gain"] for sid in order}
    expanded_below = [sid for sid in order if rows[sid]["expanded_upper_below_margin"] is True]
    expanded_above = [sid for sid in order if rows[sid]["classification_at_margin"] == "ESTABLISHED_GAIN"]
    primary = portfolio(studies, alpha, margin)

    adverse = []
    for sid in order:
        r = rows[sid]
        if r["best_baseline"]["gain"] < 0:
            adverse.append(f"{sid}: candidate lost to {r['best_baseline']['comparator']} "
                           f"(best-baseline gain {r['best_baseline']['gain']:.6g})")
        elif not r["point_at_or_above_margin"]:
            adverse.append(f"{sid}: best-baseline gain {r['best_baseline']['gain']:.6g} below the {margin} margin")
    if s077["median_relative_gain"] < m077:
        adverse.append(f"077: median relative gain {s077['median_relative_gain']:.6g} below its {m077} margin "
                       f"(source {s077['source_classification']})")
    for s in studies:
        bad = {k: v for k, v in s["receipt_status"].items()
               if k != "collection_note" and v not in ("completed", "complete", "evaluable", "verified")}
        if bad:
            adverse.append(f"{s['study']}: receipt status fields not 'completed': {bad}")
    if primary["conditional_interval"] is not None and primary["conditional_interval"][1] >= margin:
        adverse.append("portfolio: expanded conditional upper limit does not exclude the margin; precision insufficient")

    return {
        "experiment": EXPERIMENT,
        "protocol": "experiments/batch_168/brief.md (G1 historical fixed-benchmark synthesis)",
        "alpha": alpha,
        "margin": margin,
        "units": "squared log2-expression error reduction (comparator MSE minus candidate MSE); larger is better",
        "method": {
            "best_baseline_gain": "minimum over registered comparators of (comparator error - candidate error)",
            "original_intervals": "reproduced from source SE, df and source family size at the source alpha before use",
            "expanded_intervals": "two-sided alpha/8 per study, split Bonferroni over the source family; same source method",
            "selection_aware_envelope": "[minimum lower endpoint, minimum upper endpoint] over comparators",
            "portfolio_interval": ("average of per-study extremal envelope bounds; union bound, no between-study "
                                   "independence assumed; conditional on each source sampling model"),
            "random_seeds": None,
            "fitted_models": None,
        },
        "studies": rows,
        "threshold_counts": {
            "external_studies": n,
            "point_best_baseline_at_or_above_margin": sum(g >= margin for g in external_points.values()),
            "point_best_baseline_negative": sum(g < 0 for g in external_points.values()),
            "expanded_upper_below_margin": len(expanded_below),
            "expanded_upper_below_margin_studies": expanded_below,
            "expanded_lower_above_margin": len(expanded_above),
            "inconclusive_studies": [sid for sid in order if rows[sid]["classification_at_margin"] == "INCONCLUSIVE"],
            "unavailable_studies": [sid for sid in order if rows[sid]["classification_at_margin"] == "UNAVAILABLE"],
        },
        "portfolio": primary,
        "sensitivity": {
            "158_alternative_knn_candidate": {
                "study_158": study_row(knn_158, alpha, n, margin),
                "portfolio": portfolio([knn_158 if s["study"] == "158" else s for s in studies], alpha, margin),
            },
            "leave_one_out": loo,
            "leave_one_out_range": {
                "mean_best_baseline_gain": [min(loo_points), max(loo_points)],
                "lowest_lower_limit": min(b[0] for b in loo_bounds) if loo_bounds else None,
                "highest_upper_limit": max(b[1] for b in loo_bounds) if loo_bounds else None,
                "smallest_upper_limit": min(b[1] for b in loo_bounds) if loo_bounds else None,
            },
            "without_167": loo["167"],
        },
        "separate": {
            "077_surrogate": s077,
            "166_within_preparation": within,
            "153_specificity_control": studies[order.index("153")]["specificity_control"],
        },
        "nine_test_margin_index": {
            "per_test": index,
            "equal_weight_mean": mean(list(index.values())),
            "note": "descriptive only; averages heterogeneous operational tests; no biological unit; no interval",
        },
        "adverse_evidence": adverse,
        "g1_biological": {
            "classification": "INCONCLUSIVE",
            "missing_inputs": [
                "independent muscle perturbation responses with linked repair and adverse readouts",
                "scored standard-model (GEARS, scGPT) arms: NOT RUN, no estimates",
            ],
            "note": ("historical outcomes measure RNA prediction error in endothelial and other cultures; an absent "
                     "standard-model score or muscle measurement is an unresolved input, not a negative measurement"),
        },
    }
