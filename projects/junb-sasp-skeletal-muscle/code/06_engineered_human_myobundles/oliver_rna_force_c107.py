"""H193A, the finite donor census registered. Local CPU, standard library only."""
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import re
import shlex
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from heapq import nlargest
from pathlib import Path
from statistics import fmean, geometric_mean, median

EXP = "exp_193_oliver"
BATCH = Path("experiments/batch_193")
NAS = Path("<DATA_ROOT>")
PIN = "5b874b485d98f649e33f3230e235a503df542244"
DOCS = {
    "brief.md": "fd55503dddb6a73daa2d93f33217cfeffb8d8a4cdd79ae1cea38f302d9fe7680",
    "design.yaml": "2beb4431393e13b67f6f8b4cece9142c7bb4bb77c2cbe3ad777912f9c3e88945",
    "inputs.json": "2b957236fbe3388fa253ecec71793333ecbd8889e7d36f003a31d20e04b50991",
}
# All choices below are fixed by brief.md and design.yaml. The primary score and
# the 5/4 sensitivity margin reproduce batch 189, including exact comparisons.
DONORS = ("C107", "C109", "C111")
NT, IFN, IL6 = ARMS = ("untreated", "IFN", "IL6")
EXPOSED = (IFN, IL6)
CONTRASTS = ((IFN, NT), (IL6, NT), (IL6, IFN))
PANEL = tuple("CCL2 CXCL1 CXCL2 CXCL3 CXCL6 IL6 CXCL8 SERPINE1 MMP1 MMP3 PLAU PLAUR".split())
OTHER = ("COL1A1", "COL3A1", "FN1", "JUNB", "ATF3", "CEBPB")
MARKERS = ("panel", *PANEL, *OTHER)
MILLION = 1_000_000
RAW, CSA, SPEC = "raw_force_mN", "live_cross_section_mm2", "specific_force_mN_per_mm2"
NUC, PP, AREA = "nuclear_fraction", "nuclear_change_pp", "longitudinal_SAA_area_mm2"
CATEGORIES = ("matches force", "matches nuclear fraction", "RNA tie", "unavailable", "cannot distinguish")
DISCORDANT = {"C111/IFN", "C107/IL6", "C109/IL6"}
MATRIX = "GSE283881_Counts.txt.gz"
SOFT = "GSE283881_family.soft.gz"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    require(type(value) in (int, float) and math.isfinite(value), f"Expected a finite number, got {value!r}")
    return value


def sha(data):
    return hashlib.sha256(data).hexdigest()


def nas_mount(path):
    mount = subprocess.check_output(
        ["findmnt", "--noheadings", "--raw", "--target", str(path), "--output", "TARGET,FSTYPE"],
        text=True,
    ).splitlines()
    require(f"{NAS} cifs" in mount and path.is_relative_to(NAS), f"Expected CIFS NAS for {path}: {mount}")


def checked(errors, scope, fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        errors[scope] = f"{type(exc).__name__}: {exc}"
        return None


def read_sources(root, result):
    data_root = (root / "data").resolve(strict=True)
    nas_mount(data_root)
    registration = {}
    for name, expected in DOCS.items():
        data = (root / BATCH / name).read_bytes()
        actual = result["registration_sha256"][name] = sha(data)
        require(actual == expected, f"Registration digest mismatch for {name}")
        registration[name] = data

    def read_input(entry):
        path = (root / entry["path"]).resolve(strict=True)
        require(path.is_relative_to(data_root), f"Source outside NAS data tree: {path}")
        nas_mount(path)
        data = path.read_bytes()
        actual = result["input_sha256"][entry["path"]] = sha(data)
        require(actual == entry["sha256"], f"Input digest mismatch for {path}")
        return data

    sources = {}
    for entry in json.loads(registration["inputs.json"]):
        name = Path(entry["path"]).name
        if name in {f"{g}.hgnc.json" for g in OTHER}:
            sources[name] = checked(result["errors"], name, read_input, entry)
        else:
            sources[name] = read_input(entry)
    return sources


def sample_inventory(data, columns):
    """Join by the actual header, then cross-check title, treatment, genotype and GSM."""
    samples = {}
    current = None
    for line in gzip.decompress(data).decode().splitlines():
        if line.startswith("^"):
            current = None
            if line.startswith("^SAMPLE = "):
                gsm = line.removeprefix("^SAMPLE = ")
                require(gsm not in samples, f"Duplicate SOFT accession {gsm}")
                current = samples[gsm] = defaultdict(list)
        elif current is not None and line.startswith("!Sample_"):
            field, value = line.removeprefix("!Sample_").split(" = ", 1)
            current[field].append(value)

    def one(values):
        require(len(values) == 1, f"Expected exactly one SOFT value: {values}")
        return values[0]

    # Literal GEO metadata. Keep the sample letter: it identifies the deposited library.
    aliases = {f"{d}-IFN_IL6-{s}": f"{d}-IFN-IL6-{s}" for d, s in
               zip((*DONORS, "R104", "R106", "R109"), "DHLPTX", strict=True)}
    treatments = {
        "untreated": ("NT", NT, "Untreated (NT)"),
        "Interferon-g": ("IFN", IFN, "IFN"),
        "IL-6": ("IL6", IL6, "IL-6"),
        "Interferon-g+IL-6": ("IFN-IL6", "IFN-IL6", "IFN_IL-6"),
    }
    inventory, seen_aliases, by_key = {}, set(), {}
    for gsm, rec in samples.items():
        def subfield(field, prefix):
            return one([v.removeprefix(prefix).strip() for v in rec[field] if v.startswith(prefix)])

        require(one(rec["geo_accession"]) == gsm and one(rec["series_id"]) == "GSE283881", gsm)
        species = one(rec["organism_ch1"])
        require(species == "Homo sapiens" and one(rec["taxid_ch1"]) == "9606", gsm)
        title = one(rec["title"])
        declared = subfield("description", "column name in Counts.txt:")
        library = subfield("description", "Library name:")
        require(library == declared, f"{gsm}: library and count column disagree")
        col = aliases.get(declared, declared)
        if col != declared:
            seen_aliases.add(declared)
        require(col in columns and col not in inventory, f"{gsm}: unknown or repeated header {col}")
        donor, suffix = col.split("-", 1)
        token, letter = suffix.rsplit("-", 1)
        treatment = subfield("characteristics_ch1", "treatment:")
        expected_token, arm, title_arm = treatments[treatment]
        title_donor = donor if donor in DONORS else {"R104": "RA104", "R106": "RA106", "R109": "RA109"}[donor]
        require(token == expected_token and " ".join(title.split()) == f"{title_donor} {title_arm}", gsm)
        genotype = subfield("characteristics_ch1", "genotype:")
        require(genotype == ("WT" if donor in DONORS else "Rheumatoid arthritis"), gsm)
        assembly = subfield("data_processing", "Assembly:")
        measurement = subfield("data_processing", "Supplementary files format and content:")
        require("GRCh38v93" in assembly and "raw counts for each sample" in measurement, f"{gsm}: scale/assembly")
        require((donor, arm) not in by_key, f"Duplicate pooled library for {donor}/{arm}")
        by_key[donor, arm] = col
        inventory[col] = dict(gsm=gsm, count_header=col, declared_column=declared, library_name=library,
                              donor=donor, title=title, arm=arm, treatment=treatment, genotype=genotype,
                              sample_letter=letter, species=species, assembly=assembly, measurement=measurement,
                              primary=donor in DONORS and arm in ARMS,
                              pooled_bundles=3 if (donor, arm) == ("C111", IFN) else 4)
    require(len(inventory) == len(columns) == 24 and inventory.keys() == set(columns), "24-column bijection failed")
    require(seen_aliases == aliases.keys(), "Combination-arm alias inventory differs")
    require({r["sample_letter"] for r in inventory.values()} == set("ABCDEFGHIJKLMNOPQRSTUVWX"), "Sample letters")
    require(all((d, a) in by_key for d in DONORS for a in ARMS), "Missing primary donor/arm")
    return {c: inventory[c] for c in columns}, by_key


def raw_integer(token):
    if token.isascii() and token.isdecimal():
        return int(token)
    try:
        n = Decimal(token)
        if n.is_finite() and n >= 0 and n == n.to_integral_value():
            return int(n)
    except InvalidOperation:
        pass
    raise ValueError(f"Invalid raw gene count {token!r}")


def read_counts(data, soft, result):
    matrix = {}
    with gzip.open(io.BytesIO(data), "rt", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        identifier, *columns = next(rows)
        require(identifier == "gene_id" and len(set(columns)) == len(columns), "Invalid matrix header")
        inventory, by_key = sample_inventory(soft, columns)
        result["libraries"] = inventory
        invalid = Counter()
        for gene, *tokens in rows:
            require(re.fullmatch(r"ENSG[0-9]+", gene) and gene not in matrix, f"Invalid/duplicate row {gene!r}")
            require(len(tokens) == len(columns), f"Wrong number of counts for {gene}")
            counts = []
            for col, token in zip(columns, tokens, strict=True):
                try:
                    counts.append(raw_integer(token))
                except ValueError as exc:
                    counts.append(None)
                    invalid[col] += 1
                    result["errors"].setdefault(f"counts/{col}", f"{gene}: {exc}")
            matrix[gene] = counts

    require(matrix, "Empty gene matrix")
    totals, qc = {}, {}
    for i, col in enumerate(columns):
        vals = [row[i] for row in matrix.values() if row[i] is not None]
        total = sum(vals) if not invalid[col] else None
        if total == 0:
            result["errors"][f"counts/{col}"] = "Nonpositive library total"
        totals[col] = total if total and total > 0 else None
        zeros = vals.count(0)
        qc[col] = dict(library_total=total, invalid_counts=invalid[col], observed_counts=len(vals),
                       detected_genes=len(vals)-zeros, observed_zeros=zeros,
                       zero_fraction=zeros/len(matrix) if not invalid[col] else None,
                       observed_count_range=[min(vals), max(vals)] if vals else None,
                       largest_gene_share=max(vals)/total if total else None,
                       top_ten_gene_share=sum(nlargest(10, vals))/total if total else None)
    result["characterization"] = dict(matrix_shape=[len(matrix), len(columns)], gene_id_header=identifier,
                                      count_headers=columns, by_library=qc,
                                      concentration_definition="Fractions of assigned counts in the largest gene and "
                                                               "the ten largest genes; descriptive QC only.")
    require(any(totals[by_key[d, a]] is not None for d in DONORS for a in ARMS), "No verified primary scale")
    return matrix, columns, by_key, totals


def gene_map(sources, matrix, errors):
    pinned = json.loads(sources["hgnc_ids.json"])
    genes = {name: pinned[name] for name in PANEL}
    require(len(set(genes.values())) == len(PANEL) and all(g in matrix for g in genes.values()),
            "Missing or nonunique primary panel count row")

    def other_id(name):
        response = json.loads(sources[f"{name}.hgnc.json"])["response"]
        require(response["numFound"] == len(response["docs"]) == 1, name)
        doc = response["docs"][0]
        gid = doc["ensembl_gene_id"]
        require(doc["symbol"] == name and doc["status"] == "Approved" and gid in matrix, name)
        require(name not in pinned or pinned[name] == gid, f"Conflicting HGNC ID for {name}")
        return gid

    secondary = {g: checked(errors, g, other_id, g) for g in OTHER}
    multiplicity = Counter(secondary.values())
    for g, gid in secondary.items():
        if gid is not None and (gid in genes.values() or multiplicity[gid] != 1):
            errors[g] = f"Repeated Ensembl gene ID {gid}"
            secondary[g] = None
    return {**genes, **secondary}


@dataclass(frozen=True)
class Score:
    value: float
    # Exact product of (1+CPM) for comparisons, following batch 189.
    product: Fraction | None
    n: int


def score(counts, denominator, exact=True):
    if denominator is None or any(c is None for c in counts):
        return None
    require(finite(denominator) > 0, "Nonpositive normalization scale")
    n = len(counts)
    value = finite(fmean(math.log2(1 + MILLION*c/denominator) for c in counts))
    product = None
    if exact:
        product = Fraction(math.prod(denominator + MILLION*c for c in counts), denominator**n)
    return Score(value, product, n)


def difference(after, before):
    if after is None or before is None:
        return None
    change = finite(after.value - before.value)
    if after.product is not None:
        ratio = after.product / before.product
        if ratio == 1:
            return 0.0
        if abs(change) < 1e-10:  # Batch 189 display precision guard only.
            return finite(math.log1p(float(ratio - 1)) / (after.n * math.log(2)))
    return change


def above(after, before, margin):
    if after is None or before is None:
        return None
    if after.product is not None:
        return after.product > before.product * margin**after.n
    return after.value - before.value > math.log2(margin)


def criteria(levels, forces, margin):
    checks = {"IFN_specific_force_down": None if forces[IFN] is None else forces[IFN] < 0,
              "IL6_specific_force_up": None if forces[IL6] is None else forces[IL6] > 0}
    for arm in EXPOSED:
        exposed, untreated = levels[arm], levels[NT]
        rise = above(exposed, untreated, margin)
        if untreated is None and exposed is not None:
            # One common untreated score must be >= 0 and below BOTH exposed scores
            # minus the margin. Zero witnesses feasibility when both upper limits allow it.
            zero = Score(0.0, Fraction(1), exposed.n)
            if not above(exposed, zero, margin):
                rise = False
        checks[f"{arm}_score_above_margin"] = rise
    return checks


def bounds(states):
    yes = [d for d, s in states.items() if s is True]
    no = [d for d, s in states.items() if s is False]
    unknown = [d for d, s in states.items() if s is None]
    low, high = len(yes), len(yes) + len(unknown)
    return dict(confirmed=yes, excluded=no, unresolved=unknown, bounds=[low, high],
                exact_count=low if low == high else None,
                decision="POSITIVE" if low else "NEGATIVE" if not high else "INCONCLUSIVE")


def classify(scores, forces, margin=Fraction(1)):
    tests = {d: criteria(scores[d], forces[d], margin) for d in DONORS}
    states = {}
    for d, row in tests.items():
        values = row.values()
        states[d] = False if False in values else None if None in values else True
    return {**bounds(states), "criteria_by_donor": tests}


def panel_scores(genes, matrix, index, scales, names=PANEL, exact=True):
    return {d: {a: score([matrix[genes[g]][index[d, a]] for g in names], scales[d, a], exact)
                for a in ARMS} for d in DONORS}


def delta_key(a, b):
    return f"{a}_minus_{b}"


def score_changes(scores):
    return {d: {delta_key(a, b): difference(scores[d][a], scores[d][b]) for a, b in CONTRASTS}
            for d in DONORS}


def score_report(scores, forces, reference=None, margin=Fraction(1)):
    changes = score_changes(scores)
    record = dict(levels={d: {a: s.value if s is not None else None for a, s in arms.items()}
                          for d, arms in scores.items()}, changes=changes, **classify(scores, forces, margin))
    if reference is not None:
        record["classification_changed_donors"] = [d for d in DONORS if any(
            (d in record[k]) != (d in reference[k]) for k in ("confirmed", "excluded"))]
        record["direction_disagreements"] = [f"{d}/{k}" for d in DONORS for k, v in changes[d].items()
                                            if sign(v) != sign(reference["changes"][d][k])]
    return record


def sign(value):
    return None if value is None else (value > 0) - (value < 0)


def nullable(value):
    return None if value is None else finite(value)


def gene_measurement(gene, matrix, index, scales):
    levels, changes = {}, {}
    for d in DONORS:
        levels[d], changes[d], normalized = {}, {}, {}
        for a in ARMS:
            c = None if gene is None else matrix[gene][index[d, a]]
            total = scales[d, a]
            s = normalized[a] = score([c], total)
            levels[d][a] = dict(raw_count=c, cpm=finite(MILLION*c/total) if s is not None else None,
                                log2_1_plus_cpm=s.value if s is not None else None)
        for a, b in CONTRASTS:
            row = {}
            for key in ("raw_count", "cpm"):
                x, y = levels[d][a][key], levels[d][b][key]
                row[key] = None if x is None or y is None else finite(x-y)
            row["log2_1_plus_cpm"] = difference(normalized[a], normalized[b])
            changes[d][delta_key(a, b)] = row
    return dict(ensembl_id=gene, levels=levels, changes=changes)


def median_ratio(genes, matrix, index, scales, forces, primary, transcripts, errors):
    # Preregistration: positive in ALL nine libraries, median of gene-wise ratios.
    keys = list(index)
    columns = [index[k] for k in keys]
    ref_total = finite(geometric_mean([scales[k] for k in keys]))
    ratios = {k: [] for k in keys}
    for row in matrix.values():
        values = [row[i] for i in columns]
        if any(c is None or c <= 0 for c in values):
            continue
        ref = finite(geometric_mean(values))
        for k, c in zip(keys, values, strict=True):
            ratios[k].append(finite(c/ref))
    eligible = len(ratios[keys[0]])
    require(eligible > 0, "No positive-in-all-nine genes for size factors")
    factors = {k: finite(median(rs)) for k, rs in ratios.items()}
    require(all(sf > 0 for sf in factors.values()), "Invalid median-of-ratios size factor")
    adjusted = {k: finite(sf * ref_total) for k, sf in factors.items()}
    scores = panel_scores(genes, matrix, index, adjusted, exact=False)

    def marker_changes(symbol):
        adjusted_levels = panel_scores(genes, matrix, index, adjusted, [symbol], exact=False)
        changes = score_changes(adjusted_levels)
        original = transcripts[symbol]["changes"]
        disagreements = [f"{d}/{k}" for d, row in changes.items() for k, delta in row.items()
                         if sign(delta) != sign(original[d][k]["log2_1_plus_cpm"])]
        return dict(changes=changes, direction_disagreements=disagreements)

    markers = {g: checked(errors, f"median_of_ratios/{g}", marker_changes, g)
               if gene is not None and transcripts[g] is not None else None for g, gene in genes.items()}
    return dict(eligible_genes=eligible, geometric_mean_library_total=ref_total,
                transcripts=markers,
                scale="log2(1 + 10^6 * count / (size factor * geometric mean library total))",
                size_factors={d: {a: factors[d, a] for a in ARMS} for d in DONORS},
                **score_report(scores, forces, primary))


def bundle_omissions(phenotypes, scores, forces):
    baseline = classify(scores, forces)
    scenarios = {"baseline": {"omitted": None, "force_changes": forces, **baseline}}
    for d, profile in phenotypes.items():
        # Each roster key is a physical bundle WITHIN an arm. The same bundle label
        # in another arm is a different omission. Do not cross independent extrema.
        rosters = {a: set(profile["arms"][a]["force_sources"][0]["bundle_rows"]) for a in ARMS}
        per_arm = {}
        for a in EXPOSED:
            table = {}
            for row in profile["single_bundle_influence"][a]["omissions"]:
                key = row["arm"], row["bundle"]
                require(key not in table, f"Duplicate omission {d}/{a}/{key}")
                table[key] = nullable(row["change"])
            require(set(table) == {(arm, b) for arm in (NT, a) for b in rosters[arm]},
                    f"Incomplete or extra omission keys {d}/{a}")
            per_arm[a] = table
        for arm in ARMS:
            for bundle in sorted(rosters[arm]):
                key = arm, bundle
                deltas = {a: per_arm[a].get(key, forces[d][a]) for a in EXPOSED}
                changed = {**forces, d: deltas}
                scenarios[f"{d}/{arm}/{bundle}"] = dict(omitted=dict(donor=d, arm=arm, bundle=bundle),
                                                        force_changes=changed, **classify(scores, changed))
    rows = list(scenarios.values())
    donor_bounds = {d: [int(all(d in s["confirmed"] for s in rows)),
                        int(any(d not in s["excluded"] for s in rows))] for d in DONORS}
    low, high = min(s["bounds"][0] for s in rows), max(s["bounds"][1] for s in rows)
    return dict(scenarios=scenarios, roster_count_bounds=[low, high], donor_bounds=donor_bounds,
                guaranteed_across_scenarios=low >= 1, possible_across_scenarios=high >= 1,
                individually_stable_witnesses=[d for d in DONORS if donor_bounds[d][0]])


def alignment(primary, transcripts, profiles, errors):
    rows, summary = {}, {m: {c: [] for c in CATEGORIES} for m in MARKERS}
    discordant = []
    for d in DONORS:
        for a in EXPOSED:
            key, contrast = f"{d}/{a}", delta_key(a, NT)
            physical = profiles[d]["contrasts"][contrast]
            native = {m: checked(errors, f"{key}/{m}", nullable, physical[m])
                      for m in (RAW, CSA, SPEC, PP, AREA)}
            force, nuclei = native[SPEC], native[PP]
            fs, ns = sign(force), sign(nuclei)
            if fs in (-1, 1) and ns == -fs:
                discordant.append(key)
            markers = {}
            for m in MARKERS:
                if m == "panel":
                    delta = primary["changes"][d][contrast]
                else:
                    transcript = transcripts[m]
                    delta = None if transcript is None else transcript["changes"][d][contrast]["log2_1_plus_cpm"]
                rs = sign(delta)
                if None in (fs, ns, rs):
                    category = "unavailable"
                elif 0 in (fs, ns) or fs == ns:
                    category = "cannot distinguish"
                elif rs == 0:
                    category = "RNA tie"
                else:
                    category = "matches force" if rs == fs else "matches nuclear fraction"
                markers[m] = dict(relative_RNA_change=delta, category=category)
                summary[m][category].append(key)
            rows[key] = {**native, "markers": markers}
    counts = {m: {c: len(keys) for c, keys in groups.items()} for m, groups in summary.items()}
    discordant_by_marker = {m: {c: [k for k in keys if k in discordant] for c, keys in groups.items()}
                            for m, groups in summary.items()}
    if set(discordant) != DISCORDANT:
        errors["microscopy/discordant_keys"] = f"Registered physical-sign inventory differs: {discordant}"
    return dict(rows=rows, counts_across_six=counts, keys_by_category=summary, discordant_keys=discordant,
                matches_registered_discordant_keys=set(discordant) == DISCORDANT,
                discordant_keys_by_marker_and_category=discordant_by_marker,
                panel_counts_on_discordant={c: len(keys) for c, keys in discordant_by_marker["panel"].items()})


def persist(path, result):
    temp = path.with_name(".results.json.tmp")
    with temp.open("w", encoding="utf-8") as output:
        json.dump({EXP: result}, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    temp.replace(path)


def measure(root, path, result):
    errors = result["errors"]
    sources = read_sources(root, result)
    archive = json.loads(sources["results.json"])["exp_191_recurrence"]
    require(archive["provenance"]["source_identity_verified"] and set(archive["donors"]) == set(DONORS),
            "Unverified batch 191 physical source/roster")
    profiles = result["phenotypes_batch_191"] = {d: archive["donors"][d] for d in DONORS}
    for d in DONORS:
        require(set(profiles[d]["arms"]) == set(ARMS), f"Physical arm identity {d}")
    forces = {d: {a: nullable(profiles[d]["contrasts"][delta_key(a, NT)][SPEC]) for a in EXPOSED} for d in DONORS}
    matrix, columns, by_key, totals = read_counts(sources[MATRIX], sources[SOFT], result)
    index = {(d, a): columns.index(by_key[d, a]) for d in DONORS for a in ARMS}
    scales = {k: totals[by_key[k]] for k in index}
    genes = result["gene_ids"] = gene_map(sources, matrix, errors)
    scores = panel_scores(genes, matrix, index, scales)
    primary = result["primary"] = score_report(scores, forces)
    primary["force_changes_mN_per_mm2"] = forces
    primary["count_headers"] = {d: {a: by_key[d, a] for a in ARMS} for d in DONORS}
    result["status"] = "primary_completed"
    persist(path, result)

    def secondary(key, fn, *args):
        result[key] = checked(errors, key, fn, *args)
        persist(path, result)
        return result[key]

    transcripts = result["transcripts"] = {
        g: checked(errors, f"transcript/{g}", gene_measurement, gene, matrix, index, scales)
        for g, gene in genes.items()
    }
    persist(path, result)
    secondary("microscopy", alignment, primary, transcripts, profiles, errors)
    secondary("margin_log2_1_25", score_report, scores, forces, primary, Fraction(5, 4))
    omissions = result["omit_one_panel_gene"] = {}

    def omit(symbol):
        reduced = panel_scores(genes, matrix, index, scales, [name for name in PANEL if name != symbol])
        return score_report(reduced, forces, primary)

    for g in PANEL:
        omissions[g] = checked(errors, f"omit/{g}", omit, g)
    persist(path, result)
    secondary("median_of_ratios", median_ratio, genes, matrix, index, scales, forces, primary, transcripts, errors)
    secondary("single_bundle_omissions", bundle_omissions, profiles, scores, forces)


def main():
    root_arg, out_arg = Path(os.environ["MUSCLE193_ROOT"]), Path(os.environ["MUSCLE193_OUTPUT"])
    require(root_arg.is_absolute() and out_arg.is_absolute(), "Expected absolute root and output paths")
    root, out = root_arg.resolve(strict=True), out_arg.resolve(strict=True)
    nas_mount(out)
    require(out.parts[-2:] == BATCH.parts and out.is_dir() and not any(out.iterdir()),
            "MUSCLE193_OUTPUT must be a fresh empty NAS attempt/experiments/batch_193 directory")
    path = out / "results.json"
    result = dict(hypothesis="H193A", status="started", errors={}, registration_commit=PIN,
                  registration_sha256={}, input_sha256={}, script_sha256=sha(Path(__file__).read_bytes()),
                  output=str(path), root=str(root), environment=dict(
                      python=sys.version, executable=sys.executable, platform=platform.platform(),
                      command=shlex.join(sys.orig_argv), provider="local", device="CPU", gpu_used=None,
                      cuda_used=None, configured_seed_count=1, seeds_used=[], deterministic_runs=1,
                      dependencies=["Python standard library", "util-linux findmnt"]),
                  design=dict(source="5b874b4:experiments/batch_193/brief.md and design.yaml", day=14,
                              donors=DONORS, arms=ARMS, panel=PANEL, descriptive_transcripts=OTHER,
                              score="Unweighted mean log2(1 + 10^6 * raw count / all assigned gene counts)",
                              units={RAW: "mN", CSA: "mm² (live)", SPEC: "mN/mm²", NUC: "fraction",
                                     PP: "percentage points", AREA: "mm² (stained area)"},
                              unit="One pooled RNA library per donor-condition; shared untreated donor reference.",
                              inference="Exact finite census; no population intervals or tests."))
    try:
        measure(root, path, result)
    except Exception as exc:
        result["errors"]["execution"] = f"{type(exc).__name__}: {exc}"
        if "primary" not in result:
            result["primary"] = {"decision": "UNINTERPRETABLE", "bounds": None}
    result["status"] = "incomplete" if result["errors"] else "completed"
    persist(path, result)
    print(f"{EXP} {result['status']} {path}", flush=True)
    return int(bool(result["errors"]))


if __name__ == "__main__":
    sys.exit(main())
