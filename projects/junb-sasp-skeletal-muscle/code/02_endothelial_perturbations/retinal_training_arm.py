"""Registered GSE277819 training arm. The caller verifies digests and owns I/O."""

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from math import sqrt

BIOPSY = re.compile(r"(A|BD|BE)_([0-9]+)")
AUTHOR_FIELDS = {"SubjectID", "Group", "TimePoint", "Set", "1_set", "4_set"}
CLASS_LABELS = {"L1_L4": "low", "L1_H4": "medium", "H1_H4": "high"}
PANEL = "panel_score"


class KeyMismatch(ValueError):
    """A readable identity record contradicts the registered prediction."""


def _input(inputs, key):
    if inputs.get(key) is None:
        raise ValueError(f"{key}: digest-verified input unavailable")
    return inputs[key]


def _same_roster(label, actual, expected):
    actual, expected = Counter(actual), Counter(expected)
    if actual != expected:
        raise KeyMismatch(f"{label}: missing {dict(expected - actual)}, "
                          f"extra {dict(actual - expected)}")


def _unique(label, keys):
    duplicates = {key: n for key, n in Counter(keys).items() if n > 1}
    if duplicates:
        raise KeyMismatch(f"duplicate {label}: {duplicates}")


def _header(path):
    # TextIO can decode several lines ahead. Only header bytes are evidence for H090B.
    with gzip.open(path, "rb") as stream:
        line = stream.readline().decode("utf-8")
    columns = next(csv.reader([line], delimiter="\t", strict=True), [])
    if not columns or (len(columns) == 1 and not BIOPSY.fullmatch(columns[0])):
        raise ValueError("unrecognized or empty count header")
    return columns


def _soft_records(path):
    fields = {"!Sample_title": "title", "!Sample_description": "description",
              "!Sample_geo_accession": "accession"}
    records, seen = [], set()
    current = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            tag, _, value = line.rstrip("\r\n").partition(" = ")
            if tag.startswith("^"):
                current = None
                if tag == "^SAMPLE":
                    current = defaultdict(list)
                    current["gsm"].append(value.strip())
                    records.append(current)
            elif current is not None:
                name = fields.get(tag)
                if tag == "!Sample_characteristics_ch1":
                    name, _, value = value.partition(":")
                    if name not in {"participant id", "condition"}:
                        continue
                if name:
                    current[name].append(value.strip())
                    seen.add(name)
    missing = (set(fields.values()) | {"participant id", "condition"}) - seen
    if not records or missing:
        raise ValueError(f"unsupported GEO SOFT schema: {len(records)} SAMPLE records, "
                         f"unrecognized fields {sorted(missing)}")
    return records


def _geo_key(inputs, cfg, audit):
    columns = _header(_input(inputs, "training_counts"))
    audit.update(raw_columns=columns, raw_profiles=len(columns))
    records = _soft_records(_input(inputs, "training_geo"))
    audit["geo_profiles"] = len(records)
    _unique("raw biopsy keys", columns)
    by_title = {}
    for key in columns:
        match = BIOPSY.fullmatch(key)
        if not match:
            raise KeyMismatch(f"unrecognized biopsy key {key!r}")
        by_title[key.replace("_", "")] = key

    samples, by_person = {}, defaultdict(dict)
    _unique("GEO sample accessions", [r["gsm"][0] for r in records])
    for r in records:
        gsm = r["gsm"][0]
        for field in ("title", "description", "participant id", "condition", "accession"):
            if len(r[field]) != 1 or not r[field][0]:
                raise KeyMismatch(f"{gsm}: expected one {field}, found {r[field]}")
        title, desc, pid, condition, acc = (
            r[f][0] for f in ("title", "description", "participant id", "condition", "accession"))
        if not re.fullmatch(r"GSM[0-9]+", gsm) or gsm != acc:
            raise KeyMismatch(f"SOFT SAMPLE {gsm!r} versus accession {acc!r}")
        key = by_title.get(title)
        if key is None or key in samples:
            raise KeyMismatch(f"{gsm}: unmatched or duplicate GEO title {title!r}")
        prefix, digits = BIOPSY.fullmatch(key).groups()
        if not re.fullmatch(r"[0-9]+", pid) or int(pid) != int(digits):
            raise KeyMismatch(f"{gsm}/{key}: GEO participant ID {pid!r}")
        if condition not in cfg["conditions"] or desc != f"{title}_{condition}":
            raise KeyMismatch(f"{gsm}/{key}: condition {condition!r}, description {desc!r}")
        if (prefix == "A") != (condition == "Baseline"):
            raise KeyMismatch(f"{gsm}/{key}: biopsy time conflicts with {condition!r}")
        pid = str(int(pid))
        if condition in by_person[pid]:
            raise KeyMismatch(f"participant {pid}: duplicate {condition} ({by_person[pid][condition]}, {key})")
        samples[key] = dict(gsm=gsm, title=title, description=desc, participant_id=pid,
                            condition=condition)
        by_person[pid][condition] = key

    _same_roster("GEO-linked biopsy keys", samples.keys(), columns)
    audit["participants"] = len(by_person)
    if len(columns) != cfg["expected_profiles"]:
        raise KeyMismatch(f"raw/GEO matched profiles {len(columns)} versus expected {cfg['expected_profiles']}")
    if len(by_person) != cfg["expected_participants"]:
        raise KeyMismatch(f"expected {cfg['expected_participants']} participants, found {len(by_person)}")
    for pid, legs in by_person.items():
        _same_roster(f"participant {pid} conditions", legs.keys(), cfg["conditions"])
        _same_roster(f"participant {pid} biopsy prefixes",
                     [key.split("_")[0] for key in legs.values()], ["A", "BD", "BE"])
    audit.update(status="completed", reason="Raw columns and pinned GEO records reconcile.", samples=samples)
    return columns, samples, by_person


def _author_key(path, samples, cfg, audit):
    from lxml import html

    # Only read bodies of design tables with the registered headers. HTML is inert.
    tree = html.parse(str(path), parser=html.HTMLParser(no_network=True))
    first = None
    counts = audit["design_table_row_counts"] = []
    for table in tree.iter("table"):
        headers = [c.text_content().strip() for c in table.xpath("./thead/tr/*")]
        if not AUTHOR_FIELDS.issubset(headers):
            continue
        if len(set(headers)) != len(headers):
            raise ValueError(f"ambiguous author design table headers: {headers}")
        rows = table.xpath("./tbody/tr|./tr[td]")
        if not rows and table.xpath(".//td"):
            raise ValueError(f"unsupported row layout in author design table {len(counts) + 1}")
        counts.append(len(rows))
        keyed = {}
        for row in rows:
            cells = [cell.text_content().strip() for cell in row.xpath("./td|./th")]
            if len(cells) != len(headers):
                raise ValueError(f"design table {len(counts)} has a row of unsupported width {len(cells)}")
            record = dict(zip(headers, cells))
            key = record["SubjectID"]
            if key in keyed:
                raise KeyMismatch(f"design table {len(counts)}: duplicate SubjectID {key!r}")
            keyed[key] = record
        _same_roster(f"design table {len(counts)} SubjectIDs", keyed.keys(), samples.keys())
        if first is None:
            first = keyed
        else:
            for key, record in keyed.items():
                if first[key] != record:
                    raise KeyMismatch(f"author tables 1 and {len(counts)} disagree at {key}: "
                                      f"{first[key]} versus {record}")
    if first is None:
        raise ValueError(f"no author table with headers {sorted(AUTHOR_FIELDS)}")

    groups, sides = {}, {}
    for key, sample in samples.items():
        record = first[key]
        pid, condition = sample["participant_id"], sample["condition"]
        prefix, digits = BIOPSY.fullmatch(record["SubjectID"]).groups()
        if int(digits) != int(pid):
            raise KeyMismatch(f"{key}: author ID versus GEO participant {pid}")
        group = record["Group"]
        if group not in cfg["classes"] or groups.setdefault(pid, group) != group:
            raise KeyMismatch(f"{key}: invalid or inconsistent participant class {group!r}, prior {groups.get(pid)!r}")
        pair = (record["1_set"], record["4_set"])
        if set(pair) != {"D", "E"} or sides.setdefault(pid, pair) != pair:
            raise KeyMismatch(f"{key}: invalid or inconsistent 1_set/4_set sides {pair}, prior {sides.get(pid)}")
        # The authors explicitly map pre_1 to the single shared baseline.
        time, dose, label = {"Baseline": ("pre", "1", "baseline"),
                             "1set": ("post", "1", "post_1set"),
                             "4set": ("post", "4", "post_4set")}[condition]
        if (record["TimePoint"], record["Set"]) != (time, dose) or record.get("condition", label) != label:
            raise KeyMismatch(f"{key}: GEO {condition} conflicts with author row {record}")
        if time == "post" and prefix != "B" + record[f"{dose}_set"]:
            raise KeyMismatch(f"{key}: author side {record[f'{dose}_set']} for GEO dose {condition}")
    audit.update(participant_classes=groups, author_rows=first, matched_profiles=len(samples))
    return groups


def _measure(inputs, design, columns, samples):
    import numpy as np

    symbols = design["readouts"] + design["panel"]
    mapping = json.loads(_input(inputs, "hgnc").read_text(encoding="utf-8"))
    ids = [mapping[symbol] for symbol in symbols]
    if any(not re.fullmatch(r"ENSG[0-9]+", gene) for gene in ids) or len(set(ids)) != len(symbols):
        raise ValueError("registered symbols require unique HGNC Ensembl IDs")
    by_id = dict(zip(ids, symbols))
    totals, detected = np.zeros(len(columns)), np.zeros(len(columns), dtype=int)
    raw, rows, target_rows = {}, [], {}
    with gzip.open(_input(inputs, "training_counts"), "rt", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", strict=True)
        if next(reader) != columns:
            raise ValueError("count header changed after identity check")
        for lineno, row in enumerate(reader, 2):
            if len(row) != len(columns) + 1 or not row[0]:
                raise ValueError(f"count line {lineno}: missing feature ID or wrong field count ({len(row)})")
            feature = row[0]
            try:
                values = np.asarray(row[1:], dtype=float)
            except ValueError as exc:
                raise ValueError(f"count line {lineno} ({feature}): {exc}") from exc
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValueError(f"count line {lineno} ({feature}): nonfinite or negative count")
            totals += values
            detected += values > 0
            rows.append(feature)
            symbol = by_id.get(re.sub(r"\.\d+$", "", feature))
            if symbol is not None:
                if symbol in raw:
                    raise ValueError(f"multiple rows for {symbol}: {target_rows[symbol]}, {feature}")
                target_rows[symbol], raw[symbol] = feature, values
    missing = sorted(set(symbols) - raw.keys())
    if missing:
        raise ValueError(f"missing required expression rows: {missing}")
    bad = [c for c, total in zip(columns, totals) if not np.isfinite(total) or total <= 0]
    if bad:
        raise ValueError(f"invalid full-column denominator: {bad}")
    readouts = {s: np.log2(1 + (raw[s] / totals) * 1_000_000) for s in symbols}
    readouts[PANEL] = np.mean([readouts[s] for s in design["panel"]], axis=0)
    libraries = {}
    for i, key in enumerate(columns):
        libraries[key] = {**samples[key], "total_counts": float(totals[i]),
                          "detected_features": int(detected[i]),
                          "raw_target_counts": {s: float(raw[s][i]) for s in symbols},
                          "readouts": {s: float(v[i]) for s, v in readouts.items()}}
    return {"row_count": len(rows), "row_ids": rows, "target_rows": target_rows,
            "column_count": len(columns), "libraries": libraries}


def _direction(value):
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def _summary(values):
    import numpy as np

    lo, q1, median, q3, hi = np.percentile(values, [0, 25, 50, 75, 100]).tolist()
    mean = float(np.mean(values))
    return dict(n=len(values), mean=mean, mean_direction=_direction(mean), median=median,
                min=lo, q1=q1, q3=q3, max=hi,
                sign_counts={s: sum(_direction(v) == s for v in values)
                             for s in ("negative", "zero", "positive")})


def _interval(center, se, df, alpha):
    try:
        from scipy.stats import t
    except (ImportError, OSError) as exc:
        return dict(status="unavailable", reason=f"Student t quantile unavailable: {exc}",
                    estimate=center, se=se, df=df, confidence=1 - alpha)
    half = float(t.ppf(1 - alpha / 2, df)) * se
    return dict(status="completed", confidence=1 - alpha, estimate=center, se=se, df=df,
                lower=center - half, upper=center + half)


def _paired(measurement, by_person, design):
    import numpy as np

    libs = measurement["libraries"]
    labels = design["readouts"] + design["panel"] + [PANEL]
    participants = {}
    for pid, legs in by_person.items():
        one, four = legs["1set"], legs["4set"]
        diff = {s: libs[four]["readouts"][s] - libs[one]["readouts"][s] for s in labels}
        participants[pid] = dict(one_set=one, four_set=four, differences=diff,
                                 directions={s: _direction(d) for s, d in diff.items()})
    summaries = {s: _summary([p["differences"][s] for p in participants.values()]) for s in labels}
    panel = {pid: p["differences"][PANEL] for pid, p in participants.items()}
    leave_one_out = {pid: float(np.mean([v for k, v in panel.items() if k != pid])) for pid in panel}
    n = len(panel)
    pooled = _interval(summaries[PANEL]["mean"], float(np.std(list(panel.values()), ddof=1)) / sqrt(n),
                       n - 1, design["training"]["alpha_interval"])
    pooled["assumptions"] = "Working paired t interval over independent participants, ignoring fixed-class selection."
    ranges = {}
    for dose in ("1set", "4set"):
        readings = [libs[legs[dose]]["readouts"] for legs in by_person.values()]
        ranges[dose] = {s: [min(x[s] for x in readings), max(x[s] for x in readings)] for s in labels}
    return {**measurement, "status": "completed", "reason": "Complete GEO-linked post-training pairs.",
            "direction": design["training"]["direction"], "positive": "higher at four sets",
            "negative": "lower at four sets", "participants": participants, "summaries": summaries,
            "post_library_ranges": ranges, "pooled_descriptive_interval": pooled,
            "leave_one_participant_out_panel_means": leave_one_out,
            "leave_one_participant_out_range": [min(leave_one_out.values()), max(leave_one_out.values())]}


def _stratified(participants, groups, cfg):
    import numpy as np

    summaries, terms = {}, []
    for group in cfg["classes"]:
        values = [p["differences"][PANEL] for pid, p in participants.items() if groups[pid] == group]
        n = len(values)
        summaries[group] = {"label": CLASS_LABELS[group], **(_summary(values) if n else
                            {"n": 0, "reason": "No selected participants in this class."})}
        if n >= 2:
            weight = n / len(participants)
            variance = float(np.var(values, ddof=1))
            terms.append((weight * summaries[group]["mean"], weight**2 * variance / n, n))
            summaries[group].update(weight=weight, sample_variance=variance)
    variance = sum(v for _, v, _ in terms)
    if len(terms) != len(summaries):
        interval = dict(status="unavailable", reason="At least one class has fewer than two participants.")
    elif variance == 0:
        interval = dict(status="unavailable", reason="The fixed-mix variance is zero.")
    else:
        df = variance**2 / sum(v**2 / (n - 1) for _, v, n in terms)
        interval = _interval(sum(m for m, _, _ in terms), sqrt(variance), df, cfg["alpha_interval"])
        interval["assumptions"] = "Fixed observed class weights, independent participants within each class and adequately regular class means."
    return dict(status="completed", reason="Panel differences grouped by reconciled author class.",
                classes=summaries), interval


def run_training(design, inputs):
    """Return JSON-ready arm results. None in inputs means digest verification failed or input absent."""
    cfg = design["training"]
    geo = {"expected_profiles": cfg["expected_profiles"], "expected_participants": cfg["expected_participants"]}
    key = {"hypothesis": design["hypotheses"]["training_key"], **geo}
    try:
        columns, samples, by_person = _geo_key(inputs, cfg, geo)
    except Exception as exc:
        geo.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        refuted = isinstance(exc, KeyMismatch)
        key.update(status="completed" if refuted else "failed", verdict="refuted" if refuted else "unknown",
                   reason=geo["reason"])
    else:
        try:
            groups = _author_key(_input(inputs, "author_html"), samples, cfg, key)
        except Exception as exc:
            refuted = isinstance(exc, KeyMismatch)
            key.update(status="completed" if refuted else "failed", verdict="refuted" if refuted else "unknown",
                       reason=f"{type(exc).__name__}: {exc}")
        else:
            key.update(status="completed", verdict="supported", reason="All registered biopsy keys reconcile.")

    if geo["status"] == "completed":
        try:
            paired = _paired(_measure(inputs, design, columns, samples), by_person, design)
        except Exception as exc:
            paired = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
    else:
        paired = dict(status="unavailable", reason=geo["reason"])
    if paired["status"] == "completed" and key["verdict"] == "supported":
        try:
            classes, fixed_mix = _stratified(paired["participants"], groups, cfg)
        except Exception as exc:
            classes = dict(status="failed", reason=f"{type(exc).__name__}: {exc}")
            fixed_mix = dict(status="unavailable", reason=classes["reason"])
    else:
        blockers = [r["reason"] for r in (paired, key) if r["status"] != "completed" or r.get("verdict") == "refuted"]
        classes = dict(status="unavailable", reason=" | ".join(dict.fromkeys(blockers)))
        fixed_mix = classes.copy()
    outputs = dict(geo_eligibility=geo, training_key=key, unstratified=paired,
                   class_summaries=classes, fixed_mix_interval=fixed_mix)
    incomplete = [name for name, record in outputs.items() if record["status"] != "completed"]
    if paired.get("pooled_descriptive_interval", {}).get("status") == "unavailable":
        incomplete.append("pooled_descriptive_interval")
    if not incomplete:
        return dict(status="completed", reason="All registered training outputs available.", **outputs)
    status = "partial" if any(r["status"] == "completed" for r in outputs.values()) else "failed"
    return dict(status=status, reason=f"Incomplete training outputs: {', '.join(incomplete)}", **outputs)
