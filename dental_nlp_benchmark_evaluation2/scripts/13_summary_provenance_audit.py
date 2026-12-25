import os
import sys
import json
import csv
import re
import statistics
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, "scripts")

from r2_common import load, family, sha

OUT = Path("outputs/v210a")
OUT.mkdir(parents=True, exist_ok=True)

SUMMARY_FIELDS = [
    "summary_SOAP",
    "llm_summary_note"
]

PROVENANCE_FIELDS = [
    "summary_type",
    "summary_source",
    "has_summary",
    "generation_method",
    "llm_summary_source",
    "llm_summary_model",
    "llm_summary_provider",
    "llm_summary_prompt_version",
    "llm_summary_style",
    "llm_summary_validation_status",
    "llm_summary_validation_errors",
    "llm_summary_risk_flags"
]


def text_value(value):

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, dict):
        return " ".join(
            text_value(v)
            for v in value.values()
        ).strip()

    if isinstance(value, list):
        return " ".join(
            text_value(v)
            for v in value
        ).strip()

    return str(value).strip()


def tokens(value):

    return re.findall(
        r"\b\w+\b",
        text_value(value).casefold()
    )


def category(value):

    if value is None:
        return "<NULL>"

    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False
    )


def length_stats(values):

    if not values:
        return {}

    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values)
    }


rows = load(os.environ["DATASET"])

assert len(rows) == 20000

base_path = Path(os.environ["BASE_DATASET"])

expected_base_sha = (
    "6e7b2afb7a0f96161fdda5e50d9b7d09"
    "ec0eeb14dca9de7dc7afcdf496724a6f"
)

actual_base_sha = sha(base_path)

if actual_base_sha != expected_base_sha:
    raise ValueError(
        f"Base checksum mismatch: {actual_base_sha}"
    )

base = {}

with base_path.open() as f:

    for line in f:

        r = json.loads(line)
        note_id = r["note_id"]

        assert note_id not in base

        base[note_id] = r

assert set(rows) == set(base)

print("Base and repaired record alignment: PASSED")

counts = Counter()
types = defaultdict(Counter)
provenance = defaultdict(Counter)
family_counts = defaultdict(Counter)
lengths = defaultdict(list)
changes = Counter()

details = []

for note_id, r in rows.items():

    fam = family(r["source_prompt_id"])
    b = base[note_id]

    counts["records"] += 1
    family_counts[fam]["records"] += 1

    note = text_value(r.get("input_note"))
    soap = text_value(r.get("summary_SOAP"))
    llm = text_value(r.get("llm_summary_note"))

    note_len = len(tokens(note))
    soap_len = len(tokens(soap))
    llm_len = len(tokens(llm))

    lengths["input_note"].append(note_len)

    if r.get("input_note") != b.get("input_note"):
        changes["input_note_changed"] += 1

    for field in SUMMARY_FIELDS:

        value = r.get(field)
        text = text_value(value)

        types[field][type(value).__name__] += 1

        if field not in r:
            counts[field + "_missing_key"] += 1

        if text:

            counts[field + "_available"] += 1
            family_counts[fam][
                field + "_available"
            ] += 1

            lengths[field].append(
                len(tokens(text))
            )

        else:

            counts[field + "_empty"] += 1
            family_counts[fam][
                field + "_empty"
            ] += 1

        if r.get(field) != b.get(field):

            changes[field + "_changed"] += 1

        if not text_value(b.get(field)) and text:

            changes[field + "_added"] += 1

        if text_value(b.get(field)) and not text:

            changes[field + "_removed"] += 1

    for field in PROVENANCE_FIELDS:

        provenance[field][
            category(r.get(field))
        ] += 1

        if r.get(field) != b.get(field):
            changes[field + "_changed"] += 1

    if soap and llm:

        counts["both_summaries_available"] += 1

        if soap == llm:
            counts["soap_llm_identical"] += 1

    if soap and soap == note:
        counts["soap_identical_to_input"] += 1

    if llm and llm == note:
        counts["llm_identical_to_input"] += 1

    if note_len:

        if soap:
            lengths["soap_compression_ratio"].append(
                soap_len / note_len
            )

        if llm:
            lengths["llm_compression_ratio"].append(
                llm_len / note_len
            )

    details.append({
        "note_id": note_id,
        "family": fam,
        "input_tokens": note_len,
        "soap_tokens": soap_len,
        "llm_tokens": llm_len,
        "soap_available": bool(soap),
        "llm_available": bool(llm),
        "soap_changed": (
            r.get("summary_SOAP")
            != b.get("summary_SOAP")
        ),
        "llm_changed": (
            r.get("llm_summary_note")
            != b.get("llm_summary_note")
        ),
        "validation_status": category(
            r.get("llm_summary_validation_status")
        )
    })


def write_csv(filename, records):

    with (OUT / filename).open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0])
        )

        writer.writeheader()
        writer.writerows(records)


family_rows = []

for fam, c in sorted(family_counts.items()):

    family_rows.append({
        "family": fam,
        "records": c["records"],
        "soap_available": c["summary_SOAP_available"],
        "soap_empty": c["summary_SOAP_empty"],
        "llm_available": c["llm_summary_note_available"],
        "llm_empty": c["llm_summary_note_empty"]
    })

write_csv(
    "summary_family_coverage.csv",
    family_rows
)

write_csv(
    "summary_record_audit_PRIVATE.csv",
    details
)

provenance_rows = []

for field, values in sorted(provenance.items()):

    for value, count in values.most_common():

        provenance_rows.append({
            "field": field,
            "value": value,
            "count": count
        })

write_csv(
    "summary_provenance_distribution.csv",
    provenance_rows
)

summary = {
    "audit_execution_passed": True,
    "dataset_sha256": sha(
        Path(os.environ["DATASET"])
    ),
    "base_dataset_sha256": actual_base_sha,
    "record_counts": dict(counts),
    "summary_field_types": {
        k: dict(v)
        for k, v in types.items()
    },
    "base_repaired_changes": dict(changes),
    "length_statistics": {
        k: length_stats(v)
        for k, v in lengths.items()
    },
    "scope": (
        "Descriptive summary completeness, "
        "provenance and version comparison; "
        "not clinical validation."
    )
}

(OUT / "summary_provenance_audit.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

assert len(details) == 20000
assert len(family_rows) == 10

print(json.dumps(summary, indent=2))
print("Summary provenance audit: PASSED")
