import os
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(os.environ["DATASET"])
BASE = Path(os.environ["BASE_DATASET"])

OUT = Path("outputs/v213a5")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_DATASET_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

EXPECTED_BASE_SHA = (
    "6e7b2afb7a0f96161fdda5e50d9b7d09e"
    "c0eeb14dca9de7dc7afcdf496724a6f"
)

FIELDS = [
    "medications",
    "allergies",
    "risk_factors",
    "sdoh_factors",
    "llm_summary_risk_flags"
]

CORE_FIELDS = [
    "medications",
    "allergies",
    "risk_factors",
    "sdoh_factors"
]

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def write_csv(name, rows, fields):
    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True
    )

def field_status(record, field):

    if field not in record:
        return "missing"

    value = record[field]

    if value is None:
        return "null"

    if value in ("", [], {}):
        return "empty"

    return "populated"

require(
    sha(DATASET) == EXPECTED_DATASET_SHA,
    "Dataset checksum mismatch"
)

require(
    sha(BASE) == EXPECTED_BASE_SHA,
    "Base dataset checksum mismatch"
)

base_records = {}

with BASE.open(encoding="utf-8") as f:
    for line in f:

        r = json.loads(line)
        nid = r["note_id"]

        require(
            nid not in base_records,
            "Duplicate base record ID"
        )

        base_records[nid] = {
            field: (
                field in r,
                r.get(field)
            )
            for field in CORE_FIELDS
        }

require(
    len(base_records) == 20000,
    "Unexpected base record count"
)

types = defaultdict(Counter)
presence = defaultdict(Counter)
values = defaultdict(Counter)
item_types = defaultdict(Counter)
family_presence = defaultdict(Counter)

family_counts = Counter()
age_counts = Counter()
field_changes = Counter()
changed_records = set()

record_rows = []
change_rows = []

seen = set()

with DATASET.open(encoding="utf-8") as f:

    for index, line in enumerate(f, 1):

        r = json.loads(line)
        nid = r["note_id"]

        require(
            nid not in seen,
            "Duplicate dataset record ID"
        )

        require(
            nid in base_records,
            "Record missing from base dataset"
        )

        seen.add(nid)

        family = r[
            "source_prompt_id"
        ].rsplit("_", 1)[0]

        age = r["patient_age_group"]

        family_counts[family] += 1
        age_counts[age] += 1

        row = {
            "note_id": nid,
            "family": family,
            "age_group": age
        }

        for field in FIELDS:

            value = r.get(field)
            status = field_status(r, field)

            types[field][
                type(value).__name__
            ] += 1

            presence[field][status] += 1

            family_presence[
                (family, field)
            ][status] += 1

            row[field + "_status"] = status

            if isinstance(value, list):

                row[field + "_item_count"] = len(value)

                for item in value:

                    item_types[field][
                        type(item).__name__
                    ] += 1

                    values[field][
                        canonical(item)
                    ] += 1

            else:

                row[field + "_item_count"] = ""

                if status == "populated":
                    values[field][
                        canonical(value)
                    ] += 1

        for field in CORE_FIELDS:

            current_value = (
                field in r,
                r.get(field)
            )

            previous_value = (
                base_records[nid][field]
            )

            if current_value != previous_value:

                field_changes[field] += 1
                changed_records.add(nid)

                change_rows.append({
                    "note_id": nid,
                    "family": family,
                    "field": field,
                    "base_value": canonical(
                        previous_value
                    ),
                    "repaired_value": canonical(
                        current_value
                    )
                })

        record_rows.append(row)

        if index % 2000 == 0:
            print(
                f"Processed {index:,}/20,000"
            )

require(
    len(seen) == 20000,
    "Unexpected dataset record count"
)

require(
    seen == set(base_records),
    "Base and repaired ID mismatch"
)

require(
    len(family_counts) == 10
    and all(
        n == 2000
        for n in family_counts.values()
    ),
    "Unexpected family distribution"
)

for field in FIELDS:

    require(
        sum(presence[field].values()) == 20000,
        f"Presence reconciliation failed: {field}"
    )

    require(
        sum(types[field].values()) == 20000,
        f"Type reconciliation failed: {field}"
    )

value_rows = []

for field in FIELDS:
    for value, count in values[field].most_common():

        value_rows.append({
            "field": field,
            "value": value,
            "occurrences": count
        })

family_rows = []

for (family, field), counts in sorted(
    family_presence.items()
):

    family_rows.append({
        "family": family,
        "field": field,
        "missing": counts["missing"],
        "null": counts["null"],
        "empty": counts["empty"],
        "populated": counts["populated"],
        "records": sum(counts.values())
    })

write_csv(
    "medication_risk_record_profile_PRIVATE.csv",
    record_rows,
    list(record_rows[0])
)

write_csv(
    "medication_risk_value_distribution.csv",
    value_rows,
    ["field", "value", "occurrences"]
)

write_csv(
    "medication_risk_family_presence.csv",
    family_rows,
    [
        "family", "field", "missing",
        "null", "empty", "populated",
        "records"
    ]
)

write_csv(
    "base_repaired_risk_changes_PRIVATE.csv",
    change_rows,
    [
        "note_id", "family", "field",
        "base_value", "repaired_value"
    ]
)

require(
    sha(DATASET) == EXPECTED_DATASET_SHA,
    "Dataset changed during profiling"
)

require(
    sha(BASE) == EXPECTED_BASE_SHA,
    "Base dataset changed during profiling"
)

audit = {
    "milestone": "v2.13A.5.1",
    "execution_completed": True,
    "records_profiled": len(seen),
    "scenario_families": len(family_counts),
    "fields_profiled": FIELDS,
    "field_types": {
        field: dict(types[field])
        for field in FIELDS
    },
    "field_presence": {
        field: dict(presence[field])
        for field in FIELDS
    },
    "list_item_types": {
        field: dict(item_types[field])
        for field in FIELDS
    },
    "distinct_observed_values": {
        field: len(values[field])
        for field in FIELDS
    },
    "base_repaired_fields_compared": CORE_FIELDS,
    "base_repaired_comparisons": (
        len(seen) * len(CORE_FIELDS)
    ),
    "base_repaired_field_changes": {
        field: field_changes[field]
        for field in CORE_FIELDS
    },
    "records_with_core_field_changes": (
        len(changed_records)
    ),
    "dataset_sha256": sha(DATASET),
    "base_dataset_sha256": sha(BASE),
    "clinical_correctness_assessed": False,
    "medication_safety_assessed": False,
    "clinical_review_results_used": False,
    "dataset_modified": False,
    "independent_verification_pending": True
}

(
    OUT / "medication_risk_profile_audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Medication and risk profiling: COMPLETED")
