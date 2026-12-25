import csv
import json
import os
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

OUT = Path("outputs/v213a1")
OUT.mkdir(parents=True, exist_ok=True)

DATASET = Path(os.environ["DATASET"])
BASE_DATASET = Path(os.environ["BASE_DATASET"])

EXPECTED_DATASET_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

EXPECTED_BASE_SHA = (
    "6e7b2afb7a0f96161fdda5e50d9b7d09"
    "ec0eeb14dca9de7dc7afcdf496724a6f"
)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_jsonl(path):
    records = {}

    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            r = json.loads(line)

            require(
                isinstance(r, dict),
                f"Invalid record: {line_no}"
            )

            nid = r.get("note_id")

            require(
                isinstance(nid, str) and nid.strip(),
                f"Invalid note ID: {line_no}"
            )

            require(
                nid not in records,
                f"Duplicate note ID: {nid}"
            )

            records[nid] = r

    return records

def read_csv(path):
    with Path(path).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

def write_csv(name, rows, fields):
    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

def nonempty(value):
    return (
        isinstance(value, str)
        and bool(value.strip())
    )

require(
    sha(DATASET) == EXPECTED_DATASET_SHA,
    "Repaired dataset checksum mismatch"
)

require(
    sha(BASE_DATASET) == EXPECTED_BASE_SHA,
    "Base dataset checksum mismatch"
)

print("Dataset checksums: PASSED")

records = read_jsonl(DATASET)
base_records = read_jsonl(BASE_DATASET)

require(
    len(records) == len(base_records) == 20000,
    "Unexpected dataset record count"
)

require(
    set(records) == set(base_records),
    "Base/repaired record ID mismatch"
)

print("Dataset alignment: PASSED")

diagnosis_codes = {
    r["diagnosis_code"]
    for r in read_csv(
        "../codebooks/"
        "icd10_cm_diagnosis_mappings_v21.csv"
    )
}

procedure_codes = {
    r["procedure_code"]
    for r in read_csv(
        "../codebooks/"
        "internal_procedure_code_definitions_v21.csv"
    )
}

require(
    len(diagnosis_codes) == 49,
    "Unexpected diagnosis codebook size"
)

require(
    len(procedure_codes) == 31,
    "Unexpected procedure codebook size"
)

REQUIRED_TEXT = [
    "note_id",
    "version",
    "split",
    "generation_method",
    "source_prompt_id",
    "visit_type",
    "specialty",
    "patient_age_group",
    "patient_sex",
    "diagnosis_code_system",
    "procedure_code_system",
    "input_note",
    "chief_complaint",
    "findings_text",
    "summary_SOAP",
    "summary_type",
    "summary_source",
    "llm_summary_note",
    "llm_summary_source",
    "llm_summary_model",
    "llm_summary_provider",
    "llm_summary_prompt_version",
    "llm_summary_validation_status"
]

REQUIRED_LIST = [
    "diagnoses",
    "procedures",
    "tooth_level",
    "llm_summary_risk_flags",
    "llm_summary_validation_errors"
]

ANNOTATION_FIELDS = {
    "diagnoses": [
        "diagnosis_code",
        "diagnosis_text"
    ],
    "procedures": [
        "procedure_code",
        "procedure_code_base",
        "procedure_text"
    ]
}

CLINICAL_CONTENT_FIELDS = [
    "input_note",
    "chief_complaint",
    "findings_text",
    "diagnoses",
    "procedures",
    "tooth_level",
    "materials_used",
    "perio_metrics",
    "medications",
    "allergies",
    "risk_factors",
    "sdoh_factors",
    "follow_up_recommendation",
    "summary_SOAP",
    "visit_type",
    "specialty",
    "patient_age_group",
    "patient_sex",
    "emergency_flag"
]

issues = []
issue_counts = Counter()
family_counts = Counter()
family_issue_counts = Counter()
family_flagged_records = defaultdict(set)
field_types = Counter()
field_presence = Counter()
metadata_counts = Counter()
changed_fields = Counter()
changed_records = set()
record_results = []

def flag(nid, family, code, field, detail=""):
    issues.append({
        "note_id": nid,
        "family": family,
        "issue_code": code,
        "field": field,
        "detail": str(detail)
    })

    issue_counts[code] += 1
    family_issue_counts[(family, code)] += 1
    family_flagged_records[family].add(nid)

for index, (nid, r) in enumerate(
    records.items(), 1
):

    prompt = r.get("source_prompt_id")

    family = (
        prompt.rsplit("_", 1)[0]
        if isinstance(prompt, str)
        else "UNKNOWN"
    )

    family_counts[family] += 1

    before = len(issues)

    for field, value in r.items():
        field_presence[field] += 1

        field_types[
            (field, type(value).__name__)
        ] += 1

    for field in REQUIRED_TEXT:
        if not nonempty(r.get(field)):
            flag(
                nid, family,
                "REQUIRED_TEXT_INVALID",
                field,
                type(r.get(field)).__name__
            )

    for field in REQUIRED_LIST:
        if not isinstance(r.get(field), list):
            flag(
                nid, family,
                "REQUIRED_LIST_INVALID",
                field
            )

    for field in [
        "diagnoses", "procedures", "tooth_level"
    ]:
        if r.get(field) == []:
            flag(
                nid, family,
                "EMPTY_ANNOTATION_LIST",
                field
            )

    for field in [
        "emergency_flag", "has_summary"
    ]:
        if not isinstance(r.get(field), bool):
            flag(
                nid, family,
                "BOOLEAN_TYPE_MISMATCH",
                field,
                type(r.get(field)).__name__
            )

    for group, required in ANNOTATION_FIELDS.items():

        values = r.get(group)

        if not isinstance(values, list):
            continue

        observed = []

        for position, item in enumerate(values):

            if not isinstance(item, dict):
                flag(
                    nid, family,
                    "INVALID_ANNOTATION_OBJECT",
                    group, position
                )
                continue

            for field in required:
                if not nonempty(item.get(field)):
                    flag(
                        nid, family,
                        "ANNOTATION_FIELD_INVALID",
                        f"{group}.{field}",
                        position
                    )

            if group == "diagnoses":
                code = item.get("diagnosis_code")
                allowed = diagnosis_codes
            else:
                code = item.get(
                    "procedure_code_base"
                )
                allowed = procedure_codes

            if nonempty(code):

                observed.append(code)

                if code not in allowed:
                    flag(
                        nid, family,
                        "CODE_NOT_IN_CODEBOOK",
                        group, code
                    )

        for code, count in Counter(
            observed
        ).items():

            if count > 1:
                flag(
                    nid, family,
                    "REPEATED_ANNOTATION_CODE",
                    group,
                    f"{code}: {count}"
                )

    teeth = r.get("tooth_level")

    if isinstance(teeth, list):

        identifiers = []

        for position, item in enumerate(teeth):

            if not isinstance(item, dict):
                flag(
                    nid, family,
                    "INVALID_TOOTH_OBJECT",
                    "tooth_level",
                    position
                )
                continue

            tooth = item.get("tooth_number")

            if (
                isinstance(tooth, bool)
                or not isinstance(tooth, (str, int))
                or not str(tooth).strip()
            ):
                flag(
                    nid, family,
                    "INVALID_TOOTH_IDENTIFIER",
                    "tooth_level",
                    position
                )
            else:
                identifiers.append(
                    str(tooth).strip().upper()
                )

        for tooth, count in Counter(
            identifiers
        ).items():

            if count > 1:
                flag(
                    nid, family,
                    "REPEATED_TOOTH_IDENTIFIER",
                    "tooth_level",
                    f"{tooth}: {count}"
                )

    if r.get("has_summary") is True:

        if not nonempty(r.get("summary_SOAP")):
            flag(
                nid, family,
                "SUMMARY_AVAILABILITY_CONFLICT",
                "summary_SOAP"
            )

    if (
        r.get("llm_summary_validation_status")
        == "passed"
        and isinstance(
            r.get("llm_summary_validation_errors"),
            list
        )
        and r["llm_summary_validation_errors"]
    ):
        flag(
            nid, family,
            "SUMMARY_STATUS_CONFLICT",
            "llm_summary_validation_errors"
        )

    for field in [
        "visit_type",
        "specialty",
        "patient_age_group",
        "patient_sex",
        "generation_method",
        "annotator_type",
        "summary_source",
        "summary_type",
        "procedure_evidence_status",
        "llm_summary_validation_status"
    ]:
        value = r.get(field)

        metadata_counts[
            (family, field, str(value))
        ] += 1

    old = base_records[nid]

    for field in CLINICAL_CONTENT_FIELDS:

        if (
            (field in old) != (field in r)
            or old.get(field) != r.get(field)
        ):

            changed_fields[field] += 1
            changed_records.add(nid)

            flag(
                nid, family,
                "BASE_REPAIRED_CONTENT_CHANGE",
                field
            )

    record_results.append({
        "note_id": nid,
        "family": family,
        "screening_flag_count": len(issues) - before,
        "has_screening_flag": len(issues) > before
    })

    if index % 2000 == 0:
        print(
            f"Processed {index:,}/20,000 records"
        )

require(
    len(family_counts) == 10
    and set(family_counts.values()) == {2000},
    "Unexpected scenario family distribution"
)

write_csv(
    "structured_issues_PRIVATE.csv",
    issues,
    [
        "note_id", "family", "issue_code",
        "field", "detail"
    ]
)

write_csv(
    "record_integrity_PRIVATE.csv",
    record_results,
    [
        "note_id", "family",
        "screening_flag_count",
        "has_screening_flag"
    ]
)

write_csv(
    "field_type_distribution.csv",
    [
        {
            "field": field,
            "data_type": dtype,
            "records": count
        }
        for (field, dtype), count
        in sorted(field_types.items())
    ],
    ["field", "data_type", "records"]
)

write_csv(
    "field_presence.csv",
    [
        {
            "field": field,
            "present_records": count,
            "absent_records": 20000 - count
        }
        for field, count
        in sorted(field_presence.items())
    ],
    [
        "field", "present_records",
        "absent_records"
    ]
)

write_csv(
    "metadata_distribution.csv",
    [
        {
            "family": family,
            "field": field,
            "value": value,
            "records": count
        }
        for (family, field, value), count
        in sorted(metadata_counts.items())
    ],
    ["family", "field", "value", "records"]
)

write_csv(
    "family_integrity_summary.csv",
    [
        {
            "family": family,
            "records": count,
            "flagged_records": len(
                family_flagged_records[family]
            ),
            "unflagged_records": count - len(
                family_flagged_records[family]
            ),
            "screening_flags": sum(
                n for (f, code), n
                in family_issue_counts.items()
                if f == family
            )
        }
        for family, count
        in sorted(family_counts.items())
    ],
    [
        "family", "records", "flagged_records",
        "unflagged_records", "screening_flags"
    ]
)

write_csv(
    "family_issue_distribution.csv",
    [
        {
            "family": family,
            "issue_code": code,
            "occurrences": count
        }
        for (family, code), count
        in sorted(family_issue_counts.items())
    ],
    ["family", "issue_code", "occurrences"]
)

write_csv(
    "base_repaired_content_changes.csv",
    [
        {
            "field": field,
            "changed_records": changed_fields[field]
        }
        for field in CLINICAL_CONTENT_FIELDS
    ],
    ["field", "changed_records"]
)

flagged = sum(
    len(ids)
    for ids in family_flagged_records.values()
)

audit = {
    "milestone": "v2.13A.1",
    "execution_completed": True,
    "dataset_sha256": sha(DATASET),
    "base_dataset_sha256": sha(BASE_DATASET),
    "records_checked": len(records),
    "unique_note_ids": len(records),
    "base_repaired_id_alignment": True,
    "scenario_families": len(family_counts),
    "diagnosis_codebook_size": len(diagnosis_codes),
    "procedure_codebook_size": len(procedure_codes),
    "screening_flag_occurrences": len(issues),
    "flagged_records": flagged,
    "unflagged_records": len(records) - flagged,
    "flagged_record_percent": (
        100 * flagged / len(records)
    ),
    "issue_distribution": dict(issue_counts),
    "clinical_content_fields_compared": (
        CLINICAL_CONTENT_FIELDS
    ),
    "base_repaired_changed_records": len(
        changed_records
    ),
    "base_repaired_changed_fields": dict(
        changed_fields
    ),
    "clinical_correctness_assessed": False,
    "independent_verification_pending": True,
    "dataset_modified": False,
    "clinical_review_results_used": False
}

require(
    sha(DATASET) == EXPECTED_DATASET_SHA
    and sha(BASE_DATASET) == EXPECTED_BASE_SHA,
    "Dataset changed during audit"
)

(
    OUT / "structured_integrity_audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Structured integrity screening: COMPLETED")
