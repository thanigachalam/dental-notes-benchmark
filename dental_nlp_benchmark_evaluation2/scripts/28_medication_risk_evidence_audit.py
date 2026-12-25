import os
import re
import csv
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(os.environ["DATASET"])
OUT = Path("outputs/v213a5_2")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

FIELDS = [
    "medications",
    "allergies",
    "risk_factors",
    "sdoh_factors"
]

TEXT_FIELDS = [
    "input_note",
    "summary_SOAP",
    "llm_summary_note"
]

EXPECTED_COUNTS = {
    "medications": 27882,
    "allergies": 15031,
    "risk_factors": 18863,
    "sdoh_factors": 5918
}

MEDICATION_NAMES = {
    "Acetaminophen": "acetaminophen",
    "Ibuprofen": "ibuprofen",
    "Amoxicillin": "amoxicillin",
    "Chlorhexidine rinse": "chlorhexidine",
    "Metformin": "metformin",
    "Lisinopril": "lisinopril",
    "4% articaine with 1:100,000 epinephrine (local anesthetic)":
        "articaine",
    "2% lidocaine with 1:100,000 epinephrine (local anesthetic)":
        "lidocaine",
    "3% mepivacaine plain (local anesthetic)":
        "mepivacaine"
}

ALLERGY_NAMES = {
    "codeine (nausea)": "codeine",
    "penicillin (rash)": "penicillin",
    "latex (itching)": "latex"
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def write_csv(name, rows, columns):
    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)

def normalize(text):
    text = text.casefold()
    text = text.replace("_", " ")
    text = text.replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()

def matching_term(field, value):

    if field == "medications":
        require(
            value in MEDICATION_NAMES,
            f"Unknown medication: {value}"
        )
        return MEDICATION_NAMES[value]

    if field == "allergies":
        require(
            value in ALLERGY_NAMES,
            f"Unknown allergy: {value}"
        )
        return ALLERGY_NAMES[value]

    return normalize(value)

def match_term(text, term):

    pattern = (
        r"(?<!\w)"
        + re.escape(normalize(term))
        + r"(?!\w)"
    )

    return bool(
        re.search(pattern, normalize(text))
    )

def update(counter, matches):

    counter["annotations"] += 1

    for field in TEXT_FIELDS:
        counter[field + "_matched"] += int(
            matches[field]
        )

    if matches["input_note"]:

        counter["narrative_supported"] += 1

        for field in TEXT_FIELDS[1:]:
            counter[
                field + "_source_supported_matched"
            ] += int(matches[field])

    else:

        counter["narrative_unmatched"] += 1

        for field in TEXT_FIELDS[1:]:
            counter[
                field + "_annotation_only_match"
            ] += int(matches[field])

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset checksum mismatch"
)

overall = defaultdict(Counter)
family_stats = defaultdict(Counter)
value_stats = defaultdict(Counter)

family_counts = Counter()
review_counts = Counter()
review_family = defaultdict(Counter)

seen = set()
annotation_rows = []
record_rows = []
review_rows = []

with DATASET.open(encoding="utf-8") as f:

    for index, line in enumerate(f, 1):

        r = json.loads(line)
        nid = r["note_id"]

        require(
            nid not in seen,
            "Duplicate note ID"
        )
        seen.add(nid)

        family = r[
            "source_prompt_id"
        ].rsplit("_", 1)[0]

        family_counts[family] += 1

        for field in TEXT_FIELDS:
            require(
                isinstance(r[field], str),
                f"Unexpected text type: {field}"
            )

        record = {
            "note_id": nid,
            "family": family,
            "age_group": r["patient_age_group"]
        }

        for field in FIELDS:

            require(
                isinstance(r[field], list),
                f"Unexpected list type: {field}"
            )

            counts = Counter()

            for value in r[field]:

                require(
                    isinstance(value, str),
                    f"Unexpected item type: {field}"
                )

                term = matching_term(
                    field, value
                )

                matches = {
                    text_field: match_term(
                        r[text_field], term
                    )
                    for text_field in TEXT_FIELDS
                }

                update(counts, matches)
                update(overall[field], matches)

                update(
                    family_stats[(family, field)],
                    matches
                )

                update(
                    value_stats[(field, value)],
                    matches
                )

                annotation_rows.append({
                    "note_id": nid,
                    "family": family,
                    "field": field,
                    "annotation": value,
                    "matching_term": term,
                    **{
                        k + "_matched": int(v)
                        for k, v in matches.items()
                    }
                })

            record[field + "_annotations"] = (
                counts["annotations"]
            )

            for text_field in TEXT_FIELDS:

                record[
                    field + "_" + text_field + "_matched"
                ] = counts[text_field + "_matched"]

        meds = {
            MEDICATION_NAMES[m]
            for m in r["medications"]
        }

        allergies = {
            ALLERGY_NAMES[a]
            for a in r["allergies"]
        }

        cooccurrence = (
            "amoxicillin" in meds
            and "penicillin" in allergies
        )

        record[
            "amoxicillin_penicillin_review_indicator"
        ] = int(cooccurrence)

        for counter in [
            review_counts,
            review_family[family]
        ]:

            counter["records"] += 1

            counter["amoxicillin_records"] += int(
                "amoxicillin" in meds
            )

            counter["penicillin_allergy_records"] += int(
                "penicillin" in allergies
            )

            counter["cooccurrence_records"] += int(
                cooccurrence
            )

        if cooccurrence:

            review_rows.append({
                "note_id": nid,
                "family": family,
                "age_group": r["patient_age_group"],
                "indicator":
                    "AMOXICILLIN_PENICILLIN_ALLERGY_COOCCURRENCE",
                "classification":
                    "REVIEW_INDICATOR_NOT_CONFIRMED_ERROR",
                "medications": json.dumps(
                    r["medications"]
                ),
                "allergies": json.dumps(
                    r["allergies"]
                ),
                "narrative_amoxicillin_match": int(
                    match_term(
                        r["input_note"], "amoxicillin"
                    )
                ),
                "narrative_penicillin_match": int(
                    match_term(
                        r["input_note"], "penicillin"
                    )
                ),
                "input_note": r["input_note"],
                "summary_SOAP": r["summary_SOAP"],
                "llm_summary_note": r["llm_summary_note"]
            })

        record_rows.append(record)

        if index % 2000 == 0:
            print(
                f"Processed {index:,}/20,000"
            )

require(len(seen) == 20000,
        "Unexpected record count")

require(
    len(family_counts) == 10
    and all(
        n == 2000
        for n in family_counts.values()
    ),
    "Unexpected family distribution"
)

for field, expected in EXPECTED_COUNTS.items():

    require(
        overall[field]["annotations"] == expected,
        f"Annotation count mismatch: {field}"
    )

    require(
        overall[field]["narrative_supported"]
        + overall[field]["narrative_unmatched"]
        == expected,
        f"Evidence reconciliation failed: {field}"
    )

require(
    len(review_rows)
    == review_counts["cooccurrence_records"],
    "Review indicator count mismatch"
)

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset changed during audit"
)

METRIC_COLUMNS = [
    "annotations",
    "input_note_matched",
    "summary_SOAP_matched",
    "llm_summary_note_matched",
    "narrative_supported",
    "narrative_unmatched",
    "summary_SOAP_source_supported_matched",
    "llm_summary_note_source_supported_matched",
    "summary_SOAP_annotation_only_match",
    "llm_summary_note_annotation_only_match"
]

def summarize(counter):

    result = {
        key: counter[key]
        for key in METRIC_COLUMNS
    }

    total = counter["annotations"]
    supported = counter["narrative_supported"]

    result["narrative_match_percent"] = (
        100 * supported / total
        if total else None
    )

    for field in TEXT_FIELDS[1:]:

        result[field + "_annotation_match_percent"] = (
            100 * counter[field + "_matched"] / total
            if total else None
        )

        result[field + "_source_preservation_percent"] = (
            100 * counter[
                field + "_source_supported_matched"
            ] / supported
            if supported else None
        )

    return result

overall_rows = [
    {
        "field": field,
        **summarize(overall[field])
    }
    for field in FIELDS
]

family_rows = [
    {
        "family": family,
        "field": field,
        **summarize(family_stats[(family, field)])
    }
    for family in sorted(family_counts)
    for field in FIELDS
]

value_rows = [
    {
        "field": field,
        "annotation": value,
        **summarize(counter)
    }
    for (field, value), counter
    in sorted(value_stats.items())
]

review_family_rows = [
    {
        "family": family,
        **{
            k: review_family[family][k]
            for k in [
                "records",
                "amoxicillin_records",
                "penicillin_allergy_records",
                "cooccurrence_records"
            ]
        }
    }
    for family in sorted(family_counts)
]

write_csv(
    "medication_risk_evidence_summary.csv",
    overall_rows,
    list(overall_rows[0])
)

write_csv(
    "medication_risk_family_evidence.csv",
    family_rows,
    list(family_rows[0])
)

write_csv(
    "medication_risk_value_evidence.csv",
    value_rows,
    list(value_rows[0])
)

write_csv(
    "medication_risk_annotation_evidence_PRIVATE.csv",
    annotation_rows,
    list(annotation_rows[0])
)

write_csv(
    "medication_risk_record_evidence_PRIVATE.csv",
    record_rows,
    list(record_rows[0])
)

write_csv(
    "medication_allergy_review_family_summary.csv",
    review_family_rows,
    list(review_family_rows[0])
)

write_csv(
    "medication_allergy_review_PRIVATE.csv",
    review_rows,
    [
        "note_id", "family", "age_group",
        "indicator", "classification",
        "medications", "allergies",
        "narrative_amoxicillin_match",
        "narrative_penicillin_match",
        "input_note", "summary_SOAP",
        "llm_summary_note"
    ]
)

audit = {
    "milestone": "v2.13A.5.2",
    "execution_completed": True,
    "records_checked": len(seen),
    "scenario_families": len(family_counts),
    "annotations_checked": len(annotation_rows),
    "annotation_text_comparisons":
        len(annotation_rows) * len(TEXT_FIELDS),
    "field_results": overall_rows,
    "medication_allergy_screening": dict(
        review_counts
    ),
    "matching_method":
        "normalized_lexical_matching",
    "medication_matching_scope":
        "ingredient_or_medication_name_only",
    "allergy_matching_scope":
        "allergen_name_only",
    "negation_assessed": False,
    "dose_accuracy_assessed": False,
    "allergy_reaction_accuracy_assessed": False,
    "prescription_status_assessed": False,
    "clinical_correctness_assessed": False,
    "medication_safety_assessed": False,
    "clinical_review_results_used": False,
    "dataset_modified": False,
    "dataset_sha256": sha(DATASET),
    "independent_verification_pending": True
}

(
    OUT / "medication_risk_evidence_audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Medication and risk evidence audit: COMPLETED")
