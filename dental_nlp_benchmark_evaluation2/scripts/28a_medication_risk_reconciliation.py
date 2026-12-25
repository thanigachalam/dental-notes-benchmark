import os
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(os.environ["DATASET"])
OUT = Path("outputs/v213a5_3")

EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read_csv(path):
    with open(
        path, encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fields):
    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

assert sha(DATASET) == EXPECTED_SHA

upstream = Path("outputs/v213a5_2")

review_rows = read_csv(
    upstream / "medication_allergy_review_PRIVATE.csv"
)

evidence_rows = read_csv(
    upstream / "medication_risk_annotation_evidence_PRIVATE.csv"
)

record_rows = read_csv(
    upstream / "medication_risk_record_evidence_PRIVATE.csv"
)

clinical_sample = read_csv(
    "outputs/v211b/clinical_sample_PRIVATE.csv"
)

assert len(review_rows) == 885
assert len(evidence_rows) == 67694
assert len(record_rows) == 20000
assert len(clinical_sample) == 150

review_ids = {
    r["note_id"] for r in review_rows
}

clinical_ids = {
    r["note_id"] for r in clinical_sample
}

assert len(review_ids) == 885
assert len(clinical_ids) == 150

records = {}
independent_flags = set()

family_counts = Counter()
age_counts = Counter()
style_counts = Counter()

medication_counts = Counter()

with DATASET.open(encoding="utf-8") as f:

    for line in f:

        r = json.loads(line)
        nid = r["note_id"]

        assert nid not in records

        records[nid] = r

        family = r[
            "source_prompt_id"
        ].rsplit("_", 1)[0]

        age = r["patient_age_group"]
        style = r["note_style"]

        family_counts[family] += 1
        age_counts[age] += 1
        style_counts[style] += 1

        has_amoxicillin = any(
            m.casefold() == "amoxicillin"
            for m in r["medications"]
        )

        has_penicillin = any(
            a.casefold() == "penicillin (rash)"
            for a in r["allergies"]
        )

        medication_counts[
            "amoxicillin_records"
        ] += int(has_amoxicillin)

        medication_counts[
            "penicillin_allergy_records"
        ] += int(has_penicillin)

        if has_amoxicillin and has_penicillin:
            independent_flags.add(nid)

assert len(records) == 20000
assert len(independent_flags) == 885
assert independent_flags == review_ids
assert medication_counts["amoxicillin_records"] == 3499
assert medication_counts["penicillin_allergy_records"] == 5037
assert clinical_ids <= set(records)

style_stats = defaultdict(Counter)
field_stats = defaultdict(Counter)

annotation_only = []
risk_gaps = []

seen_evidence = Counter()

for row in evidence_rows:

    nid = row["note_id"]
    field = row["field"]
    value = row["annotation"]

    r = records[nid]

    assert value in r[field]

    seen_evidence[(nid, field, value)] += 1

    narrative = int(row["input_note_matched"])
    concise = int(row["summary_SOAP_matched"])
    expanded = int(row["llm_summary_note_matched"])

    assert all(
        v in (0, 1)
        for v in (narrative, concise, expanded)
    )

    c = field_stats[field]

    c["annotations"] += 1
    c["narrative_matched"] += narrative
    c["concise_matched"] += concise
    c["expanded_matched"] += expanded

    if field == "risk_factors":

        style = r["note_style"]
        s = style_stats[style]

        s["annotations"] += 1
        s["narrative_matched"] += narrative
        s["narrative_unmatched"] += 1 - narrative

        if not narrative:

            risk_gaps.append({
                "note_id": nid,
                "family": row["family"],
                "note_style": style,
                "annotation": value,
                "input_note": r["input_note"]
            })

        if expanded and not narrative:

            annotation_only.append({
                "note_id": nid,
                "family": row["family"],
                "note_style": style,
                "annotation": value,
                "input_note": r["input_note"],
                "expanded_summary": r["llm_summary_note"]
            })

expected_evidence = Counter()

for nid, r in records.items():

    for field in [
        "medications",
        "allergies",
        "risk_factors",
        "sdoh_factors"
    ]:

        for value in r[field]:

            expected_evidence[
                (nid, field, value)
            ] += 1

assert seen_evidence == expected_evidence

expected = {
    "medications": (27882, 27882, 0, 27508),
    "allergies": (15031, 0, 0, 0),
    "risk_factors": (18863, 15750, 135, 10210),
    "sdoh_factors": (5918, 0, 0, 0)
}

for field, counts in expected.items():

    c = field_stats[field]

    actual = (
        c["annotations"],
        c["narrative_matched"],
        c["concise_matched"],
        c["expanded_matched"]
    )

    assert actual == counts, (field, actual)

assert len(risk_gaps) == 3113
assert len(annotation_only) == 9

style_rows = []

for style in sorted(style_counts):

    c = style_stats[style]

    style_rows.append({
        "note_style": style,
        "records": style_counts[style],
        "risk_annotations": c["annotations"],
        "narrative_matched": c["narrative_matched"],
        "narrative_unmatched": c["narrative_unmatched"]
    })

write_csv(
    OUT / "risk_evidence_by_note_style.csv",
    style_rows,
    list(style_rows[0])
)

write_csv(
    OUT / "risk_narrative_gaps_PRIVATE.csv",
    risk_gaps,
    list(risk_gaps[0])
)

write_csv(
    OUT / "expanded_risk_annotation_only_PRIVATE.csv",
    annotation_only,
    list(annotation_only[0])
)

overlap = independent_flags & clinical_ids

overlap_rows = [
    {
        "review_id": r["review_id"],
        "note_id": r["note_id"],
        "family": r["family"],
        "reviewer_pair": r["reviewer_pair"]
    }
    for r in clinical_sample
    if r["note_id"] in overlap
]

write_csv(
    OUT / "clinical_sample_overlap_PRIVATE.csv",
    overlap_rows,
    [
        "review_id", "note_id",
        "family", "reviewer_pair"
    ]
)

age_rows = []

for age in sorted(age_counts):

    flagged = sum(
        records[nid]["patient_age_group"] == age
        for nid in independent_flags
    )

    age_rows.append({
        "age_group": age,
        "records": age_counts[age],
        "flagged_records": flagged,
        "flagged_percent":
            100 * flagged / age_counts[age]
    })

write_csv(
    OUT / "medication_allergy_age_distribution.csv",
    age_rows,
    list(age_rows[0])
)

assert sha(DATASET) == EXPECTED_SHA

audit = {
    "milestone": "v2.13A.5.3",
    "reconciliation_passed": True,
    "records_verified": len(records),
    "annotation_rows_verified": len(evidence_rows),
    "logical_review_rows": len(review_rows),
    "independently_detected_cooccurrences":
        len(independent_flags),
    "cooccurrence_id_sets_identical": True,
    "field_aggregates_reconciled": True,
    "annotation_inventory_reconciled": True,
    "risk_narrative_gaps": len(risk_gaps),
    "expanded_annotation_only_risk_matches":
        len(annotation_only),
    "risk_gaps_outside_ehr_shortform": sum(
        r["note_style"] != "ehr_shortform"
        for r in risk_gaps
    ),
    "clinical_sample_records": len(clinical_ids),
    "clinical_sample_flagged_overlap": len(overlap),
    "clinical_sample_modified": False,
    "clinical_review_results_used": False,
    "independent_lexical_matching_repeated": False,
    "clinical_correctness_assessed": False,
    "medication_safety_assessed": False,
    "dataset_modified": False,
    "dataset_sha256": sha(DATASET)
}

(
    OUT / "medication_risk_reconciliation.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Medication and risk reconciliation: PASSED")
