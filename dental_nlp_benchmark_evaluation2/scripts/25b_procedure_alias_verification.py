import csv
import re
import os
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(os.environ["DATASET"])
SOURCE = Path("outputs/v213a3")
OUT = Path("outputs/v213a3_2")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

ALIASES = {
    ("P_HYGIENE_RECALL", "PROC_PROPHY"):
        "Adult prophylaxis",
    ("P_PED_RECALL", "PROC_PROPHY"):
        "Child prophylaxis",
    ("P_HYGIENE_RECALL", "PROC_FLUORIDE"):
        "Topical fluoride"
}

CODEBOOK = Path(
    "../codebooks/"
    "internal_procedure_code_definitions_v21.csv"
)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def read_csv(path):
    with path.open(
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

def pattern(term):
    return re.compile(
        r"(?<!\w)"
        + r"\s+".join(
            re.escape(w)
            for w in term.split()
        )
        + r"(?!\w)",
        re.IGNORECASE
    )

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset checksum mismatch"
)

annotation_path = (
    SOURCE /
    "procedure_annotation_evidence_PRIVATE.csv"
)

additional_path = (
    SOURCE /
    "additional_narrative_procedures_PRIVATE.csv"
)

input_hashes = {
    str(p): sha(p)
    for p in [
        annotation_path,
        additional_path,
        CODEBOOK
    ]
}

evidence = read_csv(annotation_path)
additional = read_csv(additional_path)

require(len(evidence) == 78000,
        "Annotation count mismatch")

require(len(additional) == 4064,
        "Additional evidence count mismatch")

status_counts = Counter(
    r["source_support_status"]
    for r in evidence
)

require(
    status_counts == {
        "NARRATIVE_SUPPORTED": 62000,
        "AMBIGUOUS_ONLY": 10000,
        "NO_EXPLICIT_SUPPORT": 6000
    },
    "Upstream status counts changed"
)

gaps = [
    r for r in evidence
    if r["source_support_status"]
    == "NO_EXPLICIT_SUPPORT"
]

require(
    {
        (r["family"], r["procedure_code"])
        for r in gaps
    } == set(ALIASES),
    "Unexpected unmatched procedure group"
)

codebook = {
    r["procedure_code"]: r
    for r in read_csv(CODEBOOK)
}

rad_term = codebook[
    "PROC_RAD_REVIEW"
]["procedure_text"]

rad_pattern = pattern(rad_term)

alias_patterns = {
    key: pattern(term)
    for key, term in ALIASES.items()
}

records = {}

with DATASET.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        nid = r["note_id"]

        require(
            nid not in records,
            "Duplicate note ID"
        )

        records[nid] = r

require(len(records) == 20000,
        "Dataset size mismatch")

def get_record(row):
    r = records[row["note_id"]]

    require(
        r["source_prompt_id"].rsplit("_", 1)[0]
        == row["family"],
        "Family alignment mismatch"
    )

    return r

details = []
group_counts = defaultdict(Counter)
recovered_ids = set()

for row in gaps:

    r = get_record(row)

    key = (
        row["family"],
        row["procedure_code"]
    )

    alias = ALIASES[key]
    regex = alias_patterns[key]

    note = r["input_note"]
    match = regex.search(note)

    concise_match = bool(
        regex.search(r["summary_SOAP"])
    )

    expanded_match = bool(
        regex.search(r["llm_summary_note"])
    )

    recovered = bool(match)

    group_counts[key]["annotations"] += 1
    group_counts[key]["narrative_recovered"] += (
        int(recovered)
    )
    group_counts[key]["concise_alias_match"] += (
        int(concise_match)
    )
    group_counts[key]["expanded_alias_match"] += (
        int(expanded_match)
    )

    if recovered:
        recovered_ids.add(row["note_id"])

        start = max(0, match.start() - 100)
        end = min(len(note), match.end() + 100)
        context = note[start:end]

        matched_text = match.group()
        match_start = match.start()
        match_end = match.end()

        require(
            note[match_start:match_end]
            == matched_text,
            "Evidence offset mismatch"
        )

    else:
        context = ""
        matched_text = ""
        match_start = ""
        match_end = ""

    details.append({
        "note_id": row["note_id"],
        "family": key[0],
        "procedure_code": key[1],
        "generator_alias": alias,
        "narrative_recovered": recovered,
        "concise_alias_match": concise_match,
        "expanded_alias_match": expanded_match,
        "matched_text": matched_text,
        "match_start": match_start,
        "match_end": match_end,
        "context": context
    })

group_summary = []

for key, counts in sorted(
    group_counts.items()
):
    total = counts["annotations"]
    recovered = counts["narrative_recovered"]

    group_summary.append({
        "family": key[0],
        "procedure_code": key[1],
        "generator_alias": ALIASES[key],
        "annotations": total,
        "narrative_recovered": recovered,
        "remaining_unmatched": total - recovered,
        "recovery_percent": 100 * recovered / total,
        "concise_alias_match":
            counts["concise_alias_match"],
        "expanded_alias_match":
            counts["expanded_alias_match"]
    })

rad_details = []
rad_counts = defaultdict(Counter)

for row in additional:

    require(
        row["procedure_code"] == "PROC_RAD_REVIEW",
        "Unexpected additional procedure code"
    )

    r = get_record(row)
    note = r["input_note"]
    matches = list(rad_pattern.finditer(note))

    family = row["family"]

    rad_counts[family]["records"] += 1
    rad_counts[family]["records_with_match"] += (
        int(bool(matches))
    )
    rad_counts[family]["match_occurrences"] += (
        len(matches)
    )

    for match in matches:

        start = max(0, match.start() - 120)
        end = min(len(note), match.end() + 120)

        rad_details.append({
            "note_id": row["note_id"],
            "family": family,
            "procedure_code": "PROC_RAD_REVIEW",
            "matched_text": match.group(),
            "match_start": match.start(),
            "match_end": match.end(),
            "context": note[start:end],
            "context_classification":
                "PENDING_REVIEW"
        })

rad_summary = [
    {
        "family": family,
        "records": counts["records"],
        "records_with_match":
            counts["records_with_match"],
        "match_occurrences":
            counts["match_occurrences"]
    }
    for family, counts
    in sorted(rad_counts.items())
]

write_csv(
    "procedure_alias_evidence_PRIVATE.csv",
    details,
    list(details[0])
)

write_csv(
    "procedure_alias_group_summary.csv",
    group_summary,
    list(group_summary[0])
)

write_csv(
    "radiographic_review_contexts_PRIVATE.csv",
    rad_details,
    [
        "note_id",
        "family",
        "procedure_code",
        "matched_text",
        "match_start",
        "match_end",
        "context",
        "context_classification"
    ]
)

write_csv(
    "radiographic_review_family_summary.csv",
    rad_summary,
    list(rad_summary[0])
)

recovered = sum(
    int(r["narrative_recovered"])
    for r in details
)

remaining = 6000 - recovered
revised_unambiguous = 62000 + recovered

require(
    revised_unambiguous + 10000 + remaining
    == 78000,
    "Revised counts do not reconcile"
)

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset changed"
)

for path, expected in input_hashes.items():
    require(
        sha(Path(path)) == expected,
        "Upstream input changed"
    )

audit = {
    "milestone": "v2.13A.3.2",
    "execution_completed": True,
    "dataset_sha256": sha(DATASET),
    "input_hashes": input_hashes,
    "records_checked": len(records),
    "procedure_annotations": 78000,
    "original_unambiguous_matches": 62000,
    "original_ambiguous_matches": 10000,
    "original_unmatched": 6000,
    "generator_alias_groups": len(ALIASES),
    "alias_recovered_annotations": recovered,
    "alias_recovered_unique_records":
        len(recovered_ids),
    "remaining_unmatched": remaining,
    "revised_unambiguous_matches":
        revised_unambiguous,
    "revised_unambiguous_percent":
        100 * revised_unambiguous / 78000,
    "revised_including_ambiguous_percent":
        100 * (revised_unambiguous + 10000)
        / 78000,
    "additional_radiographic_review_records":
        len(additional),
    "radiographic_review_context_occurrences":
        len(rad_details),
    "alias_selection_source":
        "original_generator_inspection",
    "family_conditioned_diagnostic_analysis": True,
    "benchmark_predictions_modified": False,
    "procedure_codes_merged": False,
    "clinical_correctness_assessed": False,
    "negation_detection_performed": False,
    "procedure_completion_verified": False,
    "radiographic_context_review_pending": True,
    "independent_verification_pending": True,
    "dataset_modified": False
}

(
    OUT / "procedure_alias_verification.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Procedure alias verification: COMPLETED")
