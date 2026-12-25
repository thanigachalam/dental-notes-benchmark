import os
import re
import csv
import json
import hashlib
from pathlib import Path
from collections import Counter

ORIGINAL = Path(os.environ["DATASET"])

MASKED = Path(
    "outputs/v24/masked_inputs.jsonl"
)

OUT = Path("outputs/v213a4_1")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_ORIGINAL = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

EXPECTED_MASKED = (
    "82a678a40d282a3e6a551dccd3f3d7d81"
    "d635dbaad4881652ee2b99f00609240"
)

ALIASES = {
    "Adult prophylaxis": "PROC_PROPHY",
    "Child prophylaxis": "PROC_PROPHY",
    "Topical fluoride": "PROC_FLUORIDE"
}

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(
    sha(ORIGINAL) == EXPECTED_ORIGINAL,
    "Original dataset checksum mismatch"
)

require(
    sha(MASKED) == EXPECTED_MASKED,
    "Masked dataset checksum mismatch"
)

patterns = {
    term: re.compile(
        r"(?<!\w)"
        + r"\s+".join(
            re.escape(w)
            for w in term.split()
        )
        + r"(?!\w)",
        re.IGNORECASE
    )
    for term in ALIASES
}

masked = {}

with MASKED.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)

        require(
            r["note_id"] not in masked,
            "Duplicate masked ID"
        )

        masked[r["note_id"]] = r["input_note"]

require(
    len(masked) == 20000,
    "Masked record count mismatch"
)

counts = {
    term: Counter()
    for term in ALIASES
}

details = []
seen = set()
residual_ids = set()
original_alias_ids = set()

with ORIGINAL.open(encoding="utf-8") as f:

    for line in f:

        r = json.loads(line)
        nid = r["note_id"]

        require(
            nid not in seen,
            "Duplicate original ID"
        )

        seen.add(nid)

        require(
            nid in masked,
            "Missing masked note"
        )

        family = r[
            "source_prompt_id"
        ].rsplit("_", 1)[0]

        original_text = r["input_note"]
        masked_text = masked[nid]

        for term, regex in patterns.items():

            before = len(
                list(regex.finditer(original_text))
            )

            after = len(
                list(regex.finditer(masked_text))
            )

            counts[term][
                "original_occurrences"
            ] += before

            counts[term][
                "masked_occurrences"
            ] += after

            counts[term][
                "original_records"
            ] += int(before > 0)

            counts[term][
                "masked_records"
            ] += int(after > 0)

            if before:
                original_alias_ids.add(nid)

            if after:
                residual_ids.add(nid)

            if before or after:
                details.append({
                    "note_id": nid,
                    "family": family,
                    "procedure_code": ALIASES[term],
                    "alias": term,
                    "original_occurrences": before,
                    "masked_occurrences": after
                })

require(
    seen == set(masked),
    "Original and masked ID mismatch"
)

summary = []

for term, c in counts.items():

    original_count = c["original_occurrences"]
    residual_count = c["masked_occurrences"]

    summary.append({
        "alias": term,
        "procedure_code": ALIASES[term],
        "original_records": c["original_records"],
        "masked_records": c["masked_records"],
        "original_occurrences": original_count,
        "masked_occurrences": residual_count,
        "net_occurrence_reduction_percent": (
            100 * (
                original_count - residual_count
            ) / original_count
            if original_count else None
        )
    })

def write_csv(name, rows, fields):
    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

write_csv(
    "residual_alias_summary.csv",
    summary,
    list(summary[0])
)

write_csv(
    "residual_alias_details_PRIVATE.csv",
    details,
    [
        "note_id", "family", "procedure_code",
        "alias", "original_occurrences",
        "masked_occurrences"
    ]
)

require(
    sha(ORIGINAL) == EXPECTED_ORIGINAL,
    "Original dataset changed"
)

require(
    sha(MASKED) == EXPECTED_MASKED,
    "Masked dataset changed"
)

audit = {
    "milestone": "v2.13A.4.1",
    "execution_completed": True,
    "records_checked": len(seen),
    "aliases_checked": len(ALIASES),
    "original_dataset_sha256": sha(ORIGINAL),
    "masked_dataset_sha256": sha(MASKED),
    "original_records_with_aliases":
        len(original_alias_ids),
    "masked_records_with_residual_aliases":
        len(residual_ids),
    "residual_alias_record_percent":
        100 * len(residual_ids) / len(seen),
    "alias_results": summary,
    "comprehensive_leakage_audit": False,
    "original_dataset_modified": False,
    "masked_dataset_modified": False,
    "benchmark_predictions_modified": False
}

(
    OUT / "residual_alias_masking_audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Residual alias masking audit: COMPLETED")
