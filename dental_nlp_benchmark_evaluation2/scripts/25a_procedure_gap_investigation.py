import csv
import json
import os
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(os.environ["DATASET"])
SOURCE = Path("outputs/v213a3")
OUT = Path("outputs/v213a3_1")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

SEED = 20261207

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset checksum mismatch"
)

evidence_path = (
    SOURCE /
    "procedure_annotation_evidence_PRIVATE.csv"
)

additional_path = (
    SOURCE /
    "additional_narrative_procedures_PRIVATE.csv"
)

input_hashes = {
    str(p): sha(p)
    for p in [evidence_path, additional_path]
}

evidence = read_csv(evidence_path)
additional = read_csv(additional_path)

require(
    len(evidence) == 78000,
    "Unexpected annotation count"
)

require(
    len(additional) == 4064,
    "Unexpected additional code count"
)

groups = defaultdict(list)
counts = Counter()

for row in evidence:

    status = row["source_support_status"]

    if status in {
        "NO_EXPLICIT_SUPPORT",
        "AMBIGUOUS_ONLY"
    }:

        key = (
            row["family"],
            row["procedure_code"],
            status
        )

        groups[key].append(row)
        counts[status] += 1

require(
    counts["NO_EXPLICIT_SUPPORT"] == 6000,
    "Unmatched count mismatch"
)

require(
    counts["AMBIGUOUS_ONLY"] == 10000,
    "Ambiguous count mismatch"
)

for row in additional:

    key = (
        row["family"],
        row["procedure_code"],
        "ADDITIONAL_NARRATIVE_CODE"
    )

    groups[key].append(row)

    counts[
        "ADDITIONAL_NARRATIVE_CODE"
    ] += 1

rng = random.Random(SEED)

selected = []
distribution = []

for key, rows in sorted(groups.items()):

    rows = sorted(
        rows,
        key=lambda r: r["note_id"]
    )

    sample = rng.sample(
        rows,
        min(10, len(rows))
    )

    family, code, status = key

    distribution.append({
        "family": family,
        "procedure_code": code,
        "evidence_status": status,
        "population": len(rows),
        "sampled": len(sample)
    })

    for row in sample:
        selected.append({
            "note_id": row["note_id"],
            "family": family,
            "procedure_code": code,
            "evidence_status": status
        })

selected_ids = {
    r["note_id"]
    for r in selected
}

records = {}
all_ids = set()

with DATASET.open(encoding="utf-8") as f:

    for line in f:

        r = json.loads(line)
        nid = r["note_id"]

        require(
            nid not in all_ids,
            "Duplicate dataset note ID"
        )

        all_ids.add(nid)

        if nid in selected_ids:
            records[nid] = r

require(
    len(all_ids) == 20000,
    "Unexpected dataset size"
)

require(
    set(records) == selected_ids,
    "Selected record alignment failed"
)

details = []

for row in selected:

    r = records[row["note_id"]]

    require(
        r["source_prompt_id"].rsplit("_", 1)[0]
        == row["family"],
        "Family mismatch"
    )

    details.append({
        **row,
        "input_note": r["input_note"],
        "chief_complaint": r["chief_complaint"],
        "findings_text": r["findings_text"],
        "procedures": json.dumps(
            r["procedures"],
            ensure_ascii=False
        ),
        "procedure_evidence_status": r.get(
            "procedure_evidence_status"
        ),
        "procedure_evidence_notes": json.dumps(
            r.get("procedure_evidence_notes"),
            ensure_ascii=False
        ),
        "summary_SOAP": r["summary_SOAP"],
        "llm_summary_note": r[
            "llm_summary_note"
        ]
    })

def write_csv(name, rows):

    require(bool(rows), "Empty output")

    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

write_csv(
    "procedure_gap_distribution.csv",
    distribution
)

write_csv(
    "procedure_gap_sample_PRIVATE.csv",
    details
)

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset changed"
)

for path, expected in input_hashes.items():
    require(
        sha(Path(path)) == expected,
        "Upstream evidence changed"
    )

audit = {
    "milestone": "v2.13A.3.1",
    "execution_completed": True,
    "dataset_sha256": sha(DATASET),
    "input_hashes": input_hashes,
    "sampling_seed": SEED,
    "records_scanned": len(all_ids),
    "annotation_evidence_rows": len(evidence),
    "target_evidence_counts": dict(counts),
    "investigation_groups": len(groups),
    "sampled_evidence_rows": len(details),
    "unique_sampled_records": len(selected_ids),
    "sample_per_group_maximum": 10,
    "clinical_correctness_assessed": False,
    "manual_context_review_pending": True,
    "dataset_modified": False
}

(OUT / "procedure_gap_investigation.json").write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Procedure gap investigation: COMPLETED")
