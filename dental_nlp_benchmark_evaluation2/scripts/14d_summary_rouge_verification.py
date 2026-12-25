import os
import re
import csv
import json
import gzip
import math
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

from rouge_score import rouge_scorer

OUT = Path("outputs/v210c1")
OUT.mkdir(parents=True, exist_ok=True)

DATASET = Path(os.environ["DATASET"])

ARCHIVE = Path(
    "outputs/v210b/"
    "summary_predictions_PRIVATE.jsonl.gz"
)

EXPECTED_DATASET_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35"
)

EXPECTED_ARCHIVE_SHA = (
    "7a6097d4422389f5b658dc8b2697af8de8a0b9b59daf6d41b6a761e19c5d4383"
)

METRICS = ["rouge1", "rouge2", "rougeL"]
SAMPLE_PER_GROUP = 10
SEED = 2026


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()


assert sha(DATASET) == EXPECTED_DATASET_SHA
assert sha(ARCHIVE) == EXPECTED_ARCHIVE_SHA

print("Input checksums: PASSED")

records = {}

with DATASET.open() as f:
    for line in f:
        r = json.loads(line)
        note_id = r["note_id"]

        assert note_id not in records

        records[note_id] = {
            "family": re.sub(
                r"_\d{2}$",
                "",
                r["source_prompt_id"]
            ),
            "summary_SOAP": r["summary_SOAP"],
            "llm_summary_note": r["llm_summary_note"]
        }

assert len(records) == 20000

groups = defaultdict(list)
counts = Counter()
total = 0

with gzip.open(ARCHIVE, "rt") as f:
    for line in f:

        r = json.loads(line)
        note_id = r["note_id"]

        assert note_id in records
        assert r["family"] == records[note_id]["family"]

        key = (
            r["fold"],
            r["family"],
            r["variant"],
            r["reference"],
            r["baseline"]
        )

        counts[key] += 1
        total += 1

        rank = hashlib.sha256(
            f"{SEED}:{note_id}".encode()
        ).hexdigest()

        bucket = groups[key]

        if (
            len(bucket) < SAMPLE_PER_GROUP
            or rank < bucket[-1][0]
        ):
            bucket.append((rank, note_id, r))
            bucket.sort(key=lambda x: (x[0], x[1]))

            if len(bucket) > SAMPLE_PER_GROUP:
                bucket.pop()

assert total == 320000
assert len(groups) == 160
assert all(n == 2000 for n in counts.values())

print("Archive and family alignment: PASSED")

scorer = rouge_scorer.RougeScorer(
    METRICS,
    use_stemmer=False
)

details = []
mismatches = 0
max_difference = 0.0

for key, bucket in sorted(groups.items()):

    assert len(bucket) == SAMPLE_PER_GROUP

    for _, note_id, r in bucket:

        reference = records[note_id][r["reference"]]
        candidate = r["candidate"]

        scores = scorer.score(
            reference,
            candidate
        )

        row = {
            "fold": r["fold"],
            "family": r["family"],
            "variant": r["variant"],
            "reference": r["reference"],
            "baseline": r["baseline"],
            "note_id": note_id
        }

        passed = True

        for metric in METRICS:
            for field in [
                "precision",
                "recall",
                "fmeasure"
            ]:
                name = f"{metric}_{field}"

                actual = getattr(
                    scores[metric], field
                )

                stored = r[name]
                difference = abs(actual - stored)

                max_difference = max(
                    max_difference,
                    difference
                )

                row[f"{name}_stored"] = stored
                row[f"{name}_recomputed"] = actual

                if not math.isclose(
                    actual,
                    stored,
                    rel_tol=1e-10,
                    abs_tol=1e-12
                ):
                    mismatches += 1
                    passed = False

        row["passed"] = passed
        details.append(row)

assert len(details) == 1600

with (
    OUT / "rouge_recomputation_details.csv"
).open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(details[0])
    )

    writer.writeheader()
    writer.writerows(details)

result = {
    "passed": mismatches == 0,
    "dataset_sha256": sha(DATASET),
    "archive_sha256": sha(ARCHIVE),
    "archive_records_scanned": total,
    "family_configurations_verified": len(groups),
    "sample_per_family_configuration": SAMPLE_PER_GROUP,
    "selection_seed": SEED,
    "sampled_evaluations": len(details),
    "unique_sampled_note_ids": len({
        r["note_id"] for r in details
    }),
    "metric_values_recomputed": len(details) * 9,
    "metric_mismatches": mismatches,
    "maximum_absolute_difference": max_difference,
    "scope": (
        "Deterministic stratified raw ROUGE "
        "recomputation using the original "
        "scoring library and frozen references; "
        "not exhaustive metric recomputation "
        "or clinical validation."
    )
}

(
    OUT / "rouge_recomputation_audit.json"
).write_text(
    json.dumps(result, indent=2) + "\n"
)

print(json.dumps(result, indent=2))

assert mismatches == 0

print("Raw ROUGE verification: PASSED")
