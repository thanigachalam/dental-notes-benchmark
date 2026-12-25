import os
import sys
import csv
import json
from pathlib import Path
from collections import Counter
from importlib import import_module

sys.path.insert(0, "scripts")

from r2_common import load, family, sha

tooth = import_module("12_tooth_audit")


def verify_manifest(manifest_path):

    with open(manifest_path) as f:
        for line in f:

            if not line.strip():
                continue

            expected, filename = line.strip().split(
                maxsplit=1
            )

            filename = filename.lstrip("*")
            path = Path(filename)

            actual = sha(path)

            if actual != expected:
                raise ValueError(
                    f"Checksum mismatch: {path}\n"
                    f"Expected: {expected}\n"
                    f"Actual:   {actual}"
                )

            print(f"Verified: {path}")


for manifest in [
    "manifests/family_disjoint_v23.sha256",
    "manifests/label_masking_v24.sha256",
    "manifests/tooth_audit_v29.sha256"
]:
    verify_manifest(manifest)


rows = load(os.environ["DATASET"])

masked_path = Path(
    "outputs/v24/masked_inputs.jsonl"
)

masked = {}

with masked_path.open() as f:

    for line in f:

        r = json.loads(line)

        assert r["note_id"] not in masked

        masked[r["note_id"]] = r["input_note"]

assert set(rows) == set(masked)

results = []
predictions = []
test_counts = Counter()

for fold in range(1, 6):

    path = Path(
        f"outputs/v23/fold_{fold:02d}_manifest.csv"
    )

    with path.open(newline="") as f:
        manifest = list(csv.DictReader(f))

    test_ids = [
        r["note_id"]
        for r in manifest
        if r["split"] == "test"
    ]

    assert len(test_ids) == 4000
    assert len(set(test_ids)) == 4000

    test_counts.update(test_ids)

    for variant in ["original", "masked"]:

        tp = fp = fn = exact = 0

        for note_id in test_ids:

            row = rows[note_id]

            _, gold, _ = tooth.audit(row)

            text = (
                row["input_note"]
                if variant == "original"
                else masked[note_id]
            )

            pred = tooth.mentions(text)

            tp += len(gold & pred)
            fp += len(pred - gold)
            fn += len(gold - pred)

            exact += int(gold == pred)

            predictions.append({
                "fold": fold,
                "variant": variant,
                "note_id": note_id,
                "family": family(
                    row["source_prompt_id"]
                ),
                "gold": sorted(gold),
                "predicted": sorted(pred)
            })

        precision = (
            tp / (tp + fp)
            if tp + fp else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn else 0
        )

        denominator = 2 * tp + fp + fn

        f1 = (
            2 * tp / denominator
            if denominator else 0
        )

        result = {
            "fold": fold,
            "variant": variant,
            "records": len(test_ids),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "micro_precision": precision,
            "micro_recall": recall,
            "micro_f1": f1,
            "exact_set_match": exact / len(test_ids)
        }

        results.append(result)

        print(json.dumps(result))


assert set(test_counts) == set(rows)
assert all(v == 1 for v in test_counts.values())

assert len(results) == 10
assert len(predictions) == 40000

out = Path("outputs/v29c")
out.mkdir(parents=True, exist_ok=True)

with (
    out / "tooth_benchmark_results.csv"
).open("w", newline="") as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

with (
    out / "tooth_predictions_PRIVATE.jsonl"
).open("w") as f:

    for r in predictions:
        f.write(json.dumps(r) + "\n")

print("Configurations:", len(results))
print("Record evaluations:", len(predictions))
print("Validation: PASSED")
