"""Independent reconciliation of all ClinicalBERT test archives."""

import csv
import gzip
import hashlib
import json
import math
import os
import statistics
import time

from collections import Counter
from pathlib import Path

START = time.time()

ROOT = Path("outputs/v214d/runs")
OUT = Path("outputs/v214f")
OUT.mkdir(parents=True, exist_ok=True)

DATASET = Path(os.environ["DATASET"])

EXPECTED_DATASET_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

CONFIG = Path("configs/clinicalbert_r2_v214c.json")

PLAN = Path(
    "outputs/v214c/clinicalbert_experiment_plan.json"
)

CODEBOOKS = {
    "diagnosis": (
        Path("../codebooks/icd10_cm_diagnosis_mappings_v21.csv"),
        "diagnosis_code",
        49
    ),
    "procedure": (
        Path("../codebooks/internal_procedure_code_definitions_v21.csv"),
        "procedure_code",
        31
    )
}

SCOPES = [
    "all",
    "seen",
    "test_supported",
    "seen_test_supported"
]

TOLERANCE = 1e-10


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def divide(a, b):
    return a / b if b else 0.0


def compare(actual, expected, context):

    if isinstance(expected, bool):
        assert actual is expected, context

    elif isinstance(expected, (float, int)):
        assert math.isclose(
            actual,
            expected,
            rel_tol=TOLERANCE,
            abs_tol=TOLERANCE
        ), (context, actual, expected)

    else:
        assert actual == expected, (
            context, actual, expected
        )


def calculate_metrics(truth, predictions, labels):

    labels = set(labels)

    tp = Counter()
    fp = Counter()
    fn = Counter()

    exact = 0

    for t, p in zip(truth, predictions):

        t = t & labels
        p = p & labels

        tp.update(t & p)
        fp.update(p - t)
        fn.update(t - p)

        exact += int(t == p)

    per_label = []

    for label in sorted(labels):

        a = tp[label]
        b = fp[label]
        c = fn[label]

        per_label.append({
            "label": label,
            "tp": a,
            "fp": b,
            "fn": c,
            "support": a + c,
            "precision": divide(a, a + b),
            "recall": divide(a, a + c),
            "f1": divide(2 * a, 2 * a + b + c)
        })

    a = sum(tp.values())
    b = sum(fp.values())
    c = sum(fn.values())

    def macro(key):
        return divide(
            sum(r[key] for r in per_label),
            len(labels)
        )

    result = {
        "records": len(truth),
        "label_count": len(labels),
        "scope_defined": bool(labels),
        "tp": a,
        "fp": b,
        "fn": c,
        "micro_precision": divide(a, a + b),
        "micro_recall": divide(a, a + c),
        "micro_f1": divide(2 * a, 2 * a + b + c),
        "macro_precision": macro("precision"),
        "macro_recall": macro("recall"),
        "macro_f1": macro("f1"),
        "exact_match": divide(exact, len(truth)),
        "truth_assignments": a + c,
        "predicted_assignments": a + b
    }

    return result, per_label


def load_codebook(task):

    path, column, expected = CODEBOOKS[task]

    with path.open(newline="", encoding="utf-8-sig") as f:
        labels = {
            row[column].strip()
            for row in csv.DictReader(f)
        }

    assert len(labels) == expected
    return labels


def load_dataset():

    assert sha256(DATASET) == EXPECTED_DATASET_SHA

    records = {}

    with DATASET.open(encoding="utf-8") as f:

        for line in f:

            row = json.loads(line)
            note_id = row["note_id"]

            assert note_id not in records

            records[note_id] = {
                "diagnosis": {
                    x["diagnosis_code"]
                    for x in row["diagnoses"]
                },
                "procedure": {
                    x["procedure_code_base"]
                    for x in row["procedures"]
                }
            }

    assert len(records) == 20000
    return records


def load_fold(fold, records):

    path = Path(
        f"outputs/v23/fold_{fold:02d}_manifest.csv"
    )

    groups = {
        "train": set(),
        "validation": set(),
        "test": set()
    }

    with path.open(newline="") as f:

        for row in csv.DictReader(f):

            note_id = row["note_id"]
            split = row["split"]

            assert note_id not in groups[split]
            groups[split].add(note_id)

    assert len(groups["train"]) == 12000
    assert len(groups["validation"]) == 4000
    assert len(groups["test"]) == 4000

    assert not groups["train"] & groups["validation"]
    assert not groups["train"] & groups["test"]
    assert not groups["validation"] & groups["test"]

    assert set.union(*groups.values()) == set(records)

    return groups


def write_csv(path, rows):

    assert rows

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


records = load_dataset()

codebooks = {
    task: load_codebook(task)
    for task in CODEBOOKS
}

for task, labels in codebooks.items():

    observed = set().union(
        *(r[task] for r in records.values())
    )

    assert observed == labels, task

folds = {
    fold: load_fold(fold, records)
    for fold in range(1, 6)
}

test_counts = Counter()

for groups in folds.values():
    test_counts.update(groups["test"])

assert set(test_counts) == set(records)
assert set(test_counts.values()) == {1}

plan = read_json(PLAN)

assert len(plan) == 60

expected_ids = {r["run_id"] for r in plan}

assert len(expected_ids) == 60

assert expected_ids == {
    p.parent.name
    for p in ROOT.glob("*/test_complete.json")
}

inventory = read_json(
    OUT / "test_archive_inventory.json"
)

assert inventory["passed"]

inventory_hashes = {
    r["run_id"]: r["archive_sha256"]
    for r in inventory["results"]
}

assert set(inventory_hashes) == expected_ids

config_hash = sha256(CONFIG)

summary_rows = []
label_rows = []
coverage_rows = []

total_records = 0
total_probability_values = 0
total_metric_values = 0
total_per_label_values = 0

for run in plan:

    run_id = run["run_id"]
    fold = run["fold"]
    task = run["task"]
    variant = run["variant"]
    seed = run["seed"]

    folder = ROOT / run_id

    completed = read_json(
        folder / "test_complete.json"
    )

    training_path = folder / "training_complete.json"
    training = read_json(training_path)

    assert completed["passed"]
    assert training["passed"]

    assert completed["run"] == run
    assert training["run"] == run

    assert completed["configuration_sha256"] == config_hash

    assert completed["training_evidence_sha256"] == sha256(
        training_path
    )

    assert completed["selected"] == training["selected"]

    threshold = completed["selected"]["threshold"]

    assert 0 <= threshold <= 1

    groups = folds[fold]

    all_labels = codebooks[task]

    train_labels = set().union(
        *(records[n][task] for n in groups["train"])
    )

    test_labels = set().union(
        *(records[n][task] for n in groups["test"])
    )

    ordered_labels = completed["training_labels"]

    assert len(ordered_labels) == len(set(ordered_labels))
    assert set(ordered_labels) == train_labels

    assert set(completed["all_labels"]) == all_labels

    archive = folder / "test_predictions_PRIVATE.jsonl.gz"

    archive_hash = sha256(archive)

    assert archive_hash == completed["prediction_archive_sha256"]
    assert archive_hash == inventory_hashes[run_id]

    truth = []
    predictions = []
    observed_ids = set()

    with gzip.open(archive, "rt", encoding="utf-8") as f:

        for line in f:

            row = json.loads(line)
            note_id = row["note_id"]

            assert note_id not in observed_ids
            assert note_id in groups["test"]

            observed_ids.add(note_id)

            t = set(row["truth"])
            p = set(row["prediction"])

            assert len(t) == len(row["truth"])
            assert len(p) == len(row["prediction"])

            assert t == records[note_id][task]
            assert p <= train_labels

            probabilities = row["probabilities"]

            assert len(probabilities) == len(ordered_labels)

            assert all(
                math.isfinite(x) and 0 <= x <= 1
                for x in probabilities
            )

            reconstructed = {
                label
                for label, prob in zip(
                    ordered_labels, probabilities
                )
                if prob >= threshold
            }

            assert reconstructed == p, (
                run_id, note_id, reconstructed, p
            )

            truth.append(t)
            predictions.append(p)

            total_probability_values += len(probabilities)

    assert observed_ids == groups["test"]
    assert len(truth) == 4000
    assert completed["test_records"] == 4000

    total_records += len(truth)

    scope_labels = {
        "all": all_labels,
        "seen": train_labels,
        "test_supported": test_labels,
        "seen_test_supported": train_labels & test_labels
    }

    stored_labels = read_json(
        folder / "test_per_label_metrics.json"
    )

    assert set(stored_labels) == set(SCOPES)
    assert set(completed["metrics"]) == set(SCOPES)

    identity = {
        "run_id": run_id,
        "fold": fold,
        "task": task,
        "variant": variant,
        "seed": seed
    }

    for scope in SCOPES:

        calculated, per_label = calculate_metrics(
            truth,
            predictions,
            scope_labels[scope]
        )

        reported = completed["metrics"][scope]

        for key, value in calculated.items():

            compare(
                value,
                reported[key],
                (run_id, scope, key)
            )

            total_metric_values += 1

        reference = {
            r["label"]: r
            for r in stored_labels[scope]
        }

        assert len(reference) == len(stored_labels[scope])

        assert set(reference) == scope_labels[scope]

        for row in per_label:

            label = row["label"]

            for key, value in row.items():

                compare(
                    value,
                    reference[label][key],
                    (run_id, scope, label, key)
                )

                total_per_label_values += 1

            label_rows.append({
                **identity,
                "scope": scope,
                **row
            })

        summary_rows.append({
            **identity,
            "scope": scope,
            "selected_epoch": completed["selected"]["epoch"],
            "selected_threshold": threshold,
            **calculated
        })

    truth_count = sum(len(t) for t in truth)

    seen_count = sum(
        len(t & train_labels)
        for t in truth
    )

    unseen_count = truth_count - seen_count

    all_metrics = completed["metrics"]["all"]
    seen_metrics = completed["metrics"]["seen"]

    assert all_metrics["fn"] - seen_metrics["fn"] == unseen_count

    coverage_rows.append({
        **identity,
        "all_labels": len(all_labels),
        "training_labels": len(train_labels),
        "test_labels": len(test_labels),
        "seen_test_labels": len(train_labels & test_labels),
        "truth_assignments": truth_count,
        "seen_truth_assignments": seen_count,
        "unseen_truth_assignments": unseen_count,
        "seen_assignment_coverage": divide(
            seen_count, truth_count
        ),
        "records_with_unseen_labels": sum(
            bool(t - train_labels) for t in truth
        ),
        "unseen_fraction_of_false_negatives": divide(
            unseen_count, all_metrics["fn"]
        )
    })

    print(
        run_id,
        "records=4000",
        "all_micro_f1=",
        round(all_metrics["micro_f1"], 6),
        "seen_micro_f1=",
        round(seen_metrics["micro_f1"], 6),
        "PASS",
        flush=True
    )

assert total_records == 240000
assert len(summary_rows) == 240
assert len(coverage_rows) == 60

write_csv(
    OUT / "clinicalbert_test_results_verified.csv",
    summary_rows
)

write_csv(
    OUT / "clinicalbert_per_label_verified.csv",
    label_rows
)

write_csv(
    OUT / "clinicalbert_label_coverage_verified.csv",
    coverage_rows
)

audit = {
    "milestone": "v2.14F.2",
    "dataset_sha256": EXPECTED_DATASET_SHA,
    "configuration_sha256": config_hash,
    "runs_verified": len(plan),
    "unique_dataset_records": len(records),
    "prediction_records_verified": total_records,
    "probability_values_verified": total_probability_values,
    "metric_scope_configurations_verified": len(summary_rows),
    "aggregate_metric_values_verified": total_metric_values,
    "per_label_rows_verified": len(label_rows),
    "per_label_values_verified": total_per_label_values,
    "test_membership_verified": True,
    "ground_truth_verified": True,
    "training_vocabulary_verified": True,
    "threshold_predictions_verified": True,
    "prediction_archive_checksums_verified": True,
    "metric_recomputation_completed": True,
    "metric_mismatches": 0,
    "additional_model_training": False,
    "additional_model_inference": False,
    "clinical_correctness_assessed": False,
    "elapsed_seconds": round(time.time() - START, 3),
    "passed": True
}

(OUT / "clinicalbert_independent_metric_audit.json").write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\nINDEPENDENT CLINICALBERT METRIC AUDIT: PASSED")
print(json.dumps(audit, indent=2))

