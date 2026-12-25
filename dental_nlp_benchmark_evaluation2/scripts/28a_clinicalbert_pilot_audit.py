"""Validate the four ClinicalBERT pilot experiments."""

import hashlib
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("scripts").resolve()))

metrics = importlib.import_module(
    "25_clinicalbert_metrics"
)

loader = importlib.import_module(
    "24_clinicalbert_data_loader"
)

ROOT = Path("outputs/v214d/runs")
OUT = Path("outputs/v214d")

CONFIG = Path(
    "configs/clinicalbert_r2_v214c.json"
)

PLAN = Path(
    "outputs/v214c/clinicalbert_experiment_plan.json"
)

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

config = json.loads(CONFIG.read_text())
plan = json.loads(PLAN.read_text())

pilots = [r for r in plan if r["pilot"]]

assert len(pilots) == 4

results = []

for run in pilots:

    run_id = run["run_id"]
    directory = ROOT / run_id

    completed = json.loads(
        (directory / "training_complete.json").read_text()
    )

    assert completed["passed"]
    assert completed["run"] == run
    assert completed["configuration_sha256"] == sha256(CONFIG)
    assert completed["epochs_completed"] == 3
    assert completed["training_steps"] == 2250
    assert completed["test_evaluated"] is False

    assert not (
        directory / "test_complete.json"
    ).exists()

    assert not (
        directory / "test_predictions_PRIVATE.jsonl.gz"
    ).exists()

    checkpoint = directory / "best_model"

    for name, digest in completed[
        "checkpoint_hashes"
    ].items():
        assert sha256(checkpoint / name) == digest

    history_path = directory / "training_history.json"

    assert sha256(history_path) == completed[
        "training_history_sha256"
    ]

    history = json.loads(history_path.read_text())

    assert len(history) == 3

    assert [r["epoch"] for r in history] == [1, 2, 3]

    assert all(
        math.isfinite(r["training_loss"])
        for r in history
    )

    thresholds = config["evaluation"][
        "threshold_candidates"
    ]

    for epoch in history:

        candidates = epoch["threshold_candidates"]

        assert [
            r["threshold"] for r in candidates
        ] == thresholds

        best = min(
            candidates,
            key=lambda r: (
                -r["micro_f1"],
                abs(r["threshold"] - 0.5),
                r["threshold"]
            )
        )

        assert best["threshold"] == epoch["threshold"]

        assert math.isclose(
            best["micro_f1"],
            epoch["validation_micro_f1"],
            abs_tol=1e-12
        )

    best_epoch = min(
        history,
        key=lambda r: (
            -r["validation_micro_f1"],
            r["epoch"]
        )
    )

    selected = completed["selected"]

    assert selected["epoch"] == best_epoch["epoch"]

    assert selected["threshold"] == best_epoch["threshold"]

    assert math.isclose(
        selected["validation_micro_f1"],
        best_epoch["validation_micro_f1"],
        abs_tol=1e-12
    )

    probability_path = (
        directory /
        "selected_validation_probabilities.npz"
    )

    truth_path = (
        directory /
        "selected_validation_truth.json"
    )

    assert sha256(probability_path) == completed[
        "validation_probability_sha256"
    ]

    assert sha256(truth_path) == completed[
        "validation_truth_sha256"
    ]

    with np.load(
        probability_path,
        allow_pickle=False
    ) as archive:

        probabilities = archive["probabilities"]
        note_ids = archive["note_ids"].tolist()

    truth_rows = json.loads(truth_path.read_text())

    assert len(note_ids) == 4000
    assert len(set(note_ids)) == 4000

    assert note_ids == [
        r["note_id"] for r in truth_rows
    ]

    groups, all_labels, train_labels, data_audit = (
        loader.prepare_data(
            run["fold"],
            run["task"],
            run["variant"]
        )
    )

    assert train_labels == completed["training_labels"]
    assert all_labels == completed["all_labels"]

    expected_truth = {
        r["note_id"]: sorted(r["labels"])
        for r in groups["validation"]
    }

    assert set(note_ids) == set(expected_truth)

    for row in truth_rows:
        assert sorted(row["truth"]) == expected_truth[
            row["note_id"]
        ]

    assert probabilities.shape == (
        4000, len(train_labels)
    )

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    truth = [r["truth"] for r in truth_rows]

    recomputed = []

    for threshold in thresholds:

        predictions = [
            [
                label
                for label, score in zip(train_labels, row)
                if score >= threshold
            ]
            for row in probabilities
        ]

        score, _ = metrics.calculate_metrics(
            truth,
            predictions,
            all_labels
        )

        recomputed.append({
            "threshold": threshold,
            "micro_f1": score["micro_f1"]
        })

    for actual, recorded in zip(
        recomputed,
        best_epoch["threshold_candidates"]
    ):

        assert actual["threshold"] == recorded["threshold"]

        assert math.isclose(
            actual["micro_f1"],
            recorded["micro_f1"],
            abs_tol=1e-12
        )

    row = {
        "run_id": run_id,
        "epochs": completed["epochs_completed"],
        "training_steps": completed["training_steps"],
        "epoch_training_losses": [
            r["training_loss"] for r in history
        ],
        "epoch_validation_micro_f1": [
            r["validation_micro_f1"] for r in history
        ],
        "selected_epoch": selected["epoch"],
        "selected_threshold": selected["threshold"],
        "validation_micro_f1":
            selected["validation_micro_f1"],
        "runtime_seconds": completed["elapsed_seconds"],
        "peak_gpu_allocated_mib":
            completed["peak_gpu_allocated_mib"],
        "peak_gpu_reserved_mib":
            completed["peak_gpu_reserved_mib"],
        "validation_records_verified": 4000,
        "threshold_scores_verified": len(thresholds),
        "checkpoint_verified": True,
        "test_evaluated": False,
        "passed": True
    }

    results.append(row)

    print(json.dumps(row, indent=2), flush=True)

mean_seconds = sum(
    r["runtime_seconds"] for r in results
) / len(results)

report = {
    "milestone": "v2.14D.1",
    "configuration_sha256": sha256(CONFIG),
    "pilot_runs_verified": len(results),
    "training_epochs_completed": 12,
    "optimizer_steps_completed": 9000,
    "training_record_exposures": 144000,
    "validation_record_evaluations": 48000,
    "selected_validation_records_verified": 16000,
    "selected_threshold_scores_verified": 36,
    "mean_runtime_seconds": mean_seconds,
    "estimated_remaining_training_hours":
        mean_seconds * 56 / 3600,
    "test_evaluations_performed": 0,
    "results": results,
    "passed": True
}

(OUT / "pilot_validation_audit.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\nPILOT VALIDATION AUDIT: PASSED")
print("Pilot runs verified:", len(results))
print("Selected validation records verified: 16000")
print("Selected threshold scores verified: 36")
print("Test evaluations performed: 0")
print("Estimated remaining hours:",
      round(mean_seconds * 56 / 3600, 2))
