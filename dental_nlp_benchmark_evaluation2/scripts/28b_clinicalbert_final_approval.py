"""Freeze the approved ClinicalBERT R2 configuration."""

import hashlib
import json
import subprocess
from pathlib import Path
from datetime import datetime, timezone

CONFIG = Path(
    "configs/clinicalbert_r2_v214c.json"
)

PLAN = Path(
    "outputs/v214c/clinicalbert_experiment_plan.json"
)

AUDIT = Path(
    "outputs/v214d/pilot_validation_audit.json"
)

APPROVAL = Path(
    "configs/clinicalbert_final_approval.json"
)

ROOT = Path("outputs/v214d/runs")


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


manifests = [
    "manifests/family_disjoint_v23.sha256",
    "manifests/alias_aware_masking_v241.sha256",
    "manifests/clinicalbert_environment_v214b.sha256",
    "manifests/clinicalbert_pipeline_v214c_preliminary.sha256",
    "manifests/clinicalbert_training_v214c.sha256",
    "manifests/clinicalbert_pilot_v214d.sha256"
]

for manifest in manifests:
    subprocess.run(
        ["sha256sum", "-c", manifest],
        check=True
    )

audit = json.loads(AUDIT.read_text())
plan = json.loads(PLAN.read_text())

assert audit["passed"]
assert audit["pilot_runs_verified"] == 4
assert audit["selected_validation_records_verified"] == 16000
assert audit["selected_threshold_scores_verified"] == 36
assert audit["test_evaluations_performed"] == 0

assert audit["configuration_sha256"] == sha256(CONFIG)

assert len(plan) == 60

assert len({
    row["run_id"] for row in plan
}) == 60

assert sum(row["pilot"] for row in plan) == 4

completed = sorted(
    ROOT.glob("*/training_complete.json")
)

assert len(completed) == 4

expected_pilots = {
    row["run_id"]
    for row in plan
    if row["pilot"]
}

actual_pilots = set()

for path in completed:

    row = json.loads(path.read_text())

    assert row["passed"]
    assert row["run"]["pilot"]
    assert row["epochs_completed"] == 3
    assert row["test_evaluated"] is False

    assert row["configuration_sha256"] == sha256(CONFIG)

    actual_pilots.add(row["run"]["run_id"])

assert actual_pilots == expected_pilots

assert not list(
    ROOT.glob("*/test_complete.json")
)

assert not list(
    ROOT.glob("*/test_predictions_PRIVATE.jsonl.gz")
)

assert not APPROVAL.exists(), (
    "Approval already exists. Refusing overwrite."
)

approval = {
    "milestone": "v2.14D.2",
    "approved": True,
    "approved_at_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "configuration_sha256": sha256(CONFIG),
    "experiment_plan_sha256": sha256(PLAN),
    "training_script_sha256": sha256(
        "scripts/26_clinicalbert_train.py"
    ),
    "loader_sha256": sha256(
        "scripts/24_clinicalbert_data_loader.py"
    ),
    "metrics_sha256": sha256(
        "scripts/25_clinicalbert_metrics.py"
    ),
    "manager_sha256": sha256(
        "scripts/27_clinicalbert_run_manager.py"
    ),
    "pilot_audit_sha256": sha256(AUDIT),
    "verified_manifests": {
        path: sha256(path)
        for path in manifests
    },
    "pilot_runs_approved_for_reuse": 4,
    "remaining_training_runs": 56,
    "planned_total_training_runs": 60,
    "planned_test_evaluations": 240000,
    "configuration_changed_after_pilot": False,
    "test_evaluations_before_approval": 0,
    "selection_policy": "validation_only",
    "gpu_bitwise_determinism_guaranteed": False,
    "passed": True
}

APPROVAL.write_text(
    json.dumps(approval, indent=2) + "\n"
)

print(json.dumps(approval, indent=2))

print("\nFINAL CONFIGURATION APPROVED")
