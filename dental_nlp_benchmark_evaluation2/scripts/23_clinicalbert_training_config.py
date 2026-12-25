"""Prepare the R2 ClinicalBERT experiment configuration."""

import json
import hashlib
import itertools
from pathlib import Path

OUT = Path("outputs/v214c")
OUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

preflight = json.loads(
    Path(
        "outputs/v214b/clinicalbert_model_preflight.json"
    ).read_text()
)

token_audit = json.loads(
    Path(
        "outputs/v214b/clinicalbert_tokenization_audit.json"
    ).read_text()
)

assert preflight["passed"]
assert token_audit["passed"]

for variant in ["original", "alias_aware"]:
    assert (
        token_audit["variants"][variant]
        ["truncation"]["256"]["records_truncated"]
        == 0
    )

config = {
    "version": "v2.14C.1",
    "status": "pilot_candidate",
    "model": {
        "name": "emilyalsentzer/Bio_ClinicalBERT",
        "directory": "models/Bio_ClinicalBERT_R2",
        "configuration_revision":
            preflight["configuration_revision"],
        "weights_revision":
            preflight["weights_revision"],
        "files": preflight["model_files"],
        "offline_only": True
    },
    "datasets": {
        "original": {
            "path": (
                "../data/Archive/"
                "dentalnote_bench_20000_icd10_internalproc_"
                "v21_llm_summary_repaired.jsonl"
            ),
            "sha256":
                token_audit["variants"]["original"]
                ["dataset_sha256"]
        },
        "alias_aware": {
            "path":
                "outputs/v241/masked_inputs_alias_aware.jsonl",
            "sha256":
                token_audit["variants"]["alias_aware"]
                ["dataset_sha256"]
        }
    },
    "codebooks": {
        "diagnosis":
            "../codebooks/icd10_cm_diagnosis_mappings_v21.csv",
        "procedure":
            "../codebooks/internal_procedure_code_definitions_v21.csv"
    },
    "training": {
        "max_length": 256,
        "dynamic_padding": True,
        "train_batch_size": 16,
        "eval_batch_size": 32,
        "gradient_accumulation_steps": 1,
        "epochs": 3,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "warmup_ratio": 0.10,
        "max_grad_norm": 1.0,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "precision": "bf16",
        "num_workers": 0,
        "seeds": [42, 123, 2026]
    },
    "evaluation": {
        "selection_metric": "validation_micro_f1",
        "threshold_candidates": [
            0.1, 0.2, 0.3, 0.4, 0.5,
            0.6, 0.7, 0.8, 0.9
        ],
        "threshold_tie_break":
            "closest_to_0.5_then_lower",
        "epoch_tie_break": "earliest_epoch",
        "model_label_vocabulary": "training_supported",
        "evaluation_scopes": [
            "all",
            "seen",
            "test_supported",
            "seen_test_supported"
        ],
        "test_tuning_allowed": False,
        "zero_division": 0,
        "prediction_archive_required": True
    },
    "expected_records": {
        "train": 12000,
        "validation": 4000,
        "test": 4000
    },
    "folds": {}
}

for variant, info in config["datasets"].items():
    assert sha256(info["path"]) == info["sha256"]

for task, path in config["codebooks"].items():
    assert Path(path).is_file()

config["codebook_sha256"] = {
    task: sha256(path)
    for task, path in config["codebooks"].items()
}

for fold in range(1, 6):
    path = Path(
        f"outputs/v23/fold_{fold:02d}_manifest.csv"
    )
    assert path.is_file()

    config["folds"][str(fold)] = {
        "path": str(path),
        "sha256": sha256(path)
    }

runs = []

for fold, task, variant, seed in itertools.product(
    range(1, 6),
    ["diagnosis", "procedure"],
    ["original", "alias_aware"],
    [42, 123, 2026]
):
    run_id = (
        f"fold{fold:02d}_{task}_{variant}_seed{seed}"
    )

    runs.append({
        "run_id": run_id,
        "fold": fold,
        "task": task,
        "variant": variant,
        "seed": seed,
        "pilot": fold == 1 and seed == 42,
        "expected_test_records": 4000
    })

assert len(runs) == 60
assert len({r["run_id"] for r in runs}) == 60
assert sum(r["pilot"] for r in runs) == 4

config_path = Path(
    "configs/clinicalbert_r2_v214c.json"
)

config_path.write_text(
    json.dumps(config, indent=2) + "\n"
)

(OUT / "clinicalbert_experiment_plan.json").write_text(
    json.dumps(runs, indent=2) + "\n"
)

audit = {
    "milestone": "v2.14C.1",
    "configuration_sha256": sha256(config_path),
    "planned_runs": len(runs),
    "pilot_runs": sum(r["pilot"] for r in runs),
    "folds": 5,
    "tasks": 2,
    "variants": 2,
    "seeds": 3,
    "planned_test_evaluations": 60 * 4000,
    "max_length": 256,
    "truncation_at_max_length": 0,
    "training_performed": False,
    "configuration_status": "pilot_candidate",
    "passed": True
}

(OUT / "training_configuration_audit.json").write_text(
    json.dumps(audit, indent=2) + "\n"
)

print(json.dumps(audit, indent=2))
