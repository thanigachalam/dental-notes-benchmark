"""R2 ClinicalBERT training and held-out evaluation."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import csv
import gzip
import hashlib
import importlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)

loader = importlib.import_module(
    "24_clinicalbert_data_loader"
)

metrics = importlib.import_module(
    "25_clinicalbert_metrics"
)

CONFIG = Path("configs/clinicalbert_r2_v214c.json")
PLAN = Path("outputs/v214c/clinicalbert_experiment_plan.json")


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(
        True, warn_only=True
    )


def make_loader(
    records,
    tokenizer,
    labels,
    batch_size,
    shuffle,
    seed,
    max_length
):

    label_index = {
        label: i for i, label in enumerate(labels)
    }

    def collate(rows):

        encoded = tokenizer(
            [r["text"] for r in rows],
            padding=True,
            truncation=False,
            return_tensors="pt"
        )

        assert encoded["input_ids"].shape[1] <= max_length

        targets = torch.zeros(
            (len(rows), len(labels)),
            dtype=torch.float32
        )

        for i, row in enumerate(rows):
            for label in row["labels"]:
                if label in label_index:
                    targets[i, label_index[label]] = 1.0

        return {
            "inputs": encoded,
            "targets": targets,
            "truth": [r["labels"] for r in rows],
            "note_ids": [r["note_id"] for r in rows]
        }

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        records,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=generator,
        num_workers=0
    )


def predict(model, batches):

    model.eval()

    probabilities = []
    truth = []
    note_ids = []

    with torch.inference_mode():

        for batch in batches:

            inputs = {
                k: v.to("cuda")
                for k, v in batch["inputs"].items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):
                logits = model(**inputs).logits

            probs = torch.sigmoid(
                logits.float()
            ).cpu().numpy()

            assert np.isfinite(probs).all()

            probabilities.append(probs)
            truth.extend(batch["truth"])
            note_ids.extend(batch["note_ids"])

    return (
        np.concatenate(probabilities, axis=0),
        truth,
        note_ids
    )


def decode(probabilities, labels, threshold):

    return [
        [
            label
            for label, score in zip(labels, row)
            if score >= threshold
        ]
        for row in probabilities
    ]


def validation_selection(
    probabilities,
    truth,
    train_labels,
    thresholds
):

    candidates = []

    for threshold in thresholds:

        predictions = decode(
            probabilities,
            train_labels,
            threshold
        )

        # Validation micro-F1 includes unseen
        # validation labels as false negatives.
        vocabulary = sorted(
            set(train_labels) |
            {x for row in truth for x in row}
        )

        result, _ = metrics.calculate_metrics(
            truth,
            predictions,
            vocabulary
        )

        candidates.append({
            "threshold": threshold,
            "micro_f1": result["micro_f1"]
        })

    best = min(
        candidates,
        key=lambda x: (
            -x["micro_f1"],
            abs(x["threshold"] - 0.5),
            x["threshold"]
        )
    )

    return best, candidates


def train(
    run,
    config,
    groups,
    all_labels,
    train_labels,
    data_audit,
    out
):

    started = time.time()
    settings = config["training"]

    assert settings["gradient_accumulation_steps"] == 1
    assert settings["precision"] == "bf16"

    seed_everything(run["seed"])

    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["directory"],
        local_files_only=True
    )

    model, loading_info = (
        AutoModelForSequenceClassification.from_pretrained(
            config["model"]["directory"],
            local_files_only=True,
            use_safetensors=True,
            num_labels=len(train_labels),
            problem_type="multi_label_classification",
            id2label={
                i: label
                for i, label in enumerate(train_labels)
            },
            label2id={
                label: i
                for i, label in enumerate(train_labels)
            },
            output_loading_info=True
        )
    )

    assert not loading_info.get("mismatched_keys")
    assert not loading_info.get("error_msgs")

    assert set(
        loading_info.get("missing_keys", [])
    ) <= {"classifier.weight", "classifier.bias"}

    assert all(
        key.startswith("cls.")
        for key in loading_info.get(
            "unexpected_keys", []
        )
    )

    model = model.to("cuda")

    train_batches = make_loader(
        groups["train"],
        tokenizer,
        train_labels,
        settings["train_batch_size"],
        True,
        run["seed"],
        settings["max_length"]
    )

    val_batches = make_loader(
        groups["validation"],
        tokenizer,
        train_labels,
        settings["eval_batch_size"],
        False,
        run["seed"],
        settings["max_length"]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"]
    )

    total_steps = (
        len(train_batches) * settings["epochs"]
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(
            total_steps * settings["warmup_ratio"]
        ),
        num_training_steps=total_steps
    )

    loss_function = torch.nn.BCEWithLogitsLoss()

    best_score = -1.0
    selected = None
    history = []

    checkpoint = out / "best_model"
    checkpoint.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, settings["epochs"] + 1):

        epoch_start = time.time()
        model.train()

        loss_sum = 0.0
        record_count = 0

        for step, batch in enumerate(
            train_batches, start=1
        ):

            optimizer.zero_grad(set_to_none=True)

            inputs = {
                k: v.to("cuda")
                for k, v in batch["inputs"].items()
            }

            targets = batch["targets"].to("cuda")

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16
            ):
                logits = model(**inputs).logits

                loss = loss_function(
                    logits.float(), targets
                )

            assert torch.isfinite(loss).item()

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                settings["max_grad_norm"],
                error_if_nonfinite=True
            )

            optimizer.step()
            scheduler.step()

            batch_count = targets.shape[0]

            loss_sum += loss.item() * batch_count
            record_count += batch_count

            if step % 100 == 0:

                print(
                    run["run_id"],
                    "epoch", epoch,
                    "step", step,
                    "/", len(train_batches),
                    "loss", round(loss.item(), 6),
                    "grad_norm",
                    round(float(grad_norm), 6),
                    flush=True
                )

        assert record_count == 12000

        probs, truth, ids = predict(
            model, val_batches
        )

        assert len(ids) == 4000

        best, candidates = validation_selection(
            probs,
            truth,
            train_labels,
            config["evaluation"][
                "threshold_candidates"
            ]
        )

        epoch_result = {
            "epoch": epoch,
            "training_loss": loss_sum / record_count,
            "validation_micro_f1": best["micro_f1"],
            "threshold": best["threshold"],
            "threshold_candidates": candidates,
            "elapsed_seconds": round(
                time.time() - epoch_start, 3
            )
        }

        history.append(epoch_result)

        # Strict improvement preserves the earliest
        # epoch when validation scores are tied.
        if best["micro_f1"] > best_score:

            best_score = best["micro_f1"]

            selected = {
                "epoch": epoch,
                "threshold": best["threshold"],
                "validation_micro_f1": best_score
            }

            model.save_pretrained(
                checkpoint,
                safe_serialization=True
            )

            tokenizer.save_pretrained(checkpoint)

            np.savez_compressed(
                out / "selected_validation_probabilities.npz",
                probabilities=probs,
                note_ids=np.asarray(ids)
            )

            write_json(
                out / "selected_validation_truth.json",
                [
                    {
                        "note_id": note_id,
                        "truth": labels
                    }
                    for note_id, labels in zip(ids, truth)
                ]
            )

        write_json(
            out / "training_history.json",
            history
        )

        print(
            json.dumps(epoch_result),
            flush=True
        )

    assert selected is not None

    checkpoint_hashes = {
        str(path.relative_to(checkpoint)): sha256(path)
        for path in sorted(checkpoint.rglob("*"))
        if path.is_file()
    }

    result = {
        "run": run,
        "configuration_sha256": sha256(CONFIG),
        "training_labels": train_labels,
        "all_labels": all_labels,
        "data_audit": data_audit,
        "selected": selected,
        "epochs_completed": len(history),
        "training_steps": total_steps,
        "checkpoint_hashes": checkpoint_hashes,
        "validation_probability_sha256": sha256(
            out / "selected_validation_probabilities.npz"
        ),
        "validation_truth_sha256": sha256(
            out / "selected_validation_truth.json"
        ),
        "training_history_sha256": sha256(
            out / "training_history.json"
        ),
        "peak_gpu_allocated_mib": round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2
        ),
        "peak_gpu_reserved_mib": round(
            torch.cuda.max_memory_reserved() / 1024**2,
            2
        ),
        "elapsed_seconds": round(
            time.time() - started, 3
        ),
        "test_evaluated": False,
        "passed": True
    }

    write_json(
        out / "training_complete.json",
        result
    )

    print(json.dumps(result, indent=2), flush=True)


def test(
    run,
    config,
    groups,
    all_labels,
    train_labels,
    out
):

    approval_path = Path(
        "configs/clinicalbert_final_approval.json"
    )

    approval = json.loads(
        approval_path.read_text()
    )

    assert approval["approved"] is True
    assert approval["configuration_sha256"] == sha256(CONFIG)
    assert approval["training_script_sha256"] == sha256(__file__)
    assert approval["loader_sha256"] == sha256(
        loader.__file__
    )
    assert approval["metrics_sha256"] == sha256(
        metrics.__file__
    )

    completed = json.loads(
        (out / "training_complete.json").read_text()
    )

    assert completed["passed"]
    assert completed["run"] == run
    assert completed["configuration_sha256"] == sha256(CONFIG)
    assert completed["training_labels"] == train_labels
    assert completed["all_labels"] == all_labels

    checkpoint = out / "best_model"

    for name, digest in completed[
        "checkpoint_hashes"
    ].items():
        assert sha256(checkpoint / name) == digest

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        local_files_only=True,
        use_safetensors=True
    ).to("cuda")

    settings = config["training"]

    batches = make_loader(
        groups["test"],
        tokenizer,
        train_labels,
        settings["eval_batch_size"],
        False,
        run["seed"],
        settings["max_length"]
    )

    probs, truth, ids = predict(model, batches)

    threshold = completed["selected"]["threshold"]

    predictions = decode(
        probs, train_labels, threshold
    )

    assert len(ids) == 4000
    assert len(set(ids)) == 4000

    results, per_label = metrics.evaluate_scopes(
        truth,
        predictions,
        all_labels,
        train_labels
    )

    archive = out / "test_predictions_PRIVATE.jsonl.gz"

    with gzip.open(
        archive, "wt", encoding="utf-8"
    ) as f:

        for note_id, gold, pred, scores in zip(
            ids, truth, predictions, probs
        ):

            row = {
                "note_id": note_id,
                "truth": gold,
                "prediction": pred,
                "probabilities": scores.tolist()
            }

            f.write(json.dumps(row) + "\n")

    write_json(
        out / "test_per_label_metrics.json",
        per_label
    )

    result = {
        "run": run,
        "configuration_sha256": sha256(CONFIG),
        "training_evidence_sha256": sha256(
            out / "training_complete.json"
        ),
        "selected": completed["selected"],
        "training_labels": train_labels,
        "all_labels": all_labels,
        "test_records": len(ids),
        "prediction_archive_sha256": sha256(archive),
        "metrics": results,
        "passed": True
    }

    write_json(
        out / "test_complete.json",
        result
    )

    print(json.dumps(result, indent=2), flush=True)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-id", required=True)

    parser.add_argument(
        "--mode",
        choices=["train", "test"],
        required=True
    )

    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    plan = json.loads(PLAN.read_text())

    matches = [
        row for row in plan
        if row["run_id"] == args.run_id
    ]

    assert len(matches) == 1
    run = matches[0]

    assert torch.cuda.is_available()
    assert torch.cuda.is_bf16_supported()

    for name, info in config["model"]["files"].items():
        path = Path(config["model"]["directory"]) / name
        assert sha256(path) == info["sha256"]

    out = Path("outputs/v214d/runs") / run["run_id"]
    out.mkdir(parents=True, exist_ok=True)

    groups, all_labels, train_labels, data_audit = (
        loader.prepare_data(
            run["fold"],
            run["task"],
            run["variant"]
        )
    )

    if args.mode == "train":

        if (out / "training_complete.json").exists():
            raise SystemExit(
                "Completed training exists. Refusing overwrite."
            )

        train(
            run, config, groups,
            all_labels, train_labels,
            data_audit, out
        )

    else:

        if (out / "test_complete.json").exists():
            raise SystemExit(
                "Completed test exists. Refusing overwrite."
            )

        test(
            run, config, groups,
            all_labels, train_labels, out
        )


if __name__ == "__main__":
    main()
