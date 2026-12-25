"""Family-disjoint ClinicalBERT data preparation."""

import csv
import json
import hashlib
import re
from pathlib import Path
from collections import Counter

CONFIG_PATH = Path(
    "configs/clinicalbert_r2_v214c.json"
)

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load_config():
    return json.loads(CONFIG_PATH.read_text())

def read_jsonl(path):
    records = {}

    with open(path) as f:
        for line in f:
            row = json.loads(line)
            note_id = row["note_id"]

            assert note_id not in records
            records[note_id] = row

    return records

def prepare_data(fold, task, variant):

    config = load_config()

    assert task in ("diagnosis", "procedure")
    assert variant in ("original", "alias_aware")
    assert fold in range(1, 6)

    original_info = config["datasets"]["original"]
    variant_info = config["datasets"][variant]
    fold_info = config["folds"][str(fold)]

    for info in [original_info, variant_info, fold_info]:
        assert sha256(info["path"]) == info["sha256"]

    original = read_jsonl(original_info["path"])

    inputs = (
        original if variant == "original"
        else read_jsonl(variant_info["path"])
    )

    assert len(original) == 20000
    assert set(original) == set(inputs)

    codebook_path = config["codebooks"][task]

    assert (
        sha256(codebook_path)
        == config["codebook_sha256"][task]
    )

    code_column = (
        "diagnosis_code"
        if task == "diagnosis"
        else "procedure_code"
    )

    with open(codebook_path, newline="") as f:
        all_labels = sorted({
            row[code_column]
            for row in csv.DictReader(f)
        })

    assert len(all_labels) == (
        49 if task == "diagnosis" else 31
    )

    all_label_set = set(all_labels)

    groups = {
        "train": [],
        "validation": [],
        "test": []
    }

    families = {
        key: set() for key in groups
    }

    prompt_ids = {
        key: set() for key in groups
    }

    assigned = set()

    with open(fold_info["path"], newline="") as f:
        for row in csv.DictReader(f):

            note_id = row["note_id"]
            split = row["split"]

            assert note_id not in assigned
            assert split in groups
            assert note_id in original

            assigned.add(note_id)

            source = original[note_id]

            if task == "diagnosis":
                labels = sorted({
                    item["diagnosis_code"]
                    for item in source["diagnoses"]
                })
            else:
                labels = sorted({
                    item["procedure_code_base"]
                    for item in source["procedures"]
                })

            assert labels
            assert set(labels) <= all_label_set

            text = inputs[note_id]["input_note"]

            assert isinstance(text, str)
            assert text.strip()

            prompt_id = source["source_prompt_id"]

            assert re.search(
                r"_(0[1-9]|1[0-2])$", prompt_id
            )

            family = re.sub(
                r"_(0[1-9]|1[0-2])$", "", prompt_id
            )

            families[split].add(family)
            prompt_ids[split].add(prompt_id)

            groups[split].append({
                "note_id": note_id,
                "text": text,
                "labels": labels
            })

    assert assigned == set(original)

    for split, expected in config[
        "expected_records"
    ].items():
        assert len(groups[split]) == expected

    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]

    for left, right in pairs:
        assert not families[left] & families[right]
        assert not prompt_ids[left] & prompt_ids[right]

    assert len(families["train"]) == 6
    assert len(families["validation"]) == 2
    assert len(families["test"]) == 2

    train_labels = sorted({
        label
        for row in groups["train"]
        for label in row["labels"]
    })

    seen = set(train_labels)

    coverage = {}

    for split, records in groups.items():

        counts = Counter(
            label
            for row in records
            for label in row["labels"]
        )

        total = sum(counts.values())

        supported = sum(
            count for label, count in counts.items()
            if label in seen
        )

        coverage[split] = {
            "records": len(records),
            "unique_labels": len(counts),
            "label_assignments": total,
            "seen_label_assignments": supported,
            "seen_label_coverage": supported / total,
            "unseen_labels": sorted(set(counts) - seen),
            "records_with_unseen_labels": sum(
                bool(set(row["labels"]) - seen)
                for row in records
            )
        }

    audit = {
        "fold": fold,
        "task": task,
        "variant": variant,
        "full_codebook_labels": len(all_labels),
        "training_supported_labels": len(train_labels),
        "families": {
            key: sorted(value)
            for key, value in families.items()
        },
        "family_overlap": 0,
        "prompt_overlap": 0,
        "coverage": coverage,
        "model_input_field": "input_note",
        "passed": True
    }

    return groups, all_labels, train_labels, audit


if __name__ == "__main__":

    audits = []

    for fold in range(1, 6):
        for task in ["diagnosis", "procedure"]:
            for variant in ["original", "alias_aware"]:

                groups, all_labels, train_labels, audit = (
                    prepare_data(fold, task, variant)
                )

                audits.append(audit)

                print(
                    "PASS",
                    fold,
                    task,
                    variant,
                    "train_labels:", len(train_labels),
                    "test_seen_coverage:",
                    round(
                        audit["coverage"]["test"]
                        ["seen_label_coverage"], 6
                    ),
                    flush=True
                )

    assert len(audits) == 20

    report = {
        "milestone": "v2.14C.2",
        "configurations_checked": len(audits),
        "unique_records": 20000,
        "family_overlap": 0,
        "prompt_overlap": 0,
        "training_performed": False,
        "configurations": audits,
        "passed": True
    }

    Path(
        "outputs/v214c/data_loader_audit.json"
    ).write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("\nDATA LOADER AUDIT: PASSED")
