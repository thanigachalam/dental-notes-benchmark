import csv
import json
import math
import os
import hashlib
import statistics

from pathlib import Path
from collections import Counter, defaultdict

SRC = Path("outputs/v281")
OUT = Path("outputs/v282")

DATASET = Path(os.environ["DATASET"])

EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()

def verify_manifest(path):
    for line in Path(path).read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        assert sha(filename.lstrip("*")) == expected

def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))

def close(a, b):
    return math.isclose(
        float(a), float(b),
        rel_tol=1e-10,
        abs_tol=1e-12
    )

def parse_bool(value):
    assert value.lower() in {"true", "false"}
    return value.lower() == "true"

for manifest in [
    "manifests/family_disjoint_v23.sha256",
    "manifests/alias_aware_masking_v241.sha256",
    "manifests/alias_aware_benchmarks_preliminary.sha256"
]:
    verify_manifest(manifest)

assert sha(DATASET) == EXPECTED_SHA

print("Input checksums: PASSED")

labels = {}

with DATASET.open() as f:
    for line in f:
        r = json.loads(line)
        assert r["note_id"] not in labels
        labels[r["note_id"]] = r["visit_type"]

assert len(labels) == 20000

classes = set(labels.values())
assert len(classes) == 9

folds = {}
all_test_ids = set()

for fold in range(1, 6):
    manifest = read_csv(
        f"outputs/v23/fold_{fold:02d}_manifest.csv"
    )

    train_ids = [
        r["note_id"] for r in manifest
        if r["split"] == "train"
    ]

    test_ids = [
        r["note_id"] for r in manifest
        if r["split"] == "test"
    ]

    assert len(train_ids) == len(set(train_ids)) == 12000
    assert len(test_ids) == len(set(test_ids)) == 4000
    assert not set(train_ids) & set(test_ids)
    assert not all_test_ids & set(test_ids)

    all_test_ids.update(test_ids)

    folds[fold] = {
        "train": Counter(labels[k] for k in train_ids),
        "test": Counter(labels[k] for k in test_ids)
    }

assert all_test_ids == set(labels)

print("Frozen test membership: PASSED")

results = read_csv(SRC / "visit_type_results.csv")
details = read_csv(SRC / "visit_type_per_class.csv")

assert len(results) == 15
assert len(details) == 135

def key(r):
    return (
        int(r["fold"]),
        r["variant"],
        r["method"]
    )

groups = defaultdict(list)

for r in details:
    groups[key(r)].append(r)

expected_keys = {
    (fold, "alias_aware", method)
    for fold in range(1, 6)
    for method in ["majority", "logistic", "svm"]
}

assert set(groups) == expected_keys
assert {key(r) for r in results} == expected_keys

verified = []

for r in results:
    k = key(r)
    fold, variant, method = k

    train = folds[fold]["train"]
    test = folds[fold]["test"]

    rows = groups[k]

    assert len(rows) == 9
    assert {x["label"] for x in rows} == classes

    total_support = 0
    total_predicted = 0
    total_tp = 0
    seen_records = 0
    seen_tp = 0

    all_f1 = []
    supported_f1 = []

    for x in rows:
        label = x["label"]

        support = int(x["support"])
        predicted = int(x["predicted"])
        tp = int(x["tp"])

        train_supported = label in train

        assert support == test[label]
        assert parse_bool(
            x["train_supported"]
        ) == train_supported

        assert 0 <= tp <= min(support, predicted)

        if not train_supported:
            assert predicted == 0

        if support:
            assert close(x["recall"], tp / support)
        else:
            assert x["recall"] == ""

        f1 = (
            2 * tp / (support + predicted)
            if support + predicted else 0.0
        )

        all_f1.append(f1)

        if support:
            supported_f1.append(f1)

        if train_supported:
            seen_records += support
            seen_tp += tp

        total_support += support
        total_predicted += predicted
        total_tp += tp

    assert total_support == total_predicted == 4000

    if method == "majority":
        majority = sorted(
            train.items(),
            key=lambda kv: (-kv[1], kv[0])
        )[0][0]

        for x in rows:
            expected = (
                4000 if x["label"] == majority else 0
            )
            assert int(x["predicted"]) == expected

    accuracy = total_tp / total_support

    metrics = {
        "accuracy": accuracy,
        "micro_f1": (
            2 * total_tp /
            (total_support + total_predicted)
        ),
        "macro_f1": statistics.mean(all_f1),
        "test_supported_macro_f1":
            statistics.mean(supported_f1),
        "seen_records": seen_records,
        "test_records": total_support,
        "coverage": seen_records / total_support,
        "seen_accuracy": (
            seen_tp / seen_records
            if seen_records else None
        )
    }

    assert accuracy <= metrics["coverage"] + 1e-12

    for name, value in metrics.items():
        if value is None:
            assert r[name] == ""
        else:
            assert close(r[name], value), (k, name)

    verified.append({
        "fold": fold,
        "variant": variant,
        "method": method,
        **metrics
    })

print("Per-class metric reconciliation: PASSED")

summary = json.loads(
    (SRC / "visit_type_summary.json").read_text()
)

assert summary["configurations"] == 15
assert summary["dataset_sha256"] == EXPECTED_SHA
assert summary["masked_sha256"] == (
    "66aed20271c9a8f87d24f71a4e7d3a603"
    "23334e94ecfbe81bc7f4b58c97f8575"
)

assert len(summary["summary"]) == 3
assert {
    (s["variant"], s["method"])
    for s in summary["summary"]
} == {
    ("alias_aware", m)
    for m in ["majority", "logistic", "svm"]
}

summary_checks = 0

for s in summary["summary"]:
    group = [
        r for r in verified
        if r["variant"] == s["variant"]
        and r["method"] == s["method"]
    ]

    assert len(group) == 5

    for metric in [
        "accuracy",
        "micro_f1",
        "macro_f1",
        "test_supported_macro_f1",
        "coverage",
        "seen_accuracy"
    ]:
        values = [
            r[metric] for r in group
            if r[metric] is not None
        ]

        expected = {
            "mean": (
                statistics.mean(values)
                if values else None
            ),
            "sd": (
                statistics.stdev(values)
                if len(values) > 1 else None
            ),
            "eligible_folds": len(values)
        }

        for field, value in expected.items():
            actual = s[metric][field]

            if value is None:
                assert actual is None
            else:
                assert close(actual, value)

            summary_checks += 1

OUT.mkdir(parents=True, exist_ok=True)

with (
    OUT / "visit_type_results_verified.csv"
).open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(verified[0])
    )
    writer.writeheader()
    writer.writerows(verified)

audit = {
    "milestone": "v2.8.2",
    "passed": True,
    "configurations_verified": len(verified),
    "per_class_rows_verified": len(details),
    "unique_test_records": len(all_test_ids),
    "record_evaluations_reconciled": sum(
        r["test_records"] for r in verified
    ),
    "summary_values_verified": summary_checks,
    "dataset_sha256": sha(DATASET),
    "class_support_independently_verified": True,
    "training_class_coverage_verified": True,
    "majority_predictions_verified": True,
    "prediction_archive_available": False,
    "models_retrained": False,
    "clinical_correctness_assessed": False,
    "scope": (
        "Independent metric reconstruction from "
        "archived per-class counts and frozen "
        "dataset labels. Individual model predictions "
        "were not independently reproduced."
    )
}

(OUT / "visit_metric_integrity.json").write_text(
    json.dumps(audit, indent=2) + "\n"
)

print(json.dumps(audit, indent=2))
print("Visit-type metric reconciliation: PASSED")
