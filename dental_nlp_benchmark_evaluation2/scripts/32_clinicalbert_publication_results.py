"""Aggregate independently verified ClinicalBERT results."""

import csv
import json
import statistics as s
import hashlib
from pathlib import Path

SRC = Path("outputs/v214f")
OUT = Path("outputs/v214g")
OUT.mkdir(parents=True, exist_ok=True)

audit = json.loads(
    (SRC / "clinicalbert_independent_metric_audit.json")
    .read_text()
)

assert audit["passed"]
assert audit["runs_verified"] == 60
assert audit["metric_mismatches"] == 0

source = SRC / "clinicalbert_test_results_verified.csv"

with source.open() as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 240

metrics = [
    "micro_precision",
    "micro_recall",
    "micro_f1",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "exact_match"
]

scopes = [
    "all",
    "seen",
    "test_supported",
    "seen_test_supported"
]

summary = []
fold_results = []
masking_results = []

for task in ["diagnosis", "procedure"]:
    for variant in ["original", "alias_aware"]:
        for scope in scopes:

            selected = [
                r for r in rows
                if r["task"] == task
                and r["variant"] == variant
                and r["scope"] == scope
            ]

            assert len(selected) == 15
            assert len({
                (r["fold"], r["seed"])
                for r in selected
            }) == 15

            for metric in metrics:

                values = [
                    float(r[metric])
                    for r in selected
                ]

                fold_means = []
                fold_sds = []

                for fold in range(1, 6):

                    group = [
                        r for r in selected
                        if int(r["fold"]) == fold
                    ]

                    assert len(group) == 3
                    assert {
                        int(r["seed"]) for r in group
                    } == {42, 123, 2026}

                    v = [
                        float(r[metric])
                        for r in group
                    ]

                    fold_means.append(s.mean(v))
                    fold_sds.append(s.stdev(v))

                    fold_results.append({
                        "task": task,
                        "variant": variant,
                        "scope": scope,
                        "metric": metric,
                        "fold": fold,
                        "seed_count": 3,
                        "mean": s.mean(v),
                        "seed_sd": s.stdev(v),
                        "minimum": min(v),
                        "maximum": max(v)
                    })

                summary.append({
                    "task": task,
                    "variant": variant,
                    "scope": scope,
                    "metric": metric,
                    "runs": 15,
                    "folds": 5,
                    "seeds_per_fold": 3,
                    "mean": s.mean(values),
                    "run_sd": s.stdev(values),
                    "between_fold_sd": s.stdev(fold_means),
                    "mean_within_fold_seed_sd": s.mean(fold_sds),
                    "minimum": min(values),
                    "maximum": max(values),
                    "zero_runs": sum(v == 0 for v in values)
                })

for task in ["diagnosis", "procedure"]:

    for scope in scopes:

        for metric in metrics:

            selected = [
                r for r in rows
                if r["task"] == task
                and r["scope"] == scope
            ]

            original = {
                (r["fold"], r["seed"]): float(r[metric])
                for r in selected
                if r["variant"] == "original"
            }

            masked = {
                (r["fold"], r["seed"]): float(r[metric])
                for r in selected
                if r["variant"] == "alias_aware"
            }

            assert set(original) == set(masked)
            assert len(original) == 15

            differences = [
                masked[k] - original[k]
                for k in original
            ]

            original_mean = s.mean(original.values())
            masked_mean = s.mean(masked.values())

            masking_results.append({
                "task": task,
                "scope": scope,
                "metric": metric,
                "paired_runs": 15,
                "original_mean": original_mean,
                "masked_mean": masked_mean,
                "mean_paired_difference": s.mean(differences),
                "paired_difference_sd": s.stdev(differences),
                "relative_reduction_pct": (
                    100 * (original_mean - masked_mean)
                    / original_mean
                    if original_mean else None
                ),
                "masked_improved_runs": sum(
                    d > 0 for d in differences
                ),
                "masked_declined_runs": sum(
                    d < 0 for d in differences
                ),
                "unchanged_runs": sum(
                    d == 0 for d in differences
                )
            })

def write_csv(name, data):

    with (OUT / name).open("w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )

        writer.writeheader()
        writer.writerows(data)

assert len(summary) == 112
assert len(fold_results) == 560
assert len(masking_results) == 56

write_csv(
    "clinicalbert_publication_summary.csv",
    summary
)

write_csv(
    "clinicalbert_fold_seed_variability.csv",
    fold_results
)

write_csv(
    "clinicalbert_masking_comparison.csv",
    masking_results
)

report = {
    "milestone": "v2.14G",
    "source_sha256": hashlib.sha256(
        source.read_bytes()
    ).hexdigest(),
    "verified_input_rows": len(rows),
    "summary_rows": len(summary),
    "fold_variability_rows": len(fold_results),
    "masking_comparison_rows": len(masking_results),
    "primary_scope": "all",
    "statistical_significance_claimed": False,
    "additional_training": False,
    "additional_inference": False,
    "passed": True
}

(OUT / "publication_aggregation_audit.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print(json.dumps(report, indent=2))

print("\nPRIMARY PUBLICATION RESULTS")

for r in summary:

    if r["scope"] == "all" and r["metric"] == "micro_f1":

        print(
            r["task"],
            r["variant"],
            "mean=", round(r["mean"], 6),
            "run_sd=", round(r["run_sd"], 6),
            "between_fold_sd=",
            round(r["between_fold_sd"], 6),
            "mean_seed_sd=",
            round(r["mean_within_fold_seed_sd"], 6),
            "zero_runs=", r["zero_runs"]
        )

print("\nPUBLICATION AGGREGATION: PASSED")
