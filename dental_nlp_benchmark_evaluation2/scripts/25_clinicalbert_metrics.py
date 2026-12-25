"""Explicit multilabel metrics for R2 ClinicalBERT."""

def safe_div(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def calculate_metrics(truth, predictions, vocabulary):

    assert len(truth) == len(predictions)
    assert len(truth) > 0

    labels = sorted(set(vocabulary))
    scope = set(labels)

    truth = [set(row) & scope for row in truth]
    predictions = [
        set(row) & scope for row in predictions
    ]

    per_label = []

    for label in labels:

        tp = sum(
            label in t and label in p
            for t, p in zip(truth, predictions)
        )

        fp = sum(
            label not in t and label in p
            for t, p in zip(truth, predictions)
        )

        fn = sum(
            label in t and label not in p
            for t, p in zip(truth, predictions)
        )

        per_label.append({
            "label": label,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
            "precision": safe_div(tp, tp + fp),
            "recall": safe_div(tp, tp + fn),
            "f1": safe_div(
                2 * tp, 2 * tp + fp + fn
            )
        })

    tp = sum(row["tp"] for row in per_label)
    fp = sum(row["fp"] for row in per_label)
    fn = sum(row["fn"] for row in per_label)

    metrics = {
        "records": len(truth),
        "label_count": len(labels),
        "scope_defined": bool(labels),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": safe_div(tp, tp + fp),
        "micro_recall": safe_div(tp, tp + fn),
        "micro_f1": safe_div(
            2 * tp, 2 * tp + fp + fn
        ),
        "macro_precision": safe_div(
            sum(row["precision"] for row in per_label),
            len(labels)
        ),
        "macro_recall": safe_div(
            sum(row["recall"] for row in per_label),
            len(labels)
        ),
        "macro_f1": safe_div(
            sum(row["f1"] for row in per_label),
            len(labels)
        ),
        "exact_match": (
            sum(t == p for t, p in zip(
                truth, predictions
            )) / len(truth)
            if labels else None
        ),
        "truth_assignments": tp + fn,
        "predicted_assignments": tp + fp
    }

    return metrics, per_label


def evaluate_scopes(
    truth,
    predictions,
    all_labels,
    train_labels
):

    all_set = set(all_labels)
    seen = set(train_labels)

    test_supported = {
        label for row in truth for label in row
    }

    predicted_labels = {
        label for row in predictions for label in row
    }

    assert seen <= all_set
    assert test_supported <= all_set
    assert predicted_labels <= seen

    scopes = {
        "all": all_set,
        "seen": seen,
        "test_supported": test_supported,
        "seen_test_supported": seen & test_supported
    }

    results = {}
    per_label = {}

    for name, labels in scopes.items():

        results[name], per_label[name] = (
            calculate_metrics(
                truth, predictions, labels
            )
        )

    return results, per_label


if __name__ == "__main__":

    truth = [
        ["A"],
        ["A", "B"],
        ["C"]
    ]

    predictions = [
        ["A"],
        ["A"],
        ["B"]
    ]

    results, details = evaluate_scopes(
        truth,
        predictions,
        ["A", "B", "C", "D"],
        ["A", "B"]
    )

    all_metrics = results["all"]

    assert all_metrics["tp"] == 2
    assert all_metrics["fp"] == 1
    assert all_metrics["fn"] == 2

    assert abs(
        all_metrics["micro_f1"] - 4/7
    ) < 1e-12

    assert abs(
        all_metrics["macro_f1"] - 0.25
    ) < 1e-12

    assert abs(
        all_metrics["exact_match"] - 1/3
    ) < 1e-12

    # Single-label vocabulary regression test.
    result, _ = calculate_metrics(
        [["A"], [], ["A"]],
        [["A"], ["A"], []],
        ["A"]
    )

    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["micro_f1"] == 0.5

    # Unseen label must remain a false negative
    # in the full-codebook evaluation.
    result, _ = calculate_metrics(
        [["UNSEEN"]],
        [[]],
        ["SEEN", "UNSEEN"]
    )

    assert result["fn"] == 1
    assert result["micro_f1"] == 0.0

    # Empty evaluation scope.
    result, _ = calculate_metrics(
        [["A"]], [[]], []
    )

    assert not result["scope_defined"]
    assert result["exact_match"] is None

    print("METRIC UNIT TESTS: PASSED")
