import os
import re
import csv
import json
import gzip
import argparse
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from rouge_score import rouge_scorer


DATASET_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef0"
    "3604ca9a78b76672a109f0927913f35"
)

REFERENCES = [
    "summary_SOAP",
    "llm_summary_note"
]

BASELINES = [
    "source_copy",
    "lead_1",
    "lead_3",
    "tfidf_top_3"
]

METRICS = ["rouge1", "rouge2", "rougeL"]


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
        filename = filename.lstrip("*")
        assert sha(filename) == expected, filename
        print("Verified:", filename)


def read_jsonl(path):
    rows = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            assert r["note_id"] not in rows
            rows[r["note_id"]] = r
    return rows


def sentences(text):
    return [
        s.strip()
        for s in re.split(
            r"(?<=[.!?])\s+|\n+", text
        )
        if s.strip()
    ]


def candidates(text, vectorizer):
    parts = sentences(text)

    if not parts:
        raise ValueError("Empty input note")

    matrix = vectorizer.transform(parts)

    scores = np.asarray(
        matrix.sum(axis=1)
    ).ravel()

    selected = sorted(
        range(len(parts)),
        key=lambda i: (-scores[i], i)
    )[:3]

    selected = sorted(selected)

    return {
        "source_copy": text,
        "lead_1": parts[0],
        "lead_3": " ".join(parts[:3]),
        "tfidf_top_3": " ".join(
            parts[i] for i in selected
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot", action="store_true"
    )
    args = parser.parse_args()

    out = Path(
        "outputs/v2101_pilot"
        if args.pilot else "outputs/v2101"
    )
    out.mkdir(parents=True, exist_ok=True)

    for manifest in [
        "manifests/family_disjoint_v23.sha256",
        "manifests/alias_aware_masking_v241.sha256",
        "manifests/summary_provenance_v210a.sha256",
        "manifests/summary_generation_v210a1.sha256"
    ]:
        verify_manifest(manifest)

    dataset = os.environ["DATASET"]
    assert sha(dataset) == DATASET_SHA

    rows = read_jsonl(dataset)

    masked = read_jsonl(
        "outputs/v241/masked_inputs_alias_aware.jsonl"
    )

    assert len(rows) == 20000
    assert set(rows) == set(masked)

    for r in rows.values():
        for field in REFERENCES:
            assert isinstance(r[field], str)
            assert r[field].strip()

    scorer = rouge_scorer.RougeScorer(
        METRICS, use_stemmer=False
    )

    aggregates = defaultdict(
        lambda: defaultdict(float)
    )

    family_aggregates = defaultdict(
        lambda: defaultdict(float)
    )

    evaluations = 0
    folds = [1] if args.pilot else range(1, 6)
    tested = set()

    prediction_path = (
        out / "summary_predictions_PRIVATE.jsonl.gz"
    )

    with gzip.open(
        prediction_path, "wt", encoding="utf-8"
    ) as archive:

        for fold in folds:

            manifest = Path(
                f"outputs/v23/"
                f"fold_{fold:02d}_manifest.csv"
            )

            with manifest.open(newline="") as f:
                split_rows = list(csv.DictReader(f))

            train_ids = [
                r["note_id"] for r in split_rows
                if r["split"] == "train"
            ]

            test_ids = [
                r["note_id"] for r in split_rows
                if r["split"] == "test"
            ]

            assert len(train_ids) == 12000
            assert len(test_ids) == 4000
            assert len(set(train_ids)) == 12000
            assert len(set(test_ids)) == 4000
            assert not set(train_ids) & set(test_ids)
            assert not tested & set(test_ids)

            tested.update(test_ids)

            if args.pilot:
                test_ids = sorted(test_ids)[:100]

            for variant in ["alias_aware"]:

                source = (
                    rows if variant == "original"
                    else masked
                )

                vectorizer = TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True
                )

                vectorizer.fit([
                    source[i]["input_note"]
                    for i in train_ids
                ])

                for note_id in test_ids:

                    r = rows[note_id]

                    family = r[
                        "source_prompt_id"
                    ].rsplit("_", 1)[0]

                    text = source[note_id]["input_note"]

                    predictions = candidates(
                        text, vectorizer
                    )

                    for reference in REFERENCES:

                        target = r[reference]

                        for baseline in BASELINES:

                            candidate = predictions[
                                baseline
                            ]

                            scores = scorer.score(
                                target, candidate
                            )

                            result = {
                                "fold": fold,
                                "variant": variant,
                                "reference": reference,
                                "baseline": baseline,
                                "note_id": note_id,
                                "family": family,
                                "candidate": candidate
                            }

                            for metric in METRICS:
                                for stat in [
                                    "precision",
                                    "recall",
                                    "fmeasure"
                                ]:
                                    result[
                                        f"{metric}_{stat}"
                                    ] = getattr(
                                        scores[metric],
                                        stat
                                    )

                            result["candidate_words"] = len(
                                candidate.split()
                            )

                            result["reference_words"] = len(
                                target.split()
                            )

                            result["source_words"] = len(
                                text.split()
                            )

                            result["length_ratio"] = (
                                result["candidate_words"]
                                / result["source_words"]
                            )

                            key = (
                                fold, variant,
                                reference, baseline
                            )

                            for bucket in [
                                aggregates[key],
                                family_aggregates[
                                    key + (family,)
                                ]
                            ]:
                                bucket["records"] += 1

                                for k, v in result.items():
                                    if k.startswith("rouge") or k in [
                                        "candidate_words",
                                        "reference_words",
                                        "source_words",
                                        "length_ratio"
                                    ]:
                                        bucket[k] += v

                            archive.write(
                                json.dumps(result) + "\n"
                            )

                            evaluations += 1

                print(
                    "Completed fold", fold,
                    "variant", variant,
                    "evaluations", evaluations,
                    flush=True
                )

    def write_results(path, groups, columns):
        results = []

        for key, values in sorted(groups.items()):
            result = dict(zip(columns, key))
            n = int(values["records"])
            result["records"] = n

            for k, v in values.items():
                if k != "records":
                    result[k] = v / n

            results.append(result)

        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(results[0])
            )
            writer.writeheader()
            writer.writerows(results)

    columns = [
        "fold", "variant",
        "reference", "baseline"
    ]

    expected_configs = 8 if args.pilot else 40
    expected_evaluations = (
        800 if args.pilot else 160000
    )

    assert len(aggregates) == expected_configs
    assert evaluations == expected_evaluations

    if not args.pilot:
        assert tested == set(rows)

    write_results(
        out / "summary_benchmark_results.csv",
        aggregates, columns
    )

    write_results(
        out / "summary_family_results.csv",
        family_aggregates,
        columns + ["family"]
    )

    summary = {
        "passed": True,
        "pilot": args.pilot,
        "dataset_sha256": sha(dataset),
        "masked_sha256": "66aed20271c9a8f87d24f71a4e7d3a60323334e94ecfbe81bc7f4b58c97f8575",
        "configurations": len(aggregates),
        "record_evaluations": evaluations,
        "references": REFERENCES,
        "baselines": BASELINES,
        "metrics": METRICS,
        "stemming": False,
        "prediction_sha256": sha(prediction_path),
        "scope": (
            "Lexical agreement with synthetic "
            "references; not clinical validation."
        )
    }

    (
        out / "summary_benchmark_audit.json"
    ).write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print(json.dumps(summary, indent=2))
    print("Summary benchmark: PASSED")


if __name__ == "__main__":
    main()
