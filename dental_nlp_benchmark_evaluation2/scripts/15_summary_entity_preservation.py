import os
import csv
import json
import gzip
import hashlib
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from importlib import import_module

from r2_common import load, labels, family, sha

classical = import_module("10_classical_baselines")
tooth = import_module("12_tooth_audit")

TASKS = ["diagnosis", "procedure", "tooth"]

REFERENCES = {
    "summary_SOAP",
    "llm_summary_note"
}

BASELINES = {
    "source_copy",
    "lead_1",
    "lead_3",
    "tfidf_top_3"
}

VARIANTS = {"original", "masked"}

ARCHIVE = Path(
    "outputs/v210b/"
    "summary_predictions_PRIVATE.jsonl.gz"
)

MASKED = Path(
    "outputs/v24/masked_inputs.jsonl"
)

ARCHIVE_SHA = (
    "7a6097d4422389f5b658dc8b2697af8de8a0b9b59daf6d41b6a761e19c5d4383"
)

MASKED_SHA = "82a678a40d282a3e6a551dccd3f3d7d81d635dbaad4881652ee2b99f00609240"


def verify_manifest(path):
    for line in Path(path).read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        filename = filename.lstrip("*")
        assert sha(filename) == expected, filename


def write_csv(path, rows):
    assert rows
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def extract(text, rules):
    assert isinstance(text, str)

    result = {
        task: {
            code for code, pattern in rules[task].items()
            if pattern.search(text)
        }
        for task in ["diagnosis", "procedure"]
    }

    result["tooth"] = tooth.mentions(text)

    return result


def structured(record):
    return {
        "diagnosis": labels(record, "diagnosis"),
        "procedure": labels(record, "procedure"),
        "tooth": {
            tooth.tooth_value(x["tooth_number"])
            for x in record["tooth_level"]
        }
    }


def compare(candidate, target):
    return {
        "target_entities": len(target),
        "candidate_entities": len(candidate),
        "matched": len(candidate & target),
        "omitted": len(target - candidate),
        "additional": len(candidate - target),
        "exact_match": int(candidate == target),
        "empty_target": int(not target),
        "empty_candidate": int(not candidate)
    }


def ratio(a, b):
    return a / b if b else None


def summarize(counter):
    c = dict(counter)

    c["precision"] = ratio(
        c["matched"],
        c["candidate_entities"]
    )

    c["recall"] = ratio(
        c["matched"],
        c["target_entities"]
    )

    c["f1"] = ratio(
        2 * c["matched"],
        c["candidate_entities"] +
        c["target_entities"]
    )

    c["exact_match_rate"] = ratio(
        c["exact_match"],
        c["records"]
    )

    c["additional_record_rate"] = ratio(
        c["records_with_additional"],
        c["records"]
    )

    return c


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pilot", action="store_true"
    )
    args = parser.parse_args()

    out = Path(
        "outputs/v210d_h_pilot"
        if args.pilot
        else "outputs/v210d_h"
    )

    out.mkdir(parents=True, exist_ok=True)

    for manifest in [
        "manifests/family_disjoint_v23.sha256",
        "manifests/label_masking_v24.sha256",
        "manifests/tooth_benchmark_v29c.sha256",
        "manifests/summary_reconciliation_v210c.sha256",
        "manifests/summary_rouge_verification_v210c1.sha256"
    ]:
        verify_manifest(manifest)

    dataset = Path(os.environ["DATASET"])

    rows = load(dataset)

    assert sha(ARCHIVE) == ARCHIVE_SHA
    assert sha(MASKED) == MASKED_SHA

    rules = {
        task: classical.rules(
            Path("../codebooks"), task
        )
        for task in ["diagnosis", "procedure"]
    }

    masked = {}

    with MASKED.open() as f:
        for line in f:
            r = json.loads(line)
            i = r["note_id"]

            assert i not in masked

            masked[i] = r["input_note"]

    assert masked.keys() == rows.keys()

    fold_by_id = {}

    for fold in range(1, 6):
        path = Path(
            f"outputs/v23/fold_{fold:02d}_manifest.csv"
        )

        with path.open(newline="") as f:
            test = [
                r["note_id"]
                for r in csv.DictReader(f)
                if r["split"] == "test"
            ]

        assert len(test) == 4000

        for i in test:
            assert i not in fold_by_id
            fold_by_id[i] = fold

    assert fold_by_id.keys() == rows.keys()

    selected = set(rows)

    if args.pilot:
        selected = set()

        for fam in sorted({
            family(r["source_prompt_id"])
            for r in rows.values()
        }):
            ids = sorted(
                i for i, r in rows.items()
                if family(r["source_prompt_id"]) == fam
            )

            selected.update(ids[:10])

    print("Selected records:", len(selected), flush=True)

    source_entities = {}
    masked_entities = {}
    annotation_entities = {}

    for i in sorted(selected):
        r = rows[i]

        source_entities[i] = extract(
            r["input_note"], rules
        )

        masked_entities[i] = extract(
            masked[i], rules
        )

        annotation_entities[i] = structured(r)

        for task in ["diagnosis", "procedure"]:
            assert (
                annotation_entities[i][task]
                <= set(rules[task])
            )

    groups = defaultdict(Counter)
    screening = defaultdict(Counter)

    instance_counts = Counter()
    flag_counts = Counter()

    details_path = (
        out / "entity_evidence_PRIVATE.jsonl.gz"
    )

    with gzip.open(details_path, "wt") as details:

        def evaluate(i, method, variant, text):

            r = rows[i]
            fam = family(r["source_prompt_id"])
            fold = fold_by_id[i]

            flags = r.get("llm_summary_risk_flags") or []

            assert isinstance(flags, list)

            repaired = any(
                "deterministic" in str(x).lower()
                and "repair" in str(x).lower()
                for x in flags
            )

            retried = any(
                "retry" in str(x).lower()
                for x in flags
            )

            entities = extract(text, rules)

            instance_counts[(method, variant)] += 1

            strata = [
                ("overall", "all"),
                ("family", fam),
                ("fold", str(fold)),
                (
                    "summary_type",
                    str(r["summary_type"])
                ),
                (
                    "repair_status",
                    "repaired" if repaired
                    else "not_repaired"
                ),
                (
                    "retry_status",
                    "retried" if retried
                    else "not_retried"
                )
            ]

            for task in TASKS:

                candidate = entities[task]
                original = source_entities[i][task]
                annotated = annotation_entities[i][task]

                actual = (
                    masked_entities[i][task]
                    if variant == "masked"
                    else original
                )

                targets = {
                    "original_narrative": original,
                    "actual_input": actual,
                    "structured_annotations": annotated
                }

                if method == "source_copy":
                    assert candidate == actual

                absent_source = candidate - original

                annotation_only = (
                    absent_source & annotated
                )

                absent_both = (
                    candidate - (original | annotated)
                )

                assert (
                    annotation_only | absent_both
                    == absent_source
                )

                assert not (
                    annotation_only & absent_both
                )

                for dimension, value in strata:

                    for scope, target in targets.items():

                        key = (
                            method, variant, task,
                            scope, dimension, value
                        )

                        result = compare(
                            candidate, target
                        )

                        groups[key].update(result)

                        groups[key]["records"] += 1

                        groups[key][
                            "records_with_additional"
                        ] += int(
                            bool(candidate - target)
                        )

                    key = (
                        method, variant, task,
                        dimension, value
                    )

                    screening[key].update({
                        "records": 1,
                        "candidate_entities": len(candidate),
                        "absent_from_original": len(
                            absent_source
                        ),
                        "annotation_supported_only": len(
                            annotation_only
                        ),
                        "absent_from_both": len(
                            absent_both
                        ),
                        "records_absent_from_both": int(
                            bool(absent_both)
                        )
                    })

                detail = {
                    "note_id": i,
                    "family": fam,
                    "fold": fold,
                    "method": method,
                    "variant": variant,
                    "entity_type": task,
                    "summary_type": r["summary_type"],
                    "repaired": repaired,
                    "retried": retried,
                    "candidate": sorted(candidate),
                    "original_narrative": sorted(original),
                    "actual_input": sorted(actual),
                    "structured_annotations": sorted(
                        annotated
                    ),
                    "absent_from_original": sorted(
                        absent_source
                    ),
                    "annotation_supported_only": sorted(
                        annotation_only
                    ),
                    "absent_from_both": sorted(
                        absent_both
                    )
                }

                details.write(
                    json.dumps(detail) + "\n"
                )

        for i in sorted(selected):

            r = rows[i]

            flags = r.get(
                "llm_summary_risk_flags"
            ) or []

            flag_counts.update(set(flags))

            for reference in sorted(REFERENCES):
                evaluate(
                    i,
                    reference,
                    "existing",
                    r[reference]
                )

        print(
            "Existing summaries evaluated:",
            len(selected) * 2,
            flush=True
        )

        archive_count = 0
        paired = {}

        with gzip.open(ARCHIVE, "rt") as f:

            for line in f:

                r = json.loads(line)
                archive_count += 1

                i = r["note_id"]

                assert i in rows
                assert r["fold"] == fold_by_id[i]
                assert r["family"] == family(
                    rows[i]["source_prompt_id"]
                )

                assert r["reference"] in REFERENCES
                assert r["baseline"] in BASELINES
                assert r["variant"] in VARIANTS

                if i not in selected:
                    continue

                key = (
                    i,
                    r["variant"],
                    r["baseline"]
                )

                digest = hashlib.sha256(
                    r["candidate"].encode()
                ).hexdigest()

                if key not in paired:

                    paired[key] = (
                        digest,
                        {r["reference"]}
                    )

                    evaluate(
                        i,
                        r["baseline"],
                        r["variant"],
                        r["candidate"]
                    )

                else:

                    old_digest, refs = paired[key]

                    assert digest == old_digest
                    assert r["reference"] not in refs

                    refs.add(r["reference"])

        assert archive_count == 320000
        assert len(paired) == len(selected) * 8

        assert all(
            refs == REFERENCES
            for _, refs in paired.values()
        )

    assert len(instance_counts) == 10

    assert all(
        n == len(selected)
        for n in instance_counts.values()
    )

    preservation_rows = []

    for key, counter in sorted(groups.items()):

        row = dict(zip(
            [
                "method", "variant", "entity_type",
                "comparison", "dimension", "value"
            ],
            key
        ))

        row.update(summarize(counter))

        preservation_rows.append(row)

    screening_rows = []

    for key, counter in sorted(screening.items()):

        row = dict(zip(
            [
                "method", "variant", "entity_type",
                "dimension", "value"
            ],
            key
        ))

        row.update(dict(counter))

        row["absent_from_both_rate"] = ratio(
            counter["absent_from_both"],
            counter["candidate_entities"]
        )

        row["flagged_record_rate"] = ratio(
            counter["records_absent_from_both"],
            counter["records"]
        )

        screening_rows.append(row)

    write_csv(
        out / "entity_preservation_results.csv",
        preservation_rows
    )

    write_csv(
        out / "entity_screening_results.csv",
        screening_rows
    )

    write_csv(
        out / "entity_preservation_overall.csv",
        [
            r for r in preservation_rows
            if r["dimension"] == "overall"
        ]
    )

    write_csv(
        out / "entity_screening_overall.csv",
        [
            r for r in screening_rows
            if r["dimension"] == "overall"
        ]
    )

    write_csv(
        out / "risk_flag_counts.csv",
        [
            {"flag": flag, "records": count}
            for flag, count in sorted(
                flag_counts.items()
            )
        ] or [{"flag": "", "records": 0}]
    )

    result = {
        "passed": True,
        "pilot": args.pilot,
        "dataset_sha256": sha(dataset),
        "masked_sha256": sha(MASKED),
        "prediction_archive_sha256": sha(ARCHIVE),
        "dataset_records_evaluated": len(selected),
        "archive_records_scanned": archive_count,
        "existing_summary_instances": len(selected) * 2,
        "unique_baseline_instances": len(paired),
        "total_instances": sum(instance_counts.values()),
        "entity_category_evaluations": (
            sum(instance_counts.values()) * 3
        ),
        "target_comparisons": (
            sum(instance_counts.values()) * 9
        ),
        "preservation_result_rows": len(
            preservation_rows
        ),
        "screening_result_rows": len(
            screening_rows
        ),
        "entity_evidence_sha256": sha(details_path),
        "scope": (
            "Lexical entity-set alignment only. "
            "No assertion of clinical correctness, "
            "negation handling, factual entailment "
            "or confirmed hallucination."
        )
    }

    (
        out / "entity_evaluation_audit.json"
    ).write_text(
        json.dumps(result, indent=2) + "\n"
    )

    print(json.dumps(result, indent=2))
    print("Entity evaluation: PASSED")


if __name__ == "__main__":
    main()
