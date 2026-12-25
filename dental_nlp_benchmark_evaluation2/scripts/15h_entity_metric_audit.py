import csv
import gzip
import json
import math
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("outputs/v210d_h")
OUT = Path("outputs/v210h")

OUT.mkdir(parents=True, exist_ok=True)

ARCHIVE = ROOT / "entity_evidence_PRIVATE.jsonl.gz"

EXPECTED_SHA = (
    "4137777f9ab4d9ccc3d6f7e65b24b4ab2b681ef4e154548d547306badb2b2e57"
)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(path):
    for line in Path(path).read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        filename = filename.lstrip("*")
        assert sha(filename) == digest, filename


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def divide(a, b):
    return a / b if b else None


def check_value(actual, expected, context):
    if expected is None:
        assert actual == "", (context, actual)
    else:
        assert math.isclose(
            float(actual),
            expected,
            rel_tol=1e-10,
            abs_tol=1e-12
        ), (context, actual, expected)


verify_manifest(
    "manifests/summary_entity_v210dh_preliminary.sha256"
)

verify_manifest(
    "manifests/summary_entity_pilot_v210dh.sha256"
)

assert sha(ARCHIVE) == EXPECTED_SHA

preservation = defaultdict(Counter)
screening = defaultdict(Counter)

seen = set()
note_ids = set()
repair_ids = set()
retry_ids = set()

pilot = {}

with gzip.open(
    "outputs/v210d_h_pilot/"
    "entity_evidence_PRIVATE.jsonl.gz",
    "rt"
) as f:
    for line in f:
        r = json.loads(line)
        key = (
            r["note_id"],
            r["method"],
            r["variant"],
            r["entity_type"]
        )
        assert key not in pilot
        pilot[key] = r

assert len(pilot) == 3000

pilot_matches = 0
total = 0

with gzip.open(ARCHIVE, "rt") as f:

    for line in f:

        r = json.loads(line)

        i = r["note_id"]
        method = r["method"]
        variant = r["variant"]
        task = r["entity_type"]

        key = (i, method, variant, task)

        assert key not in seen
        seen.add(key)
        note_ids.add(i)

        total += 1

        if key in pilot:
            assert r == pilot[key], key
            pilot_matches += 1

        if r["repaired"]:
            repair_ids.add(i)

        if r["retried"]:
            retry_ids.add(i)

        candidate = set(r["candidate"])
        original = set(r["original_narrative"])
        actual = set(r["actual_input"])
        annotation = set(r["structured_annotations"])

        for field in [
            "candidate",
            "original_narrative",
            "actual_input",
            "structured_annotations"
        ]:
            assert len(r[field]) == len(set(r[field]))

        absent = candidate - original
        annotation_only = absent & annotation
        absent_both = candidate - (
            original | annotation
        )

        assert absent == set(
            r["absent_from_original"]
        )

        assert annotation_only == set(
            r["annotation_supported_only"]
        )

        assert absent_both == set(
            r["absent_from_both"]
        )

        if variant != "masked":
            assert actual == original

        if method == "source_copy":
            assert candidate == actual

        dimensions = [
            ("overall", "all"),
            ("family", r["family"]),
            ("fold", str(r["fold"])),
            ("summary_type", r["summary_type"]),
            (
                "repair_status",
                "repaired" if r["repaired"]
                else "not_repaired"
            ),
            (
                "retry_status",
                "retried" if r["retried"]
                else "not_retried"
            )
        ]

        targets = {
            "original_narrative": original,
            "actual_input": actual,
            "structured_annotations": annotation
        }

        for dimension, value in dimensions:

            for scope, target in targets.items():

                k = (
                    method, variant, task,
                    scope, dimension, value
                )

                tp = len(candidate & target)
                fp = len(candidate - target)
                fn = len(target - candidate)

                preservation[k].update({
                    "records": 1,
                    "target_entities": tp + fn,
                    "candidate_entities": tp + fp,
                    "matched": tp,
                    "omitted": fn,
                    "additional": fp,
                    "exact_match": int(fp + fn == 0),
                    "empty_target": int(not target),
                    "empty_candidate": int(not candidate),
                    "records_with_additional": int(fp > 0)
                })

            k = (
                method, variant, task,
                dimension, value
            )

            screening[k].update({
                "records": 1,
                "candidate_entities": len(candidate),
                "absent_from_original": len(absent),
                "annotation_supported_only": len(
                    annotation_only
                ),
                "absent_from_both": len(absent_both),
                "records_absent_from_both": int(
                    bool(absent_both)
                )
            })

        if total % 100000 == 0:
            print("Scanned:", total, flush=True)

assert total == 600000
assert len(note_ids) == 20000
assert len(seen) == 600000
assert pilot_matches == 3000

assert len(repair_ids) == 2209
assert len(retry_ids) == 4120

expected_methods = {
    ("summary_SOAP", "existing"),
    ("llm_summary_note", "existing")
}

expected_methods.update(
    (method, variant)
    for method in [
        "source_copy",
        "lead_1",
        "lead_3",
        "tfidf_top_3"
    ]
    for variant in ["original", "masked"]
)

for i in note_ids:
    for method, variant in expected_methods:
        for task in ["diagnosis", "procedure", "tooth"]:
            assert (i, method, variant, task) in seen

p_rows = read_csv(
    ROOT / "entity_preservation_results.csv"
)

s_rows = read_csv(
    ROOT / "entity_screening_results.csv"
)

assert len(p_rows) == len(preservation) == 1980
assert len(s_rows) == len(screening) == 660

p_keys = [
    "method", "variant", "entity_type",
    "comparison", "dimension", "value"
]

s_keys = [
    "method", "variant", "entity_type",
    "dimension", "value"
]

verified_p = set()
verified_s = set()

for r in p_rows:

    k = tuple(r[x] for x in p_keys)

    assert k not in verified_p
    verified_p.add(k)

    c = preservation[k]

    for field, expected in c.items():
        check_value(r[field], expected, (k, field))

    metrics = {
        "precision": divide(
            c["matched"], c["candidate_entities"]
        ),
        "recall": divide(
            c["matched"], c["target_entities"]
        ),
        "f1": divide(
            2 * c["matched"],
            c["candidate_entities"] +
            c["target_entities"]
        ),
        "exact_match_rate": divide(
            c["exact_match"], c["records"]
        ),
        "additional_record_rate": divide(
            c["records_with_additional"],
            c["records"]
        )
    }

    for field, expected in metrics.items():
        check_value(r[field], expected, (k, field))

for r in s_rows:

    k = tuple(r[x] for x in s_keys)

    assert k not in verified_s
    verified_s.add(k)

    c = screening[k]

    for field, expected in c.items():
        check_value(r[field], expected, (k, field))

    metrics = {
        "absent_from_both_rate": divide(
            c["absent_from_both"],
            c["candidate_entities"]
        ),
        "flagged_record_rate": divide(
            c["records_absent_from_both"],
            c["records"]
        )
    }

    for field, expected in metrics.items():
        check_value(r[field], expected, (k, field))

assert verified_p == set(preservation)
assert verified_s == set(screening)

p_overall = read_csv(
    ROOT / "entity_preservation_overall.csv"
)

s_overall = read_csv(
    ROOT / "entity_screening_overall.csv"
)

assert p_overall == [
    r for r in p_rows
    if r["dimension"] == "overall"
]

assert s_overall == [
    r for r in s_rows
    if r["dimension"] == "overall"
]

assert len(p_overall) == 90
assert len(s_overall) == 30

result = {
    "passed": True,
    "unique_dataset_records": len(note_ids),
    "entity_evaluations_verified": total,
    "target_comparisons_verified": total * 3,
    "preservation_rows_verified": len(verified_p),
    "screening_rows_verified": len(verified_s),
    "overall_preservation_rows_verified": len(p_overall),
    "overall_screening_rows_verified": len(s_overall),
    "pilot_entity_evaluations_reconciled": pilot_matches,
    "repaired_records": len(repair_ids),
    "retried_records": len(retry_ids),
    "archive_sha256": sha(ARCHIVE),
    "scope": (
        "Independent aggregation from archived entity sets. "
        "Does not independently validate entity extraction "
        "from raw text or clinical correctness."
    )
}

(
    OUT / "entity_metric_integrity.json"
).write_text(
    json.dumps(result, indent=2) + "\n"
)

print(json.dumps(result, indent=2))
print("Entity metric reconciliation: PASSED")
