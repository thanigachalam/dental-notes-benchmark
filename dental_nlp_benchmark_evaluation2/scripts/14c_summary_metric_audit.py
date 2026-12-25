import csv
import gzip
import json
import math
import hashlib
from pathlib import Path
from collections import defaultdict

import pandas as pd

SRC = Path("outputs/v210b")
OUT = Path("outputs/v210c")
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    f"{m}_{s}"
    for m in ["rouge1", "rouge2", "rougeL"]
    for s in ["precision", "recall", "fmeasure"]
]

METRICS += [
    "candidate_words",
    "reference_words",
    "source_words",
    "length_ratio"
]

KEYS = [
    "fold", "variant",
    "reference", "baseline"
]

REFERENCES = {
    "summary_SOAP", "llm_summary_note"
}

BASELINES = {
    "source_copy", "lead_1",
    "lead_3", "tfidf_top_3"
}

VARIANTS = {"original", "masked"}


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


for manifest in [
    "manifests/family_disjoint_v23.sha256",
    "manifests/summary_pilot_v210b.sha256",
    "manifests/summary_benchmark_v210b_preliminary.sha256"
]:
    verify_manifest(manifest)

audit = json.loads(
    (SRC / "summary_benchmark_audit.json").read_text()
)

archive = SRC / "summary_predictions_PRIVATE.jsonl.gz"

assert sha(archive) == audit["prediction_sha256"]
assert audit["passed"] is True
assert audit["pilot"] is False

test_ids = {}

for fold in range(1, 6):
    path = Path(
        f"outputs/v23/fold_{fold:02d}_manifest.csv"
    )
    with path.open(newline="") as f:
        test_ids[fold] = {
            r["note_id"]
            for r in csv.DictReader(f)
            if r["split"] == "test"
        }

    assert len(test_ids[fold]) == 4000

assert len(set.union(*test_ids.values())) == 20000

groups = defaultdict(lambda: defaultdict(float))
families = defaultdict(lambda: defaultdict(float))

seen = set()
paired = {}
pilot = {}

with gzip.open(
    "outputs/v210b_pilot/"
    "summary_predictions_PRIVATE.jsonl.gz",
    "rt"
) as f:
    for line in f:
        r = json.loads(line)
        key = tuple(r[k] for k in KEYS)
        key += (r["note_id"],)
        assert key not in pilot
        pilot[key] = r

assert len(pilot) == 1600

pilot_matches = 0
total = 0

with gzip.open(archive, "rt") as f:

    for line in f:

        r = json.loads(line)

        key = tuple(r[k] for k in KEYS)
        record_key = key + (r["note_id"],)

        assert record_key not in seen
        seen.add(record_key)

        assert r["fold"] in test_ids
        assert r["note_id"] in test_ids[r["fold"]]
        assert r["reference"] in REFERENCES
        assert r["baseline"] in BASELINES
        assert r["variant"] in VARIANTS

        pair_key = (
            r["fold"],
            r["variant"],
            r["baseline"],
            r["note_id"]
        )

        candidate_hash = hashlib.sha256(
            r["candidate"].encode()
        ).hexdigest()

        if pair_key not in paired:
            paired[pair_key] = (
                candidate_hash,
                {r["reference"]}
            )
        else:
            old_hash, refs = paired[pair_key]
            assert old_hash == candidate_hash
            assert r["reference"] not in refs
            refs.add(r["reference"])

        for m in ["rouge1", "rouge2", "rougeL"]:

            p = r[f"{m}_precision"]
            recall = r[f"{m}_recall"]
            f1 = r[f"{m}_fmeasure"]

            assert all(
                0 <= x <= 1
                for x in [p, recall, f1]
            )

            expected = (
                2 * p * recall / (p + recall)
                if p + recall else 0
            )

            assert math.isclose(
                f1, expected,
                abs_tol=1e-12
            )

        assert r["candidate_words"] == len(
            r["candidate"].split()
        )

        assert r["source_words"] > 0

        assert math.isclose(
            r["length_ratio"],
            r["candidate_words"] / r["source_words"],
            abs_tol=1e-12
        )

        if record_key in pilot:

            old = pilot[record_key]

            assert old["candidate"] == r["candidate"]

            for m in METRICS:
                assert math.isclose(
                    old[m], r[m],
                    abs_tol=1e-12
                )

            pilot_matches += 1

        for bucket in [
            groups[key],
            families[key + (r["family"],)]
        ]:
            bucket["records"] += 1

            for m in METRICS:
                bucket[m] += r[m]

        total += 1

assert total == 320000
assert len(groups) == 80
assert len(families) == 160
assert len(paired) == 160000
assert pilot_matches == 1600

assert all(
    refs == REFERENCES
    for _, refs in paired.values()
)


def reconcile(filename, keys, groups, expected_n):

    df = pd.read_csv(SRC / filename)

    assert len(df) == len(groups)
    assert not df.duplicated(keys).any()

    for r in df.to_dict("records"):

        key = tuple(r[k] for k in keys)
        bucket = groups[key]

        n = int(bucket["records"])

        assert n == expected_n
        assert r["records"] == n

        for m in METRICS:

            expected = bucket[m] / n

            assert math.isclose(
                r[m], expected,
                rel_tol=1e-10,
                abs_tol=1e-12
            ), (key, m)

    return df


df = reconcile(
    "summary_benchmark_results.csv",
    KEYS,
    groups,
    4000
)

reconcile(
    "summary_family_results.csv",
    KEYS + ["family"],
    families,
    2000
)

summary = (
    df.groupby(
        ["reference", "variant", "baseline"]
    )[METRICS]
    .agg(["mean", "std"])
)

summary.columns = [
    f"{m}_{s}"
    for m, s in summary.columns
]

summary.reset_index().to_csv(
    OUT / "summary_consolidated_verified.csv",
    index=False
)

result = {
    "passed": True,
    "configurations_verified": len(groups),
    "family_configurations_verified": len(families),
    "record_evaluations": total,
    "unique_candidate_configurations": len(paired),
    "pilot_records_reconciled": pilot_matches,
    "prediction_sha256": sha(archive),
    "metric_scope": (
        "Archive aggregation, F1 arithmetic, "
        "candidate pairing and test membership; "
        "raw ROUGE overlap recomputation pending."
    )
}

(
    OUT / "summary_metric_integrity.json"
).write_text(
    json.dumps(result, indent=2) + "\n"
)

print(json.dumps(result, indent=2))
print("Summary metric reconciliation: PASSED")
