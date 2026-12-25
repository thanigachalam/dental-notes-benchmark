import csv
import json
import math
from pathlib import Path
from collections import defaultdict, Counter

out = Path("outputs/v29c")

stats = defaultdict(Counter)
pairs = defaultdict(dict)
seen = set()

with (out / "tooth_predictions_PRIVATE.jsonl").open() as f:

    for line in f:

        r = json.loads(line)

        fold = int(r["fold"])
        variant = r["variant"]
        note_id = r["note_id"]

        key = (fold, variant, note_id)

        assert key not in seen
        seen.add(key)

        gold = set(r["gold"])
        pred = set(r["predicted"])

        pairs[(fold, note_id)][variant] = (
            gold, pred
        )

        for group in [
            (fold, variant),
            ("pooled", variant)
        ]:

            s = stats[group]

            s["records"] += 1
            s["tp"] += len(gold & pred)
            s["fp"] += len(pred - gold)
            s["fn"] += len(gold - pred)
            s["exact"] += int(gold == pred)


def metrics(s):

    tp = s["tp"]
    fp = s["fp"]
    fn = s["fn"]

    return {
        "records": s["records"],
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": tp / (tp + fp)
            if tp + fp else 0,
        "micro_recall": tp / (tp + fn)
            if tp + fn else 0,
        "micro_f1": 2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn else 0,
        "exact_set_match": s["exact"] / s["records"]
    }


with (out / "tooth_benchmark_results.csv").open(
    newline=""
) as f:

    published = list(csv.DictReader(f))

assert len(published) == 10

csv_keys = set()

for r in published:

    key = (int(r["fold"]), r["variant"])

    assert key not in csv_keys
    csv_keys.add(key)

    computed = metrics(stats[key])

    for field, value in computed.items():

        assert math.isclose(
            float(r[field]),
            float(value),
            rel_tol=1e-12,
            abs_tol=1e-12
        ), (key, field, r[field], value)

assert len(seen) == 40000
assert len(pairs) == 20000

changed = 0

for key, variants in pairs.items():

    assert set(variants) == {"original", "masked"}

    gold_o, pred_o = variants["original"]
    gold_m, pred_m = variants["masked"]

    assert gold_o == gold_m

    changed += int(pred_o != pred_m)

summary = {
    "passed": True,
    "configurations_verified": len(csv_keys),
    "record_evaluations": len(seen),
    "paired_records": len(pairs),
    "changed_predictions_after_masking": changed,
    "pooled": {
        variant: metrics(stats[("pooled", variant)])
        for variant in ["original", "masked"]
    }
}

original = summary["pooled"]["original"]

assert original["records"] == 20000
assert original["tp"] == 20000
assert original["fp"] == 0
assert original["fn"] == 1605

path = out / "tooth_metric_integrity.json"

path.write_text(
    json.dumps(summary, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))
print("Metric reconciliation: PASSED")
