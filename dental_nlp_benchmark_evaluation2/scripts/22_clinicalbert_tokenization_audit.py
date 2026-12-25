"""R2 ClinicalBERT tokenization and truncation audit."""

import hashlib
import json
import os
import time
from pathlib import Path
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
from transformers import AutoTokenizer

start_time = time.time()

out = Path("outputs/v214b")
out.mkdir(parents=True, exist_ok=True)

preflight = json.loads(
    (out / "clinicalbert_model_preflight.json").read_text()
)

assert preflight["passed"]

snapshot = Path(
    preflight["model_directory"]
).resolve()

assert snapshot.is_dir()

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

for name, info in preflight["model_files"].items():
    assert sha256(snapshot / name) == info["sha256"]

tokenizer = AutoTokenizer.from_pretrained(
    str(snapshot),
    local_files_only=True
)

paths = {
    "original": Path(
        "../data/Archive/"
        "dentalnote_bench_20000_icd10_internalproc_"
        "v21_llm_summary_repaired.jsonl"
    ),
    "alias_aware": Path(
        "outputs/v241/masked_inputs_alias_aware.jsonl"
    )
}

expected_hashes = {
    "original":
        "038f98a264c3cf7a833ea63733b3f2ef03604ca9a78b76672a109f0927913f35",
    "alias_aware":
        "66aed20271c9a8f87d24f71a4e7d3a60323334e94ecfbe81bc7f4b58c97f8575"
}

report = {}
id_sets = {}

for variant, path in paths.items():

    print("\nProcessing:", variant, flush=True)

    actual_hash = sha256(path)
    assert actual_hash == expected_hashes[variant]

    with path.open() as f:
        records = [json.loads(line) for line in f]

    ids = [r["note_id"] for r in records]

    assert len(records) == 20000
    assert len(set(ids)) == 20000

    id_sets[variant] = set(ids)

    lengths = []
    mask_count = 0
    literal_mask_count = 0

    for offset in range(0, len(records), 256):

        batch = records[offset:offset + 256]
        texts = [r["input_note"] for r in batch]

        literal_mask_count += sum(
            text.count("[MASK]") for text in texts
        )

        encoded = tokenizer(
            texts,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            verbose=False
        )

        for tokens in encoded["input_ids"]:
            lengths.append(len(tokens))
            mask_count += tokens.count(
                tokenizer.mask_token_id
            )

    assert mask_count == literal_mask_count

    a = np.array(lengths)

    report[variant] = {
        "dataset_sha256": actual_hash,
        "records": len(records),
        "minimum": int(a.min()),
        "maximum": int(a.max()),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "total_wordpiece_tokens": int(a.sum()),
        "mask_token_occurrences": mask_count,
        "literal_mask_occurrences": literal_mask_count,
        "length_distribution": dict(
            sorted(Counter(lengths).items())
        ),
        "truncation": {
            str(limit): {
                "records_truncated": int(
                    (a > limit).sum()
                ),
                "percent_truncated": float(
                    (a > limit).mean() * 100
                ),
                "tokens_removed": int(
                    np.maximum(a - limit, 0).sum()
                )
            }
            for limit in [128, 192, 256, 384, 512]
        }
    }

assert id_sets["original"] == id_sets["alias_aware"]

audit = {
    "milestone": "v2.14B.4",
    "model_directory": preflight["model_directory"],
    "configuration_revision":
        preflight["configuration_revision"],
    "weights_revision":
        preflight["weights_revision"],
    "unique_records": 20000,
    "tokenization_evaluations": 40000,
    "special_tokens_included": True,
    "record_ids_match": True,
    "model_checksums_verified": True,
    "dataset_checksums_verified": True,
    "training_performed": False,
    "variants": report,
    "elapsed_seconds": round(
        time.time() - start_time, 3
    ),
    "passed": True
}

(out / "clinicalbert_tokenization_audit.json").write_text(
    json.dumps(audit, indent=2) + "\n"
)

for variant, result in report.items():

    print("\nVARIANT:", variant)

    for key in [
        "records",
        "minimum",
        "maximum",
        "mean",
        "median",
        "p95",
        "p99",
        "total_wordpiece_tokens",
        "mask_token_occurrences"
    ]:
        print(key, result[key])

    print(json.dumps(result["truncation"], indent=2))

print("\nElapsed seconds:", audit["elapsed_seconds"])
print("TOKENIZATION AUDIT: PASSED")
