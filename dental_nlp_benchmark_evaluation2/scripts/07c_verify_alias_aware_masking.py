import re
import os
import json
import hashlib
from pathlib import Path
from collections import Counter

ORIGINAL = Path(os.environ["DATASET"])
PREVIOUS = Path("outputs/v24/masked_inputs.jsonl")
CURRENT = Path("outputs/v241/masked_inputs_alias_aware.jsonl")
OUT = Path("outputs/v241")

EXPECTED = {
    ORIGINAL:
        "038f98a264c3cf7a833ea63733b3f2ef"
        "03604ca9a78b76672a109f0927913f35",
    PREVIOUS:
        "82a678a40d282a3e6a551dccd3f3d7d81"
        "d635dbaad4881652ee2b99f00609240",
    CURRENT:
        "66aed20271c9a8f87d24f71a4e7d3a603"
        "23334e94ecfbe81bc7f4b58c97f8575"
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

for path, expected in EXPECTED.items():
    require(
        sha(path) == expected,
        f"Checksum mismatch: {path}"
    )

def load(path, masked=False):
    records = {}

    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            nid = r["note_id"]

            require(
                nid not in records,
                f"Duplicate ID: {nid}"
            )

            if masked:
                require(
                    set(r) == {"note_id", "input_note"},
                    "Unexpected masked schema"
                )

            records[nid] = r

    return records

original = load(ORIGINAL)
previous = load(PREVIOUS, masked=True)
current = load(CURRENT, masked=True)

require(
    len(original) == len(previous) == len(current)
    == 20000,
    "Record count mismatch"
)

require(
    list(original) == list(previous) == list(current),
    "Record ID or order mismatch"
)

# Independent combined matching expression
pattern = re.compile(
    r"(?<!\w)(?:"
    r"adult\s+prophylaxis|"
    r"child\s+prophylaxis|"
    r"topical\s+fluoride"
    r")(?!\w)",
    re.IGNORECASE
)

tooth_pattern = re.compile(
    r"(?<!\w)(?:#\s*|\btooth\s+(?:number\s+)?)"
    r"(\d{1,3}|[A-T])\b",
    re.IGNORECASE
)

counts = Counter()
families = Counter()

for nid, before in previous.items():

    old_text = before["input_note"]
    new_text = current[nid]["input_note"]

    expected_text, replacements = pattern.subn(
        "[MASK]", old_text
    )

    require(
        expected_text == new_text,
        f"Unexpected text modification: {nid}"
    )

    require(
        not pattern.search(new_text),
        f"Residual target alias: {nid}"
    )

    counts["records_verified"] += 1
    counts["replacements_verified"] += replacements

    if old_text != new_text:
        counts["changed_records"] += 1

        family = original[nid][
            "source_prompt_id"
        ].rsplit("_", 1)[0]

        families[family] += 1

    else:
        counts["unchanged_records"] += 1

    old_teeth = {
        m.group(1).upper()
        for m in tooth_pattern.finditer(old_text)
    }

    new_teeth = {
        m.group(1).upper()
        for m in tooth_pattern.finditer(new_text)
    }

    require(
        old_teeth == new_teeth,
        f"Tooth extraction changed: {nid}"
    )

    counts["tooth_prediction_invariance"] += 1

require(
    counts["changed_records"] == 4000,
    "Changed record count mismatch"
)

require(
    counts["unchanged_records"] == 16000,
    "Unchanged record count mismatch"
)

require(
    counts["replacements_verified"] == 6000,
    "Replacement count mismatch"
)

require(
    counts["tooth_prediction_invariance"] == 20000,
    "Tooth invariance check incomplete"
)

for path, expected in EXPECTED.items():
    require(
        sha(path) == expected,
        f"Input changed during audit: {path}"
    )

audit = {
    "milestone": "v2.4.2",
    "passed": True,
    "counts": dict(counts),
    "changed_records_by_family": dict(families),
    "record_id_alignment_verified": True,
    "record_order_verified": True,
    "unexpected_text_changes": 0,
    "residual_target_aliases": 0,
    "tooth_prediction_changes": 0,
    "independent_transformation_verified": True,
    "comprehensive_leakage_elimination": False,
    "clinical_correctness_assessed": False,
    "input_hashes": {
        str(path): sha(path)
        for path in EXPECTED
    }
}

(
    OUT / "alias_aware_masking_verification.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Independent masking verification: PASSED")
