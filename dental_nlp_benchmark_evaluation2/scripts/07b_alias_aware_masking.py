import re
import os
import json
import hashlib
from pathlib import Path
from collections import Counter

SOURCE = Path("outputs/v24/masked_inputs.jsonl")
ORIGINAL = Path(os.environ["DATASET"])
OUT = Path("outputs/v241")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = OUT / "masked_inputs_alias_aware.jsonl"

EXPECTED_SOURCE = (
    "82a678a40d282a3e6a551dccd3f3d7d81"
    "d635dbaad4881652ee2b99f00609240"
)

EXPECTED_ORIGINAL = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

ALIASES = [
    "Adult prophylaxis",
    "Child prophylaxis",
    "Topical fluoride"
]

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

require(
    sha(SOURCE) == EXPECTED_SOURCE,
    "Masked input checksum mismatch"
)

require(
    sha(ORIGINAL) == EXPECTED_ORIGINAL,
    "Original dataset checksum mismatch"
)

patterns = {
    alias: re.compile(
        r"(?<!\w)"
        + r"\s+".join(
            re.escape(w)
            for w in alias.split()
        )
        + r"(?!\w)",
        re.IGNORECASE
    )
    for alias in ALIASES
}

counts = Counter()
changed_records = 0
seen = set()

temporary = TARGET.with_suffix(".tmp")

with SOURCE.open(encoding="utf-8") as src, \
     temporary.open("w", encoding="utf-8") as dst:

    for line in src:

        r = json.loads(line)

        require(
            set(r) == {"note_id", "input_note"},
            "Unexpected masked input schema"
        )

        nid = r["note_id"]

        require(
            nid not in seen,
            "Duplicate note ID"
        )

        seen.add(nid)

        original_text = r["input_note"]
        text = original_text

        for alias, pattern in patterns.items():

            text, n = pattern.subn(
                "[MASK]", text
            )

            counts[alias] += n

        if text != original_text:
            changed_records += 1

        for alias, pattern in patterns.items():

            require(
                not pattern.search(text),
                f"Residual alias: {alias}"
            )

        dst.write(
            json.dumps(
                {
                    "note_id": nid,
                    "input_note": text
                },
                ensure_ascii=False
            ) + "\n"
        )

require(len(seen) == 20000,
        "Record count mismatch")

require(changed_records == 4000,
        "Changed record count mismatch")

require(
    counts == {
        "Adult prophylaxis": 2000,
        "Child prophylaxis": 2000,
        "Topical fluoride": 2000
    },
    "Unexpected replacement counts"
)

require(
    sha(SOURCE) == EXPECTED_SOURCE,
    "Previous masked dataset changed"
)

require(
    sha(ORIGINAL) == EXPECTED_ORIGINAL,
    "Original dataset changed"
)

temporary.replace(TARGET)

audit = {
    "milestone": "v2.4.1",
    "execution_completed": True,
    "records_processed": len(seen),
    "changed_records": changed_records,
    "unchanged_records":
        len(seen) - changed_records,
    "additional_aliases": ALIASES,
    "replacement_counts": dict(counts),
    "total_additional_replacements":
        sum(counts.values()),
    "residual_target_aliases": 0,
    "masking_scope": "global",
    "masking_placeholder": "[MASK]",
    "family_conditioned": False,
    "record_target_labels_used": False,
    "post_hoc_alias_selection": True,
    "original_dataset_sha256": sha(ORIGINAL),
    "previous_masked_sha256": sha(SOURCE),
    "alias_aware_masked_sha256": sha(TARGET),
    "original_dataset_modified": False,
    "previous_masked_dataset_modified": False,
    "comprehensive_leakage_elimination": False,
    "independent_verification_pending": True
}

(OUT / "alias_aware_masking_audit.json").write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Alias-aware masking: COMPLETED")
