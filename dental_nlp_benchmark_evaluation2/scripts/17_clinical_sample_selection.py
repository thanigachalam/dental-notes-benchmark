import csv
import json
import hashlib
import random
import subprocess
from pathlib import Path
from collections import Counter, defaultdict

SEED = 20261206
EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

DATASET = Path(
    "../data/Archive/"
    "dentalnote_bench_20000_icd10_internalproc_v21_"
    "llm_summary_repaired.jsonl"
)

A = Path("outputs/v211a")
B = Path("outputs/v211b")
C = Path("outputs/v211c")

B.mkdir(parents=True, exist_ok=True)
C.mkdir(parents=True, exist_ok=True)

FAMILIES = [
    "P_EMERG_ABSCESS",
    "P_ENDO_CONSULT",
    "P_HYGIENE_RECALL",
    "P_IMPLANT_FU",
    "P_ORALSURG_EXT",
    "P_PED_RECALL",
    "P_PED_TRAUMA",
    "P_PERIO_MAINT",
    "P_PROSTHO_CROWN",
    "P_RESTORATIVE_CARIES",
]

PAIRS = ["AB", "BC", "AC"]

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)
    return h.hexdigest()

def write_csv(path, rows):
    with open(
        path, "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8"
    )

subprocess.run([
    "shasum", "-a", "256", "-c",
    "manifests/previous_review_exclusion_v211a.sha256"
], check=True)

assert sha(DATASET) == EXPECTED_SHA

audit = json.loads(
    (A / "previous_review_audit.json").read_text()
)

assert audit["technical_checks_passed"]
assert audit["dataset_sha256"] == EXPECTED_SHA
assert audit["previous_unique_ids"] == 65
assert audit["eligible_records"] == 19935
assert not audit["issues"]

exclusion_path = (
    A / "previous_review_exclusion_ids.csv"
)

with exclusion_path.open(
    encoding="utf-8-sig", newline=""
) as f:
    excluded = {
        row["note_id"] for row in csv.DictReader(f)
    }

assert len(excluded) == 65

records = {}
groups = defaultdict(list)

with DATASET.open(encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        nid = str(r["note_id"])
        assert nid not in records

        family = r["source_prompt_id"].rsplit(
            "_", 1
        )[0]

        assert family in FAMILIES

        records[nid] = family

        if nid not in excluded:
            groups[family].append(nid)

assert len(records) == 20000
assert excluded <= set(records)
assert sum(map(len, groups.values())) == 19935
assert Counter(records.values()) == {
    f: 2000 for f in FAMILIES
}

for path in [
    B / "clinical_sample_PRIVATE.csv",
    C / "reviewer_assignments_PRIVATE.csv"
]:
    if path.exists():
        raise RuntimeError(
            f"Existing frozen sample or assignment: {path}"
        )

print("\nHISTORICAL COHORT CONFIRMATION")
print("65 historical records recovered.")
print("19,935 eligible records available.")
print("Confirm only if the two previous workbooks")
print("represent the complete historical cohort.")

confirmation = input(
    "Type CONFIRM_65 to authorize sampling: "
).strip()

if confirmation != "CONFIRM_65":
    raise SystemExit(
        "Sampling stopped: confirmation not provided."
    )

write_json(
    A / "cohort_confirmation.json",
    {
        "cohort_completeness_verified_by_operator": True,
        "sampling_authorized": True,
        "historical_records": 65,
        "exclusion_sha256": sha(exclusion_path),
        "technical_audit_sha256": sha(
            A / "previous_review_audit.json"
        ),
        "sampling_seed": SEED
    }
)

rng = random.Random(SEED)

sample = []

for family in FAMILIES:
    selected = rng.sample(
        sorted(groups[family]), 15
    )

    rng.shuffle(selected)

    for index, nid in enumerate(selected):
        sample.append({
            "note_id": nid,
            "family": family,
            "reviewer_pair": PAIRS[index // 5]
        })

rng.shuffle(sample)

assignments = []

for i, row in enumerate(sample, 1):
    row["review_id"] = f"CR2-{i:04d}"

    for reviewer in row["reviewer_pair"]:
        assignments.append({
            "review_id": row["review_id"],
            "note_id": row["note_id"],
            "family": row["family"],
            "reviewer": reviewer
        })

selected_ids = {
    r["note_id"] for r in sample
}

assert len(sample) == len(selected_ids) == 150
assert not selected_ids & excluded

assert Counter(
    r["family"] for r in sample
) == {f: 15 for f in FAMILIES}

assert Counter(
    r["reviewer_pair"] for r in sample
) == {p: 50 for p in PAIRS}

assert Counter(
    (r["family"], r["reviewer_pair"])
    for r in sample
) == {
    (f, p): 5
    for f in FAMILIES
    for p in PAIRS
}

assert len(assignments) == 300

assert Counter(
    r["reviewer"] for r in assignments
) == {"A": 100, "B": 100, "C": 100}

assert Counter(
    r["note_id"] for r in assignments
) == {nid: 2 for nid in selected_ids}

assert len({
    (r["note_id"], r["reviewer"])
    for r in assignments
}) == 300

assert Counter(
    (r["family"], r["reviewer"])
    for r in assignments
) == {
    (f, reviewer): 10
    for f in FAMILIES
    for reviewer in "ABC"
}

for reviewer in "ABC":
    rows = [
        r.copy() for r in assignments
        if r["reviewer"] == reviewer
    ]

    rng.shuffle(rows)

    for i, row in enumerate(rows, 1):
        row["review_order"] = i
        row["batch"] = (i - 1) // 20 + 1

    write_csv(
        C / f"reviewer_{reviewer}_PRIVATE.csv",
        rows
    )

write_csv(
    B / "clinical_sample_PRIVATE.csv",
    sample
)

write_csv(
    C / "reviewer_assignments_PRIVATE.csv",
    assignments
)

family_rows = []

for family in FAMILIES:
    family_rows.append({
        "family": family,
        "population": 2000,
        "historical_exclusions":
            2000 - len(groups[family]),
        "eligible": len(groups[family]),
        "selected": 15,
        "pair_AB": 5,
        "pair_BC": 5,
        "pair_AC": 5
    })

write_csv(
    B / "sampling_family_distribution.csv",
    family_rows
)

result = {
    "passed": True,
    "dataset_sha256": sha(DATASET),
    "exclusion_sha256": sha(exclusion_path),
    "sampling_seed": SEED,
    "dataset_records": len(records),
    "excluded_records": len(excluded),
    "eligible_records": 19935,
    "unique_selected_records": len(selected_ids),
    "historical_overlap": 0,
    "scenario_families": 10,
    "records_per_family": 15,
    "records_per_pair": 50,
    "records_per_reviewer": 100,
    "reviewers_per_record": 2,
    "total_assignments": len(assignments),
    "sample_sha256": sha(
        B / "clinical_sample_PRIVATE.csv"
    ),
    "assignment_sha256": sha(
        C / "reviewer_assignments_PRIVATE.csv"
    )
}

write_json(
    C / "sampling_assignment_audit.json",
    result
)

print(json.dumps(result, indent=2))
print("\nClinical sampling and assignment: PASSED")
