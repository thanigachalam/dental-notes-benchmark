import csv
import json
import os
import re
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(os.environ["DATASET"])

CODEBOOK = Path(
    "../codebooks/"
    "icd10_cm_diagnosis_mappings_v21.csv"
)

OUT = Path("outputs/v213a2")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def write_csv(name, rows, fields):
    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

def normalize(text):
    return " ".join(
        str(text or "").casefold().split()
    )

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset checksum mismatch"
)

codebook_sha = sha(CODEBOOK)

with CODEBOOK.open(
    encoding="utf-8-sig", newline=""
) as f:
    codebook = list(csv.DictReader(f))

code_terms = defaultdict(set)
term_codes = defaultdict(set)

for row in codebook:

    code = row["diagnosis_code"].strip()

    for field in [
        "diagnosis_text",
        "summary_label"
    ]:
        term = normalize(row.get(field))

        if term:
            code_terms[code].add(term)
            term_codes[term].add(code)

require(
    len(code_terms) == 49,
    "Unexpected diagnosis code count"
)

ambiguous_terms = {
    term: sorted(codes)
    for term, codes in term_codes.items()
    if len(codes) > 1
}

patterns = {
    term: re.compile(
        r"(?<!\w)"
        + r"\s+".join(
            re.escape(word)
            for word in term.split()
        )
        + r"(?!\w)"
    )
    for term in term_codes
}

def extract(text):

    text = normalize(text)

    matches = []

    for term, pattern in patterns.items():

        for match in pattern.finditer(text):
            matches.append((
                match.start(),
                match.end(),
                term
            ))

    # Prefer longer matches when terms overlap.
    # Preserve ambiguous mappings separately.

    matches.sort(
        key=lambda x: (
            -(x[1] - x[0]), x[0], x[2]
        )
    )

    accepted = []

    for start, end, term in matches:

        if any(
            start < e and end > s
            for s, e, _ in accepted
        ):
            continue

        accepted.append(
            (start, end, term)
        )

    unambiguous = set()
    ambiguous = set()
    matched_terms = set()

    for _, _, term in accepted:

        matched_terms.add(term)
        codes = term_codes[term]

        if len(codes) == 1:
            unambiguous.update(codes)
        else:
            ambiguous.update(codes)

    return {
        "codes": unambiguous,
        "ambiguous_codes": ambiguous,
        "terms": matched_terms
    }

family_stats = defaultdict(Counter)
code_stats = defaultdict(Counter)

record_rows = []
annotation_rows = []
additional_rows = []

seen_ids = set()
totals = Counter()

with DATASET.open(encoding="utf-8") as f:

    for index, line in enumerate(f, 1):

        r = json.loads(line)
        nid = r["note_id"]

        require(
            nid not in seen_ids,
            "Duplicate note ID"
        )

        seen_ids.add(nid)

        family = r[
            "source_prompt_id"
        ].rsplit("_", 1)[0]

        gold = {
            d["diagnosis_code"]
            for d in r["diagnoses"]
        }

        require(
            bool(gold)
            and gold <= set(code_terms),
            f"Invalid diagnosis annotations: {nid}"
        )

        narrative = extract(
            r["input_note"]
        )

        complaint = extract(
            r["chief_complaint"]
        )

        findings = extract(
            r["findings_text"]
        )

        concise = extract(
            r["summary_SOAP"]
        )

        expanded = extract(
            r["llm_summary_note"]
        )

        narrative_codes = narrative["codes"]

        supplementary_codes = (
            complaint["codes"]
            | findings["codes"]
        )

        source_codes = (
            narrative_codes
            | supplementary_codes
        )

        source_ambiguous = (
            narrative["ambiguous_codes"]
            | complaint["ambiguous_codes"]
            | findings["ambiguous_codes"]
        )

        supported = gold & narrative_codes

        supplementary_only = (
            gold - narrative_codes
        ) & supplementary_codes

        ambiguous_only = (
            gold - source_codes
        ) & source_ambiguous

        no_explicit_support = (
            gold
            - source_codes
            - source_ambiguous
        )

        additional = narrative_codes - gold

        concise_missing = (
            gold - concise["codes"]
        )

        expanded_missing = (
            gold - expanded["codes"]
        )

        require(
            len(gold) == (
                len(supported)
                + len(supplementary_only)
                + len(ambiguous_only)
                + len(no_explicit_support)
            ),
            "Support category reconciliation failed"
        )

        counts = {
            "records": 1,
            "diagnosis_annotations": len(gold),
            "narrative_supported": len(supported),
            "supplementary_only": len(
                supplementary_only
            ),
            "ambiguous_only": len(
                ambiguous_only
            ),
            "no_explicit_source_support": len(
                no_explicit_support
            ),
            "additional_narrative_codes": len(
                additional
            ),
            "concise_missing_codes": len(
                concise_missing
            ),
            "expanded_missing_codes": len(
                expanded_missing
            ),
            "records_with_source_gap": int(
                bool(no_explicit_support)
            ),
            "records_with_ambiguity": int(
                bool(ambiguous_only)
            ),
            "records_with_additional_codes": int(
                bool(additional)
            ),
            "records_with_concise_gap": int(
                bool(concise_missing)
            ),
            "records_with_expanded_gap": int(
                bool(expanded_missing)
            ),
            "narrative_exact_match": int(
                gold == narrative_codes
            )
        }

        totals.update(counts)
        family_stats[family].update(counts)

        record_rows.append({
            "note_id": nid,
            "family": family,
            **counts
        })

        for code in sorted(gold):

            if code in supported:
                status = "NARRATIVE_SUPPORTED"

            elif code in supplementary_only:
                status = "SUPPLEMENTARY_ONLY"

            elif code in ambiguous_only:
                status = "AMBIGUOUS_ONLY"

            else:
                status = "NO_EXPLICIT_SUPPORT"

            code_stats[code]["annotations"] += 1
            code_stats[code][status] += 1

            code_stats[code][
                "concise_missing"
            ] += int(code in concise_missing)

            code_stats[code][
                "expanded_missing"
            ] += int(code in expanded_missing)

            annotation_rows.append({
                "note_id": nid,
                "family": family,
                "diagnosis_code": code,
                "source_support_status": status,
                "narrative_match": (
                    code in narrative_codes
                ),
                "complaint_match": (
                    code in complaint["codes"]
                ),
                "findings_match": (
                    code in findings["codes"]
                ),
                "concise_summary_match": (
                    code in concise["codes"]
                ),
                "expanded_summary_match": (
                    code in expanded["codes"]
                )
            })

        for code in sorted(additional):

            additional_rows.append({
                "note_id": nid,
                "family": family,
                "diagnosis_code": code,
                "matched_terms": " | ".join(
                    sorted(
                        narrative["terms"]
                        & code_terms[code]
                    )
                )
            })

        if index % 2000 == 0:
            print(
                f"Processed {index:,}/20,000"
            )

require(
    len(seen_ids) == 20000,
    "Unexpected record count"
)

require(
    len(family_stats) == 10
    and all(
        s["records"] == 2000
        for s in family_stats.values()
    ),
    "Unexpected family distribution"
)

require(
    len(annotation_rows)
    == totals["diagnosis_annotations"],
    "Annotation count mismatch"
)

require(
    len(additional_rows)
    == totals["additional_narrative_codes"],
    "Additional code count mismatch"
)

require(
    totals["diagnosis_annotations"] == sum(
        totals[k] for k in [
            "narrative_supported",
            "supplementary_only",
            "ambiguous_only",
            "no_explicit_source_support"
        ]
    ),
    "Overall support count mismatch"
)

write_csv(
    "diagnosis_record_evidence_PRIVATE.csv",
    record_rows,
    ["note_id", "family"] + list(counts)
)

write_csv(
    "diagnosis_annotation_evidence_PRIVATE.csv",
    annotation_rows,
    [
        "note_id", "family", "diagnosis_code",
        "source_support_status",
        "narrative_match", "complaint_match",
        "findings_match", "concise_summary_match",
        "expanded_summary_match"
    ]
)

write_csv(
    "additional_narrative_diagnoses_PRIVATE.csv",
    additional_rows,
    [
        "note_id", "family",
        "diagnosis_code", "matched_terms"
    ]
)

write_csv(
    "diagnosis_family_summary.csv",
    [
        {
            "family": family,
            **{
                key: stats[key]
                for key in counts
            }
        }
        for family, stats
        in sorted(family_stats.items())
    ],
    ["family"] + list(counts)
)

code_fields = [
    "annotations",
    "NARRATIVE_SUPPORTED",
    "SUPPLEMENTARY_ONLY",
    "AMBIGUOUS_ONLY",
    "NO_EXPLICIT_SUPPORT",
    "concise_missing",
    "expanded_missing"
]

write_csv(
    "diagnosis_code_summary.csv",
    [
        {
            "diagnosis_code": code,
            **{
                key: code_stats[code][key]
                for key in code_fields
            }
        }
        for code in sorted(code_terms)
    ],
    ["diagnosis_code"] + code_fields
)

write_csv(
    "ambiguous_diagnosis_terms.csv",
    [
        {
            "term": term,
            "codes": " | ".join(codes),
            "code_count": len(codes)
        }
        for term, codes
        in sorted(ambiguous_terms.items())
    ],
    ["term", "codes", "code_count"]
)

denominator = totals[
    "diagnosis_annotations"
]

audit = {
    "milestone": "v2.13A.2",
    "execution_completed": True,
    "dataset_sha256": sha(DATASET),
    "codebook_sha256": codebook_sha,
    "records_checked": len(seen_ids),
    "scenario_families": len(family_stats),
    "diagnosis_codes": len(code_terms),
    "unique_lexical_terms": len(term_codes),
    "ambiguous_lexical_terms": len(
        ambiguous_terms
    ),
    "counts": dict(totals),
    "narrative_support_percent": (
        100 * totals["narrative_supported"]
        / denominator
    ),
    "combined_source_support_percent": (
        100 * (
            totals["narrative_supported"]
            + totals["supplementary_only"]
        ) / denominator
    ),
    "no_explicit_source_support_percent": (
        100 * totals[
            "no_explicit_source_support"
        ] / denominator
    ),
    "narrative_exact_match_percent": (
        100 * totals["narrative_exact_match"]
        / len(seen_ids)
    ),
    "clinical_correctness_assessed": False,
    "negation_detection_performed": False,
    "semantic_entailment_assessed": False,
    "clinical_review_results_used": False,
    "dataset_modified": False,
    "independent_verification_pending": True
}

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset changed during execution"
)

require(
    sha(CODEBOOK) == codebook_sha,
    "Codebook changed during execution"
)

(
    OUT / "diagnosis_evidence_audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Diagnosis evidence screening: COMPLETED")
