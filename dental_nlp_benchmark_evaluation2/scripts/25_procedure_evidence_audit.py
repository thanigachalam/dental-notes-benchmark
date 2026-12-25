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
    "internal_procedure_code_definitions_v21.csv"
)

OUT = Path("outputs/v213a3")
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

def normalize(text):
    return " ".join(
        str(text or "").casefold().split()
    )

def write_csv(name, rows, fields):
    with (OUT / name).open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(rows)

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
code_categories = {}

for row in codebook:

    code = row["procedure_code"].strip()
    term = normalize(row["procedure_text"])

    require(
        bool(code) and bool(term),
        "Empty procedure codebook entry"
    )

    code_terms[code].add(term)
    term_codes[term].add(code)

    code_categories[code] = row[
        "procedure_category"
    ]

require(
    len(code_terms) == 31,
    "Unexpected procedure code count"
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

    codes = set()
    ambiguous = set()
    terms = set()

    for _, _, term in accepted:

        terms.add(term)
        mapped = term_codes[term]

        if len(mapped) == 1:
            codes.update(mapped)
        else:
            ambiguous.update(mapped)

    return {
        "codes": codes,
        "ambiguous_codes": ambiguous,
        "terms": terms
    }

totals = Counter()
family_stats = defaultdict(Counter)
code_stats = defaultdict(Counter)
status_stats = defaultdict(Counter)
category_stats = defaultdict(Counter)

record_rows = []
annotation_rows = []
additional_rows = []

seen_ids = set()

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
            p["procedure_code_base"]
            for p in r["procedures"]
        }

        require(
            bool(gold)
            and gold <= set(code_terms),
            f"Invalid procedure annotations: {nid}"
        )

        evidence_status = json.dumps(
            r.get("procedure_evidence_status"),
            ensure_ascii=False,
            sort_keys=True
        )

        narrative = extract(r["input_note"])
        complaint = extract(r["chief_complaint"])
        findings = extract(r["findings_text"])

        concise = extract(r["summary_SOAP"])
        expanded = extract(r["llm_summary_note"])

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
            "Support reconciliation failed"
        )

        counts = {
            "records": 1,
            "procedure_annotations": len(gold),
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
        status_stats[evidence_status].update(counts)

        record_rows.append({
            "note_id": nid,
            "family": family,
            "procedure_evidence_status": (
                evidence_status
            ),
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

            category = code_categories[code]

            annotation_counts = {
                "annotations": 1,
                status: 1,
                "concise_missing": int(
                    code in concise_missing
                ),
                "expanded_missing": int(
                    code in expanded_missing
                )
            }

            code_stats[code].update(
                annotation_counts
            )

            category_stats[category].update(
                annotation_counts
            )

            annotation_rows.append({
                "note_id": nid,
                "family": family,
                "procedure_code": code,
                "procedure_category": category,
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
                "procedure_code": code,
                "procedure_category": (
                    code_categories[code]
                ),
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
    == totals["procedure_annotations"],
    "Annotation count mismatch"
)

require(
    len(additional_rows)
    == totals["additional_narrative_codes"],
    "Additional code count mismatch"
)

require(
    totals["procedure_annotations"] == sum(
        totals[k] for k in [
            "narrative_supported",
            "supplementary_only",
            "ambiguous_only",
            "no_explicit_source_support"
        ]
    ),
    "Overall support reconciliation failed"
)

write_csv(
    "procedure_record_evidence_PRIVATE.csv",
    record_rows,
    [
        "note_id",
        "family",
        "procedure_evidence_status"
    ] + list(counts)
)

write_csv(
    "procedure_annotation_evidence_PRIVATE.csv",
    annotation_rows,
    [
        "note_id",
        "family",
        "procedure_code",
        "procedure_category",
        "source_support_status",
        "narrative_match",
        "complaint_match",
        "findings_match",
        "concise_summary_match",
        "expanded_summary_match"
    ]
)

write_csv(
    "additional_narrative_procedures_PRIVATE.csv",
    additional_rows,
    [
        "note_id",
        "family",
        "procedure_code",
        "procedure_category",
        "matched_terms"
    ]
)

def write_group_summary(
    filename, group_name, groups, fields
):
    write_csv(
        filename,
        [
            {
                group_name: group,
                **{
                    key: stats[key]
                    for key in fields
                }
            }
            for group, stats
            in sorted(groups.items())
        ],
        [group_name] + fields
    )

write_group_summary(
    "procedure_family_summary.csv",
    "family",
    family_stats,
    list(counts)
)

write_group_summary(
    "procedure_evidence_status_summary.csv",
    "procedure_evidence_status",
    status_stats,
    list(counts)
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

for code in code_terms:
    code_stats[code]

write_group_summary(
    "procedure_code_summary.csv",
    "procedure_code",
    code_stats,
    code_fields
)

write_group_summary(
    "procedure_category_summary.csv",
    "procedure_category",
    category_stats,
    code_fields
)

write_csv(
    "ambiguous_procedure_terms.csv",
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
    "procedure_annotations"
]

audit = {
    "milestone": "v2.13A.3",
    "execution_completed": True,
    "dataset_sha256": sha(DATASET),
    "codebook_sha256": codebook_sha,
    "records_checked": len(seen_ids),
    "scenario_families": len(family_stats),
    "procedure_codes": len(code_terms),
    "procedure_categories": len(category_stats),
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
    "concise_summary_coverage_percent": (
        100 * (
            denominator
            - totals["concise_missing_codes"]
        ) / denominator
    ),
    "expanded_summary_coverage_percent": (
        100 * (
            denominator
            - totals["expanded_missing_codes"]
        ) / denominator
    ),
    "narrative_exact_match_percent": (
        100 * totals["narrative_exact_match"]
        / len(seen_ids)
    ),
    "procedure_evidence_status_distribution": {
        status: stats["records"]
        for status, stats
        in sorted(status_stats.items())
    },
    "procedure_completion_verified": False,
    "negation_detection_performed": False,
    "semantic_entailment_assessed": False,
    "clinical_correctness_assessed": False,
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
    OUT / "procedure_evidence_audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Procedure evidence screening: COMPLETED")
