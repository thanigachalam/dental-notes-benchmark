import csv
import os
import re
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

DATASET = Path(os.environ["DATASET"])
OUT = Path("outputs/v213a4")
OUT.mkdir(parents=True, exist_ok=True)

EXPECTED_SHA = (
    "038f98a264c3cf7a833ea63733b3f2ef"
    "03604ca9a78b76672a109f0927913f35"
)

PERMANENT = {str(i) for i in range(1, 33)}
PRIMARY = set("ABCDEFGHIJKLMNOPQRST")
VALID_TEETH = PERMANENT | PRIMARY

OBSERVED_SURFACES = {
    "facial",
    "implant_site",
    "O",
    "root",
    "D",
    "full_coverage",
    "B",
    "M",
    "L",
    "C"
}

REQUIRED_FIELDS = {
    "tooth_number",
    "surfaces",
    "findings",
    "prior_restorations",
    "procedures_here"
}

TOOTH_PATTERN = re.compile(
    r"(?<!\w)(?:#\s*|\btooth\s+(?:number\s+)?)"
    r"(\d{1,3}|[A-T])\b",
    re.IGNORECASE
)

PROCEDURE_CODEBOOK = Path(
    "../codebooks/"
    "internal_procedure_code_definitions_v21.csv"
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

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset checksum mismatch"
)

codebook_sha = sha(PROCEDURE_CODEBOOK)

with PROCEDURE_CODEBOOK.open(
    encoding="utf-8-sig", newline=""
) as f:
    procedure_bases = {
        row["procedure_code"]
        for row in csv.DictReader(f)
    }

require(
    len(procedure_bases) == 31,
    "Unexpected procedure codebook size"
)

totals = Counter()
family_stats = defaultdict(Counter)
issue_counts = Counter()
issue_family_counts = Counter()

issues = []
record_rows = []
tooth_rows = []
additional_rows = []

seen_ids = set()

def add_issue(
    nid, family, tooth,
    code, classification, detail
):
    issues.append({
        "note_id": nid,
        "family": family,
        "tooth_number": tooth,
        "issue_code": code,
        "classification": classification,
        "detail": detail
    })

    issue_counts[code] += 1
    issue_family_counts[
        (family, code, classification)
    ] += 1

def normalize_tooth(value):
    if isinstance(value, bool):
        return ""
    if not isinstance(value, (str, int)):
        return ""
    return str(value).strip().upper()

def expected_finding_code(code):
    return "F_" + code.replace(".", "_")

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

        age = r["patient_age_group"]

        before = len(issues)

        counts = Counter()
        counts["records"] = 1

        procedure_map = {
            p["procedure_code"]: p
            for p in r["procedures"]
        }

        diagnosis_codes = {
            d["diagnosis_code"]
            for d in r["diagnoses"]
        }

        expected_findings = {
            expected_finding_code(code)
            for code in diagnosis_codes
        }

        narrative_teeth = {
            normalize_tooth(m.group(1))
            for m in TOOTH_PATTERN.finditer(
                r["input_note"]
            )
        }

        structured_teeth = set()
        linked_procedures = set()

        counts["procedure_codes"] = len(
            procedure_map
        )

        for position, tooth in enumerate(
            r["tooth_level"], 1
        ):

            counts["tooth_annotations"] += 1

            require(
                isinstance(tooth, dict),
                f"Invalid tooth object: {nid}"
            )

            tid = normalize_tooth(
                tooth.get("tooth_number")
            )

            tooth_before = len(issues)

            missing = (
                REQUIRED_FIELDS - set(tooth)
            )

            for field in sorted(missing):
                add_issue(
                    nid, family, tid,
                    "MISSING_TOOTH_FIELD",
                    "STRUCTURAL",
                    field
                )

            if tid not in VALID_TEETH:
                add_issue(
                    nid, family, tid,
                    "INVALID_TOOTH_IDENTIFIER",
                    "STRUCTURAL",
                    repr(tooth.get("tooth_number"))
                )

            if tid in structured_teeth:
                add_issue(
                    nid, family, tid,
                    "DUPLICATE_TOOTH_IDENTIFIER",
                    "STRUCTURAL",
                    tid
                )

            structured_teeth.add(tid)

            if tid in PERMANENT:
                counts[
                    "permanent_tooth_annotations"
                ] += 1

            elif tid in PRIMARY:
                counts[
                    "primary_tooth_annotations"
                ] += 1

                if age != "child":
                    add_issue(
                        nid, family, tid,
                        "PRIMARY_TOOTH_NONCHILD",
                        "REVIEW_INDICATOR",
                        age
                    )

            if age == "child" and tid in PERMANENT:
                counts[
                    "child_permanent_annotations"
                ] += 1

            surfaces = tooth.get("surfaces")

            if not isinstance(surfaces, list):
                add_issue(
                    nid, family, tid,
                    "INVALID_SURFACE_CONTAINER",
                    "STRUCTURAL",
                    type(surfaces).__name__
                )
                surfaces = []

            for surface in surfaces:

                if (
                    not isinstance(surface, str)
                    or surface not in OBSERVED_SURFACES
                ):
                    add_issue(
                        nid, family, tid,
                        "UNRECOGNIZED_SURFACE",
                        "REVIEW_INDICATOR",
                        repr(surface)
                    )

            if len(surfaces) != len({
                repr(s) for s in surfaces
            }):
                add_issue(
                    nid, family, tid,
                    "DUPLICATE_SURFACE",
                    "STRUCTURAL",
                    repr(surfaces)
                )

            findings = tooth.get("findings")

            if not isinstance(findings, list):
                add_issue(
                    nid, family, tid,
                    "INVALID_FINDINGS_CONTAINER",
                    "STRUCTURAL",
                    type(findings).__name__
                )
                findings = []

            for finding in findings:

                counts["finding_annotations"] += 1

                if not isinstance(finding, dict):
                    add_issue(
                        nid, family, tid,
                        "INVALID_FINDING_OBJECT",
                        "STRUCTURAL",
                        repr(finding)
                    )
                    continue

                finding_code = finding.get(
                    "finding_code"
                )

                finding_text = finding.get(
                    "finding_text"
                )

                if (
                    not isinstance(finding_code, str)
                    or not finding_code.strip()
                    or not isinstance(finding_text, str)
                    or not finding_text.strip()
                ):
                    add_issue(
                        nid, family, tid,
                        "INVALID_FINDING_FIELDS",
                        "STRUCTURAL",
                        repr(finding)
                    )

                elif finding_code not in expected_findings:
                    counts[
                        "finding_codes_without_direct_dx_mapping"
                    ] += 1

                    add_issue(
                        nid, family, tid,
                        "FINDING_DX_MAPPING_DIFFERENCE",
                        "REVIEW_INDICATOR",
                        finding_code
                    )

                else:
                    counts[
                        "finding_codes_with_direct_dx_mapping"
                    ] += 1

            prior = tooth.get(
                "prior_restorations"
            )

            if not isinstance(prior, list):
                add_issue(
                    nid, family, tid,
                    "INVALID_PRIOR_RESTORATIONS",
                    "STRUCTURAL",
                    type(prior).__name__
                )

            links = tooth.get("procedures_here")

            if not isinstance(links, list):
                add_issue(
                    nid, family, tid,
                    "INVALID_PROCEDURE_LINK_CONTAINER",
                    "STRUCTURAL",
                    type(links).__name__
                )
                links = []

            if not links:
                counts[
                    "tooth_annotations_without_links"
                ] += 1

            seen_links = set()

            for link in links:

                counts["procedure_links"] += 1

                if not isinstance(link, str):
                    add_issue(
                        nid, family, tid,
                        "INVALID_PROCEDURE_LINK",
                        "STRUCTURAL",
                        repr(link)
                    )
                    continue

                if link in seen_links:
                    add_issue(
                        nid, family, tid,
                        "DUPLICATE_PROCEDURE_LINK",
                        "STRUCTURAL",
                        link
                    )

                seen_links.add(link)

                if link not in procedure_map:
                    add_issue(
                        nid, family, tid,
                        "UNRESOLVED_PROCEDURE_REFERENCE",
                        "STRUCTURAL",
                        link
                    )
                    continue

                counts[
                    "resolved_procedure_links"
                ] += 1

                linked_procedures.add(link)

                p = procedure_map[link]
                base = p["procedure_code_base"]

                if base not in procedure_bases:
                    add_issue(
                        nid, family, tid,
                        "UNKNOWN_PROCEDURE_BASE",
                        "STRUCTURAL",
                        base
                    )

                if link == base:
                    counts[
                        "unsuffixed_procedure_links"
                    ] += 1

                elif link.startswith(base + "_"):

                    counts[
                        "tooth_specific_procedure_links"
                    ] += 1

                    suffix = link[len(base) + 1:]

                    if normalize_tooth(suffix) != tid:
                        add_issue(
                            nid, family, tid,
                            "PROCEDURE_TOOTH_SUFFIX_MISMATCH",
                            "REVIEW_INDICATOR",
                            link
                        )
                    else:
                        counts[
                            "matching_tooth_suffix_links"
                        ] += 1

                else:
                    add_issue(
                        nid, family, tid,
                        "UNRECOGNIZED_PROCEDURE_CODE_FORMAT",
                        "STRUCTURAL",
                        link
                    )

            explicit_match = (
                tid in narrative_teeth
            )

            if explicit_match:
                counts[
                    "tooth_annotations_with_narrative_match"
                ] += 1

            else:
                counts[
                    "tooth_annotations_without_narrative_match"
                ] += 1

                additional_rows.append({
                    "note_id": nid,
                    "family": family,
                    "age_group": age,
                    "tooth_number": tid,
                    "tooth_position": position,
                    "narrative_teeth": "|".join(
                        sorted(narrative_teeth)
                    ),
                    "finding_count": len(findings),
                    "procedure_link_count": len(links)
                })

            tooth_rows.append({
                "note_id": nid,
                "family": family,
                "age_group": age,
                "tooth_number": tid,
                "tooth_position": position,
                "narrative_match": explicit_match,
                "surface_count": len(surfaces),
                "finding_count": len(findings),
                "procedure_link_count": len(links),
                "screening_flags": (
                    len(issues) - tooth_before
                )
            })

        unlinked = (
            set(procedure_map)
            - linked_procedures
        )

        counts["linked_unique_procedure_codes"] = (
            len(linked_procedures)
        )

        counts["unlinked_unique_procedure_codes"] = (
            len(unlinked)
        )

        counts["records_with_unlinked_procedures"] = (
            int(bool(unlinked))
        )

        counts["narrative_exact_tooth_set_match"] = (
            int(structured_teeth == narrative_teeth)
        )

        counts["additional_narrative_tooth_ids"] = (
            len(narrative_teeth - structured_teeth)
        )

        counts["records_with_additional_structured_teeth"] = (
            int(bool(structured_teeth - narrative_teeth))
        )

        current_issues = issues[before:]

        counts["structural_flags"] = sum(
            x["classification"] == "STRUCTURAL"
            for x in current_issues
        )

        counts["review_indicators"] = sum(
            x["classification"] == "REVIEW_INDICATOR"
            for x in current_issues
        )

        counts["records_with_structural_flags"] = int(
            counts["structural_flags"] > 0
        )

        counts["records_with_review_indicators"] = int(
            counts["review_indicators"] > 0
        )

        totals.update(counts)
        family_stats[family].update(counts)

        record_rows.append({
            "note_id": nid,
            "family": family,
            "age_group": age,
            **dict(counts)
        })

        if index % 2000 == 0:
            print(f"Processed {index:,}/20,000")

require(
    len(seen_ids) == 20000,
    "Unexpected dataset size"
)

require(
    totals["tooth_annotations"] == 21605,
    "Unexpected tooth annotation count"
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
    len(tooth_rows) == 21605,
    "Tooth detail count mismatch"
)

require(
    len(additional_rows)
    == totals[
        "tooth_annotations_without_narrative_match"
    ],
    "Additional tooth count mismatch"
)

require(
    totals["structural_flags"]
    + totals["review_indicators"]
    == len(issues),
    "Issue reconciliation failed"
)

require(
    totals["linked_unique_procedure_codes"]
    + totals["unlinked_unique_procedure_codes"]
    == totals["procedure_codes"],
    "Procedure linkage reconciliation failed"
)

metric_fields = sorted(totals)

write_csv(
    "tooth_record_consistency_PRIVATE.csv",
    record_rows,
    ["note_id", "family", "age_group"]
    + metric_fields
)

write_csv(
    "tooth_annotation_consistency_PRIVATE.csv",
    tooth_rows,
    list(tooth_rows[0])
)

write_csv(
    "tooth_consistency_issues_PRIVATE.csv",
    issues,
    [
        "note_id", "family", "tooth_number",
        "issue_code", "classification", "detail"
    ]
)

write_csv(
    "additional_structured_teeth_PRIVATE.csv",
    additional_rows,
    [
        "note_id", "family", "age_group",
        "tooth_number", "tooth_position",
        "narrative_teeth", "finding_count",
        "procedure_link_count"
    ]
)

write_csv(
    "tooth_family_consistency_summary.csv",
    [
        {
            "family": family,
            **{
                k: counts[k]
                for k in metric_fields
            }
        }
        for family, counts
        in sorted(family_stats.items())
    ],
    ["family"] + metric_fields
)

write_csv(
    "tooth_family_issue_distribution.csv",
    [
        {
            "family": family,
            "issue_code": code,
            "classification": classification,
            "occurrences": count
        }
        for (
            family, code, classification
        ), count in sorted(
            issue_family_counts.items()
        )
    ],
    [
        "family", "issue_code",
        "classification", "occurrences"
    ]
)

def percent(numerator, denominator):
    if not denominator:
        return None
    return 100 * numerator / denominator

audit = {
    "milestone": "v2.13A.4",
    "execution_completed": True,
    "dataset_sha256": sha(DATASET),
    "procedure_codebook_sha256": codebook_sha,
    "records_checked": len(seen_ids),
    "scenario_families": len(family_stats),
    "counts": dict(totals),
    "issue_distribution": dict(issue_counts),
    "narrative_tooth_coverage_percent": percent(
        totals[
            "tooth_annotations_with_narrative_match"
        ],
        totals["tooth_annotations"]
    ),
    "resolved_procedure_link_percent": percent(
        totals["resolved_procedure_links"],
        totals["procedure_links"]
    ),
    "unique_procedure_linkage_percent": percent(
        totals["linked_unique_procedure_codes"],
        totals["procedure_codes"]
    ),
    "exact_narrative_tooth_set_percent": percent(
        totals["narrative_exact_tooth_set_match"],
        totals["records"]
    ),
    "prior_v29_expected_additional_teeth": 1605,
    "prior_v29_count_reconciled": (
        totals[
            "tooth_annotations_without_narrative_match"
        ] == 1605
    ),
    "surface_vocabulary_source":
        "observed_dataset_profile",
    "finding_mapping_policy":
        "F_prefix_and_ICD_decimal_replacement",
    "age_compatibility_clinically_verified": False,
    "procedure_link_completeness_required": False,
    "clinical_correctness_assessed": False,
    "clinical_review_results_used": False,
    "independent_verification_pending": True,
    "dataset_modified": False
}

require(
    sha(DATASET) == EXPECTED_SHA,
    "Dataset changed during execution"
)

require(
    sha(PROCEDURE_CODEBOOK) == codebook_sha,
    "Codebook changed during execution"
)

(
    OUT / "tooth_clinical_consistency_audit.json"
).write_text(
    json.dumps(audit, indent=2) + "\n",
    encoding="utf-8"
)

print(json.dumps(audit, indent=2))
print("Tooth clinical consistency audit: COMPLETED")
