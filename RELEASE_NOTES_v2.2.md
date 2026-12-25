# Release notes — v2.2 (R2 benchmark evaluation)

**Status:** Release candidate; technical evaluation completed. Public package inventory and integrity verification are pending.

**Dataset:** Synthetic Dental Clinical Notes Dataset for Dental NLP Benchmarking (SDCN-DNLP), dataset version v2.1. This is an evaluation-software release, not a new dataset release.

**Dataset DOI:** https://doi.org/10.21227/tt32-vp70

## What's new

- Added the separate `dental_nlp_benchmark_evaluation2/` evaluation pipeline while retaining the historical R1 evaluation.
- Added five rotating scenario-family-disjoint partitions, each with 12,000 training, 4,000 validation and 4,000 test records. Each of the ten scenario families appears in a test partition once.
- Added an alias-aware terminology-masked evaluation alongside the original input variant. The underlying 20,000-record dataset remains unchanged.
- Extended evaluation to majority, open-vocabulary codebook matching, TF-IDF logistic regression and linear SVM baselines, alongside fine-tuned Bio_ClinicalBERT.
- Completed 60 Bio_ClinicalBERT runs across five partitions, two prediction tasks, two input variants and three training seeds (42, 123 and 2026).
- Independently reconciled 240,000 test prediction records across those 60 runs, with zero metric mismatches in the recorded audit.
- Added visit-type classification, explicit tooth-number extraction and lexical summarization reference baselines.
- Added aggregate results, partition/seed variability summaries and publication figure generation.

## Reference technical results

Mean full-codebook test micro-F1, averaged over the 15 applicable Bio_ClinicalBERT runs per task and input variant:

| Task | Original input | Alias-aware masked input |
| --- | ---: | ---: |
| Diagnosis prediction | 0.241790 | 0.075197 |
| Internal procedure-code prediction | 0.145884 | 0.121947 |

These results characterize performance under scenario-family-disjoint evaluation. They are distinct from the historical record-level and source-prompt-ID-disjoint macro-F1 results in the R1 evaluation. Learned classifiers are restricted to training-supported labels, whereas codebook matching uses an open vocabulary. Masking can remove clinically informative terminology; it is not proof that all possible shortcuts have been eliminated.

The historical TF-IDF internal procedure-code macro-F1 values are retained at 1.00000 (record-level split) and 0.90323 (source-prompt-ID-disjoint split).

## Distribution and reproducibility

IEEE DataPort hosts the complete dataset and supporting scripts and documentation. GitHub hosts supporting codebooks, scripts and documentation; the dataset records are distributed exclusively through IEEE DataPort.

The intended GitHub release contains evaluation source code, configurations, dependency requirements, runbooks, unit tests, selected aggregate results, publication figures and public reproducibility checks. Only artifacts actually included in the final package should appear in its release-file checksum manifest. Expected source dataset and derived-input hashes can be documented separately for local reproducibility.

Raw dataset records, derived masked note corpora, private review workbooks, record-level private prediction archives, model weights/checkpoints, virtual environments and internal execution logs are excluded from the public GitHub package.

## Scope and limitations

- The underlying dataset, generator outputs and existing R1 reference results are unchanged by this evaluation release.
- The benchmarks concern synthetic English-language notes and bounded diagnosis and internal procedure label sets. They do not establish external clinical generalization or readiness for clinical deployment.
- The historical clinician assessment remains separate from the computational benchmarks. No completed new clinical adjudication or clinical-validation result is claimed by this release candidate.

## Prior release

The v2.1 release notes remain available as the historical dataset and evaluation release record: [RELEASE_NOTES_v2.1.md](RELEASE_NOTES_v2.1.md).

## Final release checks

Before tagging v2.2, verify the sanitized package against its public file inventory, confirm the aggregate results and reproducibility instructions match the final manuscript, generate checksums for the included files, and verify that the DataPort and GitHub distribution descriptions remain accurate.
