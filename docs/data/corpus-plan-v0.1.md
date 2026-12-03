# ForgeMind Core v0.1 — governed corpus plan

Status: source research and acquisition plan; no production corpus has been downloaded or approved yet.

## Objective

Build a compact, high-signal corpus for an 11.07M-parameter Native decoder-only model. The first corpus should prioritize English and Bengali, while preserving the 12-language roadmap. Quality, provenance, and token counts must be measured before language weights or training duration are fixed.

A dataset being public or downloadable does not automatically make it suitable for commercial training. Every source must pass the repository's manifest policy and a source-specific license/provenance review.

## Candidate sources

| Source | Language / use | Publicly stated license evidence | Decision |
|---|---|---|---|
| AI4Bharat IndicCorpV2 | Bengali and other Indic-language pretraining text | Dataset card says datasets created in the work are CC0; Hub metadata currently does not expose a license tag | Candidate; hold until card, paper, source provenance and license statement are pinned and reviewed |
| HuggingFaceFW FineWeb-Edu | English educational web text | ODC-By 1.0; Common Crawl terms also apply | Candidate; not accepted by current production allowlist |
| HuggingFaceTB SmolLM-Corpus / Cosmopedia v2 | English educational synthetic text | Hub card declares ODC-By | Candidate; not accepted by current production allowlist |
| ForgeMind-authored synthetic examples | English and Bengali instruction, reasoning, arithmetic, code explanations and safety examples | Original ForgeMind-authored text; each record gets explicit CC0-1.0 provenance only if the project intentionally releases it under CC0 | Can be authored and tested in-repository; synthetic examples must not be represented as verified factual knowledge |

Sources are intentionally candidates, not approvals. Re-check the source card and upstream terms at acquisition time, pin immutable revisions, retain attribution, and record file hashes. Do not silently reinterpret ODC-By as CC-BY or CC0.

## Dataset creation: what ForgeMind can create itself

ForgeMind can create:
- deterministic synthetic training examples for format, instruction following, simple reasoning patterns, code-reading exercises, and bilingual language practice;
- source adapters and filtering/deduplication pipelines;
- provenance manifests, hashes, language/domain statistics, and train/validation/test splits;
- human-review queues and quality reports.

ForgeMind cannot create factual ground truth merely by generating text. Synthetic data can reproduce errors and should be used as a bounded supplement, not the sole pretraining corpus. No external teacher-model API will be used under the Free-Only policy.

## Required acquisition pipeline

1. Resolve each dataset revision to an immutable commit/revision.
2. Record dataset card URL, upstream source, license text/evidence, attribution, collection date and source checksum.
3. Stream or download only bounded subsets into ephemeral Kaggle/Colab storage; never commit large corpus files to Git.
4. Detect language, remove empty/boilerplate records, normalize Unicode without destroying Bengali conjuncts/diacritics, and deduplicate by normalized content hash.
5. Run privacy/PII and safety screening; quarantine uncertain records rather than guessing.
6. Measure per-language characters, bytes, documents, estimated tokens, duplicate rate, quality samples and domain distribution.
7. Create deterministic disjoint train/validation/test splits; save exact source revisions and manifest hashes.
8. Approve the corpus only when every emitted record passes the license and review policy.

## Important implementation constraint

The current manifest allowlist accepts CC0-1.0 and CC-BY-4.0 only. ODC-By sources remain blocked until the project explicitly reviews and updates the policy and attribution implementation. The pipeline must fail closed.

## First milestone

Prepare a small, auditable English+Bengali corpus sample and publish its machine-readable report before deciding the final tokenizer vocabulary, language balance, or training token budget. No production corpus is currently approved.
