# ForgeMind Core v0.1 — Technical Design Specification

- **Project:** ForgeMind AI
- **Status:** Draft for user review
- **Version:** 0.1
- **Date:** 2026-12-01
- **Repository:** https://github.com/tasnimamin38/forgemind
- **Decision baseline:** The original ForgeMind design approved by the project owner. External example plans are not architectural authority.

## 1. Purpose

ForgeMind is an independent, hybrid model-development project. It will develop its own model architecture, tokenizer/data pipeline, training system, evaluation framework, and inference path, while retaining the ability to integrate compatible open-weight foundation and specialist models.

The long-term ambition is broad, multilingual, multi-domain capability. This document does not claim that a small first model will provide expert-level capability or general intelligence. Core v0.1 is an engineering milestone: prove that ForgeMind can prepare licensed data, train a small native language model from random initialization, save and reload its own weights, evaluate it reproducibly, and expose a usable inference interface.

## 2. Approved project decisions

The following are treated as approved constraints:

1. **Hybrid development strategy:** build ForgeMind-owned technology and native weights; use third-party open-weight models only as separately identified, license-checked components.
2. **Dual tracks:** (a) ForgeMind Native, trained from random initialization; and (b) ForgeMind Hybrid, integrating compatible foundation/specialist models. The tracks progress in parallel, but the first milestone must include a genuinely trained Native model.
3. **Multi-domain direction:** general language capability, coding, reasoning, and research are initial evaluation domains; additional specialist domains can be added incrementally.
4. **Fusion direction:** Transformer foundation, future native MoE, specialist models, distillation/selective fusion, and agentic routing/orchestration. Components must remain modular and measurable.
5. **Multilingual priority:** initial target languages are English, Bengali, Arabic, Hindi, Chinese, Spanish, French, German, Japanese, Korean, Portuguese, and Russian. Language quality must be measured separately rather than inferred from multilingual text generation alone.
6. **Commercial licensing discipline:** independently verify the licenses and terms for model code, weights, tokenizers, datasets, and dependencies. Record provenance and attribution. Exclude unclear or incompatible assets from production training.
7. **Free-first compute:** no paid API, GPU, cloud service, or runtime without explicit owner approval. If free compute is inadequate, reduce the experiment scope or pause; do not silently incur cost.
8. **Technical criticism:** claims must be supported by reproducible tests and benchmarks. Do not claim expert capability, production readiness, or AGI without evidence.

## 3. Core v0.1 objectives

### Must deliver

- A reproducible, project-owned tokenizer training and serialization pipeline.
- A data ingestion and preparation pipeline with provenance and license metadata.
- A small decoder-only Transformer implementation owned by ForgeMind.
- A Native model initialized from random weights and trained on permitted data.
- Checkpoint save/load and a documented resume path.
- A basic inference interface for the trained native checkpoint.
- A Hybrid integration boundary that does not couple the native model to a specific vendor or provider.
- A multilingual evaluation harness for the 12 target languages, with per-language reporting.
- Automated unit/integration tests and reproducible experiment metadata.

### Explicitly not promised by v0.1

- Expert-level reasoning, coding, research, or professional advice.
- Competitive performance against large commercial or frontier models.
- Complete coverage or equal quality across all 12 languages.
- Training a large foundation model on consumer hardware.
- Production-grade multi-tenant serving, a full agent platform, or autonomous tool execution.
- Full MoE training, distillation, or model fusion before the dense native baseline is measured. These remain planned extensions in the broader architecture.

## 4. Native model scope

### 4.1 Initial size

The first Native model target is **8–15 million parameters**. This is a target range, not a guarantee that every configuration in the range will fit every available machine.

The exact parameter count and model configuration must be calculated from the actual vocabulary size, embedding strategy, layer count, hidden width, attention heads, feed-forward width, and whether embeddings are tied. The implementation must report the exact count rather than rely on a hand-written estimate.

### 4.2 Architecture

- Decoder-only Transformer language model.
- Causal self-attention and autoregressive next-token prediction.
- Explicit, tested tensor-shape and sequence-length contracts.
- Configurable model dimensions; avoid hard-coding one experiment into the architecture.
- Native model weights must be initialized by ForgeMind and trained by the ForgeMind training pipeline.
- Keep interfaces clean enough to add later MoE layers and specialist routing without pretending they are implemented in v0.1.

Architecture details such as normalization type, positional encoding, activation, attention implementation, and tokenizer algorithm remain implementation decisions to be justified by simplicity, correctness, licensing, and measured resource use. They are not frozen by this document.

### 4.3 Training objective

The initial objective is causal next-token language modeling. Dataset construction and model loss must agree on exactly which input token predicts which target token. Tests must catch off-by-one shifts, padding-mask errors, and accidental target leakage.

A successful training run means:
- the model was initialized from random weights;
- the optimizer updated those weights using the approved training corpus;
- training and validation losses were recorded;
- the final checkpoint can be loaded in a fresh process;
- inference from that checkpoint produces output.

A smoke test or a few optimization steps is not evidence of useful language capability. Report token exposure, wall-clock time, hardware, peak memory, training/validation curves, and known limitations.

## 5. Data and tokenizer design

### 5.1 Data governance

Every source must have a manifest entry containing, where available:
- source name and canonical location;
- collection date and method;
- exact license/terms and verification status;
- attribution requirements;
- language and content domain;
- checksum or stable content identifier;
- preprocessing and filtering steps;
- train/validation/test assignment;
- privacy, personal-data, and safety review status.

A simple boolean such as `commercial_use=true` is not sufficient evidence of rights. Unknown or ambiguous licensing means the source is excluded from commercial training until resolved.

### 5.2 Processing safeguards

The pipeline should support:
- deterministic normalization and deduplication;
- language identification with uncertainty retained;
- document-level splits to reduce leakage;
- configurable quality and safety filters;
- reproducible manifests and dataset statistics;
- rejection/quarantine reporting rather than silent data loss.

Do not assume whitespace-based word counts are meaningful for Chinese or Japanese. Report tokenizer fertility and sequence statistics using language-appropriate units or clearly label the metric as approximate.

### 5.3 Tokenizer

ForgeMind will own the tokenizer training, configuration, serialization, and loading path. The specific algorithm and vocabulary size are not fixed in this spec. Selection must consider multilingual coverage, script handling, fertility, reversibility, training/inference compatibility, and memory cost.

Required tests include encode/decode round trips where applicable, special-token behavior, Unicode and script coverage, deterministic serialization, and regression examples for all 12 target languages.

## 6. Training system and resource policy

The training engine must provide:
- deterministic configuration capture;
- explicit train/validation separation;
- optimizer and scheduler configuration;
- gradient clipping and finite-loss checks;
- periodic validation and checkpointing;
- checkpoint metadata sufficient to identify model/config/data/tokenizer versions;
- resume support, including relevant random-number generator and data-order/sampler state where supported;
- graceful interruption and clear failure reporting.

Memory and performance must be profiled on the actual available hardware. Mixed precision must be implemented only where the selected hardware and framework support it; autocast alone must not be described as converting all model parameters or optimizer state to a lower precision.

**Free-first rule:** default to local/free resources. Before any hosted compute or paid service is considered, show the user the cost, limits, and alternatives and obtain explicit approval. No API key or secret may be committed to Git.

## 7. Hybrid integration boundary

The Hybrid track is separate from the Native model. Core v0.1 should define a provider-neutral adapter contract covering:
- model identity and version;
- license/provenance reference;
- input/output message contract;
- capability metadata and limitations;
- context/token limits where known;
- device/runtime requirements;
- error and timeout behavior.

No specific third-party model is selected by this document. Each candidate must pass license review and a capability/resource evaluation before integration. The Native model must remain independently runnable without external model access.

## 8. Evaluation framework

Evaluation must report results separately by language and task. Initial categories:

- language understanding and generation;
- instruction following;
- basic reasoning;
- coding comprehension/generation;
- research-style summarization and source-faithfulness checks.

For each test set, record source, license, version, language, split, scoring method, and contamination controls. Use held-out data where possible. Include human review for a small curated sample; automatic metrics alone are insufficient.

Required report fields:
- model/checkpoint and tokenizer version;
- dataset and benchmark versions;
- per-language sample counts;
- metric definitions and scores;
- baseline/comparison method;
- runtime, hardware, and memory;
- failure examples and known limitations.

Do not combine all languages into one aggregate score without also showing per-language results. Do not describe benchmark scores as proof of general intelligence.

## 9. Inference interface

The initial inference path should support:
- loading a ForgeMind Native checkpoint and its exact tokenizer;
- autoregressive generation with configurable maximum output length;
- deterministic seed option where supported;
- clear handling of invalid inputs and incompatible checkpoint/tokenizer versions;
- a small Python API first; a network API can be added if justified without compromising the core library.

Inference must not silently fall back to a remote model. Native and Hybrid execution paths must be explicit and distinguishable.

## 10. Proposed repository structure

The structure below is a proposed starting point; it may be adjusted during implementation if the change is documented.

```text
forgemind/
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── model/
│   ├── training/
│   └── data/
├── docs/
│   ├── specs/
│   ├── architecture/
│   └── experiments/
├── src/
│   └── forgemind/
│       ├── data/
│       ├── tokenizer/
│       ├── models/
│       │   └── native/
│       ├── training/
│       ├── evaluation/
│       ├── inference/
│       └── hybrid/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── scripts/
└── experiments/
```

Generated datasets, model weights, checkpoints, credentials, and large artifacts must not be committed by default. Store only small, redistributable fixtures in the repository. Document artifact locations and checksums.

## 11. Acceptance criteria

Core v0.1 is not complete until all applicable criteria below are demonstrated:

1. A clean environment can install the project from declared dependencies.
2. Unit tests cover tokenizer, data manifest validation, model shapes, causal masking, loss alignment, checkpoint compatibility, and inference.
3. A tiny synthetic/local fixture can run through the full pipeline in CI without downloading private or unlicensed data.
4. The real training run uses a documented, license-reviewed corpus and records its provenance.
5. The Native model starts from random initialization and its weights measurably change during training.
6. Training and validation losses are logged separately; no validation/test examples enter the training stream.
7. A checkpoint can be saved, loaded in a fresh process, and used for inference.
8. Resume behavior is tested and its exact guarantees/limitations are documented.
9. The evaluation harness emits per-language results and sample counts for all 12 target languages; missing coverage is reported honestly rather than fabricated.
10. Hybrid adapters are isolated from the Native path, and no remote fallback occurs implicitly.
11. No paid service is used without explicit approval; no secrets, model weights, or restricted datasets are committed.
12. Documentation includes the exact model parameter count, training tokens, hardware, runtime, peak memory, metrics, and known limitations.

## 12. Risks and controls

| Risk | Control |
|---|---|
| 8–15M model has weak capability | Treat it as pipeline proof and baseline, not a competitive assistant; publish measured limits |
| 12-language data imbalance | Track per-language token/sample counts and per-language evaluation |
| License ambiguity | Provenance manifest and exclusion by default |
| Data leakage or duplication | Deterministic deduplication and document-level splits |
| Training exceeds available memory/time | Profile small configs first; reduce sequence length/batch/size; no paid escalation without approval |
| Checkpoint cannot resume faithfully | Save versioned config, optimizer, scheduler, RNG and data-order state where supported |
| Hybrid model obscures Native results | Keep Native and Hybrid runs, metrics, and inference routes separate |
| Premature MoE/agent complexity | Establish dense baseline and tests before introducing routing or tool execution |

## 13. Implementation phases after spec approval

1. **Foundation:** package layout, configuration, logging, reproducibility utilities, test setup.
2. **Data/tokenizer:** manifests, source validation, deterministic processing, tokenizer train/save/load.
3. **Native model:** model config, decoder-only Transformer, causal loss and correctness tests.
4. **Training:** trainer, validation, checkpointing, resume, resource profiling.
5. **Inference:** local checkpoint loading and generation API.
6. **Evaluation:** multilingual/task harness, per-language reporting, baseline report.
7. **Hybrid boundary:** adapter protocol and a test adapter; real model integrations only after license and resource review.
8. **Release gate:** clean install, automated tests, reproducible training evidence, documentation and limitations.

Implementation must proceed in small reviewable changes. Do not generate a large scaffold before the interfaces and tests are agreed.

## 14. Open decisions for implementation planning

These are deliberately not assumed by this design:
- exact Python/PyTorch and packaging versions;
- tokenizer algorithm and vocabulary size;
- exact Transformer dimensions within the 8–15M target;
- supported hardware backend and precision mode;
- initial training corpus and its verified licenses;
- exact evaluation datasets and permissible benchmark licenses;
- whether the first inference interface needs HTTP serving or only a Python API.

Each decision must be made with repository constraints, free-first compute, licensing, and measurable tests in view.

## 15. Review status

This document records the current approved high-level direction and proposes an implementation boundary for Core v0.1. It is a **draft awaiting owner review**. No model implementation, training run, or weights are implied by this document. After the owner reviews and approves this specification, the next step is a concrete, task-by-task implementation plan.
