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


---

## 16. Engineering contracts for Core v0.1

This section converts the approved design into implementable module boundaries. It defines contracts, not premature hardware-specific hyperparameters. Exact dimensions and dependency versions must be selected only after the environment and resource profile are verified.

### 16.1 Package boundaries and public interfaces

The following are proposed Python interfaces. Their signatures are the implementation contract unless a reviewed ADR changes them.

| Module | Public interface | Responsibility |
|---|---|---|
| `forgemind.config` | `ModelConfig`, `TrainConfig`, `DataConfig` | Typed, serializable configuration; reject unknown keys and invalid dimensions |
| `forgemind.data.manifest` | `DatasetRecord`, `load_manifest(path)` | Read and validate source provenance and split metadata |
| `forgemind.data.pipeline` | `prepare_corpus(config) -> PreparedCorpus` | Deterministic filtering, normalization, deduplication and split generation |
| `forgemind.tokenizer` | `TokenizerProtocol`, `train_tokenizer(corpus, config)` | Train, save, load and version the ForgeMind tokenizer |
| `forgemind.models.native` | `NativeTransformer(config)` | Native decoder-only model; accepts token IDs and returns logits |
| `forgemind.training` | `Trainer(model, tokenizer, config)` | Training, validation, checkpoint and resume lifecycle |
| `forgemind.evaluation` | `evaluate(checkpoint, suite) -> EvaluationReport` | Per-language and per-task evaluation |
| `forgemind.inference` | `NativeGenerator.from_checkpoint(path)` | Explicit local native-checkpoint generation |
| `forgemind.hybrid` | `ModelAdapter` protocol | Provider-neutral boundary; never implicit fallback from Native |

The package root must not import optional accelerator or third-party model packages merely to import the Native model. Optional integrations must fail with an actionable dependency message without breaking CPU-only Native usage.

### 16.2 Configuration contract

Configuration is stored as versioned UTF-8 YAML or TOML files and parsed into typed objects. The chosen serialization library is an implementation dependency decision; the data contract is:

- `model`: architecture identifier, vocabulary size, context length, layer count, hidden width, attention-head count, feed-forward width, normalization and positional-encoding identifiers, embedding tying.
- `tokenizer`: algorithm identifier, vocabulary size, special-token map, tokenizer artifact version and checksum.
- `data`: manifest path, language priorities, split seed, maximum sequence length and preprocessing version.
- `training`: seed, batch policy, gradient accumulation, optimizer, learning-rate schedule, clipping threshold, validation interval, checkpoint interval and maximum steps/tokens.
- `runtime`: device selection, precision mode, worker count and deterministic-operation policy.

Validation must reject non-positive dimensions, hidden widths not divisible by attention-head count, unsupported precision/device combinations, mismatched tokenizer/model vocabulary sizes, and missing train/validation split declarations. It must not silently rewrite invalid values.

### 16.3 Dataset manifest contract

Each dataset source is represented by a record with these required logical fields:

| Field | Meaning |
|---|---|
| `dataset_id` | Stable project-local identifier |
| `source_name` | Human-readable source name |
| `source_uri` | Canonical source location, if available |
| `license_id` | Exact license or terms identifier; unknown is not accepted for production training |
| `license_evidence` | URL or archived evidence reference and review date |
| `attribution` | Required attribution text or explicit none under the verified terms |
| `languages` | Declared language codes |
| `domains` | Declared content domains |
| `collection_method` | How the data was obtained |
| `collected_at` | UTC timestamp |
| `content_checksum` | Stable checksum for the source snapshot |
| `preprocessing_version` | Pipeline version used |
| `split` | train, validation, test, or quarantined |
| `privacy_review` | review status and notes |
| `safety_review` | review status and notes |

Production preparation must exclude records whose commercial-use rights are unknown, whose provenance cannot be established, or whose privacy review requires unresolved action. Quarantined records must remain countable in the preparation report but must not enter training shards.

### 16.4 Multilingual sampling policy

The approved policy is pipeline coverage for all 12 target languages, with English and Bengali prioritized in the first Native training corpus. The remaining ten languages receive bounded, balanced representation where verified data and compute permit.

Implementation must:
- record document and token counts per language before and after filtering;
- make language sampling weights explicit in configuration and experiment metadata;
- prevent a high-volume language from silently consuming the entire training mixture;
- report languages with insufficient eligible data rather than fabricate coverage;
- evaluate all 12 languages separately, including a clear no-data / not-evaluated status when necessary.

No fixed numeric language percentages are imposed in this design. Sampling weights must be proposed from actual eligible corpus statistics and reviewed before the first substantive training run.

### 16.5 Native model tensor and loss contract

The Native model input is an integer tensor shaped `[batch, sequence]`. The model returns logits shaped `[batch, sequence, vocabulary]`. The causal attention mask must prevent position `t` from attending to positions greater than `t`.

For next-token training, the trainer must align each input position with the following target token. Padding positions are excluded from loss. Tests must verify:
- output dimensions for batch size one and greater than one;
- causal mask behavior with a small hand-checkable sequence;
- correct one-token target shift;
- ignored padding labels;
- finite loss and gradients;
- deterministic output in evaluation mode for a fixed checkpoint and input, subject to the selected backend's documented determinism.

The model must expose an exact parameter-count function and report trainable and total parameters separately.

### 16.6 Checkpoint contract

A checkpoint is a versioned directory or archive containing:
- model state;
- model configuration;
- tokenizer files and tokenizer checksum/reference;
- optimizer and scheduler state when resumable;
- step/token counters;
- random-number generator state where supported;
- data sampler/order state where supported;
- dataset manifest checksum and preprocessing version;
- source Git commit SHA;
- framework and dependency versions;
- hardware/runtime metadata;
- creation timestamp and checkpoint format version.

Saving must use a temporary target and atomic replacement where the filesystem supports it. A failed or interrupted write must not replace the last known-good checkpoint. Loading must reject incompatible checkpoint-format versions and model/tokenizer vocabulary mismatches with explicit errors. Resume guarantees must state any backend limitations.

### 16.7 Evaluation report contract

The evaluation output is a machine-readable JSON report plus a concise Markdown summary. Each result records:
- model/checkpoint identifier and checksum;
- tokenizer identifier and checksum;
- dataset/benchmark identifier, version, license and split;
- language and task;
- sample count and excluded-sample count;
- metric name, definition, direction and value;
- scoring implementation version;
- runtime, device and peak memory where measurable;
- baseline identifier, if one exists;
- failure examples or a secure reference to them;
- limitations and not-evaluated reasons.

Aggregate scores may be shown only alongside per-language and per-task breakdowns. Metrics must not be compared across incompatible datasets or scoring protocols.

### 16.8 Hybrid adapter contract

The initial adapter is an interface and conformance-test boundary, not a requirement to connect a real remote model in the first coding task.

A conforming adapter must declare model identity, version, provenance/license reference, supported input/output schema, context constraints when known, capability limitations, timeout behavior and typed failure outcomes. It must not silently retry through another provider or substitute a remote model for a failed Native inference request. Streaming and cancellation semantics must be specified by an ADR before a production adapter is implemented.

### 16.9 Minimum test layers

- Unit: configuration validation, manifest validation, tokenizer round-trip/special tokens, tensor shapes, causal mask, target alignment, parameter count, checkpoint compatibility.
- Integration: fixture corpus through preprocessing and tokenization; one tiny CPU training run; checkpoint reload in a fresh process; local generation.
- Reproducibility: same seed/config/data fixture produces equivalent tokenization and documented deterministic behavior within backend guarantees.
- Security/governance: secret scanning, no credentials in fixtures, unknown-license exclusion, quarantined-data exclusion.
- CI: tests use tiny synthetic or redistributable fixtures only; CI must not download private corpora or large model weights.

### 16.10 Initial architecture decision records

The following decisions are recorded as accepted constraints or recommendations:

| ADR | Decision | Status |
|---|---|---|
| ADR-001 | Native v0.1 is a decoder-only dense Transformer trained from random initialization | Approved constraint |
| ADR-002 | English and Bengali are prioritized; the data pipeline and evaluation cover all 12 target languages | Approved |
| ADR-003 | Dense Native baseline must be trained, reloadable, evaluated and locally inferable before MoE, distillation or agentic fusion work | Approved sequencing |
| ADR-004 | No paid compute, APIs or runtime without explicit owner approval | Approved constraint |
| ADR-005 | Exact tokenizer algorithm and vocabulary size | Open; select after corpus and fertility analysis |
| ADR-006 | Exact Transformer dimensions and precision | Open; select after hardware profiling and parameter-count calculation |
| ADR-007 | Python/framework/dependency versions | Open; select after compatibility and reproducibility review |
| ADR-008 | Initial eligible corpus and numeric language sampling weights | Open; select only after license review and corpus statistics |
| ADR-009 | Hybrid adapter streaming and cancellation contract | Open; define before implementing production adapters |

### 16.11 First implementation gate

Before model code is merged, the repository must have:
1. agreed package and configuration contracts;
2. a documented, reproducible development environment;
3. a verified hardware profile and CPU-only fallback;
4. an approved tokenizer and data-source selection process;
5. focused tests for the contracts above.

The first executable milestone is deliberately small: import the package, validate a minimal configuration and manifest, instantiate a tiny Native Transformer, run shape/causal/loss tests, and complete one tiny CPU fixture training run. This is a correctness gate, not a capability claim.

## 17. Owner review checklist

The owner should review the package boundaries, configuration fields, dataset manifest, checkpoint contents, evaluation report, and the open ADRs in Section 16.10. In particular, hardware-dependent dimensions, tokenizer algorithm, framework versions, corpus selection and language sampling percentages remain open until evidence is collected.

**Review status:** Engineering contracts added on a dedicated documentation branch. This revision is awaiting owner review; no model code, training run, or model weights have been created.
