# ForgeMind Core v0.1 Implementation Plan

> **For agentic workers:** Use the host's available task-by-task implementation workflow. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a reproducible ForgeMind-owned 8–15M-parameter-target Native decoder-only Transformer pipeline that trains from random initialization, saves and reloads its own checkpoint, generates locally, and reports honest per-language evaluation results.

**Architecture:** Build a small, CPU-capable Python package with strict boundaries between data governance, tokenizer, Native model, training, evaluation, inference, and optional Hybrid adapters. Begin with tiny redistributable fixtures and correctness tests; only run substantive multilingual training after hardware, dataset licenses, tokenizer choice, and corpus statistics are reviewed. Keep the dense Native baseline independent of all external model providers.

**Tech Stack:** Python package; PyTorch is the proposed tensor/training framework, subject to environment compatibility and resource profiling; pytest for tests; versioned YAML or TOML configuration; JSON and Markdown evaluation reports; GitHub Actions for CPU-only fixture CI. Exact dependency versions are an explicit decision gate, not assumed here.

## Global Constraints

- Native and Hybrid are separate execution paths. Native v0.1 must train from random initialization and use its own saved weights.
- Initial parameter target: 8–15 million; exact dimensions must be computed and reported, not guessed.
- The data pipeline and evaluation must represent English, Bengali, Arabic, Hindi, Chinese, Spanish, French, German, Japanese, Korean, Portuguese, and Russian. English and Bengali are prioritized; other languages receive bounded balanced representation where verified data and compute permit.
- No fixed language percentages may be invented before eligible corpus statistics are collected and reviewed.
- Dataset, tokenizer, model code, weights, and dependencies each require independent license/provenance checks. Unknown or ambiguous commercial-use rights exclude a source from production training.
- No paid API, GPU, cloud service, or runtime without explicit owner approval. If free/local resources are inadequate, reduce scope or pause.
- No secrets, restricted datasets, generated model weights, or large artifacts are committed to Git by default.
- MoE, distillation, specialist fusion, and agentic routing are out of scope until the dense Native baseline is trained, reloadable, evaluated, and locally inferable.
- CI uses tiny synthetic or redistributable fixtures only; it must not download private corpora or large model weights.
- The current repository contains README.md, .gitignore, and the approved Core v0.1 specification; all package, test, config, and workflow paths below are proposed new files.

---

## Task 1: Establish reproducible environment and resource baseline

**Files:**
- Create: `scripts/environment_report.py`
- Create: `docs/experiments/environment-baseline.md`
- Create: `tests/unit/test_environment_report.py`
- Modify: `pyproject.toml` only after framework and packaging compatibility are decided

**Interfaces:**
- Produces: `collect_environment_report() -> dict[str, object]`
- Report fields: Python version, OS/platform, CPU logical/physical count when available, RAM total/available when available, accelerator name/capability when available, installed framework versions, and whether the report could inspect each field.
- The report must not require network access or expose usernames, home-directory paths, environment-variable values, API keys, or other secrets.

- [ ] **Step 1: Add focused tests**
  - Test that the report always contains Python version and platform.
  - Test missing optional hardware-inspection libraries result in explicit `unavailable` fields rather than import failure.
  - Test serialized report contains no environment-variable values or home-directory paths.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_environment_report.py -q`
  - Expected: command cannot collect the test because the proposed module/test package does not yet exist.

- [ ] **Step 3: Implement the minimum behavior**
  - Implement standard-library platform and Python inspection first.
  - Add optional, guarded hardware probes only after deciding which lightweight dependencies are acceptable.
  - Write a human-reviewed baseline report; do not upload it automatically.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_environment_report.py -q`
  - Expected: all environment-report tests pass, including a test with optional probes mocked unavailable.

- [ ] **Step 5: Review the resource baseline**
  - Record actual available RAM, CPU, GPU/accelerator availability, free disk, Python version, and whether CPU-only training is practical.
  - Do not select batch size, context length, precision, or exact model dimensions until this report exists.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `chore: record reproducible development environment baseline`

## Task 2: Create package foundation and typed configuration

**Files:**
- Create: `pyproject.toml`
- Create: `src/forgemind/__init__.py`
- Create: `src/forgemind/config.py`
- Create: `configs/model/native-small.yaml`
- Create: `configs/training/cpu-smoke.yaml`
- Create: `configs/data/fixture.yaml`
- Create: `tests/unit/test_config.py`

**Interfaces:**
- `ModelConfig`: architecture identifier, vocabulary size, context length, layer count, hidden width, attention heads, feed-forward width, normalization identifier, positional-encoding identifier, and embedding tying.
- `TrainConfig`: seed, batch policy, gradient accumulation, optimizer identifier, learning-rate schedule, clipping threshold, validation/checkpoint intervals, and maximum steps/tokens.
- `DataConfig`: manifest path, language priorities, split seed, maximum sequence length, and preprocessing version.
- `load_config(path) -> ProjectConfig`: parses a versioned config into typed structures.
- `validate_config(config) -> None`: raises a specific configuration error; never silently repairs invalid values.

- [ ] **Step 1: Add focused tests**
  - Accept a valid tiny CPU configuration.
  - Reject non-positive dimensions and a hidden width not divisible by attention-head count.
  - Reject model/tokenizer vocabulary mismatch.
  - Reject unknown configuration keys and unsupported precision/device combinations.
  - Reject missing train/validation split declarations.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_config.py -q`
  - Expected: tests fail because the package and configuration loader are not implemented.

- [ ] **Step 3: Implement the minimum behavior**
  - Select exact Python and dependency versions only after Task 1 compatibility review.
  - Add a minimal package build configuration and typed configuration parser.
  - Keep optional accelerator and external model dependencies out of package import paths.
  - Keep the smoke config deliberately tiny and CPU-compatible.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_config.py -q`
  - Expected: all valid/invalid configuration cases pass with explicit error messages.

- [ ] **Step 5: Run package integration check**
  - Run: `python -c "from forgemind.config import load_config; print(load_config('configs/training/cpu-smoke.yaml'))"`
  - Expected: package imports in the declared environment and prints the parsed smoke configuration.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: add ForgeMind package and typed configuration`

## Task 3: Implement data provenance manifest and deterministic fixture pipeline

**Files:**
- Create: `src/forgemind/data/__init__.py`
- Create: `src/forgemind/data/manifest.py`
- Create: `src/forgemind/data/pipeline.py`
- Create: `configs/data/fixture-manifest.json`
- Create: `tests/unit/test_manifest.py`
- Create: `tests/integration/test_data_pipeline.py`

**Interfaces:**
- `DatasetRecord`: dataset ID, source name/URI, license ID/evidence, attribution, languages, domains, collection method/date, checksum, preprocessing version, split, privacy review, and safety review.
- `load_manifest(path) -> list[DatasetRecord]`
- `prepare_corpus(config) -> PreparedCorpus`: emits deterministic records/shards and a preparation report with accepted, rejected, and quarantined counts by reason and language.

- [ ] **Step 1: Add focused tests**
  - Accept a fully described redistributable fixture record.
  - Reject a production-eligible record with unknown license or missing license evidence.
  - Ensure quarantined records are counted but never emitted to training shards.
  - Ensure train, validation, and test documents remain disjoint after deterministic splitting.
  - Ensure identical input/config/seed produces identical output checksums.
  - Ensure per-language counts are emitted before and after filtering.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_manifest.py tests/integration/test_data_pipeline.py -q`
  - Expected: tests fail because manifest and pipeline interfaces do not yet exist.

- [ ] **Step 3: Implement the minimum behavior**
  - Implement manifest parsing and explicit license/privacy/safety eligibility decisions.
  - Implement fixture-only deterministic normalization, deduplication, language metadata preservation, split assignment, and report generation.
  - Keep unknown/ambiguous-license records out of production training by default.
  - Do not add web scraping or automatic dataset downloads in this task.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_manifest.py tests/integration/test_data_pipeline.py -q`
  - Expected: all manifest governance and deterministic-pipeline assertions pass.

- [ ] **Step 5: Run data pipeline integration**
  - Run: `python -m forgemind.data.pipeline --config configs/data/fixture.yaml`
  - Expected: fixture preparation completes locally and emits a report with per-language counts and explicit exclusions.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: add governed dataset manifest and deterministic pipeline`

## Task 4: Select and implement ForgeMind-owned tokenizer

**Files:**
- Create: `src/forgemind/tokenizer/__init__.py`
- Create: `src/forgemind/tokenizer/protocol.py`
- Create: `src/forgemind/tokenizer/trainer.py`
- Create: `src/forgemind/tokenizer/artifacts.py`
- Create: `configs/tokenizer/multilingual.yaml`
- Create: `tests/unit/test_tokenizer.py`
- Create: `tests/fixtures/tokenizer/`

**Interfaces:**
- `TokenizerProtocol.encode(text) -> list[int]`
- `TokenizerProtocol.decode(token_ids) -> str`
- `TokenizerProtocol.save(directory) -> None`
- `load_tokenizer(directory) -> TokenizerProtocol`
- `train_tokenizer(corpus, config) -> TokenizerProtocol`

- [ ] **Step 1: Complete tokenizer decision evidence**
  - Compare candidate algorithms using eligible fixture/corpus samples from all 12 scripts/languages.
  - Record tokenizer license, implementation license, vocabulary size candidates, fertility by language, unknown/replacement behavior, reversibility, artifact size, and CPU training time.
  - Recommend one algorithm and vocabulary size in an ADR; do not assume an algorithm before this comparison.

- [ ] **Step 2: Add focused tests**
  - Round-trip representative English, Bengali, Arabic, Hindi, Chinese, Spanish, French, German, Japanese, Korean, Portuguese, and Russian samples.
  - Verify stable special-token IDs and unknown-token behavior.
  - Verify deterministic save/load and artifact checksum.
  - Verify encode rejects malformed token input according to the selected tokenizer contract.

- [ ] **Step 3: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_tokenizer.py -q`
  - Expected: tests fail because the tokenizer protocol and artifact loader are not implemented.

- [ ] **Step 4: Implement the minimum behavior**
  - Implement the selected licensed tokenizer algorithm behind the ForgeMind-owned protocol.
  - Keep training and loading paths local and deterministic.
  - Save tokenizer configuration, special-token map, vocabulary metadata, provenance, and checksums alongside the artifact.

- [ ] **Step 5: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_tokenizer.py -q`
  - Expected: all 12-language fixture, special-token, serialization, and checksum tests pass.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: add multilingual ForgeMind tokenizer pipeline`

## Task 5: Implement and verify the dense Native Transformer

**Files:**
- Create: `src/forgemind/models/__init__.py`
- Create: `src/forgemind/models/native/__init__.py`
- Create: `src/forgemind/models/native/transformer.py`
- Create: `src/forgemind/models/native/attention.py`
- Create: `src/forgemind/models/native/parameters.py`
- Create: `tests/unit/test_native_model.py`
- Create: `tests/unit/test_causal_attention.py`

**Interfaces:**
- `NativeTransformer(config)`
- `forward(input_ids, attention_mask=None) -> logits`, with input shape `[batch, sequence]` and output shape `[batch, sequence, vocabulary]`.
- `count_parameters(model) -> ParameterCount`, reporting total and trainable counts.
- The model initializes from random weights and contains no remote-provider fallback.

- [ ] **Step 1: Add focused tests**
  - Verify output dimensions for batch size 1 and greater than 1.
  - Verify sequence length bounds and invalid input dtype/shape errors.
  - Verify causal masking: changing future tokens cannot affect earlier-position logits in evaluation mode.
  - Verify parameter count equals the sum of actual model parameter tensor sizes.
  - Verify selected dimensions produce a count within the 8–15M target; if not, adjust dimensions based on the exact count and resource baseline.
  - Verify loss can be computed with a one-token-shifted target and padding labels excluded.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_native_model.py tests/unit/test_causal_attention.py -q`
  - Expected: tests fail because Native model modules are not implemented.

- [ ] **Step 3: Implement the minimum behavior**
  - Implement a dense decoder-only Transformer with causal self-attention and autoregressive logits.
  - Choose normalization, positional encoding, activation, and attention implementation in ADRs using correctness, dependency license, CPU memory, and measured performance.
  - Do not add MoE, expert routing, remote model calls, or speculative fusion abstractions to the Native forward pass.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_native_model.py tests/unit/test_causal_attention.py -q`
  - Expected: shape, causality, parameter-count, and loss-alignment tests pass.

- [ ] **Step 5: Run resource smoke test**
  - Run: `python -m forgemind.models.native`
  - Expected: instantiate the smallest supported config, report exact parameter count and peak memory when measurable, and exit cleanly on CPU.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: implement ForgeMind native decoder transformer`

## Task 6: Build training, validation, checkpoint, and resume lifecycle

**Files:**
- Create: `src/forgemind/training/__init__.py`
- Create: `src/forgemind/training/trainer.py`
- Create: `src/forgemind/training/checkpoint.py`
- Create: `src/forgemind/training/metrics.py`
- Create: `tests/unit/test_training_loss.py`
- Create: `tests/unit/test_checkpoint.py`
- Create: `tests/integration/test_cpu_training.py`

**Interfaces:**
- `Trainer(model, tokenizer, config)`
- `Trainer.fit(train_data, validation_data) -> TrainingResult`
- `save_checkpoint(path, trainer_state, metadata) -> None`
- `load_checkpoint(path, model, tokenizer) -> TrainerState`
- `TrainingResult` includes train/validation losses, steps, token counts, elapsed time, and runtime metadata.

- [ ] **Step 1: Add focused tests**
  - Verify next-token targets are shifted by exactly one token.
  - Verify padding labels do not contribute to loss.
  - Verify finite loss and gradients on a tiny deterministic fixture.
  - Verify training updates Native weights from their random initialization.
  - Verify train and validation samples never mix.
  - Verify checkpoint reload restores model state and tokenizer compatibility.
  - Verify an interrupted/incomplete save cannot replace the last known-good checkpoint.
  - Verify resume restores optimizer/scheduler/RNG/sampler state to the extent declared by the backend contract.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_training_loss.py tests/unit/test_checkpoint.py tests/integration/test_cpu_training.py -q`
  - Expected: tests fail because training and checkpoint lifecycle modules do not yet exist.

- [ ] **Step 3: Implement the minimum behavior**
  - Implement the simplest stable optimizer/scheduler configuration selected after resource profiling.
  - Log training and validation losses separately, with token/step counts.
  - Save model/config/tokenizer references, optimizer/scheduler state, RNG and sampler state where supported, dataset checksum, Git SHA, dependency versions, hardware metadata, and checkpoint format version.
  - Use temporary output and atomic replacement where supported; preserve last known-good checkpoint on failure.
  - Keep all checkpoint artifacts outside Git.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_training_loss.py tests/unit/test_checkpoint.py tests/integration/test_cpu_training.py -q`
  - Expected: all loss alignment, weight update, split isolation, reload, and interruption-safety tests pass.

- [ ] **Step 5: Run tiny CPU end-to-end training**
  - Run: `python -m forgemind.training --config configs/training/cpu-smoke.yaml`
  - Expected: short fixture training run records separate train/validation loss and writes a loadable checkpoint outside the repository.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: add reproducible native training and checkpoints`

## Task 7: Add local Native inference

**Files:**
- Create: `src/forgemind/inference/__init__.py`
- Create: `src/forgemind/inference/generator.py`
- Create: `tests/unit/test_generation.py`
- Create: `tests/integration/test_checkpoint_inference.py`

**Interfaces:**
- `NativeGenerator.from_checkpoint(path)`
- `NativeGenerator.generate(prompt, max_new_tokens, seed=None) -> str`
- Inference loads the exact tokenizer associated with the checkpoint and uses only the Native checkpoint.

- [ ] **Step 1: Add focused tests**
  - Verify checkpoint and tokenizer load together.
  - Verify generation respects maximum new-token count.
  - Verify empty/invalid prompts and incompatible tokenizer/checkpoint versions produce explicit errors.
  - Verify no network access or provider adapter is invoked during Native inference.
  - Verify deterministic output when the selected backend and seed guarantee deterministic generation.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_generation.py tests/integration/test_checkpoint_inference.py -q`
  - Expected: tests fail because the inference interface does not yet exist.

- [ ] **Step 3: Implement the minimum behavior**
  - Implement autoregressive local generation with configurable maximum output length and optional seed.
  - Document the sampling method and defaults; do not imply generated text is factually reliable.
  - Reject unsupported checkpoint/tokenizer combinations rather than silently substituting a remote model.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_generation.py tests/integration/test_checkpoint_inference.py -q`
  - Expected: all local generation and failure-path tests pass.

- [ ] **Step 5: Run the end-to-end local inference check**
  - Run: `python -m forgemind.inference --checkpoint <fixture-checkpoint> --prompt "Hello"`
  - Expected: generated text is returned from the locally loaded Native checkpoint; the command identifies checkpoint and tokenizer versions.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: add local native checkpoint inference`

## Task 8: Add multilingual evaluation and honest reporting

**Files:**
- Create: `src/forgemind/evaluation/__init__.py`
- Create: `src/forgemind/evaluation/suites.py`
- Create: `src/forgemind/evaluation/metrics.py`
- Create: `src/forgemind/evaluation/report.py`
- Create: `tests/unit/test_evaluation_report.py`
- Create: `tests/integration/test_multilingual_evaluation.py`

**Interfaces:**
- `EvaluationSuite`: explicit dataset, task, language, split, license and scoring metadata.
- `evaluate(checkpoint, suite) -> EvaluationReport`
- `write_report(report, json_path, markdown_path) -> None`

- [ ] **Step 1: Add focused tests**
  - Verify report contains each target language with sample count and evaluated/not-evaluated status.
  - Verify missing eligible data is reported as not evaluated, never as a zero score or fabricated result.
  - Verify each metric records definition, direction, dataset/version and scoring implementation.
  - Verify aggregate results are accompanied by per-language and per-task breakdowns.
  - Verify benchmark license/provenance is required before a benchmark is used.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_evaluation_report.py tests/integration/test_multilingual_evaluation.py -q`
  - Expected: tests fail because evaluation/report modules do not yet exist.

- [ ] **Step 3: Implement the minimum behavior**
  - Start with small licensed evaluation fixtures and transparent metrics.
  - Separate language understanding/generation, instruction following, basic reasoning, coding, and source-faithful summarization tasks.
  - Record sample counts, exclusions, checkpoint/tokenizer identifiers, hardware, runtime and known limitations.
  - Do not claim benchmark parity or expert-level capability from tiny smoke fixtures.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_evaluation_report.py tests/integration/test_multilingual_evaluation.py -q`
  - Expected: reports correctly distinguish measured results, missing coverage, and excluded samples.

- [ ] **Step 5: Run fixture evaluation**
  - Run: `python -m forgemind.evaluation --checkpoint <fixture-checkpoint> --suite configs/evaluation/fixture.yaml`
  - Expected: machine-readable JSON and Markdown reports are generated with per-language status.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: add per-language evaluation and reporting`

## Task 9: Define Hybrid adapter boundary without coupling Native execution

**Files:**
- Create: `src/forgemind/hybrid/__init__.py`
- Create: `src/forgemind/hybrid/protocol.py`
- Create: `src/forgemind/hybrid/errors.py`
- Create: `tests/unit/test_hybrid_protocol.py`
- Create: `tests/integration/test_native_hybrid_isolation.py`

**Interfaces:**
- `ModelAdapter` protocol declares model identity/version, license/provenance reference, capability limitations, input/output contract, context constraints, timeout behavior, and typed failure outcomes.
- Native inference remains available without importing or connecting any adapter.

- [ ] **Step 1: Add focused tests**
  - Verify a local fake adapter conforms to the protocol.
  - Verify missing provenance/capability declarations are rejected by adapter registration.
  - Verify adapter failure never triggers implicit provider fallback from Native inference.
  - Verify importing Native model/inference does not import optional provider SDKs.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/unit/test_hybrid_protocol.py tests/integration/test_native_hybrid_isolation.py -q`
  - Expected: tests fail because adapter contracts and isolation checks do not yet exist.

- [ ] **Step 3: Implement the minimum behavior**
  - Define protocol and typed errors only; do not integrate a paid or real remote model.
  - Leave streaming/cancellation details behind a future ADR before production adapter implementation.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/unit/test_hybrid_protocol.py tests/integration/test_native_hybrid_isolation.py -q`
  - Expected: protocol conformance and Native/Hybrid isolation tests pass.

- [ ] **Step 5: Run complete package tests**
  - Run: `python -m pytest -q`
  - Expected: all unit and integration tests pass without external data or model downloads.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `feat: define isolated hybrid model adapter protocol`

## Task 10: Establish CI, security checks, and Core v0.1 release evidence

**Files:**
- Create: `.github/workflows/tests.yml`
- Create: `.github/workflows/security.yml`
- Create: `docs/experiments/core-v0.1-baseline-report.md`
- Modify: `README.md`
- Modify: `.gitignore`
- Create: `tests/integration/test_clean_install.py`

**Interfaces:**
- CI runs package installation, unit tests, fixture integration tests, and static security checks on supported CPU environment(s).
- Release report records actual model parameter count, training tokens, dataset/tokenizer provenance, hardware, runtime, peak memory, loss curves, per-language evaluation and limitations.

- [ ] **Step 1: Add focused tests**
  - Verify a clean install can import public Native/config/data interfaces.
  - Verify generated checkpoints, corpora, secrets, local caches and large artifacts are ignored by Git.
  - Verify CI test configuration does not download private datasets or model weights.

- [ ] **Step 2: Verify the relevant failure**
  - Run: `python -m pytest tests/integration/test_clean_install.py -q`
  - Expected: the clean-install test fails until package metadata and CI configuration are present.

- [ ] **Step 3: Implement the minimum behavior**
  - Add CPU-only CI for deterministic fixtures and a separate security workflow for secret/dependency checks.
  - Update README with installation, local fixture training, checkpoint inference, evaluation, license policy and limitations.
  - Generate the release evidence report only from actual completed runs; do not fill missing metrics with estimates.

- [ ] **Step 4: Verify the focused pass**
  - Run: `python -m pytest tests/integration/test_clean_install.py -q`
  - Expected: clean environment installs and imports the package without external model access.

- [ ] **Step 5: Run release gate**
  - Run: `python -m pytest -q`
  - Expected: all tests pass; CI workflows parse and execute; no credentials or restricted artifacts are tracked.
  - Manually inspect the final baseline report to ensure every capability claim is backed by measured evidence.

- [ ] **Step 6: Commit the passing deliverable**
  - Commit message: `ci: add ForgeMind Core v0.1 verification and release gates`

---

## Unresolved decisions requiring evidence or owner review

1. Exact Python, PyTorch, tokenizer-library, and packaging dependency versions after the environment baseline.
2. Tokenizer algorithm and vocabulary size after multilingual fertility, licensing, and artifact-size comparison.
3. Exact Transformer dimensions, context length, precision mode, and batch policy after actual hardware profiling and parameter-count calculation.
4. Initial production corpus and benchmark datasets after independent license, provenance, privacy, and safety review.
5. Numeric language sampling weights after eligible corpus statistics are collected; English and Bengali priority is approved, but percentages are not.
6. Whether the first release requires HTTP serving; the default plan is a local Python inference API until a concrete use case justifies a network service.
7. Hybrid adapter streaming and cancellation semantics before any real provider adapter is implemented.

**Execution order:** Tasks 1–6 form the Native correctness/training foundation. Task 7 depends on checkpoint compatibility. Task 8 depends on a stable checkpoint/inference path. Task 9 is isolated and may proceed after the package boundaries exist. Task 10 is the release gate. MoE, distillation, specialist fusion, and agentic orchestration are explicitly deferred beyond Core v0.1.


---

## Cloud-only execution amendment — 2026-12-03

The owner explicitly prohibited all project work on the owner's laptop. This
amendment supersedes any earlier instruction in this plan that could be read as
requiring local laptop execution.

- All source code, tests, configuration, and documentation are authored in
  GitHub branches.
- GitHub Actions is used only for bounded CPU-only CI and must not be treated as
  the ForgeMind training hardware profile.
- The environment-report utility refuses to run unless it detects a Colab or
  Kaggle runtime. Never run it on the owner's laptop.
- Actual accelerator profiling and training may happen only after a free
  Colab/Kaggle runtime is visibly allocated. No paid compute is permitted
  without separate explicit approval.
- Colab/Kaggle runtime-local temporary files are permitted for ephemeral
  execution/checkpoint staging; persistent code remains in GitHub and model
  artifacts must be stored in an approved cloud destination, never in Git.
- Task 1's code and CI sub-deliverables are implemented, but Task 1 remains
  **in progress** until a real Colab/Kaggle runtime profile is captured and
  reviewed. Do not infer GPU availability from a notebook accelerator selector.



## Owner-directed code-first execution amendment — 2026-12-03

The owner clarified that implementation must proceed before allocating a training
runtime. This changes execution order, not the approved architecture or safety
gates:

- Continue implementing Tasks 2–6 and their CPU-only correctness tests in GitHub
  while cloud GPU options and cost estimates are researched separately.
- Task 1's actual accelerator profile remains mandatory before final training
  dimensions, batch policy, precision, and substantive training settings are
  selected; it no longer blocks package, model, data, tokenizer, or trainer code.
- CPU smoke configurations are correctness fixtures only. They are not
  hardware benchmarks, corpus evidence, or proof of useful model capability.
- No GPU instance, paid runtime, storage, or other billable resource may be
  created until the owner gives final explicit approval for the named provider,
  accelerator, spending cap, and run duration.
