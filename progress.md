# ForgeMind Core v0.1 — execution progress

Branch: feat/cloud-only-foundation

## Completed implementation work

- Cloud-only runtime environment report utility with Colab/Kaggle detection and privacy-safe output.
- Python package foundation under src/forgemind.
- Initial ForgeMind Native dense decoder-only Transformer in PyTorch.
- Provisional Native preset: exactly 11,069,696 parameters (11.07M), within the approved 8–15M target.
- Strict typed YAML configuration loader with schema version and unknown-key rejection.
- Model, tokenizer, training, and data configuration dataclasses.
- CPU smoke configuration and provisional Native-small architecture configuration.
- Dataset provenance manifest parser with a fail-closed license allowlist (CC0-1.0 and CC-BY-4.0).
- Deterministic fixture-first corpus pipeline with train/validation/test splitting, duplicate rejection, quarantine reporting, language counts, checksum and machine-readable CLI.
- Dataset source research and acquisition policy: docs/data/corpus-plan-v0.1.md.
- Binding Free-Only compute policy and clearly labelled training-time planning estimates: docs/compute/free-only-training-plan-v0.1.md.
- CPU CI installs CPU PyTorch and test dependencies; no production data or model weights are downloaded.
- Native next-token training engine: AdamW, constant/cosine schedule, gradient accumulation, clipping, validation loss, token accounting, and explicit device/precision checks.
- Atomic resumable checkpoints include model/optimizer/scheduler/GradScaler state, RNG state, model/training config, dataset checksum, and Git SHA.
- CPU trainer integration tests cover optimization, validation, checkpoint restore, and fail-closed CUDA selection.
- Training contract and limitations documented in docs/architecture/native-training-v0.1.md.

## Verification

- Latest verified code CI for commit de6895599817496241b741e59e6f37b53b9a37e4: run 47089906895 succeeded.
- The job log confirms 36 tests passed in 2.35 seconds and the committed CPU smoke configuration loaded successfully.
- This is CPU test evidence only; it is not a real-corpus training run or GPU benchmark.
- On 2026-12-05, the owner ran a live Kaggle GPU diagnostic in notebook notebookbe9f71d70a. It reported Python 3.13.16, PyTorch 2.11.0+cu130, CUDA available, and two Tesla T4 devices. Each device independently completed a 1024x1024 CUDA matrix multiplication smoke test. This verifies CUDA visibility and basic computation on both GPUs, not model training throughput or multi-GPU training.
- The Kaggle session was observed to start after the queue; accelerator menu had GPU T4 x2 selected. The runtime reports two GPU indicators. No training run has been started.

## Current runtime status

- Kaggle notebook: https://www.kaggle.com/code/tasnimamin/notebookbe9f71d70a/edit
- Kaggle account username: tasnimamin.
- GPU accelerator selection: GPU T4 x2.
- Verified runtime: Python 3.13.16; PyTorch 2.11.0+cu130; CUDA=True; torch.cuda.device_count()=2.
- Both devices report Tesla T4 and approximately 14.56 GiB visible VRAM each; both passed a CUDA matrix multiplication smoke test.
- Kaggle session queue cleared and Draft Session started.
- TPU v5e-8 remains a separate accelerator choice; no TPU session has been started or benchmarked.
- Google Cloud Services add-on panel was visible in the notebook, but no Google Cloud API authentication, project configuration, billing status, or API invocation has been verified. Do not use chargeable Google Cloud services for this Free-only project.
- Kaggle quota values were previously shown as GPU 30 hours and TPU 20 hours remaining; treat these as a UI observation, not a guaranteed reset schedule or promise of availability.
- No production corpus has been downloaded. No model training has been started. No trained weights exist.
- No paid compute or billing-enabled Google Cloud resource has been used.

## Still in progress / not complete

- Actual Native model forward/backward benchmark, measured steps/second and tokens/second on each T4.
- Multi-GPU training strategy and scaling benchmark; current trainer's device selection is single-device CUDA and does not yet implement DDP.
- Package clean-install and dependency-lock/reproducibility checks.
- Corpus acquisition adapters, source revision pinning, filtering, deduplication and bounded real corpus sample.
- Tokenizer algorithm decision and tokenizer implementation; wait for English/Bengali corpus evidence.
- Attention-mask/padding-loss contract and resource smoke checks.
- Training objective, trainer, validation loop, optimizer/scheduler lifecycle, checkpoint/resume.
- Inference, multilingual evaluation/reporting, and Hybrid adapter protocol.
- No production corpus has been approved or prepared.
- No trained weights exist.

## Binding execution constraints

- Free resources only. No paid GPU, runtime, storage, API, subscription, or trial that can convert into a charge.
- If free capacity is unavailable or quota is exhausted, stop and wait; never fall back to paid compute.
- No code, datasets, dependencies, checkpoints, or artifacts are written to the owner's laptop.
- GitHub is the source of truth; runtime-local storage is ephemeral.
- Follow provider quotas, queues, idle timeouts and notebook policies; no circumvention.
- Actual accelerator profiling is required before final batch size, context length, precision or training token budget is fixed.
- The 11.07M preset and tiny CPU smoke configuration are provisional engineering fixtures, not a claim of trained capability.
