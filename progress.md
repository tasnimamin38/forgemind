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

## Current runtime status

- Kaggle was opened through the owner's existing Chrome Remote Debugging connection.
- The Kaggle account settings page shows phone verification is not complete.
- The account quota panel shows Kaggle GPU 00:00 / 30 hrs and TPU 00:00 / 20 hrs.
- The ForgeMind notebook currently shows None selected; GPU T4 x2 and TPU v5e-8 are disabled. No accelerator is allocated.
- The unverified account status is a likely blocker, but the UI does not explicitly state that it is the sole cause. The owner must complete phone verification in Kaggle's own UI; do not handle phone numbers or verification codes.
- No Kaggle connector tool is exposed in the current connected tool set; Chrome Remote Debugging is being used.
- Existing Colab notebook UI currently reports an active Python 3 Google Compute Engine GPU backend, T4 selected, 12.67 GB system RAM and 15.0 GB GPU RAM.
- Colab shows zero compute units; this is the paid compute-unit balance, not a debit from the free tier. The free runtime is nevertheless connected. No upgrade or paid allocation selected.
- CUDA/PyTorch smoke test remains unverified: the notebook editor cell content is malformed and the browser interaction did not reliably replace it. Do not execute that cell or start training until a clean diagnostic cell can be entered and CUDA/PyTorch pass.
- Kaggle account settings now visibly show both Phone verification = Verified and Identity verification completed. Kaggle account quota panel shows GPU 00:00 / 30 hrs and TPU 00:00 / 20 hrs; the notebook accelerator menu now offers GPU T4 x2 and says 30 hours remaining.
- Kaggle notebook backend still reports `Permission 'kernels.get' was denied` after attempting to turn on T4 x2, so an active Kaggle kernel is not yet confirmed. No Kaggle compute has been consumed.

## Still in progress / not complete

- Actual cloud GPU hardware profile and measured tokens/second.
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
