# ForgeMind Core v0.1 — execution progress

Branch: feat/cloud-only-foundation
Current verified branch head at last check: b30ba7c1b7553cfa5195011ba90617ea6cd15e86 (subsequent documentation commits are being added).

## Completed implementation work

- Cloud-only runtime environment report utility with Colab/Kaggle detection.
- Privacy-safe report fields; no environment values, user paths, or secrets serialized.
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

## Verification

- Latest verified CI for commit b30ba7c1b7553cfa5195011ba90617ea6cd15e86: [run 47084007723](https://github.com/tasnimamin38/forgemind/actions/runs/47084007723), conclusion success.
- The job log confirms **32 unit tests passed** and the committed CPU smoke configuration loaded successfully.
- This is CPU test evidence only; it is not a real-corpus training run or GPU benchmark.

## Current runtime status

- Kaggle was opened through the owner's existing Chrome Remote Debugging connection.
- The ForgeMind Kaggle notebook currently shows None as selected; GPU T4 x2 and TPU v5e-8 are disabled in the Settings menu.
- No accelerator has been allocated and no training has started. The cause of the disabled GPU options is not verified.
- No Kaggle connector tool is exposed in the current connected tool set; the browser route is being used instead.
- Google Colab remains a possible free fallback, but free GPU access is dynamic and not guaranteed.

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
