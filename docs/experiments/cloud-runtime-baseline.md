# Cloud Runtime Environment Baseline

## Purpose

Record the actual environment allocated to ForgeMind in a user-authorized Google
Colab or Kaggle notebook. This is a runtime observation, not a promise of future
GPU availability or quota.

## Safety boundary

- Run `python scripts/environment_report.py` only inside the active Colab or
  Kaggle notebook runtime.
- The script refuses to run outside those two environments.
- Never run it on the owner's laptop.
- The report intentionally omits usernames, home-directory paths, environment
  variable values, credentials, and tokens.
- Do not commit raw runtime reports automatically. Review them first and retain
  only non-sensitive hardware/version facts needed for reproducibility.
- GitHub Actions is used for CPU-only tests, not as a substitute for a Colab or
  Kaggle training profile.

## Required evidence before choosing model dimensions

Capture and review:

- Python and platform version
- CPU logical count
- RAM total and available
- accelerator type, model name, capability, and VRAM when exposed
- installed PyTorch version
- runtime provider (Colab or Kaggle)

If an optional probe is unavailable, the report must say `unavailable`; it
must not infer or invent a value.

## Current status

- Colab: notebook exists, but a GPU runtime has not yet been connected.
- Kaggle: notebook exists, but GPU accelerator availability is not yet enabled
  or confirmed in the account UI.
- No training runtime has been allocated and no training has started.
- Exact model dimensions, batch size, context length, precision, and training
  schedule remain undecided until a real cloud runtime is measured.

## Reproducibility record

When a runtime is actually measured, record the report together with:

- Git commit SHA
- Python and framework versions
- notebook URL and provider
- UTC timestamp
- whether the session was CPU or GPU
- any unavailable fields and their reasons

Do not include access tokens, account identifiers, or private file paths.
