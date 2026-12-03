# ForgeMind Core v0.1 — Free-Only compute and training plan

## Binding resource policy

- Free resources only: Kaggle free notebooks, Google Colab free tier, and other genuinely free cloud tiers with no trial that silently converts to paid usage.
- Never create a paid GPU instance, paid storage, paid API call, or paid subscription.
- If free capacity is unavailable or quota is exhausted, stop and wait. Do not fall back to a paid provider.
- All code remains in GitHub. Training data, checkpoints and weights are stored only in approved cloud storage or attached model artifacts; temporary runtime storage is ephemeral.
- Do not use the owner's laptop for code, data, profiling, training, or model artifacts.
- Do not bypass provider quotas, idle timeouts, queues, or notebook policies.

## Model size correction

The current provisional Native preset is exactly 11,069,696 parameters (about 11.07M), not 11.7M. The parameter count is confirmed by the model unit test. This is a code/configuration target, not evidence of trained capability.

## Training duration: planning estimates, not promises

Parameter count alone cannot determine training hours. Duration depends on actual accelerator, effective tokens/second, context length, batch/gradient accumulation, precision, data-loader throughput, evaluation/checkpoint overhead, and the number of tokens processed.

For planning only, the conventional 20 training tokens per parameter heuristic gives roughly 221 million tokens for 11.07M parameters. This is not a universal optimum, especially for a small multilingual model; the real target must be selected after corpus and hardware measurements.

Illustrative wall-clock planning ranges for a single modest free GPU (e.g. P100/T4-class) are deliberately broad:

| Processed tokens | Initial planning range |
|---:|---:|
| 25M | 0.5–2 hours |
| 100M | 2–6 hours |
| 220M | 4–14 hours |
| 500M | 10–32+ hours |

These are rough engineering estimates, not benchmark results. They must be replaced by a measured 5–10 minute throughput pilot on the actual free runtime. If measured throughput is lower, revise the plan; do not promise completion inside one session.

## Free-runtime constraints

- Kaggle's current notebook documentation describes a 12-hour maximum CPU/GPU session; its GPU tips page separately describes up to 30 GPU hours per week and 9-hour sessions. These published pages differ, and actual account quota/availability is authoritative.
- Google Colab free resources are dynamic, not guaranteed; its FAQ says free notebooks may run for at most 12 hours depending on availability and usage.
- The Kaggle notebook connected for ForgeMind currently displays None selected and disabled GPU T4 x2 / TPU v5e-8 options. A GPU has not been allocated. The reason is not yet verified; do not infer that quota, identity verification, or account restrictions are the cause.

## Recommended execution stages

1. Finish code and deterministic CPU tests in GitHub Actions.
2. Prepare and audit a small real corpus sample in an available free notebook.
3. Verify an actual free GPU is selectable and connected.
4. Run a short throughput/memory pilot; save logs and environment metadata.
5. Choose token budget and training schedule from measured throughput.
6. Train in resumable chunks with atomic checkpoints and validation.
7. Resume only on free compute. If the quota ends, wait for reset or another free tier.
8. Evaluate held-out English and Bengali tasks separately. Report limitations honestly.

## Capability expectations

A well-trained 11M model may learn basic language patterns, short-form continuation, simple formatting and narrow patterns represented repeatedly in its corpus. It should not be described as an advanced general assistant, reliable expert, strong coding model, or reasoning system without benchmark evidence. More training can improve fit to the data but cannot compensate for insufficient model capacity, weak data, or poor evaluation.

The v0.1 success criterion is a reproducible, genuinely trained Native model with saved weights, loss curves, dataset provenance, and transparent evaluation—not a claim of frontier-level intelligence.
