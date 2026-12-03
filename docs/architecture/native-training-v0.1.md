# Native training engine v0.1

## Scope

This module adds a minimal, reproducible next-token training loop for the ForgeMind-owned dense decoder-only Transformer. It does not claim that a production tokenizer, approved corpus, or trained checkpoint exists.

## Data contract

The caller supplies iterables of integer token batches shaped `[batch, sequence]`, where each sequence contains at least two tokens. The trainer shifts each sequence internally: all but the last token are inputs and all but the first token are labels. Tokenization, corpus licensing, privacy/safety review, document packing, and split isolation remain upstream responsibilities.

## Training behavior

- AdamW optimizer and constant or cosine learning-rate schedule.
- Gradient accumulation and global gradient clipping.
- Next-token cross-entropy loss.
- Bounded validation pass with token-weighted mean loss.
- Explicit CPU/CUDA device selection; CUDA requests fail closed when CUDA is unavailable.
- fp32 on CPU; fp16/bf16 only on CUDA, with bf16 capability check.
- Python/PyTorch RNG seeding.
- Atomic checkpoint replacement, model/optimizer/scheduler state, step/token counters, config, dataset checksum, Git SHA, and RNG state.
- Resume restores optimizer and scheduler as well as model weights.

## Deliberate limitations

- No tokenizer or production corpus adapter is included here.
- No packed-document attention mask or padding-loss mask yet; batches must be pre-packed fixed-length token sequences without padding.
- No distributed training, gradient scaler persistence, or asynchronous checkpointing.
- Checkpoints are runtime artifacts and must not be committed to Git.
- Hyperparameters remain provisional until measured on a verified free cloud accelerator.

## Safety

The trainer never allocates a runtime or requests paid compute. A CUDA config only uses an already-available CUDA device. Free provider quotas and runtime policies must be respected.
