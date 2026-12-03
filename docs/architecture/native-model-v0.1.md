# ForgeMind Native Transformer v0.1 — Initial Implementation

## Status

The first executable Native model implementation exists on
`feat/cloud-only-foundation`. It is an original dense decoder-only Transformer
implementation written for ForgeMind and initialized from random weights. No
external foundation model or pretrained weights are used.

This is an engineering baseline, not a claim of useful language capability.
It has not been trained on a real corpus.

## Architecture

- Decoder-only causal Transformer
- Pre-norm residual blocks
- RMSNorm
- Causal scaled dot-product self-attention
- SwiGLU feed-forward network
- Learned token and position embeddings
- Tied input embedding / output projection by default
- PyTorch implementation
- Causal attention enforced by the attention operator, not by a caller-supplied
  mask

## Provisional initial preset

| Setting | Value |
|---|---:|
| Vocabulary size | 16,000 |
| Context length | 512 |
| Transformer layers | 8 |
| Hidden width | 256 |
| Attention heads | 8 |
| SwiGLU width | 768 |
| Dropout | 0.0 |
| Embedding tying | enabled |
| Total parameters | **11,069,696** |

The preset satisfies the approved 8–15M initial parameter target. These
dimensions are provisional engineering defaults used to instantiate and test
the architecture. They are not a final training configuration: hardware
profiling, tokenizer/corpus analysis, and a measured memory budget may require
adjustments before substantive training.

## Implemented contracts

- Input token tensor: integer `[batch, sequence]`
- Output logits: `[batch, sequence, vocabulary]`
- Sequence length cannot exceed configured context length
- Future tokens cannot affect earlier-position logits
- Parameter count includes tied parameters only once, as PyTorch registers the
  shared parameter once
- Model starts from random initialization
- No tokenizer, corpus pipeline, trainer, checkpoint format, or inference API is
  claimed complete yet

## Tests

The CPU CI suite checks output shapes, causal behavior, finite gradients,
context-length validation, integer input validation, tied embeddings, and the
exact initial parameter count. These are correctness checks only; they do not
measure language quality or training convergence.

## Next implementation steps

1. Typed model/training/data configuration and package dependency policy
2. Tokenizer interface and deterministic tiny fixture tokenizer
3. Causal next-token objective and training loop
4. Atomic checkpoint save/load/resume
5. One tiny CPU fixture training run
6. Cloud GPU compatibility and training smoke run after a free or explicitly
   approved paid runtime is allocated
