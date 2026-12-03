"""Small native decoder-only Transformer implemented with PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class NativeConfig:
    vocab_size: int
    context_length: int
    num_layers: int
    hidden_size: int
    num_heads: int
    ffn_size: int
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        for field_name in (
            "vocab_size",
            "context_length",
            "num_layers",
            "hidden_size",
            "num_heads",
            "ffn_size",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1)")

    @classmethod
    def initial_native(cls) -> "NativeConfig":
        """Provisional ~11M parameter preset; revise only with measured evidence."""
        return cls(
            vocab_size=16_000,
            context_length=512,
            num_layers=8,
            hidden_size=256,
            num_heads=8,
            ffn_size=768,
            dropout=0.0,
            tie_embeddings=True,
        )


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value: Tensor) -> Tensor:
        normalized = value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normalized * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, config: NativeConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.output = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, value: Tensor) -> Tensor:
        batch_size, sequence_length, width = value.shape
        qkv = self.qkv(value).view(
            batch_size, sequence_length, 3, self.num_heads, self.head_dim
        )
        query, key, content = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        content = content.transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            query,
            key,
            content,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, width
        )
        return self.output(attended)


class SwiGLU(nn.Module):
    def __init__(self, config: NativeConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(config.hidden_size, config.ffn_size)
        self.up = nn.Linear(config.hidden_size, config.ffn_size)
        self.down = nn.Linear(config.ffn_size, config.hidden_size)

    def forward(self, value: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(value)) * self.up(value))


class TransformerBlock(nn.Module):
    def __init__(self, config: NativeConfig) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size)
        self.mlp = SwiGLU(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, value: Tensor) -> Tensor:
        value = value + self.dropout(self.attention(self.attention_norm(value)))
        value = value + self.dropout(self.mlp(self.mlp_norm(value)))
        return value


class NativeTransformer(nn.Module):
    """ForgeMind-owned dense causal language model, initialized from scratch."""

    def __init__(self, config: NativeConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.context_length, config.hidden_size)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.token_embeddings.weight

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        sequence_length = input_ids.shape[1]
        if sequence_length > self.config.context_length:
            raise ValueError(
                f"input sequence exceeds context_length={self.config.context_length}"
            )
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer tensor dtype")

        positions = torch.arange(sequence_length, device=input_ids.device)
        value = self.token_embeddings(input_ids) + self.position_embeddings(positions)
        for block in self.blocks:
            value = block(value)
        return self.lm_head(self.final_norm(value))

    def parameter_count(self, trainable_only: bool = False) -> int:
        parameters = self.parameters()
        if trainable_only:
            return sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
        return sum(parameter.numel() for parameter in parameters)
