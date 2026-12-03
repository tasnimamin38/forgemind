"""Reproducible next-token training engine for ForgeMind Native."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import random
import tempfile
from typing import Iterable, Iterator

import torch
from torch import Tensor, nn

from forgemind.config import TrainConfig
from forgemind.models.native import NativeTransformer


@dataclass(frozen=True, slots=True)
class StepMetrics:
    step: int
    train_loss: float
    validation_loss: float | None
    tokens_seen: int
    learning_rate: float


@dataclass(frozen=True, slots=True)
class TrainingResult:
    completed_steps: int
    tokens_seen: int
    metrics: tuple[StepMetrics, ...]
    checkpoint_path: str | None


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch generators for repeatable runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device_for(config: TrainConfig) -> torch.device:
    if config.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("training.device is cuda but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cpu")


def _precision_dtype(config: TrainConfig, device: torch.device) -> torch.dtype | None:
    if config.precision == "fp32":
        return None
    if device.type != "cuda":
        raise ValueError("fp16 and bf16 training require CUDA")
    if config.precision == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but the active CUDA device does not support it")
        return torch.bfloat16
    return torch.float16


def _next_batch(iterator: Iterator[Tensor], source: Iterable[Tensor]) -> tuple[Tensor, Iterator[Tensor]]:
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(source)
        try:
            return next(iterator), iterator
        except StopIteration as exc:
            raise ValueError("training and validation iterables must not be empty") from exc


def _loss_for_batch(model: NativeTransformer, batch: Tensor, device: torch.device,
                    autocast_dtype: torch.dtype | None) -> Tensor:
    if batch.ndim != 2 or batch.shape[1] < 2:
        raise ValueError("each token batch must have shape [batch, sequence>=2]")
    batch = batch.to(device=device, dtype=torch.long, non_blocking=True)
    inputs, targets = batch[:, :-1], batch[:, 1:]
    with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                        enabled=autocast_dtype is not None):
        logits = model(inputs)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)
        )
    return loss


@torch.no_grad()
def evaluate(model: NativeTransformer, batches: Iterable[Tensor], device: torch.device,
             autocast_dtype: torch.dtype | None = None, max_batches: int = 32) -> float:
    """Return token-weighted mean next-token loss over a bounded validation pass."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    iterator = iter(batches)
    for _ in range(max_batches):
        try:
            batch = next(iterator)
        except StopIteration:
            break
        loss = _loss_for_batch(model, batch, device, autocast_dtype)
        token_count = batch.shape[0] * (batch.shape[1] - 1)
        total_loss += float(loss.item()) * token_count
        total_tokens += token_count
    model.train(was_training)
    if total_tokens == 0:
        raise ValueError("validation iterable produced no batches")
    return total_loss / total_tokens


def _atomic_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: str | Path, model: NativeTransformer, optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
                    map_location: str | torch.device = "cpu",
                    scaler: torch.amp.GradScaler | None = None) -> tuple[int, int]:
    """Restore model/optimizer/scheduler and RNG state; return (step, tokens_seen)."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported checkpoint format")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    random.setstate(payload["rng"]["python"])
    torch.set_rng_state(payload["rng"]["torch_cpu"])
    if torch.cuda.is_available() and payload["rng"].get("torch_cuda"):
        torch.cuda.set_rng_state_all(payload["rng"]["torch_cuda"])
    return int(payload["step"]), int(payload["tokens_seen"])


def train(model: NativeTransformer, train_batches: Iterable[Tensor],
          validation_batches: Iterable[Tensor], config: TrainConfig,
          checkpoint_path: str | Path | None = None, dataset_checksum: str | None = None,
          git_sha: str | None = None, resume_from: str | Path | None = None) -> TrainingResult:
    """Train a model using next-token loss with validation and atomic checkpoints.

    Batches contain token IDs including the final target token, shape [B, T+1].
    The caller owns tokenization, data loading, and provenance validation.
    """
    seed_everything(config.seed)
    device = _device_for(config)
    autocast_dtype = _precision_dtype(config, device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    def lr_lambda(step: int) -> float:
        if config.schedule == "constant":
            return 1.0
        progress = min(step / max(config.max_steps, 1), 1.0)
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * torch.pi)).item())

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=autocast_dtype == torch.float16)
    start_step = 0
    tokens_seen = 0
    if resume_from is not None:
        start_step, tokens_seen = load_checkpoint(
            resume_from, model, optimizer, scheduler, map_location=device, scaler=scaler
        )
        if start_step > config.max_steps:
            raise ValueError("checkpoint step exceeds configured max_steps")

    train_iterator = iter(train_batches)
    metrics: list[StepMetrics] = []
    model.train()
    last_checkpoint: str | None = None

    for step in range(start_step + 1, config.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        batch_tokens = 0
        for _ in range(config.gradient_accumulation_steps):
            batch, train_iterator = _next_batch(train_iterator, train_batches)
            loss = _loss_for_batch(model, batch, device, autocast_dtype)
            scaler.scale(loss / config.gradient_accumulation_steps).backward()
            accumulated_loss += float(loss.detach().item())
            batch_tokens += batch.shape[0] * (batch.shape[1] - 1)

        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip_norm)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
        tokens_seen += batch_tokens
        train_loss = accumulated_loss / config.gradient_accumulation_steps

        validation_loss = None
        if step % config.validation_interval == 0 or step == config.max_steps:
            validation_loss = evaluate(
                model, validation_batches, device, autocast_dtype
            )
        current_lr = float(optimizer.param_groups[0]["lr"])
        metrics.append(StepMetrics(step, train_loss, validation_loss, tokens_seen, current_lr))

        should_save = checkpoint_path is not None and (
            step % config.checkpoint_interval == 0 or step == config.max_steps
        )
        if should_save:
            path = Path(checkpoint_path)
            payload = {
                "format_version": 1,
                "step": step,
                "tokens_seen": tokens_seen,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "model_config": asdict(model.config),
                "config": asdict(config),
                "dataset_checksum": dataset_checksum,
                "git_sha": git_sha,
                "rng": {
                    "python": random.getstate(),
                    "torch_cpu": torch.get_rng_state(),
                    "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                },
            }
            _atomic_checkpoint(path, payload)
            last_checkpoint = str(path)

        if tokens_seen >= config.max_tokens:
            break

    return TrainingResult(
        completed_steps=metrics[-1].step if metrics else start_step,
        tokens_seen=tokens_seen,
        metrics=tuple(metrics),
        checkpoint_path=last_checkpoint,
    )
