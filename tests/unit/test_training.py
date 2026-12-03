from dataclasses import replace

import pytest
import torch

from forgemind.config import load_config
from forgemind.models.native import NativeConfig, NativeTransformer
from forgemind.training import evaluate, load_checkpoint, train


def tiny_model():
    return NativeTransformer(NativeConfig(
        vocab_size=31, context_length=8, num_layers=1,
        hidden_size=16, num_heads=4, ffn_size=32,
    ))


def tiny_config():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    base = load_config(root / "configs/training/cpu-smoke.yaml")
    return replace(
        base.training,
        seed=123,
        batch_size=2,
        gradient_accumulation_steps=1,
        validation_interval=1,
        checkpoint_interval=1,
        max_steps=2,
        max_tokens=10_000,
        device="cpu",
        precision="fp32",
    )


def batches():
    generator = torch.Generator().manual_seed(9)
    return [torch.randint(0, 31, (2, 7), generator=generator) for _ in range(2)]


def test_cpu_training_runs_validation_and_writes_checkpoint(tmp_path):
    model = tiny_model()
    checkpoint = tmp_path / "native.pt"
    result = train(
        model, batches(), batches(), tiny_config(),
        checkpoint_path=checkpoint, dataset_checksum="fixture-sha", git_sha="test-sha",
    )

    assert result.completed_steps == 2
    assert result.tokens_seen == 24
    assert len(result.metrics) == 2
    assert all(metric.validation_loss is not None for metric in result.metrics)
    assert checkpoint.is_file()


def test_checkpoint_restores_model_and_optimizer_state(tmp_path):
    model = tiny_model()
    config = tiny_config()
    checkpoint = tmp_path / "native.pt"
    train(model, batches(), batches(), config, checkpoint_path=checkpoint)

    restored = tiny_model()
    optimizer = torch.optim.AdamW(restored.parameters(), lr=config.learning_rate)
    step, tokens = load_checkpoint(checkpoint, restored, optimizer)

    assert step == 2
    assert tokens == 24
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(left, right)


def test_cuda_config_fails_closed_when_cuda_is_unavailable(monkeypatch):
    from forgemind import training
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = replace(tiny_config(), device="cuda")

    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        training.train(tiny_model(), batches(), batches(), config)


def test_evaluate_rejects_empty_validation_iterable():
    with pytest.raises(ValueError, match="no batches"):
        evaluate(tiny_model(), [], torch.device("cpu"))
