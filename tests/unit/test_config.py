from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from forgemind.config import ConfigurationError, load_config, validate_config


VALID_CONFIG = {
    "schema_version": 1,
    "model": {
        "architecture": "native_decoder",
        "vocab_size": 97,
        "context_length": 16,
        "num_layers": 2,
        "hidden_size": 32,
        "num_heads": 4,
        "ffn_size": 96,
        "normalization": "rmsnorm",
        "positional_encoding": "learned",
        "tie_embeddings": True,
    },
    "tokenizer": {"vocab_size": 97},
    "training": {
        "seed": 7,
        "batch_size": 2,
        "gradient_accumulation_steps": 1,
        "optimizer": "adamw",
        "schedule": "cosine",
        "learning_rate": 0.0003,
        "gradient_clip_norm": 1.0,
        "validation_interval": 5,
        "checkpoint_interval": 5,
        "max_steps": 10,
        "max_tokens": 1000,
        "device": "cpu",
        "precision": "fp32",
    },
    "data": {
        "manifest_path": "configs/data/fixture-manifest.json",
        "language_priorities": ["en", "bn"],
        "split_seed": 7,
        "max_sequence_length": 16,
        "preprocessing_version": "0.1.0",
        "splits": {"train": "train", "validation": "validation"},
    },
}


def write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_loads_valid_tiny_cpu_configuration(tmp_path: Path):
    config = load_config(write_config(tmp_path, VALID_CONFIG))

    assert config.schema_version == 1
    assert config.model.vocab_size == 97
    assert config.training.device == "cpu"
    assert config.training.precision == "fp32"
    assert config.data.splits["train"] == "train"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("vocab_size", 0),
        ("context_length", -1),
        ("num_layers", 0),
        ("hidden_size", 0),
        ("num_heads", 0),
        ("ffn_size", -4),
    ],
)
def test_rejects_non_positive_model_dimensions(tmp_path: Path, field: str, value: int):
    payload = {**VALID_CONFIG, "model": {**VALID_CONFIG["model"], field: value}}

    with pytest.raises(ConfigurationError, match=field):
        load_config(write_config(tmp_path, payload))


def test_rejects_hidden_width_not_divisible_by_attention_heads(tmp_path: Path):
    payload = {
        **VALID_CONFIG,
        "model": {**VALID_CONFIG["model"], "hidden_size": 30},
    }

    with pytest.raises(ConfigurationError, match="divisible"):
        load_config(write_config(tmp_path, payload))


def test_rejects_model_tokenizer_vocabulary_mismatch(tmp_path: Path):
    payload = {
        **VALID_CONFIG,
        "tokenizer": {"vocab_size": 98},
    }

    with pytest.raises(ConfigurationError, match="vocabulary"):
        load_config(write_config(tmp_path, payload))


def test_rejects_unknown_configuration_keys(tmp_path: Path):
    payload = {**VALID_CONFIG, "training": {**VALID_CONFIG["training"], "mystery": True}}

    with pytest.raises(ConfigurationError, match="unknown"):
        load_config(write_config(tmp_path, payload))


def test_rejects_unsupported_cpu_float16_combination(tmp_path: Path):
    payload = {
        **VALID_CONFIG,
        "training": {**VALID_CONFIG["training"], "precision": "fp16"},
    }

    with pytest.raises(ConfigurationError, match="precision"):
        load_config(write_config(tmp_path, payload))


def test_rejects_missing_train_or_validation_split(tmp_path: Path):
    payload = {
        **VALID_CONFIG,
        "data": {
            **VALID_CONFIG["data"],
            "splits": {"train": "train"},
        },
    }

    with pytest.raises(ConfigurationError, match="validation"):
        load_config(write_config(tmp_path, payload))


def test_validate_config_rejects_invalid_mutated_dataclass():
    config = load_config_from_mapping_for_validation()

    object.__setattr__(config.model, "num_heads", 0)
    with pytest.raises(ConfigurationError, match="num_heads"):
        validate_config(config)


def load_config_from_mapping_for_validation():
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        return load_config(write_config(Path(directory), VALID_CONFIG))


def test_committed_cpu_smoke_configuration_loads():
    repository_root = Path(__file__).resolve().parents[2]
    config = load_config(repository_root / "configs/training/cpu-smoke.yaml")

    assert config.model.context_length == 16
    assert config.training.device == "cpu"
    assert config.data.splits["train"] == "train"
