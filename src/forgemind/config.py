"""Strict, versioned configuration loading for ForgeMind Core."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


class ConfigurationError(ValueError):
    """Raised when a ForgeMind configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    architecture: str
    vocab_size: int
    context_length: int
    num_layers: int
    hidden_size: int
    num_heads: int
    ffn_size: int
    normalization: str
    positional_encoding: str
    tie_embeddings: bool


@dataclass(frozen=True, slots=True)
class TokenizerConfig:
    vocab_size: int


@dataclass(frozen=True, slots=True)
class TrainConfig:
    seed: int
    batch_size: int
    gradient_accumulation_steps: int
    optimizer: str
    schedule: str
    learning_rate: float
    gradient_clip_norm: float
    validation_interval: int
    checkpoint_interval: int
    max_steps: int
    max_tokens: int
    device: str
    precision: str


@dataclass(frozen=True, slots=True)
class DataConfig:
    manifest_path: str
    language_priorities: tuple[str, ...]
    split_seed: int
    max_sequence_length: int
    preprocessing_version: str
    splits: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    schema_version: int
    model: ModelConfig
    tokenizer: TokenizerConfig
    training: TrainConfig
    data: DataConfig


def _mapping(value: Any, section: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{section} must be a mapping")
    return value


def _keys(value: dict[str, Any], required: set[str], section: str) -> None:
    missing = required - value.keys()
    unknown = value.keys() - required
    if missing:
        raise ConfigurationError(f"{section} missing required keys: {', '.join(sorted(missing))}")
    if unknown:
        raise ConfigurationError(f"{section} contains unknown keys: {', '.join(sorted(unknown))}")


def _positive_int(value: Any, field: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"{field} must be an integer")
    if value < (0 if allow_zero else 1):
        qualifier = "non-negative" if allow_zero else "positive"
        raise ConfigurationError(f"{field} must be {qualifier}")
    return value


def _positive_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ConfigurationError(f"{field} must be positive")
    return float(value)


def _required_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{field} must be a non-empty string")
    return value


def _build_config(raw: Any) -> ProjectConfig:
    root = _mapping(raw, "configuration")
    _keys(root, {"schema_version", "model", "tokenizer", "training", "data"}, "configuration")

    version = _positive_int(root["schema_version"], "schema_version")
    if version != 1:
        raise ConfigurationError(f"unsupported schema_version: {version}")

    model_raw = _mapping(root["model"], "model")
    model_keys = {
        "architecture", "vocab_size", "context_length", "num_layers",
        "hidden_size", "num_heads", "ffn_size", "normalization",
        "positional_encoding", "tie_embeddings",
    }
    _keys(model_raw, model_keys, "model")
    model = ModelConfig(
        architecture=_required_string(model_raw["architecture"], "model.architecture"),
        vocab_size=_positive_int(model_raw["vocab_size"], "model.vocab_size"),
        context_length=_positive_int(model_raw["context_length"], "model.context_length"),
        num_layers=_positive_int(model_raw["num_layers"], "model.num_layers"),
        hidden_size=_positive_int(model_raw["hidden_size"], "model.hidden_size"),
        num_heads=_positive_int(model_raw["num_heads"], "model.num_heads"),
        ffn_size=_positive_int(model_raw["ffn_size"], "model.ffn_size"),
        normalization=_required_string(model_raw["normalization"], "model.normalization"),
        positional_encoding=_required_string(model_raw["positional_encoding"], "model.positional_encoding"),
        tie_embeddings=model_raw["tie_embeddings"],
    )
    if model.hidden_size % model.num_heads:
        raise ConfigurationError("model.hidden_size must be divisible by model.num_heads")
    if model.architecture != "native_decoder":
        raise ConfigurationError("unsupported model.architecture")
    if model.normalization != "rmsnorm":
        raise ConfigurationError("unsupported model.normalization")
    if model.positional_encoding != "learned":
        raise ConfigurationError("unsupported model.positional_encoding")
    if not isinstance(model.tie_embeddings, bool):
        raise ConfigurationError("model.tie_embeddings must be a boolean")

    tokenizer_raw = _mapping(root["tokenizer"], "tokenizer")
    _keys(tokenizer_raw, {"vocab_size"}, "tokenizer")
    tokenizer = TokenizerConfig(
        vocab_size=_positive_int(tokenizer_raw["vocab_size"], "tokenizer.vocab_size")
    )
    if tokenizer.vocab_size != model.vocab_size:
        raise ConfigurationError("model and tokenizer vocabulary sizes must match")

    train_raw = _mapping(root["training"], "training")
    train_keys = {
        "seed", "batch_size", "gradient_accumulation_steps", "optimizer",
        "schedule", "learning_rate", "gradient_clip_norm", "validation_interval",
        "checkpoint_interval", "max_steps", "max_tokens", "device", "precision",
    }
    _keys(train_raw, train_keys, "training")
    training = TrainConfig(
        seed=_positive_int(train_raw["seed"], "training.seed", allow_zero=True),
        batch_size=_positive_int(train_raw["batch_size"], "training.batch_size"),
        gradient_accumulation_steps=_positive_int(train_raw["gradient_accumulation_steps"], "training.gradient_accumulation_steps"),
        optimizer=_required_string(train_raw["optimizer"], "training.optimizer"),
        schedule=_required_string(train_raw["schedule"], "training.schedule"),
        learning_rate=_positive_number(train_raw["learning_rate"], "training.learning_rate"),
        gradient_clip_norm=_positive_number(train_raw["gradient_clip_norm"], "training.gradient_clip_norm"),
        validation_interval=_positive_int(train_raw["validation_interval"], "training.validation_interval"),
        checkpoint_interval=_positive_int(train_raw["checkpoint_interval"], "training.checkpoint_interval"),
        max_steps=_positive_int(train_raw["max_steps"], "training.max_steps"),
        max_tokens=_positive_int(train_raw["max_tokens"], "training.max_tokens"),
        device=_required_string(train_raw["device"], "training.device"),
        precision=_required_string(train_raw["precision"], "training.precision"),
    )
    if training.optimizer != "adamw":
        raise ConfigurationError("unsupported training.optimizer")
    if training.schedule not in {"cosine", "constant"}:
        raise ConfigurationError("unsupported training.schedule")
    if training.device not in {"cpu", "cuda"}:
        raise ConfigurationError("unsupported training.device")
    if training.precision not in {"fp32", "fp16", "bf16"}:
        raise ConfigurationError("unsupported training.precision")
    if training.device == "cpu" and training.precision != "fp32":
        raise ConfigurationError("CPU training currently supports fp32 precision only")

    data_raw = _mapping(root["data"], "data")
    data_keys = {
        "manifest_path", "language_priorities", "split_seed",
        "max_sequence_length", "preprocessing_version", "splits",
    }
    _keys(data_raw, data_keys, "data")
    languages = data_raw["language_priorities"]
    if not isinstance(languages, list) or not languages or any(
        not isinstance(language, str) or not language.strip() for language in languages
    ):
        raise ConfigurationError("data.language_priorities must be a non-empty list of language codes")
    if len(set(languages)) != len(languages):
        raise ConfigurationError("data.language_priorities must not contain duplicates")
    splits_raw = _mapping(data_raw["splits"], "data.splits")
    if "train" not in splits_raw or "validation" not in splits_raw:
        raise ConfigurationError("data.splits must declare train and validation")
    if any(not isinstance(name, str) or not name.strip() for name in splits_raw.values()):
        raise ConfigurationError("data.splits values must be non-empty strings")
    data = DataConfig(
        manifest_path=_required_string(data_raw["manifest_path"], "data.manifest_path"),
        language_priorities=tuple(languages),
        split_seed=_positive_int(data_raw["split_seed"], "data.split_seed", allow_zero=True),
        max_sequence_length=_positive_int(data_raw["max_sequence_length"], "data.max_sequence_length"),
        preprocessing_version=_required_string(data_raw["preprocessing_version"], "data.preprocessing_version"),
        splits=dict(splits_raw),
    )
    if data.max_sequence_length > model.context_length:
        raise ConfigurationError("data.max_sequence_length cannot exceed model.context_length")
    return ProjectConfig(version, model, tokenizer, training, data)


def validate_config(config: ProjectConfig) -> None:
    """Validate an already-constructed config without silently changing it."""
    if config.model.num_heads <= 0:
        raise ConfigurationError("model.num_heads must be positive")
    if config.model.hidden_size % config.model.num_heads:
        raise ConfigurationError("model.hidden_size must be divisible by model.num_heads")
    if config.model.vocab_size != config.tokenizer.vocab_size:
        raise ConfigurationError("model and tokenizer vocabulary sizes must match")
    if "train" not in config.data.splits or "validation" not in config.data.splits:
        raise ConfigurationError("data.splits must declare train and validation")
    if config.training.device == "cpu" and config.training.precision != "fp32":
        raise ConfigurationError("CPU training currently supports fp32 precision only")


def load_config(path: str | Path) -> ProjectConfig:
    """Load a strict YAML configuration and reject unknown or invalid values."""
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    except OSError as exc:
        raise ConfigurationError(f"cannot read configuration: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"invalid YAML configuration: {path}") from exc
    config = _build_config(raw)
    validate_config(config)
    return config
