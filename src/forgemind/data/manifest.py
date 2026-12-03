"""Strict dataset provenance manifest parsing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path
from typing import Any


class ManifestError(ValueError):
    """Raised when a dataset manifest record is malformed or ineligible."""


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    document_id: str
    dataset_id: str
    source_name: str
    source_uri: str
    license_id: str
    license_evidence: str
    attribution: str
    languages: tuple[str, ...]
    domains: tuple[str, ...]
    collection_method: str
    collection_date: str
    checksum: str
    preprocessing_version: str
    split: str
    privacy_review: str
    safety_review: str
    text: str


_REQUIRED_KEYS = {
    "document_id", "dataset_id", "source_name", "source_uri", "license_id",
    "license_evidence", "attribution", "languages", "domains",
    "collection_method", "collection_date", "checksum",
    "preprocessing_version", "split", "privacy_review", "safety_review", "text",
}
_ALLOWED_PRODUCTION_LICENSES = {"CC0-1.0", "CC-BY-4.0"}
_ALLOWED_SPLITS = {"auto", "train", "validation", "test"}
_ALLOWED_REVIEW_STATES = {"passed", "pending", "quarantined", "failed"}


def _non_empty_string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError(f"{field} must be a non-empty string")
    return value.strip()


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ManifestError(f"{field} must be a non-empty list")
    items = tuple(_non_empty_string(item, field) for item in value)
    if len(items) != len(set(items)):
        raise ManifestError(f"{field} must not contain duplicates")
    return items


def _parse_record(raw: Any) -> DatasetRecord:
    if not isinstance(raw, dict):
        raise ManifestError("manifest record must be an object")
    missing = _REQUIRED_KEYS - raw.keys()
    unknown = raw.keys() - _REQUIRED_KEYS
    if missing:
        raise ManifestError(f"record missing required fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ManifestError(f"record contains unknown fields: {', '.join(sorted(unknown))}")

    license_id = _non_empty_string(raw["license_id"], "license_id")
    license_evidence = _non_empty_string(raw["license_evidence"], "license_evidence")
    if license_id not in _ALLOWED_PRODUCTION_LICENSES:
        raise ManifestError(f"license is not approved for production training: {license_id}")

    collection_date = _non_empty_string(raw["collection_date"], "collection_date")
    try:
        date.fromisoformat(collection_date)
    except ValueError as exc:
        raise ManifestError("collection_date must use ISO YYYY-MM-DD format") from exc

    split = _non_empty_string(raw["split"], "split")
    if split not in _ALLOWED_SPLITS:
        raise ManifestError(f"unsupported split: {split}")

    privacy_review = _non_empty_string(raw["privacy_review"], "privacy_review")
    safety_review = _non_empty_string(raw["safety_review"], "safety_review")
    if privacy_review not in _ALLOWED_REVIEW_STATES:
        raise ManifestError(f"unsupported privacy_review state: {privacy_review}")
    if safety_review not in _ALLOWED_REVIEW_STATES:
        raise ManifestError(f"unsupported safety_review state: {safety_review}")

    return DatasetRecord(
        document_id=_non_empty_string(raw["document_id"], "document_id"),
        dataset_id=_non_empty_string(raw["dataset_id"], "dataset_id"),
        source_name=_non_empty_string(raw["source_name"], "source_name"),
        source_uri=_non_empty_string(raw["source_uri"], "source_uri"),
        license_id=license_id,
        license_evidence=license_evidence,
        attribution=_non_empty_string(raw["attribution"], "attribution"),
        languages=_string_tuple(raw["languages"], "languages"),
        domains=_string_tuple(raw["domains"], "domains"),
        collection_method=_non_empty_string(raw["collection_method"], "collection_method"),
        collection_date=collection_date,
        checksum=_non_empty_string(raw["checksum"], "checksum"),
        preprocessing_version=_non_empty_string(raw["preprocessing_version"], "preprocessing_version"),
        split=split,
        privacy_review=privacy_review,
        safety_review=safety_review,
        text=_non_empty_string(raw["text"], "text"),
    )


def load_manifest(path: str | Path) -> list[DatasetRecord]:
    """Load a manifest, rejecting malformed, duplicate, or unlicensed records."""
    try:
        raw_records = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ManifestError(f"cannot read manifest: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"invalid JSON manifest: {path}") from exc

    if not isinstance(raw_records, list):
        raise ManifestError("manifest root must be a list")

    records: list[DatasetRecord] = []
    seen_ids: set[str] = set()
    for raw in raw_records:
        record = _parse_record(raw)
        if record.document_id in seen_ids:
            raise ManifestError(f"duplicate document_id: {record.document_id}")
        seen_ids.add(record.document_id)
        records.append(record)
    return records
