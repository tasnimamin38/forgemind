"""Deterministic, fixture-first corpus preparation with governance reporting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from forgemind.config import DataConfig
from forgemind.data.manifest import DatasetRecord, ManifestError, _parse_record


@dataclass(frozen=True, slots=True)
class PreparedCorpus:
    splits: dict[str, list[dict[str, Any]]]
    report: dict[str, Any]
    checksum: str


def _auto_split(document_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{document_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def _as_document(record: DatasetRecord) -> dict[str, Any]:
    return {
        "document_id": record.document_id,
        "dataset_id": record.dataset_id,
        "languages": list(record.languages),
        "domains": list(record.domains),
        "text": record.text,
        "source_uri": record.source_uri,
        "license_id": record.license_id,
        "attribution": record.attribution,
        "checksum": record.checksum,
        "preprocessing_version": record.preprocessing_version,
    }


def prepare_corpus(config: DataConfig) -> PreparedCorpus:
    """Prepare deterministic splits and explicit governance counts from a manifest."""
    path = Path(config.manifest_path)
    try:
        raw_records = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ManifestError(f"cannot read manifest: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ManifestError(f"invalid JSON manifest: {path}") from exc
    if not isinstance(raw_records, list):
        raise ManifestError("manifest root must be a list")

    before: dict[str, int] = {}
    after: dict[str, int] = {}
    rejected_by_reason: dict[str, int] = {}
    quarantined_by_reason: dict[str, int] = {}
    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    seen_ids: set[str] = set()
    accepted_count = 0
    rejected_count = 0
    quarantined_count = 0

    for raw in raw_records:
        if isinstance(raw, dict) and isinstance(raw.get("languages"), list):
            for language in raw["languages"]:
                if isinstance(language, str) and language.strip():
                    before[language] = before.get(language, 0) + 1

        try:
            record = _parse_record(raw)
            if record.document_id in seen_ids:
                raise ManifestError(f"duplicate document_id: {record.document_id}")
            seen_ids.add(record.document_id)
        except ManifestError as exc:
            rejected_count += 1
            reason = str(exc).split(":", 1)[0]
            rejected_by_reason[reason] = rejected_by_reason.get(reason, 0) + 1
            continue

        quarantine_reasons = []
        if record.privacy_review != "passed":
            quarantine_reasons.append(f"privacy_review:{record.privacy_review}")
        if record.safety_review != "passed":
            quarantine_reasons.append(f"safety_review:{record.safety_review}")
        if quarantine_reasons:
            quarantined_count += 1
            for reason in quarantine_reasons:
                quarantined_by_reason[reason] = quarantined_by_reason.get(reason, 0) + 1
            continue

        accepted_count += 1
        for language in record.languages:
            after[language] = after.get(language, 0) + 1
        split_name = record.split if record.split != "auto" else _auto_split(
            record.document_id, config.split_seed
        )
        splits[split_name].append(_as_document(record))

    for values in splits.values():
        values.sort(key=lambda item: item["document_id"])

    canonical = json.dumps(splits, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    checksum = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    report = {
        "accepted": {
            "count": accepted_count,
            "by_language": dict(sorted(after.items())),
        },
        "rejected": {
            "count": rejected_count,
            "by_reason": dict(sorted(rejected_by_reason.items())),
        },
        "quarantined": {
            "count": quarantined_count,
            "by_reason": dict(sorted(quarantined_by_reason.items())),
        },
        "language_counts": {
            "before_filtering": dict(sorted(before.items())),
            "after_filtering": dict(sorted(after.items())),
        },
        "split_counts": {name: len(values) for name, values in splits.items()},
        "preprocessing_version": config.preprocessing_version,
    }
    return PreparedCorpus(splits=splits, report=report, checksum=checksum)
