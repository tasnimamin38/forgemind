from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgemind.data.manifest import ManifestError, load_manifest


def valid_record(document_id: str = "doc-1", **overrides):
    record = {
        "document_id": document_id,
        "dataset_id": "synthetic-en",
        "source_name": "ForgeMind synthetic fixture",
        "source_uri": "fixture://forgemind/en",
        "license_id": "CC0-1.0",
        "license_evidence": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution": "Synthetic text generated for ForgeMind tests",
        "languages": ["en"],
        "domains": ["general"],
        "collection_method": "synthetic_fixture",
        "collection_date": "2026-12-03",
        "checksum": "sha256:placeholder",
        "preprocessing_version": "0.1.0",
        "split": "auto",
        "privacy_review": "passed",
        "safety_review": "passed",
        "text": f"Synthetic fixture sentence {document_id}.",
    }
    record.update(overrides)
    return record


def write_manifest(path: Path, records):
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return path


def test_accepts_fully_described_redistributable_fixture_record(tmp_path: Path):
    records = load_manifest(write_manifest(tmp_path / "manifest.json", [valid_record()]))

    assert len(records) == 1
    assert records[0].document_id == "doc-1"
    assert records[0].license_id == "CC0-1.0"


@pytest.mark.parametrize(
    "overrides",
    [
        {"license_id": "UNKNOWN"},
        {"license_evidence": ""},
    ],
)
def test_rejects_production_eligible_record_without_license_evidence(tmp_path: Path, overrides):
    path = write_manifest(tmp_path / "manifest.json", [valid_record(**overrides)])

    with pytest.raises(ManifestError, match="license"):
        load_manifest(path)


def test_rejects_duplicate_document_ids(tmp_path: Path):
    path = write_manifest(
        tmp_path / "manifest.json",
        [valid_record("same-id"), valid_record("same-id")],
    )

    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(path)
