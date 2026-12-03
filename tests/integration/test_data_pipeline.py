from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from forgemind.config import load_config
from forgemind.data.pipeline import prepare_corpus


def record(document_id: str, language: str = "en", **overrides):
    value = {
        "document_id": document_id,
        "dataset_id": f"synthetic-{language}",
        "source_name": "ForgeMind synthetic fixture",
        "source_uri": f"fixture://forgemind/{language}",
        "license_id": "CC0-1.0",
        "license_evidence": "https://creativecommons.org/publicdomain/zero/1.0/",
        "attribution": "Synthetic text generated for ForgeMind tests",
        "languages": [language],
        "domains": ["general"],
        "collection_method": "synthetic_fixture",
        "collection_date": "2026-12-03",
        "checksum": f"sha256:{document_id}",
        "preprocessing_version": "0.1.0",
        "split": "auto",
        "privacy_review": "passed",
        "safety_review": "passed",
        "text": f"Fixture sentence {document_id} in {language}.",
    }
    value.update(overrides)
    return value


def make_config(tmp_path: Path, manifest_path: Path):
    root = Path(__file__).resolve().parents[2]
    base = load_config(root / "configs/training/cpu-smoke.yaml")
    return replace(base.data, manifest_path=str(manifest_path))


def test_quarantined_records_are_counted_but_never_emitted(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    records = [
        record("accepted-1"),
        record("quarantined-1", privacy_review="quarantined"),
    ]
    manifest.write_text(json.dumps(records), encoding="utf-8")

    corpus = prepare_corpus(make_config(tmp_path, manifest))

    emitted_ids = {
        item["document_id"]
        for split_records in corpus.splits.values()
        for item in split_records
    }
    assert "quarantined-1" not in emitted_ids
    assert corpus.report["quarantined"]["count"] == 1


def test_splits_are_disjoint_and_preparation_is_deterministic(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    records = [record(f"doc-{index}", "en" if index % 2 else "bn", languages=["en", "bn"] if index % 2 else ["bn"]) for index in range(60)]
    manifest.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    config = make_config(tmp_path, manifest)

    first = prepare_corpus(config)
    second = prepare_corpus(config)

    split_ids = {
        split: {item["document_id"] for item in values}
        for split, values in first.splits.items()
    }
    assert split_ids["train"].isdisjoint(split_ids["validation"])
    assert split_ids["train"].isdisjoint(split_ids["test"])
    assert split_ids["validation"].isdisjoint(split_ids["test"])
    assert first.checksum == second.checksum


def test_report_includes_language_counts_before_and_after_filtering(tmp_path: Path):
    manifest = tmp_path / "manifest.json"
    records = [
        record("en-1", "en"),
        record("bn-1", "bn", languages=["bn"]),
        record("bn-private", "bn", languages=["bn"], privacy_review="quarantined"),
    ]
    manifest.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    corpus = prepare_corpus(make_config(tmp_path, manifest))

    assert corpus.report["language_counts"]["before_filtering"]["bn"] == 2
    assert corpus.report["language_counts"]["after_filtering"]["bn"] == 1


def test_pipeline_cli_emits_machine_readable_governance_report():
    import json
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "forgemind.data.pipeline",
            "--config",
            "configs/training/cpu-smoke.yaml",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["accepted"]["count"] == 3
    assert report["quarantined"]["count"] == 1
    assert report["split_counts"]["train"] == 1
    assert report["split_counts"]["validation"] == 1
    assert report["split_counts"]["test"] == 1
