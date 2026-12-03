import json
from pathlib import Path

import pytest

from scripts.environment_report import collect_environment_report


def test_report_requires_an_approved_cloud_runtime():
    with pytest.raises(RuntimeError, match="Colab or Kaggle"):
        collect_environment_report(environ={})


@pytest.mark.parametrize(
    "runtime_env, expected_runtime",
    [
        ({"COLAB_RELEASE_TAG": "release"}, "colab"),
        ({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "kaggle"),
    ],
)
def test_report_identifies_supported_cloud_runtime(runtime_env, expected_runtime):
    report = collect_environment_report(environ=runtime_env)

    assert report["runtime"]["kind"] == expected_runtime
    assert report["python"]["version"]
    assert report["platform"]["system"]


def test_report_does_not_expose_environment_values_or_home_paths(monkeypatch):
    secret_value = "FORGEMIND_TEST_SECRET_SHOULD_NEVER_APPEAR"
    home_path = str(Path.home())
    monkeypatch.setenv("FORGEMIND_PRIVATE_TEST_VALUE", secret_value)

    report = collect_environment_report(
        environ={
            "COLAB_RELEASE_TAG": "release",
            "FORGEMIND_PRIVATE_TEST_VALUE": secret_value,
            "HOME": home_path,
        }
    )
    serialized = json.dumps(report)

    assert secret_value not in serialized
    assert home_path not in serialized


def test_optional_hardware_fields_are_explicit_when_unavailable(monkeypatch):
    from scripts import environment_report

    monkeypatch.setattr(
        environment_report,
        "_probe_optional_hardware",
        lambda: {
            "cpu_logical_count": None,
            "cpu_physical_count": None,
            "ram_total_bytes": None,
            "ram_available_bytes": None,
            "disk_free_bytes": None,
            "accelerator": None,
            "frameworks": {},
        },
    )

    report = environment_report.collect_environment_report(
        environ={"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}
    )

    assert report["hardware"]["cpu_logical_count"] == "unavailable"
    assert report["hardware"]["cpu_physical_count"] == "unavailable"
    assert report["hardware"]["ram_total_bytes"] == "unavailable"
    assert report["hardware"]["disk_free_bytes"] == "unavailable"
    assert report["hardware"]["accelerator"] == "unavailable"
    assert report["frameworks"] == {}

def test_hardware_probe_declares_all_resource_fields():
    from scripts.environment_report import _probe_optional_hardware

    probe = _probe_optional_hardware()

    assert "cpu_physical_count" in probe
    assert "disk_free_bytes" in probe
