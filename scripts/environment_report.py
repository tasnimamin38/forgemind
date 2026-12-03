"""Collect a privacy-safe resource report inside Colab or Kaggle only."""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Mapping
from typing import Any


def _runtime_kind(environ: Mapping[str, str]) -> str:
    if environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    if environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    raise RuntimeError(
        "Environment reports may only run inside an approved Colab or Kaggle runtime."
    )


def _probe_optional_hardware() -> dict[str, Any]:
    result: dict[str, Any] = {
        "cpu_logical_count": os.cpu_count(),
        "cpu_physical_count": None,
        "ram_total_bytes": None,
        "ram_available_bytes": None,
        "disk_free_bytes": None,
        "accelerator": None,
        "frameworks": {},
    }

    try:
        import psutil  # type: ignore[import-not-found]

        memory = psutil.virtual_memory()
        disk = psutil.disk_usage(os.path.abspath(os.sep))
        result["cpu_physical_count"] = psutil.cpu_count(logical=False)
        result["ram_total_bytes"] = int(memory.total)
        result["ram_available_bytes"] = int(memory.available)
        result["disk_free_bytes"] = int(disk.free)
    except (ImportError, OSError, AttributeError):
        pass

    try:
        import torch  # type: ignore[import-not-found]

        result["frameworks"]["torch"] = str(torch.__version__)
        if torch.cuda.is_available():
            device_index = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(device_index)
            result["accelerator"] = {
                "type": "cuda",
                "name": str(properties.name),
                "memory_bytes": int(properties.total_memory),
                "capability": list(torch.cuda.get_device_capability(device_index)),
            }
        else:
            result["accelerator"] = {"type": "none", "available": False}
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass

    return result


def collect_environment_report(
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return runtime facts without serializing environment values or user paths."""
    safe_environ = os.environ if environ is None else environ
    runtime = _runtime_kind(safe_environ)
    hardware = _probe_optional_hardware()

    return {
        "schema_version": 1,
        "runtime": {"kind": runtime},
        "python": {"version": platform.python_version()},
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "hardware": {
            key: value if value is not None else "unavailable"
            for key, value in hardware.items()
            if key != "frameworks"
        },
        "frameworks": dict(hardware.get("frameworks", {})),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(collect_environment_report(), indent=2, sort_keys=True))
