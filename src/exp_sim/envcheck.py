from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any


def _command_output(command: list[str]) -> tuple[bool, str]:
    executable = shutil.which(command[0])
    if executable is None:
        return False, "command not found"
    result = subprocess.run(
        [executable, *command[1:]], capture_output=True, text=True, check=False, timeout=15
    )
    output = (result.stdout or result.stderr).strip()
    return result.returncode == 0, output


def collect_environment() -> dict[str, Any]:
    gpu_ok, gpu_output = _command_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    packages = {
        name: find_spec(name) is not None
        for name in ("numpy", "yaml", "torch", "rasterio", "cloudsen12_models", "simpy")
    }
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "gpu_available": gpu_ok,
        "gpu_diagnostic": gpu_output,
        "packages": packages,
    }


def write_environment_report(path: Path | None = None) -> dict[str, Any]:
    report = collect_environment()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report

