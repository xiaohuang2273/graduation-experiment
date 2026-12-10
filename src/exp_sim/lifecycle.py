from __future__ import annotations

import csv
import gc
import json
import resource
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .benchmark import _summarize
from .cloudsen_data import CloudSEN12Memmap
from .model_adapter import OfficialUNetMobV2
from .profiling import _run_full_chain


def _weights_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _gpu_power_workload(
    operation: Any | None, *, duration_s: float, interval_s: float = 0.1
) -> dict[str, float] | None:
    try:
        subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    values: list[float] = []
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            completed = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=power.draw",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            values.append(float(completed.stdout.strip().splitlines()[0]))
            stop.wait(interval_s)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    deadline = time.monotonic() + duration_s
    if operation is None:
        while time.monotonic() < deadline:
            time.sleep(min(0.05, deadline - time.monotonic()))
    else:
        while time.monotonic() < deadline:
            operation()
    stop.set()
    thread.join(timeout=2)
    if not values:
        return None
    summary = _summarize(values)
    return {
        "samples": len(values),
        "mean_w": summary.mean_ms,
        "p95_w": summary.p95_ms,
        "min_w": summary.min_ms,
        "max_w": summary.max_ms,
    }


def profile_lifecycle(
    *,
    device: str,
    dataset_root: Path,
    manifest_path: Path,
    weights_folder: Path,
    repeats: int = 5,
    backlogs: tuple[int, ...] = (0, 5, 20, 50),
    power_duration_s: float = 3.0,
    output: Path | None = None,
) -> dict[str, Any]:
    if repeats <= 0 or any(value < 0 for value in backlogs):
        raise ValueError("repeats must be positive and backlogs non-negative")
    dataset = CloudSEN12Memmap(dataset_root, "val")
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        first = next(csv.DictReader(handle))
    raw = dataset.image(int(first["row_index"]))
    normalized = np.clip(raw.astype(np.float32) / 10_000.0, 0.0, 1.0)
    create_values: list[float] = []
    first_inference_values: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        model = OfficialUNetMobV2(device=device, weights_folder=weights_folder)
        create_values.append((time.perf_counter_ns() - started) / 1_000_000)
        started = time.perf_counter_ns()
        model.predict(normalized)
        first_inference_values.append((time.perf_counter_ns() - started) / 1_000_000)
        del model
        gc.collect()
        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
    model = OfficialUNetMobV2(device=device, weights_folder=weights_folder)
    lock = threading.Lock()
    for _ in range(5):
        _run_full_chain(raw, model, lock)
    drain_rows = []
    for backlog in backlogs:
        values = []
        for _ in range(repeats):
            started = time.perf_counter_ns()
            for _ in range(backlog):
                _run_full_chain(raw, model, lock)
            values.append((time.perf_counter_ns() - started) / 1_000_000)
        summary = _summarize(values)
        drain_rows.append(
            {
                "backlog_requests": backlog,
                "mean_drain_ms": summary.mean_ms,
                "p95_drain_ms": summary.p95_ms,
                "repeats": repeats,
            }
        )
    power = None
    if device.startswith("cuda"):
        idle = _gpu_power_workload(None, duration_s=power_duration_s)
        busy = _gpu_power_workload(
            lambda: _run_full_chain(raw, model, lock), duration_s=power_duration_s
        )
        power = {"idle": idle, "busy_full_chain": busy}
    create = _summarize(create_values)
    warm = _summarize(first_inference_values)
    cached_create = _summarize(create_values[1:] or create_values)
    cached_warm = _summarize(first_inference_values[1:] or first_inference_values)
    result = {
        "schema_version": 1,
        "evidence_type": "measured",
        "device": device,
        "sample_id": first["sample_id"],
        "repeats": repeats,
        "process_create_model_load_ms": {
            "mean": create.mean_ms,
            "p95": create.p95_ms,
            "values": create_values,
        },
        "cold_process_create_ms": create_values[0],
        "warm_cached_process_create_ms": {
            "mean": cached_create.mean_ms,
            "p95": cached_create.p95_ms,
        },
        "first_inference_warmup_ms": {
            "mean": warm.mean_ms,
            "p95": warm.p95_ms,
            "values": first_inference_values,
        },
        "cold_first_inference_ms": first_inference_values[0],
        "warm_cached_first_inference_ms": {
            "mean": cached_warm.mean_ms,
            "p95": cached_warm.p95_ms,
        },
        "ready_mean_ms": create.mean_ms + warm.mean_ms,
        "drain": drain_rows,
        "migration_payload": {
            "uncached_weights_bytes": _weights_bytes(weights_folder),
            "cached_weights_bytes": 0,
            "note": "Container/runtime layers are not included; only pinned model weights are counted.",
        },
        "power": power,
        "power_state_note": "idle means model-loaded GPU idle, not board-off baseline",
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "limitations": [
            "Repeated loads are fresh model objects with warm OS file cache, not a cleared disk cache.",
            "GPU power is measured with nvidia-smi; CPU/package power is unavailable on this host.",
            "S1-S3 lifecycle and power must remain mapped/simulated, not claimed as board measurements.",
        ],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def build_mapped_lifecycle_table(
    *,
    gpu_path: Path,
    cpu_path: Path,
    nodes_path: Path,
    output: Path | None = None,
) -> dict[str, Any]:
    gpu = json.loads(gpu_path.read_text(encoding="utf-8"))
    cpu = json.loads(cpu_path.read_text(encoding="utf-8"))
    nodes = yaml.safe_load(nodes_path.read_text(encoding="utf-8"))["nodes"]
    rows = []
    for node, settings in nodes.items():
        use_gpu = float(settings.get("gpu_rate_multiplier", 0.0)) > 0
        base = gpu if use_gpu else cpu
        multiplier = float(
            settings["gpu_rate_multiplier"] if use_gpu else settings["cpu_rate_multiplier"]
        )
        warm_create = float(base["warm_cached_process_create_ms"]["mean"])
        warm_inference = float(base["warm_cached_first_inference_ms"]["mean"])
        rows.append(
            {
                "node": node,
                "evidence_type": settings["provenance"],
                "base_profile": str(gpu_path if use_gpu else cpu_path),
                "accelerator": "gpu" if use_gpu else "cpu",
                "rate_multiplier": multiplier,
                "warm_cached_ready_ms": warm_create + warm_inference / multiplier,
                "cold_ready_ms": float(base["cold_process_create_ms"])
                + float(base["cold_first_inference_ms"]) / multiplier,
                "drain": [
                    {
                        "backlog_requests": item["backlog_requests"],
                        "mapped_mean_drain_ms": float(item["mean_drain_ms"]) / multiplier,
                    }
                    for item in base["drain"]
                ],
                "migration_payload_bytes": base["migration_payload"]["uncached_weights_bytes"],
                "power_scenario_w": settings["power_scenario_w"],
            }
        )
    result = {
        "schema_version": 1,
        "profile_status": "mixed_measured_and_mapped",
        "rows": rows,
        "power_warning": (
            "S1-S3 power values and the S4 full-node envelope are scenario assumptions. "
            "Only S4 nvidia-smi GPU power in the source profile is measured."
        ),
        "lifecycle_warning": (
            "S1-S3 readiness/drain values are mapped by configured rate multipliers, not board tests."
        ),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
