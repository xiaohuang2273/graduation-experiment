from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .domain import IlluminationMode, RequestClass, TerrainClass
from .model_adapter import OfficialUNetMobV2
from .services import ServiceA, ServiceB, ServiceContext, ServiceH, TerrainInferenceService


@dataclass(frozen=True, slots=True)
class LatencySummary:
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _summarize(values: list[float]) -> LatencySummary:
    if not values:
        raise ValueError("at least one latency sample is required")
    return LatencySummary(
        mean_ms=statistics.fmean(values),
        median_ms=statistics.median(values),
        p95_ms=_percentile(values, 0.95),
        min_ms=min(values),
        max_ms=max(values),
    )


def benchmark_official_pipeline(
    *,
    device: str,
    image_size: int,
    warmup_runs: int,
    measured_runs: int,
    output: Path | None = None,
) -> dict[str, object]:
    """Benchmark the official model on a synthetic tensor as an environment smoke test.

    This result is deliberately labelled synthetic and must not replace the final
    CloudSEN12 sample-based performance profile.
    """
    if image_size <= 0 or warmup_runs < 0 or measured_runs <= 0:
        raise ValueError("invalid benchmark dimensions or run counts")
    model_load_started = time.perf_counter()
    model = OfficialUNetMobV2(device=device)
    model_load_s = time.perf_counter() - model_load_started
    terrain = TerrainInferenceService(TerrainClass.WATER, model)
    service_a = ServiceA()
    service_b = ServiceB()
    service_h = ServiceH()
    raw = np.zeros((13, image_size, image_size), dtype=np.int16)

    torch = None
    if device.startswith("cuda"):
        import torch as torch_module

        torch = torch_module
        torch.cuda.reset_peak_memory_stats()

    stage_samples: dict[str, list[float]] = {key: [] for key in ("A", "B", "D", "H", "total")}

    def run_once(record: bool) -> None:
        context = ServiceContext(
            sample_id="synthetic-zero",
            request_class=RequestClass(IlluminationMode.REGULAR, TerrainClass.WATER),
            image=raw,
        )
        total_start = time.perf_counter_ns()
        start = total_start
        context = service_a.run(context)
        after_a = time.perf_counter_ns()
        context = service_b.run(context)
        after_b = time.perf_counter_ns()
        context = terrain.run(context)
        after_d = time.perf_counter_ns()
        service_h.run(context)
        after_h = time.perf_counter_ns()
        if record:
            stage_samples["A"].append((after_a - start) / 1_000_000)
            stage_samples["B"].append((after_b - after_a) / 1_000_000)
            stage_samples["D"].append((after_d - after_b) / 1_000_000)
            stage_samples["H"].append((after_h - after_d) / 1_000_000)
            stage_samples["total"].append((after_h - total_start) / 1_000_000)

    for _ in range(warmup_runs):
        run_once(False)
    for _ in range(measured_runs):
        run_once(True)

    result: dict[str, object] = {
        "schema_version": 1,
        "evidence_type": "measured",
        "input_kind": "synthetic_zero_smoke_test",
        "model": "UNetMobV2_V1",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch is not None else None,
        "python": platform.python_version(),
        "image_shape": [13, image_size, image_size],
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "model_load_s": model_load_s,
        "latency": {key: asdict(_summarize(values)) for key, values in stage_samples.items()},
        "throughput_requests_per_s": 1000.0 / _summarize(stage_samples["total"]).mean_ms,
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated() / 1024**2 if torch is not None else None
        ),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result

