from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import platform
import resource
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .benchmark import _summarize
from .cloudsen_data import CloudSEN12Memmap
from .domain import IlluminationMode, RequestClass, TerrainClass
from .model_adapter import OfficialUNetMobV2
from .services import (
    ServiceA,
    ServiceB,
    ServiceC,
    ServiceContext,
    ServiceH,
    TerrainInferenceService,
)


def _timed_runs(
    operation: Callable[[], Any], *, warmup_runs: int, measured_runs: int
) -> dict[str, float]:
    for _ in range(warmup_runs):
        operation()
    values = []
    for _ in range(measured_runs):
        started = time.perf_counter_ns()
        operation()
        values.append((time.perf_counter_ns() - started) / 1_000_000)
    summary = asdict(_summarize(values))
    summary["p99_ms"] = _percentile(values, 0.99)
    return summary


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _context(
    image: np.ndarray, illumination: IlluminationMode, terrain: TerrainClass
) -> ServiceContext:
    return ServiceContext(
        sample_id="p1-fixed-synthetic",
        request_class=RequestClass(illumination, terrain),
        image=image,
    )


def _profile_stages(
    *,
    model: OfficialUNetMobV2,
    raw: np.ndarray,
    normalized: np.ndarray,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, dict[str, float]]:
    service_a = ServiceA()
    service_b = ServiceB()
    service_c = ServiceC()
    service_h = ServiceH()
    regular = RequestClass(IlluminationMode.REGULAR, TerrainClass.WATER)
    low_sun = RequestClass(IlluminationMode.LOW_SUN, TerrainClass.COAST)
    h_context = ServiceContext(
        sample_id="p1-fixed-synthetic",
        request_class=regular,
        image=normalized,
        mask=np.zeros(raw.shape[1:], dtype=np.uint8),
    )
    results = {
        "A": _timed_runs(
            lambda: service_a.run(_context(raw, regular.illumination, regular.terrain)),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        ),
        "B": _timed_runs(
            lambda: service_b.run(_context(raw, regular.illumination, regular.terrain)),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        ),
        "C": _timed_runs(
            lambda: service_c.run(_context(raw, low_sun.illumination, low_sun.terrain)),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        ),
        "H": _timed_runs(
            lambda: service_h.run(h_context),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        ),
    }
    for terrain, service_name in zip(TerrainClass, ("D", "E", "F", "G"), strict=True):
        service = TerrainInferenceService(terrain, model)
        inference_context = _context(normalized, IlluminationMode.REGULAR, terrain)
        results[service_name] = _timed_runs(
            lambda service=service, value=inference_context: service.run(value),
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )
    return dict(sorted(results.items()))


def _run_full_chain(
    raw: np.ndarray,
    model: OfficialUNetMobV2,
    lock: threading.Lock,
) -> None:
    context = _context(raw, IlluminationMode.LOW_SUN, TerrainClass.COAST)
    context = ServiceA().run(context)
    context = ServiceC().run(context)
    with lock:
        context = TerrainInferenceService(TerrainClass.COAST, model).run(context)
    ServiceH().run(context)


def _profile_saturation(
    *,
    raw: np.ndarray,
    models: list[OfficialUNetMobV2],
    concurrency_levels: list[int],
    instance_counts: list[int],
    requests_per_case: int,
) -> list[dict[str, Any]]:
    cases = []
    locks = [threading.Lock() for _ in models]
    for instance_count in instance_counts:
        active_models = models[:instance_count]
        active_locks = locks[:instance_count]
        for model, lock in zip(active_models, active_locks, strict=True):
            for _ in range(2):
                _run_full_chain(raw, model, lock)
        for concurrency in concurrency_levels:
            latencies = []

            def task(
                index: int,
                submitted_ns: int,
                count: int = instance_count,
                task_models: list[OfficialUNetMobV2] = active_models,
                task_locks: list[threading.Lock] = active_locks,
                results: list[float] = latencies,
            ) -> None:
                model_index = index % count
                _run_full_chain(raw, task_models[model_index], task_locks[model_index])
                results.append((time.perf_counter_ns() - submitted_ns) / 1_000_000)

            wall_started = time.perf_counter_ns()
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = []
                for index in range(requests_per_case):
                    submitted_ns = time.perf_counter_ns()
                    futures.append(executor.submit(task, index, submitted_ns))
                for future in futures:
                    future.result()
            wall_seconds = (time.perf_counter_ns() - wall_started) / 1_000_000_000
            latency = asdict(_summarize(latencies))
            latency["p99_ms"] = _percentile(latencies, 0.99)
            cases.append(
                {
                    "instances": instance_count,
                    "concurrency": concurrency,
                    "requests": requests_per_case,
                    "wall_seconds": wall_seconds,
                    "throughput_requests_per_s": requests_per_case / wall_seconds,
                    "response_latency": latency,
                }
            )
    return cases


def profile_steady_state(
    *,
    device: str,
    image_size: int,
    warmup_runs: int,
    measured_runs: int,
    concurrency_levels: list[int],
    instance_counts: list[int],
    requests_per_case: int,
    output: Path | None = None,
) -> dict[str, Any]:
    if min(image_size, measured_runs, requests_per_case) <= 0 or warmup_runs < 0:
        raise ValueError("profile sizes and run counts must be positive")
    if (
        not concurrency_levels
        or not instance_counts
        or min(concurrency_levels + instance_counts) <= 0
    ):
        raise ValueError("concurrency and instance lists must contain positive values")
    rng = np.random.default_rng(20261209)
    raw = rng.integers(0, 10_001, size=(13, image_size, image_size), dtype=np.uint16)
    normalized = np.clip(raw.astype(np.float32) / 10_000.0, 0.0, 1.0)
    load_started = time.perf_counter()
    models = [OfficialUNetMobV2(device=device) for _ in range(max(instance_counts))]
    model_load_seconds = time.perf_counter() - load_started

    torch = None
    if device.startswith("cuda"):
        import torch as torch_module

        torch = torch_module
        torch.cuda.reset_peak_memory_stats()
    stages = _profile_stages(
        model=models[0],
        raw=raw,
        normalized=normalized,
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
    )
    saturation = _profile_saturation(
        raw=raw,
        models=models,
        concurrency_levels=concurrency_levels,
        instance_counts=instance_counts,
        requests_per_case=requests_per_case,
    )
    result = {
        "schema_version": 1,
        "evidence_type": "measured",
        "profile_status": "preliminary_synthetic_input",
        "input_kind": "fixed_seed_uniform_reflectance_tensor",
        "model": "UNetMobV2_V1",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch is not None else None,
        "host": platform.platform(),
        "image_shape": [13, image_size, image_size],
        "warmup_runs": warmup_runs,
        "measured_runs": measured_runs,
        "model_instances_loaded": max(instance_counts),
        "model_load_seconds_total": model_load_seconds,
        "stage_latency": stages,
        "saturation_cases": saturation,
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated() / 1024**2 if torch is not None else None
        ),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "warning": "Replace with the stratified CloudSEN12 profile before final thesis tables.",
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def _summary_from_values(values: list[float]) -> dict[str, float]:
    summary = asdict(_summarize(values))
    summary["p99_ms"] = _percentile(values, 0.99)
    return summary


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def profile_cloudsen12_steady_state(
    *,
    device: str,
    dataset_root: Path,
    manifest_path: Path,
    warmup_runs: int,
    concurrency_levels: list[int],
    instance_counts: list[int],
    requests_per_case: int,
    output: Path | None = None,
) -> dict[str, Any]:
    """Profile persistent services with the pinned, stratified CloudSEN12 validation subset."""
    if warmup_runs < 0 or requests_per_case <= 0:
        raise ValueError("warmup_runs must be non-negative and requests_per_case positive")
    dataset = CloudSEN12Memmap(dataset_root, "val")
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    if not manifest:
        raise ValueError("CloudSEN12 manifest is empty")
    load_started = time.perf_counter()
    models = [OfficialUNetMobV2(device=device) for _ in range(max(instance_counts))]
    model_load_seconds = time.perf_counter() - load_started
    torch = None
    if device.startswith("cuda"):
        import torch as torch_module

        torch = torch_module
        torch.cuda.reset_peak_memory_stats()
    first_raw = dataset.image(int(manifest[0]["row_index"]))
    for _ in range(warmup_runs):
        warmed = ServiceA().run(_context(first_raw, IlluminationMode.LOW_SUN, TerrainClass.COAST))
        warmed = ServiceC().run(warmed)
        warmed = TerrainInferenceService(TerrainClass.COAST, models[0]).run(warmed)
        ServiceH().run(warmed)

    stage_values: dict[str, list[float]] = {service: [] for service in "ABCDEFGH"}
    sample_measurements: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}
    service_a, service_b, service_c, service_h = ServiceA(), ServiceB(), ServiceC(), ServiceH()
    terrain_services = {
        terrain: TerrainInferenceService(terrain, models[0]) for terrain in TerrainClass
    }
    for row in manifest:
        row_index = int(row["row_index"])
        illumination_name, terrain_name = row["request_class"].split("__", maxsplit=1)
        illumination = IlluminationMode(illumination_name)
        terrain = TerrainClass(terrain_name)
        request_class = RequestClass(illumination, terrain)
        class_counts[request_class.key] = class_counts.get(request_class.key, 0) + 1
        context = ServiceContext(
            sample_id=row["sample_id"], request_class=request_class, image=dataset.image(row_index)
        )
        measured_row: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "row_index": row_index,
            "request_class": request_class.key,
        }
        started = time.perf_counter_ns()
        context = service_a.run(context)
        measured_row["A_ms"] = (time.perf_counter_ns() - started) / 1_000_000
        stage_values["A"].append(measured_row["A_ms"])
        light_service = service_b if illumination is IlluminationMode.REGULAR else service_c
        light_name = "B" if illumination is IlluminationMode.REGULAR else "C"
        started = time.perf_counter_ns()
        context = light_service.run(context)
        measured_row[f"{light_name}_ms"] = (time.perf_counter_ns() - started) / 1_000_000
        stage_values[light_name].append(measured_row[f"{light_name}_ms"])
        inference_name = {
            TerrainClass.WATER: "D",
            TerrainClass.COAST: "E",
            TerrainClass.DESERT: "F",
            TerrainClass.OTHER_LAND: "G",
        }[terrain]
        started = time.perf_counter_ns()
        context = terrain_services[terrain].run(context)
        measured_row[f"{inference_name}_ms"] = (time.perf_counter_ns() - started) / 1_000_000
        stage_values[inference_name].append(measured_row[f"{inference_name}_ms"])
        started = time.perf_counter_ns()
        service_h.run(context)
        measured_row["H_ms"] = (time.perf_counter_ns() - started) / 1_000_000
        stage_values["H"].append(measured_row["H_ms"])
        sample_measurements.append(measured_row)

    stages = {
        service: {**_summary_from_values(values), "samples": len(values)}
        for service, values in stage_values.items()
        if values
    }
    saturation = _profile_saturation(
        raw=first_raw,
        models=models,
        concurrency_levels=concurrency_levels,
        instance_counts=instance_counts,
        requests_per_case=requests_per_case,
    )
    result = {
        "schema_version": 2,
        "evidence_type": "measured",
        "profile_status": "formal_cloudsen12_validation_subset",
        "input_kind": "pinned_stratified_cloudsen12_l1c",
        "dataset": "csaybar/CloudSEN12-high",
        "dataset_revision": "d97728dd61858a21c7d6bc61385687d328433cba",
        "manifest": str(manifest_path),
        "manifest_sha256": _file_sha256(manifest_path),
        "sample_count": len(manifest),
        "class_counts": dict(sorted(class_counts.items())),
        "model": "UNetMobV2_V1",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch is not None else None,
        "host": platform.platform(),
        "image_shape": [13, 512, 512],
        "warmup_runs": warmup_runs,
        "model_instances_loaded": max(instance_counts),
        "model_load_seconds_total": model_load_seconds,
        "stage_latency": stages,
        "sample_stage_measurements": sample_measurements,
        "saturation_cases": saturation,
        "peak_gpu_memory_mib": (
            torch.cuda.max_memory_allocated() / 1024**2 if torch is not None else None
        ),
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "limitations": [
            "Validation subset is naturally imbalanced; per-service sample counts are reported.",
            "S1-S3 remain explicit mappings because their physical boards are not present.",
        ],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def build_mapped_capacity_table(
    *,
    gpu_profile_path: Path,
    cpu_profile_path: Path,
    nodes_path: Path,
    output: Path | None = None,
    safety_utilization: float = 0.70,
) -> dict[str, Any]:
    if not 0 < safety_utilization < 1:
        raise ValueError("safety_utilization must be between zero and one")
    gpu = json.loads(gpu_profile_path.read_text(encoding="utf-8"))
    cpu = json.loads(cpu_profile_path.read_text(encoding="utf-8"))
    nodes = yaml.safe_load(nodes_path.read_text(encoding="utf-8"))["nodes"]
    services = tuple("ABCDEFGH")
    pooled_inference_mean = {}
    for accelerator, profile in (("gpu", gpu), ("cpu", cpu)):
        weighted_total = sum(
            float(profile["stage_latency"][service]["mean_ms"])
            * int(profile["stage_latency"][service].get("samples", 1))
            for service in "DEFG"
        )
        samples = sum(
            int(profile["stage_latency"][service].get("samples", 1)) for service in "DEFG"
        )
        pooled_inference_mean[accelerator] = weighted_total / samples
    rows = []
    for node_id, node in nodes.items():
        for service in services:
            is_inference = service in "DEFG"
            if is_inference and node["gpu_rate_multiplier"] > 0:
                base = gpu
                multiplier = float(node["gpu_rate_multiplier"])
                accelerator = "gpu"
            else:
                base = cpu
                multiplier = float(node["cpu_rate_multiplier"])
                accelerator = "cpu"
            mean_ms = (
                pooled_inference_mean[accelerator]
                if is_inference
                else float(base["stage_latency"][service]["mean_ms"])
            )
            mapped_mean_ms = mean_ms / multiplier
            rows.append(
                {
                    "node": node_id,
                    "service": service,
                    "accelerator": accelerator,
                    "evidence_type": node["provenance"],
                    "base_profile": str(gpu_profile_path if base is gpu else cpu_profile_path),
                    "rate_multiplier": multiplier,
                    "estimator": "pooled_D_to_G_mean" if is_inference else "service_mean",
                    "mean_service_ms": mapped_mean_ms,
                    "safe_capacity_requests_per_s": safety_utilization * 1000.0 / mapped_mean_ms,
                }
            )
    formal = str(gpu.get("profile_status", "")).startswith("formal_") and str(
        cpu.get("profile_status", "")
    ).startswith("formal_")
    result = {
        "schema_version": 1,
        "profile_status": (
            "formal_mapped_from_cloudsen12" if formal else "preliminary_mapped_from_synthetic_input"
        ),
        "safety_utilization": safety_utilization,
        "rows": rows,
        "warning": "Only S4 GPU rows are direct target-accelerator measurements; S1-S3 are mappings.",
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
