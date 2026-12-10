from __future__ import annotations

import hashlib
import itertools
import json
import multiprocessing as mp
import os
import pickle
import queue
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .domain import IlluminationMode, RequestClass, ServiceType, TerrainClass
from .model_adapter import OfficialUNetMobV2
from .services import (
    CloudModel,
    ServiceA,
    ServiceB,
    ServiceC,
    ServiceContext,
    ServiceH,
    TerrainInferenceService,
)


class DeterministicCloudModel:
    """Small deterministic stand-in used to validate routing and transport semantics."""

    def predict(self, image: np.ndarray) -> np.ndarray:
        score = np.mean(image[[1, 2, 3, 7]], axis=0)
        return np.digitize(score, bins=(0.15, 0.35, 0.65)).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    kind: str = "deterministic"
    device: str = "cpu"
    weights_folder: str = "weights/cloudsen12_models"


@dataclass(frozen=True, slots=True)
class EventRecord:
    request_id: str
    event: str
    timestamp_ns: int
    service: str | None = None
    node: str | None = None
    process_id: int = field(default_factory=os.getpid)
    payload_bytes: int | None = None
    input_sha256: str | None = None
    output_sha256: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    request_id: str
    source_node: str
    request_class: str
    service_chain: tuple[str, ...]
    mask_sha256: str
    mask_shape: tuple[int, int]
    quality: dict[str, float]
    events: tuple[EventRecord, ...]

    @property
    def end_to_end_ms(self) -> float:
        return (self.events[-1].timestamp_ns - self.events[0].timestamp_ns) / 1_000_000


def _make_model(spec: ModelSpec) -> CloudModel:
    if spec.kind == "deterministic":
        return DeterministicCloudModel()
    if spec.kind == "official":
        return OfficialUNetMobV2(
            device=spec.device,
            weights_folder=Path(spec.weights_folder),
        )
    raise ValueError(f"unknown model kind: {spec.kind}")


def _array_digest(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _context_digest(context: ServiceContext) -> str:
    digest = hashlib.sha256()
    digest.update(_array_digest(np.asarray(context.image)).encode())
    digest.update(context.sample_id.encode())
    digest.update(context.request_class.key.encode())
    digest.update(json.dumps(context.metadata, sort_keys=True, default=str).encode())
    digest.update(json.dumps(context.quality, sort_keys=True).encode())
    if context.mask is not None:
        digest.update(_array_digest(np.asarray(context.mask)).encode())
    return digest.hexdigest()


def _output_digest(output: dict[str, Any]) -> str:
    return _array_digest(np.asarray(output["mask"]))


def _payload_size(value: Any) -> int:
    return len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))


def _service_for(
    service_type: ServiceType,
    request_class: RequestClass,
    model_spec: ModelSpec,
) -> Any:
    if service_type is ServiceType.A:
        return ServiceA()
    if service_type is ServiceType.B:
        return ServiceB()
    if service_type is ServiceType.C:
        return ServiceC()
    if service_type is ServiceType.H:
        return ServiceH()
    return TerrainInferenceService(request_class.terrain, _make_model(model_spec))


def _run_stage(service: Any, value: ServiceContext) -> ServiceContext | dict[str, Any]:
    return service.run(value)


def _result_from_output(
    *,
    request_id: str,
    source_node: str,
    request_class: RequestClass,
    output: dict[str, Any],
    events: list[EventRecord],
) -> ExecutionResult:
    mask = np.asarray(output["mask"])
    return ExecutionResult(
        request_id=request_id,
        source_node=source_node,
        request_class=request_class.key,
        service_chain=tuple(service.value for service in request_class.service_chain),
        mask_sha256=_array_digest(mask),
        mask_shape=tuple(mask.shape),
        quality=dict(output["quality"]),
        events=tuple(sorted(events, key=lambda event: event.timestamp_ns)),
    )


def execute_single_process(
    context: ServiceContext,
    *,
    source_node: str = "S1",
    stage_nodes: dict[ServiceType, str] | None = None,
    model_spec: ModelSpec = ModelSpec(),
    request_id: str | None = None,
) -> ExecutionResult:
    request_id = request_id or str(uuid.uuid4())
    nodes = stage_nodes or {}
    events = [
        EventRecord(
            request_id=request_id,
            event="request_created",
            timestamp_ns=time.perf_counter_ns(),
            node=source_node,
            payload_bytes=_payload_size(context),
        )
    ]
    value: ServiceContext | dict[str, Any] = context
    previous_node = source_node
    for service_type in context.request_class.service_chain:
        node = nodes.get(service_type, source_node)
        payload_bytes = _payload_size(value)
        if node != previous_node:
            events.append(
                EventRecord(
                    request_id=request_id,
                    event="transfer_sent",
                    timestamp_ns=time.perf_counter_ns(),
                    service=service_type.value,
                    node=previous_node,
                    payload_bytes=payload_bytes,
                    details={"destination_node": node},
                )
            )
            events.append(
                EventRecord(
                    request_id=request_id,
                    event="transfer_received",
                    timestamp_ns=time.perf_counter_ns(),
                    service=service_type.value,
                    node=node,
                    payload_bytes=payload_bytes,
                    details={"source_node": previous_node},
                )
            )
        input_digest = (
            _context_digest(value) if isinstance(value, ServiceContext) else _output_digest(value)
        )
        events.append(
            EventRecord(
                request_id=request_id,
                event="stage_started",
                timestamp_ns=time.perf_counter_ns(),
                service=service_type.value,
                node=node,
                payload_bytes=payload_bytes,
                input_sha256=input_digest,
            )
        )
        service = _service_for(service_type, context.request_class, model_spec)
        value = _run_stage(service, value)  # type: ignore[arg-type]
        output_digest = (
            _context_digest(value) if isinstance(value, ServiceContext) else _output_digest(value)
        )
        events.append(
            EventRecord(
                request_id=request_id,
                event="stage_finished",
                timestamp_ns=time.perf_counter_ns(),
                service=service_type.value,
                node=node,
                payload_bytes=_payload_size(value),
                input_sha256=input_digest,
                output_sha256=output_digest,
            )
        )
        previous_node = node
    if not isinstance(value, dict):
        raise TypeError("service chain did not produce a packaged output")
    if previous_node != source_node:
        payload_bytes = _payload_size(value)
        events.append(
            EventRecord(
                request_id=request_id,
                event="transfer_sent",
                timestamp_ns=time.perf_counter_ns(),
                service="RETURN",
                node=previous_node,
                payload_bytes=payload_bytes,
                details={"destination_node": source_node},
            )
        )
    events.append(
        EventRecord(
            request_id=request_id,
            event="returned_to_source",
            timestamp_ns=time.perf_counter_ns(),
            node=source_node,
            payload_bytes=_payload_size(value),
            output_sha256=_output_digest(value),
        )
    )
    return _result_from_output(
        request_id=request_id,
        source_node=source_node,
        request_class=context.request_class,
        output=value,
        events=events,
    )


def _stage_worker(
    service_type: ServiceType,
    request_class: RequestClass,
    node: str,
    model_spec: ModelSpec,
    input_queue: Any,
    output_queue: Any,
    event_queue: Any,
) -> None:
    try:
        service = _service_for(service_type, request_class, model_spec)
        request_id, source_node, source_service, value = input_queue.get(timeout=60)
        payload_bytes = _payload_size(value)
        event_queue.put(
            EventRecord(
                request_id=request_id,
                event="transfer_received",
                timestamp_ns=time.perf_counter_ns(),
                service=service_type.value,
                node=node,
                payload_bytes=payload_bytes,
                details={"source_node": source_node, "source_service": source_service},
            )
        )
        input_digest = (
            _context_digest(value) if isinstance(value, ServiceContext) else _output_digest(value)
        )
        event_queue.put(
            EventRecord(
                request_id=request_id,
                event="stage_started",
                timestamp_ns=time.perf_counter_ns(),
                service=service_type.value,
                node=node,
                payload_bytes=payload_bytes,
                input_sha256=input_digest,
            )
        )
        result = _run_stage(service, value)
        output_digest = (
            _context_digest(result)
            if isinstance(result, ServiceContext)
            else _output_digest(result)
        )
        result_bytes = _payload_size(result)
        event_queue.put(
            EventRecord(
                request_id=request_id,
                event="stage_finished",
                timestamp_ns=time.perf_counter_ns(),
                service=service_type.value,
                node=node,
                payload_bytes=result_bytes,
                input_sha256=input_digest,
                output_sha256=output_digest,
            )
        )
        event_queue.put(
            EventRecord(
                request_id=request_id,
                event="transfer_sent",
                timestamp_ns=time.perf_counter_ns(),
                service=service_type.value,
                node=node,
                payload_bytes=result_bytes,
            )
        )
        output_queue.put((request_id, node, service_type.value, result))
    except Exception as error:  # noqa: BLE001  # worker must forward arbitrary failures
        event_queue.put(("worker_error", service_type.value, repr(error)))


def execute_cross_process(
    context: ServiceContext,
    *,
    source_node: str = "S1",
    stage_nodes: dict[ServiceType, str] | None = None,
    model_spec: ModelSpec = ModelSpec(),
    request_id: str | None = None,
    timeout_s: float = 120.0,
) -> ExecutionResult:
    request_id = request_id or str(uuid.uuid4())
    nodes = stage_nodes or {}
    process_context = mp.get_context("spawn")
    event_queue = process_context.Queue()
    queues = [process_context.Queue() for _ in range(5)]
    processes = []
    chain = context.request_class.service_chain
    for index, service_type in enumerate(chain):
        process = process_context.Process(
            target=_stage_worker,
            args=(
                service_type,
                context.request_class,
                nodes.get(service_type, source_node),
                model_spec,
                queues[index],
                queues[index + 1],
                event_queue,
            ),
        )
        process.start()
        processes.append(process)

    events = [
        EventRecord(
            request_id=request_id,
            event="request_created",
            timestamp_ns=time.perf_counter_ns(),
            node=source_node,
            payload_bytes=_payload_size(context),
        ),
        EventRecord(
            request_id=request_id,
            event="transfer_sent",
            timestamp_ns=time.perf_counter_ns(),
            service=chain[0].value,
            node=source_node,
            payload_bytes=_payload_size(context),
            details={"destination_node": nodes.get(chain[0], source_node)},
        ),
    ]
    queues[0].put((request_id, source_node, "SOURCE", context))
    try:
        final_request_id, final_node, _, output = queues[-1].get(timeout=timeout_s)
        if final_request_id != request_id or not isinstance(output, dict):
            raise RuntimeError("cross-process chain returned an invalid result")
    except queue.Empty as error:
        raise TimeoutError(f"cross-process chain exceeded {timeout_s} seconds") from error
    finally:
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)

    while True:
        try:
            event = event_queue.get_nowait()
        except queue.Empty:
            break
        if isinstance(event, tuple) and event[0] == "worker_error":
            raise RuntimeError(f"service {event[1]} failed: {event[2]}")
        events.append(event)
    events.append(
        EventRecord(
            request_id=request_id,
            event="returned_to_source",
            timestamp_ns=time.perf_counter_ns(),
            service="RETURN",
            node=source_node,
            payload_bytes=_payload_size(output),
            output_sha256=_output_digest(output),
            details={"source_node": final_node},
        )
    )
    return _result_from_output(
        request_id=request_id,
        source_node=source_node,
        request_class=context.request_class,
        output=output,
        events=events,
    )


def write_event_log(path: Path, results: list[ExecutionResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(asdict(event), ensure_ascii=False, sort_keys=True)
        for result in results
        for event in result.events
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _stage_summary(result: ExecutionResult) -> list[dict[str, Any]]:
    starts = {
        event.service: event
        for event in result.events
        if event.event == "stage_started" and event.service is not None
    }
    summaries = []
    for event in result.events:
        if event.event != "stage_finished" or event.service is None:
            continue
        start = starts[event.service]
        summaries.append(
            {
                "service": event.service,
                "node": event.node,
                "process_id": event.process_id,
                "duration_ms": (event.timestamp_ns - start.timestamp_ns) / 1_000_000,
                "input_bytes": start.payload_bytes,
                "output_bytes": event.payload_bytes,
                "input_sha256": event.input_sha256,
                "output_sha256": event.output_sha256,
            }
        )
    return summaries


def _handoff_hashes_match(result: ExecutionResult) -> bool:
    stages = _stage_summary(result)
    return all(
        previous["output_sha256"] == current["input_sha256"]
        for previous, current in itertools.pairwise(stages)
    )


def p0_validation(
    *,
    output_directory: Path,
    image_size: int = 32,
    model_spec: ModelSpec = ModelSpec(),
) -> dict[str, Any]:
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    rng = np.random.default_rng(20261209)
    image = rng.integers(0, 10_001, size=(13, image_size, image_size), dtype=np.uint16)
    single_results = []
    for illumination in IlluminationMode:
        for terrain in TerrainClass:
            request_class = RequestClass(illumination, terrain)
            single_results.append(
                execute_single_process(
                    ServiceContext(
                        sample_id=f"p0-{request_class.key}",
                        request_class=request_class,
                        image=image.copy(),
                    ),
                    source_node="S1",
                    stage_nodes={
                        ServiceType.A: "S1",
                        request_class.service_chain[1]: "S2",
                        request_class.service_chain[2]: "S4",
                        ServiceType.H: "S1",
                    },
                    model_spec=model_spec,
                    request_id=f"single-{request_class.key}",
                )
            )

    reference_class = RequestClass(IlluminationMode.LOW_SUN, TerrainClass.COAST)
    reference_context = ServiceContext(
        sample_id="p0-low-sun-coast-reference",
        request_class=reference_class,
        image=image.copy(),
    )
    reference_nodes = {
        ServiceType.A: "S1",
        ServiceType.C: "S2",
        ServiceType.E: "S4",
        ServiceType.H: "S1",
    }
    reference_single = execute_single_process(
        reference_context,
        source_node="S1",
        stage_nodes=reference_nodes,
        model_spec=model_spec,
        request_id="reference-single-low_sun__coast",
    )
    reference_cross = execute_cross_process(
        ServiceContext(
            sample_id=reference_context.sample_id,
            request_class=reference_class,
            image=image.copy(),
        ),
        source_node="S1",
        stage_nodes=reference_nodes,
        model_spec=model_spec,
        request_id="reference-cross-low_sun__coast",
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    write_event_log(output_directory / "single_process_events.jsonl", single_results)
    write_event_log(output_directory / "reference_single_events.jsonl", [reference_single])
    write_event_log(output_directory / "reference_cross_events.jsonl", [reference_cross])
    summary = {
        "schema_version": 1,
        "evidence_type": "execution_validation",
        "model_kind": model_spec.kind,
        "device": model_spec.device,
        "image_shape": [13, image_size, image_size],
        "single_process_classes": [result.request_class for result in single_results],
        "all_eight_paths_passed": len(single_results) == 8,
        "reference_path": list(reference_single.service_chain),
        "reference_mask_equal": reference_single.mask_sha256 == reference_cross.mask_sha256,
        "reference_handoff_hashes_match": _handoff_hashes_match(reference_cross),
        "reference_single_ms": reference_single.end_to_end_ms,
        "reference_cross_ms": reference_cross.end_to_end_ms,
        "reference_single_stages": _stage_summary(reference_single),
        "reference_cross_stages": _stage_summary(reference_cross),
        "reference_cross_process_count": len(
            {
                event.process_id
                for event in reference_cross.events
                if event.event == "stage_started"
            }
        ),
        "reference_mask_sha256": reference_single.mask_sha256,
        "logs": {
            "all_single": "single_process_events.jsonl",
            "reference_single": "reference_single_events.jsonl",
            "reference_cross": "reference_cross_events.jsonl",
        },
        "interpretation": (
            "Cross-process timing includes Python IPC and is a P0 correctness result, "
            "not a calibrated inter-satellite latency measurement."
        ),
    }
    (output_directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary
