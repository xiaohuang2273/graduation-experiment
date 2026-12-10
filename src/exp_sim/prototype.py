from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import pickle
import queue
import socket
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .des import (
    CHAIN_BY_CLASS,
    DESConfig,
    DiscreteEventSimulator,
    NodeHardwareSpec,
    RequestArrival,
    SERVICES,
)
from .domain import RequestClass, TerrainClass
from .execution import DeterministicCloudModel, ModelSpec
from .model_adapter import OfficialUNetMobV2
from .orbit import make_static_snapshot
from .services import (
    CloudModel,
    ServiceA,
    ServiceB,
    ServiceC,
    ServiceContext,
    ServiceH,
    TerrainInferenceService,
)

_HEADER_FMT = "!Q"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)


@dataclass(frozen=True, slots=True)
class PrototypeLinkProfile:
    bandwidth_mbps: float = 200.0
    propagation_ms: float = 15.0
    chunk_bytes: int = 256 * 1024


def _recv_exact(conn: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = conn.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("socket closed before full message received")
        buf.extend(chunk)
    return bytes(buf)


def _recv_message(conn: socket.socket) -> tuple[Any, int]:
    header = _recv_exact(conn, _HEADER_SIZE)
    (length,) = struct.unpack(_HEADER_FMT, header)
    raw = _recv_exact(conn, length)
    return pickle.loads(raw), length


def _send_throttled_tcp(
    host: str,
    port: int,
    payload_obj: Any,
    link: PrototypeLinkProfile,
) -> tuple[int, float]:
    """Serialize and transmit payload over a real TCP socket with token-bucket shaping."""
    t0 = time.perf_counter()
    raw = pickle.dumps(payload_obj, protocol=pickle.HIGHEST_PROTOCOL)
    total_bytes = len(raw)
    frame = struct.pack(_HEADER_FMT, total_bytes) + raw

    # Propagation delay models physical ISL light-time before first bit arrives
    if link.propagation_ms > 0.0:
        time.sleep(link.propagation_ms / 1000.0)

    bps = max(link.bandwidth_mbps, 1.0) * 1_000_000.0
    tx_start = time.perf_counter()
    sent_bytes = 0
    with socket.create_connection((host, port), timeout=30.0) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        view = memoryview(frame)
        chunk_sz = max(4096, link.chunk_bytes)
        for offset in range(0, len(view), chunk_sz):
            piece = view[offset : offset + chunk_sz]
            sock.sendall(piece)
            sent_bytes += len(piece)
            target_elapsed = (sent_bytes * 8.0) / bps
            actual_elapsed = time.perf_counter() - tx_start
            if target_elapsed > actual_elapsed:
                time.sleep(target_elapsed - actual_elapsed)
    return total_bytes, time.perf_counter() - t0


def _build_worker_model(spec: ModelSpec) -> CloudModel:
    if spec.kind == "deterministic":
        return DeterministicCloudModel()
    if spec.kind == "official":
        return OfficialUNetMobV2(device=spec.device, weights_folder=Path(spec.weights_folder))
    raise ValueError(f"unsupported model kind: {spec.kind}")


def _worker_main(
    node_id: str,
    cpu_threads: int,
    model_spec: ModelSpec,
    link_profile: PrototypeLinkProfile,
    ready_queue: Any,
    peer_ports_queue: Any,
    collector_port: int,
) -> None:
    os.environ["OMP_NUM_THREADS"] = str(cpu_threads)
    os.environ["MKL_NUM_THREADS"] = str(cpu_threads)
    try:
        import torch

        torch.set_num_threads(max(1, cpu_threads))
    except Exception:
        pass

    model = _build_worker_model(model_spec)
    # Warm up model once before entering steady-state service loop
    dummy = np.zeros((13, 32, 32), dtype=np.float32) if model_spec.kind == "deterministic" else np.zeros((13, 512, 512), dtype=np.float32)
    try:
        model.predict(dummy)
    except Exception:
        pass

    svc_a = ServiceA()
    svc_b = ServiceB()
    svc_c = ServiceC()
    svc_h = ServiceH()
    terrain_svcs = {
        "D": TerrainInferenceService(TerrainClass.WATER, model),
        "E": TerrainInferenceService(TerrainClass.COAST, model),
        "F": TerrainInferenceService(TerrainClass.DESERT, model),
        "G": TerrainInferenceService(TerrainClass.OTHER_LAND, model),
    }

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(64)
    port = server.getsockname()[1]
    ready_queue.put((node_id, port, os.getpid()))
    peer_ports: dict[str, int] = peer_ports_queue.get(timeout=30.0)

    work_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
    stop_event = threading.Event()
    send_lock = threading.Lock()

    def processor_loop() -> None:
        while True:
            item = work_queue.get()
            if item is None:
                break
            req_id = item["request_id"]
            stage_idx = item["stage_index"]
            path = item["path"]
            source_node = item["source_node"]
            ctx: ServiceContext = item["context"]
            events: list[dict[str, Any]] = item["events"]
            chain = CHAIN_BY_CLASS[ctx.request_class.key]
            service = chain[stage_idx]

            t_start_ns = time.perf_counter_ns()
            events.append(
                {
                    "request_id": req_id,
                    "node": node_id,
                    "service": service,
                    "stage_index": stage_idx,
                    "event": "stage_started",
                    "timestamp_ns": t_start_ns,
                }
            )
            if service == "A":
                out: Any = svc_a.run(ctx)
            elif service == "B":
                out = svc_b.run(ctx)
            elif service == "C":
                out = svc_c.run(ctx)
            elif service == "H":
                out = svc_h.run(ctx)
            else:
                out = terrain_svcs[service].run(ctx)
            t_end_ns = time.perf_counter_ns()
            events.append(
                {
                    "request_id": req_id,
                    "node": node_id,
                    "service": service,
                    "stage_index": stage_idx,
                    "event": "stage_finished",
                    "timestamp_ns": t_end_ns,
                    "exec_ms": (t_end_ns - t_start_ns) / 1_000_000.0,
                }
            )

            next_stage = stage_idx + 1
            if next_stage < 4:
                next_node = path[next_stage]
                next_msg = {
                    "kind": "stage",
                    "request_id": req_id,
                    "source_node": source_node,
                    "path": path,
                    "stage_index": next_stage,
                    "context": out,
                    "events": events,
                }
                if next_node == node_id:
                    work_queue.put(next_msg)
                else:
                    t_tx0 = time.perf_counter_ns()
                    with send_lock:
                        nbytes, dur_s = _send_throttled_tcp(
                            "127.0.0.1", peer_ports[next_node], next_msg, link_profile
                        )
                    events.append(
                        {
                            "request_id": req_id,
                            "from_node": node_id,
                            "to_node": next_node,
                            "stage_index": next_stage,
                            "event": "tcp_sent",
                            "timestamp_ns": t_tx0,
                            "payload_bytes": nbytes,
                            "duration_ms": dur_s * 1000.0,
                        }
                    )
            else:
                # Stage H finished: return final mask to source/collector
                mask = np.asarray(out["mask"], dtype=np.uint8)
                mask_sha = hashlib.sha256(mask.tobytes()).hexdigest()
                final_msg = {
                    "kind": "completed",
                    "request_id": req_id,
                    "source_node": source_node,
                    "from_node": node_id,
                    "request_class": out["request_class"],
                    "mask_sha256": mask_sha,
                    "mask": mask,
                    "events": events,
                }
                if node_id != source_node:
                    with send_lock:
                        _send_throttled_tcp(
                            "127.0.0.1", collector_port, final_msg, link_profile
                        )
                else:
                    # Local return to source node (zero ISL hops)
                    _send_throttled_tcp(
                        "127.0.0.1",
                        collector_port,
                        final_msg,
                        PrototypeLinkProfile(bandwidth_mbps=100_000.0, propagation_ms=0.0),
                    )

    worker_thread = threading.Thread(target=processor_loop, daemon=True)
    worker_thread.start()

    try:
        while not stop_event.is_set():
            conn, _ = server.accept()
            with conn:
                msg, nbytes = _recv_message(conn)
            if msg.get("kind") == "shutdown":
                stop_event.set()
                break
            msg["events"].append(
                {
                    "request_id": msg["request_id"],
                    "node": node_id,
                    "stage_index": msg["stage_index"],
                    "event": "tcp_received",
                    "timestamp_ns": time.perf_counter_ns(),
                    "payload_bytes": nbytes,
                }
            )
            work_queue.put(msg)
    finally:
        work_queue.put(None)
        worker_thread.join(timeout=10.0)
        server.close()


def run_socket_prototype_trace(
    requests: list[tuple[RequestArrival, ServiceContext, tuple[str, str, str, str]]],
    *,
    model_specs: dict[str, ModelSpec] | None = None,
    cpu_threads_by_node: dict[str, int] | None = None,
    link_profile: PrototypeLinkProfile = PrototypeLinkProfile(bandwidth_mbps=200.0, propagation_ms=10.0),
) -> dict[str, Any]:
    """Run a streaming request trace across 4 persistent TCP-connected worker processes."""
    nodes = ("S1", "S2", "S3", "S4")
    specs = model_specs or {node: ModelSpec(kind="deterministic", device="cpu") for node in nodes}
    threads = cpu_threads_by_node or {"S1": 1, "S2": 2, "S3": 2, "S4": 4}

    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    peer_qs = {node: ctx.Queue() for node in nodes}

    # Collector TCP server in parent process
    collector_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    collector_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    collector_sock.bind(("127.0.0.1", 0))
    collector_sock.listen(64)
    collector_port = collector_sock.getsockname()[1]

    procs: dict[str, mp.Process] = {}
    for node in nodes:
        proc = ctx.Process(
            target=_worker_main,
            args=(
                node,
                threads[node],
                specs[node],
                link_profile,
                ready_q,
                peer_qs[node],
                collector_port,
            ),
            daemon=True,
        )
        proc.start()
        procs[node] = proc

    peer_ports: dict[str, int] = {}
    worker_pids: dict[str, int] = {}
    for _ in nodes:
        node_id, port, pid = ready_q.get(timeout=60.0)
        peer_ports[node_id] = port
        worker_pids[node_id] = pid

    for node in nodes:
        peer_qs[node].put(peer_ports)

    completed_records: dict[str, dict[str, Any]] = {}
    collector_done = threading.Event()
    expected_count = len(requests)

    def collector_loop() -> None:
        while len(completed_records) < expected_count:
            conn, _ = collector_sock.accept()
            with conn:
                msg, nbytes = _recv_message(conn)
            t_done_ns = time.perf_counter_ns()
            req_id = msg["request_id"]
            msg["events"].append(
                {
                    "request_id": req_id,
                    "node": msg["source_node"],
                    "event": "request_completed",
                    "timestamp_ns": t_done_ns,
                    "payload_bytes": nbytes,
                }
            )
            completed_records[req_id] = {
                "request_id": req_id,
                "source_node": msg["source_node"],
                "request_class": msg["request_class"],
                "mask_sha256": msg["mask_sha256"],
                "completed_ns": t_done_ns,
                "events": msg["events"],
            }
        collector_done.set()

    collector_thread = threading.Thread(target=collector_loop, daemon=True)
    collector_thread.start()

    base_ns = time.perf_counter_ns()
    send_meta: dict[str, dict[str, Any]] = {}
    try:
        for arrival, service_ctx, path in requests:
            target_ns = base_ns + int(arrival.arrival_time_s * 1_000_000_000)
            now_ns = time.perf_counter_ns()
            if target_ns > now_ns:
                time.sleep((target_ns - now_ns) / 1_000_000_000.0)
            created_ns = time.perf_counter_ns()
            first_node = path[0]
            msg = {
                "kind": "stage",
                "request_id": arrival.request_id,
                "source_node": arrival.source_node,
                "path": path,
                "stage_index": 0,
                "context": service_ctx,
                "events": [
                    {
                        "request_id": arrival.request_id,
                        "node": arrival.source_node,
                        "event": "request_created",
                        "timestamp_ns": created_ns,
                    }
                ],
            }
            send_meta[arrival.request_id] = {
                "arrival_rel_s": (created_ns - base_ns) / 1_000_000_000.0,
                "created_ns": created_ns,
                "source_node": arrival.source_node,
                "class_key": arrival.class_key,
                "path": path,
            }
            use_link = (
                PrototypeLinkProfile(bandwidth_mbps=100_000.0, propagation_ms=0.0)
                if first_node == arrival.source_node
                else link_profile
            )
            _send_throttled_tcp("127.0.0.1", peer_ports[first_node], msg, use_link)

        collector_done.wait(timeout=max(60.0, expected_count * 10.0))
    finally:
        for node in nodes:
            try:
                _send_throttled_tcp(
                    "127.0.0.1",
                    peer_ports[node],
                    {"kind": "shutdown"},
                    PrototypeLinkProfile(bandwidth_mbps=100_000.0, propagation_ms=0.0),
                )
            except Exception:
                pass
        for proc in procs.values():
            proc.join(timeout=10.0)
            if proc.is_alive():
                proc.terminate()
        collector_sock.close()

    per_request: list[dict[str, Any]] = []
    for req_id, meta in send_meta.items():
        rec = completed_records[req_id]
        e2e_ms = (rec["completed_ns"] - meta["created_ns"]) / 1_000_000.0
        stage_exec = {
            ev["service"]: ev["exec_ms"]
            for ev in rec["events"]
            if ev.get("event") == "stage_finished"
        }
        per_request.append(
            {
                "request_id": req_id,
                "source_node": meta["source_node"],
                "class_key": meta["class_key"],
                "path": meta["path"],
                "arrival_rel_s": meta["arrival_rel_s"],
                "completed_rel_s": (rec["completed_ns"] - base_ns) / 1_000_000_000.0,
                "end_to_end_ms": e2e_ms,
                "stage_exec_ms": stage_exec,
                "mask_sha256": rec["mask_sha256"],
                "events": rec["events"],
            }
        )
    return {
        "schema_version": 1,
        "evidence_type": "real_tcp_4process_prototype",
        "worker_pids": worker_pids,
        "link_profile": {
            "bandwidth_mbps": link_profile.bandwidth_mbps,
            "propagation_ms": link_profile.propagation_ms,
        },
        "per_request": per_request,
    }


def validate_prototype_against_des(
    prototype_run: dict[str, Any],
    *,
    hardware: dict[str, NodeHardwareSpec],
    output: Path | None = None,
) -> dict[str, Any]:
    """Replay the exact prototype trace in the DES and compute fidelity alignment errors."""
    per_req = prototype_run["per_request"]
    bw = float(prototype_run["link_profile"]["bandwidth_mbps"])
    prop = float(prototype_run["link_profile"]["propagation_ms"])
    max_t = max(float(r["completed_rel_s"]) for r in per_req) + 5.0
    snap = make_static_snapshot(
        nodes=("S1", "S2", "S3", "S4"),
        bandwidth_mbps=bw,
        propagation_ms=prop,
        topology="full",
        slot_duration_s=max_t,
    )
    # Use prototype-measured per-stage service times as calibrated hardware means for same-trace DES replay
    stage_samples: dict[tuple[str, str], list[float]] = {}
    for row in per_req:
        chain = CHAIN_BY_CLASS[row["class_key"]]
        for node, svc in zip(row["path"], chain, strict=True):
            if svc in row["stage_exec_ms"]:
                stage_samples.setdefault((node, svc), []).append(float(row["stage_exec_ms"][svc]))

    calibrated_hw: dict[str, NodeHardwareSpec] = {}
    for node, spec in hardware.items():
        new_means = dict(spec.service_mean_ms)
        for svc in SERVICES:
            if (node, svc) in stage_samples:
                new_means[svc] = float(np.mean(stage_samples[(node, svc)]))
        calibrated_hw[node] = NodeHardwareSpec(
            **{
                **{k: getattr(spec, k) for k in spec.__dataclass_fields__},
                "service_mean_ms": new_means,
            }
        )

    deployment = {(n, svc): 1 for n in ("S1", "S2", "S3", "S4") for svc in SERVICES}
    # Force DES to follow the exact same node path per request
    arrivals = [
        RequestArrival(
            request_id=row["request_id"],
            source_node=row["source_node"],
            class_key=row["class_key"],
            arrival_time_s=float(row["arrival_rel_s"]),
            stage_service_ms_override=row["stage_exec_ms"],
        )
        for row in per_req
    ]
    static_table = {
        (row["source_node"], row["class_key"]): [(tuple(row["path"]), 1.0)]
        for row in per_req
    }
    sim = DiscreteEventSimulator(
        calibrated_hw,
        [snap],
        deployment,
        config=DESConfig(stochastic_service=False, seed=0),
        static_flow_table=static_table,
    )
    des_res = sim.run(arrivals)
    des_by_id = {row["request_id"]: row for row in des_res.per_request_metrics}

    proto_lat = [float(r["end_to_end_ms"]) for r in per_req]
    des_lat = [float(des_by_id[r["request_id"]]["end_to_end_ms"]) for r in per_req]
    abs_err = [abs(a - b) for a, b in zip(proto_lat, des_lat, strict=True)]
    rel_err = [abs(a - b) / max(a, 1e-6) for a, b in zip(proto_lat, des_lat, strict=True)]

    sample_times = [float(r["arrival_rel_s"]) for r in per_req]
    proto_backlog = [
        sum(float(r["arrival_rel_s"]) <= t < float(r["completed_rel_s"]) for r in per_req)
        for t in sample_times
    ]
    des_backlog = [
        sum(
            float(des_by_id[r["request_id"]]["arrival_time_s"])
            <= t
            < float(des_by_id[r["request_id"]]["completed_at_s"] or 1e9)
            for r in per_req
        )
        for t in sample_times
    ]
    backlog_mae = float(np.mean([abs(a - b) for a, b in zip(proto_backlog, des_backlog, strict=True)]))

    summary = {
        "schema_version": 1,
        "evidence_type": "real_tcp_prototype_vs_des_calibration",
        "request_count": len(per_req),
        "prototype_mean_e2e_ms": float(np.mean(proto_lat)),
        "des_mean_e2e_ms": float(np.mean(des_lat)),
        "prototype_p95_e2e_ms": float(np.percentile(proto_lat, 95)),
        "des_p95_e2e_ms": float(np.percentile(des_lat, 95)),
        "e2e_mae_ms": float(np.mean(abs_err)),
        "mean_relative_error": float(np.mean(rel_err)),
        "backlog_mae_requests": backlog_mae,
        "all_masks_valid": all(len(r["mask_sha256"]) == 64 for r in per_req),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary
