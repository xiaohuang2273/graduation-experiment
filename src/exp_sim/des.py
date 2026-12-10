from __future__ import annotations

import heapq
import json
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .domain import IlluminationMode, RequestClass, TerrainClass
from .orbit import NetworkSnapshot, REQUEST_CLASS_KEYS, REQUEST_CLASS_ORDER

SERVICES: tuple[str, ...] = tuple("ABCDEFGH")
SERVICE_INDEX: dict[str, int] = {service: idx for idx, service in enumerate(SERVICES)}
GPU_SERVICES: frozenset[str] = frozenset("DEFG")

# Measured P0/P3 payload sizes in bytes:
# source->A (int16 13x512x512), A->B/C (int16), B/C->D-G (float32), D-G->H (float32+mask), H->source (uint8 mask)
STAGE_PAYLOAD_BYTES: tuple[int, int, int, int, int] = (
    6_816_143,
    6_816_143,
    13_631_972,
    13_894_189,
    262_466,
)
WEIGHTS_MIGRATION_BYTES: int = 26_794_818

CLASS_BY_KEY: dict[str, RequestClass] = {item.key: item for item in REQUEST_CLASS_ORDER}
CHAIN_BY_CLASS: dict[str, tuple[str, str, str, str]] = {
    item.key: tuple(svc.value for svc in item.service_chain)  # type: ignore[misc]
    for item in REQUEST_CLASS_ORDER
}


@dataclass(frozen=True, slots=True)
class NodeHardwareSpec:
    node_id: str
    archetype: str
    cpu_cores: float
    gpu_quota: float
    memory_gib: float
    vram_gib: float
    storage_gib: float
    base_power_w: float
    max_power_w: float
    battery_capacity_j: float
    battery_min_j: float
    battery_init_j: float
    compatible_services: frozenset[str]
    service_mean_ms: dict[str, float]
    service_cv: dict[str, float]
    warm_ready_s: float
    cold_ready_s: float
    gpu_shared_scaling: tuple[float, ...]
    instance_cpu: dict[str, float]
    instance_gpu: dict[str, float]
    instance_memory_gib: dict[str, float]
    instance_vram_gib: dict[str, float]
    instance_storage_gib: dict[str, float]
    instance_idle_power_w: dict[str, float]
    instance_busy_power_w: dict[str, float]
    evidence_type: str = "mapped"


@dataclass(frozen=True, slots=True)
class RequestArrival:
    request_id: str
    source_node: str
    class_key: str
    arrival_time_s: float
    sample_id: str = ""
    stage_service_ms_override: dict[str, float] | None = None
    deadline_s: float | None = None


@dataclass(frozen=True, slots=True)
class ReconfigAction:
    kind: str  # "hold" | "add" | "remove" | "migrate"
    service: str = ""
    source_node: str | None = None
    target_node: str | None = None
    cached: bool = True
    emergency: bool = False

    def key(self) -> tuple[Any, ...]:
        return (self.kind, self.service, self.source_node, self.target_node, self.cached)


@dataclass(slots=True)
class ServiceInstance:
    instance_id: int
    node_id: str
    service: str
    state: str  # "warm" | "ready" | "drain" | "removed"
    created_at_s: float
    last_change_s: float
    ready_at_s: float | None = None
    busy_until_s: float = 0.0
    current_exec_s: float = 0.0
    in_flight_request_id: str | None = None
    bound_queue: deque[tuple[str, int]] = field(default_factory=deque)
    # When migrating: once this target instance becomes READY, drain this source instance ID
    migrate_source_instance_id: int | None = None


@dataclass(slots=True)
class RequestRuntime:
    arrival: RequestArrival
    chain: tuple[str, str, str, str]
    stage_index: int = 0  # 0..3 compute stages, 4 = returning to source, 5 = finished
    current_node: str = ""
    status: str = "active"  # "active" | "completed" | "rejected"
    completed_at_s: float | None = None
    rejected_reason: str = ""
    total_queue_s: float = 0.0
    total_compute_s: float = 0.0
    total_network_s: float = 0.0
    stage_nodes: list[str] = field(default_factory=list)
    planned_path: tuple[str, str, str, str] | None = None
    stage_enqueued_at_s: float = 0.0
    retry_count: int = 0


@dataclass(slots=True)
class LinkTransferTask:
    transfer_id: int
    kind: str  # "biz" | "cfg"
    remaining_bits: float
    total_bits: float
    route_edges: tuple[tuple[str, str], ...]
    hop_index: int
    started_at_s: float
    request_id: str | None = None
    stage_index: int | None = None
    target_instance_id: int | None = None
    enqueued_at_s: float = 0.0


@dataclass(slots=True)
class LinkQueueState:
    edge: tuple[str, str]
    active: LinkTransferTask | None = None
    active_last_update_s: float = 0.0
    active_event_seq: int = -1
    waiting: deque[LinkTransferTask] = field(default_factory=deque)
    bytes_transferred_biz: int = 0
    bytes_transferred_cfg: int = 0
    slot_busy_time_s: float = 0.0


@dataclass(frozen=True, slots=True)
class DESConfig:
    stochastic_service: bool = True
    seed: int = 0
    max_queue_per_pool: int = 64
    min_dwell_time_s: float = 20.0
    max_actions_per_period: int = 2
    control_period_s: float = 10.0
    retry_delay_s: float = 0.5
    record_events: bool = False
    warmup_window_s: float = 0.0
    link_tx_power_w_per_100mbps: float = 2.0
    temp_warm_memory_factor: float = 0.15


@dataclass(slots=True)
class DESStateView:
    now_s: float
    slot_index: int
    snapshot: NetworkSnapshot
    hardware: dict[str, NodeHardwareSpec]
    ready_counts: dict[tuple[str, str], int]
    warm_counts: dict[tuple[str, str], int]
    drain_counts: dict[tuple[str, str], int]
    pool_backlog: dict[tuple[str, str], int]
    pool_remaining_work_s: dict[tuple[str, str], float]
    link_backlog_bits: dict[tuple[str, str], float]
    battery_j: dict[str, float]
    active_requests: int
    recent_arrivals_by_slot: dict[tuple[int, str, str], int]
    instance_last_change_s: dict[tuple[str, str], float]


@dataclass(slots=True)
class DESResult:
    total_generated: int
    completed_count: int
    rejected_count: int
    terminal_backlog: int
    completion_rate: float
    throughput_rps: float
    end_to_end_mean_ms: float
    end_to_end_p50_ms: float
    end_to_end_p95_ms: float
    end_to_end_p99_ms: float
    queue_mean_ms: float
    compute_mean_ms: float
    network_mean_ms: float
    cumulative_stay_request_s: float
    reconfiguration_count: int
    failed_action_count: int
    migration_bytes: int
    business_transfer_bytes: int
    constraint_violations: int
    energy_violations: int
    power_violations: int
    resource_violations: int
    min_battery_soc_fraction: float
    per_request_metrics: list[dict[str, Any]] = field(default_factory=list)
    backlog_trace: list[dict[str, float]] = field(default_factory=list)
    battery_trace: list[dict[str, Any]] = field(default_factory=list)
    request_events: list[dict[str, Any]] = field(default_factory=list)
    instance_events: list[dict[str, Any]] = field(default_factory=list)


def load_hardware_specs(
    *,
    num_nodes: int = 4,
    capacity_path: Path = Path("artifacts/p1/capacity_cloudsen12.json"),
    lifecycle_path: Path = Path("artifacts/p2/lifecycle_mapped.json"),
    nodes_path: Path = Path("configs/nodes.yaml"),
    formal_ch3_path: Path = Path("configs/formal_ch3.yaml"),
    resource_scaling: str = "fixed_per_node",
    rate_multiplier_override: dict[str, float] | None = None,
    strict_gpu_compatibility: bool = False,
    battery_scale: float = 1.0,
) -> dict[str, NodeHardwareSpec]:
    """Load calibrated P1/P2 hardware profiles for N=4..16 satellites."""
    cap_data = json.loads(capacity_path.read_text(encoding="utf-8"))
    life_data = json.loads(lifecycle_path.read_text(encoding="utf-8"))
    nodes_cfg = yaml.safe_load(nodes_path.read_text(encoding="utf-8"))["nodes"]
    ch3_cfg = yaml.safe_load(formal_ch3_path.read_text(encoding="utf-8"))

    cap_by_node: dict[str, dict[str, tuple[float, str]]] = {}
    for row in cap_data["rows"]:
        cap_by_node.setdefault(row["node"], {})[row["service"]] = (
            float(row["mean_service_ms"]),
            str(row["evidence_type"]),
        )
    life_by_node = {row["node"]: row for row in life_data["rows"]}
    gpu_scaling = tuple(float(x) for x in ch3_cfg["gpu_shared_scaling"])
    inst_res = ch3_cfg["instance_resources"]
    node_limits = ch3_cfg["node_limits"]

    archetypes = ("S1", "S2", "S3", "S4")
    scale_factor = 1.0 if resource_scaling == "fixed_per_node" else (4.0 / max(num_nodes, 4))

    # Realistic battery packs sized for LEO EO satellites (Wh -> Joules)
    # Scaled so prolonged eclipse + heavy load genuinely tests energy feasibility in D1/D2
    battery_wh_by_arch = {"S1": 18.0, "S2": 32.0, "S3": 26.0, "S4": 65.0}
    vram_by_arch = {"S1": 0.0, "S2": 0.0, "S3": 12.0, "S4": 48.0}
    storage_by_arch = {"S1": 32.0, "S2": 64.0, "S3": 64.0, "S4": 128.0}

    specs: dict[str, NodeHardwareSpec] = {}
    for idx in range(num_nodes):
        node_id = f"S{idx + 1}"
        arch = archetypes[idx % len(archetypes)]
        lim = node_limits[arch]
        pwr = nodes_cfg[arch]["power_scenario_w"]
        life = life_by_node[arch]

        is_gpu_node = float(lim["gpu"]) > 0.0
        rate_mult = 1.0
        if rate_multiplier_override and node_id in rate_multiplier_override:
            rate_mult = float(rate_multiplier_override[node_id])
        elif rate_multiplier_override and arch in rate_multiplier_override:
            rate_mult = float(rate_multiplier_override[arch])

        mean_ms: dict[str, float] = {}
        cv_map: dict[str, float] = {}
        inst_cpu: dict[str, float] = {}
        inst_gpu: dict[str, float] = {}
        inst_mem: dict[str, float] = {}
        inst_vram: dict[str, float] = {}
        inst_stor: dict[str, float] = {}
        inst_idle_p: dict[str, float] = {}
        inst_busy_p: dict[str, float] = {}

        for svc in SERVICES:
            base_ms, _ = cap_by_node[arch][svc]
            mean_ms[svc] = base_ms / max(rate_mult, 1e-6)
            # Empirical P1 observation: CPU detection has higher jitter (CV ~0.18), GPU is tight (~0.06)
            if svc in GPU_SERVICES:
                cv_map[svc] = 0.06 if is_gpu_node else 0.18
            else:
                cv_map[svc] = 0.08
            group = (
                "gpu_detection"
                if svc in GPU_SERVICES and is_gpu_node
                else ("cpu_detection" if svc in GPU_SERVICES else svc)
            )
            r = inst_res[group]
            inst_cpu[svc] = float(r["cpu"])
            inst_gpu[svc] = float(r["gpu"])
            inst_mem[svc] = float(r["memory_gib"])
            inst_vram[svc] = 1.5 if (svc in GPU_SERVICES and is_gpu_node) else 0.0
            inst_stor[svc] = 0.35 if svc in GPU_SERVICES else 0.10
            inst_idle_p[svc] = float(r["power_w"]) * 0.45
            inst_busy_p[svc] = float(r["power_w"]) * 1.15

        compatible = set(SERVICES)
        if strict_gpu_compatibility and arch == "S1":
            # Optional heterogeneous hardware incompatibility (e.g., S1 cannot run heavy terrain D/E/F/G)
            compatible -= {"E", "F"}

        cap_j = battery_wh_by_arch[arch] * 3600.0 * battery_scale
        min_j = 0.20 * cap_j
        init_j = 0.80 * cap_j

        specs[node_id] = NodeHardwareSpec(
            node_id=node_id,
            archetype=arch,
            cpu_cores=max(1.0, float(lim["cpu"]) * scale_factor),
            gpu_quota=float(lim["gpu"]) * scale_factor if is_gpu_node else 0.0,
            memory_gib=max(2.0, float(lim["memory_gib"]) * scale_factor),
            vram_gib=vram_by_arch[arch] * scale_factor if is_gpu_node else 0.0,
            storage_gib=storage_by_arch[arch] * scale_factor,
            base_power_w=float(pwr["low"]),
            max_power_w=float(pwr["high"]),
            battery_capacity_j=cap_j,
            battery_min_j=min_j,
            battery_init_j=init_j,
            compatible_services=frozenset(compatible),
            service_mean_ms=mean_ms,
            service_cv=cv_map,
            warm_ready_s=float(life["warm_cached_ready_ms"]) / 1000.0,
            cold_ready_s=float(life["cold_ready_ms"]) / 1000.0,
            gpu_shared_scaling=gpu_scaling,
            instance_cpu=inst_cpu,
            instance_gpu=inst_gpu,
            instance_memory_gib=inst_mem,
            instance_vram_gib=inst_vram,
            instance_storage_gib=inst_stor,
            instance_idle_power_w=inst_idle_p,
            instance_busy_power_w=inst_busy_p,
            evidence_type="measured" if arch == "S4" and idx == 3 else "mapped",
        )
    return specs


def generate_request_trace(
    snapshots: list[NetworkSnapshot],
    *,
    seed: int = 0,
    rate_scale: float = 1.0,
    burst_windows: tuple[tuple[float, float, float, str | None], ...] = (),
    sample_ids_by_class: dict[str, list[str]] | None = None,
    stage_ms_by_sample: dict[str, dict[str, float]] | None = None,
) -> list[RequestArrival]:
    """Generate a reproducible Poisson/burst request trace aligned to time-varying snapshots."""
    rng = np.random.default_rng(seed)
    arrivals: list[RequestArrival] = []
    req_counter = 0
    for snap in snapshots:
        t0 = snap.time_s
        dt = snap.slot_duration_s
        for node in snap.nodes:
            base_rate = float(snap.source_rates_rps.get(node, 1.0)) * rate_scale
            for b_start, b_end, b_mult, b_node in burst_windows:
                if b_start <= t0 < b_end and (b_node is None or b_node == node):
                    base_rate *= b_mult
            expected = max(0.0, base_rate * dt)
            count = int(rng.poisson(expected))
            if count <= 0:
                continue
            offsets = np.sort(rng.uniform(0.0, dt, size=count))
            probs = np.asarray(snap.source_class_probabilities[node], dtype=float)
            probs = np.maximum(probs, 0.0)
            probs /= max(float(probs.sum()), 1e-12)
            class_indices = rng.choice(len(REQUEST_CLASS_KEYS), size=count, p=probs)
            for offset, c_idx in zip(offsets, class_indices, strict=True):
                req_counter += 1
                class_key = REQUEST_CLASS_KEYS[int(c_idx)]
                sample_id = ""
                override = None
                if sample_ids_by_class and sample_ids_by_class.get(class_key):
                    pool = sample_ids_by_class[class_key]
                    sample_id = pool[int(rng.integers(len(pool)))]
                    if stage_ms_by_sample and sample_id in stage_ms_by_sample:
                        override = stage_ms_by_sample[sample_id]
                arrivals.append(
                    RequestArrival(
                        request_id=f"req_{req_counter:06d}",
                        source_node=node,
                        class_key=class_key,
                        arrival_time_s=float(t0 + offset),
                        sample_id=sample_id,
                        stage_service_ms_override=override,
                    )
                )
    arrivals.sort(key=lambda item: (item.arrival_time_s, item.request_id))
    return arrivals


def estimate_transfer_time_s(
    source: str,
    target: str,
    payload_bytes: int,
    snapshot: NetworkSnapshot,
    link_backlog_bits: dict[tuple[str, str], float],
) -> float:
    if source == target:
        return 0.0
    if not snapshot.reachability.get((source, target), False):
        return float("inf")
    edges = snapshot.path_edges(source, target)
    if not edges:
        return float("inf")
    total_s = 0.0
    bits = float(payload_bytes * 8)
    for edge in edges:
        link = snapshot.links[edge]
        if not link.available or link.bandwidth_mbps <= 0.0:
            return float("inf")
        bps = link.bandwidth_mbps * 1_000_000.0
        backlog = link_backlog_bits.get(edge, 0.0)
        total_s += (backlog + bits) / bps + link.propagation_ms / 1000.0
    return total_s


def default_fast_dispatch(
    req: RequestRuntime,
    stage_index: int,
    state: DESStateView,
    *,
    effective_service_ms_fn: Callable[[str, str], float],
) -> str | None:
    """Thesis Eq. (4.13) online fast dispatcher: input transfer + wait + exec + tail return."""
    chain = req.chain
    service = chain[stage_index]
    current_node = req.current_node
    payload_bytes = STAGE_PAYLOAD_BYTES[stage_index]
    snapshot = state.snapshot

    candidates = [
        node
        for node in snapshot.nodes
        if state.ready_counts.get((node, service), 0) > 0
        and snapshot.reachability.get((current_node, node), False)
    ]
    if not candidates:
        return None

    # Precompute tail cost from each node for remaining stages (DP backward from stage 3 -> return)
    tail_cost: dict[tuple[int, str], float] = {}
    for node in snapshot.nodes:
        ret_s = estimate_transfer_time_s(
            node, req.arrival.source_node, STAGE_PAYLOAD_BYTES[4], snapshot, state.link_backlog_bits
        )
        tail_cost[(4, node)] = ret_s

    for h in range(3, stage_index, -1):
        svc_h = chain[h]
        ready_nodes_h = [n for n in snapshot.nodes if state.ready_counts.get((n, svc_h), 0) > 0]
        for prev_node in snapshot.nodes:
            best_h = float("inf")
            for next_node in ready_nodes_h:
                t_in = estimate_transfer_time_s(
                    prev_node, next_node, STAGE_PAYLOAD_BYTES[h], snapshot, state.link_backlog_bits
                )
                if not math.isfinite(t_in):
                    continue
                ready_n = max(1, state.ready_counts.get((next_node, svc_h), 1))
                w_est = state.pool_remaining_work_s.get((next_node, svc_h), 0.0) / ready_n
                exe_s = effective_service_ms_fn(next_node, svc_h) / 1000.0
                cand_val = t_in + w_est + exe_s + tail_cost.get((h + 1, next_node), float("inf"))
                if cand_val < best_h:
                    best_h = cand_val
            tail_cost[(h, prev_node)] = best_h

    best_node: str | None = None
    best_score = float("inf")
    for node in candidates:
        t_in = estimate_transfer_time_s(
            current_node, node, payload_bytes, snapshot, state.link_backlog_bits
        )
        if not math.isfinite(t_in):
            continue
        ready_n = max(1, state.ready_counts.get((node, service), 1))
        w_est = state.pool_remaining_work_s.get((node, service), 0.0) / ready_n
        exe_s = effective_service_ms_fn(node, service) / 1000.0
        tail_s = tail_cost.get((stage_index + 1, node), 0.0)
        # If tail is temporarily unreachable (transient outage), penalize heavily but still allow progress
        if not math.isfinite(tail_s):
            tail_s = 120.0
        score = t_in + w_est + exe_s + tail_s
        if score < best_score - 1e-12:
            best_score = score
            best_node = node
    return best_node


class DiscreteEventSimulator:
    """High-fidelity 4-stage multi-satellite microservice discrete-event simulator."""

    def __init__(
        self,
        hardware: dict[str, NodeHardwareSpec],
        snapshots: list[NetworkSnapshot],
        initial_deployment: dict[tuple[str, str], int],
        *,
        config: DESConfig | None = None,
        static_flow_table: dict[tuple[str, str], list[tuple[tuple[str, str, str, str], float]]] | None = None,
        slow_controller: Callable[[DESStateView], list[ReconfigAction]] | None = None,
    ) -> None:
        if not snapshots:
            raise ValueError("snapshots must be non-empty")
        self.hardware = hardware
        self.snapshots = snapshots
        self.config = config or DESConfig()
        self.static_flow_table = static_flow_table
        self.slow_controller = slow_controller

        self.nodes = snapshots[0].nodes
        self.slot_duration_s = snapshots[0].slot_duration_s
        self.t_start_s = snapshots[0].time_s
        self.t_end_s = snapshots[-1].time_s + self.slot_duration_s

        self.rng = np.random.default_rng(self.config.seed)
        self.now_s = self.t_start_s
        self.current_slot = 0
        self._event_seq = 0
        self._queue: list[tuple[float, int, str, Any]] = []

        self._next_instance_id = 1
        self._next_transfer_id = 1
        self.instances: dict[int, ServiceInstance] = {}
        self.pool_instances: dict[tuple[str, str], list[int]] = {
            (node, svc): [] for node in self.nodes for svc in SERVICES
        }
        self.pool_waiting: dict[tuple[str, str], deque[tuple[str, int]]] = {
            (node, svc): deque() for node in self.nodes for svc in SERVICES
        }
        self.pool_busy_time_slot: dict[tuple[str, str], float] = {
            (node, svc): 0.0 for node in self.nodes for svc in SERVICES
        }
        self.last_change_by_pool: dict[tuple[str, str], float] = {
            (node, svc): -1e9 for node in self.nodes for svc in SERVICES
        }

        self.links: dict[tuple[str, str], LinkQueueState] = {
            (u, v): LinkQueueState(edge=(u, v))
            for u in self.nodes
            for v in self.nodes
            if u != v
        }
        self.requests: dict[str, RequestRuntime] = {}
        self.battery_j: dict[str, float] = {
            node: self.hardware[node].battery_init_j for node in self.nodes
        }
        self.min_soc_fraction = 1.0
        self.reconfig_count = 0
        self.failed_action_count = 0
        self.migration_bytes = 0
        self.business_transfer_bytes = 0
        self.energy_violations = 0
        self.power_violations = 0
        self.resource_violations = 0
        self.recent_arrivals: dict[tuple[int, str, str], int] = {}

        self.request_events: list[dict[str, Any]] = []
        self.instance_events: list[dict[str, Any]] = []
        self.backlog_trace: list[dict[str, float]] = []
        self.battery_trace: list[dict[str, Any]] = []

        # Initialize ready instances from initial_deployment
        for (node, svc), count in initial_deployment.items():
            for _ in range(int(count)):
                inst = ServiceInstance(
                    instance_id=self._next_instance_id,
                    node_id=node,
                    service=svc,
                    state="ready",
                    created_at_s=self.t_start_s,
                    last_change_s=self.t_start_s,
                    ready_at_s=self.t_start_s,
                )
                self._next_instance_id += 1
                self.instances[inst.instance_id] = inst
                self.pool_instances[(node, svc)].append(inst.instance_id)

    def _push(self, time_s: float, kind: str, payload: Any) -> int:
        self._event_seq += 1
        heapq.heappush(self._queue, (float(time_s), self._event_seq, kind, payload))
        return self._event_seq

    @property
    def current_snapshot(self) -> NetworkSnapshot:
        idx = min(self.current_slot, len(self.snapshots) - 1)
        return self.snapshots[idx]

    def _log_req(self, req_id: str, event: str, **extra: Any) -> None:
        if self.config.record_events:
            self.request_events.append(
                {"time_s": self.now_s, "request_id": req_id, "event": event, **extra}
            )

    def _log_inst(self, inst_id: int, node: str, svc: str, event: str, **extra: Any) -> None:
        if self.config.record_events:
            self.instance_events.append(
                {
                    "time_s": self.now_s,
                    "instance_id": inst_id,
                    "node": node,
                    "service": svc,
                    "event": event,
                    **extra,
                }
            )

    def _active_gpu_detection_count(self, node: str) -> int:
        total = 0
        for svc in GPU_SERVICES:
            for iid in self.pool_instances[(node, svc)]:
                if self.instances[iid].state in ("ready", "drain"):
                    total += 1
        return total

    def effective_service_ms(self, node: str, service: str) -> float:
        hw = self.hardware[node]
        base = hw.service_mean_ms[service]
        if service in GPU_SERVICES and hw.gpu_quota > 0.0:
            gpu_count = max(1, self._active_gpu_detection_count(node))
            scale_idx = min(gpu_count, len(hw.gpu_shared_scaling) - 1)
            scaling = max(hw.gpu_shared_scaling[scale_idx], 1e-6)
            # Total throughput scales by gpu_scaling[c], so per-instance service time scales by c / gpu_scaling[c]
            return base * (gpu_count / scaling)
        return base

    def _sample_service_s(self, node: str, service: str, req: RequestRuntime) -> float:
        if req.arrival.stage_service_ms_override and service in req.arrival.stage_service_ms_override:
            # Preserve exact measured sample ratio when real sample overrides are provided
            hw = self.hardware[node]
            s4_ref = req.arrival.stage_service_ms_override[service]
            # Scale proportionally if running on mapped node
            ratio = self.effective_service_ms(node, service) / max(hw.service_mean_ms[service], 1e-6)
            if hw.archetype == "S4":
                return max(0.0001, (s4_ref * ratio) / 1000.0)
        mean_ms = self.effective_service_ms(node, service)
        if not self.config.stochastic_service:
            return mean_ms / 1000.0
        cv = self.hardware[node].service_cv.get(service, 0.08)
        if cv <= 1e-6:
            return mean_ms / 1000.0
        # Gamma distribution with exact mean and coefficient of variation (positive, skewed right tail)
        shape = 1.0 / (cv * cv)
        scale = mean_ms / shape
        return float(max(0.05, self.rng.gamma(shape, scale))) / 1000.0

    def node_resource_usage(
        self,
        node: str,
        *,
        extra_service: str | None = None,
        extra_warm: bool = False,
    ) -> dict[str, float]:
        hw = self.hardware[node]
        cpu = gpu = mem = vram = stor = idle_p = peak_p = 0.0
        for svc in SERVICES:
            for iid in self.pool_instances[(node, svc)]:
                inst = self.instances[iid]
                if inst.state == "removed":
                    continue
                cpu += hw.instance_cpu[svc]
                gpu += hw.instance_gpu[svc]
                mem += hw.instance_memory_gib[svc] * (
                    1.0 + self.config.temp_warm_memory_factor if inst.state == "warm" else 1.0
                )
                vram += hw.instance_vram_gib[svc] * (
                    1.0 + self.config.temp_warm_memory_factor if inst.state == "warm" else 1.0
                )
                stor += hw.instance_storage_gib[svc]
                idle_p += hw.instance_idle_power_w[svc]
                peak_p += hw.instance_busy_power_w[svc]
        if extra_service is not None:
            cpu += hw.instance_cpu[extra_service]
            gpu += hw.instance_gpu[extra_service]
            mem += hw.instance_memory_gib[extra_service] * (
                1.0 + self.config.temp_warm_memory_factor if extra_warm else 1.0
            )
            vram += hw.instance_vram_gib[extra_service] * (
                1.0 + self.config.temp_warm_memory_factor if extra_warm else 1.0
            )
            stor += hw.instance_storage_gib[extra_service]
            idle_p += hw.instance_idle_power_w[extra_service]
            peak_p += hw.instance_busy_power_w[extra_service]
        return {
            "cpu": cpu,
            "gpu": gpu,
            "memory_gib": mem,
            "vram_gib": vram,
            "storage_gib": stor,
            "idle_power_w": hw.base_power_w + idle_p,
            "peak_power_w": hw.base_power_w + peak_p,
        }

    def can_add_instance(self, node: str, service: str) -> tuple[bool, str]:
        hw = self.hardware[node]
        if service not in hw.compatible_services:
            return False, "incompatible"
        usage = self.node_resource_usage(node, extra_service=service, extra_warm=True)
        if usage["cpu"] > hw.cpu_cores + 1e-9:
            return False, "cpu"
        if usage["gpu"] > hw.gpu_quota + 1e-9:
            return False, "gpu"
        if usage["memory_gib"] > hw.memory_gib + 1e-9:
            return False, "memory"
        if usage["vram_gib"] > hw.vram_gib + 1e-9:
            return False, "vram"
        if usage["storage_gib"] > hw.storage_gib + 1e-9:
            return False, "storage"
        if usage["peak_power_w"] > hw.max_power_w + 1e-9:
            return False, "peak_power"
        return True, ""

    def state_view(self) -> DESStateView:
        ready_counts: dict[tuple[str, str], int] = {}
        warm_counts: dict[tuple[str, str], int] = {}
        drain_counts: dict[tuple[str, str], int] = {}
        pool_backlog: dict[tuple[str, str], int] = {}
        pool_rem_work: dict[tuple[str, str], float] = {}

        for node in self.nodes:
            for svc in SERVICES:
                key = (node, svc)
                r = w = d = 0
                rem_work = 0.0
                q_count = len(self.pool_waiting[key])
                svc_s = self.effective_service_ms(node, svc) / 1000.0
                rem_work += q_count * svc_s
                for iid in self.pool_instances[key]:
                    inst = self.instances[iid]
                    if inst.state == "ready":
                        r += 1
                    elif inst.state == "warm":
                        w += 1
                    elif inst.state == "drain":
                        d += 1
                    if inst.in_flight_request_id is not None:
                        rem_work += max(0.0, inst.busy_until_s - self.now_s)
                        q_count += 1
                    if inst.bound_queue:
                        rem_work += len(inst.bound_queue) * svc_s
                        q_count += len(inst.bound_queue)
                ready_counts[key] = r
                warm_counts[key] = w
                drain_counts[key] = d
                pool_backlog[key] = q_count
                pool_rem_work[key] = rem_work

        link_backlog: dict[tuple[str, str], float] = {}
        for edge, lq in self.links.items():
            bits = sum(task.remaining_bits for task in lq.waiting)
            if lq.active is not None:
                # Account for bits already serialized since last update
                link_state = self.current_snapshot.links[edge]
                if link_state.available and link_state.bandwidth_mbps > 0.0:
                    elapsed = max(0.0, self.now_s - lq.active_last_update_s)
                    sent = elapsed * link_state.bandwidth_mbps * 1_000_000.0
                    bits += max(0.0, lq.active.remaining_bits - sent)
                else:
                    bits += lq.active.remaining_bits
            link_backlog[edge] = bits

        active_reqs = sum(1 for r in self.requests.values() if r.status == "active")
        return DESStateView(
            now_s=self.now_s,
            slot_index=self.current_slot,
            snapshot=self.current_snapshot,
            hardware=self.hardware,
            ready_counts=ready_counts,
            warm_counts=warm_counts,
            drain_counts=drain_counts,
            pool_backlog=pool_backlog,
            pool_remaining_work_s=pool_rem_work,
            link_backlog_bits=link_backlog,
            battery_j=dict(self.battery_j),
            active_requests=active_reqs,
            recent_arrivals_by_slot=dict(self.recent_arrivals),
            instance_last_change_s=dict(self.last_change_by_pool),
        )

    def _advance_link_clock(self, lq: LinkQueueState, prev_snapshot: NetworkSnapshot) -> None:
        if lq.active is None:
            return
        prev_state = prev_snapshot.links[lq.edge]
        elapsed = max(0.0, self.now_s - lq.active_last_update_s)
        if prev_state.available and prev_state.bandwidth_mbps > 0.0 and elapsed > 0.0:
            sent_bits = elapsed * prev_state.bandwidth_mbps * 1_000_000.0
            lq.active.remaining_bits = max(0.0, lq.active.remaining_bits - sent_bits)
            lq.slot_busy_time_s += elapsed
        lq.active_last_update_s = self.now_s

    def _schedule_link_tx(self, lq: LinkQueueState) -> None:
        if lq.active is None:
            if not lq.waiting:
                return
            lq.active = lq.waiting.popleft()
            lq.active_last_update_s = self.now_s
        link_state = self.current_snapshot.links[lq.edge]
        if not link_state.available or link_state.bandwidth_mbps <= 0.0:
            # Suspended until link reconnects at a future slot boundary
            lq.active_event_seq = -1
            return
        tx_s = lq.active.remaining_bits / (link_state.bandwidth_mbps * 1_000_000.0)
        seq = self._push(self.now_s + tx_s, "link_tx_done", (lq.edge, lq.active.transfer_id))
        lq.active_event_seq = seq

    def _enqueue_transfer(
        self,
        *,
        kind: str,
        source: str,
        target: str,
        payload_bytes: int,
        request_id: str | None = None,
        stage_index: int | None = None,
        target_instance_id: int | None = None,
    ) -> bool:
        edges = self.current_snapshot.path_edges(source, target)
        if not edges:
            return False
        bits = float(payload_bytes * 8)
        task = LinkTransferTask(
            transfer_id=self._next_transfer_id,
            kind=kind,
            remaining_bits=bits,
            total_bits=bits,
            route_edges=edges,
            hop_index=0,
            started_at_s=self.now_s,
            request_id=request_id,
            stage_index=stage_index,
            target_instance_id=target_instance_id,
            enqueued_at_s=self.now_s,
        )
        self._next_transfer_id += 1
        first_edge = edges[0]
        lq = self.links[first_edge]
        lq.waiting.append(task)
        if request_id is not None:
            self._log_req(
                request_id,
                "transfer_sent",
                from_node=source,
                to_node=target,
                edge=first_edge,
                stage_index=stage_index,
                payload_bytes=payload_bytes,
            )
        if lq.active is None:
            self._schedule_link_tx(lq)
        return True

    def _choose_static_path(self, source: str, class_key: str) -> tuple[str, str, str, str] | None:
        if self.static_flow_table is None:
            return None
        entries = self.static_flow_table.get((source, class_key))
        if not entries:
            return None
        probs = np.asarray([w for _, w in entries], dtype=float)
        probs /= max(float(probs.sum()), 1e-12)
        idx = int(self.rng.choice(len(entries), p=probs))
        return entries[idx][0]

    def _dispatch_request_stage(self, req: RequestRuntime) -> None:
        if req.status != "active":
            return
        if req.stage_index >= 4:
            # Return final mask to source_node
            if req.current_node == req.arrival.source_node:
                self._complete_request(req)
                return
            ok = self._enqueue_transfer(
                kind="biz",
                source=req.current_node,
                target=req.arrival.source_node,
                payload_bytes=STAGE_PAYLOAD_BYTES[4],
                request_id=req.arrival.request_id,
                stage_index=4,
            )
            if not ok:
                req.retry_count += 1
                self._push(self.now_s + self.config.retry_delay_s, "retry_dispatch", req.arrival.request_id)
            return

        service = req.chain[req.stage_index]
        target_node: str | None = None
        if req.planned_path is not None:
            cand = req.planned_path[req.stage_index]
            has_ready = any(
                self.instances[iid].state == "ready" for iid in self.pool_instances[(cand, service)]
            )
            reachable = self.current_snapshot.reachability.get((req.current_node, cand), False)
            if has_ready and reachable:
                target_node = cand
        if target_node is None:
            view = self.state_view()
            target_node = default_fast_dispatch(
                req, req.stage_index, view, effective_service_ms_fn=self.effective_service_ms
            )

        if target_node is None:
            # Retain intermediate data and retry when topology/instance becomes available
            req.retry_count += 1
            self._push(self.now_s + self.config.retry_delay_s, "retry_dispatch", req.arrival.request_id)
            return

        # Admission check on pool queue limit (only at stage 0 so in-flight work is never dropped!)
        pool_key = (target_node, service)
        if req.stage_index == 0 and len(self.pool_waiting[pool_key]) >= self.config.max_queue_per_pool:
            req.status = "rejected"
            req.rejected_reason = f"queue_full:{target_node}:{service}"
            self._log_req(req.arrival.request_id, "rejected", reason=req.rejected_reason)
            return

        if target_node == req.current_node:
            self._enter_compute_pool(req, target_node)
        else:
            ok = self._enqueue_transfer(
                kind="biz",
                source=req.current_node,
                target=target_node,
                payload_bytes=STAGE_PAYLOAD_BYTES[req.stage_index],
                request_id=req.arrival.request_id,
                stage_index=req.stage_index,
            )
            if not ok:
                req.retry_count += 1
                self._push(self.now_s + self.config.retry_delay_s, "retry_dispatch", req.arrival.request_id)

    def _enter_compute_pool(self, req: RequestRuntime, node: str) -> None:
        service = req.chain[req.stage_index]
        req.current_node = node
        req.stage_enqueued_at_s = self.now_s
        pool_key = (node, service)
        self._log_req(
            req.arrival.request_id,
            "pool_enqueued",
            node=node,
            service=service,
            stage_index=req.stage_index,
        )
        # Find an idle READY instance
        idle_inst: ServiceInstance | None = None
        for iid in self.pool_instances[pool_key]:
            inst = self.instances[iid]
            if inst.state == "ready" and inst.in_flight_request_id is None:
                idle_inst = inst
                break
        if idle_inst is not None:
            self._start_instance_work(idle_inst, req)
        else:
            self.pool_waiting[pool_key].append((req.arrival.request_id, req.stage_index))

    def _start_instance_work(self, inst: ServiceInstance, req: RequestRuntime) -> None:
        wait_s = max(0.0, self.now_s - req.stage_enqueued_at_s)
        req.total_queue_s += wait_s
        exec_s = self._sample_service_s(inst.node_id, inst.service, req)
        inst.in_flight_request_id = req.arrival.request_id
        inst.current_exec_s = exec_s
        inst.busy_until_s = self.now_s + exec_s
        req.stage_nodes.append(inst.node_id)
        self.pool_busy_time_slot[(inst.node_id, inst.service)] += exec_s
        self._log_req(
            req.arrival.request_id,
            "stage_started",
            node=inst.node_id,
            service=inst.service,
            instance_id=inst.instance_id,
            wait_s=wait_s,
            exec_s=exec_s,
        )
        self._push(inst.busy_until_s, "compute_done", (inst.instance_id, req.arrival.request_id))

    def _complete_request(self, req: RequestRuntime) -> None:
        req.status = "completed"
        req.completed_at_s = self.now_s
        req.stage_index = 5
        self._log_req(
            req.arrival.request_id,
            "request_completed",
            node=req.arrival.source_node,
            end_to_end_ms=(self.now_s - req.arrival.arrival_time_s) * 1000.0,
        )

    def _handle_compute_done(self, instance_id: int, request_id: str) -> None:
        inst = self.instances[instance_id]
        req = self.requests[request_id]
        req.total_compute_s += inst.current_exec_s
        inst.current_exec_s = 0.0
        inst.in_flight_request_id = None
        self._log_req(
            request_id,
            "stage_finished",
            node=inst.node_id,
            service=inst.service,
            instance_id=instance_id,
            stage_index=req.stage_index,
        )
        req.stage_index += 1
        self._dispatch_request_stage(req)

        # Next job for this instance
        pool_key = (inst.node_id, inst.service)
        if inst.state == "drain":
            if inst.bound_queue:
                next_req_id, _ = inst.bound_queue.popleft()
                self._start_instance_work(inst, self.requests[next_req_id])
            else:
                self._finalize_remove_instance(inst)
        elif inst.state == "ready":
            if inst.bound_queue:
                next_req_id, _ = inst.bound_queue.popleft()
                self._start_instance_work(inst, self.requests[next_req_id])
            elif self.pool_waiting[pool_key]:
                next_req_id, _ = self.pool_waiting[pool_key].popleft()
                self._start_instance_work(inst, self.requests[next_req_id])

    def _finalize_remove_instance(self, inst: ServiceInstance) -> None:
        inst.state = "removed"
        pool_key = (inst.node_id, inst.service)
        if inst.instance_id in self.pool_instances[pool_key]:
            self.pool_instances[pool_key].remove(inst.instance_id)
        self.last_change_by_pool[pool_key] = self.now_s
        self._log_inst(inst.instance_id, inst.node_id, inst.service, "removed")

    def _start_drain_instance(self, inst: ServiceInstance) -> None:
        if inst.state != "ready":
            return
        inst.state = "drain"
        inst.last_change_s = self.now_s
        self.last_change_by_pool[(inst.node_id, inst.service)] = self.now_s
        self._log_inst(inst.instance_id, inst.node_id, inst.service, "drain_started")
        if inst.in_flight_request_id is None and not inst.bound_queue:
            self._finalize_remove_instance(inst)

    def _apply_reconfig_action(self, action: ReconfigAction) -> bool:
        if action.kind == "hold":
            return True
        if action.kind == "add":
            target = action.target_node
            svc = action.service
            if target is None or svc not in SERVICES:
                self.failed_action_count += 1
                return False
            ok, reason = self.can_add_instance(target, svc)
            if not ok:
                self.failed_action_count += 1
                self._log_inst(-1, target, svc, "add_rejected", reason=reason)
                return False
            inst = ServiceInstance(
                instance_id=self._next_instance_id,
                node_id=target,
                service=svc,
                state="warm",
                created_at_s=self.now_s,
                last_change_s=self.now_s,
            )
            self._next_instance_id += 1
            self.instances[inst.instance_id] = inst
            self.pool_instances[(target, svc)].append(inst.instance_id)
            self.last_change_by_pool[(target, svc)] = self.now_s
            self.reconfig_count += 1
            self._schedule_warm_to_ready(inst, cached=action.cached, source_hint=action.source_node)
            return True

        if action.kind == "remove":
            src = action.source_node
            svc = action.service
            if src is None or svc not in SERVICES:
                self.failed_action_count += 1
                return False
            # Keep at least 1 global ready instance of every service unless emergency
            global_ready = sum(
                1
                for n in self.nodes
                for iid in self.pool_instances[(n, svc)]
                if self.instances[iid].state == "ready"
            )
            if global_ready <= 1 and not action.emergency:
                self.failed_action_count += 1
                return False
            eligible = [
                self.instances[iid]
                for iid in self.pool_instances[(src, svc)]
                if self.instances[iid].state == "ready"
                and (action.emergency or self.now_s - self.instances[iid].last_change_s >= self.config.min_dwell_time_s)
            ]
            if not eligible:
                self.failed_action_count += 1
                return False
            # Prefer idle instance first to minimize drain time
            chosen = min(eligible, key=lambda x: (x.in_flight_request_id is not None, len(x.bound_queue)))
            self.reconfig_count += 1
            self._start_drain_instance(chosen)
            return True

        if action.kind == "migrate":
            src = action.source_node
            dst = action.target_node
            svc = action.service
            if src is None or dst is None or src == dst or svc not in SERVICES:
                self.failed_action_count += 1
                return False
            eligible_src = [
                self.instances[iid]
                for iid in self.pool_instances[(src, svc)]
                if self.instances[iid].state == "ready"
                and (action.emergency or self.now_s - self.instances[iid].last_change_s >= self.config.min_dwell_time_s)
            ]
            if not eligible_src:
                self.failed_action_count += 1
                return False
            ok, reason = self.can_add_instance(dst, svc)
            if not ok:
                self.failed_action_count += 1
                self._log_inst(-1, dst, svc, "migrate_rejected", reason=reason)
                return False
            src_inst = min(
                eligible_src, key=lambda x: (x.in_flight_request_id is not None, len(x.bound_queue))
            )
            # Create-before-break: start WARM target; drain src_inst only after target reaches READY!
            dst_inst = ServiceInstance(
                instance_id=self._next_instance_id,
                node_id=dst,
                service=svc,
                state="warm",
                created_at_s=self.now_s,
                last_change_s=self.now_s,
                migrate_source_instance_id=src_inst.instance_id,
            )
            self._next_instance_id += 1
            self.instances[dst_inst.instance_id] = dst_inst
            self.pool_instances[(dst, svc)].append(dst_inst.instance_id)
            self.last_change_by_pool[(dst, svc)] = self.now_s
            self.reconfig_count += 1
            self._schedule_warm_to_ready(dst_inst, cached=action.cached, source_hint=src)
            return True

        self.failed_action_count += 1
        return False

    def _schedule_warm_to_ready(
        self, inst: ServiceInstance, *, cached: bool, source_hint: str | None
    ) -> None:
        hw = self.hardware[inst.node_id]
        load_warmup_s = hw.warm_ready_s if cached else hw.cold_ready_s
        self._log_inst(
            inst.instance_id,
            inst.node_id,
            inst.service,
            "warm_started",
            cached=cached,
            load_warmup_s=load_warmup_s,
        )
        # If uncached detection weights must be fetched over ISL, transfer first and load after arrival
        if not cached and inst.service in GPU_SERVICES:
            donor = source_hint
            if donor is None or donor == inst.node_id or not self.current_snapshot.reachability.get((donor, inst.node_id), False):
                # Find any reachable node currently hosting a detection service
                donor = None
                for n in self.nodes:
                    if n == inst.node_id:
                        continue
                    if self.current_snapshot.reachability.get((n, inst.node_id), False):
                        donor = n
                        break
            if donor is not None:
                ok = self._enqueue_transfer(
                    kind="cfg",
                    source=donor,
                    target=inst.node_id,
                    payload_bytes=WEIGHTS_MIGRATION_BYTES,
                    target_instance_id=inst.instance_id,
                )
                if ok:
                    return
        self._push(self.now_s + load_warmup_s, "instance_ready", inst.instance_id)

    def _handle_instance_ready(self, instance_id: int) -> None:
        inst = self.instances[instance_id]
        if inst.state != "warm":
            return
        inst.state = "ready"
        inst.ready_at_s = self.now_s
        inst.last_change_s = self.now_s
        pool_key = (inst.node_id, inst.service)
        self.last_change_by_pool[pool_key] = self.now_s
        self._log_inst(inst.instance_id, inst.node_id, inst.service, "ready")

        # Complete create-before-break migration by transitioning source instance to DRAIN
        if inst.migrate_source_instance_id is not None:
            src_inst = self.instances.get(inst.migrate_source_instance_id)
            if src_inst is not None and src_inst.state == "ready":
                self._start_drain_instance(src_inst)

        # Immediately serve waiting requests in pool
        if self.pool_waiting[pool_key] and inst.in_flight_request_id is None:
            next_req_id, _ = self.pool_waiting[pool_key].popleft()
            self._start_instance_work(inst, self.requests[next_req_id])

    def _handle_link_tx_done(self, edge: tuple[str, str], transfer_id: int, seq: int) -> None:
        lq = self.links[edge]
        if lq.active is None or lq.active.transfer_id != transfer_id or lq.active_event_seq != seq:
            return
        task = lq.active
        self._advance_link_clock(lq, self.current_snapshot)
        task.remaining_bits = 0.0
        lq.active = None
        lq.active_event_seq = -1

        bytes_done = int(round(task.total_bits / 8.0))
        if task.kind == "biz":
            lq.bytes_transferred_biz += bytes_done
            self.business_transfer_bytes += bytes_done
        else:
            lq.bytes_transferred_cfg += bytes_done
            self.migration_bytes += bytes_done

        prop_s = self.current_snapshot.links[edge].propagation_ms / 1000.0
        self._push(self.now_s + prop_s, "link_hop_arrived", task)
        self._schedule_link_tx(lq)

    def _handle_link_hop_arrived(self, task: LinkTransferTask) -> None:
        arrived_node = task.route_edges[task.hop_index][1]
        if task.hop_index + 1 < len(task.route_edges):
            # Forward to next hop (if next edge is down, check for dynamic reroute)
            next_edge = task.route_edges[task.hop_index + 1]
            final_dst = task.route_edges[-1][1]
            if not self.current_snapshot.links[next_edge].available:
                alt_edges = self.current_snapshot.path_edges(arrived_node, final_dst)
                if alt_edges:
                    task.route_edges = alt_edges
                    task.hop_index = 0
                    next_edge = alt_edges[0]
                else:
                    task.hop_index += 1
            else:
                task.hop_index += 1
            task.remaining_bits = task.total_bits
            lq = self.links[next_edge]
            lq.waiting.append(task)
            if lq.active is None:
                self._schedule_link_tx(lq)
            return

        # Reached destination node!
        if task.kind == "cfg":
            assert task.target_instance_id is not None
            inst = self.instances[task.target_instance_id]
            hw = self.hardware[inst.node_id]
            self._push(self.now_s + hw.cold_ready_s, "instance_ready", inst.instance_id)
            return

        assert task.request_id is not None
        req = self.requests[task.request_id]
        req.total_network_s += max(0.0, self.now_s - task.started_at_s)
        req.current_node = arrived_node
        self._log_req(
            task.request_id,
            "transfer_received",
            node=arrived_node,
            stage_index=task.stage_index,
            duration_s=self.now_s - task.started_at_s,
        )
        if task.stage_index == 4:
            self._complete_request(req)
        else:
            self._enter_compute_pool(req, arrived_node)

    def _handle_slot_boundary(self, new_slot: int) -> None:
        prev_snapshot = self.current_snapshot
        # 1. Advance all active link clocks under prev_snapshot before switching
        for lq in self.links.values():
            self._advance_link_clock(lq, prev_snapshot)

        # 2. Energy & power integration over the completed slot (Thesis Eqs. 2.21-2.23)
        dt = self.slot_duration_s
        for node in self.nodes:
            hw = self.hardware[node]
            usage = self.node_resource_usage(node)
            # Average incremental compute power based on pool busy fraction + idle instance power
            avg_biz_power_w = usage["idle_power_w"] - hw.base_power_w
            for svc in SERVICES:
                busy_s = self.pool_busy_time_slot[(node, svc)]
                self.pool_busy_time_slot[(node, svc)] = 0.0
                busy_frac = min(
                    float(max(1, len(self.pool_instances[(node, svc)]))),
                    busy_s / max(dt, 1e-9),
                )
                delta_p = max(0.0, hw.instance_busy_power_w[svc] - hw.instance_idle_power_w[svc])
                avg_biz_power_w += busy_frac * delta_p

            # Outgoing link TX incremental power
            for dst in self.nodes:
                if dst == node:
                    continue
                lq = self.links[(node, dst)]
                tx_frac = min(1.0, lq.slot_busy_time_s / max(dt, 1e-9))
                lq.slot_busy_time_s = 0.0
                bw = prev_snapshot.links[(node, dst)].bandwidth_mbps
                avg_biz_power_w += tx_frac * (bw / 100.0) * self.config.link_tx_power_w_per_100mbps

            avg_total_p = hw.base_power_w + avg_biz_power_w
            if avg_total_p > hw.max_power_w + 1e-6 or usage["peak_power_w"] > hw.max_power_w + 1e-6:
                self.power_violations += 1
            if (
                usage["cpu"] > hw.cpu_cores + 1e-6
                or usage["gpu"] > hw.gpu_quota + 1e-6
                or usage["memory_gib"] > hw.memory_gib + 1e-6
                or usage["vram_gib"] > hw.vram_gib + 1e-6
                or usage["storage_gib"] > hw.storage_gib + 1e-6
            ):
                self.resource_violations += 1

            p_in = prev_snapshot.solar_power_w.get(node, 0.0)
            # Eq. (2.22): truncate only upper charge overflow; NEVER clamp lower floor to hide infeasibility
            next_e = min(hw.battery_capacity_j, self.battery_j[node] + dt * (p_in - avg_total_p))
            self.battery_j[node] = next_e
            soc = next_e / max(hw.battery_capacity_j, 1e-9)
            self.min_soc_fraction = min(self.min_soc_fraction, soc)
            if next_e < hw.battery_min_j - 1e-6:
                self.energy_violations += 1

        active_backlog = sum(1 for r in self.requests.values() if r.status == "active")
        self.backlog_trace.append({"time_s": self.now_s, "backlog": float(active_backlog)})
        self.battery_trace.append(
            {
                "time_s": self.now_s,
                **{node: self.battery_j[node] / self.hardware[node].battery_capacity_j for node in self.nodes},
            }
        )

        # 3. Switch to new slot & reschedule all links under updated bandwidth/outage state
        self.current_slot = new_slot
        if new_slot < len(self.snapshots):
            for lq in self.links.values():
                if lq.active is not None or lq.waiting:
                    self._schedule_link_tx(lq)

    def run(self, arrivals: list[RequestArrival]) -> DESResult:
        # Schedule all external request arrivals
        for arrival in arrivals:
            if self.t_start_s <= arrival.arrival_time_s < self.t_end_s:
                self._push(arrival.arrival_time_s, "arrival", arrival)

        # Schedule slot boundaries
        for slot_idx in range(1, len(self.snapshots) + 1):
            t_boundary = self.t_start_s + slot_idx * self.slot_duration_s
            self._push(t_boundary, "slot_boundary", slot_idx)

        # Schedule slow-layer control ticks
        if self.slow_controller is not None and self.config.control_period_s > 0.0:
            t_ctrl = self.t_start_s + self.config.control_period_s
            while t_ctrl < self.t_end_s - 1e-9:
                self._push(t_ctrl, "control_tick", None)
                t_ctrl += self.config.control_period_s

        # Main event loop
        while self._queue:
            event_time, seq, kind, payload = heapq.heappop(self._queue)
            if event_time > self.t_end_s + 1e-9:
                break
            self.now_s = event_time
            if kind == "arrival":
                arr: RequestArrival = payload
                slot_idx = min(
                    len(self.snapshots) - 1,
                    max(0, int((arr.arrival_time_s - self.t_start_s) // self.slot_duration_s)),
                )
                key = (slot_idx, arr.source_node, arr.class_key)
                self.recent_arrivals[key] = self.recent_arrivals.get(key, 0) + 1
                planned = self._choose_static_path(arr.source_node, arr.class_key)
                req = RequestRuntime(
                    arrival=arr,
                    chain=CHAIN_BY_CLASS[arr.class_key],
                    stage_index=0,
                    current_node=arr.source_node,
                    planned_path=planned,
                )
                self.requests[arr.request_id] = req
                self._log_req(
                    arr.request_id,
                    "request_created",
                    source_node=arr.source_node,
                    class_key=arr.class_key,
                )
                self._dispatch_request_stage(req)
            elif kind == "compute_done":
                inst_id, req_id = payload
                self._handle_compute_done(inst_id, req_id)
            elif kind == "link_tx_done":
                edge, transfer_id = payload
                self._handle_link_tx_done(edge, transfer_id, seq)
            elif kind == "link_hop_arrived":
                self._handle_link_hop_arrived(payload)
            elif kind == "instance_ready":
                self._handle_instance_ready(payload)
            elif kind == "retry_dispatch":
                req = self.requests[payload]
                if req.status == "active":
                    self._dispatch_request_stage(req)
            elif kind == "slot_boundary":
                self._handle_slot_boundary(payload)
            elif kind == "control_tick":
                assert self.slow_controller is not None
                actions = self.slow_controller(self.state_view())
                applied = 0
                for action in actions:
                    if applied >= self.config.max_actions_per_period:
                        break
                    if action.kind != "hold":
                        if self._apply_reconfig_action(action):
                            applied += 1

        # Compute exact metrics over [t_obs_start, t_end_s]
        t_obs_start = self.t_start_s + self.config.warmup_window_s
        obs_duration = max(1e-9, self.t_end_s - t_obs_start)
        eval_reqs = [
            r for r in self.requests.values() if r.arrival.arrival_time_s >= t_obs_start - 1e-12
        ]
        completed = [r for r in eval_reqs if r.status == "completed" and r.completed_at_s is not None]
        rejected = [r for r in eval_reqs if r.status == "rejected"]
        terminal_active = [r for r in eval_reqs if r.status == "active"]

        latencies_ms = [
            (r.completed_at_s - r.arrival.arrival_time_s) * 1000.0
            for r in completed
            if r.completed_at_s is not None
        ]
        queue_ms = [r.total_queue_s * 1000.0 for r in completed]
        network_ms = [r.total_network_s * 1000.0 for r in completed]
        compute_ms = [r.total_compute_s * 1000.0 for r in completed]

        # Thesis Eq. (2.34) exact path-integral cumulative stay time (request * s)
        cumulative_stay = 0.0
        for r in self.requests.values():
            if r.status == "rejected":
                continue
            t_arr = r.arrival.arrival_time_s
            t_fin = r.completed_at_s if r.completed_at_s is not None else float("inf")
            stay = max(0.0, min(t_fin, self.t_end_s) - max(t_arr, t_obs_start))
            cumulative_stay += stay

        per_req = [
            {
                "request_id": r.arrival.request_id,
                "source_node": r.arrival.source_node,
                "class_key": r.arrival.class_key,
                "arrival_time_s": r.arrival.arrival_time_s,
                "completed_at_s": r.completed_at_s,
                "status": r.status,
                "end_to_end_ms": (
                    (r.completed_at_s - r.arrival.arrival_time_s) * 1000.0
                    if r.completed_at_s is not None
                    else float("nan")
                ),
                "queue_ms": r.total_queue_s * 1000.0,
                "network_ms": r.total_network_s * 1000.0,
                "stage_nodes": tuple(r.stage_nodes),
            }
            for r in eval_reqs
        ]

        return DESResult(
            total_generated=len(eval_reqs),
            completed_count=len(completed),
            rejected_count=len(rejected),
            terminal_backlog=len(terminal_active),
            completion_rate=len(completed) / max(1, len(eval_reqs)),
            throughput_rps=len(completed) / obs_duration,
            end_to_end_mean_ms=float(np.mean(latencies_ms)) if latencies_ms else float("inf"),
            end_to_end_p50_ms=float(np.percentile(latencies_ms, 50)) if latencies_ms else float("inf"),
            end_to_end_p95_ms=float(np.percentile(latencies_ms, 95)) if latencies_ms else float("inf"),
            end_to_end_p99_ms=float(np.percentile(latencies_ms, 99)) if latencies_ms else float("inf"),
            queue_mean_ms=float(np.mean(queue_ms)) if queue_ms else float("inf"),
            compute_mean_ms=float(np.mean(compute_ms)) if compute_ms else float("inf"),
            network_mean_ms=float(np.mean(network_ms)) if network_ms else float("inf"),
            cumulative_stay_request_s=float(cumulative_stay),
            reconfiguration_count=self.reconfig_count,
            failed_action_count=self.failed_action_count,
            migration_bytes=self.migration_bytes,
            business_transfer_bytes=self.business_transfer_bytes,
            constraint_violations=self.energy_violations + self.power_violations + self.resource_violations,
            energy_violations=self.energy_violations,
            power_violations=self.power_violations,
            resource_violations=self.resource_violations,
            min_battery_soc_fraction=float(self.min_soc_fraction),
            per_request_metrics=per_req,
            backlog_trace=self.backlog_trace,
            battery_trace=self.battery_trace,
            request_events=self.request_events,
            instance_events=self.instance_events,
        )
