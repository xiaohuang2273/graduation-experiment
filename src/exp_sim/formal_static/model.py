from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from itertools import pairwise, product
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..ablation.models import NODES, REQUEST_CLASSES, SERVICES, service_chain
from ..des import STAGE_PAYLOAD_BYTES
from ..orbit import NetworkSnapshot

NODE_INDEX = {node: index for index, node in enumerate(NODES)}
SERVICE_INDEX = {service: index for index, service in enumerate(SERVICES)}
GPU_SERVICES = frozenset("DEFG")

# Exact P0/P3 measured payload sizes converted to MiB:
# source->A (6.50), A->BC (6.50), BC->DEFG (13.00), DEFG->H (13.25), H->source (0.25)
STAGE_DATA_MIB: tuple[float, float, float, float, float] = tuple(
    b / (1024.0 * 1024.0) for b in STAGE_PAYLOAD_BYTES
)


@dataclass(frozen=True, slots=True)
class NodeLimit:
    cpu: float
    gpu: float
    memory_gib: float
    power_budget_w: float
    base_power_w: float
    vram_gib: float = 48.0
    storage_gib: float = 128.0


@dataclass(frozen=True, slots=True)
class FormalStaticConfig:
    probability_affinity: bool = True
    adaptive_replicas: bool = True
    alns: bool = True
    marginal_flow: bool = True
    adaptive_operator_weights: bool = True


FORMAL_VARIANTS = {
    "PA-MIP": FormalStaticConfig(),
    "PA-MIP w/o PA": FormalStaticConfig(probability_affinity=False),
    "PA-MIP w/o AR": FormalStaticConfig(adaptive_replicas=False),
    "PA-MIP w/o ALNS": FormalStaticConfig(alns=False),
    "PA-MIP w/o Marginal": FormalStaticConfig(marginal_flow=False),
    "PA-MIP w/o AdaptiveWeights": FormalStaticConfig(adaptive_operator_weights=False),
}


@dataclass(frozen=True, slots=True)
class FormalScenario:
    scenario_id: str
    factor_name: str
    factor_value: float
    source_rates: tuple[float, ...]
    class_probabilities: tuple[tuple[float, ...], ...]
    capacity_multiplier: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    bandwidth_mbps: float = 150.0
    propagation_ms: float = 15.0
    resource_multiplier: float = 1.0
    network_snapshot: NetworkSnapshot | None = None
    compatibility_mask: tuple[tuple[int, ...], ...] | None = None
    nodes: tuple[str, ...] = NODES

    def node_names(self) -> tuple[str, ...]:
        if self.network_snapshot is not None:
            return self.network_snapshot.nodes
        return self.nodes

    def demand(self) -> dict[tuple[str, str], float]:
        names = self.node_names()
        result: dict[tuple[str, str], float] = {}
        for source_index, source in enumerate(names):
            probabilities = self.class_probabilities[source_index]
            if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6):
                raise ValueError(f"class probabilities for {source} do not sum to one")
            for class_index, request_class in enumerate(REQUEST_CLASSES):
                result[(source, request_class.key)] = (
                    self.source_rates[source_index] * probabilities[class_index]
                )
        return result

    @property
    def total_rate(self) -> float:
        return float(sum(self.source_rates))

    def is_compatible(self, node_index: int, service_index: int) -> bool:
        if self.compatibility_mask is None:
            return True
        return bool(self.compatibility_mask[node_index][service_index])

    def physical_edges(self, source: str, target: str) -> tuple[tuple[str, str], ...] | None:
        """Return directed physical hops (u, v); empty tuple if local; None if unreachable."""
        if source == target:
            return ()
        if self.network_snapshot is None:
            return ((source, target),)
        if not self.network_snapshot.reachability.get((source, target), False):
            return None
        edges = self.network_snapshot.path_edges(source, target)
        return edges if edges else None

    def edge_bandwidth_mbps(self, source: str, target: str) -> float:
        if source == target:
            return float("inf")
        if self.network_snapshot is None:
            return float(self.bandwidth_mbps)
        link = self.network_snapshot.links.get((source, target))
        if link is None or not link.available:
            return 0.0
        return float(link.bandwidth_mbps)

    def edge_propagation_ms(self, source: str, target: str) -> float:
        if source == target:
            return 0.0
        if self.network_snapshot is None:
            return float(self.propagation_ms)
        link = self.network_snapshot.links.get((source, target))
        if link is None or not link.available:
            return float("inf")
        return float(link.propagation_ms)

    def representative_bandwidth_mbps(self) -> float:
        if self.network_snapshot is None:
            return float(self.bandwidth_mbps)
        active = [
            link.bandwidth_mbps
            for link in self.network_snapshot.links.values()
            if link.available and link.bandwidth_mbps > 0.0
        ]
        return float(np.mean(active)) if active else 0.0


@dataclass(frozen=True, slots=True)
class FormalProfile:
    raw_capacity: np.ndarray
    service_ms: np.ndarray
    evidence: tuple[tuple[str, ...], ...]
    safety_utilization: float
    node_limits: tuple[NodeLimit, ...]
    gpu_scaling: tuple[float, ...]
    instance_cpu: np.ndarray
    instance_gpu: np.ndarray
    instance_memory: np.ndarray
    instance_power: np.ndarray
    instance_vram: np.ndarray
    instance_storage: np.ndarray
    nodes: tuple[str, ...] = NODES
    is_gpu_node: tuple[bool, ...] = (False, False, True, True)

    @classmethod
    def load(
        cls,
        capacity_path: Path,
        node_path: Path,
        experiment_config_path: Path,
        *,
        num_nodes: int = 4,
        resource_scaling: str = "fixed_per_node",
    ) -> FormalProfile:
        capacity_data = json.loads(capacity_path.read_text(encoding="utf-8"))
        nodes_data = yaml.safe_load(node_path.read_text(encoding="utf-8"))
        formal_data = yaml.safe_load(experiment_config_path.read_text(encoding="utf-8"))
        safe_fraction = float(capacity_data["safety_utilization"])

        base_raw = np.zeros((len(NODES), len(SERVICES)), dtype=float)
        base_ms = np.zeros_like(base_raw)
        base_ev = [["" for _ in SERVICES] for _ in NODES]
        for row in capacity_data["rows"]:
            ni = NODE_INDEX[row["node"]]
            si = SERVICE_INDEX[row["service"]]
            base_raw[ni, si] = row["safe_capacity_requests_per_s"] / safe_fraction
            base_ms[ni, si] = row["mean_service_ms"]
            base_ev[ni][si] = row["evidence_type"]

        scale_factor = 1.0 if resource_scaling == "fixed_per_node" else (4.0 / max(num_nodes, 4))
        vram_arch = {"S1": 0.0, "S2": 0.0, "S3": 12.0, "S4": 48.0}
        stor_arch = {"S1": 32.0, "S2": 64.0, "S3": 64.0, "S4": 128.0}

        node_names = tuple(f"S{i + 1}" for i in range(num_nodes))
        raw_capacity = np.zeros((num_nodes, len(SERVICES)), dtype=float)
        service_ms = np.zeros_like(raw_capacity)
        evidence_rows: list[list[str]] = []
        limits: list[NodeLimit] = []
        gpu_flags: list[bool] = []

        formal_nodes = formal_data["node_limits"]
        resources = formal_data["instance_resources"]
        shapes = (num_nodes, len(SERVICES))
        cpu = np.zeros(shapes)
        gpu = np.zeros(shapes)
        memory = np.zeros(shapes)
        power = np.zeros(shapes)
        vram = np.zeros(shapes)
        storage = np.zeros(shapes)

        for ni in range(num_nodes):
            arch_idx = ni % len(NODES)
            arch = NODES[arch_idx]
            raw_capacity[ni] = base_raw[arch_idx]
            service_ms[ni] = base_ms[arch_idx]
            evidence_rows.append(
                list(base_ev[arch_idx]) if ni < 4 else ["mapped" for _ in SERVICES]
            )
            configured = formal_nodes[arch]
            pwr = nodes_data["nodes"][arch]["power_scenario_w"]
            has_gpu = float(configured["gpu"]) > 0.0
            gpu_flags.append(has_gpu)
            limits.append(
                NodeLimit(
                    cpu=max(1.0, float(configured["cpu"]) * scale_factor),
                    gpu=float(configured["gpu"]) * scale_factor if has_gpu else 0.0,
                    memory_gib=max(2.0, float(configured["memory_gib"]) * scale_factor),
                    power_budget_w=float(pwr["high"]),
                    base_power_w=float(pwr["low"]),
                    vram_gib=vram_arch[arch] * scale_factor if has_gpu else 0.0,
                    storage_gib=stor_arch[arch] * scale_factor,
                )
            )
            for si, service in enumerate(SERVICES):
                group = (
                    "gpu_detection"
                    if service in GPU_SERVICES and has_gpu
                    else ("cpu_detection" if service in GPU_SERVICES else service)
                )
                values = resources[group]
                cpu[ni, si] = float(values["cpu"])
                gpu[ni, si] = float(values["gpu"])
                memory[ni, si] = float(values["memory_gib"])
                power[ni, si] = float(values["power_w"])
                vram[ni, si] = 1.5 if (service in GPU_SERVICES and has_gpu) else 0.0
                storage[ni, si] = 0.35 if service in GPU_SERVICES else 0.10

        return cls(
            raw_capacity=raw_capacity,
            service_ms=service_ms,
            evidence=tuple(tuple(row) for row in evidence_rows),
            safety_utilization=safe_fraction,
            node_limits=tuple(limits),
            gpu_scaling=tuple(float(value) for value in formal_data["gpu_shared_scaling"]),
            instance_cpu=cpu,
            instance_gpu=gpu,
            instance_memory=memory,
            instance_power=power,
            instance_vram=vram,
            instance_storage=storage,
            nodes=node_names,
            is_gpu_node=tuple(gpu_flags),
        )

    def resources(self, deployment: np.ndarray) -> tuple[np.ndarray, ...]:
        return (
            np.sum(deployment * self.instance_cpu, axis=1),
            np.sum(deployment * self.instance_gpu, axis=1),
            np.sum(deployment * self.instance_memory, axis=1),
            np.asarray([limit.base_power_w for limit in self.node_limits])
            + np.sum(deployment * self.instance_power, axis=1),
            np.sum(deployment * self.instance_vram, axis=1),
            np.sum(deployment * self.instance_storage, axis=1),
        )

    def resource_feasible(
        self,
        deployment: np.ndarray,
        multiplier: float = 1.0,
        scenario: FormalScenario | None = None,
    ) -> bool:
        if np.any(deployment < 0):
            return False
        if scenario is not None and scenario.compatibility_mask is not None:
            mask = np.asarray(scenario.compatibility_mask, dtype=int)
            if np.any((deployment > 0) & (mask == 0)):
                return False
        cpu, gpu, memory, power, vram, storage = self.resources(deployment)
        for ni, limit in enumerate(self.node_limits):
            if cpu[ni] > limit.cpu * multiplier + 1e-9:
                return False
            if gpu[ni] > limit.gpu * multiplier + 1e-9:
                return False
            if memory[ni] > limit.memory_gib * multiplier + 1e-9:
                return False
            if power[ni] > limit.power_budget_w + 1e-9:
                return False
            if vram[ni] > limit.vram_gib * multiplier + 1e-9:
                return False
            if storage[ni] > limit.storage_gib * multiplier + 1e-9:
                return False
        return True

    def effective_capacity(
        self,
        deployment: np.ndarray,
        capacity_multiplier: tuple[float, ...],
    ) -> np.ndarray:
        """Return raw configuration capacity M[v,m] with empirical shared-GPU nonlinearity."""
        result = deployment * self.raw_capacity
        detection_indices = [SERVICE_INDEX[value] for value in GPU_SERVICES]
        for ni in range(len(self.nodes)):
            if not self.is_gpu_node[ni]:
                continue
            count = int(deployment[ni, detection_indices].sum())
            if count <= 0:
                continue
            scaling_index = min(count, len(self.gpu_scaling) - 1)
            total_single = max(self.raw_capacity[ni, detection_indices])
            total_capacity = total_single * self.gpu_scaling[scaling_index]
            for si in detection_indices:
                result[ni, si] = total_capacity * deployment[ni, si] / count
        mult = np.asarray(capacity_multiplier, dtype=float)
        if len(mult) != len(self.nodes):
            mult = np.resize(mult, len(self.nodes))
        result *= mult[:, None]
        return result


@dataclass(slots=True)
class FlowAllocation:
    feasible: bool
    flows: dict[tuple[str, str, tuple[str, ...]], float] = field(default_factory=dict)
    pool_load: np.ndarray = field(
        default_factory=lambda: np.zeros((len(NODES), len(SERVICES)), dtype=float)
    )
    link_load_mib_s: np.ndarray = field(
        default_factory=lambda: np.zeros((len(NODES), len(NODES)), dtype=float)
    )
    mean_latency_ms: float = float("inf")
    p95_latency_ms: float = float("inf")
    compute_latency_ms: float = float("inf")
    network_latency_ms: float = float("inf")
    reason: str = ""


@dataclass(slots=True)
class FormalStaticSolution:
    deployment: np.ndarray
    feasible: bool
    allocation: FlowAllocation | None = None
    instance_count: int = 0
    max_pool_utilization: float = 0.0
    resource_utilization: dict[str, list[float]] = field(default_factory=dict)
    runtime_ms: float = 0.0
    evaluations: int = 0
    first_feasible_ms: float = float("nan")
    reason: str = ""
    objective_trace: list[float] = field(default_factory=list)
    operator_trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def mean_latency_ms(self) -> float:
        return self.allocation.mean_latency_ms if self.allocation else float("inf")

    @property
    def p95_latency_ms(self) -> float:
        return self.allocation.p95_latency_ms if self.allocation else float("inf")

    @property
    def cross_node_mib_per_s(self) -> float:
        return float(self.allocation.link_load_mib_s.sum()) if self.allocation else 0.0

    def copy(self) -> FormalStaticSolution:
        return FormalStaticSolution(
            deployment=self.deployment.copy(),
            feasible=self.feasible,
            allocation=self.allocation,
            instance_count=self.instance_count,
            max_pool_utilization=self.max_pool_utilization,
            resource_utilization={key: list(value) for key, value in self.resource_utilization.items()},
            runtime_ms=self.runtime_ms,
            evaluations=self.evaluations,
            first_feasible_ms=self.first_feasible_ms,
            reason=self.reason,
            objective_trace=list(self.objective_trace),
            operator_trace=list(self.operator_trace),
        )


def class_by_key(key: str):
    return next(value for value in REQUEST_CLASSES if value.key == key)


def candidate_paths(
    deployment: np.ndarray,
    class_key: str,
    scenario: FormalScenario | None = None,
    source: str | None = None,
    *,
    layer_beam: int = 16,
) -> list[tuple[str, ...]]:
    names = scenario.node_names() if scenario is not None else NODES
    node_idx = {n: i for i, n in enumerate(names)}
    chain = service_chain(class_by_key(class_key))
    layers = []
    for service in chain:
        si = SERVICE_INDEX[service]
        layers.append([node for node in names if deployment[node_idx[node], si] > 0])
    if any(not layer for layer in layers):
        return []

    # Small scale (N <= 4): exact full Cartesian enumeration (Thesis §3.4.3)
    total_comb = math.prod(len(layer) for layer in layers)
    if total_comb <= 256 or scenario is None or source is None:
        paths: list[tuple[str, ...]] = []
        for cand in product(*layers):
            path = tuple(cand)
            if scenario is not None and scenario.network_snapshot is not None and source is not None:
                pts = (source, *path, source)
                if any(scenario.physical_edges(u, v) is None for u, v in pairwise(pts)):
                    continue
            paths.append(path)
        return paths

    # Extended constellation scale (N = 8, 12, 16): layered DAG beam pruning (Thesis §3.4.3)
    # Prevents O(N^4) blowup while retaining lowest-base-latency reachable complete paths.
    beam: list[tuple[float, tuple[str, ...]]] = [(0.0, ())]
    for stage_i, layer in enumerate(layers):
        next_beam: list[tuple[float, tuple[str, ...]]] = []
        for cost_so_far, prefix in beam:
            prev_node = source if stage_i == 0 else prefix[-1]
            for cand_node in layer:
                edges = scenario.physical_edges(prev_node, cand_node)
                if edges is None:
                    continue
                hop_ms = 0.0
                for u, v in edges:
                    bw = scenario.edge_bandwidth_mbps(u, v)
                    if bw <= 0.0:
                        hop_ms = float("inf")
                        break
                    hop_ms += STAGE_DATA_MIB[stage_i] * 8_000.0 / bw + scenario.edge_propagation_ms(u, v)
                if not math.isfinite(hop_ms):
                    continue
                extra = hop_ms
                if stage_i == 3:
                    ret_edges = scenario.physical_edges(cand_node, source)
                    if ret_edges is None:
                        continue
                    for u, v in ret_edges:
                        bw = scenario.edge_bandwidth_mbps(u, v)
                        if bw <= 0.0:
                            extra = float("inf")
                            break
                        extra += STAGE_DATA_MIB[4] * 8_000.0 / bw + scenario.edge_propagation_ms(u, v)
                if math.isfinite(extra):
                    next_beam.append((cost_so_far + extra, (*prefix, cand_node)))
        if not next_beam:
            return []
        next_beam.sort(key=lambda item: (item[0], item[1]))
        beam = next_beam[: max(layer_beam, 24)]
    return [path for _, path in beam]


def service_demands(scenario: FormalScenario) -> np.ndarray:
    result = np.zeros(len(SERVICES))
    for (_, class_key), rate in scenario.demand().items():
        for service in service_chain(class_by_key(class_key)):
            result[SERVICE_INDEX[service]] += rate
    return result


def source_service_demands(scenario: FormalScenario) -> np.ndarray:
    """Exact per-source service visit rate Lambda_{s,m} (Thesis Eq. 2.11)."""
    names = scenario.node_names()
    node_idx = {n: i for i, n in enumerate(names)}
    result = np.zeros((len(names), len(SERVICES)))
    for (source, class_key), rate in scenario.demand().items():
        for service in service_chain(class_by_key(class_key)):
            result[node_idx[source], SERVICE_INDEX[service]] += rate
    return result


def source_affinity(scenario: FormalScenario) -> np.ndarray:
    result = source_service_demands(scenario)
    maxima = np.maximum(result.max(axis=0), 1e-12)
    return result / maxima


def dependency_affinity(scenario: FormalScenario) -> np.ndarray:
    """Logical edge data interaction intensity W_{m,n} (Thesis Eq. 2.12)."""
    result = np.zeros((len(SERVICES), len(SERVICES)))
    stage_mib = STAGE_DATA_MIB[1:4]
    for (_, class_key), rate in scenario.demand().items():
        chain = service_chain(class_by_key(class_key))
        for stage_index, (left, right) in enumerate(pairwise(chain)):
            result[SERVICE_INDEX[left], SERVICE_INDEX[right]] += rate * stage_mib[stage_index]
    maximum = float(result.max())
    return result / maximum if maximum > 0 else result


def source_dependency_weights(scenario: FormalScenario) -> np.ndarray:
    """Per-source logical edge data intensity W_{s,m,n} in MiB/s (Thesis Eq. 2.12)."""
    names = scenario.node_names()
    node_idx = {n: i for i, n in enumerate(names)}
    result = np.zeros((len(names), len(SERVICES), len(SERVICES)))
    stage_mib = STAGE_DATA_MIB[1:4]
    for (source, class_key), rate in scenario.demand().items():
        si_node = node_idx[source]
        chain = service_chain(class_by_key(class_key))
        for stage_index, (left, right) in enumerate(pairwise(chain)):
            result[si_node, SERVICE_INDEX[left], SERVICE_INDEX[right]] += (
                rate * stage_mib[stage_index]
            )
    return result
