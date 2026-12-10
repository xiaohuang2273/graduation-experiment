from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from ..domain import IlluminationMode, RequestClass, TerrainClass

NODES = ("S1", "S2", "S3", "S4")
SERVICES = tuple("ABCDEFGH")
REQUEST_CLASSES = tuple(
    RequestClass(light, terrain) for light in IlluminationMode for terrain in TerrainClass
)
SERVICE_INDEX = {service: index for index, service in enumerate(SERVICES)}
NODE_INDEX = {node: index for index, node in enumerate(NODES)}

DATA_MIB = (6.50, 13.00, 13.00, 13.25, 0.25)


@dataclass(frozen=True, slots=True)
class NodeBudget:
    cpu: float
    gpu: float
    memory: float


NODE_BUDGETS = {
    "S1": NodeBudget(4.0, 0.0, 8.0),
    "S2": NodeBudget(8.0, 0.0, 32.0),
    "S3": NodeBudget(6.0, 4.0, 16.0),
    "S4": NodeBudget(12.0, 6.0, 64.0),
}


def instance_resources(node: str, service: str) -> tuple[float, float, float]:
    if service in "DEFG":
        return (0.5, 1.0, 2.0) if node in ("S3", "S4") else (2.0, 0.0, 2.0)
    cpu = {"A": 0.5, "B": 0.8, "C": 1.2, "H": 0.5}[service]
    return cpu, 0.0, 0.75


@dataclass(frozen=True, slots=True)
class StaticScenario:
    scenario_id: str
    factor_name: str
    factor_value: float
    source_rates: tuple[float, float, float, float]
    class_probabilities: tuple[tuple[float, ...], ...]
    capacity_multiplier: tuple[float, float, float, float]
    # Fixed high-rate inter-satellite link keeps this ablation focused on the
    # requested compute/probability mechanisms; network sensitivity is separate.
    bandwidth_mbps: float = 100000.0
    propagation_ms: float = 8.0

    def demand(self) -> dict[tuple[str, str], float]:
        output: dict[tuple[str, str], float] = {}
        for source_index, source in enumerate(NODES):
            for class_index, request_class in enumerate(REQUEST_CLASSES):
                output[(source, request_class.key)] = (
                    self.source_rates[source_index]
                    * self.class_probabilities[source_index][class_index]
                )
        return output


@dataclass(frozen=True, slots=True)
class StaticAblationConfig:
    name: str
    probability_affinity: bool = True
    adaptive_replicas: bool = True
    alns: bool = True


STATIC_VARIANTS = {
    "PA-MIP": StaticAblationConfig("PA-MIP"),
    "PA-MIP w/o PA": StaticAblationConfig("PA-MIP w/o PA", probability_affinity=False),
    "PA-MIP w/o AR": StaticAblationConfig("PA-MIP w/o AR", adaptive_replicas=False),
    "PA-MIP w/o ALNS": StaticAblationConfig("PA-MIP w/o ALNS", alns=False),
}


@dataclass(slots=True)
class StaticSolution:
    deployment: np.ndarray
    feasible: bool
    mean_latency_ms: float = float("inf")
    p95_latency_ms: float = float("inf")
    cross_node_mib_per_s: float = 0.0
    instance_count: int = 0
    max_pool_utilization: float = 0.0
    load_imbalance: float = 0.0
    reason: str = ""
    objective_trace: list[float] = field(default_factory=list)
    evaluations: int = 0
    runtime_ms: float = 0.0

    def copy(self) -> StaticSolution:
        return StaticSolution(
            deployment=self.deployment.copy(),
            feasible=self.feasible,
            mean_latency_ms=self.mean_latency_ms,
            p95_latency_ms=self.p95_latency_ms,
            cross_node_mib_per_s=self.cross_node_mib_per_s,
            instance_count=self.instance_count,
            max_pool_utilization=self.max_pool_utilization,
            load_imbalance=self.load_imbalance,
            reason=self.reason,
            objective_trace=list(self.objective_trace),
            evaluations=self.evaluations,
            runtime_ms=self.runtime_ms,
        )


def service_chain(request_class: RequestClass) -> tuple[str, str, str, str]:
    return tuple(service.value for service in request_class.service_chain)  # type: ignore[return-value]


def default_probabilities() -> tuple[float, ...]:
    return (0.18, 0.12, 0.10, 0.20, 0.08, 0.08, 0.09, 0.15)


def heterogeneous_probabilities(level: float) -> tuple[tuple[float, ...], ...]:
    base = np.asarray(default_probabilities())
    targets = np.asarray(
        [
            [0.38, 0.20, 0.04, 0.08, 0.15, 0.08, 0.02, 0.05],
            [0.05, 0.10, 0.32, 0.13, 0.03, 0.07, 0.22, 0.08],
            [0.08, 0.27, 0.05, 0.10, 0.09, 0.28, 0.04, 0.09],
            [0.05, 0.06, 0.09, 0.30, 0.04, 0.05, 0.11, 0.30],
        ]
    )
    rows = (1.0 - level) * base[None, :] + level * targets
    rows /= rows.sum(axis=1, keepdims=True)
    return tuple(tuple(float(value) for value in row) for row in rows)


def generate_static_scenarios() -> list[StaticScenario]:
    scenarios = []
    base_probabilities = heterogeneous_probabilities(0.55)
    for load in (40.0, 100.0, 160.0, 220.0):
        scenarios.append(
            StaticScenario(
                f"load_{load:g}",
                "load_rps",
                load,
                tuple([load / 4] * 4),
                base_probabilities,
                (1.0, 1.0, 1.0, 1.0),
            )
        )
    for level in (0.0, 0.3, 0.6, 0.9):
        scenarios.append(
            StaticScenario(
                f"source_heterogeneity_{level:g}",
                "source_probability_difference",
                level,
                (25.0, 25.0, 25.0, 25.0),
                heterogeneous_probabilities(level),
                (1.0, 1.0, 1.0, 1.0),
            )
        )
    for level in (0.0, 0.33, 0.66, 1.0):
        multipliers = tuple(
            float((1.0 - level) + level * target) for target in (0.35, 1.0, 0.55, 1.45)
        )
        scenarios.append(
            StaticScenario(
                f"node_heterogeneity_{level:g}",
                "node_heterogeneity",
                level,
                (25.0, 25.0, 25.0, 25.0),
                base_probabilities,
                multipliers,
            )
        )
    return scenarios


def all_node_paths(deployment: np.ndarray, chain: tuple[str, ...]) -> list[tuple[str, ...]]:
    candidates = []
    for service in chain:
        service_index = SERVICE_INDEX[service]
        candidates.append(
            [node for node in NODES if deployment[NODE_INDEX[node], service_index] > 0]
        )
    if any(not nodes for nodes in candidates):
        return []
    return [tuple(nodes) for nodes in product(*candidates)]


def result_row(solution: StaticSolution, **extra: Any) -> dict[str, Any]:
    return {
        **extra,
        "feasible": solution.feasible,
        "mean_latency_ms": solution.mean_latency_ms,
        "p95_latency_ms": solution.p95_latency_ms,
        "cross_node_mib_per_s": solution.cross_node_mib_per_s,
        "instance_count": solution.instance_count,
        "max_pool_utilization": solution.max_pool_utilization,
        "load_imbalance": solution.load_imbalance,
        "evaluations": solution.evaluations,
        "runtime_ms": solution.runtime_ms,
        "reason": solution.reason,
    }
