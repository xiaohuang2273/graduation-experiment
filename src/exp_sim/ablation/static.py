from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from .models import (
    DATA_MIB,
    NODE_BUDGETS,
    NODE_INDEX,
    NODES,
    REQUEST_CLASSES,
    SERVICE_INDEX,
    SERVICES,
    StaticAblationConfig,
    StaticScenario,
    StaticSolution,
    all_node_paths,
    instance_resources,
    service_chain,
)


@dataclass(frozen=True, slots=True)
class CapacityProfile:
    capacity: np.ndarray
    service_ms: np.ndarray


def load_capacity_profile(path: Path) -> CapacityProfile:
    data = json.loads(path.read_text(encoding="utf-8"))
    capacity = np.zeros((len(NODES), len(SERVICES)), dtype=float)
    service_ms = np.zeros_like(capacity)
    for row in data["rows"]:
        node_index = NODE_INDEX[row["node"]]
        service_index = SERVICE_INDEX[row["service"]]
        capacity[node_index, service_index] = row["safe_capacity_requests_per_s"]
        service_ms[node_index, service_index] = row["mean_service_ms"]
    return CapacityProfile(capacity, service_ms)


def resource_feasible(deployment: np.ndarray) -> bool:
    for node_index, node in enumerate(NODES):
        used = np.zeros(3)
        for service_index, service in enumerate(SERVICES):
            used += deployment[node_index, service_index] * np.asarray(
                instance_resources(node, service)
            )
        budget = NODE_BUDGETS[node]
        if np.any(used > np.asarray((budget.cpu, budget.gpu, budget.memory)) + 1e-9):
            return False
    return True


def _path_base_cost(
    source: str,
    path: tuple[str, ...],
    chain: tuple[str, ...],
    profile: CapacityProfile,
    scenario: StaticScenario,
) -> float:
    cost = 0.0
    points = (source, *path, source)
    for index, (left, right) in enumerate(pairwise(points)):
        if left != right:
            cost += DATA_MIB[index] * 8_000 / scenario.bandwidth_mbps
            cost += scenario.propagation_ms
    for node, service in zip(path, chain, strict=True):
        node_index = NODE_INDEX[node]
        cost += profile.service_ms[node_index, SERVICE_INDEX[service]]
    return cost


def evaluate_deployment(
    deployment: np.ndarray,
    scenario: StaticScenario,
    profile: CapacityProfile,
    *,
    chunks_per_demand: int = 2,
    max_paths: int = 10,
) -> StaticSolution:
    if not resource_feasible(deployment):
        return StaticSolution(deployment.copy(), False, reason="node_resource")
    capacity = deployment * profile.capacity * np.asarray(scenario.capacity_multiplier)[:, None]
    pool_load = np.zeros_like(capacity)
    link_load = np.zeros((len(NODES), len(NODES)), dtype=float)
    assignments: list[tuple[float, str, tuple[str, ...], tuple[str, ...]]] = []
    demand = scenario.demand()
    ordered = sorted(demand.items(), key=lambda item: (-item[1], item[0]))
    for (source, class_key), rate in ordered:
        if rate <= 0:
            continue
        request_class = next(value for value in REQUEST_CLASSES if value.key == class_key)
        chain = service_chain(request_class)
        paths = all_node_paths(deployment, chain)
        paths.sort(key=lambda path: _path_base_cost(source, path, chain, profile, scenario))
        paths = paths[:max_paths]
        if not paths:
            return StaticSolution(deployment.copy(), False, reason=f"missing_path:{class_key}")
        chunk = rate / chunks_per_demand
        for _ in range(chunks_per_demand):
            best: tuple[float, tuple[str, ...]] | None = None
            for path in paths:
                feasible = True
                cost = 0.0
                for node, service in zip(path, chain, strict=True):
                    ni, si = NODE_INDEX[node], SERVICE_INDEX[service]
                    if pool_load[ni, si] + chunk >= capacity[ni, si] - 1e-9:
                        feasible = False
                        break
                    utilization = (pool_load[ni, si] + chunk) / capacity[ni, si]
                    cost += profile.service_ms[ni, si] / max(0.02, 1.0 - utilization)
                if not feasible:
                    continue
                points = (source, *path, source)
                for data_index, (left, right) in enumerate(pairwise(points)):
                    if left == right:
                        continue
                    li, ri = NODE_INDEX[left], NODE_INDEX[right]
                    new_load = link_load[li, ri] + DATA_MIB[data_index] * chunk
                    safe_mib_s = scenario.bandwidth_mbps / 8 * 0.80
                    if new_load >= safe_mib_s - 1e-9:
                        feasible = False
                        break
                    cost += DATA_MIB[data_index] / max(0.01, safe_mib_s - new_load) * 1000
                    cost += scenario.propagation_ms
                if feasible and (best is None or cost < best[0]):
                    best = cost, path
            if best is None:
                return StaticSolution(deployment.copy(), False, reason=f"capacity:{class_key}")
            _, path = best
            for node, service in zip(path, chain, strict=True):
                pool_load[NODE_INDEX[node], SERVICE_INDEX[service]] += chunk
            points = (source, *path, source)
            for data_index, (left, right) in enumerate(pairwise(points)):
                if left != right:
                    link_load[NODE_INDEX[left], NODE_INDEX[right]] += DATA_MIB[data_index] * chunk
            assignments.append((chunk, source, path, chain))

    weighted_latency = 0.0
    latency_samples = []
    total_rate = sum(rate for rate, *_ in assignments)
    for rate, source, path, chain in assignments:
        latency = 0.0
        for node, service in zip(path, chain, strict=True):
            ni, si = NODE_INDEX[node], SERVICE_INDEX[service]
            utilization = pool_load[ni, si] / capacity[ni, si]
            latency += profile.service_ms[ni, si] / max(0.02, 1.0 - utilization)
        points = (source, *path, source)
        for data_index, (left, right) in enumerate(pairwise(points)):
            if left != right:
                load = link_load[NODE_INDEX[left], NODE_INDEX[right]]
                safe_mib_s = scenario.bandwidth_mbps / 8 * 0.80
                latency += DATA_MIB[data_index] / max(0.01, safe_mib_s - load) * 1000
                latency += scenario.propagation_ms
        weighted_latency += rate * latency
        latency_samples.extend([latency] * max(1, round(rate * 10)))
    if total_rate <= 0:
        return StaticSolution(deployment.copy(), True, mean_latency_ms=0.0)
    active_utilization = np.divide(
        pool_load, capacity, out=np.zeros_like(pool_load), where=capacity > 0
    )
    node_load = pool_load.sum(axis=1)
    return StaticSolution(
        deployment=deployment.copy(),
        feasible=True,
        mean_latency_ms=weighted_latency / total_rate,
        p95_latency_ms=float(np.percentile(latency_samples, 95)),
        cross_node_mib_per_s=float(link_load.sum()),
        instance_count=int(deployment.sum()),
        max_pool_utilization=float(active_utilization.max()),
        load_imbalance=float(np.std(node_load) / max(1e-9, np.mean(node_load))),
    )


def _service_demands(scenario: StaticScenario) -> np.ndarray:
    demands = np.zeros(len(SERVICES))
    for (_, class_key), rate in scenario.demand().items():
        request_class = next(value for value in REQUEST_CLASSES if value.key == class_key)
        for service in service_chain(request_class):
            demands[SERVICE_INDEX[service]] += rate
    return demands


def _source_affinity(scenario: StaticScenario) -> np.ndarray:
    scores = np.zeros((len(NODES), len(SERVICES)))
    for (source, class_key), rate in scenario.demand().items():
        request_class = next(value for value in REQUEST_CLASSES if value.key == class_key)
        chain = service_chain(request_class)
        for service in chain:
            scores[NODE_INDEX[source], SERVICE_INDEX[service]] += rate
    maxima = np.maximum(scores.max(axis=0), 1e-9)
    return scores / maxima


def _add_instance_best(
    deployment: np.ndarray,
    service_index: int,
    scenario: StaticScenario,
    profile: CapacityProfile,
    affinity: np.ndarray,
    use_pa: bool,
) -> bool:
    candidates = []
    for node_index, node in enumerate(NODES):
        trial = deployment.copy()
        trial[node_index, service_index] += 1
        if not resource_feasible(trial):
            continue
        capacity = (
            profile.capacity[node_index, service_index] * scenario.capacity_multiplier[node_index]
        )
        score = capacity
        if use_pa:
            score *= 1.0 + 0.55 * affinity[node_index, service_index]
            service = SERVICES[service_index]
            neighbours = {
                "A": "BC",
                "B": "DEFG",
                "C": "DEFG",
                "D": "BCH",
                "E": "BCH",
                "F": "BCH",
                "G": "BCH",
                "H": "DEFG",
            }[service]
            score *= 1.0 + 0.12 * sum(
                deployment[node_index, SERVICE_INDEX[other]] > 0 for other in neighbours
            )
        candidates.append((score, node_index))
    if not candidates:
        return False
    _, chosen = max(candidates, key=lambda item: (item[0], -item[1]))
    deployment[chosen, service_index] += 1
    return True


def construct_solution(
    scenario: StaticScenario,
    profile: CapacityProfile,
    config: StaticAblationConfig,
    fixed_replicas: tuple[int, ...],
) -> StaticSolution:
    deployment = np.zeros((len(NODES), len(SERVICES)), dtype=int)
    demands = _service_demands(scenario)
    affinity = _source_affinity(scenario)
    if config.adaptive_replicas:
        targets = []
        for service_index, demand in enumerate(demands):
            best = max(
                profile.capacity[node_index, service_index]
                * scenario.capacity_multiplier[node_index]
                for node_index in range(len(NODES))
            )
            targets.append(max(1, math.ceil(demand / max(best * 0.82, 1e-9))))
    else:
        targets = list(fixed_replicas)
    service_order = sorted(
        range(len(SERVICES)), key=lambda index: (-demands[index], SERVICES[index])
    )
    for service_index in service_order:
        for _ in range(targets[service_index]):
            if not _add_instance_best(
                deployment,
                service_index,
                scenario,
                profile,
                affinity,
                config.probability_affinity,
            ):
                return StaticSolution(deployment, False, reason="construction_resource")
    solution = evaluate_deployment(deployment, scenario, profile)
    repair_rounds = 0
    while not solution.feasible and config.adaptive_replicas and repair_rounds < 12:
        service_index = max(
            range(len(SERVICES)),
            key=lambda index: (
                demands[index]
                / max(1e-9, np.sum(deployment[:, index] * profile.capacity[:, index]))
            ),
        )
        if not _add_instance_best(
            deployment,
            service_index,
            scenario,
            profile,
            affinity,
            config.probability_affinity,
        ):
            break
        solution = evaluate_deployment(deployment, scenario, profile)
        repair_rounds += 1
    return solution


def _better(left: StaticSolution, right: StaticSolution) -> bool:
    if left.feasible != right.feasible:
        return left.feasible
    if not left.feasible:
        return False
    if left.mean_latency_ms < right.mean_latency_ms - 1e-6:
        return True
    return (
        abs(left.mean_latency_ms - right.mean_latency_ms) <= 1e-6
        and left.instance_count < right.instance_count
    )


def solve_pa_mip(
    scenario: StaticScenario,
    profile: CapacityProfile,
    config: StaticAblationConfig,
    *,
    seed: int,
    iterations: int,
    fixed_replicas: tuple[int, ...],
) -> StaticSolution:
    started = time.perf_counter_ns()
    rng = np.random.default_rng(seed)
    initial = construct_solution(scenario, profile, config, fixed_replicas)
    initial.evaluations = 1
    initial.objective_trace = [initial.mean_latency_ms]
    if not initial.feasible or not config.alns:
        initial.runtime_ms = (time.perf_counter_ns() - started) / 1_000_000
        return initial
    current = initial.copy()
    best = initial.copy()
    evaluation_count = 1
    temperature = max(1.0, 0.05 * initial.mean_latency_ms)
    operators = ["move", "swap"]
    if config.adaptive_replicas:
        operators += ["add", "remove"]
    if config.probability_affinity:
        operators += ["pa_move"]
    weights = {operator: 1.0 for operator in operators}
    scores = {operator: 0.0 for operator in operators}
    calls = {operator: 0 for operator in operators}
    affinity = _source_affinity(scenario)
    for iteration in range(iterations):
        probabilities = np.asarray([weights[operator] for operator in operators], dtype=float)
        probabilities /= probabilities.sum()
        operator = str(rng.choice(operators, p=probabilities))
        calls[operator] += 1
        trial = current.deployment.copy()
        occupied = np.argwhere(trial > 0)
        if operator in ("move", "pa_move") and len(occupied):
            source_node, service_index = occupied[rng.integers(len(occupied))]
            if operator == "pa_move":
                target_node = int(np.argmax(affinity[:, service_index]))
            else:
                target_node = int(rng.integers(len(NODES)))
            if target_node != source_node:
                trial[source_node, service_index] -= 1
                trial[target_node, service_index] += 1
        elif operator == "swap" and len(occupied) >= 2:
            first, second = rng.choice(len(occupied), size=2, replace=False)
            node_a, service_a = occupied[first]
            node_b, service_b = occupied[second]
            if node_a != node_b and service_a != service_b:
                trial[node_a, service_a] -= 1
                trial[node_b, service_b] -= 1
                trial[node_a, service_b] += 1
                trial[node_b, service_a] += 1
        elif operator == "add":
            service_index = int(rng.integers(len(SERVICES)))
            _add_instance_best(
                trial,
                service_index,
                scenario,
                profile,
                affinity,
                config.probability_affinity,
            )
        elif operator == "remove" and len(occupied):
            node_index, service_index = occupied[rng.integers(len(occupied))]
            if trial[:, service_index].sum() > 1:
                trial[node_index, service_index] -= 1
        candidate = evaluate_deployment(trial, scenario, profile)
        evaluation_count += 1
        improved = _better(candidate, current)
        accepted = improved
        if candidate.feasible and not improved:
            delta = candidate.mean_latency_ms - current.mean_latency_ms
            accepted = rng.random() < math.exp(-max(0.0, delta) / max(temperature, 1e-9))
        if accepted:
            current = candidate
            scores[operator] += 2.0 if improved else 0.5
        if _better(candidate, best):
            best = candidate.copy()
            scores[operator] += 4.0
        if (iteration + 1) % 10 == 0:
            for name in operators:
                if calls[name]:
                    weights[name] = max(0.1, 0.8 * weights[name] + 0.2 * scores[name] / calls[name])
                scores[name] = 0.0
                calls[name] = 0
        temperature = max(0.05, temperature * 0.96)
        best.objective_trace.append(best.mean_latency_ms)
    best.runtime_ms = (time.perf_counter_ns() - started) / 1_000_000
    best.evaluations = evaluation_count
    return best
