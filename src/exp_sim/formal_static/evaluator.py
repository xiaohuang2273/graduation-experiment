from __future__ import annotations

import math
from collections.abc import Iterable
from itertools import pairwise
from typing import Any

import numpy as np

from ..ablation.models import SERVICES, service_chain
from ..des import (
    DESConfig,
    DiscreteEventSimulator,
    NodeHardwareSpec,
    generate_request_trace,
)
from ..orbit import make_static_snapshot
from .model import (
    SERVICE_INDEX,
    STAGE_DATA_MIB,
    FlowAllocation,
    FormalProfile,
    FormalScenario,
    FormalStaticSolution,
    candidate_paths,
    class_by_key,
)


def erlang_c_pool_seconds(arrival_rate: float, raw_capacity: float, servers: int) -> float:
    """Erlang-C mean residence time for an equivalent homogeneous pool."""
    if arrival_rate <= 0:
        return 0.0
    if servers <= 0 or raw_capacity <= arrival_rate:
        return float("inf")
    service_rate = raw_capacity / servers
    offered = arrival_rate / service_rate
    rho = arrival_rate / raw_capacity
    terms = [1.0]
    for value in range(1, servers):
        terms.append(terms[-1] * offered / value)
    last = terms[-1] * offered / servers if servers > 1 else offered
    wait_term = last / (1.0 - rho)
    p0 = 1.0 / (sum(terms) + wait_term)
    p_wait = wait_term * p0
    return p_wait / (raw_capacity - arrival_rate) + 1.0 / service_rate


def _node_index_map(scenario: FormalScenario) -> dict[str, int]:
    return {node: idx for idx, node in enumerate(scenario.node_names())}


def _edge_bandwidth_mib_s_matrix(scenario: FormalScenario) -> np.ndarray:
    names = scenario.node_names()
    n = len(names)
    bw = np.zeros((n, n), dtype=float)
    for i, src in enumerate(names):
        for j, dst in enumerate(names):
            if i == j:
                continue
            bw[i, j] = scenario.edge_bandwidth_mbps(src, dst) / 8.0
    return bw


def _edge_prop_s_matrix(scenario: FormalScenario) -> np.ndarray:
    names = scenario.node_names()
    n = len(names)
    prop = np.zeros((n, n), dtype=float)
    for i, src in enumerate(names):
        for j, dst in enumerate(names):
            if i == j:
                continue
            prop[i, j] = scenario.edge_propagation_ms(src, dst) / 1000.0
    return prop


def _path_updates(
    source: str,
    class_key: str,
    path: tuple[str, ...],
    rate: float,
    scenario: FormalScenario,
    node_idx: dict[str, int],
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]], float] | None:
    """Return (pool_updates, physical_edge_updates, propagation_s_per_request) or None if unreachable."""
    chain = service_chain(class_by_key(class_key))
    pools = [
        (node_idx[node], SERVICE_INDEX[service], rate)
        for node, service in zip(path, chain, strict=True)
    ]
    links: list[tuple[int, int, float]] = []
    total_prop_s = 0.0
    points = (source, *path, source)
    for data_index, (left, right) in enumerate(pairwise(points)):
        if left == right:
            continue
        edges = scenario.physical_edges(left, right)
        if edges is None:
            return None
        mib = STAGE_DATA_MIB[data_index]
        for u, v in edges:
            links.append((node_idx[u], node_idx[v], mib * rate))
            total_prop_s += scenario.edge_propagation_ms(u, v) / 1000.0
    return pools, links, total_prop_s


def _state_objective_seconds(
    deployment: np.ndarray,
    raw_capacity: np.ndarray,
    pool_load: np.ndarray,
    link_load: np.ndarray,
    total_prop_rate_s: float,
    bw_mib_s: np.ndarray,
) -> tuple[float, float, float]:
    n_nodes, n_svcs = deployment.shape
    compute = 0.0
    for ni in range(n_nodes):
        for si in range(n_svcs):
            arrival = pool_load[ni, si]
            if arrival <= 0.0:
                continue
            residence = erlang_c_pool_seconds(arrival, raw_capacity[ni, si], int(deployment[ni, si]))
            if not math.isfinite(residence):
                return float("inf"), float("inf"), float("inf")
            compute += arrival * residence

    network = total_prop_rate_s
    for left in range(n_nodes):
        for right in range(n_nodes):
            load = link_load[left, right]
            if load <= 0.0:
                continue
            cap = bw_mib_s[left, right]
            if cap <= 0.0 or load >= cap:
                return float("inf"), float("inf"), float("inf")
            network += load / (cap - load)
    return compute + network, compute, network


def _path_base_latency_ms(
    source: str,
    class_key: str,
    path: tuple[str, ...],
    profile: FormalProfile,
    scenario: FormalScenario,
    node_idx: dict[str, int],
) -> float:
    chain = service_chain(class_by_key(class_key))
    compute = sum(
        profile.service_ms[node_idx[node], SERVICE_INDEX[service]]
        for node, service in zip(path, chain, strict=True)
    )
    network = 0.0
    for data_index, (left, right) in enumerate(pairwise((source, *path, source))):
        if left == right:
            continue
        edges = scenario.physical_edges(left, right)
        if edges is None:
            return float("inf")
        for u, v in edges:
            bw = scenario.edge_bandwidth_mbps(u, v)
            if bw <= 0.0:
                return float("inf")
            network += STAGE_DATA_MIB[data_index] * 8_000.0 / bw
            network += scenario.edge_propagation_ms(u, v)
    return float(compute + network)


def _weighted_percentile(values: Iterable[tuple[float, float]], percentile: float) -> float:
    ordered = sorted(values)
    total = sum(weight for _, weight in ordered)
    if total <= 0:
        return 0.0
    threshold = total * percentile / 100.0
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return ordered[-1][0]


def _final_path_latency_ms(
    source: str,
    class_key: str,
    path: tuple[str, ...],
    deployment: np.ndarray,
    raw_capacity: np.ndarray,
    pool_load: np.ndarray,
    link_load: np.ndarray,
    scenario: FormalScenario,
    node_idx: dict[str, int],
    bw_mib_s: np.ndarray,
) -> float:
    chain = service_chain(class_by_key(class_key))
    latency_s = 0.0
    for node, service in zip(path, chain, strict=True):
        ni, si = node_idx[node], SERVICE_INDEX[service]
        latency_s += erlang_c_pool_seconds(
            pool_load[ni, si], raw_capacity[ni, si], int(deployment[ni, si])
        )
    for data_index, (left, right) in enumerate(pairwise((source, *path, source))):
        if left == right:
            continue
        edges = scenario.physical_edges(left, right)
        if edges is None:
            return float("inf")
        for u, v in edges:
            li, ri = node_idx[u], node_idx[v]
            remaining = bw_mib_s[li, ri] - link_load[li, ri]
            if remaining <= 1e-12:
                return float("inf")
            latency_s += STAGE_DATA_MIB[data_index] / remaining
            latency_s += scenario.edge_propagation_ms(u, v) / 1000.0
    return latency_s * 1000.0


def allocate_flows(
    deployment: np.ndarray,
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    marginal_flow: bool = True,
    chunks_per_demand: int = 4,
    maximum_paths: int = 24,
    link_safety_utilization: float = 0.80,
    tolerance: float = 1e-8,
) -> FlowAllocation:
    if not profile.resource_feasible(deployment, scenario.resource_multiplier, scenario=scenario):
        return FlowAllocation(False, reason="node_resource_or_power")
    names = scenario.node_names()
    node_idx = _node_index_map(scenario)
    n_nodes = len(names)
    raw_capacity = profile.effective_capacity(deployment, scenario.capacity_multiplier)
    safe_capacity = raw_capacity * profile.safety_utilization
    bw_mib_s = _edge_bandwidth_mib_s_matrix(scenario)
    bw_safe = bw_mib_s * link_safety_utilization

    pool_load = np.zeros_like(raw_capacity)
    link_load = np.zeros((n_nodes, n_nodes), dtype=float)
    flows: dict[tuple[str, str, tuple[str, ...]], float] = {}
    demand = scenario.demand()
    prepared: dict[tuple[str, str], list[tuple[str, ...]]] = {}
    path_meta: dict[tuple[str, str, tuple[str, ...]], tuple[list[tuple[int, int, float]], list[tuple[int, int, float]], float, float]] = {}

    for source, class_key in demand:
        if demand[(source, class_key)] <= tolerance:
            prepared[(source, class_key)] = []
            continue
        paths = candidate_paths(deployment, class_key, scenario=scenario, source=source)
        scored_paths = []
        for path in paths:
            base_ms = _path_base_latency_ms(source, class_key, path, profile, scenario, node_idx)
            if math.isfinite(base_ms):
                scored_paths.append((base_ms, path))
        scored_paths.sort(key=lambda item: (item[0], item[1]))
        if not scored_paths:
            return FlowAllocation(False, reason=f"missing_path:{source}:{class_key}")
        selected = scored_paths[:maximum_paths]
        prepared[(source, class_key)] = [path for _, path in selected]
        for base_ms, path in selected:
            upd = _path_updates(source, class_key, path, 1.0, scenario, node_idx)
            if upd is not None:
                path_meta[(source, class_key, path)] = (upd[0], upd[1], upd[2], base_ms)

    # Scarce-path demands are allocated first; ties use larger demand and a stable key.
    ordered = sorted(
        demand.items(),
        key=lambda item: (len(prepared[item[0]]), -item[1], item[0]),
    )
    total_prop_rate_s = 0.0
    for (source, class_key), rate in ordered:
        if rate <= tolerance:
            continue
        chunks = max(1, chunks_per_demand)
        remaining = rate
        for chunk_index in range(chunks):
            chunk = remaining if chunk_index == chunks - 1 else rate / chunks
            remaining -= chunk
            best: tuple[float, tuple[str, ...], list[tuple[int, int, float]], list[tuple[int, int, float]], float] | None = None
            current_obj, _, _ = _state_objective_seconds(
                deployment, raw_capacity, pool_load, link_load, total_prop_rate_s, bw_mib_s
            )
            for path in prepared[(source, class_key)]:
                meta = path_meta.get((source, class_key, path))
                if meta is None:
                    continue
                unit_pools, unit_links, prop_s_per_req, base_ms = meta
                # Aggregate duplicate edges/pools when a multi-hop path or repeated link occurs
                if any(
                    pool_load[ni, si] + amount * chunk > safe_capacity[ni, si] + tolerance
                    for ni, si, amount in unit_pools
                ):
                    continue
                # Sum repeated link contributions cleanly
                edge_add: dict[tuple[int, int], float] = {}
                for li, ri, amount in unit_links:
                    edge_add[(li, ri)] = edge_add.get((li, ri), 0.0) + amount * chunk
                if any(
                    link_load[li, ri] + add_val > bw_safe[li, ri] + tolerance
                    for (li, ri), add_val in edge_add.items()
                ):
                    continue

                if marginal_flow:
                    # Fast delta evaluation (only touched pools and links!)
                    delta_compute = 0.0
                    for ni, si, amount in unit_pools:
                        old_a = pool_load[ni, si]
                        new_a = old_a + amount * chunk
                        old_term = (
                            old_a * erlang_c_pool_seconds(old_a, raw_capacity[ni, si], int(deployment[ni, si]))
                            if old_a > 0.0
                            else 0.0
                        )
                        new_term = new_a * erlang_c_pool_seconds(
                            new_a, raw_capacity[ni, si], int(deployment[ni, si])
                        )
                        if not math.isfinite(new_term):
                            delta_compute = float("inf")
                            break
                        delta_compute += new_term - old_term
                    if not math.isfinite(delta_compute):
                        continue
                    delta_net = prop_s_per_req * chunk
                    for (li, ri), add_val in edge_add.items():
                        cap = bw_mib_s[li, ri]
                        old_l = link_load[li, ri]
                        new_l = old_l + add_val
                        if new_l >= cap:
                            delta_net = float("inf")
                            break
                        old_term = old_l / (cap - old_l) if old_l > 0.0 else 0.0
                        new_term = new_l / (cap - new_l)
                        delta_net += new_term - old_term
                    if not math.isfinite(delta_net):
                        continue
                    score = (delta_compute + delta_net) / chunk
                else:
                    score = base_ms / 1000.0

                candidate = (score, path, unit_pools, list(edge_add.items()), prop_s_per_req)
                if best is None or (candidate[0], candidate[1]) < (best[0], best[1]):
                    best = candidate  # type: ignore[assignment]
            if best is None:
                return FlowAllocation(
                    False,
                    flows=flows,
                    pool_load=pool_load,
                    link_load_mib_s=link_load,
                    reason=f"capacity_or_link:{source}:{class_key}",
                )
            _, path, unit_pools, edge_items, prop_s_per_req = best
            for ni, si, amount in unit_pools:
                pool_load[ni, si] += amount * chunk
            for (li, ri), add_val in edge_items:  # type: ignore[misc]
                link_load[li, ri] += add_val
            total_prop_rate_s += prop_s_per_req * chunk
            key = (source, class_key, path)
            flows[key] = flows.get(key, 0.0) + chunk

    objective, compute, network = _state_objective_seconds(
        deployment, raw_capacity, pool_load, link_load, total_prop_rate_s, bw_mib_s
    )
    if not math.isfinite(objective):
        return FlowAllocation(False, reason="nonfinite_objective")
    allocated = sum(flows.values())
    if not math.isclose(allocated, scenario.total_rate, rel_tol=0.0, abs_tol=tolerance * 10):
        return FlowAllocation(False, reason="flow_conservation")
    path_latencies = [
        (
            _final_path_latency_ms(
                source,
                class_key,
                path,
                deployment,
                raw_capacity,
                pool_load,
                link_load,
                scenario,
                node_idx,
                bw_mib_s,
            ),
            rate,
        )
        for (source, class_key, path), rate in flows.items()
    ]
    return FlowAllocation(
        feasible=True,
        flows=flows,
        pool_load=pool_load,
        link_load_mib_s=link_load,
        mean_latency_ms=objective / scenario.total_rate * 1000.0,
        p95_latency_ms=_weighted_percentile(path_latencies, 95.0),
        compute_latency_ms=compute / scenario.total_rate * 1000.0,
        network_latency_ms=network / scenario.total_rate * 1000.0,
    )


def evaluate_deployment(
    deployment: np.ndarray,
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    marginal_flow: bool = True,
    chunks_per_demand: int = 4,
    maximum_paths: int = 24,
) -> FormalStaticSolution:
    allocation = allocate_flows(
        deployment,
        scenario,
        profile,
        marginal_flow=marginal_flow,
        chunks_per_demand=chunks_per_demand,
        maximum_paths=maximum_paths,
    )
    if not allocation.feasible:
        return FormalStaticSolution(
            deployment.copy(),
            False,
            allocation=allocation,
            instance_count=int(deployment.sum()),
            reason=allocation.reason,
        )
    raw_capacity = profile.effective_capacity(deployment, scenario.capacity_multiplier)
    safe_capacity = raw_capacity * profile.safety_utilization
    utilization = np.divide(
        allocation.pool_load,
        safe_capacity,
        out=np.zeros_like(allocation.pool_load),
        where=safe_capacity > 0,
    )
    cpu, gpu, memory, power, vram, storage = profile.resources(deployment)
    limits = profile.node_limits
    n_nodes = len(limits)
    resource_utilization = {
        "cpu": [float(cpu[i] / (limits[i].cpu * scenario.resource_multiplier)) for i in range(n_nodes)],
        "gpu": [
            float(gpu[i] / max(1e-12, limits[i].gpu * scenario.resource_multiplier))
            if limits[i].gpu
            else 0.0
            for i in range(n_nodes)
        ],
        "memory": [
            float(memory[i] / (limits[i].memory_gib * scenario.resource_multiplier))
            for i in range(n_nodes)
        ],
        "power": [float(power[i] / limits[i].power_budget_w) for i in range(n_nodes)],
        "vram": [
            float(vram[i] / max(1e-12, limits[i].vram_gib * scenario.resource_multiplier))
            if limits[i].vram_gib
            else 0.0
            for i in range(n_nodes)
        ],
        "storage": [
            float(storage[i] / (limits[i].storage_gib * scenario.resource_multiplier))
            for i in range(n_nodes)
        ],
    }
    return FormalStaticSolution(
        deployment.copy(),
        True,
        allocation=allocation,
        instance_count=int(deployment.sum()),
        max_pool_utilization=float(utilization.max()),
        resource_utilization=resource_utilization,
    )


def independently_validate_solution(
    solution: FormalStaticSolution,
    scenario: FormalScenario,
    profile: FormalProfile,
    tolerance: float = 1e-7,
    link_safety_utilization: float = 0.80,
) -> list[str]:
    """Rebuild all loads from the raw path table and report invariant violations."""
    issues: list[str] = []
    if not solution.feasible or solution.allocation is None:
        return ["solution_not_feasible"]
    if not profile.resource_feasible(
        solution.deployment, scenario.resource_multiplier, scenario=scenario
    ):
        issues.append("resource_or_power")
    node_idx = _node_index_map(scenario)
    rebuilt_pool = np.zeros_like(solution.allocation.pool_load)
    rebuilt_link = np.zeros_like(solution.allocation.link_load_mib_s)
    demand_totals = {(source, key): 0.0 for source, key in scenario.demand()}
    for (source, class_key, path), rate in solution.allocation.flows.items():
        demand_totals[(source, class_key)] += rate
        upd = _path_updates(source, class_key, path, rate, scenario, node_idx)
        if upd is None:
            issues.append(f"unreachable:{source}:{class_key}")
            continue
        pools, links, _ = upd
        for ni, si, amount in pools:
            rebuilt_pool[ni, si] += amount
        for li, ri, amount in links:
            rebuilt_link[li, ri] += amount
    for key, expected in scenario.demand().items():
        if not math.isclose(demand_totals[key], expected, rel_tol=0.0, abs_tol=tolerance):
            issues.append(f"flow:{key[0]}:{key[1]}")
    if not np.allclose(rebuilt_pool, solution.allocation.pool_load, atol=tolerance, rtol=0.0):
        issues.append("pool_cache")
    if not np.allclose(rebuilt_link, solution.allocation.link_load_mib_s, atol=tolerance, rtol=0.0):
        issues.append("link_cache")
    raw_capacity = profile.effective_capacity(solution.deployment, scenario.capacity_multiplier)
    if np.any(rebuilt_pool > raw_capacity * profile.safety_utilization + tolerance):
        issues.append("pool_capacity")
    bw_safe = _edge_bandwidth_mib_s_matrix(scenario) * link_safety_utilization
    if np.any(rebuilt_link > bw_safe + tolerance):
        issues.append("link_capacity")
    return issues


def verify_static_solution_with_des(
    solution: FormalStaticSolution,
    scenario: FormalScenario,
    hardware: dict[str, NodeHardwareSpec],
    *,
    duration_s: float = 60.0,
    warmup_s: float = 10.0,
    seed: int = 0,
    stochastic_service: bool = True,
) -> dict[str, Any]:
    """Validate a static Erlang-C deployment/flow solution under discrete-event Poisson traffic."""
    if not solution.feasible or solution.allocation is None:
        return {"feasible": False, "reason": solution.reason}
    names = scenario.node_names()
    if scenario.network_snapshot is not None:
        base_snap = scenario.network_snapshot
        snap = make_static_snapshot(
            nodes=names,
            custom_edges={
                edge: (link.bandwidth_mbps, link.propagation_ms)
                for edge, link in base_snap.links.items()
                if link.available
            },
            class_probabilities={
                names[i]: scenario.class_probabilities[i] for i in range(len(names))
            },
            source_rates_rps={names[i]: scenario.source_rates[i] for i in range(len(names))},
            slot_duration_s=duration_s,
        )
    else:
        snap = make_static_snapshot(
            nodes=names,
            bandwidth_mbps=scenario.bandwidth_mbps,
            propagation_ms=scenario.propagation_ms,
            topology="full",
            class_probabilities={
                names[i]: scenario.class_probabilities[i] for i in range(len(names))
            },
            source_rates_rps={names[i]: scenario.source_rates[i] for i in range(len(names))},
            slot_duration_s=duration_s,
        )

    dep_dict = {
        (names[ni], SERVICES[si]): int(solution.deployment[ni, si])
        for ni in range(len(names))
        for si in range(len(SERVICES))
        if solution.deployment[ni, si] > 0
    }
    flow_table: dict[tuple[str, str], list[tuple[tuple[str, str, str, str], float]]] = {}
    for (src, ckey, path), rate in solution.allocation.flows.items():
        if rate > 0.0:
            flow_table.setdefault((src, ckey), []).append((path, rate))  # type: ignore[arg-type]

    arrivals = generate_request_trace([snap], seed=seed)
    sim = DiscreteEventSimulator(
        hardware,
        [snap],
        dep_dict,
        config=DESConfig(
            stochastic_service=stochastic_service,
            seed=seed,
            warmup_window_s=warmup_s,
        ),
        static_flow_table=flow_table,
    )
    des_res = sim.run(arrivals)
    proxy_ms = solution.mean_latency_ms
    rel_err = abs(des_res.end_to_end_mean_ms - proxy_ms) / max(des_res.end_to_end_mean_ms, 1e-6)
    return {
        "feasible": True,
        "proxy_mean_ms": proxy_ms,
        "des_mean_ms": des_res.end_to_end_mean_ms,
        "des_p95_ms": des_res.end_to_end_p95_ms,
        "des_p99_ms": des_res.end_to_end_p99_ms,
        "des_completion_rate": des_res.completion_rate,
        "des_terminal_backlog": des_res.terminal_backlog,
        "proxy_vs_des_relative_error": rel_err,
        "constraint_violations": des_res.constraint_violations,
    }
