from __future__ import annotations

import math
import time
from itertools import pairwise

import numpy as np

from ..ablation.models import SERVICES, service_chain
from .evaluator import evaluate_deployment, independently_validate_solution
from .model import (
    SERVICE_INDEX,
    STAGE_DATA_MIB,
    FormalProfile,
    FormalScenario,
    FormalStaticConfig,
    FormalStaticSolution,
    class_by_key,
    dependency_affinity,
    service_demands,
    source_service_demands,
)
from .solver import SearchParameters, construct_initial_solution


def _better(left: FormalStaticSolution, right: FormalStaticSolution) -> bool:
    if left.feasible != right.feasible:
        return left.feasible
    if not left.feasible:
        return left.instance_count < right.instance_count
    if left.mean_latency_ms < right.mean_latency_ms - 1e-6:
        return True
    return (
        abs(left.mean_latency_ms - right.mean_latency_ms) <= 1e-6
        and left.instance_count < right.instance_count
    )


def _finalize_solution(
    sol: FormalStaticSolution,
    scenario: FormalScenario,
    profile: FormalProfile,
    started_ns: int,
    evaluations: int,
    first_feasible_ms: float | None = None,
) -> FormalStaticSolution:
    sol.runtime_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    sol.evaluations = evaluations
    if first_feasible_ms is not None:
        sol.first_feasible_ms = first_feasible_ms
    elif sol.feasible:
        sol.first_feasible_ms = sol.runtime_ms
    else:
        sol.first_feasible_ms = float("nan")
    if sol.feasible:
        issues = independently_validate_solution(sol, scenario, profile)
        if issues:
            sol.feasible = False
            sol.reason = "independent_validation:" + ",".join(issues)
    return sol


# ---------------------------------------------------------------------------
# 1. ModPG (Sarrigiannis et al., Applied Sciences 2020)
#    Priority-based SFC Greedy + Instance Consolidation
# ---------------------------------------------------------------------------
def solve_modpg(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """Modified Priority-based Greedy (ModPG, 2020) adapted to 8-class cloud-detection SFCs."""
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    names = scenario.node_names()
    n_nodes = len(names)
    node_idx = {n: i for i, n in enumerate(names)}
    deployment = np.zeros((n_nodes, len(SERVICES)), dtype=int)
    demands = scenario.demand()

    # Step 1: ModPG (2020) priority ordering over aggregate SFC classes (per academic_baselines.md:
    # does NOT use our thesis's per-source joint probability decomposition or source soft affinity).
    agg_class_rates: dict[str, float] = {}
    for (_, ckey), rate in demands.items():
        if rate > 1e-12:
            agg_class_rates[ckey] = agg_class_rates.get(ckey, 0.0) + rate
    sfc_list = sorted(agg_class_rates.items(), key=lambda item: (-item[1], item[0]))

    # Representative anchor satellite for aggregate SFC mapping (highest total source rate)
    anchor_src = names[int(np.argmax(scenario.source_rates))]
    assigned_load = np.zeros((n_nodes, len(SERVICES)), dtype=float)
    for ckey, rate in sfc_list:
        chain = service_chain(class_by_key(ckey))
        prev_node = anchor_src
        for stage_i, svc in enumerate(chain):
            si = SERVICE_INDEX[svc]
            best_choice: tuple[float, int, bool] | None = None
            raw_cap = profile.effective_capacity(deployment, scenario.capacity_multiplier)
            safe_cap = raw_cap * profile.safety_utilization
            for ni, cand_node in enumerate(names):
                if not scenario.is_compatible(ni, si):
                    continue
                edges = scenario.physical_edges(prev_node, cand_node)
                if edges is None:
                    continue
                net_ms = 0.0
                for u, v in edges:
                    bw = scenario.edge_bandwidth_mbps(u, v)
                    net_ms += (
                        STAGE_DATA_MIB[stage_i] * 8_000.0 / max(bw, 1e-6)
                        + scenario.edge_propagation_ms(u, v)
                    )
                exe_ms = profile.service_ms[ni, si]
                if deployment[ni, si] > 0 and assigned_load[ni, si] + rate <= safe_cap[ni, si] + 1e-9:
                    score = exe_ms + net_ms
                    choice = (score, ni, False)
                    if best_choice is None or choice < best_choice:
                        best_choice = choice
                else:
                    trial = deployment.copy()
                    trial[ni, si] += 1
                    if not profile.resource_feasible(
                        trial, scenario.resource_multiplier, scenario=scenario
                    ):
                        continue
                    trial_cap = profile.effective_capacity(trial, scenario.capacity_multiplier)
                    if assigned_load[ni, si] + rate <= trial_cap[ni, si] * profile.safety_utilization + 1e-9:
                        score = exe_ms + net_ms + 15.0
                        choice = (score, ni, True)
                        if best_choice is None or choice < best_choice:
                            best_choice = choice
            if best_choice is not None:
                _, chosen_ni, need_new = best_choice
                if need_new:
                    deployment[chosen_ni, si] += 1
                assigned_load[chosen_ni, si] += rate
                prev_node = names[chosen_ni]

    # Ensure every required service has at least one instance
    svc_dem = service_demands(scenario)
    for si in range(len(SERVICES)):
        if svc_dem[si] > 1e-12 and deployment[:, si].sum() == 0:
            for ni in sorted(range(n_nodes), key=lambda idx: profile.service_ms[idx, si]):
                trial = deployment.copy()
                trial[ni, si] += 1
                if profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
                    deployment = trial
                    break

    evals = 0
    sol = evaluate_deployment(
        deployment,
        scenario,
        profile,
        chunks_per_demand=parameters.chunks_per_demand,
        maximum_paths=parameters.maximum_paths,
    )
    evals += 1

    # Capacity-deficit fallback if greedy mapping left a residual shortage
    for _ in range(16):
        if sol.feasible:
            break
        caps = profile.effective_capacity(deployment, scenario.capacity_multiplier)
        ratios = svc_dem / np.maximum(caps.sum(axis=0) * profile.safety_utilization, 1e-12)
        progressed = False
        for si in np.argsort(-ratios):
            si_i = int(si)
            if svc_dem[si_i] <= 1e-12:
                continue
            for ni in sorted(range(n_nodes), key=lambda idx: profile.service_ms[idx, si_i]):
                trial = deployment.copy()
                trial[ni, si_i] += 1
                if profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
                    deployment = trial
                    progressed = True
                    break
            if progressed:
                break
        if not progressed:
            break
        sol = evaluate_deployment(
            deployment,
            scenario,
            profile,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evals += 1

    # Step 2: ModPG Consolidation Pass — remove underutilized redundant instances
    if sol.feasible and sol.allocation is not None:
        pool_load = sol.allocation.pool_load
        totals = deployment.sum(axis=0)
        candidates = [
            (float(pool_load[ni, si]), int(ni), int(si))
            for ni, si in np.argwhere(deployment > 0)
            if totals[si] > 1
        ]
        candidates.sort()
        for _, ni, si in candidates[:8]:
            if deployment[:, si].sum() <= 1:
                continue
            trial = deployment.copy()
            trial[ni, si] -= 1
            ev = evaluate_deployment(
                trial,
                scenario,
                profile,
                chunks_per_demand=parameters.chunks_per_demand,
                maximum_paths=parameters.maximum_paths,
            )
            evals += 1
            if ev.feasible and ev.mean_latency_ms <= sol.mean_latency_ms * 1.01:
                deployment = trial
                sol = ev

    return _finalize_solution(sol, scenario, profile, started, evals)


# ---------------------------------------------------------------------------
# 2. GAHA (Khoshkholghi et al., Mobile Networks and Applications 2020)
#    Genetic Algorithm-based Heuristic Algorithm (fair pure-evolutionary search)
# ---------------------------------------------------------------------------
def _repair_chromosome(
    deployment: np.ndarray,
    scenario: FormalScenario,
    profile: FormalProfile,
    rng: np.random.Generator,
) -> np.ndarray:
    n_nodes = len(scenario.node_names())
    trial = np.maximum(deployment.astype(int), 0)
    svc_dem = service_demands(scenario)
    # Enforce compatibility mask
    for ni in range(n_nodes):
        for si in range(len(SERVICES)):
            if not scenario.is_compatible(ni, si):
                trial[ni, si] = 0
    # Restore missing required services
    for si in range(len(SERVICES)):
        if svc_dem[si] <= 1e-12 or trial[:, si].sum() > 0:
            continue
        for ni in rng.permutation(n_nodes):
            cand = trial.copy()
            cand[int(ni), si] += 1
            if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                trial = cand
                break
    # Standard capacity-feasibility repair (Khoshkholghi 2020): add replicas if total pool cap < demand
    for _ in range(12):
        caps = profile.effective_capacity(trial, scenario.capacity_multiplier)
        safe = caps.sum(axis=0) * profile.safety_utilization
        deficits = svc_dem - safe
        if float(deficits.max()) <= 1e-9:
            break
        si = int(np.argmax(deficits))
        added = False
        for ni in rng.permutation(n_nodes):
            cand = trial.copy()
            cand[int(ni), si] += 1
            if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                trial = cand
                added = True
                break
        if not added:
            break
    # Prune excess replicas until resource/power constraints hold
    attempts = 0
    while (
        not profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario)
        and attempts < 128
    ):
        removable = np.argwhere((trial > 0) & (trial.sum(axis=0)[None, :] > 1))
        if not len(removable):
            removable = np.argwhere(trial > 0)
            if not len(removable):
                break
        ni, si = removable[int(rng.integers(len(removable)))]
        trial[int(ni), int(si)] -= 1
        attempts += 1
    return trial


def _random_deployment(
    scenario: FormalScenario,
    profile: FormalProfile,
    rng: np.random.Generator,
) -> np.ndarray:
    n_nodes = len(scenario.node_names())
    svc_dem = service_demands(scenario)
    deployment = np.zeros((n_nodes, len(SERVICES)), dtype=int)
    for si in rng.permutation(len(SERVICES)):
        if svc_dem[int(si)] <= 1e-12:
            continue
        for ni in rng.permutation(n_nodes):
            trial = deployment.copy()
            trial[int(ni), int(si)] += 1
            if profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
                deployment = trial
                break
    extra = int(rng.integers(0, max(4, 3 * n_nodes)))
    for _ in range(extra):
        ni = int(rng.integers(n_nodes))
        si = int(rng.integers(len(SERVICES)))
        if svc_dem[si] <= 1e-12:
            continue
        trial = deployment.copy()
        trial[ni, si] += 1
        if profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
            deployment = trial
    return deployment


def solve_gaha(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    seed: int,
    evaluation_budget: int = 240,
    population_size: int = 20,
    crossover_probability: float = 0.85,
    mutation_probability: float = 0.20,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """GAHA (Khoshkholghi et al., 2020): fair-budget evolutionary SFC placement."""
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    rng = np.random.default_rng(seed)
    n_nodes = len(scenario.node_names())

    # Pure evolutionary population initialized randomly (no free domain-specific seeds!)
    population = [_random_deployment(scenario, profile, rng) for _ in range(population_size)]
    evaluations = 0
    best: FormalStaticSolution | None = None
    first_feasible = float("nan")
    trace: list[float] = []

    def evaluate(value: np.ndarray) -> FormalStaticSolution:
        nonlocal evaluations, best, first_feasible
        result = evaluate_deployment(
            value,
            scenario,
            profile,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evaluations += 1
        if result.feasible and not np.isfinite(first_feasible):
            first_feasible = (time.perf_counter_ns() - started) / 1_000_000.0
        if best is None or _better(result, best):
            best = result.copy()
        return result

    scored = [(evaluate(value), value) for value in population[:evaluation_budget]]
    while evaluations < evaluation_budget and scored:
        scored.sort(
            key=lambda item: (
                not item[0].feasible,
                item[0].mean_latency_ms,
                item[0].instance_count,
            )
        )
        trace.append(best.mean_latency_ms if best else float("inf"))
        elite_count = max(2, population_size // 5)
        next_pop = [value.copy() for _, value in scored[:elite_count]]

        def tournament() -> np.ndarray:
            idx_a = int(rng.integers(len(scored)))
            idx_b = int(rng.integers(len(scored)))
            return scored[min(idx_a, idx_b)][1]

        while len(next_pop) < population_size:
            first = tournament()
            second = tournament()
            child = first.copy()
            if rng.random() < crossover_probability:
                mask = rng.random(child.shape) < 0.5
                child[mask] = second[mask]
            if rng.random() < mutation_probability:
                ni_a = int(rng.integers(n_nodes))
                ni_b = int(rng.integers(n_nodes))
                si = int(rng.integers(len(SERVICES)))
                if child[ni_a, si] > 0:
                    child[ni_a, si] -= 1
                    child[ni_b, si] += 1
                else:
                    child[ni_b, si] += 1
            next_pop.append(_repair_chromosome(child, scenario, profile, rng))

        remaining = evaluation_budget - evaluations
        scored = [(evaluate(value), value) for value in next_pop[:remaining]]

    assert best is not None
    best.objective_trace = trace
    return _finalize_solution(best, scenario, profile, started, evaluations, first_feasible)


# ---------------------------------------------------------------------------
# 3. QRP-LEO-Adapted (Pfandzelter & Bermbach, IEEE ICFEC 2022)
#    Satellite-specific QoS Distance-Aware Placement
# ---------------------------------------------------------------------------
def solve_qrp_leo(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """QRP-LEO-Adapted (2022): places each service A-H to minimize QoS hop/propagation distance."""
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    names = scenario.node_names()
    n_nodes = len(names)
    deployment = np.zeros((n_nodes, len(SERVICES)), dtype=int)
    svc_dem = service_demands(scenario)
    src_dem = source_service_demands(scenario)

    # Precompute all-pairs propagation distance matrix (ms) over satellite topology
    dist_ms = np.full((n_nodes, n_nodes), 1e6, dtype=float)
    for i, src in enumerate(names):
        for j, dst in enumerate(names):
            if i == j:
                dist_ms[i, j] = 0.0
                continue
            edges = scenario.physical_edges(src, dst)
            if edges is not None:
                dist_ms[i, j] = sum(scenario.edge_propagation_ms(u, v) for u, v in edges)

    # Place services independently in descending global demand order (per QRP-LEO adaptation)
    order = sorted(range(len(SERVICES)), key=lambda si: (-svc_dem[si], SERVICES[si]))
    for si in order:
        if svc_dem[si] <= 1e-12:
            continue
        # Estimate required replicas using median compatible node capacity
        compat = [ni for ni in range(n_nodes) if scenario.is_compatible(ni, si)]
        if not compat:
            continue
        # Greedy k-median facility placement minimizing weighted QoS distance from sources
        max_k = max(1, min(n_nodes, math.ceil(svc_dem[si] / max(float(np.mean(profile.raw_capacity[compat, si])) * profile.safety_utilization, 1e-6))))
        for _ in range(max_k):
            best_node: int | None = None
            best_qos = float("inf")
            for ni in compat:
                trial = deployment.copy()
                trial[ni, si] += 1
                if not profile.resource_feasible(
                    trial, scenario.resource_multiplier, scenario=scenario
                ):
                    continue
                hosted = [idx for idx in range(n_nodes) if trial[idx, si] > 0]
                qos_cost = 0.0
                for src_i in range(n_nodes):
                    nearest = min(dist_ms[src_i, h] for h in hosted)
                    qos_cost += src_dem[src_i, si] * nearest
                # Slight tie-break by node capacity
                qos_cost -= 1e-3 * float(profile.raw_capacity[ni, si])
                if qos_cost < best_qos:
                    best_qos = qos_cost
                    best_node = ni
            if best_node is None:
                break
            deployment[best_node, si] += 1

    evals = 0
    sol = evaluate_deployment(
        deployment,
        scenario,
        profile,
        chunks_per_demand=parameters.chunks_per_demand,
        maximum_paths=parameters.maximum_paths,
    )
    evals += 1

    # If capacity shortage persists, expand replica count on minimum-QoS-distance node
    for _ in range(20):
        if sol.feasible:
            break
        caps = profile.effective_capacity(deployment, scenario.capacity_multiplier)
        ratios = svc_dem / np.maximum(caps.sum(axis=0) * profile.safety_utilization, 1e-12)
        progressed = False
        for si in np.argsort(-ratios):
            si_i = int(si)
            if svc_dem[si_i] <= 1e-12:
                continue
            # Pick compatible node minimizing average distance to sources
            ranked_nodes = sorted(
                range(n_nodes),
                key=lambda ni: float(np.dot(src_dem[:, si_i], dist_ms[:, ni])),
            )
            for ni in ranked_nodes:
                trial = deployment.copy()
                trial[ni, si_i] += 1
                if profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
                    deployment = trial
                    progressed = True
                    break
            if progressed:
                break
        if not progressed:
            break
        sol = evaluate_deployment(
            deployment,
            scenario,
            profile,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evals += 1

    return _finalize_solution(sol, scenario, profile, started, evals)


# ---------------------------------------------------------------------------
# 4. LP-Relax-Round (Continuous Convex Relaxation + Feasibility Rounding)
#    Mathematical Optimization / Analytical Relaxation Paradigm
# ---------------------------------------------------------------------------
def solve_lp_relax_round(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    seed: int = 0,
    rounding_trials: int = 16,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """Solve continuous capacity relaxation via projected gradient, then round to integers."""
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    rng = np.random.default_rng(seed)
    n_nodes = len(scenario.node_names())
    svc_dem = service_demands(scenario)
    src_dem = source_service_demands(scenario)

    # Fractional replica matrix Z[ni, si] >= 0 minimizing smooth convex surrogate:
    # sum_m (Lambda_m / max(sum_v mu_{v,m} Z_{v,m} - Lambda_m, eps)) + linear comm penalty
    z = np.zeros((n_nodes, len(SERVICES)), dtype=float)
    for si in range(len(SERVICES)):
        if svc_dem[si] <= 1e-12:
            continue
        compat = [ni for ni in range(n_nodes) if scenario.is_compatible(ni, si)]
        if compat:
            for ni in compat:
                z[ni, si] = 1.0 / len(compat)

    rep_bw = max(scenario.representative_bandwidth_mbps(), 1.0)
    comm_weight = 8_000.0 / rep_bw * 0.01  # mild continuous locality pull

    def project_node_constraints(mat: np.ndarray) -> np.ndarray:
        out = np.maximum(mat, 0.0)
        for ni in range(n_nodes):
            for si in range(len(SERVICES)):
                if not scenario.is_compatible(ni, si) or svc_dem[si] <= 1e-12:
                    out[ni, si] = 0.0
            lim = profile.node_limits[ni]
            mult = scenario.resource_multiplier
            # Scale row down proportionally if any linear resource constraint is exceeded
            ratios = [1.0]
            cpu_use = float(np.dot(out[ni], profile.instance_cpu[ni]))
            if cpu_use > lim.cpu * mult:
                ratios.append((lim.cpu * mult) / cpu_use)
            gpu_use = float(np.dot(out[ni], profile.instance_gpu[ni]))
            if lim.gpu > 0 and gpu_use > lim.gpu * mult:
                ratios.append((lim.gpu * mult) / gpu_use)
            elif lim.gpu == 0 and gpu_use > 0:
                out[ni, profile.instance_gpu[ni] > 0] = 0.0
            mem_use = float(np.dot(out[ni], profile.instance_memory[ni]))
            if mem_use > lim.memory_gib * mult:
                ratios.append((lim.memory_gib * mult) / mem_use)
            pwr_use = float(np.dot(out[ni], profile.instance_power[ni]))
            pwr_avail = max(0.0, lim.power_budget_w - lim.base_power_w)
            if pwr_use > pwr_avail:
                ratios.append(pwr_avail / max(pwr_use, 1e-12))
            out[ni] *= min(ratios)
        return out

    # Projected gradient iterations on continuous relaxation
    lr = 0.12
    for step in range(80):
        grad = np.zeros_like(z)
        for si in range(len(SERVICES)):
            dem = svc_dem[si]
            if dem <= 1e-12:
                continue
            cap_total = float(np.dot(z[:, si], profile.raw_capacity[:, si])) * profile.safety_utilization
            slack = max(0.15, cap_total - dem)
            # Derivative of dem / slack w.r.t. z[ni, si]
            d_cap = -dem / (slack * slack)
            for ni in range(n_nodes):
                if not scenario.is_compatible(ni, si):
                    continue
                grad[ni, si] = (
                    d_cap * profile.raw_capacity[ni, si] * profile.safety_utilization
                    - comm_weight * src_dem[ni, si]
                )
        z = project_node_constraints(z - (lr / (1.0 + 0.03 * step)) * grad)

    # Randomized & deterministic rounding trials with feasibility repair
    evaluations = 0
    best: FormalStaticSolution | None = None
    first_feasible = float("nan")
    for trial_idx in range(max(1, rounding_trials)):
        if trial_idx == 0:
            rounded = np.rint(z).astype(int)
        elif trial_idx == 1:
            rounded = np.ceil(z - 1e-6).astype(int)
        else:
            frac = z - np.floor(z)
            rounded = (np.floor(z) + (rng.random(z.shape) < frac)).astype(int)
        rounded = _repair_chromosome(rounded, scenario, profile, rng)
        ev = evaluate_deployment(
            rounded,
            scenario,
            profile,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evaluations += 1
        if ev.feasible and not np.isfinite(first_feasible):
            first_feasible = (time.perf_counter_ns() - started) / 1_000_000.0
        if best is None or _better(ev, best):
            best = ev.copy()

    assert best is not None
    return _finalize_solution(best, scenario, profile, started, evaluations, first_feasible)


# ---------------------------------------------------------------------------
# 5. Random-Feasible (Auxiliary Randomized Lower-Bound Reference)
# ---------------------------------------------------------------------------
def solve_random_feasible(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    seed: int = 0,
    trials: int = 30,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """Auxiliary reference: samples random resource-feasible layouts under hard constraints."""
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    rng = np.random.default_rng(seed)
    best: FormalStaticSolution | None = None
    first_feasible = float("nan")
    evaluations = 0
    for _ in range(max(1, trials)):
        dep = _random_deployment(scenario, profile, rng)
        ev = evaluate_deployment(
            dep,
            scenario,
            profile,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evaluations += 1
        if ev.feasible and not np.isfinite(first_feasible):
            first_feasible = (time.perf_counter_ns() - started) / 1_000_000.0
        if best is None or _better(ev, best):
            best = ev.copy()
    assert best is not None
    return _finalize_solution(best, scenario, profile, started, evaluations, first_feasible)


# ---------------------------------------------------------------------------
# Backward-compatible aliases kept for existing smoke tests (RAG / CAG / GA)
# ---------------------------------------------------------------------------
def solve_rag(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """Resource-aware greedy without probability affinity or global search."""
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    result, evals = construct_initial_solution(
        scenario,
        profile,
        FormalStaticConfig(probability_affinity=False, adaptive_replicas=True, alns=False),
        parameters,
        fixed_replicas=(1,) * len(SERVICES),
    )
    return _finalize_solution(result, scenario, profile, started, evals)


def _add_cag_instance(
    deployment: np.ndarray,
    service_index: int,
    scenario: FormalScenario,
    profile: FormalProfile,
) -> bool:
    dependency = dependency_affinity(scenario)
    choices: list[tuple[float, int]] = []
    before = profile.effective_capacity(deployment, scenario.capacity_multiplier)
    for node_index in range(len(scenario.node_names())):
        trial = deployment.copy()
        trial[node_index, service_index] += 1
        if not profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
            continue
        after = profile.effective_capacity(trial, scenario.capacity_multiplier)
        capacity_gain = max(0.0, float(after[:, service_index].sum() - before[:, service_index].sum()))
        communication = 0.0
        for other in range(len(SERVICES)):
            if deployment[node_index, other] > 0:
                communication += dependency[service_index, other] + dependency[other, service_index]
        choices.append((capacity_gain * (1.0 + 0.9 * communication), node_index))
    if not choices:
        return False
    _, selected = max(choices, key=lambda item: (item[0], -item[1]))
    deployment[selected, service_index] += 1
    return True


def solve_cag(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """Communication-aware greedy using aggregate dependencies, not source PA."""
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    n_nodes = len(scenario.node_names())
    deployment = np.zeros((n_nodes, len(SERVICES)), dtype=int)
    demands = service_demands(scenario)
    order = sorted(range(len(SERVICES)), key=lambda index: (-demands[index], SERVICES[index]))
    for service_index in order:
        if demands[service_index] <= 1e-12:
            continue
        if not _add_cag_instance(deployment, service_index, scenario, profile):
            result = FormalStaticSolution(deployment, False, reason="cag_seed_resource")
            return _finalize_solution(result, scenario, profile, started, 0)
    evals = 0
    result = evaluate_deployment(
        deployment,
        scenario,
        profile,
        chunks_per_demand=parameters.chunks_per_demand,
        maximum_paths=parameters.maximum_paths,
    )
    evals += 1
    for _ in range(24):
        if result.feasible:
            break
        capacities = profile.effective_capacity(deployment, scenario.capacity_multiplier)
        ratios = demands / np.maximum(
            capacities.sum(axis=0) * profile.safety_utilization, 1e-12
        )
        progressed = False
        for service_index in np.argsort(-ratios):
            if demands[int(service_index)] <= 1e-12:
                continue
            if _add_cag_instance(deployment, int(service_index), scenario, profile):
                progressed = True
                break
        if not progressed:
            break
        result = evaluate_deployment(
            deployment,
            scenario,
            profile,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evals += 1
    return _finalize_solution(result, scenario, profile, started, evals)


def solve_ga(
    scenario: FormalScenario,
    profile: FormalProfile,
    *,
    seed: int,
    evaluation_budget: int = 240,
    population_size: int = 20,
    crossover_probability: float = 0.85,
    mutation_probability: float = 0.18,
    parameters: SearchParameters | None = None,
) -> FormalStaticSolution:
    """Alias forwarding to fair-budget GAHA."""
    return solve_gaha(
        scenario,
        profile,
        seed=seed,
        evaluation_budget=evaluation_budget,
        population_size=population_size,
        crossover_probability=crossover_probability,
        mutation_probability=mutation_probability,
        parameters=parameters,
    )
