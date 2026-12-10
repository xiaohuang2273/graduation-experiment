from __future__ import annotations

import math
import time
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from ..ablation.models import SERVICES, service_chain
from .evaluator import (
    _edge_bandwidth_mib_s_matrix,
    erlang_c_pool_seconds,
    evaluate_deployment,
    independently_validate_solution,
)
from .model import (
    GPU_SERVICES,
    SERVICE_INDEX,
    STAGE_DATA_MIB,
    FormalProfile,
    FormalScenario,
    FormalStaticConfig,
    FormalStaticSolution,
    class_by_key,
    dependency_affinity,
    service_demands,
    source_affinity,
    source_dependency_weights,
    source_service_demands,
)


@dataclass(slots=True)
class SearchParameters:
    iterations: int = 60
    update_period: int = 10
    reaction_factor: float = 0.20
    weight_floor: float = 0.10
    initial_temperature_fraction: float = 0.05
    minimum_temperature_ms: float = 0.05
    cooling: float = 0.96
    chunks_per_demand: int = 4
    maximum_paths: int = 24
    evaluation_budget: int | None = None
    repair_candidates: int = 8
    compress_redundant: bool = True


def _better(left: FormalStaticSolution, right: FormalStaticSolution) -> bool:
    if left.feasible != right.feasible:
        return left.feasible
    if not left.feasible:
        return False
    # Thesis §3.3.1: lexicographic (mean_latency, instance_count) with numerical tolerance
    tol = max(0.05, 5e-4 * min(left.mean_latency_ms, right.mean_latency_ms))
    if left.mean_latency_ms < right.mean_latency_ms - tol:
        return True
    return (
        abs(left.mean_latency_ms - right.mean_latency_ms) <= tol
        and left.instance_count < right.instance_count
    )


def _node_placement_score(
    deployment: np.ndarray,
    ni: int,
    si: int,
    scenario: FormalScenario,
    profile: FormalProfile,
    use_probability_affinity: bool,
    src_demands: np.ndarray,
    dep_weights: np.ndarray,
    rep_bw_mbps: float,
    rep_prop_ms: float,
) -> float:
    """Dimensionally consistent score combining compute gain and expected ISL latency saving."""
    trial = deployment.copy()
    trial[ni, si] += 1
    if not profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
        return -float("inf")

    before = profile.effective_capacity(deployment, scenario.capacity_multiplier)
    after = profile.effective_capacity(trial, scenario.capacity_multiplier)
    cap_gain = max(0.0, float(after[:, si].sum() - before[:, si].sum()))
    if cap_gain <= 1e-12:
        return -1e9

    # Base compute speed desirability (faster execution -> higher score)
    svc_ms = max(profile.service_ms[ni, si], 0.1)
    compute_score = cap_gain / (1.0 + 0.01 * svc_ms)
    if not use_probability_affinity:
        return compute_score

    # Expected ISL transfer time (ms) saved per MiB of avoided cross-satellite transfer
    ms_per_mib = 8_000.0 / max(rep_bw_mbps, 1.0)
    svc_name = SERVICES[si]
    comm_saving_ms = 0.0

    # 1. Source locality savings (especially A=6.5 MiB from source, H=0.25 MiB back to source)
    if svc_name == "A":
        comm_saving_ms += src_demands[ni, si] * (STAGE_DATA_MIB[0] * ms_per_mib + rep_prop_ms)
    elif svc_name in ("B", "C"):
        # Co-locating B/C with local A or source saves 6.50 MiB
        if deployment[ni, SERVICE_INDEX["A"]] > 0:
            comm_saving_ms += src_demands[ni, si] * (STAGE_DATA_MIB[1] * ms_per_mib + rep_prop_ms)
        else:
            comm_saving_ms += 0.4 * src_demands[ni, si] * (STAGE_DATA_MIB[1] * ms_per_mib + rep_prop_ms)
    elif svc_name in GPU_SERVICES:
        # Co-locating D-G with local B/C saves 13.0 MiB; co-locating with local H saves 13.25 MiB
        if deployment[ni, SERVICE_INDEX["B"]] > 0 or deployment[ni, SERVICE_INDEX["C"]] > 0:
            comm_saving_ms += src_demands[ni, si] * (STAGE_DATA_MIB[2] * ms_per_mib + rep_prop_ms)
        if deployment[ni, SERVICE_INDEX["H"]] > 0:
            comm_saving_ms += float(src_demands[:, si].sum()) * 0.5 * (
                STAGE_DATA_MIB[3] * ms_per_mib + rep_prop_ms
            )
    elif svc_name == "H":
        # Co-locating H with any D-G instance on node ni saves a massive 13.25 MiB per request!
        hosted_det_rate = sum(
            float(src_demands[:, SERVICE_INDEX[d]].sum())
            for d in GPU_SERVICES
            if deployment[ni, SERVICE_INDEX[d]] > 0
        )
        comm_saving_ms += hosted_det_rate * (STAGE_DATA_MIB[3] * ms_per_mib + rep_prop_ms)
        comm_saving_ms += src_demands[ni, si] * (STAGE_DATA_MIB[4] * ms_per_mib + rep_prop_ms)

    # 2. General logical edge affinity with already-placed neighbors on node ni
    total_dep = dep_weights.sum(axis=0)
    neighbor_mib_s = 0.0
    for other in range(len(SERVICES)):
        if deployment[ni, other] > 0:
            neighbor_mib_s += float(total_dep[si, other] + total_dep[other, si])
    comm_saving_ms += 0.35 * neighbor_mib_s * ms_per_mib

    # Blend compute capability and physical ISL time savings
    # Under tight ISL (50-300 Mbps), comm_saving_ms naturally dominates; under high BW, compute dominates!
    return compute_score + 0.15 * comm_saving_ms


def _add_best_instance(
    deployment: np.ndarray,
    service_index: int,
    scenario: FormalScenario,
    profile: FormalProfile,
    use_probability_affinity: bool,
    *,
    preferred_nodes: list[int] | None = None,
) -> bool:
    n_nodes = len(scenario.node_names())
    src_demands = source_service_demands(scenario)
    dep_weights = source_dependency_weights(scenario)
    rep_bw = max(scenario.representative_bandwidth_mbps(), 1.0)
    rep_prop = scenario.propagation_ms

    candidates: list[tuple[float, int]] = []
    node_list = preferred_nodes if preferred_nodes is not None else list(range(n_nodes))
    for ni in node_list:
        score = _node_placement_score(
            deployment,
            ni,
            service_index,
            scenario,
            profile,
            use_probability_affinity,
            src_demands,
            dep_weights,
            rep_bw,
            rep_prop,
        )
        if math.isfinite(score):
            candidates.append((score, ni))
    if not candidates:
        return False
    _, selected = max(candidates, key=lambda item: (item[0], -item[1]))
    deployment[selected, service_index] += 1
    return True


def _replica_lower_bounds(scenario: FormalScenario, profile: FormalProfile) -> list[int]:
    demands = service_demands(scenario)
    bounds = []
    for si, demand in enumerate(demands):
        if demand <= 1e-12:
            bounds.append(0)
            continue
        compat_caps = [
            profile.raw_capacity[ni, si] * profile.safety_utilization
            for ni in range(len(scenario.node_names()))
            if scenario.is_compatible(ni, si)
        ]
        per_instance = max(compat_caps) if compat_caps else 0.0
        if per_instance <= 0.0:
            bounds.append(1)
        else:
            bounds.append(max(1, math.ceil(demand / per_instance)))
    return bounds


def _try_localize_congested_source(
    deployment: np.ndarray,
    scenario: FormalScenario,
    profile: FormalProfile,
    source_idx: int,
    class_key: str,
) -> np.ndarray | None:
    """When ISL bandwidth is saturated, place stages locally on source_idx (and H with D-G)."""
    trial = deployment.copy()
    chain = service_chain(class_by_key(class_key))
    changed = False
    # First priority: place H alongside any node hosting D-G (eliminates 13.25 MiB DEFG->H transfer!)
    h_idx = SERVICE_INDEX["H"]
    det_idx = SERVICE_INDEX[chain[2]]
    for ni in range(len(scenario.node_names())):
        if trial[ni, det_idx] > 0 and trial[ni, h_idx] == 0:
            cand = trial.copy()
            cand[ni, h_idx] += 1
            if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                trial = cand
                changed = True
                break
    # Second priority: place missing chain stages directly on source_idx to avoid outbound raw image transfer
    if not changed:
        for svc in chain:
            si = SERVICE_INDEX[svc]
            if trial[source_idx, si] == 0:
                cand = trial.copy()
                cand[source_idx, si] += 1
                if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                    trial = cand
                    changed = True
                    break
    return trial if changed else None


def construct_initial_solution(
    scenario: FormalScenario,
    profile: FormalProfile,
    config: FormalStaticConfig,
    parameters: SearchParameters,
    fixed_replicas: tuple[int, ...],
) -> tuple[FormalStaticSolution, int]:
    """Phase 2: Probability- & bandwidth-aware joint constructive initialization + repair."""
    n_nodes = len(scenario.node_names())
    node_idx = {n: i for i, n in enumerate(scenario.node_names())}
    deployment = np.zeros((n_nodes, len(SERVICES)), dtype=int)
    demands = service_demands(scenario)
    src_demands = source_service_demands(scenario)
    targets = (
        _replica_lower_bounds(scenario, profile)
        if config.adaptive_replicas
        else list(fixed_replicas)
    )
    evals = 0

    # Place detection services first so H and B/C know where GPU/detection pools live!
    if config.probability_affinity:
        priority_group = {
            "D": 0, "E": 0, "F": 0, "G": 0,
            "H": 1, "B": 2, "C": 2, "A": 3,
        }
        order = sorted(
            range(len(SERVICES)),
            key=lambda si: (priority_group[SERVICES[si]], -demands[si], SERVICES[si]),
        )
    else:
        order = sorted(range(len(SERVICES)), key=lambda si: (-demands[si], SERVICES[si]))

    for si in order:
        for _ in range(targets[si]):
            if not _add_best_instance(
                deployment, si, scenario, profile, config.probability_affinity
            ):
                return FormalStaticSolution(deployment, False, reason="seed_resource"), evals

    # Under realistic ISL bandwidth with PA + AR enabled:
    # Compare global-compute seed vs source-joint-probability local/offload seed (Thesis §3.4.2-3.4.3).
    rep_bw = scenario.representative_bandwidth_mbps()
    rep_prop = scenario.propagation_ms
    if config.probability_affinity and config.adaptive_replicas and rep_bw < 5_000.0:
        h_idx = SERVICE_INDEX["H"]
        a_idx = SERVICE_INDEX["A"]
        det_indices = [SERVICE_INDEX[s] for s in GPU_SERVICES]
        # Candidate A: co-locate H with D-G and A on sources
        for ni in range(n_nodes):
            if deployment[ni, det_indices].sum() > 0 and deployment[ni, h_idx] == 0:
                cand = deployment.copy()
                cand[ni, h_idx] += 1
                if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                    deployment = cand
        for ni in range(n_nodes):
            if src_demands[ni, a_idx] > 0.0 and deployment[ni, a_idx] == 0:
                cand = deployment.copy()
                cand[ni, a_idx] += 1
                if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                    deployment = cand

        # Candidate B: Source-joint-probability knapsack-density local-vs-offload packing
        # For each satellite, compare local execution vs EXACT physical-path offload latency
        # (handling asymmetric per-edge bandwidths and multi-hop Walker routes!).
        names = scenario.node_names()
        loc_dep = deployment.copy()
        for ni in range(n_nodes):
            if scenario.source_rates[ni] <= 1e-12:
                continue
            src_name = names[ni]
            det_ranked = sorted(det_indices, key=lambda si: -src_demands[ni, si])
            bc_ranked = sorted(
                (SERVICE_INDEX["B"], SERVICE_INDEX["C"]),
                key=lambda si: -src_demands[ni, si],
            )

            def _best_remote_det_ms(det_si: int) -> float:
                best_r = float("inf")
                for r_ni in range(n_nodes):
                    if r_ni == ni or not scenario.is_compatible(r_ni, det_si):
                        continue
                    e_out = scenario.physical_edges(src_name, names[r_ni])
                    e_ret = scenario.physical_edges(names[r_ni], src_name)
                    if e_out is None or e_ret is None:
                        continue
                    # Account for expected link congestion under active multi-source traffic
                    # Offloading D-G remotely incurs at least 6.50-13.00 MiB outbound + 0.25 MiB return
                    congestion_factor = 1.25
                    t_out = sum(
                        congestion_factor
                        * STAGE_DATA_MIB[2]
                        * 8_000.0
                        / max(scenario.edge_bandwidth_mbps(u, v), 1.0)
                        + scenario.edge_propagation_ms(u, v)
                        for u, v in e_out
                    )
                    t_ret = sum(
                        congestion_factor
                        * STAGE_DATA_MIB[4]
                        * 8_000.0
                        / max(scenario.edge_bandwidth_mbps(u, v), 1.0)
                        + scenario.edge_propagation_ms(u, v)
                        for u, v in e_ret
                    )
                    best_r = min(best_r, profile.service_ms[r_ni, det_si] + t_out + t_ret)
                return best_r

            # 1. Pack primary chain (A, dominant B/C, top terrain detector, H)
            primary_packed = False
            for det_si in det_ranked[:1]:
                if src_demands[ni, det_si] <= 1e-9 or not scenario.is_compatible(ni, det_si):
                    continue
                if profile.service_ms[ni, det_si] >= _best_remote_det_ms(det_si):
                    continue
                cand = loc_dep.copy()
                for s_need in (a_idx, bc_ranked[0], det_si, h_idx):
                    if cand[ni, s_need] == 0 and src_demands[ni, s_need] > 1e-9:
                        cand[ni, s_need] += 1
                if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                    loc_dep = cand
                    primary_packed = True

            # 2. Rank remaining services (secondary B/C + remaining D-G) by demand / resource density
            if primary_packed or loc_dep[ni, det_indices].sum() > 0:
                remaining_pool: list[tuple[float, int]] = []
                sec_bc = bc_ranked[1]
                if loc_dep[ni, sec_bc] == 0 and src_demands[ni, sec_bc] > 1e-9:
                    cost = max(profile.instance_cpu[ni, sec_bc], 0.25)
                    remaining_pool.append((src_demands[ni, sec_bc] / cost, sec_bc))
                for det_si in det_ranked[1:]:
                    if loc_dep[ni, det_si] == 0 and src_demands[ni, det_si] > 1e-9 and scenario.is_compatible(ni, det_si):
                        if profile.service_ms[ni, det_si] < _best_remote_det_ms(det_si):
                            cost = max(profile.instance_cpu[ni, det_si] + profile.instance_gpu[ni, det_si], 0.25)
                            remaining_pool.append((src_demands[ni, det_si] / cost, det_si))
                remaining_pool.sort(reverse=True)
                for _, si in remaining_pool:
                    if profile.is_gpu_node[ni] and si in det_indices and loc_dep[ni, det_indices].sum() >= 4:
                        continue
                    cand = loc_dep.copy()
                    cand[ni, si] += 1
                    if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                        loc_dep = cand

        if not np.array_equal(loc_dep, deployment):
            ev_base = evaluate_deployment(
                deployment,
                scenario,
                profile,
                marginal_flow=config.marginal_flow,
                chunks_per_demand=parameters.chunks_per_demand,
                maximum_paths=parameters.maximum_paths,
            )
            ev_loc = evaluate_deployment(
                loc_dep,
                scenario,
                profile,
                marginal_flow=config.marginal_flow,
                chunks_per_demand=parameters.chunks_per_demand,
                maximum_paths=parameters.maximum_paths,
            )
            evals += 2
            if _better(ev_loc, ev_base):
                deployment = loc_dep
                solution = ev_loc
            else:
                solution = ev_base
        else:
            solution = evaluate_deployment(
                deployment,
                scenario,
                profile,
                marginal_flow=config.marginal_flow,
                chunks_per_demand=parameters.chunks_per_demand,
                maximum_paths=parameters.maximum_paths,
            )
            evals += 1
    else:
        solution = evaluate_deployment(
            deployment,
            scenario,
            profile,
            marginal_flow=config.marginal_flow,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evals += 1
    if not config.adaptive_replicas:
        return solution, evals

    # Bottleneck-aware repair loop (handles BOTH compute deficit AND ISL link saturation!)
    bw_safe = _edge_bandwidth_mib_s_matrix(scenario) * 0.80
    for _ in range(36):
        if solution.feasible:
            break
        progressed = False
        reason = solution.reason
        alloc = solution.allocation

        # 1. If link congestion caused infeasibility on (src, class_key), localize that chain!
        if reason.startswith(("capacity_or_link:", "missing_path:")) and alloc is not None:
            parts = reason.split(":")
            if len(parts) >= 3 and parts[1] in node_idx:
                src_i = node_idx[parts[1]]
                ckey = parts[2]
                max_link_util = 0.0
                with np.errstate(divide="ignore", invalid="ignore"):
                    link_ratios = np.where(bw_safe > 0, alloc.link_load_mib_s / bw_safe, 0.0)
                    max_link_util = float(link_ratios.max()) if link_ratios.size else 0.0
                # Try localizing stages when links are tight or path is missing
                if max_link_util > 0.45 or reason.startswith("missing_path:") or rep_bw < 1_000.0:
                    localized = _try_localize_congested_source(
                        deployment, scenario, profile, src_i, ckey
                    )
                    if localized is not None:
                        deployment = localized
                        progressed = True

        # 2. Otherwise add instance for the service with largest normalized capacity deficit
        if not progressed:
            capacities = profile.effective_capacity(deployment, scenario.capacity_multiplier)
            safe_totals = capacities.sum(axis=0) * profile.safety_utilization
            ratios = demands / np.maximum(safe_totals, 1e-12)
            candidate_services = sorted(
                range(len(SERVICES)),
                key=lambda si: (-ratios[si], -demands[si], SERVICES[si]),
            )
            for si in candidate_services:
                if demands[si] <= 1e-12:
                    continue
                trial = deployment.copy()
                if _add_best_instance(trial, si, scenario, profile, config.probability_affinity):
                    deployment = trial
                    progressed = True
                    break

        # 3. Fallback for extreme low bandwidth (e.g. 50 Mbps): build per-source local chain
        if not progressed and rep_bw < 500.0:
            for ni in range(n_nodes):
                if scenario.source_rates[ni] <= 1e-12:
                    continue
                for si in range(len(SERVICES)):
                    if src_demands[ni, si] > 0.0 and deployment[ni, si] == 0:
                        cand = deployment.copy()
                        cand[ni, si] += 1
                        if profile.resource_feasible(
                            cand, scenario.resource_multiplier, scenario=scenario
                        ):
                            deployment = cand
                            progressed = True
                            break
                if progressed:
                    break

        if not progressed:
            break
        solution = evaluate_deployment(
            deployment,
            scenario,
            profile,
            marginal_flow=config.marginal_flow,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evals += 1
        if solution.feasible:
            break

    # Final structured local fallback for tight-link regimes if still infeasible:
    # Build minimal local-first deployment on each active source satellite
    if not solution.feasible and config.adaptive_replicas and rep_bw < 1_000.0:
        local_dep = np.zeros((n_nodes, len(SERVICES)), dtype=int)
        # Ensure every active source can execute locally or with minimal cross-link traffic
        for si in range(len(SERVICES)):
            if demands[si] <= 1e-12:
                continue
            for ni in sorted(range(n_nodes), key=lambda idx: -src_demands[idx, si]):
                if src_demands[ni, si] <= 1e-12:
                    continue
                cand = local_dep.copy()
                cand[ni, si] += 1
                if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                    local_dep = cand
        # Ensure every required service exists somewhere
        for si in range(len(SERVICES)):
            if demands[si] > 1e-12 and local_dep[:, si].sum() == 0:
                _add_best_instance(local_dep, si, scenario, profile, config.probability_affinity)
        alt_sol = evaluate_deployment(
            local_dep,
            scenario,
            profile,
            marginal_flow=config.marginal_flow,
            chunks_per_demand=parameters.chunks_per_demand,
            maximum_paths=parameters.maximum_paths,
        )
        evals += 1
        if alt_sol.feasible:
            solution = alt_sol
            deployment = local_dep

    # Phase 2b: Joint marginal-latency greedy expansion (Thesis §3.4.3)
    # Iteratively localize highest-weighted cross-satellite chains and relieve compute wait hotspots.
    if solution.feasible and config.adaptive_replicas:
        max_phase2_evals = (
            min(40, max(8, parameters.evaluation_budget // 3))
            if parameters.evaluation_budget is not None
            else 40
        )
        for _ in range(18):
            if evals >= max_phase2_evals:
                break
            alloc = solution.allocation
            if alloc is None:
                break
            trial_deps: list[np.ndarray] = []
            seen_keys: set[bytes] = {deployment.tobytes()}

            def _push_trial(mat: np.ndarray) -> None:
                key = mat.tobytes()
                if key not in seen_keys and profile.resource_feasible(
                    mat, scenario.resource_multiplier, scenario=scenario
                ):
                    seen_keys.add(key)
                    trial_deps.append(mat)

            # Candidate family 1 (PA-guided): Full-chain or sub-chain localization for top cross-node flow
            if config.probability_affinity:
                cross_flows: list[tuple[float, str, str, tuple[str, ...]]] = []
                for (src, ckey, path), rate in alloc.flows.items():
                    if rate <= 1e-12:
                        continue
                    pts = (src, *path, src)
                    net_cost_ms = 0.0
                    for idx, (left, right) in enumerate(pairwise(pts)):
                        if left == right:
                            continue
                        edges = scenario.physical_edges(left, right)
                        if edges:
                            for u, v in edges:
                                bw = max(scenario.edge_bandwidth_mbps(u, v), 1.0)
                                net_cost_ms += (
                                    STAGE_DATA_MIB[idx] * 8_000.0 / bw
                                    + scenario.edge_propagation_ms(u, v)
                                )
                    if net_cost_ms > 0.0:
                        cross_flows.append((rate * net_cost_ms, src, ckey, path))
                cross_flows.sort(reverse=True)
                for _, src, ckey, _ in cross_flows[:3]:
                    src_i = node_idx[src]
                    chain = service_chain(class_by_key(ckey))
                    # Option A: localize full missing chain directly on source node
                    cand_local = deployment.copy()
                    for svc in chain:
                        si = SERVICE_INDEX[svc]
                        if cand_local[src_i, si] == 0 and scenario.is_compatible(src_i, si):
                            cand_local[src_i, si] += 1
                    _push_trial(cand_local)
                    # Option B: localize just (D-G + H) on source or fastest reachable neighbor
                    det_si = SERVICE_INDEX[chain[2]]
                    h_si = SERVICE_INDEX["H"]
                    for cand_ni in sorted(
                        range(n_nodes),
                        key=lambda ni: (
                            profile.service_ms[ni, det_si]
                            + (
                                0.0
                                if ni == src_i
                                else (
                                    STAGE_DATA_MIB[2]
                                    * 8_000.0
                                    / max(scenario.representative_bandwidth_mbps(), 1.0)
                                    + scenario.propagation_ms
                                )
                            )
                        ),
                    )[:2]:
                        cand_pair = deployment.copy()
                        if cand_pair[cand_ni, det_si] == 0:
                            cand_pair[cand_ni, det_si] += 1
                        if cand_pair[cand_ni, h_si] == 0:
                            cand_pair[cand_ni, h_si] += 1
                        _push_trial(cand_pair)

                # Also test source-wide full localization on each satellite with heavy outbound traffic
                out_mib = alloc.link_load_mib_s.sum(axis=1)
                top_src_ni = int(np.argmax(out_mib))
                if out_mib[top_src_ni] > 1e-6:
                    # Add the single highest-demand missing service on top_src_ni
                    missing_svcs = [
                        (src_demands[top_src_ni, si], si)
                        for si in range(len(SERVICES))
                        if deployment[top_src_ni, si] == 0 and src_demands[top_src_ni, si] > 1e-9
                    ]
                    missing_svcs.sort(reverse=True)
                    if missing_svcs:
                        cand_one = deployment.copy()
                        cand_one[top_src_ni, missing_svcs[0][1]] += 1
                        _push_trial(cand_one)

            # Candidate family 2: Compute queuing hotspot scale-up
            caps = profile.effective_capacity(deployment, scenario.capacity_multiplier)
            wait_hotspots: list[tuple[float, int, int]] = []
            for ni in range(n_nodes):
                for si in range(len(SERVICES)):
                    arr = alloc.pool_load[ni, si]
                    if arr > 1e-12 and caps[ni, si] > arr:
                        res_s = erlang_c_pool_seconds(arr, caps[ni, si], int(deployment[ni, si]))
                        wait_s = max(0.0, res_s - profile.service_ms[ni, si] / 1000.0)
                        wait_hotspots.append((arr * wait_s, ni, si))
            wait_hotspots.sort(reverse=True)
            for _, hot_ni, hot_si in wait_hotspots[:2]:
                cand_scale = deployment.copy()
                cand_scale[hot_ni, hot_si] += 1
                _push_trial(cand_scale)
                cand_best = deployment.copy()
                if _add_best_instance(
                    cand_best, hot_si, scenario, profile, config.probability_affinity
                ):
                    _push_trial(cand_best)

            if not trial_deps:
                break
            best_next: FormalStaticSolution | None = None
            for cand in trial_deps:
                if evals >= max_phase2_evals:
                    break
                ev = evaluate_deployment(
                    cand,
                    scenario,
                    profile,
                    marginal_flow=config.marginal_flow,
                    chunks_per_demand=parameters.chunks_per_demand,
                    maximum_paths=parameters.maximum_paths,
                )
                evals += 1
                if ev.feasible and (best_next is None or _better(ev, best_next)):
                    best_next = ev
            if (
                best_next is not None
                and best_next.mean_latency_ms < solution.mean_latency_ms - max(0.25, 0.003 * solution.mean_latency_ms)
            ):
                solution = best_next
                deployment = best_next.deployment.copy()
            else:
                break

    return solution, evals


def _destroy(
    solution: FormalStaticSolution,
    operator: str,
    scenario: FormalScenario,
    profile: FormalProfile,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Destroy 1 or 2 instances based on domain-specific bottleneck operator."""
    deployment = solution.deployment
    trial = deployment.copy()
    names = scenario.node_names()
    node_idx = {n: i for i, n in enumerate(names)}
    occupied = np.argwhere(trial > 0)
    if not len(occupied):
        return trial, []

    removed: list[tuple[int, int]] = []
    if operator == "probability_affinity":
        # Find instance incurring highest cross-node MiB/s traffic (including source->A and DEFG->H!)
        cross_cost = np.zeros_like(deployment, dtype=float)
        if solution.allocation:
            for (source, class_key, path), rate in solution.allocation.flows.items():
                chain = service_chain(class_by_key(class_key))
                pts = (source, *path, source)
                for idx, (left, right) in enumerate(pairwise(pts)):
                    if left == right:
                        continue
                    weight = rate * STAGE_DATA_MIB[idx]
                    if idx == 0:
                        cross_cost[node_idx[right], SERVICE_INDEX[chain[0]]] += weight
                    elif idx == 4:
                        cross_cost[node_idx[left], SERVICE_INDEX[chain[3]]] += weight
                    else:
                        cross_cost[node_idx[left], SERVICE_INDEX[chain[idx - 1]]] += weight
                        cross_cost[node_idx[right], SERVICE_INDEX[chain[idx]]] += weight
        ranked = sorted(
            [(cross_cost[int(ni), int(si)], int(ni), int(si)) for ni, si in occupied],
            reverse=True,
        )
        # Probabilistic top-k selection avoids cycling on the exact same instance
        top_k = min(3, len(ranked))
        _, ni, si = ranked[int(rng.integers(top_k))]
        trial[ni, si] -= 1
        removed.append((ni, si))

    elif operator == "link_congestion":
        # Target an instance driving traffic over the highest-utilization directed link
        bw_mib = _edge_bandwidth_mib_s_matrix(scenario)
        alloc = solution.allocation
        if alloc is not None and np.any(alloc.link_load_mib_s > 0):
            with np.errstate(divide="ignore", invalid="ignore"):
                util = np.where(bw_mib > 0, alloc.link_load_mib_s / bw_mib, 0.0)
            li, ri = np.unravel_index(int(np.argmax(util)), util.shape)
            # Identify services executed on ri that receive flow from li
            candidates = [(int(ri), si) for si in range(len(SERVICES)) if trial[ri, si] > 0]
            if not candidates:
                candidates = [(int(ni), int(si)) for ni, si in occupied]
            ni, si = candidates[int(rng.integers(len(candidates)))]
            trial[ni, si] -= 1
            removed.append((ni, si))
        else:
            ni, si = occupied[int(rng.integers(len(occupied)))]
            trial[int(ni), int(si)] -= 1
            removed.append((int(ni), int(si)))

    elif operator == "compute_hotspot":
        capacities = profile.effective_capacity(trial, scenario.capacity_multiplier)
        pool_load = (
            solution.allocation.pool_load if solution.allocation else np.zeros_like(capacities)
        )
        # Rank pools by total wait contribution (arrival * residence_s)
        ranked = []
        for ni, si in occupied:
            ni_i, si_i = int(ni), int(si)
            arr = pool_load[ni_i, si_i]
            wait_contrib = (
                arr * erlang_c_pool_seconds(arr, capacities[ni_i, si_i], int(trial[ni_i, si_i]))
                if arr > 0 and capacities[ni_i, si_i] > arr
                else 0.0
            )
            ranked.append((wait_contrib, ni_i, si_i))
        ranked.sort(reverse=True)
        top_k = min(3, len(ranked))
        _, ni, si = ranked[int(rng.integers(top_k))]
        trial[ni, si] -= 1
        removed.append((ni, si))

    elif operator == "redundant_replica":
        totals = trial.sum(axis=0)
        eligible = [(int(ni), int(si)) for ni, si in occupied if totals[si] > 1]
        if eligible:
            capacities = profile.effective_capacity(trial, scenario.capacity_multiplier)
            pool_load = (
                solution.allocation.pool_load if solution.allocation else np.zeros_like(capacities)
            )
            eligible.sort(key=lambda item: pool_load[item] / max(capacities[item], 1e-12))
            pick = eligible[int(rng.integers(min(3, len(eligible))))]
            trial[pick[0], pick[1]] -= 1
            removed.append(pick)
        else:
            ni, si = occupied[int(rng.integers(len(occupied)))]
            trial[int(ni), int(si)] -= 1
            removed.append((int(ni), int(si)))

    else:  # random_multi: destroy 1 or 2 instances to escape local optima
        count = 2 if (len(occupied) >= 4 and rng.random() < 0.35) else 1
        for _ in range(count):
            cur_occ = np.argwhere(trial > 0)
            if not len(cur_occ):
                break
            ni, si = cur_occ[int(rng.integers(len(cur_occ)))]
            trial[int(ni), int(si)] -= 1
            removed.append((int(ni), int(si)))

    return trial, removed


def _repair_candidates(
    base_deployment: np.ndarray,
    current_solution: FormalStaticSolution,
    repair: str,
    scenario: FormalScenario,
    profile: FormalProfile,
    use_probability_affinity: bool,
    rng: np.random.Generator,
    *,
    limit: int = 8,
    allowed_services: set[int] | None = None,
) -> list[np.ndarray]:
    """Generate high-quality repair candidates (insertion, chain-colocation, and resource-aware swaps)."""
    n_nodes = len(scenario.node_names())
    demand = service_demands(scenario)
    src_demands = source_service_demands(scenario)
    dep_weights = source_dependency_weights(scenario)
    rep_bw = max(scenario.representative_bandwidth_mbps(), 1.0)
    rep_prop = scenario.propagation_ms
    ms_per_mib = 8_000.0 / rep_bw

    scored: list[tuple[float, np.ndarray]] = []
    # 1. Single-instance additions on destroyed layout
    for si in range(len(SERVICES)):
        if allowed_services is not None and si not in allowed_services:
            continue
        if demand[si] <= 1e-12 and allowed_services is None:
            continue
        for ni in range(n_nodes):
            trial = base_deployment.copy()
            trial[ni, si] += 1
            if not profile.resource_feasible(trial, scenario.resource_multiplier, scenario=scenario):
                continue
            capacity = profile.effective_capacity(trial, scenario.capacity_multiplier)
            deficit = max(0.0, demand[si] - capacity[:, si].sum() * profile.safety_utilization)

            if repair == "dependency_colocation" and use_probability_affinity:
                score = _node_placement_score(
                    base_deployment,
                    ni,
                    si,
                    scenario,
                    profile,
                    True,
                    src_demands,
                    dep_weights,
                    rep_bw,
                    rep_prop,
                )
                # Strong bonus for closing any remaining deficit
                score -= 50.0 * deficit
            elif repair == "capacity_deficit":
                # Prioritize highest wait-time/deficit relief
                pool_load = (
                    current_solution.allocation.pool_load
                    if current_solution.allocation
                    else np.zeros_like(capacity)
                )
                pressure = float(pool_load[:, si].sum()) / max(
                    float(capacity[:, si].sum() * profile.safety_utilization), 1e-6
                )
                score = -20.0 * deficit + 10.0 * pressure + 0.05 * float(capacity[ni, si])
            else:  # marginal_rebuild
                base_cap = profile.effective_capacity(base_deployment, scenario.capacity_multiplier)
                gain = float(capacity[:, si].sum() - base_cap[:, si].sum())
                locality_bonus = (
                    src_demands[ni, si] * ms_per_mib * 0.25 if use_probability_affinity else 0.0
                )
                score = gain / (1.0 + 0.01 * profile.service_ms[ni, si]) + locality_bonus - 30.0 * deficit
            score += float(rng.random()) * 1e-5
            scored.append((score, trial))

    # 2. Chain-colocation paired moves (e.g. co-place H with D-G, or swap out low-load replica on full node)
    if repair == "dependency_colocation" and use_probability_affinity and allowed_services is None:
        h_idx = SERVICE_INDEX["H"]
        det_indices = [SERVICE_INDEX[s] for s in GPU_SERVICES]
        # Pair (D-G + H) on a node that currently lacks both or lacks H
        for ni in range(n_nodes):
            if base_deployment[ni, det_indices].sum() > 0 and base_deployment[ni, h_idx] == 0:
                cand = base_deployment.copy()
                cand[ni, h_idx] += 1
                if profile.resource_feasible(cand, scenario.resource_multiplier, scenario=scenario):
                    scored.append((1e5 + float(src_demands[ni, h_idx]) * ms_per_mib, cand))
                else:
                    # Swap out a redundant replica on node ni to make room for H!
                    totals = cand.sum(axis=0)
                    for other_si in range(len(SERVICES)):
                        if other_si != h_idx and base_deployment[ni, other_si] > 0 and totals[other_si] > 1:
                            swap_cand = base_deployment.copy()
                            swap_cand[ni, other_si] -= 1
                            swap_cand[ni, h_idx] += 1
                            if profile.resource_feasible(
                                swap_cand, scenario.resource_multiplier, scenario=scenario
                            ):
                                scored.append((9e4 + float(rng.random()), swap_cand))
                                break

        # Under tight bandwidth, also propose localizing (A + B/C) on an active source node
        if rep_bw < 1_000.0:
            a_idx = SERVICE_INDEX["A"]
            for ni in range(n_nodes):
                if scenario.source_rates[ni] <= 1e-12:
                    continue
                for bc_idx in (SERVICE_INDEX["B"], SERVICE_INDEX["C"]):
                    if src_demands[ni, bc_idx] > 0.0 and base_deployment[ni, bc_idx] == 0:
                        cand = base_deployment.copy()
                        cand[ni, bc_idx] += 1
                        if cand[ni, a_idx] == 0:
                            cand[ni, a_idx] += 1
                        if profile.resource_feasible(
                            cand, scenario.resource_multiplier, scenario=scenario
                        ):
                            scored.append(
                                (5e4 + float(src_demands[ni, bc_idx]) * STAGE_DATA_MIB[1] * ms_per_mib, cand)
                            )

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:limit]]


def _compress_redundant_instances(
    best: FormalStaticSolution,
    scenario: FormalScenario,
    profile: FormalProfile,
    config: FormalStaticConfig,
    parameters: SearchParameters,
    evaluations: int,
) -> tuple[FormalStaticSolution, int]:
    """Lexicographic secondary objective: prune zero/near-zero value replicas without hurting latency."""
    if not best.feasible or best.allocation is None or not config.adaptive_replicas:
        return best, evaluations
    improved = True
    while improved:
        improved = False
        if parameters.evaluation_budget is not None and evaluations >= parameters.evaluation_budget:
            break
        dep = best.deployment
        totals = dep.sum(axis=0)
        pool_load = best.allocation.pool_load
        # First remove any strictly zero-flow redundant replicas in one batch (guaranteed safe if flow=0!)
        zero_candidates = [
            (int(ni), int(si))
            for ni, si in np.argwhere(dep > 0)
            if totals[si] > 1 and pool_load[ni, si] <= 1e-12
        ]
        if zero_candidates:
            trial = dep.copy()
            for ni, si in zero_candidates:
                if trial[:, si].sum() > 1:
                    trial[ni, si] -= 1
            if not np.array_equal(trial, dep):
                ev = evaluate_deployment(
                    trial,
                    scenario,
                    profile,
                    marginal_flow=config.marginal_flow,
                    chunks_per_demand=parameters.chunks_per_demand,
                    maximum_paths=parameters.maximum_paths,
                )
                evaluations += 1
                if ev.feasible and ev.mean_latency_ms <= best.mean_latency_ms + max(0.05, 5e-4 * best.mean_latency_ms):
                    best = ev.copy()
                    improved = True
                    continue
        # Otherwise test removing the single least-loaded redundant instance
        eligible = [
            (float(pool_load[ni, si]), int(ni), int(si))
            for ni, si in np.argwhere(dep > 0)
            if totals[si] > 1
        ]
        eligible.sort()
        for _, ni, si in eligible[:6]:
            if parameters.evaluation_budget is not None and evaluations >= parameters.evaluation_budget:
                break
            trial = dep.copy()
            trial[ni, si] -= 1
            ev = evaluate_deployment(
                trial,
                scenario,
                profile,
                marginal_flow=config.marginal_flow,
                chunks_per_demand=parameters.chunks_per_demand,
                maximum_paths=parameters.maximum_paths,
            )
            evaluations += 1
            if ev.feasible and ev.mean_latency_ms <= best.mean_latency_ms + max(0.05, 5e-4 * best.mean_latency_ms):
                best = ev.copy()
                improved = True
                break
    return best, evaluations


def solve_pa_mip(
    scenario: FormalScenario,
    profile: FormalProfile,
    config: FormalStaticConfig,
    *,
    seed: int,
    parameters: SearchParameters | None = None,
    fixed_replicas: tuple[int, ...] = (2, 2, 2, 2, 2, 2, 2, 2),
) -> FormalStaticSolution:
    parameters = parameters or SearchParameters()
    started = time.perf_counter_ns()
    initial, init_evals = construct_initial_solution(
        scenario, profile, config, parameters, fixed_replicas
    )
    initial.evaluations = init_evals
    initial.objective_trace = [initial.mean_latency_ms]
    if initial.feasible:
        initial.first_feasible_ms = (time.perf_counter_ns() - started) / 1_000_000
    if not initial.feasible or not config.alns:
        initial.runtime_ms = (time.perf_counter_ns() - started) / 1_000_000
        if initial.feasible:
            issues = independently_validate_solution(initial, scenario, profile)
            if issues:
                initial.feasible = False
                initial.reason = "independent_validation:" + ",".join(issues)
        return initial

    rng = np.random.default_rng(seed)
    current = initial.copy()
    best = initial.copy()
    destroy_ops = ["compute_hotspot", "redundant_replica", "random_multi"]
    if config.probability_affinity:
        destroy_ops = ["probability_affinity", "link_congestion", *destroy_ops]
    repair_ops = ["capacity_deficit", "marginal_rebuild"]
    if config.probability_affinity:
        repair_ops = ["dependency_colocation", *repair_ops]

    weights = {name: 1.0 for name in (*destroy_ops, *repair_ops)}
    scores = {name: 0.0 for name in weights}
    calls = {name: 0 for name in weights}
    temperature = max(
        parameters.minimum_temperature_ms,
        parameters.initial_temperature_fraction * initial.mean_latency_ms,
    )
    evaluations = init_evals
    required = np.asarray(fixed_replicas)

    for iteration in range(parameters.iterations):
        if parameters.evaluation_budget is not None and evaluations >= parameters.evaluation_budget:
            break
        destroy_probs = np.asarray([weights[name] for name in destroy_ops], dtype=float)
        destroy_probs /= destroy_probs.sum()
        repair_probs = np.asarray([weights[name] for name in repair_ops], dtype=float)
        repair_probs /= repair_probs.sum()
        destroy_name = str(rng.choice(destroy_ops, p=destroy_probs))
        repair_name = str(rng.choice(repair_ops, p=repair_probs))
        calls[destroy_name] += 1
        calls[repair_name] += 1

        destroyed, _ = _destroy(current, destroy_name, scenario, profile, rng)
        missing_services = {
            int(index) for index in np.flatnonzero(destroyed.sum(axis=0) < required)
        }
        half_limit = max(3, parameters.repair_candidates // 2)
        candidates = _repair_candidates(
            destroyed,
            current,
            repair_name,
            scenario,
            profile,
            config.probability_affinity,
            rng,
            limit=half_limit,
            allowed_services=None if config.adaptive_replicas else missing_services,
        )
        if config.adaptive_replicas:
            demands = service_demands(scenario)
            all_present = all(
                destroyed[:, si].sum() > 0 for si in range(len(SERVICES)) if demands[si] > 1e-12
            )
            if all_present and profile.resource_feasible(
                destroyed, scenario.resource_multiplier, scenario=scenario
            ):
                candidates.append(destroyed)
            # Also allow pure add / colocation from current layout
            candidates.extend(
                _repair_candidates(
                    current.deployment,
                    current,
                    repair_name,
                    scenario,
                    profile,
                    config.probability_affinity,
                    rng,
                    limit=half_limit,
                )
            )
        else:
            candidates = [
                value for value in candidates if np.array_equal(value.sum(axis=0), required)
            ]

        unique: list[np.ndarray] = []
        seen: set[bytes] = set()
        for value in candidates:
            key = value.tobytes()
            if key not in seen:
                seen.add(key)
                unique.append(value)

        best_candidates: list[FormalStaticSolution] = []
        for deployment in unique:
            if (
                parameters.evaluation_budget is not None
                and evaluations >= parameters.evaluation_budget
            ):
                break
            evaluated = evaluate_deployment(
                deployment,
                scenario,
                profile,
                marginal_flow=config.marginal_flow,
                chunks_per_demand=parameters.chunks_per_demand,
                maximum_paths=parameters.maximum_paths,
            )
            evaluations += 1
            if not best_candidates or _better(evaluated, best_candidates[0]):
                best_candidates = [evaluated]
            elif (
                evaluated.feasible
                and best_candidates[0].feasible
                and abs(evaluated.mean_latency_ms - best_candidates[0].mean_latency_ms) <= 1e-6
                and evaluated.instance_count == best_candidates[0].instance_count
            ):
                best_candidates.append(evaluated)

        candidate_solution = (
            best_candidates[int(rng.integers(len(best_candidates)))] if best_candidates else None
        )
        accepted = False
        outcome = "infeasible"
        if candidate_solution and candidate_solution.feasible:
            if _better(candidate_solution, current):
                accepted = True
                outcome = "improved_current"
            else:
                delta = candidate_solution.mean_latency_ms - current.mean_latency_ms
                accepted = rng.random() < math.exp(-max(0.0, delta) / max(temperature, 1e-12))
                outcome = "accepted_worse" if accepted else "rejected"
            if accepted:
                current = candidate_solution
                scores[destroy_name] += 2.0
                scores[repair_name] += 2.0
            if _better(candidate_solution, best):
                best = candidate_solution.copy()
                scores[destroy_name] += 4.0
                scores[repair_name] += 4.0
                outcome = "new_best"

        best.objective_trace.append(best.mean_latency_ms)
        best.operator_trace.append(
            {
                "iteration": iteration,
                "destroy": destroy_name,
                "repair": repair_name,
                "outcome": outcome,
                "best_ms": best.mean_latency_ms,
                "temperature_ms": temperature,
            }
        )
        if config.adaptive_operator_weights and (iteration + 1) % parameters.update_period == 0:
            for name, weight in weights.items():
                if calls[name]:
                    weights[name] = max(
                        parameters.weight_floor,
                        (1.0 - parameters.reaction_factor) * weight
                        + parameters.reaction_factor * scores[name] / calls[name],
                    )
                scores[name] = 0.0
                calls[name] = 0
        temperature = max(parameters.minimum_temperature_ms, temperature * parameters.cooling)

    if parameters.compress_redundant:
        best, evaluations = _compress_redundant_instances(
            best, scenario, profile, config, parameters, evaluations
        )

    best.runtime_ms = (time.perf_counter_ns() - started) / 1_000_000
    best.first_feasible_ms = initial.first_feasible_ms
    best.evaluations = evaluations
    issues = independently_validate_solution(best, scenario, profile)
    if issues:
        best.feasible = False
        best.reason = "independent_validation:" + ",".join(issues)
    return best
