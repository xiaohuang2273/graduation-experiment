from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np

from ..des import (
    CHAIN_BY_CLASS,
    DESStateView,
    GPU_SERVICES,
    NodeHardwareSpec,
    ReconfigAction,
    SERVICE_INDEX,
    SERVICES,
    STAGE_PAYLOAD_BYTES,
    WEIGHTS_MIGRATION_BYTES,
)
from ..orbit import NetworkSnapshot, REQUEST_CLASS_KEYS
from .predictor import JointForecast, OrbitBusinessPredictor

_STAGE_BITS: tuple[float, ...] = tuple(float(b * 8) for b in STAGE_PAYLOAD_BYTES)
_WEIGHTS_BITS: float = float(WEIGHTS_MIGRATION_BYTES * 8)


@dataclass(frozen=True, slots=True)
class MPCConfig:
    horizon_slots: int = 4
    beam_width: int = 4
    max_candidates_per_state: int = 10
    action_penalty_beta: float = 0.85
    net_gain_margin_epsilon: float = 0.35
    min_dwell_time_s: float = 20.0
    max_actions_per_period: int = 1
    control_time_budget_ms: float = 5000.0
    use_incremental_repair: bool = True
    use_net_gain_trigger: bool = True
    use_cost_awareness: bool = True
    cached_weights: bool = True
    seed: int = 0


@dataclass(slots=True)
class _RolloutState:
    ready: dict[tuple[str, str], int]
    warm: list[tuple[float, str, str, str | None]]  # (ready_at_offset_s, node, svc, migrate_src_node)
    pool_q: dict[tuple[str, str], float]  # requests waiting in compute pool
    link_q_bits: dict[tuple[str, str], float]  # bits waiting on directed link
    battery_j: dict[str, float]
    cum_stay: float = 0.0
    cum_action_cost: float = 0.0
    energy_violated: bool = False
    actions: list[tuple[ReconfigAction, ...]] = field(default_factory=list)
    pool_deficits: dict[tuple[str, str], float] = field(default_factory=dict)
    link_congestion: dict[tuple[str, str], float] = field(default_factory=dict)
    min_soc_by_node: dict[str, float] = field(default_factory=dict)


def _clone_rollout(st: _RolloutState) -> _RolloutState:
    return _RolloutState(
        ready=dict(st.ready),
        warm=list(st.warm),
        pool_q=dict(st.pool_q),
        link_q_bits=dict(st.link_q_bits),
        battery_j=dict(st.battery_j),
        cum_stay=st.cum_stay,
        cum_action_cost=st.cum_action_cost,
        energy_violated=st.energy_violated,
        actions=list(st.actions),
        pool_deficits=dict(st.pool_deficits),
        link_congestion=dict(st.link_congestion),
        min_soc_by_node=dict(st.min_soc_by_node),
    )


def _effective_pool_rate_rps(
    node: str,
    svc: str,
    ready: dict[tuple[str, str], int],
    hardware: dict[str, NodeHardwareSpec],
) -> float:
    cnt = ready.get((node, svc), 0)
    if cnt <= 0:
        return 0.0
    hw = hardware[node]
    single_rps = 1000.0 / max(hw.service_mean_ms[svc], 0.1)
    if svc in GPU_SERVICES and hw.gpu_quota > 0.0:
        gpu_cnt = sum(ready.get((node, d), 0) for d in GPU_SERVICES)
        if gpu_cnt <= 0:
            return 0.0
        scale_idx = min(gpu_cnt, len(hw.gpu_shared_scaling) - 1)
        total_cap = single_rps * hw.gpu_shared_scaling[scale_idx]
        return total_cap * (cnt / gpu_cnt)
    return cnt * single_rps


def _check_node_add_feasible(
    node: str,
    svc: str,
    ready: dict[tuple[str, str], int],
    warm: list[tuple[float, str, str, str | None]],
    hardware: dict[str, NodeHardwareSpec],
) -> bool:
    hw = hardware[node]
    if svc not in hw.compatible_services:
        return False
    cpu = hw.instance_cpu[svc]
    gpu = hw.instance_gpu[svc]
    mem = hw.instance_memory_gib[svc] * 1.15
    vram = hw.instance_vram_gib[svc] * 1.15
    stor = hw.instance_storage_gib[svc]
    peak_p = hw.base_power_w + hw.instance_busy_power_w[svc]
    for s in SERVICES:
        c = ready.get((node, s), 0)
        if c > 0:
            cpu += c * hw.instance_cpu[s]
            gpu += c * hw.instance_gpu[s]
            mem += c * hw.instance_memory_gib[s]
            vram += c * hw.instance_vram_gib[s]
            stor += c * hw.instance_storage_gib[s]
            peak_p += c * hw.instance_busy_power_w[s]
    for _, wn, ws, _ in warm:
        if wn == node:
            cpu += hw.instance_cpu[ws]
            gpu += hw.instance_gpu[ws]
            mem += hw.instance_memory_gib[ws] * 1.15
            vram += hw.instance_vram_gib[ws] * 1.15
            stor += hw.instance_storage_gib[ws]
            peak_p += hw.instance_busy_power_w[ws]
    return (
        cpu <= hw.cpu_cores + 1e-9
        and gpu <= hw.gpu_quota + 1e-9
        and mem <= hw.memory_gib + 1e-9
        and vram <= hw.vram_gib + 1e-9
        and stor <= hw.storage_gib + 1e-9
        and peak_p <= hw.max_power_w + 1e-9
    )


def _step_rollout_slot(
    st: _RolloutState,
    action_bundle: tuple[ReconfigAction, ...],
    slot_offset: int,
    forecast: JointForecast,
    hardware: dict[str, NodeHardwareSpec],
    config: MPCConfig,
) -> tuple[_RolloutState, bool]:
    """Advance rollout state by 1 predicted slot with ordered action bundle (Table 4.1)."""
    nxt = _clone_rollout(st)
    snap = forecast.predicted_snapshots[min(slot_offset, len(forecast.predicted_snapshots) - 1)]
    nodes = snap.nodes
    dt = forecast.slot_duration_s
    t_slot_start = slot_offset * dt
    t_slot_end = (slot_offset + 1) * dt

    # 1. Apply each action in ordered bundle, verifying EVERY intermediate state is safe (Table 4.1)
    cfg_bits_edges: dict[tuple[str, str], float] = {}
    action_cost = 0.0
    for action in action_bundle:
        if action.kind == "hold":
            continue
        if action.kind == "add" and action.target_node is not None:
            if not _check_node_add_feasible(action.target_node, action.service, nxt.ready, nxt.warm, hardware):
                return nxt, False
            hw = hardware[action.target_node]
            tx_s = 0.0
            if not action.cached and action.service in GPU_SERVICES:
                best_bw = 0.0
                best_edges: tuple[tuple[str, str], ...] = ()
                for donor in nodes:
                    if donor != action.target_node and snap.reachability.get((donor, action.target_node), False):
                        bw = snap.path_bottleneck_mbps(donor, action.target_node)
                        if bw > best_bw:
                            best_bw = bw
                            best_edges = snap.path_edges(donor, action.target_node)
                if best_bw > 0.0:
                    tx_s = _WEIGHTS_BITS / (best_bw * 1_000_000.0)
                    for edge in best_edges:
                        cfg_bits_edges[edge] = cfg_bits_edges.get(edge, 0.0) + _WEIGHTS_BITS
            ready_delay = (hw.warm_ready_s if action.cached else hw.cold_ready_s) + tx_s
            nxt.warm.append((t_slot_start + ready_delay, action.target_node, action.service, None))
            action_cost += 0.8 + (0.5 if not action.cached else 0.0)
        elif action.kind == "remove" and action.source_node is not None:
            if nxt.ready.get((action.source_node, action.service), 0) <= 0:
                return nxt, False
            global_cnt = sum(nxt.ready.get((n, action.service), 0) for n in nodes)
            if global_cnt <= 1 and not action.emergency:
                return nxt, False
            nxt.ready[(action.source_node, action.service)] -= 1
            action_cost += 0.4
        elif action.kind == "migrate" and action.source_node is not None and action.target_node is not None:
            if nxt.ready.get((action.source_node, action.service), 0) <= 0:
                return nxt, False
            if not _check_node_add_feasible(action.target_node, action.service, nxt.ready, nxt.warm, hardware):
                return nxt, False
            hw = hardware[action.target_node]
            tx_s = 0.0
            if not action.cached and action.service in GPU_SERVICES:
                if snap.reachability.get((action.source_node, action.target_node), False):
                    bw = snap.path_bottleneck_mbps(action.source_node, action.target_node)
                    if bw > 0.0:
                        tx_s = _WEIGHTS_BITS / (bw * 1_000_000.0)
                        for edge in snap.path_edges(action.source_node, action.target_node):
                            cfg_bits_edges[edge] = cfg_bits_edges.get(edge, 0.0) + _WEIGHTS_BITS
            ready_delay = (hw.warm_ready_s if action.cached else hw.cold_ready_s) + tx_s
            nxt.warm.append(
                (t_slot_start + ready_delay, action.target_node, action.service, action.source_node)
            )
            action_cost += 1.0 + (0.6 if not action.cached else 0.0)

    nxt.actions.append(action_bundle)
    if config.use_cost_awareness:
        nxt.cum_action_cost += action_cost

    # 2. Compute effective average capacity over [t_slot_start, t_slot_end] accounting for warm readiness!
    remaining_warm: list[tuple[float, str, str, str | None]] = []
    # Track fractional slot availability for instances that become ready mid-slot
    eff_ready = {k: float(v) for k, v in nxt.ready.items()}
    for ready_at, wnode, wsvc, mig_src in nxt.warm:
        if ready_at <= t_slot_end:
            frac_ready = max(0.0, min(1.0, (t_slot_end - max(t_slot_start, ready_at)) / max(dt, 1e-9)))
            eff_ready[(wnode, wsvc)] = eff_ready.get((wnode, wsvc), 0.0) + frac_ready
            nxt.ready[(wnode, wsvc)] = nxt.ready.get((wnode, wsvc), 0) + 1
            if mig_src is not None and nxt.ready.get((mig_src, wsvc), 0) > 0:
                eff_ready[(mig_src, wsvc)] = max(0.0, eff_ready.get((mig_src, wsvc), 0.0) - frac_ready)
                nxt.ready[(mig_src, wsvc)] -= 1
        else:
            remaining_warm.append((ready_at, wnode, wsvc, mig_src))
    nxt.warm = remaining_warm

    # 3. Route predicted class demand using fast-dispatch approximation (Eq. 4.13)
    pool_arrival_rps: dict[tuple[str, str], float] = {(n, s): 0.0 for n in nodes for s in SERVICES}
    link_biz_bits: dict[tuple[str, str], float] = {}
    in_flight_stay = 0.0

    # Precompute effective pool rates
    pool_cap_rps: dict[tuple[str, str], float] = {}
    for n in nodes:
        for s in SERVICES:
            cnt_f = eff_ready.get((n, s), 0.0)
            if cnt_f <= 1e-9:
                pool_cap_rps[(n, s)] = 0.0
                continue
            hw = hardware[n]
            single_rps = 1000.0 / max(hw.service_mean_ms[s], 0.1)
            if s in GPU_SERVICES and hw.gpu_quota > 0.0:
                gpu_f = sum(eff_ready.get((n, d), 0.0) for d in GPU_SERVICES)
                idx = min(max(1, int(round(gpu_f))), len(hw.gpu_shared_scaling) - 1)
                pool_cap_rps[(n, s)] = single_rps * hw.gpu_shared_scaling[idx] * (cnt_f / max(gpu_f, 1e-9))
            else:
                pool_cap_rps[(n, s)] = cnt_f * single_rps

    rates_j = forecast.predicted_class_rates[min(slot_offset, forecast.horizon_slots - 1)]
    for src_i, src in enumerate(nodes):
        for ci, ckey in enumerate(REQUEST_CLASS_KEYS):
            rate = float(rates_j[src_i, ci])
            if rate <= 1e-9:
                continue
            chain = CHAIN_BY_CLASS[ckey]
            prev = src
            chain_latency_s = 0.0
            for stage_i, svc in enumerate(chain):
                best_n: str | None = None
                best_cost = float("inf")
                for cand in nodes:
                    cap = pool_cap_rps[(cand, svc)]
                    if cap <= 1e-9:
                        continue
                    if not snap.reachability.get((prev, cand), False):
                        continue
                    edges = snap.path_edges(prev, cand)
                    t_tx = 0.0
                    for edge in edges:
                        lk = snap.links[edge]
                        bps = max(lk.bandwidth_mbps * 1_000_000.0, 1.0)
                        t_tx += (nxt.link_q_bits.get(edge, 0.0) + _STAGE_BITS[stage_i]) / bps + lk.propagation_ms / 1000.0
                    q_wait = (nxt.pool_q.get((cand, svc), 0.0) + pool_arrival_rps[(cand, svc)] * dt * 0.25) / cap
                    exe_s = 1.0 / max(1000.0 / max(hardware[cand].service_mean_ms[svc], 0.1), 1e-6)
                    # Add lightweight return estimate at stage 3
                    ret_s = 0.0
                    if stage_i == 3 and cand != src:
                        if snap.reachability.get((cand, src), False):
                            ret_edges = snap.path_edges(cand, src)
                            for edge in ret_edges:
                                lk = snap.links[edge]
                                ret_s += _STAGE_BITS[4] / max(lk.bandwidth_mbps * 1_000_000.0, 1.0) + lk.propagation_ms / 1000.0
                        else:
                            ret_s = 30.0
                    score = t_tx + q_wait + exe_s + ret_s
                    if score < best_cost:
                        best_cost = score
                        best_n = cand
                if best_n is None:
                    # Unreachable/unserved stage causes heavy backlog penalty
                    chain_latency_s += dt
                    break
                pool_arrival_rps[(best_n, svc)] += rate
                if prev != best_n:
                    for edge in snap.path_edges(prev, best_n):
                        link_biz_bits[edge] = link_biz_bits.get(edge, 0.0) + rate * dt * _STAGE_BITS[stage_i]
                chain_latency_s += best_cost
                prev = best_n
            # Return H -> src
            if prev != src and snap.reachability.get((prev, src), False):
                for edge in snap.path_edges(prev, src):
                    link_biz_bits[edge] = link_biz_bits.get(edge, 0.0) + rate * dt * _STAGE_BITS[4]
            # Expected in-flight stay time contribution during this slot (Little's law: rate * dt * lat)
            in_flight_stay += rate * dt * min(chain_latency_s, dt)

    # 4. Advance compute pool queues and accumulate stay time
    pool_backlog_stay = 0.0
    for key in pool_arrival_rps:
        q0 = nxt.pool_q.get(key, 0.0)
        arr = pool_arrival_rps[key]
        cap = pool_cap_rps[key]
        gap = arr - cap
        nxt.pool_deficits[key] = max(nxt.pool_deficits.get(key, -1e9), gap)
        q1 = max(0.0, q0 + dt * gap)
        nxt.pool_q[key] = q1
        pool_backlog_stay += 0.5 * (q0 + q1) * dt

    # 5. Advance directed link queues (sharing bandwidth between biz and cfg migration traffic!)
    link_backlog_stay = 0.0
    for edge, lk in snap.links.items():
        l0 = nxt.link_q_bits.get(edge, 0.0)
        add_bits = link_biz_bits.get(edge, 0.0) + cfg_bits_edges.get(edge, 0.0)
        cap_bits = (lk.bandwidth_mbps * 1_000_000.0 * dt) if lk.available else 0.0
        l1 = max(0.0, l0 + add_bits - cap_bits)
        nxt.link_q_bits[edge] = l1
        if cap_bits > 0.0:
            util = (l0 + add_bits) / cap_bits
        else:
            util = 2.0 if (l0 + add_bits) > 0.0 else 0.0
        nxt.link_congestion[edge] = max(nxt.link_congestion.get(edge, 0.0), util)
        # Convert queued bits into equivalent request*seconds stay time (~10 MiB average payload)
        mean_req_bits = 10.0 * 1024 * 1024 * 8.0
        link_backlog_stay += 0.5 * (l0 + l1) / mean_req_bits * dt

    # 6. Update battery SOC per satellite (Eq. 2.22-2.23)
    solar_j = forecast.predicted_solar_w[min(slot_offset, forecast.horizon_slots - 1)]
    for ni, node in enumerate(nodes):
        hw = hardware[node]
        p_total = hw.base_power_w
        for svc in SERVICES:
            cnt = eff_ready.get((node, svc), 0.0)
            if cnt <= 0.0:
                continue
            cap = max(pool_cap_rps[(node, svc)], 1e-6)
            util = min(1.0, pool_arrival_rps[(node, svc)] / cap)
            p_total += cnt * (
                hw.instance_idle_power_w[svc]
                + util * (hw.instance_busy_power_w[svc] - hw.instance_idle_power_w[svc])
            )
        p_in = float(solar_j[ni])
        e_next = min(hw.battery_capacity_j, nxt.battery_j[node] + dt * (p_in - p_total))
        nxt.battery_j[node] = e_next
        soc = e_next / max(hw.battery_capacity_j, 1e-9)
        nxt.min_soc_by_node[node] = min(nxt.min_soc_by_node.get(node, 1.0), soc)
        if e_next < hw.battery_min_j - 1e-6:
            nxt.energy_violated = True

    nxt.cum_stay += in_flight_stay + pool_backlog_stay + link_backlog_stay
    return nxt, True


def _terminal_residual_cost(
    st: _RolloutState,
    hardware: dict[str, NodeHardwareSpec],
    nodes: tuple[str, ...],
) -> float:
    """Thesis Eq. (4.9): conservative terminal remaining stay-time penalty."""
    term = 0.0
    for (node, svc), q_val in st.pool_q.items():
        if q_val <= 1e-6:
            continue
        cap = _effective_pool_rate_rps(node, svc, st.ready, hardware)
        if cap > 1e-6:
            term += (q_val * q_val) / (2.0 * cap) + q_val / cap
        else:
            term += q_val * 30.0
    mean_req_bits = 10.0 * 1024 * 1024 * 8.0
    for edge, bits in st.link_q_bits.items():
        if bits > 1e3:
            term += (bits / mean_req_bits) * 4.0
    if st.energy_violated:
        term += 1e5
    return term


class DualTimescaleMPCController:
    """Thesis §4.4: Orbit- & Business-Aware Dual-Timescale MPC + Incremental Repair."""

    def __init__(
        self,
        predictor: OrbitBusinessPredictor,
        *,
        config: MPCConfig | None = None,
    ) -> None:
        self.predictor = predictor
        self.config = config or MPCConfig()
        self.rng = np.random.default_rng(self.config.seed + 31337)
        self.decision_times_ms: list[float] = []
        self.timeout_count: int = 0
        self.total_candidates_evaluated: int = 0
        self.triggered_actions: int = 0

    def _build_initial_rollout(self, state: DESStateView) -> _RolloutState:
        warm_list: list[tuple[float, str, str, str | None]] = []
        # Approximate currently warming instances as ready in half a warm period
        for (node, svc), cnt in state.warm_counts.items():
            if cnt > 0:
                hw = state.hardware[node]
                for _ in range(cnt):
                    warm_list.append((0.5 * hw.warm_ready_s, node, svc, None))
        return _RolloutState(
            ready=dict(state.ready_counts),
            warm=warm_list,
            pool_q={k: float(v) for k, v in state.pool_backlog.items()},
            link_q_bits=dict(state.link_backlog_bits),
            battery_j=dict(state.battery_j),
            min_soc_by_node={
                n: state.battery_j[n] / max(state.hardware[n].battery_capacity_j, 1e-9)
                for n in state.snapshot.nodes
            },
        )

    def _generate_candidates(
        self,
        st: _RolloutState,
        hold_ref: _RolloutState,
        state: DESStateView,
        forecast: JointForecast,
        *,
        emergency_mode: bool,
    ) -> list[tuple[ReconfigAction, ...]]:
        nodes = state.snapshot.nodes
        hw = state.hardware
        actions: list[tuple[ReconfigAction, ...]] = [(ReconfigAction(kind="hold"),)]
        seen: set[tuple[Any, ...]] = {(actions[0][0].key(),)}
        cached = self.config.cached_weights

        def _add_bundle(bundle: tuple[ReconfigAction, ...]) -> None:
            k = tuple(a.key() for a in bundle)
            if k not in seen:
                seen.add(k)
                actions.append(bundle)

        def _add_act(act: ReconfigAction) -> None:
            _add_bundle((act,))

        def _dwell_ok(node: str, svc: str) -> bool:
            if emergency_mode:
                return True
            last_t = state.instance_last_change_s.get((node, svc), -1e9)
            return (state.now_s - last_t) >= self.config.min_dwell_time_s

        if not self.config.use_incremental_repair:
            # D-A3 (w/o IR): uniform sampling from full feasible action space under same budget
            all_acts: list[ReconfigAction] = []
            for svc in SERVICES:
                for dst in nodes:
                    if _check_node_add_feasible(dst, svc, st.ready, st.warm, hw):
                        all_acts.append(ReconfigAction("add", svc, target_node=dst, cached=cached, emergency=emergency_mode))
                    if st.ready.get((dst, svc), 0) > 0 and _dwell_ok(dst, svc):
                        all_acts.append(ReconfigAction("remove", svc, source_node=dst, emergency=emergency_mode))
                        for target in nodes:
                            if target != dst and _check_node_add_feasible(target, svc, st.ready, st.warm, hw):
                                all_acts.append(
                                    ReconfigAction("migrate", svc, source_node=dst, target_node=target, cached=cached, emergency=emergency_mode)
                                )
            self.rng.shuffle(all_acts)
            for act in all_acts[: self.config.max_candidates_per_state]:
                _add_act(act)
            return actions

        # 1. Energy safety repair candidates (shed load from low-SOC nodes to sunlit nodes)
        for node in nodes:
            soc = hold_ref.min_soc_by_node.get(node, 1.0)
            if soc < 0.28:
                sunlit = sorted(
                    [n for n in nodes if n != node],
                    key=lambda n: -hold_ref.min_soc_by_node.get(n, 0.0),
                )
                hosted = [svc for svc in SERVICES if st.ready.get((node, svc), 0) > 0]
                for svc in sorted(hosted, key=lambda s: -hw[node].instance_busy_power_w[s])[:3]:
                    if _dwell_ok(node, svc):
                        _add_act(ReconfigAction("remove", svc, source_node=node, emergency=True))
                        for dst in sunlit[:2]:
                            if _check_node_add_feasible(dst, svc, st.ready, st.warm, hw):
                                _add_act(
                                    ReconfigAction("migrate", svc, source_node=node, target_node=dst, cached=cached, emergency=True)
                                )

        # 2. Local Joint Sub-Chain Adjustment (Thesis Table 4.1: 局部联合调整)
        # When an outbound ISL link is heavily congested or broken, single-service adds cannot relieve
        # cross-link traffic; propose ordered joint localization of the source's top missing chain!
        congested_edges = sorted(hold_ref.link_congestion.items(), key=lambda item: -item[1])
        pred_rates_mean = forecast.predicted_class_rates.mean(axis=0)  # shape (N, 8)
        visited_src: set[str] = set()
        for (src, dst), util in congested_edges[:4]:
            if util < 0.45 or src in visited_src:
                continue
            visited_src.add(src)
            src_i = nodes.index(src)
            # Find top predicted request class on congested source satellite src
            top_classes = np.argsort(-pred_rates_mean[src_i])[:2]
            for ci in top_classes:
                if pred_rates_mean[src_i, int(ci)] <= 1e-6:
                    continue
                chain = CHAIN_BY_CLASS[REQUEST_CLASS_KEYS[int(ci)]]
                # Build ordered safe local chain bundle for missing stages on src
                bundle: list[ReconfigAction] = []
                sim_ready = dict(st.ready)
                sim_warm = list(st.warm)
                for svc in chain:
                    if sim_ready.get((src, svc), 0) == 0:
                        if not _check_node_add_feasible(src, svc, sim_ready, sim_warm, hw):
                            # Ordered safe swap: remove an idle redundant replica on src first (Table 4.1)
                            for idle_s in SERVICES:
                                if (
                                    idle_s not in chain
                                    and sim_ready.get((src, idle_s), 0) > 0
                                    and sum(sim_ready.get((u, idle_s), 0) for u in nodes) > 1
                                    and _dwell_ok(src, idle_s)
                                ):
                                    bundle.append(
                                        ReconfigAction("remove", idle_s, source_node=src, emergency=emergency_mode)
                                    )
                                    sim_ready[(src, idle_s)] -= 1
                                    if _check_node_add_feasible(src, svc, sim_ready, sim_warm, hw):
                                        break
                        if _check_node_add_feasible(src, svc, sim_ready, sim_warm, hw):
                            bundle.append(
                                ReconfigAction("add", svc, target_node=src, cached=cached, emergency=emergency_mode)
                            )
                            sim_warm.append((0.0, src, svc, None))
                if bundle:
                    _add_bundle(tuple(bundle))
                # Also propose deploying (D-G + H) together on a less-congested GPU neighbor (e.g. S3)
                det_svc = chain[2]
                for cand_n in sorted(nodes, key=lambda n: hw[n].service_mean_ms[det_svc]):
                    if cand_n == dst:
                        continue
                    pair_bundle: list[ReconfigAction] = []
                    pr = dict(st.ready)
                    pw = list(st.warm)
                    for svc in (det_svc, "H"):
                        if pr.get((cand_n, svc), 0) == 0 and _check_node_add_feasible(cand_n, svc, pr, pw, hw):
                            pair_bundle.append(
                                ReconfigAction("add", svc, target_node=cand_n, cached=cached, emergency=emergency_mode)
                            )
                            pw.append((0.0, cand_n, svc, None))
                    if pair_bundle:
                        _add_bundle(tuple(pair_bundle))
                        break

        # 3. Compute hotspot candidates (ranked by predicted capacity gap g_{v,m})
        hot_pools = sorted(hold_ref.pool_deficits.items(), key=lambda item: -item[1])
        for (hot_node, hot_svc), gap in hot_pools[:4]:
            if gap <= -0.15 and hold_ref.pool_q.get((hot_node, hot_svc), 0.0) <= 0.5:
                continue
            ranked_targets = sorted(
                nodes,
                key=lambda n: (0 if n == hot_node else 1, hw[n].service_mean_ms[hot_svc]),
            )
            for dst in ranked_targets[:2]:
                if _check_node_add_feasible(dst, hot_svc, st.ready, st.warm, hw):
                    _add_act(ReconfigAction("add", hot_svc, target_node=dst, cached=cached, emergency=emergency_mode))
                    donors = [
                        (hold_ref.pool_deficits.get((u, hot_svc), 0.0), u)
                        for u in nodes
                        if u != dst and st.ready.get((u, hot_svc), 0) > 0 and _dwell_ok(u, hot_svc)
                    ]
                    donors.sort()
                    if donors:
                        _add_act(
                            ReconfigAction("migrate", hot_svc, source_node=donors[0][1], target_node=dst, cached=cached, emergency=emergency_mode)
                        )

        # 4. Redundant idle replica removal (frees power & resources)
        idle_pools = [
            (hold_ref.pool_deficits.get((n, s), 0.0), n, s)
            for n in nodes
            for s in SERVICES
            if st.ready.get((n, s), 0) > 0
            and sum(st.ready.get((u, s), 0) for u in nodes) > 1
            and hold_ref.pool_q.get((n, s), 0.0) < 0.1
            and _dwell_ok(n, s)
        ]
        idle_pools.sort()
        for _, n, s in idle_pools[:2]:
            _add_act(ReconfigAction("remove", s, source_node=n, emergency=emergency_mode))

        return actions[: self.config.max_candidates_per_state + 1]

    def __call__(self, state: DESStateView) -> list[ReconfigAction]:
        t0 = time.perf_counter_ns()
        forecast = self.predictor.forecast(state)
        nodes = state.snapshot.nodes
        hw = state.hardware
        root = self._build_initial_rollout(state)
        horizon = min(self.config.horizon_slots, forecast.horizon_slots)

        # 1. Evaluate Hold + Fast Dispatch baseline across full horizon H_p
        hold_state = root
        for j in range(horizon):
            hold_state, _ = _step_rollout_slot(
                hold_state, (ReconfigAction("hold"),), j, forecast, hw, self.config
            )
        j_hold = hold_state.cum_stay + _terminal_residual_cost(hold_state, hw, nodes)
        emergency_needed = hold_state.energy_violated

        # 2. Finite-width Beam Search (B_s) across horizon H_p
        beam: list[_RolloutState] = [root]
        evaluated = 1
        timed_out = False

        for j in range(horizon):
            next_beam: list[tuple[float, _RolloutState]] = []
            seen_sig: set[tuple[Any, ...]] = set()
            for st in beam:
                elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                if elapsed_ms >= self.config.control_time_budget_ms:
                    timed_out = True
                    break
                if j <= 1:
                    cands = self._generate_candidates(
                        st, hold_state, state, forecast, emergency_mode=emergency_needed
                    )
                else:
                    cands = [(ReconfigAction("hold"),)]
                for bundle in cands:
                    nxt, ok = _step_rollout_slot(st, bundle, j, forecast, hw, self.config)
                    evaluated += 1
                    if not ok:
                        continue
                    sig = (
                        tuple(sorted((k, v) for k, v in nxt.ready.items() if v > 0)),
                        len(nxt.warm),
                        round(sum(nxt.pool_q.values()), 1),
                    )
                    score = (
                        nxt.cum_stay
                        + _terminal_residual_cost(nxt, hw, nodes)
                        + (self.config.action_penalty_beta * nxt.cum_action_cost if self.config.use_cost_awareness else 0.0)
                    )
                    if sig not in seen_sig:
                        seen_sig.add(sig)
                        next_beam.append((score, nxt))
            if timed_out or not next_beam:
                break
            next_beam.sort(key=lambda item: item[0])
            beam = [item[1] for item in next_beam[: max(1, self.config.beam_width)]]

        self.total_candidates_evaluated += evaluated
        decision_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self.decision_times_ms.append(decision_ms)
        if timed_out:
            self.timeout_count += 1

        if not beam:
            return [ReconfigAction("hold")]

        best_score = float("inf")
        best_state: _RolloutState | None = None
        for st in beam:
            if st.energy_violated and not emergency_needed:
                continue
            sc = (
                st.cum_stay
                + _terminal_residual_cost(st, hw, nodes)
                + (self.config.action_penalty_beta * st.cum_action_cost if self.config.use_cost_awareness else 0.0)
            )
            if sc < best_score:
                best_score = sc
                best_state = st

        if best_state is None or not best_state.actions:
            return [ReconfigAction("hold")]

        first_bundle = best_state.actions[0]
        if all(a.kind == "hold" for a in first_bundle):
            return [ReconfigAction("hold")]

        # 3. Net Gain Trigger (Thesis Eq. 4.12): G_k = J_hold - J_cand > epsilon_k
        net_gain = j_hold - best_score
        margin = self.config.net_gain_margin_epsilon if self.config.use_net_gain_trigger else 0.0
        if emergency_needed and not best_state.energy_violated:
            self.triggered_actions += len(first_bundle)
            return list(first_bundle)
        if net_gain > margin:
            self.triggered_actions += len(first_bundle)
            return list(first_bundle)
        return [ReconfigAction("hold")]
