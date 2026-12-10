from __future__ import annotations

import math
import time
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
)
from ..orbit import REQUEST_CLASS_KEYS
from .mpc import _check_node_add_feasible, _effective_pool_rate_rps


# ---------------------------------------------------------------------------
# Auxiliary Reference 1: Hold (static deployment + online fast dispatcher only)
# ---------------------------------------------------------------------------
class HoldController:
    """Auxiliary reference D-R1: keeps initial deployment unchanged."""

    def __init__(self) -> None:
        self.decision_times_ms: list[float] = []
        self.triggered_actions: int = 0

    def __call__(self, state: DESStateView) -> list[ReconfigAction]:
        self.decision_times_ms.append(0.01)
        return [ReconfigAction("hold")]


# ---------------------------------------------------------------------------
# Auxiliary Reference 2: Reactive Threshold (immediate local repair on backlog)
# ---------------------------------------------------------------------------
class ReactiveThresholdController:
    """Auxiliary reference D-R2: reacts immediately whenever current pool backlog crosses threshold."""

    def __init__(
        self,
        *,
        backlog_high: int = 3,
        cached_weights: bool = True,
        min_dwell_time_s: float = 10.0,
    ) -> None:
        self.backlog_high = backlog_high
        self.cached_weights = cached_weights
        self.min_dwell_time_s = min_dwell_time_s
        self.decision_times_ms: list[float] = []
        self.triggered_actions: int = 0

    def __call__(self, state: DESStateView) -> list[ReconfigAction]:
        t0 = time.perf_counter_ns()
        nodes = state.snapshot.nodes
        hw = state.hardware
        warm_dummy: list[tuple[float, str, str, str | None]] = []
        # Find highest currently queued pool
        hot = sorted(state.pool_backlog.items(), key=lambda item: -item[1])
        action = ReconfigAction("hold")
        if hot and hot[0][1] >= self.backlog_high:
            (hot_node, hot_svc), _ = hot[0]
            if _check_node_add_feasible(hot_node, hot_svc, state.ready_counts, warm_dummy, hw):
                action = ReconfigAction(
                    "add", hot_svc, target_node=hot_node, cached=self.cached_weights
                )
            else:
                # Try migrating an idle replica of hot_svc onto hot_node or adding on a fast neighbor
                for dst in sorted(nodes, key=lambda n: hw[n].service_mean_ms[hot_svc]):
                    if _check_node_add_feasible(dst, hot_svc, state.ready_counts, warm_dummy, hw):
                        action = ReconfigAction(
                            "add", hot_svc, target_node=dst, cached=self.cached_weights
                        )
                        break
        if action.kind != "hold":
            self.triggered_actions += 1
        self.decision_times_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        return [action]


# ---------------------------------------------------------------------------
# Dynamic Academic Baseline 1: SC-LG (Li et al., IEEE IoTJ 2022)
# Lyapunov Optimization + Gibbs Sampling for Online Satellite Service Placement
# ---------------------------------------------------------------------------
class SCLGController:
    """SC-LG (Li et al., 2022): Lyapunov virtual-queue drift + Gibbs sampling (no future forecast)."""

    def __init__(
        self,
        *,
        lyapunov_v: float = 6.0,
        gibbs_temperature: float = 1.2,
        samples_per_step: int = 12,
        cached_weights: bool = True,
        min_dwell_time_s: float = 15.0,
        seed: int = 0,
    ) -> None:
        self.lyapunov_v = lyapunov_v
        self.gibbs_temperature = gibbs_temperature
        self.samples_per_step = samples_per_step
        self.cached_weights = cached_weights
        self.min_dwell_time_s = min_dwell_time_s
        self.rng = np.random.default_rng(seed + 1117)
        self.virtual_energy_queue: dict[str, float] = {}
        self.decision_times_ms: list[float] = []
        self.triggered_actions: int = 0

    def _lyapunov_energy(
        self,
        ready: dict[tuple[str, str], int],
        state: DESStateView,
        action_cost: float,
    ) -> float:
        """Instantaneous drift-plus-penalty objective using ONLY current observed queues/SOC."""
        nodes = state.snapshot.nodes
        hw = state.hardware
        snap = state.snapshot
        # Queue backlog drift term: sum Q_{v,m} * max(0, q_pressure - M_{v,m})
        drift = 0.0
        for (n, s), q_val in state.pool_backlog.items():
            cap = _effective_pool_rate_rps(n, s, ready, hw)
            if q_val > 0:
                drift += q_val * (1.0 / max(cap, 0.25))
        # Link backlog coverage penalty (encourage local placement where links are congested)
        for (src, dst), bits in state.link_backlog_bits.items():
            if bits > 1e5:
                local_svcs = sum(ready.get((src, s), 0) for s in SERVICES)
                drift += (bits / (10.0 * 1024 * 1024 * 8.0)) / max(1.0, local_svcs)
        # Virtual energy queue penalty for low-SOC nodes
        energy_term = 0.0
        for n in nodes:
            vq = self.virtual_energy_queue.get(n, 0.0)
            p_inst = sum(
                ready.get((n, s), 0) * hw[n].instance_busy_power_w[s] for s in SERVICES
            )
            energy_term += vq * p_inst * 0.02
        return drift + energy_term + self.lyapunov_v * action_cost

    def __call__(self, state: DESStateView) -> list[ReconfigAction]:
        t0 = time.perf_counter_ns()
        nodes = state.snapshot.nodes
        hw = state.hardware
        warm_dummy: list[tuple[float, str, str, str | None]] = []

        # Update virtual energy queues Z_v(t+1) = max(0, Z_v(t) + (E_min_margin - E_v(t)))
        for n in nodes:
            soc = state.battery_j[n] / max(hw[n].battery_capacity_j, 1e-9)
            deficit = max(0.0, 0.35 - soc) * 10.0
            self.virtual_energy_queue[n] = max(0.0, self.virtual_energy_queue.get(n, 0.0) * 0.85 + deficit)

        base_e = self._lyapunov_energy(state.ready_counts, state, 0.0)
        candidates: list[tuple[ReconfigAction, float]] = [(ReconfigAction("hold"), base_e)]

        for _ in range(self.samples_per_step):
            svc = SERVICES[int(self.rng.integers(len(SERVICES)))]
            kind_pick = float(self.rng.random())
            if kind_pick < 0.45:
                dst = nodes[int(self.rng.integers(len(nodes)))]
                if _check_node_add_feasible(dst, svc, state.ready_counts, warm_dummy, hw):
                    trial = dict(state.ready_counts)
                    trial[(dst, svc)] = trial.get((dst, svc), 0) + 1
                    act = ReconfigAction("add", svc, target_node=dst, cached=self.cached_weights)
                    candidates.append((act, self._lyapunov_energy(trial, state, 0.8)))
            elif kind_pick < 0.80:
                hosted = [n for n in nodes if state.ready_counts.get((n, svc), 0) > 0]
                if hosted:
                    src = hosted[int(self.rng.integers(len(hosted)))]
                    dst = nodes[int(self.rng.integers(len(nodes)))]
                    if (
                        dst != src
                        and (state.now_s - state.instance_last_change_s.get((src, svc), -1e9)) >= self.min_dwell_time_s
                        and _check_node_add_feasible(dst, svc, state.ready_counts, warm_dummy, hw)
                    ):
                        trial = dict(state.ready_counts)
                        trial[(src, svc)] -= 1
                        trial[(dst, svc)] = trial.get((dst, svc), 0) + 1
                        act = ReconfigAction(
                            "migrate", svc, source_node=src, target_node=dst, cached=self.cached_weights
                        )
                        candidates.append((act, self._lyapunov_energy(trial, state, 1.1)))
            else:
                hosted = [n for n in nodes if state.ready_counts.get((n, svc), 0) > 0]
                if sum(state.ready_counts.get((n, svc), 0) for n in nodes) > 1 and hosted:
                    src = hosted[int(self.rng.integers(len(hosted)))]
                    if (state.now_s - state.instance_last_change_s.get((src, svc), -1e9)) >= self.min_dwell_time_s:
                        trial = dict(state.ready_counts)
                        trial[(src, svc)] -= 1
                        act = ReconfigAction("remove", svc, source_node=src)
                        candidates.append((act, self._lyapunov_energy(trial, state, 0.3)))

        # Gibbs Boltzmann distribution P(a) ~ exp(-E(a) / T)
        energies = np.asarray([e for _, e in candidates], dtype=float)
        shifted = -(energies - float(energies.min())) / max(self.gibbs_temperature, 1e-6)
        weights = np.exp(np.clip(shifted, -50.0, 0.0))
        probs = weights / max(float(weights.sum()), 1e-12)
        chosen = candidates[int(self.rng.choice(len(candidates), p=probs))][0]
        if chosen.kind != "hold":
            self.triggered_actions += 1
        self.decision_times_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        return [chosen]


# ---------------------------------------------------------------------------
# Dynamic Academic Baseline 2: Dyna-Q-PMM (Ray, Banerjee & Narendra, IEEE/ACM SEC 2020)
# Model-based RL (Tabular Dyna-Q) for Proactive Microservice Placement & Migration
# ---------------------------------------------------------------------------
class DynaQPMMController:
    """Dyna-Q-PMM (Ray et al., 2020): online MDP + Dyna-Q planning over discrete load tiers."""

    def __init__(
        self,
        *,
        alpha: float = 0.25,
        gamma: float = 0.85,
        epsilon: float = 0.12,
        planning_steps: int = 8,
        cached_weights: bool = True,
        min_dwell_time_s: float = 15.0,
        seed: int = 0,
    ) -> None:
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.planning_steps = planning_steps
        self.cached_weights = cached_weights
        self.min_dwell_time_s = min_dwell_time_s
        self.rng = np.random.default_rng(seed + 4242)
        # Abstract MDP actions: 0=hold, 1=add_hot, 2=migrate_to_hot, 3=localize_link, 4=prune_idle
        self.n_actions = 5
        self.q_table: dict[tuple[int, int, int], np.ndarray] = {}
        self.model: dict[tuple[tuple[int, int, int], int], tuple[float, tuple[int, int, int]]] = {}
        self.prev_state: tuple[int, int, int] | None = None
        self.prev_action: int | None = None
        self.prev_backlog: float = 0.0
        self.decision_times_ms: list[float] = []
        self.triggered_actions: int = 0

    def _encode_state(self, state: DESStateView) -> tuple[int, int, int]:
        # Discretize into (compute_backlog_tier, link_backlog_tier, low_soc_flag)
        total_q = sum(state.pool_backlog.values())
        q_tier = 0 if total_q < 2 else (1 if total_q < 8 else 2)
        total_link_mb = sum(state.link_backlog_bits.values()) / (8.0 * 1024 * 1024)
        l_tier = 0 if total_link_mb < 10.0 else (1 if total_link_mb < 40.0 else 2)
        min_soc = min(
            state.battery_j[n] / max(state.hardware[n].battery_capacity_j, 1e-9)
            for n in state.snapshot.nodes
        )
        e_flag = 1 if min_soc < 0.30 else 0
        return (q_tier, l_tier, e_flag)

    def _q_values(self, s: tuple[int, int, int]) -> np.ndarray:
        if s not in self.q_table:
            self.q_table[s] = np.zeros(self.n_actions, dtype=float)
        return self.q_table[s]

    def _map_abstract_action(self, act_id: int, state: DESStateView) -> ReconfigAction:
        if act_id == 0:
            return ReconfigAction("hold")
        nodes = state.snapshot.nodes
        hw = state.hardware
        warm_dummy: list[tuple[float, str, str, str | None]] = []

        if act_id == 1:  # add replica on hottest compute pool
            hot = sorted(state.pool_backlog.items(), key=lambda x: -x[1])
            if hot and hot[0][1] > 0:
                hot_n, hot_s = hot[0][0]
                if _check_node_add_feasible(hot_n, hot_s, state.ready_counts, warm_dummy, hw):
                    return ReconfigAction("add", hot_s, target_node=hot_n, cached=self.cached_weights)
                for dst in sorted(nodes, key=lambda n: hw[n].service_mean_ms[hot_s]):
                    if _check_node_add_feasible(dst, hot_s, state.ready_counts, warm_dummy, hw):
                        return ReconfigAction("add", hot_s, target_node=dst, cached=self.cached_weights)
        elif act_id == 2:  # migrate idle replica toward hottest pool
            hot = sorted(state.pool_backlog.items(), key=lambda x: -x[1])
            if hot and hot[0][1] > 0:
                hot_n, hot_s = hot[0][0]
                donors = [
                    u
                    for u in nodes
                    if u != hot_n
                    and state.ready_counts.get((u, hot_s), 0) > 0
                    and (state.now_s - state.instance_last_change_s.get((u, hot_s), -1e9)) >= self.min_dwell_time_s
                ]
                if donors and _check_node_add_feasible(hot_n, hot_s, state.ready_counts, warm_dummy, hw):
                    return ReconfigAction(
                        "migrate", hot_s, source_node=donors[0], target_node=hot_n, cached=self.cached_weights
                    )
        elif act_id == 3:  # localize service on most congested outbound link source
            congested = sorted(state.link_backlog_bits.items(), key=lambda x: -x[1])
            if congested and congested[0][1] > 1e5:
                src, _ = congested[0][0]
                for svc in ("H", "A", "B", "C", "D", "E", "F", "G"):
                    if state.ready_counts.get((src, svc), 0) == 0 and _check_node_add_feasible(
                        src, svc, state.ready_counts, warm_dummy, hw
                    ):
                        return ReconfigAction("add", svc, target_node=src, cached=self.cached_weights)
        elif act_id == 4:  # prune an idle redundant instance
            for n in nodes:
                for svc in SERVICES:
                    if (
                        state.ready_counts.get((n, svc), 0) > 0
                        and sum(state.ready_counts.get((u, svc), 0) for u in nodes) > 1
                        and state.pool_backlog.get((n, svc), 0) == 0
                        and (state.now_s - state.instance_last_change_s.get((n, svc), -1e9)) >= self.min_dwell_time_s
                    ):
                        return ReconfigAction("remove", svc, source_node=n)
        return ReconfigAction("hold")

    def __call__(self, state: DESStateView) -> list[ReconfigAction]:
        t0 = time.perf_counter_ns()
        cur_s = self._encode_state(state)
        cur_backlog = float(sum(state.pool_backlog.values())) + float(
            sum(state.link_backlog_bits.values()) / (10.0 * 1024 * 1024 * 8.0)
        )

        # Online Q-learning + Dyna-Q planning updates from last step
        if self.prev_state is not None and self.prev_action is not None:
            action_pen = 0.0 if self.prev_action == 0 else 1.5
            reward = -(cur_backlog + 0.5 * max(0.0, cur_backlog - self.prev_backlog) + action_pen)
            q_prev = self._q_values(self.prev_state)
            q_cur = self._q_values(cur_s)
            q_prev[self.prev_action] += self.alpha * (
                reward + self.gamma * float(q_cur.max()) - q_prev[self.prev_action]
            )
            self.model[(self.prev_state, self.prev_action)] = (reward, cur_s)
            # Dyna-Q simulated experience replay
            if self.model:
                keys = list(self.model.keys())
                for _ in range(self.planning_steps):
                    s_m, a_m = keys[int(self.rng.integers(len(keys)))]
                    r_m, s_next = self.model[(s_m, a_m)]
                    qm = self._q_values(s_m)
                    qn = self._q_values(s_next)
                    qm[a_m] += self.alpha * (r_m + self.gamma * float(qn.max()) - qm[a_m])

        # Epsilon-greedy selection
        if self.rng.random() < self.epsilon:
            act_id = int(self.rng.integers(self.n_actions))
        else:
            q_cur = self._q_values(cur_s)
            act_id = int(np.argmax(q_cur))

        concrete = self._map_abstract_action(act_id, state)
        self.prev_state = cur_s
        self.prev_action = act_id
        self.prev_backlog = cur_backlog
        if concrete.kind != "hold":
            self.triggered_actions += 1
        self.decision_times_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        return [concrete]


# ---------------------------------------------------------------------------
# Dynamic Academic Baseline 3: SADP-Chain-Adapted (Liu et al., IEEE TNSM 2024)
# Static Assignment Dynamic Placement for LEO Satellite Networks
# ---------------------------------------------------------------------------
class SADPChainController:
    """SADP-Chain-Adapted (Liu et al., 2024): relocates pools to minimize LEO propagation distance."""

    def __init__(
        self,
        *,
        cached_weights: bool = True,
        min_dwell_time_s: float = 20.0,
    ) -> None:
        self.cached_weights = cached_weights
        self.min_dwell_time_s = min_dwell_time_s
        self.decision_times_ms: list[float] = []
        self.triggered_actions: int = 0

    def __call__(self, state: DESStateView) -> list[ReconfigAction]:
        t0 = time.perf_counter_ns()
        snap = state.snapshot
        nodes = snap.nodes
        hw = state.hardware
        warm_dummy: list[tuple[float, str, str, str | None]] = []

        # Estimate current source arrival weights from last completed slot
        last_slot = max(0, state.slot_index - 1)
        svc_src_load: dict[tuple[str, str], float] = {(n, s): 0.0 for n in nodes for s in SERVICES}
        for n in nodes:
            for ckey in REQUEST_CLASS_KEYS:
                cnt = float(state.recent_arrivals_by_slot.get((last_slot, n, ckey), 0))
                if cnt > 0:
                    for s in CHAIN_BY_CLASS[ckey]:
                        svc_src_load[(n, s)] += cnt

        best_action = ReconfigAction("hold")
        best_dist_saving = 2.0  # minimum ms propagation saving to relocate

        for svc in SERVICES:
            hosted = [n for n in nodes if state.ready_counts.get((n, svc), 0) > 0]
            if not hosted:
                continue
            # Evaluate relocating one instance of svc to minimize source-weighted propagation distance
            for src_host in hosted:
                if (state.now_s - state.instance_last_change_s.get((src_host, svc), -1e9)) < self.min_dwell_time_s:
                    continue
                cur_dist = sum(
                    svc_src_load[(u, svc)]
                    * min(
                        (snap.path_propagation_ms(u, h) if snap.reachability.get((u, h), False) else 500.0)
                        for h in hosted
                    )
                    for u in nodes
                )
                for dst in nodes:
                    if dst == src_host or state.ready_counts.get((dst, svc), 0) > 0:
                        continue
                    if not _check_node_add_feasible(dst, svc, state.ready_counts, warm_dummy, hw):
                        continue
                    new_hosted = [h for h in hosted if h != src_host] + [dst]
                    new_dist = sum(
                        svc_src_load[(u, svc)]
                        * min(
                            (snap.path_propagation_ms(u, h) if snap.reachability.get((u, h), False) else 500.0)
                            for h in new_hosted
                        )
                        for u in nodes
                    )
                    saving = cur_dist - new_dist
                    if saving > best_dist_saving:
                        best_dist_saving = saving
                        best_action = ReconfigAction(
                            "migrate",
                            svc,
                            source_node=src_host,
                            target_node=dst,
                            cached=self.cached_weights,
                        )

        if best_action.kind != "hold":
            self.triggered_actions += 1
        self.decision_times_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        return [best_action]
