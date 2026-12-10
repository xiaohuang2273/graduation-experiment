from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..des import DESStateView
from ..orbit import NetworkSnapshot, REQUEST_CLASS_KEYS


@dataclass(frozen=True, slots=True)
class PredictorConfig:
    horizon_slots: int = 4
    history_window: int = 3
    bias_decay_gamma: float = 0.70
    use_plan_prior: bool = True
    use_bias_correction: bool = True
    error_fraction: float = 0.0
    error_type: str = "zero_mean"  # "zero_mean" | "biased"
    seed: int = 0


@dataclass(slots=True)
class JointForecast:
    """Short-term multi-slot forecast for demand, topology/bandwidth, and solar energy."""

    horizon_slots: int
    slot_duration_s: float
    # shape (H, N, 8) predicted arrival rate (req/s) per slot, source node, and class
    predicted_class_rates: np.ndarray
    # predicted network snapshots (length H) with possibly perturbed bandwidths
    predicted_snapshots: list[NetworkSnapshot]
    # shape (H, N) predicted harvestable solar power (W)
    predicted_solar_w: np.ndarray


class OrbitBusinessPredictor:
    """Thesis §4.2 (Eqs. 4.1-4.3): Orbit/imaging plan prior + online observation bias correction."""

    def __init__(
        self,
        planned_snapshots: list[NetworkSnapshot],
        *,
        config: PredictorConfig | None = None,
        planned_rate_scale: float = 1.0,
    ) -> None:
        self.planned_snapshots = planned_snapshots
        self.config = config or PredictorConfig()
        self.planned_rate_scale = planned_rate_scale
        self.rng = np.random.default_rng(self.config.seed + 7919)

    def _plan_slot_class_counts(self, slot_idx: int) -> np.ndarray:
        snap = self.planned_snapshots[min(slot_idx, len(self.planned_snapshots) - 1)]
        dt = snap.slot_duration_s
        n_nodes = len(snap.nodes)
        counts = np.zeros((n_nodes, len(REQUEST_CLASS_KEYS)), dtype=float)
        for ni, node in enumerate(snap.nodes):
            rate = float(snap.source_rates_rps.get(node, 1.0)) * self.planned_rate_scale
            probs = np.asarray(snap.source_class_probabilities[node], dtype=float)
            counts[ni] = rate * dt * probs
        return counts

    def _observed_slot_class_counts(
        self,
        slot_idx: int,
        nodes: tuple[str, ...],
        recent_arrivals: dict[tuple[int, str, str], int],
    ) -> np.ndarray:
        counts = np.zeros((len(nodes), len(REQUEST_CLASS_KEYS)), dtype=float)
        for ni, node in enumerate(nodes):
            for ci, ckey in enumerate(REQUEST_CLASS_KEYS):
                counts[ni, ci] = float(recent_arrivals.get((slot_idx, node, ckey), 0))
        return counts

    def _inject_error(self, value: np.ndarray) -> np.ndarray:
        err = self.config.error_fraction
        if err <= 1e-12:
            return value
        if self.config.error_type == "biased":
            # Systematic positive/negative bias scaled by error_fraction
            return np.maximum(0.0, value * (1.0 + err))
        noise = self.rng.normal(0.0, err, size=value.shape)
        return np.maximum(0.0, value * (1.0 + noise))

    def forecast(self, state: DESStateView) -> JointForecast:
        k = state.slot_index
        nodes = state.snapshot.nodes
        n_nodes = len(nodes)
        dt = state.snapshot.slot_duration_s
        horizon = max(1, self.config.horizon_slots)
        w = max(1, self.config.history_window)

        # Collect up to w past completed slots for bias correction or EWMA fallback
        past_slots = [idx for idx in range(max(0, k - w), k)]
        if past_slots:
            # Recency weights sum to 1 (more recent slots get higher weight)
            raw_w = np.asarray([idx - past_slots[0] + 1 for idx in past_slots], dtype=float)
            weights = raw_w / float(raw_w.sum())
        else:
            weights = np.asarray([], dtype=float)

        # Eq. (4.1): recent plan deviation b_{s,c,k}
        bias = np.zeros((n_nodes, len(REQUEST_CLASS_KEYS)), dtype=float)
        obs_ewma = np.zeros((n_nodes, len(REQUEST_CLASS_KEYS)), dtype=float)
        for wt, s_idx in zip(weights, past_slots, strict=True):
            obs_c = self._observed_slot_class_counts(s_idx, nodes, state.recent_arrivals_by_slot)
            obs_ewma += wt * obs_c
            if self.config.use_plan_prior and self.config.use_bias_correction:
                plan_c = self._plan_slot_class_counts(s_idx)
                bias += wt * (obs_c - plan_c)

        pred_rates = np.zeros((horizon, n_nodes, len(REQUEST_CLASS_KEYS)), dtype=float)
        pred_snaps: list[NetworkSnapshot] = []
        pred_solar = np.zeros((horizon, n_nodes), dtype=float)

        for j in range(horizon):
            target_slot = min(k + j, len(self.planned_snapshots) - 1)
            snap = self.planned_snapshots[target_slot] if self.config.use_plan_prior else state.snapshot
            pred_snaps.append(snap)
            for ni, node in enumerate(nodes):
                pred_solar[j, ni] = float(snap.solar_power_w.get(node, 0.0))

            if self.config.use_plan_prior:
                plan_j = self._plan_slot_class_counts(target_slot)
                if self.config.use_bias_correction and past_slots:
                    # Eq. (4.2): n_hat = max(0, n_plan + gamma^(j+1) * b)
                    decay = self.config.bias_decay_gamma ** (j + 1)
                    counts_j = np.maximum(0.0, plan_j + decay * bias)
                else:
                    counts_j = plan_j
            else:
                # No plan prior: hold weighted recent observations (or initial slot rate if none yet)
                if past_slots:
                    counts_j = obs_ewma.copy()
                else:
                    counts_j = self._plan_slot_class_counts(k)

            counts_j = self._inject_error(counts_j)
            pred_rates[j] = counts_j / max(dt, 1e-9)

        return JointForecast(
            horizon_slots=horizon,
            slot_duration_s=dt,
            predicted_class_rates=pred_rates,
            predicted_snapshots=pred_snaps,
            predicted_solar_w=pred_solar,
        )
