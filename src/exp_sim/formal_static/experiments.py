from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..ablation.models import default_probabilities, heterogeneous_probabilities
from .model import FormalScenario


def branch_probabilities(level: float) -> tuple[tuple[float, ...], ...]:
    """Vary joint branch concentration without changing source heterogeneity."""
    base = np.asarray(default_probabilities(), dtype=float)
    concentrated = np.asarray((0.42, 0.04, 0.04, 0.10, 0.25, 0.04, 0.03, 0.08))
    row = (1.0 - level) * base + level * concentrated
    row /= row.sum()
    return tuple(tuple(float(value) for value in row) for _ in range(4))


def generate_ablation_scenarios() -> list[FormalScenario]:
    scenarios: list[FormalScenario] = []
    probabilities = heterogeneous_probabilities(0.65)
    for load in (20.0, 40.0, 60.0, 80.0):
        scenarios.append(
            FormalScenario(
                f"load_{load:g}",
                "load_rps",
                load,
                (load / 4.0,) * 4,
                probabilities,
                bandwidth_mbps=100_000.0,
                propagation_ms=8.0,
            )
        )
    for level in (0.0, 0.3, 0.6, 0.9):
        scenarios.append(
            FormalScenario(
                f"source_probability_{level:g}",
                "source_probability_difference",
                level,
                (10.0,) * 4,
                heterogeneous_probabilities(level),
                bandwidth_mbps=100_000.0,
                propagation_ms=20.0,
            )
        )
    for level in (0.0, 0.33, 0.66, 1.0):
        targets = np.asarray((1.0, 1.0, 1.0, 1.0)) + level * np.asarray((-0.55, 0.0, -0.35, 0.45))
        scenarios.append(
            FormalScenario(
                f"node_heterogeneity_{level:g}",
                "node_heterogeneity",
                level,
                (10.0,) * 4,
                probabilities,
                tuple(float(value) for value in targets),
                bandwidth_mbps=100_000.0,
                propagation_ms=8.0,
            )
        )
    for level in (0.0, 0.3, 0.6, 0.9):
        scenarios.append(
            FormalScenario(
                f"branch_probability_{level:g}",
                "branch_probability_concentration",
                level,
                (10.0,) * 4,
                branch_probabilities(level),
                bandwidth_mbps=100_000.0,
                propagation_ms=8.0,
            )
        )
    return scenarios


def scenario_record(scenario: FormalScenario) -> dict[str, object]:
    return asdict(scenario)
