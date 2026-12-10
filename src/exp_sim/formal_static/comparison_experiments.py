from __future__ import annotations

import numpy as np

from ..ablation.models import heterogeneous_probabilities
from .experiments import branch_probabilities
from .model import FormalScenario


def generate_comparison_scenarios() -> list[FormalScenario]:
    scenarios: list[FormalScenario] = []
    base = heterogeneous_probabilities(0.65)
    for load in (20.0, 40.0, 60.0, 80.0):
        scenarios.append(
            FormalScenario(
                f"cmp_load_{load:g}",
                "load_rps",
                load,
                (load / 4.0,) * 4,
                base,
                bandwidth_mbps=100_000.0,
                propagation_ms=8.0,
            )
        )
    for level in (0.0, 0.3, 0.6, 0.9):
        scenarios.append(
            FormalScenario(
                f"cmp_branch_{level:g}",
                "branch_probability_concentration",
                level,
                (10.0,) * 4,
                branch_probabilities(level),
                bandwidth_mbps=100_000.0,
                propagation_ms=8.0,
            )
        )
    for level in (0.0, 0.3, 0.6, 0.9):
        scenarios.append(
            FormalScenario(
                f"cmp_source_{level:g}",
                "source_probability_difference",
                level,
                (10.0,) * 4,
                heterogeneous_probabilities(level),
                bandwidth_mbps=100_000.0,
                propagation_ms=20.0,
            )
        )
    for level in (0.0, 0.33, 0.66, 1.0):
        multipliers = np.asarray((1.0, 1.0, 1.0, 1.0)) + level * np.asarray(
            (-0.55, 0.0, -0.35, 0.45)
        )
        scenarios.append(
            FormalScenario(
                f"cmp_heterogeneity_{level:g}",
                "node_heterogeneity",
                level,
                (10.0,) * 4,
                base,
                tuple(float(value) for value in multipliers),
                bandwidth_mbps=100_000.0,
                propagation_ms=8.0,
            )
        )
    communication = ((50.0, 100.0), (100.0, 50.0), (200.0, 20.0), (500.0, 5.0))
    for bandwidth, propagation in communication:
        scenarios.append(
            FormalScenario(
                f"cmp_network_{bandwidth:g}",
                "bandwidth_mbps",
                bandwidth,
                (0.5,) * 4,
                base,
                bandwidth_mbps=bandwidth,
                propagation_ms=propagation,
            )
        )
    return scenarios


def search_budgets() -> tuple[int, ...]:
    return (50, 100, 200, 300)
