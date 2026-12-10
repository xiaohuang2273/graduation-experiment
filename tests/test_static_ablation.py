from pathlib import Path

import numpy as np

from exp_sim.ablation.models import STATIC_VARIANTS, generate_static_scenarios
from exp_sim.ablation.static import load_capacity_profile, resource_feasible, solve_pa_mip

PROFILE = Path("artifacts/p1/capacity_preliminary.json")


def test_static_ablation_switches_only_requested_mechanism() -> None:
    full = STATIC_VARIANTS["PA-MIP"]
    no_pa = STATIC_VARIANTS["PA-MIP w/o PA"]
    no_ar = STATIC_VARIANTS["PA-MIP w/o AR"]
    no_alns = STATIC_VARIANTS["PA-MIP w/o ALNS"]
    assert (no_pa.adaptive_replicas, no_pa.alns) == (full.adaptive_replicas, full.alns)
    assert (no_ar.probability_affinity, no_ar.alns) == (
        full.probability_affinity,
        full.alns,
    )
    assert (no_alns.probability_affinity, no_alns.adaptive_replicas) == (
        full.probability_affinity,
        full.adaptive_replicas,
    )


def test_static_solver_returns_resource_feasible_layout() -> None:
    profile = load_capacity_profile(PROFILE)
    scenario = generate_static_scenarios()[0]
    solution = solve_pa_mip(
        scenario,
        profile,
        STATIC_VARIANTS["PA-MIP"],
        seed=1,
        iterations=4,
        fixed_replicas=(1,) * 8,
    )
    assert solution.feasible
    assert resource_feasible(solution.deployment)
    assert np.isfinite(solution.mean_latency_ms)
