from pathlib import Path

import numpy as np

from exp_sim.ablation.models import NODES, SERVICES, heterogeneous_probabilities
from exp_sim.formal_static.evaluator import (
    erlang_c_pool_seconds,
    evaluate_deployment,
    independently_validate_solution,
)
from exp_sim.formal_static.model import FormalProfile, FormalScenario, FormalStaticConfig
from exp_sim.formal_static.solver import SearchParameters, solve_pa_mip

ROOT = Path(__file__).resolve().parents[1]


def profile() -> FormalProfile:
    return FormalProfile.load(
        ROOT / "artifacts/p1/capacity_cloudsen12.json",
        ROOT / "configs/nodes.yaml",
        ROOT / "configs/formal_ch3.yaml",
    )


def scenario(rate: float = 4.0) -> FormalScenario:
    return FormalScenario(
        "test",
        "load",
        rate,
        (rate / 4,) * 4,
        heterogeneous_probabilities(0.5),
        bandwidth_mbps=100_000.0,
        propagation_ms=8.0,
    )


def test_erlang_c_increases_with_load() -> None:
    low = erlang_c_pool_seconds(1.0, 10.0, 2)
    high = erlang_c_pool_seconds(8.0, 10.0, 2)
    assert 0 < low < high


def test_gpu_capacity_uses_shared_non_linear_envelope() -> None:
    formal_profile = profile()
    deployment = np.zeros((len(NODES), len(SERVICES)), dtype=int)
    deployment[3, 3:7] = 1
    capacity = formal_profile.effective_capacity(deployment, (1.0,) * 4)
    single = formal_profile.raw_capacity[3, 3]
    assert np.isclose(capacity[3, 3:7].sum(), single * formal_profile.gpu_scaling[4])


def test_full_local_deployment_is_independently_validated() -> None:
    formal_profile = profile()
    deployment = np.zeros((len(NODES), len(SERVICES)), dtype=int)
    deployment[3, :] = 1
    solution = evaluate_deployment(deployment, scenario(), formal_profile)
    assert solution.feasible
    assert independently_validate_solution(solution, scenario(), formal_profile) == []


def test_formal_solver_returns_replayable_solution() -> None:
    formal_profile = profile()
    test_scenario = scenario(2.0)
    result = solve_pa_mip(
        test_scenario,
        formal_profile,
        FormalStaticConfig(),
        seed=7,
        parameters=SearchParameters(iterations=2, chunks_per_demand=2, maximum_paths=8),
    )
    assert result.feasible
    assert result.evaluations >= 1
    assert independently_validate_solution(result, test_scenario, formal_profile) == []
