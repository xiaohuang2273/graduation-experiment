from pathlib import Path

from exp_sim.ablation.models import heterogeneous_probabilities
from exp_sim.des import load_hardware_specs
from exp_sim.formal_static.baselines import (
    solve_cag,
    solve_ga,
    solve_gaha,
    solve_lp_relax_round,
    solve_modpg,
    solve_qrp_leo,
    solve_rag,
    solve_random_feasible,
)
from exp_sim.formal_static.evaluator import (
    independently_validate_solution,
    verify_static_solution_with_des,
)
from exp_sim.formal_static.model import FormalProfile, FormalScenario, FormalStaticConfig
from exp_sim.formal_static.solver import SearchParameters, solve_pa_mip
from exp_sim.orbit import make_static_snapshot

ROOT = Path(__file__).resolve().parents[1]


def test_formal_baselines_return_valid_solutions() -> None:
    profile = FormalProfile.load(
        ROOT / "artifacts/p1/capacity_cloudsen12.json",
        ROOT / "configs/nodes.yaml",
        ROOT / "configs/formal_ch3.yaml",
    )
    scenario = FormalScenario(
        "baseline_test",
        "load",
        4.0,
        (1.0,) * 4,
        heterogeneous_probabilities(0.5),
        bandwidth_mbps=200.0,
        propagation_ms=15.0,
    )
    parameters = SearchParameters(iterations=4, chunks_per_demand=2, maximum_paths=12)
    results = [
        solve_pa_mip(scenario, profile, FormalStaticConfig(), seed=3, parameters=parameters),
        solve_modpg(scenario, profile, parameters=parameters),
        solve_gaha(
            scenario,
            profile,
            seed=3,
            evaluation_budget=24,
            population_size=6,
            parameters=parameters,
        ),
        solve_qrp_leo(scenario, profile, parameters=parameters),
        solve_lp_relax_round(
            scenario, profile, seed=3, rounding_trials=6, parameters=parameters
        ),
        solve_random_feasible(scenario, profile, seed=3, trials=10, parameters=parameters),
        solve_rag(scenario, profile, parameters=parameters),
        solve_cag(scenario, profile, parameters=parameters),
        solve_ga(
            scenario,
            profile,
            seed=3,
            evaluation_budget=20,
            population_size=6,
            parameters=parameters,
        ),
    ]
    for result in results:
        if result.feasible:
            assert independently_validate_solution(result, scenario, profile) == []
    assert results[0].feasible  # PA-MIP must be feasible
    assert results[1].feasible  # ModPG must be feasible


def test_static_solution_des_verification_on_sparse_topology() -> None:
    profile = FormalProfile.load(
        ROOT / "artifacts/p1/capacity_cloudsen12.json",
        ROOT / "configs/nodes.yaml",
        ROOT / "configs/formal_ch3.yaml",
    )
    hw = load_hardware_specs(
        capacity_path=ROOT / "artifacts/p1/capacity_cloudsen12.json",
        lifecycle_path=ROOT / "artifacts/p2/lifecycle_mapped.json",
        nodes_path=ROOT / "configs/nodes.yaml",
        formal_ch3_path=ROOT / "configs/formal_ch3.yaml",
    )
    snap = make_static_snapshot(bandwidth_mbps=200.0, propagation_ms=15.0, topology="sparse_mesh")
    scenario = FormalScenario(
        "sparse_des_test",
        "topology",
        200.0,
        (0.75,) * 4,
        heterogeneous_probabilities(0.5),
        network_snapshot=snap,
    )
    params = SearchParameters(iterations=4, chunks_per_demand=2, maximum_paths=12)
    sol = solve_pa_mip(scenario, profile, FormalStaticConfig(), seed=0, parameters=params)
    assert sol.feasible
    assert independently_validate_solution(sol, scenario, profile) == []
    check = verify_static_solution_with_des(sol, scenario, hw, duration_s=20.0, warmup_s=3.0, seed=0)
    assert check["feasible"] is True
    assert check["des_completion_rate"] > 0.85
    assert check["des_mean_ms"] > 0.0
