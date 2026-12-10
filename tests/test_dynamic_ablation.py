from exp_sim.ablation.dynamic import (
    DYNAMIC_VARIANTS,
    generate_dynamic_scenarios,
    simulate_dynamic,
)


def test_dynamic_ablation_switches_only_requested_mechanism() -> None:
    full = DYNAMIC_VARIANTS["Full"]
    assert DYNAMIC_VARIANTS["w/o Prediction"].cost_aware == full.cost_aware
    assert DYNAMIC_VARIANTS["w/o Prediction"].incremental_repair == full.incremental_repair
    assert DYNAMIC_VARIANTS["w/o Cost"].prediction == full.prediction
    assert DYNAMIC_VARIANTS["w/o Cost"].incremental_repair == full.incremental_repair
    assert DYNAMIC_VARIANTS["w/o IR"].prediction == full.prediction
    assert DYNAMIC_VARIANTS["w/o IR"].cost_aware == full.cost_aware


def test_no_cost_still_pays_actual_transition_overhead() -> None:
    scenario = generate_dynamic_scenarios()[6]
    result = simulate_dynamic(scenario, DYNAMIC_VARIANTS["w/o Cost"], seed=11)
    assert result.transfer_mib == result.actions * scenario.transfer_mib
    assert result.transition_penalty >= 0
    assert result.constraint_violations == 0


def test_ir_search_budget_is_equal() -> None:
    scenario = generate_dynamic_scenarios()[10]
    full = simulate_dynamic(scenario, DYNAMIC_VARIANTS["Full"], seed=3)
    no_ir = simulate_dynamic(scenario, DYNAMIC_VARIANTS["w/o IR"], seed=3)
    assert full.candidate_evaluations == no_ir.candidate_evaluations
