from exp_sim.formal_static.exact_reference import reduced_scenario


def test_reduced_reference_contains_one_request_class() -> None:
    demand = reduced_scenario(4.0).demand()
    positive = [(source, key, rate) for (source, key), rate in demand.items() if rate > 0]
    assert len(positive) == 4
    assert all(key == "regular__water" for _, key, _ in positive)
    assert sum(rate for _, _, rate in positive) == 4.0
