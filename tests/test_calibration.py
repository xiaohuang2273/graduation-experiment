from exp_sim.calibration import _chain_services


def test_chain_services_matches_eight_class_routing() -> None:
    assert _chain_services("regular__water") == ("A", "B", "D", "H")
    assert _chain_services("low_sun__other_land") == ("A", "C", "G", "H")
