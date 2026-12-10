import pytest

from exp_sim.link_validation import modeled_transfer_seconds


def test_modeled_transfer_includes_serialization_propagation_and_outage() -> None:
    assert modeled_transfer_seconds(1_000_000, 100, 20, 3) == pytest.approx(3.1)


def test_modeled_transfer_rejects_invalid_bandwidth() -> None:
    with pytest.raises(ValueError):
        modeled_transfer_seconds(1, 0, 0)
