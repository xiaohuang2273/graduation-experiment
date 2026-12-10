from exp_sim.classification import (
    choose_solar_elevation_threshold,
    classify_sample,
    classify_terrain,
    stratified_sample,
)
from exp_sim.domain import IlluminationMode, SampleRecord, TerrainClass


def record(sample_id: str, elevation: float, water: float, bare: float) -> SampleRecord:
    return SampleRecord(sample_id, 90.0 - elevation, water, bare)


def test_terrain_categories_are_mutually_exclusive() -> None:
    assert classify_terrain(0.90, 0.0) is TerrainClass.WATER
    assert classify_terrain(0.30, 0.0) is TerrainClass.COAST
    assert classify_terrain(0.10, 0.70) is TerrainClass.DESERT
    assert classify_terrain(0.10, 0.10) is TerrainClass.OTHER_LAND


def test_service_chain_has_exactly_four_stages() -> None:
    request_class = classify_sample(record("x", 20.0, 0.9, 0.0), threshold_deg=30.0)
    assert request_class.illumination is IlluminationMode.LOW_SUN
    assert tuple(request_class.service_chain) == ("A", "C", "D", "H")


def test_threshold_selection_and_sampling_are_deterministic() -> None:
    records = [
        record(f"{light}-{terrain}-{index}", elevation, water, bare)
        for light, elevation in (("low", 20.0), ("regular", 50.0))
        for terrain, water, bare in (
            ("water", 0.9, 0.0),
            ("coast", 0.4, 0.0),
            ("desert", 0.1, 0.8),
            ("other", 0.1, 0.1),
        )
        for index in range(4)
    ]
    assert choose_solar_elevation_threshold(records) == 30.0
    first = stratified_sample(records, threshold_deg=30.0, target_per_class=2, seed=7)
    second = stratified_sample(records, threshold_deg=30.0, target_per_class=2, seed=7)
    assert [item.sample_id for item in first] == [item.sample_id for item in second]
    assert len(first) == 16


def test_threshold_expands_to_first_candidate_meeting_minimum_share() -> None:
    records = [record(f"low-{i}", 38.0, 0.9, 0.0) for i in range(2)]
    records += [record(f"regular-{i}", 60.0, 0.9, 0.0) for i in range(8)]
    assert choose_solar_elevation_threshold(records) == 40.0
