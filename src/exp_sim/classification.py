from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Sequence

from .domain import IlluminationMode, RequestClass, SampleRecord, TerrainClass


def validate_fraction(value: float, name: str) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def classify_illumination(
    solar_elevation_deg: float, threshold_deg: float = 30.0
) -> IlluminationMode:
    if not 0.0 <= solar_elevation_deg <= 90.0:
        raise ValueError(f"solar elevation must be in [0, 90], got {solar_elevation_deg}")
    return (
        IlluminationMode.LOW_SUN
        if solar_elevation_deg < threshold_deg
        else IlluminationMode.REGULAR
    )


def classify_terrain(
    water_fraction: float,
    bare_fraction: float,
    *,
    water_scene_fraction: float = 0.80,
    coast_scene_min_fraction: float = 0.20,
    bare_scene_fraction: float = 0.50,
) -> TerrainClass:
    validate_fraction(water_fraction, "water_fraction")
    validate_fraction(bare_fraction, "bare_fraction")
    if water_fraction >= water_scene_fraction:
        return TerrainClass.WATER
    if water_fraction >= coast_scene_min_fraction:
        return TerrainClass.COAST
    if bare_fraction >= bare_scene_fraction:
        return TerrainClass.DESERT
    return TerrainClass.OTHER_LAND


def classify_sample(record: SampleRecord, threshold_deg: float = 30.0) -> RequestClass:
    return RequestClass(
        illumination=classify_illumination(record.solar_elevation_deg, threshold_deg),
        terrain=classify_terrain(record.water_fraction, record.bare_fraction),
    )


def choose_solar_elevation_threshold(
    records: Sequence[SampleRecord],
    candidates: Sequence[float] = (25.0, 30.0, 35.0, 40.0, 45.0),
    minimum_share: float = 0.15,
    preferred: float = 30.0,
) -> float:
    """Choose a threshold using metadata only, before model inference.

    Candidates violating the minimum share for either illumination branch are excluded.
    Among valid candidates, the threshold closest to the domain-motivated preferred value
    is selected. This prevents outcome-driven threshold tuning after model inference.
    """
    if not records:
        raise ValueError("at least one metadata record is required")
    validate_fraction(minimum_share, "minimum_share")
    ranked: list[tuple[float, float]] = []
    for threshold in candidates:
        low_count = sum(r.solar_elevation_deg < threshold for r in records)
        low_share = low_count / len(records)
        if min(low_share, 1.0 - low_share) < minimum_share:
            continue
        ranked.append((-abs(threshold - preferred), -threshold))
    if not ranked:
        raise ValueError("no threshold candidate satisfies the minimum illumination share")
    best = max(ranked)
    return -best[1]


def stratified_sample(
    records: Iterable[SampleRecord],
    *,
    threshold_deg: float,
    target_per_class: int = 80,
    seed: int = 20261208,
) -> list[SampleRecord]:
    if target_per_class <= 0:
        raise ValueError("target_per_class must be positive")
    groups: dict[str, list[SampleRecord]] = defaultdict(list)
    for record in records:
        groups[classify_sample(record, threshold_deg).key].append(record)
    rng = random.Random(seed)
    selected: list[SampleRecord] = []
    for key in sorted(groups):
        candidates = sorted(groups[key], key=lambda item: item.sample_id)
        if len(candidates) <= target_per_class:
            selected.extend(candidates)
        else:
            selected.extend(rng.sample(candidates, target_per_class))
    return sorted(selected, key=lambda item: item.sample_id)
