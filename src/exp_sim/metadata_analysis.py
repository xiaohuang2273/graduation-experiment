from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median


def summarize_v1_metadata(
    metadata_directory: Path,
    *,
    candidates: tuple[float, ...] = (25.0, 30.0, 35.0, 40.0, 45.0),
    minimum_share: float = 0.15,
    preferred: float = 30.0,
) -> dict[str, object]:
    elevations: list[float] = []
    land_cover: Counter[str] = Counter()
    split_counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        path = metadata_directory / f"{split}.csv"
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        split_counts[split] = len(rows)
        elevations.extend(float(row["s2_view_sun_elevation"]) for row in rows)
        land_cover.update(row["land_cover"] for row in rows)
    if not elevations:
        raise ValueError("no CloudSEN12 metadata rows found")
    threshold_stats: dict[str, dict[str, float | int]] = {}
    valid: list[float] = []
    for threshold in candidates:
        low_count = sum(value < threshold for value in elevations)
        low_share = low_count / len(elevations)
        threshold_stats[str(int(threshold))] = {
            "low_sun_count": low_count,
            "low_sun_share": low_share,
            "regular_count": len(elevations) - low_count,
            "regular_share": 1.0 - low_share,
        }
        if min(low_share, 1.0 - low_share) >= minimum_share:
            valid.append(threshold)
    if not valid:
        raise ValueError("no threshold satisfies the configured minimum share")
    selected = min(valid, key=lambda value: (abs(value - preferred), value))
    ordered = sorted(elevations)
    return {
        "sample_count": len(elevations),
        "split_counts": split_counts,
        "solar_elevation_deg": {
            "min": ordered[0],
            "median": median(ordered),
            "max": ordered[-1],
        },
        "threshold_candidates": threshold_stats,
        "selected_threshold_deg": selected,
        "minimum_illumination_share": minimum_share,
        "land_cover_counts": dict(sorted(land_cover.items(), key=lambda item: int(item[0]))),
    }


def write_metadata_summary(
    metadata_directory: Path, output: Path | None = None
) -> dict[str, object]:
    summary = summarize_v1_metadata(metadata_directory)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary

