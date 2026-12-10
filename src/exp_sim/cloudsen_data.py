from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .classification import classify_sample, stratified_sample
from .domain import SampleRecord

L1C_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
IMAGE_SIZE = 512
WATER_OCCURRENCE_THRESHOLD = 50
ESA_WORLDCOVER_BARE_CLASS = 60


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def terrain_fractions(
    occurrence: np.ndarray,
    land_cover: np.ndarray,
    *,
    water_threshold: int = WATER_OCCURRENCE_THRESHOLD,
) -> tuple[float, float]:
    """Compute scene fractions on the unpadded 509 x 509 image region."""
    if occurrence.shape != land_cover.shape:
        raise ValueError("occurrence and land-cover shapes differ")
    if occurrence.ndim != 2 or min(occurrence.shape) < 510:
        raise ValueError("CloudSEN12 layers must include the padded 512 x 512 footprint")
    occurrence_core = occurrence[1:510, 1:510]
    land_core = land_cover[1:510, 1:510]
    water_valid = (occurrence_core >= 0) & (occurrence_core <= 100)
    land_valid = land_core != 255
    water_fraction = float(
        np.mean(occurrence_core[water_valid] >= water_threshold) if np.any(water_valid) else 0.0
    )
    bare_fraction = float(
        np.mean(land_core[land_valid] == ESA_WORLDCOVER_BARE_CLASS) if np.any(land_valid) else 0.0
    )
    return water_fraction, bare_fraction


@dataclass
class CloudSEN12Memmap:
    root: Path
    split: str = "val"

    def __post_init__(self) -> None:
        self.directory = self.root / self.split
        self.metadata_path = self.directory / "metadata.csv"
        with self.metadata_path.open(encoding="utf-8", newline="") as handle:
            self.metadata = list(csv.DictReader(handle))
        self.count = len(self.metadata)
        shape = (self.count, IMAGE_SIZE, IMAGE_SIZE)
        self._bands = {
            band: np.memmap(
                self.directory / f"L1C_{band}.dat", dtype=np.int16, mode="r", shape=shape
            )
            for band in L1C_BANDS
        }
        self._occurrence = np.memmap(
            self.directory / "EXTRA_ocurrence.dat", dtype=np.int16, mode="r", shape=shape
        )
        self._land_cover = np.memmap(
            self.directory / "EXTRA_lc10.dat", dtype=np.int16, mode="r", shape=shape
        )

    def image(self, row_index: int) -> np.ndarray:
        if not 0 <= row_index < self.count:
            raise IndexError(row_index)
        return np.stack([self._bands[band][row_index] for band in L1C_BANDS])

    def record(self, row_index: int) -> SampleRecord:
        row = self.metadata[row_index]
        water, bare = terrain_fractions(self._occurrence[row_index], self._land_cover[row_index])
        return SampleRecord(
            sample_id=f"{self.split}:{row_index}:{row['s2_id']}",
            solar_zenith_deg=90.0 - float(row["s2_view_sun_elevation"]),
            water_fraction=water,
            bare_fraction=bare,
            source_uri=f"hf://csaybar/CloudSEN12-high/{self.split}#{row_index}",
            extra={"row_index": row_index, "split": self.split},
        )

    def records(self) -> list[SampleRecord]:
        return [self.record(index) for index in range(self.count)]


def write_stratified_manifest(
    dataset: CloudSEN12Memmap,
    output: Path,
    *,
    threshold_deg: float = 40.0,
    target_per_class: int = 40,
    seed: int = 20261208,
) -> dict[str, object]:
    records = dataset.records()
    selected = stratified_sample(
        records,
        threshold_deg=threshold_deg,
        target_per_class=target_per_class,
        seed=seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "sample_id",
            "split",
            "row_index",
            "solar_elevation_deg",
            "water_fraction",
            "bare_fraction",
            "request_class",
            "service_chain",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in selected:
            request_class = classify_sample(record, threshold_deg)
            writer.writerow(
                {
                    "sample_id": record.sample_id,
                    "split": record.extra["split"],
                    "row_index": record.extra["row_index"],
                    "solar_elevation_deg": record.solar_elevation_deg,
                    "water_fraction": record.water_fraction,
                    "bare_fraction": record.bare_fraction,
                    "request_class": request_class.key,
                    "service_chain": "->".join(request_class.service_chain),
                }
            )
    counts: dict[str, int] = {}
    for record in selected:
        key = classify_sample(record, threshold_deg).key
        counts[key] = counts.get(key, 0) + 1
    files = [dataset.metadata_path]
    files.extend(dataset.directory / f"L1C_{band}.dat" for band in L1C_BANDS)
    files.extend((dataset.directory / "EXTRA_ocurrence.dat", dataset.directory / "EXTRA_lc10.dat"))
    result = {
        "schema_version": 1,
        "dataset": "csaybar/CloudSEN12-high",
        "revision": "d97728dd61858a21c7d6bc61385687d328433cba",
        "split": dataset.split,
        "available_samples": dataset.count,
        "selected_samples": len(selected),
        "target_per_class": target_per_class,
        "threshold_deg": threshold_deg,
        "seed": seed,
        "class_counts": dict(sorted(counts.items())),
        "files": [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in files
        ],
    }
    output.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result
