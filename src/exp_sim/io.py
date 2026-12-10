from __future__ import annotations

import csv
from pathlib import Path

from .classification import classify_sample
from .domain import SampleRecord

REQUIRED_COLUMNS = {
    "sample_id",
    "s2_mean_solar_zenith_angle",
    "water_fraction",
    "bare_fraction",
}


def read_metadata_csv(path: Path) -> list[SampleRecord]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"metadata CSV is missing columns: {sorted(missing)}")
        return [
            SampleRecord(
                sample_id=row["sample_id"],
                solar_zenith_deg=float(row["s2_mean_solar_zenith_angle"]),
                water_fraction=float(row["water_fraction"]),
                bare_fraction=float(row["bare_fraction"]),
                source_uri=row.get("source_uri") or None,
            )
            for row in reader
        ]


def write_classified_csv(path: Path, records: list[SampleRecord], threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "sample_id",
            "solar_zenith_deg",
            "solar_elevation_deg",
            "water_fraction",
            "bare_fraction",
            "illumination",
            "terrain",
            "request_class",
            "service_chain",
            "source_uri",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            request_class = classify_sample(record, threshold)
            writer.writerow(
                {
                    "sample_id": record.sample_id,
                    "solar_zenith_deg": record.solar_zenith_deg,
                    "solar_elevation_deg": record.solar_elevation_deg,
                    "water_fraction": record.water_fraction,
                    "bare_fraction": record.bare_fraction,
                    "illumination": request_class.illumination.value,
                    "terrain": request_class.terrain.value,
                    "request_class": request_class.key,
                    "service_chain": "->".join(request_class.service_chain),
                    "source_uri": record.source_uri or "",
                }
            )

