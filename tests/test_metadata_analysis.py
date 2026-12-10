import csv
from pathlib import Path

from exp_sim.metadata_analysis import summarize_v1_metadata


def test_metadata_summary_selects_40_degree_threshold(tmp_path: Path) -> None:
    fieldnames = ["s2_view_sun_elevation", "land_cover"]
    rows = [
        {"s2_view_sun_elevation": "38", "land_cover": "80"},
        {"s2_view_sun_elevation": "39", "land_cover": "60"},
        *[
            {"s2_view_sun_elevation": "60", "land_cover": "10"}
            for _ in range(8)
        ],
    ]
    for split in ("train", "val", "test"):
        with (tmp_path / f"{split}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    summary = summarize_v1_metadata(tmp_path)
    assert summary["sample_count"] == 30
    assert summary["selected_threshold_deg"] == 40.0

