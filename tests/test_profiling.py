import json

import pytest

from exp_sim.profiling import _percentile, build_mapped_capacity_table


def test_profile_percentile_is_interpolated() -> None:
    assert _percentile([1, 2, 3, 4, 5], 0.99) == pytest.approx(4.96)


def test_capacity_table_preserves_evidence_labels(tmp_path) -> None:
    stage_latency = {service: {"mean_ms": 10.0} for service in "ABCDEFGH"}
    profile = {"stage_latency": stage_latency}
    gpu = tmp_path / "gpu.json"
    cpu = tmp_path / "cpu.json"
    gpu.write_text(json.dumps(profile))
    cpu.write_text(json.dumps(profile))
    nodes = tmp_path / "nodes.yaml"
    nodes.write_text(
        """nodes:
  S1:
    provenance: mapped
    cpu_rate_multiplier: 0.5
    gpu_rate_multiplier: 0.0
  S4:
    provenance: measured
    cpu_rate_multiplier: 1.0
    gpu_rate_multiplier: 1.0
"""
    )
    result = build_mapped_capacity_table(
        gpu_profile_path=gpu,
        cpu_profile_path=cpu,
        nodes_path=nodes,
    )
    s1_d = next(row for row in result["rows"] if row["node"] == "S1" and row["service"] == "D")
    s4_d = next(row for row in result["rows"] if row["node"] == "S4" and row["service"] == "D")
    assert s1_d["evidence_type"] == "mapped"
    assert s1_d["mean_service_ms"] == 20.0
    assert s4_d["evidence_type"] == "measured"
    assert s4_d["accelerator"] == "gpu"
