import json
from pathlib import Path

import yaml

from exp_sim.lifecycle import build_mapped_lifecycle_table


def test_lifecycle_mapping_preserves_evidence_labels(tmp_path: Path) -> None:
    profile = {
        "warm_cached_process_create_ms": {"mean": 10},
        "warm_cached_first_inference_ms": {"mean": 20},
        "cold_process_create_ms": 100,
        "cold_first_inference_ms": 40,
        "drain": [{"backlog_requests": 5, "mean_drain_ms": 50}],
        "migration_payload": {"uncached_weights_bytes": 123},
    }
    gpu = tmp_path / "gpu.json"
    cpu = tmp_path / "cpu.json"
    gpu.write_text(json.dumps(profile))
    cpu.write_text(json.dumps(profile))
    nodes = tmp_path / "nodes.yaml"
    nodes.write_text(
        yaml.safe_dump(
            {
                "nodes": {
                    "S1": {
                        "gpu_rate_multiplier": 0,
                        "cpu_rate_multiplier": 0.5,
                        "provenance": "mapped",
                        "power_scenario_w": {"low": 1, "nominal": 2, "high": 3},
                    }
                }
            }
        )
    )
    result = build_mapped_lifecycle_table(gpu_path=gpu, cpu_path=cpu, nodes_path=nodes)
    assert result["rows"][0]["evidence_type"] == "mapped"
    assert result["rows"][0]["warm_cached_ready_ms"] == 50
