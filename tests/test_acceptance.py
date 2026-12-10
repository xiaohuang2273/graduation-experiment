import json
from pathlib import Path

from exp_sim.acceptance import validate_calibration_gate


def test_calibration_gate_accepts_complete_inputs(tmp_path: Path) -> None:
    values = {
        "manifest": {"class_counts": {str(index): 1 for index in range(8)}},
        "gpu": {"profile_status": "formal_cloudsen12_validation_subset"},
        "cpu": {"profile_status": "formal_cloudsen12_validation_subset"},
        "capacity": {"profile_status": "formal_mapped_from_cloudsen12"},
        "lifecycle": {"rows": [{}, {}, {}, {}]},
        "links": {
            "max_calibration_relative_error": 0.01,
            "event_invariants": {"a": True},
        },
        "proxy": {"acceptance": {"a": True}},
    }
    paths = {}
    for name, value in values.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(value))
        paths[name] = path
    result = validate_calibration_gate(
        manifest_summary=paths["manifest"],
        gpu_profile=paths["gpu"],
        cpu_profile=paths["cpu"],
        capacity_table=paths["capacity"],
        lifecycle_table=paths["lifecycle"],
        link_summary=paths["links"],
        proxy_calibration=paths["proxy"],
    )
    assert result["calibration_gate_passed"]
