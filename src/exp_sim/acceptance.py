from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_calibration_gate(
    *,
    manifest_summary: Path,
    gpu_profile: Path,
    cpu_profile: Path,
    capacity_table: Path,
    lifecycle_table: Path,
    link_summary: Path,
    proxy_calibration: Path,
    output: Path | None = None,
) -> dict[str, Any]:
    manifest = _load(manifest_summary)
    gpu, cpu = _load(gpu_profile), _load(cpu_profile)
    capacity = _load(capacity_table)
    lifecycle = _load(lifecycle_table)
    links = _load(link_summary)
    proxy = _load(proxy_calibration)
    checks = {
        "all_eight_request_classes_present": len(manifest.get("class_counts", {})) == 8
        and min(manifest.get("class_counts", {"missing": 0}).values()) > 0,
        "gpu_profile_is_formal_cloudsen12": gpu.get("profile_status")
        == "formal_cloudsen12_validation_subset",
        "cpu_profile_is_formal_cloudsen12": cpu.get("profile_status")
        == "formal_cloudsen12_validation_subset",
        "capacity_table_is_formal": capacity.get("profile_status")
        == "formal_mapped_from_cloudsen12",
        "four_lifecycle_nodes_present": len(lifecycle.get("rows", [])) == 4,
        "link_calibration_error_le_5pct": links.get("max_calibration_relative_error", 1) <= 0.05,
        "link_event_invariants_hold": all(links.get("event_invariants", {}).values()),
        "proxy_acceptance_passed": all(proxy.get("acceptance", {}).values()),
    }
    paths = (
        manifest_summary,
        gpu_profile,
        cpu_profile,
        capacity_table,
        lifecycle_table,
        link_summary,
        proxy_calibration,
    )
    result = {
        "schema_version": 1,
        "calibration_gate_passed": all(checks.values()),
        "checks": checks,
        "frozen_inputs": [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in paths
        ],
        "experiment_barrier": (
            "Calibration is ready. Do not run formal ablations or academic comparisons "
            "until the user explicitly instructs the next stage."
        ),
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
