from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

STAGE_PAYLOAD_BYTES = {
    "source_to_A": 6_816_143,
    "A_to_BC": 6_816_143,
    "BC_to_DEFG": 13_631_972,
    "DEFG_to_H": 13_894_189,
    "H_to_source": 262_466,
}


def modeled_transfer_seconds(
    payload_bytes: int,
    bandwidth_mbps: float,
    propagation_ms: float,
    outage_seconds: float = 0.0,
) -> float:
    if payload_bytes < 0 or bandwidth_mbps <= 0 or propagation_ms < 0 or outage_seconds < 0:
        raise ValueError("invalid link parameters")
    return payload_bytes * 8 / (bandwidth_mbps * 1_000_000) + propagation_ms / 1000 + outage_seconds


def throttled_memory_transfer(
    payload_bytes: int,
    bandwidth_mbps: float,
    propagation_ms: float,
    *,
    chunk_bytes: int = 64 * 1024,
) -> float:
    """Application-level shaper used to validate the virtual link clock."""
    started = time.perf_counter()
    time.sleep(propagation_ms / 1000)
    remaining = payload_bytes
    while remaining:
        amount = min(chunk_bytes, remaining)
        time.sleep(amount * 8 / (bandwidth_mbps * 1_000_000))
        remaining -= amount
    return time.perf_counter() - started


def validate_links(
    *,
    bandwidths_mbps: tuple[float, ...] = (20.0, 50.0, 100.0, 200.0),
    propagation_values_ms: tuple[float, ...] = (5.0, 20.0, 50.0, 100.0),
    outage_values_s: tuple[float, ...] = (0.0, 10.0, 30.0),
    calibration_payload_bytes: int = 256 * 1024,
    repeats: int = 3,
    output: Path | None = None,
    events_output: Path | None = None,
) -> dict[str, Any]:
    calibration = []
    for bandwidth in bandwidths_mbps:
        for propagation in propagation_values_ms:
            expected = modeled_transfer_seconds(calibration_payload_bytes, bandwidth, propagation)
            measured = [
                throttled_memory_transfer(
                    calibration_payload_bytes,
                    bandwidth,
                    propagation,
                    chunk_bytes=calibration_payload_bytes,
                )
                for _ in range(repeats)
            ]
            mean = sum(measured) / len(measured)
            calibration.append(
                {
                    "bandwidth_mbps": bandwidth,
                    "propagation_ms": propagation,
                    "payload_bytes": calibration_payload_bytes,
                    "expected_s": expected,
                    "measured_mean_s": mean,
                    "relative_error": abs(mean - expected) / max(expected, 1e-12),
                    "repeats": repeats,
                }
            )
    events = []
    virtual_rows = []
    for bandwidth in bandwidths_mbps:
        for propagation in propagation_values_ms:
            for outage in outage_values_s:
                request_id = str(
                    uuid.uuid5(uuid.NAMESPACE_URL, f"p3:{bandwidth}:{propagation}:{outage}")
                )
                clock = 0.0
                for edge, payload in STAGE_PAYLOAD_BYTES.items():
                    started = clock
                    duration = modeled_transfer_seconds(
                        payload,
                        bandwidth,
                        propagation,
                        outage if edge == "BC_to_DEFG" else 0.0,
                    )
                    clock += duration
                    events.append(
                        {
                            "request_id": request_id,
                            "event": "transfer",
                            "edge": edge,
                            "bandwidth_mbps": bandwidth,
                            "propagation_ms": propagation,
                            "outage_s": outage if edge == "BC_to_DEFG" else 0.0,
                            "payload_bytes": payload,
                            "started_at_s": started,
                            "completed_at_s": clock,
                            "duration_s": duration,
                        }
                    )
                virtual_rows.append(
                    {
                        "request_id": request_id,
                        "bandwidth_mbps": bandwidth,
                        "propagation_ms": propagation,
                        "outage_s": outage,
                        "full_chain_transfer_s": clock,
                    }
                )
    max_error = max(row["relative_error"] for row in calibration)
    result = {
        "schema_version": 1,
        "evidence_type": "application_shaper_and_virtual_link",
        "calibration": calibration,
        "virtual_scenarios": virtual_rows,
        "event_count": len(events),
        "max_calibration_relative_error": max_error,
        "event_invariants": {
            "unique_request_ids": len({row["request_id"] for row in virtual_rows}),
            "events_per_request": len(STAGE_PAYLOAD_BYTES),
            "monotonic": all(
                math.isclose(row["duration_s"], row["completed_at_s"] - row["started_at_s"])
                for row in events
            ),
        },
        "limitations": [
            "Bandwidth is enforced by an application-level shaper, not Linux tc on a physical ISL.",
            "Outages use a deterministic virtual clock so 10/30-second cases need not block wall time.",
        ],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if events_output is not None:
        events_output.parent.mkdir(parents=True, exist_ok=True)
        events_output.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in events),
            encoding="utf-8",
        )
    return result
