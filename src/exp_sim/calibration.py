from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


def _is_validation(sample_id: str) -> bool:
    value = int(hashlib.sha256(sample_id.encode()).hexdigest()[:8], 16)
    return value % 10 >= 7


def _chain_services(request_class: str) -> tuple[str, str, str, str]:
    illumination, terrain = request_class.split("__", maxsplit=1)
    return (
        "A",
        "B" if illumination == "regular" else "C",
        {"water": "D", "coast": "E", "desert": "F", "other_land": "G"}[terrain],
        "H",
    )


def calibrate_executor_proxy(
    *,
    profile_path: Path,
    arrival_interval_ms: float = 25.0,
    output: Path | None = None,
) -> dict[str, Any]:
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    rows = profile.get("sample_stage_measurements", [])
    if not rows:
        raise ValueError("profile has no sample_stage_measurements; rerun profile-p1-cloudsen")
    calibration = [row for row in rows if not _is_validation(row["sample_id"])]
    validation = [row for row in rows if _is_validation(row["sample_id"])]
    if not calibration or not validation:
        raise ValueError("deterministic calibration split is empty")
    service_means = {}
    stage_errors = {}
    for service in "ABCDEFGH":
        key = f"{service}_ms"
        train_values = [float(row[key]) for row in calibration if key in row]
        test_values = [float(row[key]) for row in validation if key in row]
        if not train_values or not test_values:
            continue
        estimate = statistics.fmean(train_values)
        errors = [abs(value - estimate) for value in test_values]
        service_means[service] = estimate
        stage_errors[service] = {
            "validation_samples": len(test_values),
            "mae_ms": statistics.fmean(errors),
            "relative_mae": statistics.fmean(
                error / max(value, 1e-9) for error, value in zip(errors, test_values, strict=True)
            ),
        }
    actual_service = []
    predicted_service = []
    per_request = []
    for row in validation:
        chain = _chain_services(row["request_class"])
        actual = sum(float(row[f"{service}_ms"]) for service in chain)
        predicted = sum(service_means[service] for service in chain)
        actual_service.append(actual)
        predicted_service.append(predicted)
        per_request.append(
            {
                "sample_id": row["sample_id"],
                "request_class": row["request_class"],
                "actual_service_ms": actual,
                "predicted_service_ms": predicted,
                "absolute_error_ms": abs(predicted - actual),
            }
        )

    actual_completion = []
    predicted_completion = []
    actual_previous = predicted_previous = 0.0
    for index, (actual, predicted) in enumerate(
        zip(actual_service, predicted_service, strict=True)
    ):
        arrival = index * arrival_interval_ms
        actual_previous = max(arrival, actual_previous) + actual
        predicted_previous = max(arrival, predicted_previous) + predicted
        actual_completion.append(actual_previous)
        predicted_completion.append(predicted_previous)
    sample_times = [index * arrival_interval_ms for index in range(len(validation))]
    actual_backlog = [
        sum(
            index * arrival_interval_ms <= now < completed
            for index, completed in enumerate(actual_completion)
        )
        for now in sample_times
    ]
    predicted_backlog = [
        sum(
            index * arrival_interval_ms <= now < completed
            for index, completed in enumerate(predicted_completion)
        )
        for now in sample_times
    ]
    full_chain_relative_error = statistics.fmean(
        abs(predicted - actual) / max(actual, 1e-9)
        for actual, predicted in zip(actual_service, predicted_service, strict=True)
    )
    completion_mae = statistics.fmean(
        abs(left - right)
        for left, right in zip(actual_completion, predicted_completion, strict=True)
    )
    backlog_mae = statistics.fmean(
        abs(left - right) for left, right in zip(actual_backlog, predicted_backlog, strict=True)
    )
    result = {
        "schema_version": 1,
        "profile": str(profile_path),
        "profile_manifest_sha256": profile.get("manifest_sha256"),
        "split_rule": "sha256(sample_id) mod 10: 0-6 calibration, 7-9 validation",
        "calibration_samples": len(calibration),
        "validation_samples": len(validation),
        "service_mean_ms": service_means,
        "stage_validation": stage_errors,
        "full_chain_relative_error": full_chain_relative_error,
        "arrival_interval_ms": arrival_interval_ms,
        "completion_time_mae_ms": completion_mae,
        "backlog_curve_mae_requests": backlog_mae,
        "acceptance": {
            "full_chain_relative_error_le_0_15": full_chain_relative_error <= 0.15,
            "backlog_mae_le_2_requests": backlog_mae <= 2.0,
        },
        "per_request": per_request,
        "backlog_trace": [
            {
                "time_ms": now,
                "executor": actual,
                "proxy": predicted,
            }
            for now, actual, predicted in zip(
                sample_times, actual_backlog, predicted_backlog, strict=True
            )
        ],
        "limitations": [
            "Calibration validates the S4 execution proxy only; S1-S3 remain mapped.",
            "This is a single-node service/queue validation; P3 separately validates link clocks.",
        ],
    }
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
