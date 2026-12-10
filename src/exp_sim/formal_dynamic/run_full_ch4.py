from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..des import (
    DESConfig,
    DiscreteEventSimulator,
    SERVICES,
    generate_request_trace,
    load_hardware_specs,
)
from ..orbit import LinkBudgetModel, OutageWindow, generate_orbit_trajectory
from .mpc import DualTimescaleMPCController, MPCConfig
from .predictor import OrbitBusinessPredictor, PredictorConfig
from .run_experiments import (
    DYNAMIC_ABLATIONS,
    DYNAMIC_METHODS,
    DynamicScenarioSpec,
    _make_controller,
    build_d1_mismatch_scenarios,
)

ROOT = Path(__file__).resolve().parents[3]


def _bootstrap_ci(values: list[float], seed: int, resamples: int = 2000) -> tuple[int, float, float, float]:
    data = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if len(data) == 0:
        return 0, float("nan"), float("nan"), float("nan")
    mean = float(data.mean())
    if len(data) == 1:
        return 1, mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(data), size=(resamples, len(data)))
    sampled = data[idx].mean(axis=1)
    low, high = np.percentile(sampled, (2.5, 97.5))
    return len(data), mean, float(low), float(high)


def _worker_d_task(task: dict[str, Any]) -> dict[str, Any]:
    spec_d = task["spec"]
    outages = tuple(OutageWindow(**o) for o in spec_d["outages"])
    bursts = tuple(tuple(b) for b in spec_d["burst_windows"])
    spec = DynamicScenarioSpec(
        scenario_id=spec_d["scenario_id"],
        category=spec_d["category"],
        num_slots=int(spec_d["num_slots"]),
        slot_duration_s=float(spec_d["slot_duration_s"]),
        base_rate_rps=float(spec_d["base_rate_rps"]),
        peak_bw_mbps=float(spec_d["peak_bw_mbps"]),
        outages=outages,
        burst_windows=bursts,  # type: ignore[arg-type]
        battery_scale=float(spec_d["battery_scale"]),
        cached_weights=bool(spec_d["cached_weights"]),
        error_fraction=float(spec_d["error_fraction"]),
        error_type=str(spec_d["error_type"]),
    )
    seed = int(task["seed"])
    method = str(task["method"])
    mode = str(task["mode"])
    horizon = int(task.get("horizon_slots", 4))
    beam = int(task.get("beam_width", 4))
    ctrl_period = float(task.get("control_period_s", spec.slot_duration_s))

    hw = load_hardware_specs(battery_scale=spec.battery_scale)
    snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=spec.num_slots,
        slot_duration_s=spec.slot_duration_s,
        link_budget=LinkBudgetModel(
            peak_bandwidth_mbps=spec.peak_bw_mbps,
            min_bandwidth_mbps=40.0,
            acm_tiers_mbps=(40.0, 60.0, 80.0, 100.0, 120.0, spec.peak_bw_mbps),
        ),
        outages=spec.outages,
        metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
        base_source_rate_rps=spec.base_rate_rps,
    )
    arrivals = generate_request_trace(
        snaps,
        seed=seed,
        burst_windows=spec.burst_windows,
    )
    init_dep = {("S4", s): 1 for s in SERVICES}

    if mode == "D4_efficiency":
        pred = OrbitBusinessPredictor(
            snaps, config=PredictorConfig(horizon_slots=horizon, seed=seed)
        )
        ctrl = DualTimescaleMPCController(
            pred,
            config=MPCConfig(
                horizon_slots=horizon,
                beam_width=beam,
                cached_weights=spec.cached_weights,
                max_actions_per_period=4,
                seed=seed,
            ),
        )
    else:
        ctrl = _make_controller(method, snaps, spec, seed)

    sim = DiscreteEventSimulator(
        hw,
        snaps,
        init_dep,
        config=DESConfig(
            seed=seed,
            control_period_s=ctrl_period,
            min_dwell_time_s=15.0,
            max_actions_per_period=4,
        ),
        slow_controller=ctrl,
    )
    res = sim.run(arrivals)
    dec_times = getattr(ctrl, "decision_times_ms", [0.0])
    return {
        "mode": mode,
        "scenario_id": spec.scenario_id,
        "method": method,
        "seed": seed,
        "horizon_slots": horizon,
        "beam_width": beam,
        "error_fraction": spec.error_fraction,
        "error_type": spec.error_type,
        "cached_weights": int(spec.cached_weights),
        "cumulative_stay_request_s": res.cumulative_stay_request_s,
        "end_to_end_mean_ms": res.end_to_end_mean_ms,
        "end_to_end_p95_ms": res.end_to_end_p95_ms,
        "completion_rate": res.completion_rate,
        "terminal_backlog": res.terminal_backlog,
        "rejected_count": res.rejected_count,
        "reconfiguration_count": res.reconfiguration_count,
        "migration_bytes": res.migration_bytes,
        "constraint_violations": res.constraint_violations,
        "energy_violations": res.energy_violations,
        "min_soc_fraction": res.min_battery_soc_fraction,
        "decision_mean_ms": float(np.mean(dec_times)) if dec_times else 0.0,
        "decision_p95_ms": float(np.percentile(dec_times, 95)) if dec_times else 0.0,
        "timeout_count": int(getattr(ctrl, "timeout_count", 0)),
        "backlog_trace": res.backlog_trace if (mode == "D1_comparison" and spec.scenario_id == "d1_combined_stress" and seed < 5) else None,
    }


def _spec_to_dict(spec: DynamicScenarioSpec) -> dict[str, Any]:
    return {
        "scenario_id": spec.scenario_id,
        "category": spec.category,
        "num_slots": spec.num_slots,
        "slot_duration_s": spec.slot_duration_s,
        "base_rate_rps": spec.base_rate_rps,
        "peak_bw_mbps": spec.peak_bw_mbps,
        "outages": [asdict(o) for o in spec.outages],
        "burst_windows": [list(b) for b in spec.burst_windows],
        "battery_scale": spec.battery_scale,
        "cached_weights": spec.cached_weights,
        "error_fraction": spec.error_fraction,
        "error_type": spec.error_type,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted(
        {
            (
                str(r["mode"]),
                str(r["scenario_id"]),
                str(r["method"]),
                int(r["horizon_slots"]),
                int(r["beam_width"]),
                float(r["error_fraction"]),
                str(r["error_type"]),
                int(r["cached_weights"]),
            )
            for r in rows
        }
    )
    out: list[dict[str, Any]] = []
    for gi, key in enumerate(keys):
        mode, sid, method, hor, beam, efrac, etype, cached = key
        sub = [
            r
            for r in rows
            if (
                str(r["mode"]),
                str(r["scenario_id"]),
                str(r["method"]),
                int(r["horizon_slots"]),
                int(r["beam_width"]),
                float(r["error_fraction"]),
                str(r["error_type"]),
                int(r["cached_weights"]),
            )
            == key
        ]
        n, stay_m, stay_lo, stay_hi = _bootstrap_ci(
            [float(r["cumulative_stay_request_s"]) for r in sub], seed=10_000 + gi
        )
        _, e2e_m, e2e_lo, e2e_hi = _bootstrap_ci(
            [float(r["end_to_end_mean_ms"]) for r in sub], seed=20_000 + gi
        )
        _, p95_m, _, _ = _bootstrap_ci(
            [float(r["end_to_end_p95_ms"]) for r in sub], seed=30_000 + gi
        )
        _, comp_m, comp_lo, comp_hi = _bootstrap_ci(
            [float(r["completion_rate"]) for r in sub], seed=40_000 + gi
        )
        _, bl_m, bl_lo, bl_hi = _bootstrap_ci(
            [float(r["terminal_backlog"]) for r in sub], seed=50_000 + gi
        )
        _, act_m, _, _ = _bootstrap_ci(
            [float(r["reconfiguration_count"]) for r in sub], seed=60_000 + gi
        )
        _, dec_m, _, _ = _bootstrap_ci(
            [float(r["decision_mean_ms"]) for r in sub], seed=70_000 + gi
        )
        _, dec_p95, _, _ = _bootstrap_ci(
            [float(r["decision_p95_ms"]) for r in sub], seed=80_000 + gi
        )
        out.append(
            {
                "mode": mode,
                "scenario_id": sid,
                "method": method,
                "horizon_slots": hor,
                "beam_width": beam,
                "error_fraction": efrac,
                "error_type": etype,
                "cached_weights": cached,
                "n": n,
                "stay_mean": stay_m,
                "stay_ci95_lo": stay_lo,
                "stay_ci95_hi": stay_hi,
                "e2e_mean_ms": e2e_m,
                "e2e_ci95_lo": e2e_lo,
                "e2e_ci95_hi": e2e_hi,
                "p95_mean_ms": p95_m,
                "completion_rate_mean": comp_m,
                "completion_ci95_lo": comp_lo,
                "completion_ci95_hi": comp_hi,
                "terminal_backlog_mean": bl_m,
                "backlog_ci95_lo": bl_lo,
                "backlog_ci95_hi": bl_hi,
                "actions_mean": act_m,
                "decision_mean_ms": dec_m,
                "decision_p95_ms": dec_p95,
                "total_violations": sum(int(r["constraint_violations"]) for r in sub),
            }
        )
    return out


def run_all_chapter4(
    *,
    output: Path,
    repetitions: int = 30,
    workers: int = 16,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    d1_specs = build_d1_mismatch_scenarios()
    combined_spec = next(s for s in d1_specs if s.scenario_id == "d1_combined_stress")

    tasks: list[dict[str, Any]] = []
    # D1: 7 mismatch scenarios x 6 methods x repetitions
    for spec in d1_specs:
        sd = _spec_to_dict(spec)
        for method in DYNAMIC_METHODS:
            for seed in range(repetitions):
                tasks.append({"mode": "D1_comparison", "spec": sd, "method": method, "seed": seed})

    # D2: Prediction error (0%, 10%, 20%, 40% x zero_mean/biased) x transition cost (cached/uncached)
    for cached in (True, False):
        for etype in ("zero_mean", "biased"):
            for efrac in (0.0, 0.10, 0.20, 0.40):
                if efrac == 0.0 and etype == "biased":
                    continue
                d2_spec = DynamicScenarioSpec(
                    scenario_id=f"d2_err_{int(efrac*100)}_{etype}_{'warm' if cached else 'cold'}",
                    category="prediction_cost",
                    num_slots=combined_spec.num_slots,
                    slot_duration_s=combined_spec.slot_duration_s,
                    base_rate_rps=combined_spec.base_rate_rps,
                    peak_bw_mbps=combined_spec.peak_bw_mbps,
                    outages=combined_spec.outages,
                    burst_windows=combined_spec.burst_windows,
                    battery_scale=combined_spec.battery_scale,
                    cached_weights=cached,
                    error_fraction=efrac,
                    error_type=etype,
                )
                sd = _spec_to_dict(d2_spec)
                for seed in range(min(repetitions, 15)):
                    tasks.append(
                        {"mode": "D2_pred_cost", "spec": sd, "method": "Full-Two-Scale", "seed": seed}
                    )

    # D3: 5-variant dynamic ablation on 3 core mismatch scenarios (hotspot_shift, partial_link_outage, combined_stress)
    d3_ids = {"d1_hotspot_shift", "d1_partial_link_outage", "d1_combined_stress"}
    for spec in d1_specs:
        if spec.scenario_id not in d3_ids:
            continue
        sd = _spec_to_dict(spec)
        for variant in DYNAMIC_ABLATIONS:
            for seed in range(repetitions):
                tasks.append({"mode": "D3_ablation", "spec": sd, "method": variant, "seed": seed})

    # D4: Online efficiency (horizon_slots x beam_width)
    sd_comb = _spec_to_dict(combined_spec)
    for hor in (2, 4, 6):
        for beam in (2, 4, 8):
            for seed in range(min(repetitions, 10)):
                tasks.append(
                    {
                        "mode": "D4_efficiency",
                        "spec": sd_comb,
                        "method": "Full-Two-Scale",
                        "seed": seed,
                        "horizon_slots": hor,
                        "beam_width": beam,
                    }
                )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_worker_d_task, tasks, chunksize=4))

    # Extract backlog time-series for combined stress plotting
    trace_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    for row in results:
        btrace = row.pop("backlog_trace", None)
        clean_rows.append(row)
        if btrace:
            for point in btrace:
                trace_rows.append(
                    {
                        "scenario_id": row["scenario_id"],
                        "method": row["method"],
                        "seed": row["seed"],
                        "time_s": point["time_s"],
                        "backlog": point["backlog"],
                    }
                )

    _write_csv(output / "raw" / "runs.csv", clean_rows)
    if trace_rows:
        _write_csv(output / "raw" / "combined_backlog_traces.csv", trace_rows)
    _write_csv(output / "statistics" / "summary_bootstrap_95ci.csv", _summarize(clean_rows))
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "experiment": "formal_chapter4_full_suite",
                "repetitions": repetitions,
                "workers": workers,
                "methods": list(DYNAMIC_METHODS),
                "ablations": list(DYNAMIC_ABLATIONS),
                "total_runs": len(clean_rows),
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full formal Chapter 4 suite (D1-D4)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/formal/chapter4_dynamic")
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    run_all_chapter4(output=args.output, repetitions=args.repetitions, workers=args.workers)


if __name__ == "__main__":
    main()
