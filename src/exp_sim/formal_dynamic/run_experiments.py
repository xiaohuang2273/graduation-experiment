from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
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
from .baselines import (
    DynaQPMMController,
    HoldController,
    ReactiveThresholdController,
    SADPChainController,
    SCLGController,
)
from .mpc import DualTimescaleMPCController, MPCConfig
from .predictor import OrbitBusinessPredictor, PredictorConfig

DYNAMIC_METHODS = (
    "Full-Two-Scale",
    "SC-LG",
    "Dyna-Q-PMM",
    "SADP-Chain-Adapted",
    "Reactive",
    "Hold",
)

DYNAMIC_ABLATIONS = (
    "Full-Two-Scale",
    "w/o PlanPrior",
    "w/o CostTrigger",
    "w/o IncrementalRepair",
    "w/o BiasCorrection",
)


@dataclass(frozen=True, slots=True)
class DynamicScenarioSpec:
    scenario_id: str
    category: str
    num_slots: int = 18
    slot_duration_s: float = 10.0
    base_rate_rps: float = 2.0
    peak_bw_mbps: float = 140.0
    outages: tuple[OutageWindow, ...] = ()
    burst_windows: tuple[tuple[float, float, float, str | None], ...] = ()
    battery_scale: float = 0.25
    cached_weights: bool = True
    error_fraction: float = 0.0
    error_type: str = "zero_mean"


def build_d1_mismatch_scenarios() -> list[DynamicScenarioSpec]:
    """D1: 7 controlled dynamic mismatch scenarios (Thesis §4.5.2)."""
    return [
        DynamicScenarioSpec(
            "d1_hotspot_shift",
            "mismatch",
            base_rate_rps=2.0,
            peak_bw_mbps=140.0,
            burst_windows=((30.0, 90.0, 2.4, "S1"), (90.0, 150.0, 2.4, "S2")),
        ),
        DynamicScenarioSpec(
            "d1_short_burst",
            "mismatch",
            base_rate_rps=1.8,
            peak_bw_mbps=160.0,
            burst_windows=((60.0, 80.0, 3.2, "S1"),),
        ),
        DynamicScenarioSpec(
            "d1_sustained_growth",
            "mismatch",
            base_rate_rps=2.2,
            peak_bw_mbps=140.0,
            burst_windows=((30.0, 170.0, 2.5, "S1"), (60.0, 170.0, 2.0, "S2")),
        ),
        DynamicScenarioSpec(
            "d1_partial_link_outage",
            "mismatch",
            base_rate_rps=2.0,
            peak_bw_mbps=150.0,
            outages=(OutageWindow("S1", "S4", start_s=40.0, end_s=130.0),),
        ),
        DynamicScenarioSpec(
            "d1_low_battery_eclipse",
            "mismatch",
            base_rate_rps=2.0,
            peak_bw_mbps=150.0,
            battery_scale=0.06,
            burst_windows=((40.0, 130.0, 1.8, "S3"),),
        ),
        DynamicScenarioSpec(
            "d1_uncached_cold_migration",
            "mismatch",
            base_rate_rps=2.0,
            peak_bw_mbps=140.0,
            cached_weights=False,
            burst_windows=((30.0, 140.0, 2.4, "S1"),),
        ),
        DynamicScenarioSpec(
            "d1_combined_stress",
            "mismatch",
            base_rate_rps=2.4,
            peak_bw_mbps=140.0,
            outages=(OutageWindow("S1", "S4", start_s=50.0, end_s=140.0),),
            burst_windows=((30.0, 160.0, 2.5, "S1"), (60.0, 170.0, 2.2, "S2")),
            battery_scale=0.15,
        ),
    ]


def _make_controller(
    name: str,
    snapshots: list[Any],
    spec: DynamicScenarioSpec,
    seed: int,
) -> Any:
    if name == "Full-Two-Scale":
        pred = OrbitBusinessPredictor(
            snapshots,
            config=PredictorConfig(
                horizon_slots=4,
                use_plan_prior=True,
                use_bias_correction=True,
                error_fraction=spec.error_fraction,
                error_type=spec.error_type,
                seed=seed,
            ),
        )
        return DualTimescaleMPCController(
            pred,
            config=MPCConfig(
                horizon_slots=4,
                beam_width=4,
                cached_weights=spec.cached_weights,
                max_actions_per_period=4,
                seed=seed,
            ),
        )
    if name == "w/o PlanPrior":
        pred = OrbitBusinessPredictor(
            snapshots,
            config=PredictorConfig(
                horizon_slots=4,
                use_plan_prior=False,
                use_bias_correction=True,
                seed=seed,
            ),
        )
        return DualTimescaleMPCController(
            pred,
            config=MPCConfig(
                horizon_slots=4,
                beam_width=4,
                cached_weights=spec.cached_weights,
                max_actions_per_period=4,
                seed=seed,
            ),
        )
    if name == "w/o CostTrigger":
        pred = OrbitBusinessPredictor(
            snapshots, config=PredictorConfig(horizon_slots=4, seed=seed)
        )
        return DualTimescaleMPCController(
            pred,
            config=MPCConfig(
                horizon_slots=4,
                beam_width=4,
                use_cost_awareness=False,
                use_net_gain_trigger=False,
                cached_weights=spec.cached_weights,
                max_actions_per_period=4,
                seed=seed,
            ),
        )
    if name == "w/o IncrementalRepair":
        pred = OrbitBusinessPredictor(
            snapshots, config=PredictorConfig(horizon_slots=4, seed=seed)
        )
        return DualTimescaleMPCController(
            pred,
            config=MPCConfig(
                horizon_slots=4,
                beam_width=4,
                use_incremental_repair=False,
                cached_weights=spec.cached_weights,
                max_actions_per_period=4,
                seed=seed,
            ),
        )
    if name == "w/o BiasCorrection":
        pred = OrbitBusinessPredictor(
            snapshots,
            config=PredictorConfig(
                horizon_slots=4,
                use_plan_prior=True,
                use_bias_correction=False,
                seed=seed,
            ),
        )
        return DualTimescaleMPCController(
            pred,
            config=MPCConfig(
                horizon_slots=4,
                beam_width=4,
                cached_weights=spec.cached_weights,
                max_actions_per_period=4,
                seed=seed,
            ),
        )
    if name == "SC-LG":
        return SCLGController(cached_weights=spec.cached_weights, seed=seed)
    if name == "Dyna-Q-PMM":
        return DynaQPMMController(cached_weights=spec.cached_weights, seed=seed)
    if name == "SADP-Chain-Adapted":
        return SADPChainController(cached_weights=spec.cached_weights)
    if name == "Reactive":
        return ReactiveThresholdController(cached_weights=spec.cached_weights)
    if name == "Hold":
        return HoldController()
    raise ValueError(f"unknown dynamic controller: {name}")


def run_dynamic_suite(
    *,
    output: Path,
    scenarios: list[DynamicScenarioSpec],
    methods: tuple[str, ...],
    repetitions: int = 5,
    metadata_dir: Path | None = Path("data/raw/cloudsen12_v1/metadata"),
) -> list[dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    init_dep = {("S4", s): 1 for s in SERVICES}

    for spec in scenarios:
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
            metadata_dir=metadata_dir,
            base_source_rate_rps=spec.base_rate_rps,
        )
        for seed in range(repetitions):
            arrivals = generate_request_trace(
                snaps,
                seed=seed,
                burst_windows=spec.burst_windows,
            )
            for method in methods:
                ctrl = _make_controller(method, snaps, spec, seed)
                sim = DiscreteEventSimulator(
                    hw,
                    snaps,
                    init_dep,
                    config=DESConfig(
                        seed=seed,
                        control_period_s=spec.slot_duration_s,
                        min_dwell_time_s=15.0,
                        max_actions_per_period=4,
                    ),
                    slow_controller=ctrl,
                )
                res = sim.run(arrivals)
                dec_times = getattr(ctrl, "decision_times_ms", [0.0])
                rows.append(
                    {
                        "scenario_id": spec.scenario_id,
                        "category": spec.category,
                        "seed": seed,
                        "method": method,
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
                    }
                )

    raw_path = output / "raw" / "runs.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "experiment": "formal_chapter4_dynamic",
                "methods": list(methods),
                "repetitions": repetitions,
                "scenarios": [s.scenario_id for s in scenarios],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run formal Chapter 4 dynamic experiments (D1-D4)")
    parser.add_argument("--output", type=Path, default=Path("artifacts/formal/chapter4_dynamic"))
    parser.add_argument("--suite", choices=("comparison", "ablation"), default="comparison")
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    methods = DYNAMIC_METHODS if args.suite == "comparison" else DYNAMIC_ABLATIONS
    run_dynamic_suite(
        output=args.output,
        scenarios=build_d1_mismatch_scenarios(),
        methods=methods,
        repetitions=args.repetitions,
    )


if __name__ == "__main__":
    main()
