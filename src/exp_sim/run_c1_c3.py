from __future__ import annotations

import argparse
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .des import (
    DESConfig,
    DiscreteEventSimulator,
    SERVICES,
    generate_request_trace,
    load_hardware_specs,
)
from .formal_dynamic import (
    DualTimescaleMPCController,
    HoldController,
    MPCConfig,
    OrbitBusinessPredictor,
    PredictorConfig,
)
from .formal_static.baselines import solve_modpg
from .formal_static.model import FormalProfile, FormalScenario, FormalStaticConfig
from .formal_static.solver import SearchParameters, solve_pa_mip
from .orbit import LinkBudgetModel, OutageWindow, generate_orbit_trajectory

ROOT = Path(__file__).resolve().parents[2]


def _bootstrap_ci(values: list[float], seed: int, resamples: int = 2000) -> tuple[int, float, float, float]:
    data = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if len(data) == 0:
        return 0, float("nan"), float("nan"), float("nan")
    mean = float(data.mean())
    if len(data) == 1:
        return 1, mean, mean, mean
    rng = np.random.default_rng(seed)
    sampled = data[rng.integers(0, len(data), size=(resamples, len(data)))].mean(axis=1)
    low, high = np.percentile(sampled, (2.5, 97.5))
    return len(data), mean, float(low), float(high)


def _dep_matrix_to_dict(mat: np.ndarray, nodes: tuple[str, ...]) -> dict[tuple[str, str], int]:
    return {
        (nodes[ni], SERVICES[si]): int(mat[ni, si])
        for ni in range(len(nodes))
        for si in range(len(SERVICES))
        if mat[ni, si] > 0
    }


def _worker_c1(task: dict[str, Any]) -> dict[str, Any]:
    seed = int(task["seed"])
    init_method = str(task["init_method"])
    dyn_mode = str(task["dyn_mode"])
    dep_dict = {tuple(k): int(v) for k, v in task["init_dep"]}

    hw = load_hardware_specs(battery_scale=0.18)
    snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=18,
        slot_duration_s=10.0,
        link_budget=LinkBudgetModel(
            peak_bandwidth_mbps=140.0,
            min_bandwidth_mbps=40.0,
            acm_tiers_mbps=(40.0, 60.0, 80.0, 100.0, 120.0, 140.0),
        ),
        outages=(OutageWindow("S1", "S4", start_s=50.0, end_s=140.0),),
        metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
        base_source_rate_rps=2.2,
    )
    arrivals = generate_request_trace(
        snaps,
        seed=seed,
        burst_windows=((30.0, 160.0, 3.2, "S1"), (70.0, 170.0, 2.8, "S2")),
    )
    if dyn_mode == "MPC_ON":
        pred = OrbitBusinessPredictor(snaps, config=PredictorConfig(horizon_slots=4, seed=seed))
        ctrl: Any = DualTimescaleMPCController(
            pred, config=MPCConfig(horizon_slots=4, beam_width=4, max_actions_per_period=4, seed=seed)
        )
    else:
        ctrl = HoldController()

    sim = DiscreteEventSimulator(
        hw,
        snaps,
        dep_dict,
        config=DESConfig(seed=seed, control_period_s=10.0, min_dwell_time_s=15.0, max_actions_per_period=4),
        slow_controller=ctrl,
    )
    res = sim.run(arrivals)
    return {
        "combo": f"{init_method} + {dyn_mode}",
        "init_method": init_method,
        "dyn_mode": dyn_mode,
        "seed": seed,
        "cumulative_stay_request_s": res.cumulative_stay_request_s,
        "end_to_end_mean_ms": res.end_to_end_mean_ms,
        "end_to_end_p95_ms": res.end_to_end_p95_ms,
        "completion_rate": res.completion_rate,
        "terminal_backlog": res.terminal_backlog,
        "reconfiguration_count": res.reconfiguration_count,
        "migration_bytes": res.migration_bytes,
        "constraint_violations": res.constraint_violations,
    }


def run_c1_factorial(output: Path, repetitions: int = 30, workers: int = 16) -> list[dict[str, Any]]:
    """C1: 2x2 factorial design (PA-MIP vs ModPG initial deployment x Hold vs Full-Two-Scale MPC)."""
    output.mkdir(parents=True, exist_ok=True)
    profile = FormalProfile.load(
        ROOT / "artifacts/p1/capacity_cloudsen12.json",
        ROOT / "configs/nodes.yaml",
        ROOT / "configs/formal_ch3.yaml",
    )
    # Initial planning snapshot at moderate nominal rate (1.0 req/s per satellite, 220 Mbps)
    # Followed during runtime by severe ISL degradation (120 Mbps) + S1<->S4 outage + 3.5x hotspot surge!
    init_snaps = generate_orbit_trajectory(
        num_nodes=4,
        num_slots=2,
        slot_duration_s=10.0,
        link_budget=LinkBudgetModel(
            peak_bandwidth_mbps=220.0,
            min_bandwidth_mbps=60.0,
            acm_tiers_mbps=(60.0, 100.0, 140.0, 180.0, 220.0),
        ),
        metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
        base_source_rate_rps=1.0,
    )
    snap0 = init_snaps[0]
    init_sc = FormalScenario(
        "c1_initial",
        "c1",
        0.0,
        tuple(snap0.source_rates_rps[n] for n in snap0.nodes),
        tuple(snap0.source_class_probabilities[n] for n in snap0.nodes),
        network_snapshot=snap0,
    )
    params = SearchParameters(iterations=30, evaluation_budget=180, chunks_per_demand=2, maximum_paths=16)
    pa_sol = solve_pa_mip(init_sc, profile, FormalStaticConfig(), seed=0, parameters=params)
    modpg_sol = solve_modpg(init_sc, profile, parameters=params)

    deployments = {
        "PA-MIP": list(_dep_matrix_to_dict(pa_sol.deployment, snap0.nodes).items()),
        "ModPG": list(_dep_matrix_to_dict(modpg_sol.deployment, snap0.nodes).items()),
    }

    tasks = []
    for init_method, dep_items in deployments.items():
        for dyn_mode in ("Hold", "MPC_ON"):
            for seed in range(repetitions):
                tasks.append(
                    {
                        "init_method": init_method,
                        "dyn_mode": dyn_mode,
                        "init_dep": dep_items,
                        "seed": seed,
                    }
                )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_worker_c1, tasks, chunksize=4))

    raw_path = output / "c1_raw.csv"
    with raw_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for gi, combo in enumerate(sorted({r["combo"] for r in rows})):
        sub = [r for r in rows if r["combo"] == combo]
        n, stay_m, stay_lo, stay_hi = _bootstrap_ci(
            [float(r["cumulative_stay_request_s"]) for r in sub], seed=100 + gi
        )
        _, e2e_m, e2e_lo, e2e_hi = _bootstrap_ci(
            [float(r["end_to_end_mean_ms"]) for r in sub], seed=200 + gi
        )
        _, p95_m, _, _ = _bootstrap_ci(
            [float(r["end_to_end_p95_ms"]) for r in sub], seed=300 + gi
        )
        _, comp_m, comp_lo, comp_hi = _bootstrap_ci(
            [float(r["completion_rate"]) for r in sub], seed=400 + gi
        )
        _, bl_m, _, _ = _bootstrap_ci(
            [float(r["terminal_backlog"]) for r in sub], seed=500 + gi
        )
        _, act_m, _, _ = _bootstrap_ci(
            [float(r["reconfiguration_count"]) for r in sub], seed=600 + gi
        )
        summary.append(
            {
                "combo": combo,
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
                "actions_mean": act_m,
            }
        )

    sum_path = output / "c1_summary_bootstrap_95ci.csv"
    with sum_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return summary


def run_c3_scaling(output: Path, repetitions: int = 5) -> list[dict[str, Any]]:
    """C3: Constellation scaling for N=4, 8, 12, 16 under fixed_per_node & fixed_total."""
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for scaling_rule in ("fixed_per_node", "fixed_total"):
        for num_nodes in (4, 8, 12, 16):
            profile = FormalProfile.load(
                ROOT / "artifacts/p1/capacity_cloudsen12.json",
                ROOT / "configs/nodes.yaml",
                ROOT / "configs/formal_ch3.yaml",
                num_nodes=num_nodes,
                resource_scaling=scaling_rule,
            )
            snaps = generate_orbit_trajectory(
                num_nodes=num_nodes,
                num_slots=8,
                slot_duration_s=10.0,
                link_budget=LinkBudgetModel(
                    max_isl_range_km=4200.0,
                    peak_bandwidth_mbps=200.0,
                    min_bandwidth_mbps=60.0,
                    acm_tiers_mbps=(60.0, 100.0, 150.0, 200.0),
                ),
                metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
                base_source_rate_rps=0.8 if scaling_rule == "fixed_per_node" else (3.2 / num_nodes),
            )
            snap0 = snaps[0]
            sc = FormalScenario(
                f"c3_{scaling_rule}_n{num_nodes}",
                "num_nodes",
                float(num_nodes),
                tuple(snap0.source_rates_rps[n] for n in snap0.nodes),
                tuple(snap0.source_class_probabilities[n] for n in snap0.nodes),
                capacity_multiplier=(1.0,) * num_nodes,
                network_snapshot=snap0,
                nodes=snap0.nodes,
            )
            # Keep candidate paths bounded cleanly so large-N static search remains practical
            params = SearchParameters(
                iterations=12,
                evaluation_budget=40,
                chunks_per_demand=1,
                maximum_paths=8,
                repair_candidates=6,
            )
            static_times, static_lats, static_feas = [], [], []
            last_dep = None
            for seed in range(repetitions):
                sol = solve_pa_mip(sc, profile, FormalStaticConfig(), seed=seed, parameters=params)
                static_times.append(sol.runtime_ms)
                static_feas.append(float(sol.feasible))
                if sol.feasible:
                    static_lats.append(sol.mean_latency_ms)
                    last_dep = sol.deployment

            # Dynamic MPC scaling check on the same N-satellite constellation
            hw = load_hardware_specs(num_nodes=num_nodes, resource_scaling=scaling_rule)
            if last_dep is not None:
                init_dep = _dep_matrix_to_dict(last_dep, snap0.nodes)
            else:
                init_dep = {(snap0.nodes[-1], s): 1 for s in SERVICES}
            arrivals = generate_request_trace(
                snaps, seed=0, burst_windows=((20.0, 60.0, 2.0, "S1"),)
            )
            pred = OrbitBusinessPredictor(snaps, config=PredictorConfig(horizon_slots=3, seed=0))
            ctrl = DualTimescaleMPCController(
                pred,
                config=MPCConfig(
                    horizon_slots=3,
                    beam_width=3,
                    max_candidates_per_state=8,
                    max_actions_per_period=2,
                    seed=0,
                ),
            )
            res = DiscreteEventSimulator(
                hw,
                snaps,
                init_dep,
                config=DESConfig(seed=0, control_period_s=10.0, max_actions_per_period=2),
                slow_controller=ctrl,
            ).run(arrivals)
            rows.append(
                {
                    "scaling_rule": scaling_rule,
                    "num_nodes": num_nodes,
                    "static_feasible_rate": float(np.mean(static_feas)),
                    "static_mean_latency_ms": float(np.mean(static_lats)) if static_lats else float("nan"),
                    "static_solve_time_ms": float(np.mean(static_times)),
                    "dynamic_mpc_decision_mean_ms": float(np.mean(ctrl.decision_times_ms)) if ctrl.decision_times_ms else 0.0,
                    "dynamic_mpc_decision_p95_ms": float(np.percentile(ctrl.decision_times_ms, 95)) if ctrl.decision_times_ms else 0.0,
                    "dynamic_completion_rate": res.completion_rate,
                    "dynamic_stay_request_s": res.cumulative_stay_request_s,
                    "dynamic_timeout_count": ctrl.timeout_count,
                }
            )

    csv_path = output / "c3_scaling.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 5 C1 factorial and C3 scaling")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/formal/chapter5_c1_c3")
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    c1 = run_c1_factorial(args.output, repetitions=args.repetitions, workers=args.workers)
    print("C1 2x2 Factorial Summary:")
    for r in c1:
        print(r)
    c3 = run_c3_scaling(args.output, repetitions=5)
    print("C3 Scaling Summary:")
    for r in c3:
        print(r)


if __name__ == "__main__":
    main()
