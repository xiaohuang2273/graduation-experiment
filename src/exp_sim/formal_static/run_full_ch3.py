from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..ablation.models import default_probabilities, heterogeneous_probabilities
from ..des import load_hardware_specs
from ..orbit import generate_orbit_trajectory, make_static_snapshot
from .baselines import (
    solve_gaha,
    solve_lp_relax_round,
    solve_modpg,
    solve_qrp_leo,
    solve_random_feasible,
)
from .evaluator import verify_static_solution_with_des
from .experiments import branch_probabilities
from .model import FormalProfile, FormalScenario, FormalStaticConfig
from .solver import SearchParameters, solve_pa_mip

ROOT = Path(__file__).resolve().parents[3]

COMPARISON_METHODS = (
    "PA-MIP",
    "ModPG",
    "GAHA",
    "QRP-LEO-Adapted",
    "LP-Relax-Round",
    "Random-Feasible",
)

ABLATION_VARIANTS = {
    "PA-MIP": FormalStaticConfig(),
    "PA-MIP w/o PA": FormalStaticConfig(probability_affinity=False),
    "PA-MIP w/o AR": FormalStaticConfig(adaptive_replicas=False),
    "PA-MIP w/o ALNS": FormalStaticConfig(alns=False),
    "PA-MIP w/o Marginal": FormalStaticConfig(marginal_flow=False),
}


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


def _build_scenario_specs() -> list[dict[str, Any]]:
    """Build realistic Chapter 3 scenario suite (S1-S5) using physical ISL & Walker topologies."""
    base_prob = heterogeneous_probabilities(0.65)
    specs: list[dict[str, Any]] = []

    # S1a: Load scaling under realistic 200 Mbps ISL
    for total_load in (2.0, 4.0, 8.0, 12.0, 16.0):
        specs.append(
            {
                "group": "S1_load",
                "scenario_id": f"s1_load_{total_load:g}",
                "factor_name": "load_rps",
                "factor_value": total_load,
                "source_rates": [total_load / 4.0] * 4,
                "class_probabilities": [list(r) for r in base_prob],
                "capacity_multiplier": [1.0, 1.0, 1.0, 1.0],
                "bandwidth_mbps": 200.0,
                "propagation_ms": 15.0,
                "topology": "full",
            }
        )

    # S1b: Spatial source concentration (fixed total rate = 8 req/s)
    for label, val, weights in (
        ("uniform", 0.0, (0.25, 0.25, 0.25, 0.25)),
        ("dual_hotspot", 1.0, (0.40, 0.40, 0.10, 0.10)),
        ("single_hotspot", 2.0, (0.64, 0.12, 0.12, 0.12)),
    ):
        specs.append(
            {
                "group": "S1_spatial",
                "scenario_id": f"s1_spatial_{label}",
                "factor_name": "source_concentration",
                "factor_value": val,
                "source_rates": [8.0 * w for w in weights],
                "class_probabilities": [list(r) for r in base_prob],
                "capacity_multiplier": [1.0, 1.0, 1.0, 1.0],
                "bandwidth_mbps": 200.0,
                "propagation_ms": 15.0,
                "topology": "full",
            }
        )

    # S2a: Source joint probability heterogeneity (fixed total rate = 6 req/s, 150 Mbps ISL)
    for level in (0.0, 0.3, 0.6, 0.9):
        specs.append(
            {
                "group": "S2_source_prob",
                "scenario_id": f"s2_source_prob_{level:g}",
                "factor_name": "source_probability_difference",
                "factor_value": level,
                "source_rates": [1.5] * 4,
                "class_probabilities": [list(r) for r in heterogeneous_probabilities(level)],
                "capacity_multiplier": [1.0, 1.0, 1.0, 1.0],
                "bandwidth_mbps": 150.0,
                "propagation_ms": 20.0,
                "topology": "full",
            }
        )

    # S2b: Branch probability concentration
    for level in (0.0, 0.3, 0.6, 0.9):
        specs.append(
            {
                "group": "S2_branch_prob",
                "scenario_id": f"s2_branch_prob_{level:g}",
                "factor_name": "branch_probability_concentration",
                "factor_value": level,
                "source_rates": [1.5] * 4,
                "class_probabilities": [list(r) for r in branch_probabilities(level)],
                "capacity_multiplier": [1.0, 1.0, 1.0, 1.0],
                "bandwidth_mbps": 150.0,
                "propagation_ms": 20.0,
                "topology": "full",
            }
        )

    # S3a: Realistic ISL bandwidth tiers (50, 100, 200, 500 Mbps)
    for bw, prop in ((50.0, 40.0), (100.0, 25.0), (200.0, 15.0), (500.0, 8.0)):
        specs.append(
            {
                "group": "S3_bandwidth",
                "scenario_id": f"s3_bw_{bw:g}",
                "factor_name": "bandwidth_mbps",
                "factor_value": bw,
                "source_rates": [1.0] * 4,
                "class_probabilities": [list(r) for r in base_prob],
                "capacity_multiplier": [1.0, 1.0, 1.0, 1.0],
                "bandwidth_mbps": bw,
                "propagation_ms": prop,
                "topology": "full",
            }
        )

    # S3b: Directed multi-hop topologies & Walker orbit snapshots
    for topo_idx, topo in enumerate(("full", "sparse_mesh", "ring", "walker_t30s")):
        specs.append(
            {
                "group": "S3_topology",
                "scenario_id": f"s3_topo_{topo}",
                "factor_name": "topology_index",
                "factor_value": float(topo_idx),
                "source_rates": [1.5] * 4,
                "class_probabilities": [list(r) for r in base_prob],
                "capacity_multiplier": [1.0, 1.0, 1.0, 1.0],
                "bandwidth_mbps": 150.0,
                "propagation_ms": 15.0,
                "topology": topo,
            }
        )

    # S3c: Compute heterogeneity under high bandwidth
    for level in (0.0, 0.33, 0.66, 1.0):
        mults = [
            float(1.0 + level * delta) for delta in (-0.55, 0.0, -0.35, 0.45)
        ]
        specs.append(
            {
                "group": "S3_heterogeneity",
                "scenario_id": f"s3_het_{level:g}",
                "factor_name": "node_heterogeneity",
                "factor_value": level,
                "source_rates": [10.0] * 4,
                "class_probabilities": [list(r) for r in base_prob],
                "capacity_multiplier": mults,
                "bandwidth_mbps": 2000.0,
                "propagation_ms": 10.0,
                "topology": "full",
            }
        )

    return specs


def _materialize_scenario(spec: dict[str, Any]) -> FormalScenario:
    topo = spec.get("topology", "full")
    snap = None
    probs = tuple(tuple(row) for row in spec["class_probabilities"])
    if topo == "walker_t30s":
        snap = generate_orbit_trajectory(
            num_nodes=4,
            num_slots=10,
            slot_duration_s=10.0,
            metadata_dir=ROOT / "data/raw/cloudsen12_v1/metadata",
        )[3]
        probs = tuple(snap.source_class_probabilities[n] for n in snap.nodes)
    elif topo in ("sparse_mesh", "ring", "directed_ring"):
        snap = make_static_snapshot(
            bandwidth_mbps=float(spec["bandwidth_mbps"]),
            propagation_ms=float(spec["propagation_ms"]),
            topology=topo,
        )
    return FormalScenario(
        scenario_id=str(spec["scenario_id"]),
        factor_name=str(spec["factor_name"]),
        factor_value=float(spec["factor_value"]),
        source_rates=tuple(float(v) for v in spec["source_rates"]),
        class_probabilities=probs,
        capacity_multiplier=tuple(float(v) for v in spec["capacity_multiplier"]),
        bandwidth_mbps=float(spec["bandwidth_mbps"]),
        propagation_ms=float(spec["propagation_ms"]),
        network_snapshot=snap,
    )


def _worker_run(task: dict[str, Any]) -> dict[str, Any]:
    spec = task["spec"]
    scenario = _materialize_scenario(spec)
    profile = FormalProfile.load(
        ROOT / "artifacts/p1/capacity_cloudsen12.json",
        ROOT / "configs/nodes.yaml",
        ROOT / "configs/formal_ch3.yaml",
    )
    method = str(task["method"])
    seed = int(task["seed"])
    budget = int(task["budget"])
    mode = str(task["mode"])
    params = SearchParameters(
        iterations=35,
        evaluation_budget=budget,
        chunks_per_demand=2,
        maximum_paths=16,
    )

    if mode == "ablation":
        cfg = ABLATION_VARIANTS[method]
        sol = solve_pa_mip(
            scenario,
            profile,
            cfg,
            seed=seed,
            parameters=params,
            fixed_replicas=(2, 2, 2, 2, 2, 2, 2, 2),
        )
    else:
        if method == "PA-MIP":
            sol = solve_pa_mip(scenario, profile, FormalStaticConfig(), seed=seed, parameters=params)
        elif method == "ModPG":
            sol = solve_modpg(scenario, profile, parameters=params)
        elif method == "GAHA":
            sol = solve_gaha(scenario, profile, seed=seed, evaluation_budget=budget, parameters=params)
        elif method == "QRP-LEO-Adapted":
            sol = solve_qrp_leo(scenario, profile, parameters=params)
        elif method == "LP-Relax-Round":
            sol = solve_lp_relax_round(scenario, profile, seed=seed, rounding_trials=20, parameters=params)
        elif method == "Random-Feasible":
            sol = solve_random_feasible(scenario, profile, seed=seed, trials=30, parameters=params)
        else:
            raise ValueError(f"unknown method {method}")

    alloc = sol.allocation
    return {
        "mode": mode,
        "group": spec["group"],
        "scenario_id": scenario.scenario_id,
        "factor_name": scenario.factor_name,
        "factor_value": scenario.factor_value,
        "seed": seed,
        "method": method,
        "evaluation_budget": budget,
        "feasible": int(sol.feasible),
        "mean_latency_ms": sol.mean_latency_ms,
        "p95_latency_ms": sol.p95_latency_ms,
        "compute_latency_ms": alloc.compute_latency_ms if alloc else float("inf"),
        "network_latency_ms": alloc.network_latency_ms if alloc else float("inf"),
        "cross_node_mib_per_s": sol.cross_node_mib_per_s,
        "instance_count": sol.instance_count,
        "runtime_ms": sol.runtime_ms,
        "evaluations": sol.evaluations,
        "constraint_violations": int(sol.reason.startswith("independent_validation")),
        "reason": sol.reason,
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
                str(r["group"]),
                str(r["scenario_id"]),
                str(r["factor_name"]),
                float(r["factor_value"]),
                str(r["method"]),
                int(r["evaluation_budget"]),
            )
            for r in rows
        }
    )
    out: list[dict[str, Any]] = []
    for gi, (mode, grp, sid, fname, fval, method, budget) in enumerate(keys):
        sub = [
            r
            for r in rows
            if r["mode"] == mode
            and r["scenario_id"] == sid
            and r["method"] == method
            and int(r["evaluation_budget"]) == budget
        ]
        n_f, feas_mean, feas_lo, feas_hi = _bootstrap_ci(
            [float(r["feasible"]) for r in sub], seed=10_000 + gi
        )
        feas_sub = [r for r in sub if int(r["feasible"]) == 1]
        n_l, lat_mean, lat_lo, lat_hi = _bootstrap_ci(
            [float(r["mean_latency_ms"]) for r in feas_sub], seed=20_000 + gi
        )
        _, p95_mean, p95_lo, p95_hi = _bootstrap_ci(
            [float(r["p95_latency_ms"]) for r in feas_sub], seed=30_000 + gi
        )
        _, inst_mean, inst_lo, inst_hi = _bootstrap_ci(
            [float(r["instance_count"]) for r in feas_sub], seed=40_000 + gi
        )
        _, net_mean, _, _ = _bootstrap_ci(
            [float(r["cross_node_mib_per_s"]) for r in feas_sub], seed=50_000 + gi
        )
        _, rt_mean, _, _ = _bootstrap_ci(
            [float(r["runtime_ms"]) for r in sub], seed=60_000 + gi
        )
        out.append(
            {
                "mode": mode,
                "group": grp,
                "scenario_id": sid,
                "factor_name": fname,
                "factor_value": fval,
                "method": method,
                "evaluation_budget": budget,
                "n_total": n_f,
                "n_feasible": n_l,
                "feasible_rate": feas_mean,
                "feasible_ci95_lo": feas_lo,
                "feasible_ci95_hi": feas_hi,
                "mean_latency_ms": lat_mean,
                "latency_ci95_lo": lat_lo,
                "latency_ci95_hi": lat_hi,
                "p95_latency_ms": p95_mean,
                "instance_count_mean": inst_mean,
                "instance_ci95_lo": inst_lo,
                "instance_ci95_hi": inst_hi,
                "cross_node_mib_s": net_mean,
                "runtime_ms_mean": rt_mean,
                "violations": sum(int(r["constraint_violations"]) for r in sub),
            }
        )
    return out


def run_all_chapter3(
    *,
    output: Path,
    repetitions: int = 30,
    workers: int = 16,
    budget: int = 180,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    specs = _build_scenario_specs()
    tasks: list[dict[str, Any]] = []

    # 1. Comparison tasks across all S1-S3 scenarios
    for spec in specs:
        for method in COMPARISON_METHODS:
            # Deterministic methods (ModPG, QRP-LEO-Adapted) give identical output per seed; still pair cleanly
            n_seeds = 1 if method in ("ModPG", "QRP-LEO-Adapted") else repetitions
            for seed in range(n_seeds):
                tasks.append(
                    {
                        "mode": "comparison",
                        "spec": spec,
                        "method": method,
                        "seed": seed,
                        "budget": budget,
                    }
                )

    # 2. S4 Realistic Ablation tasks (S1_load + S2_source_prob + S3_bandwidth + S3_topology)
    ablation_groups = {"S1_load", "S2_source_prob", "S3_bandwidth", "S3_topology"}
    for spec in specs:
        if spec["group"] not in ablation_groups:
            continue
        for variant in ABLATION_VARIANTS:
            n_seeds = 1 if variant == "PA-MIP w/o ALNS" else repetitions
            for seed in range(n_seeds):
                tasks.append(
                    {
                        "mode": "ablation",
                        "spec": spec,
                        "method": variant,
                        "seed": seed,
                        "budget": budget,
                    }
                )

    # 3. S5 Search-budget sensitivity (50, 100, 180, 300) on realistic 150 Mbps sparse topology & 8 req/s load
    s5_spec = next(s for s in specs if s["scenario_id"] == "s1_load_8")
    for b in (50, 100, 180, 300):
        for method in ("PA-MIP", "GAHA", "LP-Relax-Round"):
            for seed in range(repetitions):
                tasks.append(
                    {
                        "mode": "s5_budget",
                        "spec": {
                            **s5_spec,
                            "group": "S5_budget",
                            "scenario_id": f"s5_budget_{b}",
                            "factor_name": "evaluation_budget",
                            "factor_value": float(b),
                        },
                        "method": method,
                        "seed": seed,
                        "budget": b,
                    }
                )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw_rows = list(ex.map(_worker_run, tasks, chunksize=4))

    # Replicate deterministic 1-seed runs across paired seeds 0..repetitions-1 for clean paired tables
    expanded: list[dict[str, Any]] = []
    for row in raw_rows:
        if (
            (row["mode"] == "comparison" and row["method"] in ("ModPG", "QRP-LEO-Adapted"))
            or (row["mode"] == "ablation" and row["method"] == "PA-MIP w/o ALNS")
        ):
            for s in range(repetitions):
                expanded.append({**row, "seed": s})
        else:
            expanded.append(row)

    _write_csv(output / "raw" / "runs.csv", expanded)
    summary = _summarize(expanded)
    _write_csv(output / "statistics" / "summary_bootstrap_95ci.csv", summary)

    # 4. Static proxy vs DES stochastic verification on 4 representative realistic scenarios
    profile = FormalProfile.load(
        ROOT / "artifacts/p1/capacity_cloudsen12.json",
        ROOT / "configs/nodes.yaml",
        ROOT / "configs/formal_ch3.yaml",
    )
    hw = load_hardware_specs()
    des_rows: list[dict[str, Any]] = []
    for sid in ("s1_load_4", "s1_load_8", "s3_bw_100", "s3_topo_sparse_mesh", "s3_topo_walker_t30s"):
        spec = next(s for s in specs if s["scenario_id"] == sid)
        sc = _materialize_scenario(spec)
        params = SearchParameters(iterations=30, evaluation_budget=budget, chunks_per_demand=2, maximum_paths=16)
        sol = solve_pa_mip(sc, profile, FormalStaticConfig(), seed=0, parameters=params)
        chk = verify_static_solution_with_des(sol, sc, hw, duration_s=50.0, warmup_s=8.0, seed=0)
        des_rows.append({"scenario_id": sid, **chk})
    _write_csv(output / "statistics" / "des_proxy_verification.csv", des_rows)

    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(
            {
                "experiment": "formal_chapter3_realistic_suite",
                "repetitions": repetitions,
                "workers": workers,
                "evaluation_budget": budget,
                "comparison_methods": list(COMPARISON_METHODS),
                "ablation_variants": list(ABLATION_VARIANTS),
                "scenario_count": len(specs),
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full realistic Chapter 3 formal suite")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/formal/chapter3_realistic")
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--budget", type=int, default=180)
    args = parser.parse_args()
    run_all_chapter3(
        output=args.output,
        repetitions=args.repetitions,
        workers=args.workers,
        budget=args.budget,
    )


if __name__ == "__main__":
    main()
