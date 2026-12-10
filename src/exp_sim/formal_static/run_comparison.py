from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .baselines import (
    solve_gaha,
    solve_lp_relax_round,
    solve_modpg,
    solve_qrp_leo,
    solve_random_feasible,
)
from .comparison_experiments import generate_comparison_scenarios, search_budgets
from .model import FormalProfile, FormalScenario, FormalStaticConfig
from .solver import SearchParameters, solve_pa_mip

METHODS = (
    "PA-MIP",
    "ModPG",
    "GAHA",
    "QRP-LEO-Adapted",
    "LP-Relax-Round",
    "Random-Feasible",
)
BASELINE_METHODS = tuple(m for m in METHODS if m != "PA-MIP")


def _scenario_from_dict(data: dict[str, Any]) -> FormalScenario:
    return FormalScenario(
        scenario_id=data["scenario_id"],
        factor_name=data["factor_name"],
        factor_value=float(data["factor_value"]),
        source_rates=tuple(data["source_rates"]),
        class_probabilities=tuple(tuple(row) for row in data["class_probabilities"]),
        capacity_multiplier=tuple(data["capacity_multiplier"]),
        bandwidth_mbps=float(data["bandwidth_mbps"]),
        propagation_ms=float(data["propagation_ms"]),
        resource_multiplier=float(data["resource_multiplier"]),
    )


def _run_one(task: dict[str, Any]) -> dict[str, object]:
    scenario = _scenario_from_dict(task["scenario"])
    profile = FormalProfile.load(
        Path(task["profile"]), Path(task["nodes"]), Path(task["config"])
    )
    budget = int(task["evaluation_budget"])
    parameters = SearchParameters(
        iterations=100,
        chunks_per_demand=int(task["chunks"]),
        maximum_paths=int(task["maximum_paths"]),
        evaluation_budget=budget,
    )
    method = str(task["method"])
    seed = int(task["seed"])
    if method == "PA-MIP":
        result = solve_pa_mip(
            scenario,
            profile,
            FormalStaticConfig(),
            seed=seed,
            parameters=parameters,
        )
    elif method == "ModPG":
        result = solve_modpg(scenario, profile, parameters=parameters)
    elif method == "GAHA":
        result = solve_gaha(
            scenario,
            profile,
            seed=seed,
            evaluation_budget=budget,
            parameters=parameters,
        )
    elif method == "QRP-LEO-Adapted":
        result = solve_qrp_leo(scenario, profile, parameters=parameters)
    elif method == "LP-Relax-Round":
        result = solve_lp_relax_round(
            scenario,
            profile,
            seed=seed,
            rounding_trials=min(30, max(12, budget // 10)),
            parameters=parameters,
        )
    elif method == "Random-Feasible":
        result = solve_random_feasible(
            scenario,
            profile,
            seed=seed,
            trials=min(40, max(15, budget // 6)),
            parameters=parameters,
        )
    else:
        raise ValueError(f"unknown method {method}")
    allocation = result.allocation
    return {
        "scenario_id": scenario.scenario_id,
        "factor_name": scenario.factor_name,
        "factor_value": scenario.factor_value,
        "seed": seed,
        "method": method,
        "evaluation_budget": budget,
        "feasible": result.feasible,
        "mean_latency_ms": result.mean_latency_ms,
        "p95_latency_ms": result.p95_latency_ms,
        "compute_latency_ms": allocation.compute_latency_ms if allocation else float("inf"),
        "network_latency_ms": allocation.network_latency_ms if allocation else float("inf"),
        "cross_node_mib_per_s": result.cross_node_mib_per_s,
        "instance_count": result.instance_count,
        "max_pool_utilization": result.max_pool_utilization,
        "runtime_ms": result.runtime_ms,
        "first_feasible_ms": result.first_feasible_ms,
        "evaluations": result.evaluations,
        "constraint_violations": int(result.reason.startswith("independent_validation")),
        "reason": result.reason,
        "deployment": json.dumps(result.deployment.tolist(), separators=(",", ":")),
        "objective_trace": json.dumps(result.objective_trace, separators=(",", ":")),
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap(values: list[float], seed: int) -> tuple[int, float, float, float]:
    data = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if len(data) == 0:
        return 0, float("nan"), float("nan"), float("nan")
    mean = float(data.mean())
    if len(data) == 1:
        return 1, mean, mean, mean
    rng = np.random.default_rng(seed)
    sampled = data[rng.integers(0, len(data), size=(2_000, len(data)))].mean(axis=1)
    low, high = np.percentile(sampled, (2.5, 97.5))
    return len(data), mean, float(low), float(high)


def _summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keys = sorted(
        {
            (
                str(row["scenario_id"]),
                str(row["factor_name"]),
                float(row["factor_value"]),
                str(row["method"]),
                int(row["evaluation_budget"]),
            )
            for row in rows
        }
    )
    output: list[dict[str, object]] = []
    metrics = (
        "mean_latency_ms",
        "p95_latency_ms",
        "compute_latency_ms",
        "network_latency_ms",
        "cross_node_mib_per_s",
        "instance_count",
        "runtime_ms",
        "evaluations",
    )
    for group_index, (scenario_id, factor, value, method, budget) in enumerate(keys):
        group = [
            row
            for row in rows
            if row["scenario_id"] == scenario_id
            and row["method"] == method
            and int(row["evaluation_budget"]) == budget
        ]
        for metric_index, metric in enumerate(metrics):
            n, mean, low, high = _bootstrap(
                [float(row[metric]) for row in group],
                seed=411_001 + group_index * 101 + metric_index,
            )
            output.append(
                {
                    "scenario_id": scenario_id,
                    "factor_name": factor,
                    "factor_value": value,
                    "method": method,
                    "evaluation_budget": budget,
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "ci95_lower": low,
                    "ci95_upper": high,
                }
            )
        n, mean, low, high = _bootstrap(
            [float(bool(row["feasible"])) for row in group], seed=511_001 + group_index
        )
        output.append(
            {
                "scenario_id": scenario_id,
                "factor_name": factor,
                "factor_value": value,
                "method": method,
                "evaluation_budget": budget,
                "metric": "feasible_rate",
                "n": n,
                "mean": mean,
                "ci95_lower": low,
                "ci95_upper": high,
            }
        )
    return output


def _paired_effects(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = ("mean_latency_ms", "p95_latency_ms", "runtime_ms")
    index = {
        (
            str(row["scenario_id"]),
            int(row["seed"]),
            str(row["method"]),
            int(row["evaluation_budget"]),
        ): row
        for row in rows
    }
    groups = sorted(
        {
            (
                str(row["scenario_id"]),
                str(row["factor_name"]),
                float(row["factor_value"]),
                int(row["evaluation_budget"]),
            )
            for row in rows
        }
    )
    seeds = sorted({int(row["seed"]) for row in rows})
    output: list[dict[str, object]] = []
    for group_index, (scenario_id, factor, value, budget) in enumerate(groups):
        for method_index, method in enumerate(BASELINE_METHODS):
            for metric_index, metric in enumerate(metrics):
                differences = []
                for seed in seeds:
                    full = index.get((scenario_id, seed, "PA-MIP", budget))
                    other = index.get((scenario_id, seed, method, budget))
                    if not full or not other or not bool(full["feasible"]) or not bool(other["feasible"]):
                        continue
                    difference = float(other[metric]) - float(full[metric])
                    if math.isfinite(difference):
                        differences.append(difference)
                n, mean, low, high = _bootstrap(
                    differences,
                    seed=611_001 + group_index * 101 + method_index * 11 + metric_index,
                )
                output.append(
                    {
                        "scenario_id": scenario_id,
                        "factor_name": factor,
                        "factor_value": value,
                        "evaluation_budget": budget,
                        "method": method,
                        "reference": "PA-MIP",
                        "metric": metric,
                        "direction": "method_minus_PA_MIP",
                        "paired_n": n,
                        "mean_difference": mean,
                        "ci95_lower": low,
                        "ci95_upper": high,
                    }
                )
    return output


def run(
    output: Path,
    repetitions: int,
    workers: int,
    evaluation_budget: int,
    profile: Path,
    nodes: Path,
    config: Path,
    chunks: int,
    maximum_paths: int,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    scenarios = generate_comparison_scenarios()
    tasks: list[dict[str, Any]] = []
    for scenario in scenarios:
        for seed in range(repetitions):
            for method in METHODS:
                tasks.append(
                    {
                        "scenario": asdict(scenario),
                        "seed": seed,
                        "method": method,
                        "evaluation_budget": evaluation_budget,
                        "profile": str(profile),
                        "nodes": str(nodes),
                        "config": str(config),
                        "chunks": chunks,
                        "maximum_paths": maximum_paths,
                    }
                )
    # Search-budget experiments compare the two global searches; deterministic
    # greedy methods do not become different algorithms when given idle budget.
    reference = next(value for value in scenarios if value.scenario_id == "cmp_load_60")
    for budget in search_budgets():
        for seed in range(repetitions):
            for method in ("PA-MIP", "GAHA"):
                tasks.append(
                    {
                        "scenario": {
                            **asdict(reference),
                            "scenario_id": f"cmp_budget_{budget}",
                            "factor_name": "evaluation_budget",
                            "factor_value": float(budget),
                        },
                        "seed": seed,
                        "method": method,
                        "evaluation_budget": budget,
                        "profile": str(profile),
                        "nodes": str(nodes),
                        "config": str(config),
                        "chunks": chunks,
                        "maximum_paths": maximum_paths,
                    }
                )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(_run_one, tasks, chunksize=1))
    _write_csv(output / "raw" / "runs.csv", rows)
    _write_csv(output / "statistics" / "summary_bootstrap_95ci.csv", _summarize(rows))
    _write_csv(
        output / "statistics" / "paired_effects_bootstrap_95ci.csv", _paired_effects(rows)
    )
    resolved = {
        "experiment": "formal_chapter3_comparison",
        "methods": list(METHODS),
        "repetitions": repetitions,
        "paired_seeds": list(range(repetitions)),
        "evaluation_budget": evaluation_budget,
        "search_budget_levels": list(search_budgets()),
        "workers": workers,
        "chunks_per_demand": chunks,
        "maximum_paths": maximum_paths,
        "fairness": {
            "shared_evaluator": True,
            "shared_flow_allocator": True,
            "PA_MIP_and_GA_equal_objective_evaluation_budget": True,
        },
        "scenarios": [asdict(value) for value in scenarios],
    }
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run formal Chapter 3 method comparison")
    parser.add_argument("--output", type=Path, default=Path("artifacts/formal/chapter3_comparison"))
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--evaluation-budget", type=int, default=300)
    parser.add_argument("--chunks", type=int, default=2)
    parser.add_argument("--maximum-paths", type=int, default=12)
    parser.add_argument("--profile", type=Path, default=Path("artifacts/p1/capacity_cloudsen12.json"))
    parser.add_argument("--nodes", type=Path, default=Path("configs/nodes.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/formal_ch3.yaml"))
    args = parser.parse_args()
    run(
        args.output,
        args.repetitions,
        args.workers,
        args.evaluation_budget,
        args.profile,
        args.nodes,
        args.config,
        args.chunks,
        args.maximum_paths,
    )


if __name__ == "__main__":
    main()
