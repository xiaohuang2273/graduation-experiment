from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from ..ablation.models import SERVICES
from .experiments import generate_ablation_scenarios, scenario_record
from .model import FORMAL_VARIANTS, FormalProfile, FormalScenario
from .solver import SearchParameters, solve_pa_mip


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_ci(values: Iterable[float], seed: int) -> tuple[int, float, float, float]:
    data = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if len(data) == 0:
        return 0, float("nan"), float("nan"), float("nan")
    mean = float(data.mean())
    if len(data) == 1:
        return 1, mean, mean, mean
    rng = np.random.default_rng(seed)
    sampled = data[rng.integers(0, len(data), size=(2_000, len(data)))].mean(axis=1)
    lower, upper = np.percentile(sampled, (2.5, 97.5))
    return len(data), mean, float(lower), float(upper)


def _summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = (
        "mean_latency_ms",
        "p95_latency_ms",
        "compute_latency_ms",
        "network_latency_ms",
        "cross_node_mib_per_s",
        "instance_count",
        "max_pool_utilization",
        "runtime_ms",
        "evaluations",
    )
    groups: dict[tuple[str, str, float], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["variant"]), str(row["factor_name"]), float(row["factor_value"]))].append(row)
    output: list[dict[str, object]] = []
    for group_index, (key, group) in enumerate(sorted(groups.items())):
        for metric_index, metric in enumerate(metrics):
            n, mean, lower, upper = _bootstrap_ci(
                (float(row[metric]) for row in group), seed=93_001 + group_index * 97 + metric_index
            )
            output.append(
                {
                    "variant": key[0],
                    "factor_name": key[1],
                    "factor_value": key[2],
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                }
            )
        feasible = [float(bool(row["feasible"])) for row in group]
        n, mean, lower, upper = _bootstrap_ci(feasible, seed=193_001 + group_index)
        output.append(
            {
                "variant": key[0],
                "factor_name": key[1],
                "factor_value": key[2],
                "metric": "feasible_rate",
                "n": n,
                "mean": mean,
                "ci95_lower": lower,
                "ci95_upper": upper,
            }
        )
    return output


def _paired_effects(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = ("mean_latency_ms", "p95_latency_ms", "instance_count", "runtime_ms")
    index = {
        (str(row["scenario_id"]), int(row["seed"]), str(row["variant"])): row for row in rows
    }
    output: list[dict[str, object]] = []
    scenarios = sorted({(str(row["scenario_id"]), str(row["factor_name"]), float(row["factor_value"])) for row in rows})
    variants = sorted({str(row["variant"]) for row in rows if row["variant"] != "PA-MIP"})
    seeds = sorted({int(row["seed"]) for row in rows})
    for scenario_index, (scenario_id, factor, value) in enumerate(scenarios):
        for variant_index, variant in enumerate(variants):
            for metric_index, metric in enumerate(metrics):
                differences = []
                for seed in seeds:
                    full = index[(scenario_id, seed, "PA-MIP")]
                    ablated = index[(scenario_id, seed, variant)]
                    if not bool(full["feasible"]) or not bool(ablated["feasible"]):
                        continue
                    left, right = float(ablated[metric]), float(full[metric])
                    if math.isfinite(left) and math.isfinite(right):
                        differences.append(left - right)
                n, mean, lower, upper = _bootstrap_ci(
                    differences,
                    seed=293_001 + scenario_index * 101 + variant_index * 11 + metric_index,
                )
                output.append(
                    {
                        "scenario_id": scenario_id,
                        "factor_name": factor,
                        "factor_value": value,
                        "variant": variant,
                        "reference": "PA-MIP",
                        "metric": metric,
                        "direction": "variant_minus_reference",
                        "paired_n": n,
                        "mean_difference": mean,
                        "ci95_lower": lower,
                        "ci95_upper": upper,
                    }
                )
    return output


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_one(task: dict[str, object]) -> tuple[dict[str, object], list[dict[str, object]], dict[str, object]]:
    scenario_data = task["scenario"]
    assert isinstance(scenario_data, dict)
    scenario = FormalScenario(
        scenario_id=str(scenario_data["scenario_id"]),
        factor_name=str(scenario_data["factor_name"]),
        factor_value=float(scenario_data["factor_value"]),
        source_rates=tuple(scenario_data["source_rates"]),  # type: ignore[arg-type]
        class_probabilities=tuple(tuple(row) for row in scenario_data["class_probabilities"]),  # type: ignore[union-attr]
        capacity_multiplier=tuple(scenario_data["capacity_multiplier"]),  # type: ignore[arg-type]
        bandwidth_mbps=float(scenario_data["bandwidth_mbps"]),
        propagation_ms=float(scenario_data["propagation_ms"]),
        resource_multiplier=float(scenario_data["resource_multiplier"]),
    )
    profile = FormalProfile.load(
        Path(str(task["profile_path"])),
        Path(str(task["nodes_path"])),
        Path(str(task["config_path"])),
    )
    variant = str(task["variant"])
    seed = int(task["seed"])
    parameter_data = task["parameters"]
    assert isinstance(parameter_data, dict)
    parameters = SearchParameters(**parameter_data)
    fixed = tuple(task["fixed_replicas"])  # type: ignore[arg-type]
    solution = solve_pa_mip(
        scenario,
        profile,
        FORMAL_VARIANTS[variant],
        seed=seed,
        parameters=parameters,
        fixed_replicas=fixed,
    )
    allocation = solution.allocation
    row = {
        "chapter": 3,
        "scenario_id": scenario.scenario_id,
        "factor_name": scenario.factor_name,
        "factor_value": scenario.factor_value,
        "seed": seed,
        "variant": variant,
        "feasible": solution.feasible,
        "mean_latency_ms": solution.mean_latency_ms,
        "p95_latency_ms": solution.p95_latency_ms,
        "compute_latency_ms": allocation.compute_latency_ms if allocation else float("inf"),
        "network_latency_ms": allocation.network_latency_ms if allocation else float("inf"),
        "cross_node_mib_per_s": solution.cross_node_mib_per_s,
        "instance_count": solution.instance_count,
        "max_pool_utilization": solution.max_pool_utilization,
        "runtime_ms": solution.runtime_ms,
        "first_feasible_ms": solution.first_feasible_ms,
        "evaluations": solution.evaluations,
        "constraint_violations": int(solution.reason.startswith("independent_validation")),
        "reason": solution.reason,
    }
    convergence = []
    if scenario.scenario_id == "load_60":
        convergence = [
            {
                "scenario_id": scenario.scenario_id,
                "seed": seed,
                "variant": variant,
                "iteration": iteration,
                "best_mean_latency_ms": objective,
            }
            for iteration, objective in enumerate(solution.objective_trace)
        ]
    deployment = {
        "scenario_id": scenario.scenario_id,
        "seed": seed,
        "variant": variant,
        "deployment": solution.deployment.tolist(),
        "resource_utilization": solution.resource_utilization,
    }
    return row, convergence, deployment


def run(
    output: Path,
    repetitions: int,
    parameters: SearchParameters,
    profile_path: Path,
    nodes_path: Path,
    config_path: Path,
    workers: int,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    FormalProfile.load(profile_path, nodes_path, config_path)
    configuration = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    fixed = tuple(int(configuration["fixed_replicas"][service]) for service in SERVICES)
    scenarios = generate_ablation_scenarios()
    tasks: list[dict[str, object]] = []
    for scenario in scenarios:
        for seed in range(repetitions):
            for variant in FORMAL_VARIANTS:
                tasks.append(
                    {
                        "scenario": scenario_record(scenario),
                        "seed": seed,
                        "variant": variant,
                        "parameters": asdict(parameters),
                        "fixed_replicas": fixed,
                        "profile_path": str(profile_path),
                        "nodes_path": str(nodes_path),
                        "config_path": str(config_path),
                    }
                )
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(_run_one, tasks, chunksize=1))
    rows = [result[0] for result in results]
    convergence = [row for result in results for row in result[1]]
    deployments = [result[2] for result in results]
    _write_csv(output / "raw" / "runs.csv", rows)
    _write_csv(output / "raw" / "convergence.csv", convergence)
    _write_csv(output / "statistics" / "summary_bootstrap_95ci.csv", _summary(rows))
    _write_csv(output / "statistics" / "paired_effects_bootstrap_95ci.csv", _paired_effects(rows))
    (output / "raw" / "deployments.json").write_text(
        json.dumps(deployments, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    resolved = {
        "experiment": "formal_chapter3_ablation",
        "repetitions": repetitions,
        "paired_seeds": list(range(repetitions)),
        "statistics": "paired non-parametric bootstrap mean CI, 2000 resamples",
        "parameters": asdict(parameters),
        "workers": workers,
        "fixed_replicas": dict(zip(SERVICES, fixed, strict=True)),
        "variants": {name: asdict(value) for name, value in FORMAL_VARIANTS.items()},
        "scenarios": [scenario_record(value) for value in scenarios],
    }
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    provenance = {
        "python": sys.version,
        "platform": platform.platform(),
        "capacity_profile": str(profile_path),
        "capacity_profile_sha256": _hash(profile_path),
        "formal_config": str(config_path),
        "formal_config_sha256": _hash(config_path),
        "evidence": {
            "S4_GPU": "measured on current RTX A6000",
            "S1_to_S3": "mapped, not physical-board measurements",
            "links_queues_power": "controlled simulation/scenario",
        },
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run formal Chapter 3 paired ablations")
    parser.add_argument("--output", type=Path, default=Path("artifacts/formal/chapter3_ablation"))
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--maximum-paths", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--profile", type=Path, default=Path("artifacts/p1/capacity_cloudsen12.json"))
    parser.add_argument("--nodes", type=Path, default=Path("configs/nodes.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/formal_ch3.yaml"))
    args = parser.parse_args()
    parameters = SearchParameters(
        iterations=args.iterations,
        chunks_per_demand=args.chunks,
        maximum_paths=args.maximum_paths,
    )
    run(
        args.output,
        args.repetitions,
        parameters,
        args.profile,
        args.nodes,
        args.config,
        args.workers,
    )


if __name__ == "__main__":
    main()
