from __future__ import annotations

import argparse
import csv
import json
import time
from itertools import product
from pathlib import Path

import numpy as np

from ..ablation.models import NODES, REQUEST_CLASSES, SERVICES
from .evaluator import evaluate_deployment, independently_validate_solution
from .model import FormalProfile, FormalScenario, FormalStaticConfig, FormalStaticSolution
from .solver import SearchParameters, solve_pa_mip

ACTIVE_SERVICES = ("A", "B", "D", "H")


def _single_class_probabilities() -> tuple[tuple[float, ...], ...]:
    regular_water = next(index for index, value in enumerate(REQUEST_CLASSES) if value.key == "regular__water")
    row = [0.0] * len(REQUEST_CLASSES)
    row[regular_water] = 1.0
    return tuple(tuple(row) for _ in NODES)


def reduced_scenario(load: float) -> FormalScenario:
    return FormalScenario(
        scenario_id=f"exact_reduced_{load:g}",
        factor_name="load_rps",
        factor_value=load,
        source_rates=(load / 4.0,) * 4,
        class_probabilities=_single_class_probabilities(),
        bandwidth_mbps=100_000.0,
        propagation_ms=8.0,
    )


def enumerate_one_replica_catalog(
    scenario: FormalScenario,
    profile: FormalProfile,
) -> tuple[FormalStaticSolution, int, float]:
    """Prove the best layout in the declared 4^4 fixed-count catalog."""
    started = time.perf_counter_ns()
    best: FormalStaticSolution | None = None
    feasible_count = 0
    for locations in product(range(len(NODES)), repeat=len(ACTIVE_SERVICES)):
        deployment = np.zeros((len(NODES), len(SERVICES)), dtype=int)
        for service, node_index in zip(ACTIVE_SERVICES, locations, strict=True):
            deployment[node_index, SERVICES.index(service)] = 1
        result = evaluate_deployment(
            deployment,
            scenario,
            profile,
            chunks_per_demand=2,
            maximum_paths=16,
        )
        if not result.feasible:
            continue
        feasible_count += 1
        if best is None or result.mean_latency_ms < best.mean_latency_ms:
            best = result
    if best is None:
        raise RuntimeError("reduced catalog has no feasible deployment")
    issues = independently_validate_solution(best, scenario, profile)
    if issues:
        raise RuntimeError(f"exact reference failed validation: {issues}")
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000
    return best, feasible_count, elapsed_ms


def run(output: Path, repetitions: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    profile = FormalProfile.load(
        Path("artifacts/p1/capacity_cloudsen12.json"),
        Path("configs/nodes.yaml"),
        Path("configs/formal_ch3.yaml"),
    )
    fixed = tuple(1 if service in ACTIVE_SERVICES else 0 for service in SERVICES)
    rows: list[dict[str, object]] = []
    references: list[dict[str, object]] = []
    for load in (2.0, 4.0, 6.0):
        scenario = reduced_scenario(load)
        reference, feasible_count, exact_ms = enumerate_one_replica_catalog(scenario, profile)
        references.append(
            {
                "scenario_id": scenario.scenario_id,
                "catalog_size": len(NODES) ** len(ACTIVE_SERVICES),
                "feasible_layouts": feasible_count,
                "optimal_mean_latency_ms": reference.mean_latency_ms,
                "exact_runtime_ms": exact_ms,
                "optimal_deployment": reference.deployment.tolist(),
            }
        )
        for seed in range(repetitions):
            result = solve_pa_mip(
                scenario,
                profile,
                FormalStaticConfig(adaptive_replicas=False),
                seed=seed,
                parameters=SearchParameters(
                    iterations=300, chunks_per_demand=2, maximum_paths=16
                ),
                fixed_replicas=fixed,
            )
            gap = (
                (result.mean_latency_ms - reference.mean_latency_ms)
                / reference.mean_latency_ms
                * 100.0
                if result.feasible
                else float("inf")
            )
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "seed": seed,
                    "feasible": result.feasible,
                    "pa_mip_latency_ms": result.mean_latency_ms,
                    "catalog_optimum_ms": reference.mean_latency_ms,
                    "optimality_gap_percent": gap,
                    "pa_mip_runtime_ms": result.runtime_ms,
                    "exact_runtime_ms": exact_ms,
                }
            )
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "exact_references.json").write_text(
        json.dumps(
            {
                "scope": "Global optimum only within the declared reduced catalog: one regular-water chain, four nodes, exactly one instance of A/B/D/H.",
                "references": references,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reduced exact Chapter 3 reference")
    parser.add_argument("--output", type=Path, default=Path("artifacts/formal/chapter3_exact"))
    parser.add_argument("--repetitions", type=int, default=30)
    args = parser.parse_args()
    run(args.output, args.repetitions)


if __name__ == "__main__":
    main()
