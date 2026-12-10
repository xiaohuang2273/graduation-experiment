from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from .dynamic import (
    DYNAMIC_VARIANTS,
    dynamic_result_row,
    generate_dynamic_scenarios,
    simulate_dynamic,
)
from .models import STATIC_VARIANTS, generate_static_scenarios, result_row
from .static import load_capacity_profile, solve_pa_mip


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean_ci(values: Iterable[float]) -> tuple[int, float, float, float]:
    data = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if len(data) == 0:
        return 0, float("nan"), float("nan"), float("nan")
    mean = float(data.mean())
    if len(data) == 1:
        return 1, mean, mean, mean
    half = 1.96 * float(data.std(ddof=1)) / math.sqrt(len(data))
    return len(data), mean, mean - half, mean + half


def _summaries(rows: list[dict[str, object]], metrics: list[str]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str, float], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row["chapter"]),
            str(row["variant"]),
            str(row["factor_name"]),
            float(row["factor_value"]),
        )
        groups[key].append(row)
    output: list[dict[str, object]] = []
    for key, group in sorted(groups.items()):
        for metric in metrics:
            n, mean, lower, upper = _mean_ci(float(row[metric]) for row in group)
            output.append(
                {
                    "chapter": key[0],
                    "variant": key[1],
                    "factor_name": key[2],
                    "factor_value": key[3],
                    "metric": metric,
                    "n": n,
                    "mean": mean,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                }
            )
        feasible = [
            float(
                row.get("feasible", True)
                if isinstance(row.get("feasible", True), bool)
                else str(row.get("feasible", "true")).lower() == "true"
            )
            for row in group
        ]
        if key[0] == "3":
            n, mean, lower, upper = _mean_ci(feasible)
            output.append(
                {
                    "chapter": key[0],
                    "variant": key[1],
                    "factor_name": key[2],
                    "factor_value": key[3],
                    "metric": "feasible_rate",
                    "n": n,
                    "mean": mean,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                }
            )
    return output


def _paired_effects(
    rows: list[dict[str, object]], baseline: str, metrics: list[str]
) -> list[dict[str, object]]:
    indexed = {
        (
            str(row["factor_name"]),
            float(row["factor_value"]),
            int(row["seed"]),
            str(row["variant"]),
        ): row
        for row in rows
    }
    groups = sorted(
        {(str(row["chapter"]), str(row["factor_name"]), float(row["factor_value"])) for row in rows}
    )
    variants = sorted({str(row["variant"]) for row in rows if row["variant"] != baseline})
    seeds = sorted({int(row["seed"]) for row in rows})
    output: list[dict[str, object]] = []
    for chapter, factor, value in groups:
        for variant in variants:
            for metric in metrics:
                differences = []
                for seed in seeds:
                    full = indexed.get((factor, value, seed, baseline))
                    ablated = indexed.get((factor, value, seed, variant))
                    if full is None or ablated is None:
                        continue
                    left, right = float(ablated[metric]), float(full[metric])
                    if math.isfinite(left) and math.isfinite(right):
                        differences.append(left - right)
                n, mean, lower, upper = _mean_ci(differences)
                output.append(
                    {
                        "chapter": chapter,
                        "variant": variant,
                        "reference": baseline,
                        "factor_name": factor,
                        "factor_value": value,
                        "metric": metric,
                        "direction": "variant_minus_reference",
                        "paired_n": n,
                        "mean_difference": mean,
                        "ci95_lower": lower,
                        "ci95_upper": upper,
                    }
                )
    return output


def run_experiments(
    output: Path,
    profile_path: Path,
    repetitions: int,
    iterations: int,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    profile = load_capacity_profile(profile_path)
    static_rows: list[dict[str, object]] = []
    trace_rows: list[dict[str, object]] = []
    fixed_replicas = (1, 1, 1, 1, 1, 1, 1, 1)
    for scenario in generate_static_scenarios():
        for seed in range(repetitions):
            for variant, config in STATIC_VARIANTS.items():
                solution = solve_pa_mip(
                    scenario,
                    profile,
                    config,
                    seed=seed,
                    iterations=iterations,
                    fixed_replicas=fixed_replicas,
                )
                static_rows.append(
                    result_row(
                        solution,
                        chapter="3",
                        scenario_id=scenario.scenario_id,
                        factor_name=scenario.factor_name,
                        factor_value=scenario.factor_value,
                        seed=seed,
                        variant=variant,
                    )
                )
                if scenario.scenario_id == "load_160":
                    for iteration, objective in enumerate(solution.objective_trace):
                        trace_rows.append(
                            {
                                "chapter": "3",
                                "scenario_id": scenario.scenario_id,
                                "seed": seed,
                                "variant": variant,
                                "iteration": iteration,
                                "objective": objective,
                            }
                        )

    dynamic_rows: list[dict[str, object]] = []
    queue_rows: list[dict[str, object]] = []
    for scenario in generate_dynamic_scenarios():
        for seed in range(repetitions):
            for variant, config in DYNAMIC_VARIANTS.items():
                result = simulate_dynamic(scenario, config, seed=seed)
                dynamic_rows.append(
                    dynamic_result_row(
                        result,
                        chapter="4",
                        scenario_id=scenario.scenario_id,
                        factor_name=scenario.factor_name,
                        factor_value=scenario.factor_value,
                        seed=seed,
                        variant=variant,
                    )
                )
                if scenario.scenario_id == "coupled_1":
                    for step, backlog in enumerate(result.queue_trace):
                        queue_rows.append(
                            {
                                "chapter": "4",
                                "scenario_id": scenario.scenario_id,
                                "seed": seed,
                                "variant": variant,
                                "step": step,
                                "backlog": backlog,
                                "action": result.action_trace[step],
                            }
                        )

    _write_csv(output / "raw" / "chapter3_runs.csv", static_rows)
    _write_csv(output / "raw" / "chapter3_convergence.csv", trace_rows)
    _write_csv(output / "raw" / "chapter4_runs.csv", dynamic_rows)
    _write_csv(output / "raw" / "chapter4_queue_traces.csv", queue_rows)
    summary = _summaries(
        static_rows,
        [
            "mean_latency_ms",
            "p95_latency_ms",
            "cross_node_mib_per_s",
            "instance_count",
            "max_pool_utilization",
            "runtime_ms",
        ],
    ) + _summaries(
        dynamic_rows,
        [
            "mean_residence_steps",
            "p95_residence_steps",
            "completion_rate",
            "terminal_backlog",
            "actions",
            "transfer_mib",
            "transition_penalty",
            "candidate_evaluations",
        ],
    )
    _write_csv(output / "statistics" / "summary_95ci.csv", summary)
    paired = _paired_effects(
        static_rows,
        "PA-MIP",
        ["mean_latency_ms", "p95_latency_ms", "instance_count"],
    ) + _paired_effects(
        dynamic_rows,
        "Full",
        [
            "mean_residence_steps",
            "p95_residence_steps",
            "completion_rate",
            "terminal_backlog",
            "actions",
            "transfer_mib",
        ],
    )
    _write_csv(output / "statistics" / "paired_effects_95ci.csv", paired)
    resolved = {
        "repetitions": repetitions,
        "paired_seeds": list(range(repetitions)),
        "confidence_interval": "normal_approximation_95",
        "static_iterations": iterations,
        "static_fixed_replicas_for_wo_ar": list(fixed_replicas),
        "static_variants": {name: asdict(config) for name, config in STATIC_VARIANTS.items()},
        "dynamic_variants": {name: asdict(config) for name, config in DYNAMIC_VARIANTS.items()},
        "dynamic_search_budget_per_control": 4,
        "capacity_profile": str(profile_path),
    }
    (output / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    provenance = {
        "python": sys.version,
        "platform": platform.platform(),
        "note": "S4 profile is measured; S1-S3 are mapped; queues/links/lifecycle are simulated.",
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chapter 3/4 targeted ablation experiments")
    parser.add_argument("--output", type=Path, default=Path("artifacts/ablations"))
    parser.add_argument(
        "--profile", type=Path, default=Path("artifacts/p1/capacity_preliminary.json")
    )
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=60)
    args = parser.parse_args()
    run_experiments(args.output, args.profile, args.repetitions, args.iterations)


if __name__ == "__main__":
    main()
