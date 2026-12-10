from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .model import FORMAL_VARIANTS


def validate_ablation(root: Path) -> dict[str, object]:
    with (root / "raw" / "runs.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    resolved = yaml.safe_load((root / "resolved_config.yaml").read_text(encoding="utf-8"))
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    repetitions = int(resolved["repetitions"])
    scenarios = {value["scenario_id"] for value in resolved["scenarios"]}
    variants = set(FORMAL_VARIANTS)
    counts = Counter((row["scenario_id"], row["variant"]) for row in rows)
    paired = all(counts[(scenario, variant)] == repetitions for scenario in scenarios for variant in variants)
    expected_rows = len(scenarios) * len(variants) * repetitions
    seeds: dict[tuple[str, str], set[int]] = defaultdict(set)
    for row in rows:
        seeds[(row["scenario_id"], row["variant"])].add(int(row["seed"]))
    seed_sets_equal = all(
        seeds[(scenario, variant)] == set(range(repetitions))
        for scenario in scenarios
        for variant in variants
    )
    constraint_violations = sum(int(row["constraint_violations"]) for row in rows)
    checks = {
        "row_count": len(rows) == expected_rows,
        "all_scenario_variant_cells_have_expected_repetitions": paired,
        "paired_seed_sets_equal": seed_sets_equal,
        "no_independent_constraint_violations": constraint_violations == 0,
        "formal_capacity_profile_used": provenance["capacity_profile"].endswith(
            "capacity_cloudsen12.json"
        ),
        "single_variable_variants": (
            resolved["variants"]["PA-MIP w/o PA"]["probability_affinity"] is False
            and resolved["variants"]["PA-MIP w/o PA"]["adaptive_replicas"] is True
            and resolved["variants"]["PA-MIP w/o PA"]["alns"] is True
            and resolved["variants"]["PA-MIP w/o AR"]["probability_affinity"] is True
            and resolved["variants"]["PA-MIP w/o AR"]["adaptive_replicas"] is False
            and resolved["variants"]["PA-MIP w/o AR"]["alns"] is True
            and resolved["variants"]["PA-MIP w/o ALNS"]["probability_affinity"] is True
            and resolved["variants"]["PA-MIP w/o ALNS"]["adaptive_replicas"] is True
            and resolved["variants"]["PA-MIP w/o ALNS"]["alns"] is False
        ),
    }
    feasibility = {
        variant: sum(row["feasible"] == "True" for row in rows if row["variant"] == variant)
        / sum(row["variant"] == variant for row in rows)
        for variant in sorted(variants)
    }
    return {
        "schema_version": 1,
        "experiment": "formal_chapter3_ablation",
        "passed": all(checks.values()),
        "checks": checks,
        "expected_rows": expected_rows,
        "actual_rows": len(rows),
        "constraint_violations": constraint_violations,
        "overall_feasibility": feasibility,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate formal static result invariants")
    parser.add_argument("--root", type=Path, default=Path("artifacts/formal/chapter3_ablation"))
    args = parser.parse_args()
    result = validate_ablation(args.root)
    output = args.root / "acceptance.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
