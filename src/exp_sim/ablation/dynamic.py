from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

import numpy as np

from .models import NODES


@dataclass(frozen=True, slots=True)
class DynamicAblationConfig:
    name: str
    prediction: bool = True
    cost_aware: bool = True
    incremental_repair: bool = True


DYNAMIC_VARIANTS = {
    "Full": DynamicAblationConfig("Full"),
    "w/o Prediction": DynamicAblationConfig("w/o Prediction", prediction=False),
    "w/o Cost": DynamicAblationConfig("w/o Cost", cost_aware=False),
    "w/o IR": DynamicAblationConfig("w/o IR", incremental_repair=False),
}


@dataclass(frozen=True, slots=True)
class DynamicScenario:
    scenario_id: str
    factor_name: str
    factor_value: float
    change_period: int = 20
    hotspot_multiplier: float = 1.8
    warmup_steps: int = 3
    transfer_mib: float = 120.0
    coupled_level: float = 0.0
    steps: int = 120
    control_period: int = 4

    def planned_arrivals(self) -> np.ndarray:
        """Return the public orbit/business plan; random request noise is not exposed."""
        base = np.asarray((8.0, 8.0, 8.0, 8.0))
        trace = np.empty((self.steps, len(NODES)))
        for step in range(self.steps):
            hotspot = (step // self.change_period) % len(NODES)
            rates = base.copy()
            rates[hotspot] *= self.hotspot_multiplier
            if self.coupled_level:
                burst = 1.0 + self.coupled_level * (0.45 if step % 37 < 9 else 0.0)
                rates *= burst
                if 48 <= step < 66:
                    rates[(hotspot + 1) % len(NODES)] *= 1.0 + 0.65 * self.coupled_level
            trace[step] = rates
        return trace


@dataclass(slots=True)
class DynamicResult:
    mean_residence_steps: float
    p95_residence_steps: float
    completion_rate: float
    terminal_backlog: float
    actions: int
    transfer_mib: float
    transition_penalty: float
    candidate_evaluations: int
    constraint_violations: int
    queue_trace: list[float] = field(default_factory=list)
    action_trace: list[int] = field(default_factory=list)


def generate_dynamic_scenarios() -> list[DynamicScenario]:
    scenarios: list[DynamicScenario] = []
    for period in (40, 20, 10, 5):
        scenarios.append(
            DynamicScenario(
                f"frequency_{period}", "change_frequency", 1.0 / period, change_period=period
            )
        )
    for warmup in (1, 2, 4, 6):
        scenarios.append(
            DynamicScenario(
                f"transition_{warmup}",
                "transition_cost",
                float(warmup),
                warmup_steps=warmup,
                transfer_mib=40.0 * warmup,
            )
        )
    for magnitude in (1.2, 1.6, 2.0, 2.4):
        scenarios.append(
            DynamicScenario(
                f"hotspot_{magnitude:g}",
                "hotspot_magnitude",
                magnitude,
                hotspot_multiplier=magnitude,
            )
        )
    for level in (0.0, 0.33, 0.66, 1.0):
        scenarios.append(
            DynamicScenario(
                f"coupled_{level:g}",
                "coupled_stress",
                level,
                change_period=max(5, round(24 - 16 * level)),
                hotspot_multiplier=1.4 + level,
                warmup_steps=max(1, round(1 + 5 * level)),
                transfer_mib=40.0 + 200.0 * level,
                coupled_level=level,
            )
        )
    return scenarios


def _drain(cohorts: list[list[float]], amount: float, step: int, waits: list[float]) -> float:
    completed = 0.0
    while amount > 1e-9 and cohorts:
        created, remaining = cohorts[0]
        take = min(amount, remaining)
        amount -= take
        remaining -= take
        completed += take
        waits.extend([float(step - created + 1)] * max(1, round(take)))
        if remaining <= 1e-9:
            cohorts.pop(0)
        else:
            cohorts[0][1] = remaining
    return completed


def _controller_action(
    ready: np.ndarray,
    forecast: np.ndarray,
    queue: np.ndarray,
    config: DynamicAblationConfig,
    scenario: DynamicScenario,
    rng: np.random.Generator,
    budget: int,
) -> tuple[tuple[int, int] | None, int]:
    per_replica = np.asarray((10.0, 14.0, 12.0, 20.0))
    candidates = [(source, target) for source, target in permutations(range(len(NODES)), 2)]
    deficit = forecast + 0.35 * queue - ready * per_replica

    def score(action: tuple[int, int]) -> float:
        source, target = action
        if ready[source] <= 0:
            return -float("inf")
        target_gain = min(per_replica[target], max(0.0, deficit[target]))
        source_surplus = max(
            0.0,
            ready[source] * per_replica[source] - forecast[source] - 0.35 * queue[source],
        )
        source_risk = max(0.0, per_replica[source] - source_surplus)
        value = 1.7 * target_gain - 0.6 * source_risk
        if config.cost_aware:
            value -= 0.042 * scenario.transfer_mib + 1.0 * scenario.warmup_steps
        return value

    if config.incremental_repair:
        ordered = sorted(candidates, key=score, reverse=True)
    else:
        ordered = list(candidates)
        rng.shuffle(ordered)
    evaluated = ordered[:budget]
    if not evaluated:
        return None, 0
    best = max(evaluated, key=score)
    return (best if score(best) > 0.25 else None), len(evaluated)


def simulate_dynamic(
    scenario: DynamicScenario,
    config: DynamicAblationConfig,
    *,
    seed: int,
    search_budget: int = 4,
) -> DynamicResult:
    plan = scenario.planned_arrivals()
    arrival_rng = np.random.default_rng(seed)
    arrivals = arrival_rng.poisson(plan).astype(float)
    controller_rng = np.random.default_rng(seed + 1_000_003)
    ready = np.ones(len(NODES), dtype=int)
    cohorts: list[list[list[float]]] = [[] for _ in NODES]
    pending: list[tuple[int, int, int]] = []
    ewma = plan[0].copy()
    waits: list[float] = []
    total_arrivals = 0.0
    total_completed = 0.0
    actions = 0
    candidate_evaluations = 0
    transition_penalty = 0.0
    queue_trace: list[float] = []
    action_trace: list[int] = []
    violations = 0
    per_replica = np.asarray((10.0, 14.0, 12.0, 20.0))

    for step in range(scenario.steps):
        still_pending = []
        for ready_at, source, target in pending:
            if ready_at <= step:
                ready[source] -= 1
                ready[target] += 1
            else:
                still_pending.append((ready_at, source, target))
        pending = still_pending

        for node, amount in enumerate(arrivals[step]):
            if amount > 0:
                cohorts[node].append([float(step), float(amount)])
                total_arrivals += amount
        queue = np.asarray([sum(item[1] for item in values) for values in cohorts])
        ewma = 0.62 * ewma + 0.38 * arrivals[step]

        moved = 0
        if step % scenario.control_period == 0:
            if config.prediction:
                begin = min(scenario.steps - 1, step + scenario.warmup_steps)
                end = min(scenario.steps, begin + 2 * scenario.control_period)
                forecast = plan[begin:end].mean(axis=0)
            else:
                forecast = ewma.copy()
            action, evaluated = _controller_action(
                ready, forecast, queue, config, scenario, controller_rng, search_budget
            )
            candidate_evaluations += evaluated
            if action is not None and not pending:
                source, target = action
                if ready[source] - sum(item[1] == source for item in pending) > 0:
                    pending.append((step + scenario.warmup_steps, source, target))
                    actions += 1
                    moved = 1

        capacity = ready * per_replica
        if pending:
            # Every version pays the same execution-time bandwidth/resource interference.
            interference = min(0.35, sum(scenario.transfer_mib for _ in pending) / 1600.0)
            capacity *= 1.0 - interference
            transition_penalty += interference * float(capacity.sum())
        for node in range(len(NODES)):
            completed = _drain(cohorts[node], capacity[node], step, waits)
            capacity[node] -= completed
            total_completed += completed
        # Spare remote capacity is usable but loses 35% to inter-node transfer overhead.
        for target in np.argsort([-sum(item[1] for item in values) for values in cohorts]):
            remote = 0.65 * float(capacity.sum())
            if remote <= 1e-9:
                break
            completed = _drain(cohorts[int(target)], remote, step, waits)
            total_completed += completed
            consumed = completed / 0.65
            for source in np.argsort(-capacity):
                take = min(capacity[source], consumed)
                capacity[source] -= take
                consumed -= take
                if consumed <= 1e-9:
                    break
        backlog = sum(sum(item[1] for item in values) for values in cohorts)
        queue_trace.append(float(backlog))
        action_trace.append(moved)
        if ready.sum() != len(NODES) or np.any(ready < 0):
            violations += 1

    terminal = sum(sum(item[1] for item in values) for values in cohorts)
    return DynamicResult(
        mean_residence_steps=float(np.mean(waits)) if waits else float("inf"),
        p95_residence_steps=float(np.percentile(waits, 95)) if waits else float("inf"),
        completion_rate=total_completed / max(1.0, total_arrivals),
        terminal_backlog=float(terminal),
        actions=actions,
        transfer_mib=actions * scenario.transfer_mib,
        transition_penalty=transition_penalty,
        candidate_evaluations=candidate_evaluations,
        constraint_violations=violations,
        queue_trace=queue_trace,
        action_trace=action_trace,
    )


def dynamic_result_row(result: DynamicResult, **extra: Any) -> dict[str, Any]:
    return {
        **extra,
        "mean_residence_steps": result.mean_residence_steps,
        "p95_residence_steps": result.p95_residence_steps,
        "completion_rate": result.completion_rate,
        "terminal_backlog": result.terminal_backlog,
        "actions": result.actions,
        "transfer_mib": result.transfer_mib,
        "transition_penalty": result.transition_penalty,
        "candidate_evaluations": result.candidate_evaluations,
        "constraint_violations": result.constraint_violations,
    }
