from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = ("#177E89", "#D1495B", "#EDAE49", "#30638E")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _series(summary: list[dict[str, str]], chapter: str, factor: str, metric: str):
    rows = [
        row
        for row in summary
        if row["chapter"] == chapter and row["factor_name"] == factor and row["metric"] == metric
    ]
    output = defaultdict(list)
    for row in rows:
        output[row["variant"]].append(
            tuple(float(row[key]) for key in ("factor_value", "mean", "ci95_lower", "ci95_upper"))
        )
    return {key: sorted(value) for key, value in output.items()}


def _line_figure(summary, chapter, factor, metric, ylabel, output, *, xscale=1.0):
    fig, axis = plt.subplots(figsize=(6.6, 4.1), constrained_layout=True)
    for color, (variant, values) in zip(COLORS, _series(summary, chapter, factor, metric).items()):
        data = np.asarray(values)
        x = data[:, 0] * xscale
        axis.plot(x, data[:, 1], marker="o", linewidth=2, label=variant, color=color)
        axis.fill_between(x, data[:, 2], data[:, 3], alpha=0.15, color=color)
    axis.set_xlabel(factor.replace("_", " ").title())
    axis.set_ylabel(ylabel)
    axis.legend(frameon=False, ncol=2)
    fig.savefig(output)
    plt.close(fig)


def create_figures(root: Path) -> None:
    _style()
    summary = _read(root / "statistics" / "summary_95ci.csv")
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    _line_figure(
        summary,
        "3",
        "load_rps",
        "mean_latency_ms",
        "Mean latency (ms)",
        figures / "ch3_1_load_latency.png",
    )
    _line_figure(
        summary,
        "3",
        "source_probability_difference",
        "cross_node_mib_per_s",
        "Cross-node traffic (MiB/s)",
        figures / "ch3_2_source_probability.png",
    )
    _line_figure(
        summary,
        "3",
        "node_heterogeneity",
        "mean_latency_ms",
        "Mean latency (ms)",
        figures / "ch3_3_node_heterogeneity.png",
    )
    _line_figure(
        summary,
        "3",
        "load_rps",
        "feasible_rate",
        "Feasible fraction",
        figures / "ch3_4_feasibility.png",
    )

    traces = _read(root / "raw" / "chapter3_convergence.csv")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in traces:
        value = float(row["objective"])
        if np.isfinite(value):
            grouped[row["variant"]][int(row["iteration"])].append(value)
    fig, axis = plt.subplots(figsize=(6.6, 4.1), constrained_layout=True)
    for color, (variant, values) in zip(COLORS, grouped.items()):
        x = sorted(values)
        y = [np.mean(values[index]) for index in x]
        axis.plot(x, y, linewidth=2, label=variant, color=color)
    axis.set(xlabel="ALNS iteration", ylabel="Best mean latency (ms)")
    axis.legend(frameon=False, ncol=2)
    fig.savefig(figures / "ch3_5_convergence.png")
    plt.close(fig)

    _line_figure(
        summary,
        "4",
        "change_frequency",
        "mean_residence_steps",
        "Mean residence (steps)",
        figures / "ch4_1_change_frequency.png",
    )
    _line_figure(
        summary,
        "4",
        "transition_cost",
        "actions",
        "Reconfiguration actions",
        figures / "ch4_2_transition_cost.png",
    )
    _line_figure(
        summary,
        "4",
        "hotspot_magnitude",
        "p95_residence_steps",
        "P95 residence (steps)",
        figures / "ch4_3_hotspot_magnitude.png",
    )
    _line_figure(
        summary,
        "4",
        "coupled_stress",
        "completion_rate",
        "Completion rate",
        figures / "ch4_4_coupled_completion.png",
    )

    queues = _read(root / "raw" / "chapter4_queue_traces.csv")
    grouped_queue = defaultdict(lambda: defaultdict(list))
    for row in queues:
        grouped_queue[row["variant"]][int(row["step"])].append(float(row["backlog"]))
    fig, axis = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    for color, (variant, values) in zip(COLORS, grouped_queue.items()):
        x = sorted(values)
        y = [np.mean(values[index]) for index in x]
        axis.plot(x, y, linewidth=1.9, label=variant, color=color)
    axis.set(xlabel="Time step", ylabel="Unfinished requests")
    axis.legend(frameon=False, ncol=2)
    fig.savefig(figures / "ch4_5_coupled_queue_timeseries.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Chapter 3/4 ablation results")
    parser.add_argument("--root", type=Path, default=Path("artifacts/ablations"))
    args = parser.parse_args()
    create_figures(args.root)


if __name__ == "__main__":
    main()
