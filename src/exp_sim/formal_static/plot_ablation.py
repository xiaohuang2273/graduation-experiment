from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {
    "PA-MIP": "#176B87",
    "PA-MIP w/o PA": "#E07A5F",
    "PA-MIP w/o AR": "#81B29A",
    "PA-MIP w/o ALNS": "#F2CC8F",
}
MARKERS = {"PA-MIP": "o", "PA-MIP w/o PA": "s", "PA-MIP w/o AR": "^", "PA-MIP w/o ALNS": "D"}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def _metric(summary: list[dict[str, str]], factor: str, metric: str) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in summary:
        if row["factor_name"] == factor and row["metric"] == metric:
            result[row["variant"]].append(row)
    for values in result.values():
        values.sort(key=lambda row: float(row["factor_value"]))
    return result


def _line_figure(
    summary: list[dict[str, str]],
    factor: str,
    xlabel: str,
    output: Path,
    *,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for variant, rows in _metric(summary, factor, "mean_latency_ms").items():
        x = np.asarray([float(row["factor_value"]) for row in rows])
        y = np.asarray([float(row["mean"]) for row in rows])
        low = np.asarray([float(row["ci95_lower"]) for row in rows])
        high = np.asarray([float(row["ci95_upper"]) for row in rows])
        ax.plot(x, y, label=variant, color=COLORS[variant], marker=MARKERS[variant], linewidth=1.8)
        ax.fill_between(x, low, high, color=COLORS[variant], alpha=0.13)
    ax.set(xlabel=xlabel, ylabel="Mean end-to-end latency (ms)", title=title)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(output)
    plt.close(fig)


def _heterogeneity_figure(summary: list[dict[str, str]], output: Path) -> None:
    latency = _metric(summary, "node_heterogeneity", "mean_latency_ms")
    instances = _metric(summary, "node_heterogeneity", "instance_count")
    levels = sorted({float(row["factor_value"]) for rows in latency.values() for row in rows})
    x = np.arange(len(levels))
    width = 0.19
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.9), constrained_layout=True)
    for index, variant in enumerate(COLORS):
        offset = (index - 1.5) * width
        lat = [float(row["mean"]) for row in latency[variant]]
        ins = [float(row["mean"]) for row in instances[variant]]
        left.bar(x + offset, lat, width, color=COLORS[variant], label=variant)
        right.bar(x + offset, ins, width, color=COLORS[variant], label=variant)
    for axis in (left, right):
        axis.set_xticks(x, [f"{value:g}" for value in levels])
        axis.set_xlabel("Node heterogeneity level")
    left.set_ylabel("Mean latency (ms)")
    right.set_ylabel("Service instances")
    left.set_title("Latency")
    right.set_title("Adaptive instance allocation")
    left.legend(frameon=False, fontsize=7)
    fig.savefig(output)
    plt.close(fig)


def _feasibility_figure(summary: list[dict[str, str]], output: Path) -> None:
    rows = [row for row in summary if row["metric"] == "feasible_rate"]
    factors = ["load_rps", "source_probability_difference", "node_heterogeneity", "branch_probability_concentration"]
    variants = list(COLORS)
    data = np.zeros((len(variants), len(factors)))
    for vi, variant in enumerate(variants):
        for fi, factor in enumerate(factors):
            values = [float(row["mean"]) for row in rows if row["variant"] == variant and row["factor_name"] == factor]
            data[vi, fi] = np.mean(values)
    fig, ax = plt.subplots(figsize=(7.3, 3.4), constrained_layout=True)
    image = ax.imshow(data, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    for row in range(data.shape[0]):
        for column in range(data.shape[1]):
            ax.text(column, row, f"{data[row, column]:.2f}", ha="center", va="center", color="black")
    ax.set_xticks(range(len(factors)), ["Load", "Source probability", "Node heterogeneity", "Branch probability"])
    ax.set_yticks(range(len(variants)), variants)
    ax.set_title("Deployment feasibility rate (30 paired runs)")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Feasible fraction", shrink=0.82)
    fig.savefig(output)
    plt.close(fig)


def _convergence_figure(rows: list[dict[str, str]], output: Path) -> None:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        value = float(row["best_mean_latency_ms"])
        if np.isfinite(value):
            grouped[(row["variant"], int(row["iteration"]))].append(value)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for variant, color in COLORS.items():
        iterations = sorted(index for name, index in grouped if name == variant)
        means = np.asarray([np.mean(grouped[(variant, index)]) for index in iterations])
        lows = np.asarray([np.percentile(grouped[(variant, index)], 2.5) for index in iterations])
        highs = np.asarray([np.percentile(grouped[(variant, index)], 97.5) for index in iterations])
        ax.plot(iterations, means, label=variant, color=color, linewidth=1.8)
        ax.fill_between(iterations, lows, highs, color=color, alpha=0.12)
    ax.set(
        xlabel="ALNS iteration",
        ylabel="Best mean latency (ms)",
        title="Search convergence at 60 req/s",
    )
    ax.legend(frameon=False, ncol=2)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot formal Chapter 3 ablation results")
    parser.add_argument("--root", type=Path, default=Path("artifacts/formal/chapter3_ablation"))
    args = parser.parse_args()
    figures = args.root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = _read(args.root / "statistics" / "summary_bootstrap_95ci.csv")
    convergence = _read(args.root / "raw" / "convergence.csv")
    _style()
    _line_figure(summary, "load_rps", "Total arrival rate (req/s)", figures / "ch3_a1_load.png", title="Ablation under increasing workload")
    _line_figure(summary, "source_probability_difference", "Source probability difference", figures / "ch3_a2_source_probability.png", title="Effect of source-aware probability affinity")
    _line_figure(summary, "branch_probability_concentration", "Branch probability concentration", figures / "ch3_a3_branch_probability.png", title="Ablation under changing branch probabilities")
    _heterogeneity_figure(summary, figures / "ch3_a4_node_heterogeneity.png")
    _feasibility_figure(summary, figures / "ch3_a5_feasibility.png")
    _convergence_figure(convergence, figures / "ch3_a6_convergence.png")


if __name__ == "__main__":
    main()
