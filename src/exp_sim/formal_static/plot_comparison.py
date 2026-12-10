from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"PA-MIP": "#176B87", "RAG": "#E07A5F", "CAG": "#81B29A", "GA": "#F2CC8F"}
MARKERS = {"PA-MIP": "o", "RAG": "s", "CAG": "^", "GA": "D"}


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
            "savefig.dpi": 300,
        }
    )


def _select(
    rows: list[dict[str, str]], factor: str, metric: str
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["factor_name"] == factor and row["metric"] == metric:
            grouped[row["method"]].append(row)
    for values in grouped.values():
        values.sort(key=lambda row: float(row["factor_value"]))
    return grouped


def _line(
    rows: list[dict[str, str]],
    factor: str,
    metric: str,
    xlabel: str,
    ylabel: str,
    title: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for method, values in _select(rows, factor, metric).items():
        x = np.asarray([float(row["factor_value"]) for row in values])
        y = np.asarray([float(row["mean"]) for row in values])
        low = np.asarray([float(row["ci95_lower"]) for row in values])
        high = np.asarray([float(row["ci95_upper"]) for row in values])
        ax.plot(x, y, label=method, color=COLORS[method], marker=MARKERS[method], linewidth=1.8)
        ax.fill_between(x, low, high, color=COLORS[method], alpha=0.13)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(output)
    plt.close(fig)


def _network(rows: list[dict[str, str]], output: Path) -> None:
    latency = _select(rows, "bandwidth_mbps", "mean_latency_ms")
    feasibility = _select(rows, "bandwidth_mbps", "feasible_rate")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.9), constrained_layout=True)
    for method, color in COLORS.items():
        x = [float(row["factor_value"]) for row in latency[method]]
        left.plot(x, [float(row["mean"]) for row in latency[method]], color=color, marker=MARKERS[method], label=method)
        right.plot(x, [float(row["mean"]) for row in feasibility[method]], color=color, marker=MARKERS[method], label=method)
    left.set(xlabel="Bandwidth (Mbit/s)", ylabel="Mean latency (ms)", title="Communication performance")
    right.set(xlabel="Bandwidth (Mbit/s)", ylabel="Feasible fraction", title="Communication feasibility", ylim=(-0.03, 1.03))
    left.legend(frameon=False)
    fig.savefig(output)
    plt.close(fig)


def _budget(rows: list[dict[str, str]], output: Path) -> None:
    latency = _select(rows, "evaluation_budget", "mean_latency_ms")
    runtime = _select(rows, "evaluation_budget", "runtime_ms")
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.9), constrained_layout=True)
    for method in ("PA-MIP", "GA"):
        x = [float(row["factor_value"]) for row in latency[method]]
        left.plot(x, [float(row["mean"]) for row in latency[method]], color=COLORS[method], marker=MARKERS[method], label=method)
        right.plot(x, [float(row["mean"]) / 1000.0 for row in runtime[method]], color=COLORS[method], marker=MARKERS[method], label=method)
    left.set(xlabel="Objective evaluations", ylabel="Mean latency (ms)", title="Equal-budget solution quality")
    right.set(xlabel="Objective evaluations", ylabel="Solver time (s)", title="Equal-budget computation cost")
    left.legend(frameon=False)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot formal Chapter 3 comparisons")
    parser.add_argument("--root", type=Path, default=Path("artifacts/formal/chapter3_comparison"))
    args = parser.parse_args()
    figures = args.root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary = _read(args.root / "statistics" / "summary_bootstrap_95ci.csv")
    _style()
    _line(summary, "load_rps", "mean_latency_ms", "Total arrival rate (req/s)", "Mean end-to-end latency (ms)", "Static deployment under increasing workload", figures / "ch3_c1_load.png")
    _line(summary, "branch_probability_concentration", "mean_latency_ms", "Branch probability concentration", "Mean end-to-end latency (ms)", "Changing service-branch probabilities", figures / "ch3_c2_branch_probability.png")
    _line(summary, "source_probability_difference", "mean_latency_ms", "Source probability difference", "Mean end-to-end latency (ms)", "Source-heterogeneous business distributions", figures / "ch3_c3_source_probability.png")
    _line(summary, "node_heterogeneity", "mean_latency_ms", "Node heterogeneity level", "Mean end-to-end latency (ms)", "Changing compute heterogeneity", figures / "ch3_c4_node_heterogeneity.png")
    _network(summary, figures / "ch3_c5_network.png")
    _budget(summary, figures / "ch3_c6_search_budget.png")


if __name__ == "__main__":
    main()
