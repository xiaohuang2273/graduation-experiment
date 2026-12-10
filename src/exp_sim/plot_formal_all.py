from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Droid Sans Fallback", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

COLORS = {
    "PA-MIP": "#1f4e79",
    "Full-Two-Scale": "#1f4e79",
    "ModPG": "#d95f02",
    "GAHA": "#7570b3",
    "QRP-LEO-Adapted": "#e7298a",
    "LP-Relax-Round": "#1b9e77",
    "Random-Feasible": "#7f7f7f",
    "SC-LG": "#d95f02",
    "Dyna-Q-PMM": "#7570b3",
    "SADP-Chain-Adapted": "#e7298a",
    "Reactive": "#1b9e77",
    "Hold": "#7f7f7f",
    "PA-MIP w/o PA": "#d95f02",
    "PA-MIP w/o AR": "#e7298a",
    "PA-MIP w/o ALNS": "#7570b3",
    "PA-MIP w/o Marginal": "#1b9e77",
    "w/o PlanPrior": "#d95f02",
    "w/o CostTrigger": "#e7298a",
    "w/o IncrementalRepair": "#7570b3",
    "w/o BiasCorrection": "#1b9e77",
}

MARKERS = {
    "PA-MIP": "o",
    "Full-Two-Scale": "o",
    "ModPG": "s",
    "GAHA": "^",
    "QRP-LEO-Adapted": "D",
    "LP-Relax-Round": "v",
    "Random-Feasible": "x",
    "SC-LG": "s",
    "Dyna-Q-PMM": "^",
    "SADP-Chain-Adapted": "D",
    "Reactive": "v",
    "Hold": "x",
}


def plot_chapter3(root: Path) -> None:
    df = pd.read_csv(root / "statistics" / "summary_bootstrap_95ci.csv")
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    methods = [
        "PA-MIP",
        "ModPG",
        "GAHA",
        "QRP-LEO-Adapted",
        "LP-Relax-Round",
        "Random-Feasible",
    ]

    # Fig 3.1: Load scaling (latency + feasibility rate)
    sub = df[(df["mode"] == "comparison") & (df["group"] == "S1_load")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for m in methods:
        d = sub[sub["method"] == m].sort_values("factor_value")
        valid = d[d["n_feasible"] > 0]
        if not valid.empty:
            yerr_lo = np.maximum(0.0, valid["mean_latency_ms"] - valid["latency_ci95_lo"])
            yerr_hi = np.maximum(0.0, valid["latency_ci95_hi"] - valid["mean_latency_ms"])
            ax1.errorbar(
                valid["factor_value"],
                valid["mean_latency_ms"],
                yerr=[yerr_lo, yerr_hi],
                label=m,
                color=COLORS[m],
                marker=MARKERS[m],
                linewidth=2.0 if m == "PA-MIP" else 1.4,
                capsize=3,
            )
        ax2.plot(
            d["factor_value"],
            d["feasible_rate"] * 100.0,
            label=m,
            color=COLORS[m],
            marker=MARKERS[m],
            linewidth=2.0 if m == "PA-MIP" else 1.4,
        )
    ax1.set_title("S1 不同业务负载下的平均全链时延（200 Mbps ISL）")
    ax1.set_xlabel("总到达率 (req/s)")
    ax1.set_ylabel("平均端到端时延 (ms)")
    ax1.set_yscale("log")
    ax1.legend(fontsize=8)
    ax2.set_title("S1 不同业务负载下的可行解获得率")
    ax2.set_xlabel("总到达率 (req/s)")
    ax2.set_ylabel("可行率 (%)")
    ax2.set_ylim(-5, 108)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_1_load_comparison.png")
    plt.close(fig)

    # Fig 3.2: ISL bandwidth (50-500 Mbps) & Multi-hop/Walker topology
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    sub_bw = df[(df["mode"] == "comparison") & (df["group"] == "S3_bandwidth")]
    for m in methods:
        d = sub_bw[(sub_bw["method"] == m) & (sub_bw["n_feasible"] > 0)].sort_values("factor_value")
        if not d.empty:
            ax1.plot(
                d["factor_value"],
                d["mean_latency_ms"],
                label=m,
                color=COLORS[m],
                marker=MARKERS[m],
                linewidth=2.2 if m == "PA-MIP" else 1.4,
            )
    ax1.set_title("S3 不同真实星间带宽下的全链平均时延")
    ax1.set_xlabel("星间有效带宽 (Mbps)")
    ax1.set_ylabel("平均端到端时延 (ms)")
    ax1.set_yscale("log")
    ax1.legend(fontsize=8)

    sub_topo = df[(df["mode"] == "comparison") & (df["group"] == "S3_topology")]
    topo_labels = ["全连接", "稀疏多跳", "环形多跳", "Walker轨道"]
    x = np.arange(len(topo_labels))
    bar_methods = ["PA-MIP", "LP-Relax-Round", "ModPG", "QRP-LEO-Adapted"]
    w = 0.19
    for idx, m in enumerate(bar_methods):
        d = sub_topo[sub_topo["method"] == m].sort_values("factor_value")
        vals = [
            float(v) if np.isfinite(v) else 0.0
            for v in d["mean_latency_ms"].to_list()
        ]
        ax2.bar(
            x + (idx - 1.5) * w,
            vals,
            width=w,
            label=m,
            color=COLORS[m],
            alpha=0.92,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(topo_labels)
    ax2.set_title("S3 不同星间拓扑下的平均全链时延（150 Mbps）")
    ax2.set_ylabel("平均端到端时延 (ms)")
    ax2.set_yscale("log")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_2_bandwidth_topology.png")
    plt.close(fig)

    # Fig 3.3: Source probability heterogeneity & branch concentration
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, grp, title, xlabel in (
        (ax1, "S2_source_prob", "S2 分源联合概率差异下的平均时延", "分源概率异构度"),
        (ax2, "S2_branch_prob", "S2 分支概率集中度下的平均时延", "分支集中度"),
    ):
        sub_p = df[(df["mode"] == "comparison") & (df["group"] == grp)]
        for m in ["PA-MIP", "LP-Relax-Round", "ModPG", "QRP-LEO-Adapted", "Random-Feasible"]:
            d = sub_p[(sub_p["method"] == m) & (sub_p["n_feasible"] > 0)].sort_values("factor_value")
            if not d.empty:
                ax.plot(
                    d["factor_value"],
                    d["mean_latency_ms"],
                    label=m,
                    color=COLORS[m],
                    marker=MARKERS[m],
                    linewidth=2.0 if m == "PA-MIP" else 1.4,
                )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("平均端到端时延 (ms)")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_3_probability_sensitivity.png")
    plt.close(fig)

    # Fig 3.4: S4 Realistic Ablation
    sub_ab = df[(df["mode"] == "ablation") & (df["group"] == "S3_bandwidth")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ab_methods = ["PA-MIP", "PA-MIP w/o PA", "PA-MIP w/o AR", "PA-MIP w/o ALNS", "PA-MIP w/o Marginal"]
    for m in ab_methods:
        d = sub_ab[(sub_ab["method"] == m) & (sub_ab["n_feasible"] > 0)].sort_values("factor_value")
        if not d.empty:
            ax1.plot(
                d["factor_value"],
                d["mean_latency_ms"],
                label=m,
                color=COLORS[m],
                marker="o",
                linewidth=2.2 if m == "PA-MIP" else 1.5,
            )
    ax1.set_title("S4 消融对比：不同星间带宽下的平均全链时延")
    ax1.set_xlabel("星间有效带宽 (Mbps)")
    ax1.set_ylabel("平均端到端时延 (ms)")
    ax1.set_yscale("log")
    ax1.legend(fontsize=8)

    sub_ab_load = df[(df["mode"] == "ablation") & (df["group"] == "S1_load")]
    for m in ab_methods:
        d = sub_ab_load[(sub_ab_load["method"] == m) & (sub_ab_load["n_feasible"] > 0)].sort_values("factor_value")
        if not d.empty:
            ax2.plot(
                d["factor_value"],
                d["mean_latency_ms"],
                label=m,
                color=COLORS[m],
                marker="s",
                linewidth=2.2 if m == "PA-MIP" else 1.5,
            )
    ax2.set_title("S4 消融对比：不同负载下的平均全链时延")
    ax2.set_xlabel("总到达率 (req/s)")
    ax2.set_ylabel("平均端到端时延 (ms)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_4_ablation.png")
    plt.close(fig)

    # Fig 3.5: S5 Search budget + DES proxy verification
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    sub_b = df[df["mode"] == "s5_budget"]
    for m in ("PA-MIP", "LP-Relax-Round", "GAHA"):
        d = sub_b[(sub_b["method"] == m) & (sub_b["n_feasible"] > 0)].sort_values("factor_value")
        if not d.empty:
            ax1.plot(
                d["factor_value"],
                d["mean_latency_ms"],
                label=m,
                color=COLORS[m],
                marker=MARKERS[m],
                linewidth=2.0,
            )
    ax1.set_title("S5 搜索评估预算敏感性（8 req/s, 200 Mbps）")
    ax1.set_xlabel("目标函数评估预算（次）")
    ax1.set_ylabel("平均端到端时延 (ms)")
    ax1.legend(fontsize=8)

    des_df = pd.read_csv(root / "statistics" / "des_proxy_verification.csv")
    x = np.arange(len(des_df))
    ax2.bar(x - 0.18, des_df["proxy_mean_ms"], width=0.35, label="静态排队代理估计", color="#1f4e79")
    ax2.bar(x + 0.18, des_df["des_mean_ms"], width=0.35, label="DES 真实事件仿真均值", color="#1b9e77")
    ax2.set_xticks(x)
    ax2.set_xticklabels(des_df["scenario_id"], rotation=18, ha="right", fontsize=8)
    ax2.set_title("静态代理模型 vs 离散事件仿真（DES）校验")
    ax2.set_ylabel("平均端到端时延 (ms)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_5_budget_and_des.png")
    plt.close(fig)


def plot_chapter4(root: Path) -> None:
    df = pd.read_csv(root / "statistics" / "summary_bootstrap_95ci.csv")
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    methods = [
        "Full-Two-Scale",
        "SC-LG",
        "Dyna-Q-PMM",
        "SADP-Chain-Adapted",
        "Reactive",
        "Hold",
    ]

    # Fig 4.1: D1 7 mismatch scenarios (Stay time & completion rate)
    sub = df[df["mode"] == "D1_comparison"]
    sc_order = sorted(sub["scenario_id"].unique())
    short_names = [s.replace("d1_", "") for s in sc_order]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True)
    x = np.arange(len(sc_order))
    w = 0.13
    for idx, m in enumerate(methods):
        d = sub[sub["method"] == m].set_index("scenario_id").reindex(sc_order)
        ax1.bar(x + (idx - 2.5) * w, d["stay_mean"], width=w, label=m, color=COLORS[m])
        ax2.bar(
            x + (idx - 2.5) * w,
            d["completion_rate_mean"] * 100.0,
            width=w,
            label=m,
            color=COLORS[m],
        )
    ax1.set_title("D1 七类动态失配场景下的累计未完成请求停留时间（越低越好）")
    ax1.set_ylabel("累计停留时间 (req·s)")
    ax1.set_yscale("log")
    ax1.legend(ncol=3, fontsize=8)
    ax2.set_title("D1 七类动态失配场景下的请求完成率（越高越好）")
    ax2.set_ylabel("完成率 (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=15, ha="right")
    ax2.set_ylim(0, 108)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_1_d1_mismatch.png")
    plt.close(fig)

    # Fig 4.2: Backlog time-series on combined stress
    trace_path = root / "raw" / "combined_backlog_traces.csv"
    if trace_path.exists():
        tdf = pd.read_csv(trace_path)
        fig, ax = plt.subplots(figsize=(9.0, 4.4))
        for m in methods:
            g = tdf[tdf["method"] == m].groupby("time_s")["backlog"].mean().reset_index()
            if not g.empty:
                ax.plot(
                    g["time_s"],
                    g["backlog"],
                    label=m,
                    color=COLORS[m],
                    linewidth=2.5 if m == "Full-Two-Scale" else 1.5,
                )
        ax.axvspan(50, 140, color="#ffcccc", alpha=0.25, label="S1↔S4 链路断连窗口")
        ax.set_title("D1 综合失配场景下的系统未完成请求积压演化曲线")
        ax.set_xlabel("运行时间 (s)")
        ax.set_ylabel("未完成请求积压数（个）")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_2_backlog_timeseries.png")
        plt.close(fig)

    # Fig 4.3: D2 Prediction error x Transition cost
    sub_d2 = df[df["mode"] == "D2_pred_cost"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for cached, etype, lbl, col, ls in (
        (1, "zero_mean", "热缓存 + 零均值误差", "#1f4e79", "-"),
        (1, "biased", "热缓存 + 有偏误差", "#1b9e77", "--"),
        (0, "zero_mean", "冷迁移 + 零均值误差", "#d95f02", "-"),
        (0, "biased", "冷迁移 + 有偏误差", "#e7298a", "--"),
    ):
        d = sub_d2[(sub_d2["cached_weights"] == cached) & (sub_d2["error_type"] == etype)].sort_values("error_fraction")
        if not d.empty:
            ax1.plot(d["error_fraction"] * 100.0, d["stay_mean"], label=lbl, color=col, linestyle=ls, marker="o", linewidth=1.8)
            ax2.plot(d["error_fraction"] * 100.0, d["actions_mean"], label=lbl, color=col, linestyle=ls, marker="s", linewidth=1.8)
    ax1.set_title("D2 预测误差与转换成本对累计停留时间的影响")
    ax1.set_xlabel("预测误差幅度 (%)")
    ax1.set_ylabel("累计停留时间 (req·s)")
    ax1.legend(fontsize=8)
    ax2.set_title("D2 预测误差与转换成本对实际重配置次数的影响")
    ax2.set_xlabel("预测误差幅度 (%)")
    ax2.set_ylabel("平均重配置动作次数")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_3_d2_pred_cost.png")
    plt.close(fig)

    # Fig 4.4: D3 Ablation
    sub_d3 = df[df["mode"] == "D3_ablation"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ab_order = [
        "Full-Two-Scale",
        "w/o PlanPrior",
        "w/o CostTrigger",
        "w/o IncrementalRepair",
        "w/o BiasCorrection",
    ]
    d3_scs = sorted(sub_d3["scenario_id"].unique())
    x = np.arange(len(d3_scs))
    w = 0.15
    for idx, m in enumerate(ab_order):
        d = sub_d3[sub_d3["method"] == m].set_index("scenario_id").reindex(d3_scs)
        ax.bar(x + (idx - 2.0) * w, d["stay_mean"], width=w, label=m, color=COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("d1_", "") for s in d3_scs])
    ax.set_title("D3 动态重配置关键机制消融对比（累计停留时间）")
    ax.set_ylabel("累计停留时间 (req·s)")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_4_d3_ablation.png")
    plt.close(fig)

    # Fig 4.5: D4 Online efficiency (horizon x beam width)
    sub_d4 = df[df["mode"] == "D4_efficiency"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for hor, col in ((2, "#1b9e77"), (4, "#1f4e79"), (6, "#d95f02")):
        d = sub_d4[sub_d4["horizon_slots"] == hor].sort_values("beam_width")
        if not d.empty:
            ax1.plot(d["beam_width"], d["decision_p95_ms"], label=f"预测时域 Hp={hor}", color=col, marker="o", linewidth=2.0)
            ax2.plot(d["beam_width"], d["stay_mean"], label=f"预测时域 Hp={hor}", color=col, marker="s", linewidth=2.0)
    ax1.set_title("D4 在线规划 P95 耗时 vs 束宽与时域（控制周期=10,000 ms）")
    ax1.set_xlabel("束搜索宽度 Bs")
    ax1.set_ylabel("单周期 P95 决策耗时 (ms)")
    ax1.legend(fontsize=8)
    ax2.set_title("D4 规划超参数对累计停留时间的影响")
    ax2.set_xlabel("束搜索宽度 Bs")
    ax2.set_ylabel("累计停留时间 (req·s)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_5_d4_online_efficiency.png")
    plt.close(fig)


def plot_chapter5() -> None:
    fig_dir = ROOT / "artifacts/formal/chapter5_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 5.1: C1 2x2 factorial
    c1_path = ROOT / "artifacts/formal/chapter5_c1_c3/c1_summary_bootstrap_95ci.csv"
    if c1_path.exists():
        c1 = pd.read_csv(c1_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        x = np.arange(len(c1))
        cols = ["#d95f02", "#7570b3", "#1b9e77", "#1f4e79"]
        yerr_lo = np.maximum(0.0, c1["stay_mean"] - c1["stay_ci95_lo"])
        yerr_hi = np.maximum(0.0, c1["stay_ci95_hi"] - c1["stay_mean"])
        ax1.bar(x, c1["stay_mean"], yerr=[yerr_lo, yerr_hi], capsize=4, color=cols[: len(c1)])
        ax1.set_xticks(x)
        ax1.set_xticklabels(c1["combo"], rotation=15, ha="right", fontsize=8)
        ax1.set_title("C1 2×2 联合实验：累计请求停留时间")
        ax1.set_ylabel("累计停留时间 (req·s)")

        ax2.bar(x, c1["completion_rate_mean"] * 100.0, color=cols[: len(c1)])
        ax2.set_xticks(x)
        ax2.set_xticklabels(c1["combo"], rotation=15, ha="right", fontsize=8)
        ax2.set_title("C1 2×2 联合实验：请求完成率")
        ax2.set_ylabel("完成率 (%)")
        ax2.set_ylim(0, 108)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_1_c1_factorial.png")
        plt.close(fig)

    # Fig 5.2: C2 Real A6000 TCP prototype vs DES + mapped sensitivity
    c2_json = ROOT / "artifacts/formal/chapter5_c2/c2_prototype_vs_des.json"
    c2_sens = ROOT / "artifacts/formal/chapter5_c2/c2_mapped_sensitivity.csv"
    if c2_json.exists() and c2_sens.exists():
        cal = json.loads(c2_json.read_text(encoding="utf-8"))
        sdf = pd.read_csv(c2_sens)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.bar(
            [0, 1],
            [cal["prototype_mean_e2e_ms"], cal["des_mean_e2e_ms"]],
            width=0.35,
            label="均值时延",
            color=["#1f4e79", "#1b9e77"],
        )
        ax1.bar(
            [0.38, 1.38],
            [cal["prototype_p95_e2e_ms"], cal["des_p95_e2e_ms"]],
            width=0.35,
            label="P95 时延",
            color=["#4f81bd", "#66c2a5"],
        )
        ax1.set_xticks([0.19, 1.19])
        ax1.set_xticklabels(["真实4进程TCP原型\n(A6000+CloudSEN12)", "同轨迹 DES 仿真器"])
        ax1.set_title(f"C2 原型与仿真同轨迹对照（积压MAE={cal['backlog_mae_requests']:.2f}）")
        ax1.set_ylabel("端到端时延 (ms)")
        ax1.legend(fontsize=8)

        x = np.arange(len(sdf))
        w = 0.25
        ax2.bar(x - w, sdf["static_pa_mip_ms"], width=w, label="PA-MIP（静态）", color="#1f4e79")
        ax2.bar(x, sdf["static_lp_round_ms"], width=w, label="LP-Round（静态）", color="#1b9e77")
        ax2.bar(x + w, sdf["static_modpg_ms"], width=w, label="ModPG（静态）", color="#d95f02")
        ax2.set_xticks(x)
        ax2.set_xticklabels(["低倍率档", "标称档", "高倍率档"])
        ax2.set_title("C2 S1–S3 映射算力倍率敏感性检验")
        ax2.set_ylabel("平均端到端时延 (ms)")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_2_c2_prototype_and_sensitivity.png")
        plt.close(fig)

    # Fig 5.3: C3 Constellation scaling (4, 8, 12, 16 nodes)
    c3_path = ROOT / "artifacts/formal/chapter5_c1_c3/c3_scaling.csv"
    if c3_path.exists():
        c3 = pd.read_csv(c3_path)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        for rule, lbl, col in (
            ("fixed_per_node", "单星资源固定（总量随规模增长）", "#1f4e79"),
            ("fixed_total", "总资源固定（拆分至多星）", "#d95f02"),
        ):
            d = c3[c3["scaling_rule"] == rule].sort_values("num_nodes")
            ax1.plot(d["num_nodes"], d["static_solve_time_ms"] / 1000.0, label=lbl, color=col, marker="o", linewidth=2.0)
            ax2.plot(d["num_nodes"], d["dynamic_mpc_decision_p95_ms"], label=lbl, color=col, marker="s", linewidth=2.0)
        ax1.set_title("C3 规模扩展：PA-MIP 静态求解时间")
        ax1.set_xlabel("星座节点数 N")
        ax1.set_ylabel("求解时间 (s)")
        ax1.legend(fontsize=8)
        ax2.set_title("C3 规模扩展：动态 MPC 单周期 P95 决策时间")
        ax2.set_xlabel("星座节点数 N")
        ax2.set_ylabel("决策时间 (ms)")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_3_c3_scaling.png")
        plt.close(fig)


def main() -> None:
    ch3 = ROOT / "artifacts/formal/chapter3_realistic"
    ch4 = ROOT / "artifacts/formal/chapter4_dynamic"
    if (ch3 / "statistics" / "summary_bootstrap_95ci.csv").exists():
        plot_chapter3(ch3)
    if (ch4 / "statistics" / "summary_bootstrap_95ci.csv").exists():
        plot_chapter4(ch4)
    plot_chapter5()
    print("All thesis figures generated successfully.")


if __name__ == "__main__":
    main()
