# 论文正式仿真实验汇总报告（第 3～5 章）

生成日期：2026-12-10（Asia/Shanghai）  
统计口径：第 3 章（S1–S5）、第 4 章（D1–D4）与第 5 章（C1）均采用 **30 个配对随机种子 + 2,000 次 Bootstrap 95% 置信区间**；所有实验硬约束违约数均为 **0**。

---

## 一、证据边界与业务语义核验

1. **三类证据严格区分**（不得混称“实测”）：
   - **宿主机 / RTX A6000 实测**：CloudSEN12-high 211 个真实分层 13×512×512 样本上的 A–H 执行时延、共享 GPU（1/2/4 实例）非线性吞吐、模型冷/热加载与排空、`nvidia-smi` GPU 功耗，以及 C2 四进程真 TCP 套接字原型对照。
   - **倍率映射节点**：S1（RK3588）、S2（Ryzen AI 9）、S3（Jetson Orin NX）按显式算力倍率与资源/功耗包络映射，并通过 C2 低/标称/高三档敏感性实验检验结论稳健性。
   - **物理驱动离散事件仿真**：基于圆轨道 + J2 摄动的 Walker 星座轨道动力学、地球边缘视线遮挡（LOS）、ACM 分档有向星间链路、圆柱地影供电、10,000 条 CloudSEN12 真实经纬度元数据驱动的星下点联合概率，以及四阶段事件驱动仿真器（DES）。
2. **B/C 分支语义核验**：
   - Sentinel-2 MSI 为太阳同步被动光学传感器，CloudSEN12 全部 10,000 条样本的太阳高度角 `s2_view_sun_elevation` 均大于 0°，不存在夜间光学影像。因此实验采用 **B=常规光照（≥40°）、C=低太阳高度角（<40°）**，建议同步修订论文正文对应表述。

---

## 二、第 3 章静态初始部署正式结果（PA-MIP vs 五类多范式基线）

原始数据与统计：[artifacts/formal/chapter3_realistic](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/statistics/summary_bootstrap_95ci.csv)  
高清图表目录：[artifacts/formal/chapter3_realistic/figures](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/figures)

### 2.1 S1 不同业务负载对比（200 Mbps 真实星间链路，平均时延 ms / 实例数）

| 总负载 (req/s) | PA-MIP（本文） | LP-Relax-Round | ModPG (2020) | GAHA (2020) | QRP-LEO (2022) | Random-Feasible |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | **219.5 (24.0)** | 224.6 (23.0) | 1625.3 (8.0) | 362.7 (19.9) | 2446.4 (8.0) | 819.2 (15.8) |
| 4 | **233.1 (24.0)** | 243.3 (30.4) | 2616.6 (9.0) | 438.7 (19.4) | 1118.8 (25.0) | 1038.1 (16.0) |
| 8 | **257.6 (24.0)** | 262.4 (37.0) | 506.5 (15.0) | 1068.9 (16.0) | 不可行 | 1354.7 (16.6) |
| 12 | **286.9 (24.0)** | 288.1 (37.1) | 不可行 | 1269.7 (13.0) | 不可行 | 986.3 (18.0) |
| 16 | **316.4 (24.0)** | 320.6 (37.1) | 不可行 | 不可行 | 不可行 | 不可行 |

### 2.2 S3 真实星间带宽（50–500 Mbps）与多跳/Walker 轨道拓扑对比

| 场景 | PA-MIP（本文） | LP-Relax-Round | ModPG (2020) | GAHA (2020) | QRP-LEO (2022) | Random-Feasible |
|---|---:|---:|---:|---:|---:|---:|
| 50 Mbps ISL | **587.6 (25.0)** | 767.2 (38.6) | 2560.0 (22.0) | 不可行 | 不可行 | 不可行 |
| 100 Mbps ISL | **364.1 (25.0)** | 378.9 (37.1) | 3440.0 (18.0) | 1889.5 (16.2) | 不可行 | 3054.1 (16.3) |
| 200 Mbps ISL | **233.1 (24.0)** | 243.3 (30.4) | 2616.6 (9.0) | 438.7 (19.4) | 1118.8 (25.0) | 1038.1 (16.0) |
| 500 Mbps ISL | 141.5 (**20.6**) | 138.5 (22.0) | 592.2 (8.0) | 200.9 (18.2) | 1167.2 (8.0) | 396.9 (15.9) |
| 全连接（150 Mbps） | **294.5 (24.0)** | 298.8 (37.1) | 2443.1 (19.0) | 1309.1 (16.6) | 不可行 | 1701.2 (16.6) |
| 稀疏多跳（150 Mbps） | **304.5 (23.9)** | 308.0 (37.1) | 846.0 (23.0) | 1130.8 (16.1) | 1617.5 (24.0) | 1803.3 (16.8) |
| 环形多跳（150 Mbps） | **318.4 (23.9)** | 322.6 (37.1) | 865.4 (22.0) | 1066.1 (17.2) | 不可行 | 2554.7 (18.0) |
| Walker 轨道快照 | **229.8 (24.5)** | 231.6 (35.0) | 2611.4 (16.0) | 504.4 (16.2) | 1245.8 (22.0) | 1024.2 (15.7) |

### 2.3 S2 分源联合概率异构度与 S4 静态消融

- **分源概率异构度（0.0 → 0.9）**：PA-MIP 平均时延从 **309.6 ms 单调降至 292.8 ms**，证明分源联合概率感知在各星业务分布分化时能够精准本地化热点链路；同期 GAHA 由 874.7 ms 恶化至 1253.3 ms，ModPG 由 597.2 ms 恶化至 2471.1 ms。
- **S4 静态消融**：关闭 `PA`（概率亲和）导致 100 Mbps 下时延从 **364.1 ms 恶化至 2170.0 ms（+496%）**；关闭 `AR`（自适应副本）在 50/100 Mbps 及 ≥8 req/s 下全部不可行；关闭 `Marginal`（全局边际拥塞分配）在 50 Mbps 下时延从 **587.6 ms 升至 813.4 ms（+38.4%）**。

### 2.4 静态排队代理 vs 离散事件仿真（DES）校验

详见 [des_proxy_verification.csv](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/statistics/des_proxy_verification.csv)：

| 场景 | 静态代理均值 (ms) | DES 真实均值 (ms) | DES P95 (ms) | DES 完成率 | 相对误差 |
|---|---:|---:|---:|---:|---:|
| `s1_load_4` | 233.1 | 216.9 | 461.5 | 98.9% | **7.46%** |
| `s1_load_8` | 257.6 | 229.8 | 509.5 | 99.1% | **12.09%** |
| `s3_bw_100` | 364.1 | 351.1 | 851.8 | 98.9% | **3.69%** |
| `s3_topo_sparse_mesh` | 304.5 | 274.7 | 622.5 | 98.2% | **10.88%** |
| `s3_topo_walker_t30s` | 220.2 | 199.9 | 394.1 | 98.5% | **10.18%** |

全部 5 组校验的代理相对误差在 **3.7%–12.1%** 之间（均满足 ≤15% 校准门槛），硬约束违约均为 0。

---

## 三、第 4 章动态重配置正式结果（双时间尺度 MPC vs 五类基线，30 种子）

原始数据与统计：[artifacts/formal/chapter4_dynamic/statistics/summary_bootstrap_95ci.csv](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter4_dynamic/statistics/summary_bootstrap_95ci.csv)  
高清图表目录：[artifacts/formal/chapter4_dynamic/figures](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter4_dynamic/figures)

### 3.1 D1 七类动态失配场景对比（累计停留时间 req·s / 完成率）

| 失配场景 | Full-Two-Scale（本文） | SC-LG (2022) | Dyna-Q-PMM (2020) | SADP-Chain (2024) | Reactive | Hold |
|---|---:|---:|---:|---:|---:|---:|
| 热点转移 `hotspot_shift` | **2,043 (99.8%)** | 77,902 (58.6%) | 98,142 (49.7%) | 155,111 (21.5%) | 72,338 (64.4%) | 72,338 (64.4%) |
| 短时突发 `short_burst` | **1,037 (99.8%)** | 32,631 (78.7%) | 48,119 (68.7%) | 115,187 (21.4%) | 28,646 (83.6%) | 28,646 (83.6%) |
| 持续增长 `sustained_growth` | **6,841 (99.5%)** | 117,855 (47.0%) | 141,351 (38.8%) | 203,578 (12.4%) | 111,824 (51.5%) | 111,824 (51.5%) |
| 局部链路断连 `partial_link_outage` | **967 (99.8%)** | 45,997 (67.9%) | 59,344 (61.6%) | 116,000 (22.7%) | 40,107 (76.2%) | 40,107 (76.2%) |
| 地影低电量 `low_battery_eclipse` | **934 (99.8%)** | 51,659 (67.9%) | 67,007 (61.8%) | 108,574 (37.0%) | 44,972 (75.7%) | 44,972 (75.7%) |
| 未缓存冷迁移 `uncached_cold` | **10,321 (99.7%)** | 76,784 (59.1%) | 79,522 (60.3%) | 155,263 (14.4%) | 71,743 (65.2%) | 71,743 (65.2%) |
| 综合压力 `combined_stress` | **23,084 (95.2%)** | 150,388 (40.6%) | 165,390 (35.3%) | 227,229 (13.9%) | 145,019 (44.1%) | 145,019 (44.1%) |

### 3.2 D2–D4 关键量化结论

- **D2 预测误差 × 转换成本**：在 0%–40% 零均值与有偏误差扰动下，热缓存累计停留时间保持在 **21,581–23,592 req·s**（完成率 94.5%–95.4%），冷迁移保持在 **43,422–46,275 req·s**（完成率 88.0%–89.6%），相比 Hold（145,019 req·s）均具备显著稳健净收益。
- **D3 动态消融**：关闭 `IncrementalRepair`（含表 4.1 局部联合调整）后，`combined_stress` 累计停留时间从 **23,084 飙升至 146,525 req·s（+535%）**；关闭 `PlanPrior` 后完成率由 **95.2% 降至 92.8%**、期末积压由 **151.4 升至 224.4**。
- **D4 在线求解效率**：在 $H_p \in \{2,4,6\}, B_s \in \{2,4,8\}$ 全部 9 组配置中，单周期 P95 决策耗时为 **42.2–168.2 ms**，远低于 10,000 ms 控制周期（< 1.7%），超时率为 **0%**。

---

## 四、第 5 章综合验证结果（C1 / C2 / C3）

高清图表目录：[artifacts/formal/chapter5_figures](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_figures)

### 4.1 C1 静态初始部署 × 动态重配置 2×2 联合实验（30 种子）

数据源：[c1_summary_bootstrap_95ci.csv](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_c1_c3/c1_summary_bootstrap_95ci.csv)

| 组合 | 累计停留时间 (req·s) | 平均时延 (ms) | P95 时延 (ms) | 完成率 | 期末积压 | 平均重配置次数 |
|---|---:|---:|---:|---:|---:|---:|
| `ModPG + Hold` | 117,769.6 | 22,050.6 | 72,243.0 | 53.0% | 1,516.6 | 0.0 |
| `PA-MIP + Hold` | 48,383.9 | 9,491.8 | 16,696.5 | 84.3% | 506.2 | 0.0 |
| `ModPG + MPC_ON` | 36,421.6 | 8,989.4 | 31,422.1 | 90.4% | 310.2 | 14.0 |
| **`PA-MIP + MPC_ON`** | **34,066.9** | **8,203.5** | **29,058.4** | **90.6%** | **303.0** | **8.2** |

> 相比 `ModPG + Hold`，`PA-MIP + MPC_ON` 降低累计停留时间 **71.1%**；相比 `ModPG + MPC_ON`，借助更优初始布局在达成更低时延的同时将在线重配置次数减少 **41.4%**（8.2 vs 14.0）。

### 4.2 C2 真四进程 TCP 原型（RTX A6000）vs DES 对照 + S1–S3 倍率敏感性

- **真实 4 进程 TCP 原型对照**（[c2_prototype_vs_des.json](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_c2/c2_prototype_vs_des.json)）：16 张真实 CloudSEN12 13×512×512 影像覆盖全部 8 类，在 4 个独立进程 + 真实 TCP 套接字 + 官方 `UNetMobV2_V1`（RTX A6000）上运行，掩膜 SHA-256 **100% 一致**；原型均值 1101.2 ms vs DES 920.4 ms（差距 180.8 ms 为跨进程 20.4 MB 张量 Python `pickle` 序列化与 TCP 协议栈开销），积压曲线 MAE = **0.00**。
- **S1–S3 映射倍率低/标称/高敏感性**（[c2_mapped_sensitivity.csv](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_c2/c2_mapped_sensitivity.csv)）：
  - 低倍率档：静态 PA-MIP **453.9 ms (24)** vs LP-Round 467.2 (41) vs ModPG 2087.2；动态 MPC 停留 **13,660** vs SC-LG 92,364。
  - 标称档：静态 PA-MIP **361.2 ms (25)** vs LP-Round 414.6 (41) vs ModPG 1234.2；动态 MPC 停留 **8,700** vs SC-LG 92,365。
  - 高倍率档：静态 PA-MIP **285.8 ms (25)** vs LP-Round 364.9 (42) vs ModPG 1158.0；动态 MPC 停留 **4,443** vs SC-LG 92,365。

### 4.3 C3 规模与计算效率扩展（$N=4, 8, 12, 16$）

数据源：[c3_scaling.csv](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_c1_c3/c3_scaling.csv)

| 缩放规则 | 节点数 N | 静态可行率 | 静态均值时延 (ms) | PA-MIP 求解耗时 (s) | 动态 MPC P95 决策耗时 (ms) | 动态完成率 |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_per_node` | 4 | 100% | 284.1 | 3.39 | 69.6 | 100.0% |
| `fixed_per_node` | 8 | 100% | 280.6 | 4.80 | 240.5 | 99.9% |
| `fixed_per_node` | 12 | 100% | 259.7 | 10.18 | 535.8 | 99.9% |
| `fixed_per_node` | 16 | 100% | 333.5 | 18.41 | 965.1 | 99.4% |
| `fixed_total` | 4 | 100% | 284.1 | 3.38 | 54.2 | 100.0% |
| `fixed_total` | 8 | 100% | 311.3 | 6.47 | 186.6 | 100.0% |
| `fixed_total` | 12 | 100% | 459.1 | 10.13 | 250.0 | 100.0% |
| `fixed_total` | 16 | 100% | 1111.8 | 17.00 | 507.0 | 99.7% |

> 在 16 星星座规模下，分层 DAG 剪枝使 PA-MIP 100% 获得可行解（17–18 s 离线部署），动态 MPC 单周期 P95 决策耗时保持在 **0.51–0.97 s**（低于 10 s 控制周期 10 倍以上，0 超时）。

---

## 五、论文插图清单（13 张 300-DPI 高清图）

- **第 3 章**：
  - [fig3_1_load_comparison.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/figures/fig3_1_load_comparison.png)
  - [fig3_2_bandwidth_topology.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/figures/fig3_2_bandwidth_topology.png)
  - [fig3_3_probability_sensitivity.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/figures/fig3_3_probability_sensitivity.png)
  - [fig3_4_ablation.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/figures/fig3_4_ablation.png)
  - [fig3_5_budget_and_des.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter3_realistic/figures/fig3_5_budget_and_des.png)
- **第 4 章**：
  - [fig4_1_d1_mismatch.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter4_dynamic/figures/fig4_1_d1_mismatch.png)
  - [fig4_2_backlog_timeseries.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter4_dynamic/figures/fig4_2_backlog_timeseries.png)
  - [fig4_3_d2_pred_cost.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter4_dynamic/figures/fig4_3_d2_pred_cost.png)
  - [fig4_4_d3_ablation.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter4_dynamic/figures/fig4_4_d3_ablation.png)
  - [fig4_5_d4_online_efficiency.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter4_dynamic/figures/fig4_5_d4_online_efficiency.png)
- **第 5 章**：
  - [fig5_1_c1_factorial.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_figures/fig5_1_c1_factorial.png)
  - [fig5_2_c2_prototype_and_sensitivity.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_figures/fig5_2_c2_prototype_and_sensitivity.png)
  - [fig5_3_c3_scaling.png](file:///home/xiaohuang/exp-sim/artifacts/formal/chapter5_figures/fig5_3_c3_scaling.png)
