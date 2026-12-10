# CloudSEN12 多星协同计算仿真实验

本工程实现论文中的四阶段概率服务链：

```text
A -> (B/C) -> (D/E/F/G) -> H
```

- B/C 分别对应常规光照和低太阳高度角，不再使用不适用于 Sentinel-2 的夜间分支。
- D～G 使用同一个官方 `UNetMobV2_V1` 权重，但属于四个独立的服务池。
- S4 的推理性能由本机 RTX A6000 实测；S1～S3 是明确标注的硬件映射仿真。
- 仿真结果不得表述成未实际运行的实体板卡实测结果。

## 当前阶段

当前已建立：环境诊断、业务数据类型、元数据路由、CloudSEN12 正式分层样本、A～H 接口、P1～P4 参数标定，以及第三、四章的统一开关消融框架。正式实验前标定结果见 [P1～P4 标定结果](docs/calibration_results.md)。此前 30 个配对种子的消融结果仅作为预实验，不能替代冻结参数后的正式实验。

完整的对比、消融、敏感性和综合实验安排见 [实验总计划](docs/experiment_plan.md)，机器可读的实验因子与方法清单见 [实验矩阵](configs/experiment_matrix.yaml)。实验分为 P（画像）、S（静态）、D（动态）和 C（综合）四阶段，执行顺序为 P → S → D → C。

核心对比不使用自定义贪心算法凑数：第3章与 ModPG、GAHA、QRP-LEO 三项已发表方法比较，第4章与 SC-LG、Dyna-Q-PMM、SADP 三项已发表方法比较。论文来源、适配范围与公平性规则见 [学术对比基线](docs/academic_baselines.md)。

## 环境

推荐使用 Python 3.11：

```bash
uv sync --extra dev
uv run exp-sim env-check
uv run exp-sim fetch-metadata
uv run exp-sim summarize-metadata
uv run exp-sim benchmark-smoke --device cuda --size 512
uv run exp-sim validate-p0 --model deterministic --size 32
uv run exp-sim profile-p1 --device cuda --output artifacts/p1/s4_gpu.json
uv run pytest
```

P1 需要分别生成 GPU 与 CPU 基准，然后才能构造四节点映射表：

```bash
uv run exp-sim profile-p1 --device cuda --output artifacts/p1/s4_gpu_preliminary.json
uv run exp-sim profile-p1 --device cpu --output artifacts/p1/host_cpu_preliminary.json
uv run exp-sim build-capacity-table \
  --gpu-profile artifacts/p1/s4_gpu_preliminary.json \
  --cpu-profile artifacts/p1/host_cpu_preliminary.json \
  --output artifacts/p1/capacity_preliminary.json
```

第一版结果及其适用边界见 [P1稳态性能画像](docs/p1_results.md)。

第三、四章消融实验运行与绘图：

```bash
uv run python -m exp_sim.ablation.run \
  --output artifacts/ablations --repetitions 30 --iterations 60
uv run python -m exp_sim.ablation.plot --root artifacts/ablations
```

`validate-p0` 会覆盖八类单进程请求，并用四个独立工作进程验证
`A → C → E → H → 回源`。输出包含请求级 JSONL 事件日志、阶段输入输出哈希和传输字节数。
确定性模型用于验证路由和数据交接；使用官方模型复核时运行：

```bash
uv run exp-sim validate-p0 --model official --device cuda --size 512 \
  --output artifacts/p0/official_a6000
```

需要处理 CloudSEN12 数据时安装 `data` 依赖，需要真实模型推理时再安装 `model` 依赖：

```bash
uv sync --extra data --extra model --extra dev
```

官方来源：

- 数据集：<https://huggingface.co/datasets/tacofoundation/cloudsen12>
- 本实验的 V1 高质量集：<https://huggingface.co/datasets/csaybar/CloudSEN12-high>
- 模型包：<https://github.com/IPL-UV/cloudsen12_models>
- 固定的模型仓库检查版本：`39b38ac322f7e1c2edcb006f909e7476870a76c8`

## 元数据清单格式

`exp-sim classify-metadata` 接受 CSV，至少包含：

- `sample_id`
- `s2_mean_solar_zenith_angle`
- `water_fraction`
- `bare_fraction`

后两个比例由 CloudSEN12 的 `EXTRA/ocurrence` 和 `LC10` 栅格计算，范围为 0～1。

初始太阳高度角阈值为 30°。元数据核验发现低于 30°的样本仅占 7.98%，因此正式规则在
`25/30/35/40/45°` 中选择满足两分支各占至少 15%且最接近 30°的阈值；当前数据对应 40°。
