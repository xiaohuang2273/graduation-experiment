# 学术对比基线选取与复现规则

## 1. 选取原则

核心基线必须满足：有可核验的正式论文；算法描述足以复现或有公开代码；至少覆盖本文的服务放置、服务链通信或动态迁移之一；能够在相同节点、链路、请求轨迹和硬约束下运行。

本文包含静态初始部署和动态在线调整两个不同问题，因此第3章和第4章各设置三项核心学术基线。Random、固定副本和不调整策略仅作辅助参照，不代替学术基线。

## 2. 第3章静态部署的三项核心基线

### B1：ModPG

- 来源：Sarrigiannis et al., *VNF Placement for Service Function Chains with Strong Low-Delay Restrictions in Edge Computing Networks*, Applied Sciences, 2020，DOI `10.3390/app10186573`。
- 原方法：Modified Priority-based Greedy。先按可选位置少、时延约束强的 SFC 排优先级，尽可能将连续 VNF 放在同一/少量边缘节点，再通过合并阶段减少实例化和激活成本。
- 选择理由：它直接处理 SFC、资源、带宽、时延和实例化成本，是本文概率分支链最接近的确定性贪心基线。
- 适配：将八类请求展开成带权 SFC；把 MDC 替换为卫星计算节点；传播时延和带宽使用同一网络快照；保留其优先映射和合并规则，不加入本文的联合概率、分源软亲和或 ALNS。

### B2：GAHA

- 来源：Khoshkholghi et al., *Service Function Chain Placement for Joint Cost and Latency Optimization*, Mobile Networks and Applications, 2020，DOI `10.1007/s11036-020-01661-w`。
- 原方法：Genetic Algorithm-based Heuristic Algorithm，同时编码 VNF 放置与链路映射，在异构节点上联合优化部署成本和端到端时延。
- 选择理由：它是公开发表的全局元启发式，可检验本文 PA-ALNS 相对传统遗传搜索的解质量和求解时间。
- 适配：保留论文的染色体、选择、交叉、变异和可行性修复结构；适应度统一使用本文静态目标函数和硬约束。不得额外加入 ALNS 算子或本文候选排序。

### B3：QRP-LEO

- 来源：Pfandzelter and Bermbach, *QoS-Aware Resource Placement for LEO Satellite Edge Computing*, IEEE ICFEC 2022，DOI `10.1109/ICFEC54809.2022.00016`；作者公开代码为 `pfandzelter/optimal-leo-placement`。
- 原方法：利用 LEO 星座二维环面结构，在 QoS 距离约束下选择尽量少的资源/服务位置。
- 选择理由：它是卫星边缘计算专用且有公开实现的静态放置方法，可避免所有基线都来自地面边缘网络。
- 适配：按固定的需求降序对 A～H 分别执行其 QoS 放置规则，共享同一节点资源预算；部署完成后统一使用本文公共快速分派器。适配版记为 `QRP-LEO-Adapted`，明确其原方法不处理 SFC 链路拥塞和异构推理能力。

## 3. 第4章动态调整的三项核心基线

### D1：SC-LG

- 来源：Li et al., *Service Coverage for Satellite Edge Computing*, IEEE Internet of Things Journal, 2022, 9(1):695–705，DOI `10.1109/JIOT.2021.3085129`，作者页面提供源码。
- 原方法：使用 Lyapunov 优化和 Gibbs sampling 进行资源受限的在线卫星服务放置，在服务覆盖与鲁棒性之间权衡。
- 选择理由：卫星场景、在线决策、资源约束和服务副本放置均与本文动态问题直接相关。
- 适配：覆盖收益换成完成请求/降低停留时间的统一收益，迁移动作计入本文实测转换成本；保留 Lyapunov 队列和 Gibbs 更新机制，不使用本文预测先验。

### D2：Dyna-Q-PMM

- 来源：Ray, Banerjee and Narendra, *Proactive Microservice Placement and Migration for Mobile Edge Computing*, IEEE/ACM SEC 2020，DOI `10.1109/SEC50012.2020.00010`。
- 原方法：将线性微服务工作流的预取、放置和迁移建模为 MDP，以 Dyna-Q 学习主动策略，并按低/中/高负载维护策略。
- 选择理由：它显式考虑微服务依赖、容器启动时间、迁移开销和动态负载，是本文动态微服务链的直接学习型对手。
- 适配：用户移动状态替换为请求源/热点和可达拓扑状态；动作替换为 A～H 实例创建、保留和迁移；奖励使用相同端到端停留时间、未使用实例和迁移成本。训练轨迹与测试轨迹严格分离。

### D3：SADP

- 来源：Liu et al., *A QoS Guaranteed Efficient Integration of UPF and LEO Satellite Networks*, IEEE Transactions on Network and Service Management, 2024, 21(4):3727–3739，DOI `10.1109/TNSM.2024.3400255`。
- 原方法：Static Assignment Dynamic Placement。通过静态用户分配避免过载，再依据卫星运动动态调整 S-UPF 位置以控制距离、时延和能耗。
- 选择理由：它是正式发表的 LEO 动态服务放置方法，可检验本文“分源归属 + 慢速重配置”相对卫星专用动态策略的收益。
- 适配：静态用户分配对应固定源请求归属；对每个微服务池独立执行动态位置更新；使用相同容量、可达性和转换成本。适配版记为 `SADP-Chain-Adapted`，不为其增加概率分支联合优化。

## 4. 公平性与论文表述

- 三项核心基线与本文方法使用同一输入轨迹、节点画像、网络/供电轨迹、初始资源、随机种子和停止时间。
- 静态基线部署后统一使用同一快速分派器；动态基线从同一可行初始布局开始。
- 所有方法都必须满足兼容性、CPU/GPU、内存/显存、带宽和供电硬约束；失败和超时计入可行率。
- 论文同时报告原论文方法名和本实验适配名，列出保留、替换和未实现的机制，不能把适配结果宣称为作者原始实现结果。
- Exact-MIP 只作为小规模最优参考；Random-Feasible、Hold 和 Reactive 仅作为辅助下限/常识检查，不计入“三个核心学术基线”。

