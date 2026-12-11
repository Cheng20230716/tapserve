# TAPServe 单周期配置实验

用固定批大小的多模态 Llama 仿真配置，联合选择三个阶段的同规格 worker 数量、类型和各视觉类的连续保留率。目标是一个周期内的实例租金加上 η 倍加权质量损失。本实现遵循随论文提供的 Markdown。默认示例已经运行，输出在 result.json。

## 运行

使用 Python 3.11 或更高版本，从项目目录运行

```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

默认重放起点为 2024-10-15 12:00:00 UTC，周期为 600 秒。换配置或窗口可运行

```bash
python run.py --config config.json --trace data/AzureLMMInferenceTrace_multimodal.csv.gz --start 2024-10-15T12:10:00Z --seconds 600 --output next_window.json
```

## 数据与类别

使用 Microsoft Azure 的 Azure LMM Inference Trace 2025 原始压缩文件，SHA-256 为 1393ef21cc7e5e5a3155beea168edbb1b86b26d016464f102b580ff81e474e15。时间、图像数、上下文和输出长度取自生产 trace。包内保留原始文件和 CC BY 4.0 许可证。使用数据发表论文时引用 Qiu et al., *ModServe: Modality- and Stage-Aware Resource Disaggregation for Scalable Multimodal Model Serving*, SoCC 2025。[数据说明](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLMMInferenceDataset2025.md) · [原始文件](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLMMInferenceTrace_multimodal.csv.gz)

workload.py 选择左闭右开的时间窗口，按无图、单图、多图统计请求数。到达率为计数/窗口秒数，权重为计数/总请求数。原始 ContextTokens 已含视觉部分。对 n 张图和总上下文 C，仿真假设总视觉 token 为 min(576n, max(n, floor(3C/4)))，逐图均分，余数分给前几张。文本长度取 C 减去总视觉 token。576 可在配置中修改。此分解保留上下文总长度。

每类以 (图像数、文本长度、视觉长度、输出长度) 的逐维中位数为中心，按各维除以 max(1,中位数) 后的绝对距离之和，选最近的一条实际请求作类别代表。每类的率、权重使用全量计数。该近似忽略类内离散与尾部样本；结果中的硬约束只针对这些代表。批到达率使用 λ/B，未模拟逐条排队和凑批等待。

## 输入参数与预测器

config.json 给出可直接替换的模拟配置，包括三个 A100 80GB MIG 规格的可同时分配库存、各阶段候选规格、单实例可用显存和元/小时租价。该库存视为已提供的逻辑实例，各规格库存无物理重叠。EP、PD 两段同时有效的带宽固定为 8、12 GB/s（十进制）；本场景各部署共用该带宽假设。参数均为演示用值。模拟 8B 级 Llama 解码器和独立视觉编码器，KV 参数为 32 层、8 KV heads、128 head dimension、2 bytes/元素，即 131072 bytes/token。模型权重和临时工作区已包含在各阶段 base 项。

| 模块 | 配置 / 单位 | 对应实现 |
|---|---|---|
| 质量 | 类别 a、b、lo、hi；相对未剪枝基线在归一化质量指标上的分数下降 | a(1−γ)^b。文本损失为零，权重分母包含文本请求 |
| 批服务时间 | 每规格 E、P、D 系数数组；预测值为秒/批 | E 使用剪枝前逐图长度和、平方和；P 使用有效上下文的一次、二次项；D 使用累计 KV 访问项 |
| 峰值显存 | base 和增量项均以字节计 | E 为 base+B·视觉 token·增量；P 为 base+B·有效上下文·(κ+临时激活增量)；D 为 base+Bκ·(有效上下文+输出长度) |
| 通信 | emb_bytes、两段 links_Bps、各类 theta（秒） | 用保留视觉表示计算 EP 负载，用整个有效输入上下文的 KV 计算 PD 负载 |
| 目标与容差 | eta、epsilon_max、eps_obj、solver_ftol | 分别是质量惩罚权重、硬质量预算、目标允许误差和数值搜索容差 |

默认 B=4。变更 B 时需替换对应批大小的 profiling 系数，再同步 profile_batch。每个 worker 同时执行一个同类批，阶段容量约束对各类负载求和，显存逐类检查。纯文本保留 E 的固定调度/执行开销。对实际系统，应以 profiling 值替换这些模拟参数，并用实际整数保留长度、KV 块分配以及输出上限复核。

## 求解与状态

model.py 实现两种数值表示共享的模型方程、残差和库存枚举。solver.py 按成本升序遍历全部库存允许的部署。对固定部署，用逐类显存和通信约束的解析上界收紧 γ 区间。对同一个联合目标阈值，先尝试已保存的见证和边界，再用 SciPy SLSQP 在固定维数的连续变量上最大化归一化最小余量。端点已可判定时直接返回。每个候选都须通过原单位下的有理数验证。

单调排除用区间左端的最小资源需求以及右端的最小损失。必要时沿最长维分割剩余区间；所有子箱都排除才据此判不可行。该方法依赖非负资源系数和非增质量曲线。分数指数使用有理上下包络，到边界无法判定时允许 UNKNOWN。默认 b 为正整数，质量计算精确。修改的 b 支持小有理数（例如字符串 "3/2"）。代码使用精确的成本、阈值和见证更新上下界，并允许用已验证目标上界收紧 U。

- CERTIFIED_GAP 表示已有可行见证，且在当前模型内 U−L ≤ eps_obj。
- UNKNOWN 表示存在未决阈值；保留历史及已经验证的最佳方案。无见证时 upper 为空。
- INFEASIBLE 表示初始阈值时全部候选都被排除，或库存无法配置三个阶段。
- EMPTY 表示窗口没有请求，实例数和成本为零。

该有限预算判定器并非 Markdown 理论部分的完备实代数后端，不能对所有输入承诺多项式时间求出加性近似解。默认实例能够用解析界和严格见证完成判定。

## 读取输出

deployment 给出各阶段规格和数量；classes 给出保留率、单类预测损失、加权贡献、分阶段服务秒数、峰值字节及两段通信总秒数。cost_yuan 为周期实例租金，loss 为所有请求加权的预测分数下降，J 为联合目标。精确核验可使用 exact_visual_gamma（顺序与 workload 中视觉类一致）、loss_interval 和分数字符串 lower/upper。不同单位的余量在 min_residual_by_unit 中分开报告。history 逐轮记录阈值、判定及部署计数。

默认窗口运行得到 1 个 1g.10gb 编码实例和 2 个 3g.40gb 实例（Prefill 与 Decode 各 1 个）。单图保留率 1，多图约 0.19247。周期租金约 0.96667 元，加权损失约 0.02623；后者是模拟预测值。多图类的通信达到 0.07 秒上限。
