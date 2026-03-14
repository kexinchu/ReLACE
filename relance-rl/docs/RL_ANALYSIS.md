# Ours-RL 强化学习部分梳理与问题分析

## 一、整体架构梳理

### 1.1 问题设定（README）

- **目标**：在 search + insert/delete 的运行时环境下，自适应调整 4 个参数，在 **latency** 与 **recall/hardness** 之间做 trade-off。
- **参数含义**：
  - `k` = repair_interval_sec（每 k 秒做一次 repair）
  - `t` = hardness_heap_size（保留 top-t 最难 query 做修复）
  - `m` = epoch_duration_ms（pending delete 周期）
  - `n` = pending_delete_page_num_init（每轮删边页数）
- **控制逻辑**：Repair 倾向提高质量/降 hardness、增加边；Cleanup 倾向降边/降延迟、可能伤质量。RL 负责决定何时加强 repair、何时加强 cleanup。

### 1.2 MDP 建模

| 要素 | 设计（README） | 当前实现 |
|------|----------------|----------|
| **Epoch** | 1 分钟 | 1 分钟（AdaptiveRLThread 每 60s 醒一次） |
| **State \(s_t\)** | \(L_{p95}, \Delta L_{p95}, H(t), \Delta H(t)\) | `RLState`: L_p95, dL_p95, H, dH；来自上一分钟的 `MinuteStats` |
| **Action \(a_t\)** | \(\Delta k, \Delta t, \Delta m, \Delta n\) 相对调整 | `RLAction`: dk, dt, dm, dn ∈ {-1,0,+1}，且最多 2 个非零 |
| **参数更新** | README: \(k_t = \text{clip}(k_{t-1} **+** \rho^{\Delta k_t}, ...)\) | 代码: \(k_t = \text{clip}(k_{t-1} **\times** \rho^{\Delta k_t}, ...)\)（乘性更新） |
| **Loss** | \(\ell(t) = C(t) + \lambda_R R(t)\) | 一致：ConstraintCost(s) + λ_R * ActionReg(a) |
| **约束 C(t)** | \(c_L, c_{\Delta L}, c_H, c_{\Delta H}\) 四项 | 一致，公式与 README 一致 |

### 1.3 数据流

```
StatisticsThread (每 1 min)
  → 汇总 query_results_buffer → 算 latency_p95, avg_hardness, avg_ndc 等
  → 写入 minute_stats[]，并写 CSV

HardnessRepairThread / ConnectivityEnhancementThread
  → 每周期从 g_runtime_k, g_runtime_t 读 k,t；index 内用 m,n

AdaptiveRLThread (每 1 min)
  → 读 minute_stats 最新 1～2 条 → 构造 s_t (L_p95, dL_p95, H, dH)
  → 若有上一轮 (prev_s, prev_a)，用当前 s_t 算 C(s_t)、loss = C + λ_R*R(prev_a)，记录 (prev_s, prev_a, loss)
  → 选动作：train 或 epoch≤T0 用 HeuristicAction，否则 SelectAction（bandit）
  → ApplyAction 得到新 (k,t,m,n)，写入 g_runtime_* 和 index->UpdatePendingDeleteParams(m,n)
  → 更新 prev_s = s_t, prev_a = a_t
```

### 1.4 三阶段

- **Phase 0（Safe warm-up）**：只用启发式 \(a^{\text{heur}}\)，收集 \(D_0 = \{(s_t, a_t, \ell(t+1))\}\)。  
  实现：`train_mode || epoch <= T0_epochs` 时用 HeuristicAction，且把这些样本 RecordWarmup。
- **Phase 1（Offline fit）**：在 \(D_0\) 上拟合 \(\hat{f}_\theta(s,a) \approx \ell\)。  
  实现：线性模型，特征为归一化 state (4 维) + action one-hot；Ridge 闭式解，FitOffline()；训练结束后 Save。
- **Phase 2（Online bandit）**：每 epoch 用 Conservative-UCB 在 \(A(s_t)\)（与 \(a^{\text{heur}}\) 最多差 2 个参数）里选 \(a_t\)，执行后得到 \(\ell(t+1)\)，RecordOnline，每 U 个 epoch 可增量 refit。  
  实现：SelectAction 里对候选动作算 `pred - beta_ucb * uncertainty` 取最小；Uncertainty 目前为常数。

---

## 二、与 README 的差异

### 2.1 参数更新公式（加法 vs 乘法）

- **README**：\(k_t = \text{clip}(k_{t-1} **+** \rho^{\Delta k_t}, k_{\min}, k_{\max})\)（加法）。
- **代码**：`current.k * std::pow(rho, a.dk)`（乘法）。
- **影响**：乘性更新在 k 较大时步长更大；加性更“均匀”。若严格按 README，应改为加法并保证 \(k_{\min}, k_{\max}\) 为整数时 clip 到整数。

### 2.2 H 的代理与无 predictor 场景

- **README**：H 为“一定时间窗口内 top-k query mean hardness”。
- **代码**：有 hardness predictor 时，HardnessRepairThread 把 batch 预测均值推进 `minute_hardness_samples`，StatisticsThread 汇总成 `avg_hardness`；**无 predictor 时**用 `1.0 / (1.0 + avg_ndc)` 当 H 的代理。
- **问题**：NDC 与 hardness 量纲/单调性不一定一致，代理可能扭曲约束和 loss，且与“top-k 难 query 的 mean hardness”定义不符。无 predictor 时 RL 仍可跑，但目标与 README 不完全一致。

---

## 三、潜在问题分析

### 3.1 状态与因果（lag）

- **设计**：\(\ell(t+1) \approx f(s_t, a_t)\)，即用 \(s_t\) 和 \(a_t\) 预测**下一分钟**的 loss。
- **实现**：我们在**本分钟末**拿到的是“本分钟统计”的 `latest`，把它当作 \(s_t\)；然后算的 loss 是 `ConstraintCost(s_t) + λ_R*R(prev_a)`，其中 `s_t` 是**已经发生完本分钟**之后的状态。
- **问题**：更严谨地，\(s_t\) 应是“做决策时已知的信息”，\(\ell(t+1)\) 应是“执行 \(a_t\) 之后下一分钟的 loss”。当前用“本分钟末的 s_t”去配“本分钟末算出来的 C(s_t)”作为 label，相当于用**同一分钟的状态**既当特征又当标签的一部分（C(s_t) 来自 s_t），因果上更接近“用 prev_s 和 prev_a 预测当前分钟的 C(s_t)”而非“预测下一分钟的 loss”。若环境滞后明显，应显式用 prev_s、prev_a 预测**下一分钟**的 C(s_{t+1})（即下一轮得到的 s_t）。

### 3.2 启发式动作过于稀疏

- HeuristicAction 在很多状态下返回 (0,0,0,0)，只在 H 高、L 高或都低时改 1～2 个维度。
- **问题**：\(D_0\) 里大量相同动作，设计矩阵动作维度几乎共线，Ridge 仍可解但 \(\hat{f}(s,a)\) 对不同 a 的区分能力弱；Phase 2 时 bandit 容易退化成“总是选和 heuristic 差不多的动作”，探索有限。可考虑在 Phase 0 加少量随机探索（ε-greedy 或对 heuristic 加小扰动），使动作分布更分散。

### 3.3 Uncertainty 为常数

- `Uncertainty(s, a)` 恒为 `config_.beta_ucb`，与 (s,a) 无关。
- **问题**：Conservative-UCB 为 `pred - β * uncertainty`，若 uncertainty 恒定，则等价于“选预测 loss 最小的 a”，没有随 (s,a) 的探索偏好；无法实现“不确定的 (s,a) 多探索”。建议改为与 (s,a) 访问次数或预测方差相关（例如 LinUCB 的置信区间宽度），或至少对“少见动作”给更大 uncertainty。

### 3.4 线性模型表达能力

- 当前 \(\hat{f}_\theta(s,a)\) 为线性：`[s_norm; action_one_hot]` → 标量。
- **问题**：s 与 a 的交互仅通过 one-hot 的权重体现，没有显式 s×a 交互项；若真实 \(\ell(s,a)\) 非线性或交互强，拟合会受限。README 建议 MLP 或 multi-head 预测再合成 \(\hat{\ell}\)，可考虑增加二次项或小型 MLP。

### 3.5 增量更新时覆盖 warmup

- RecordOnline 里每 U 个 epoch 把当前 `online_s_/a_/loss_` 追加到 `warmup_*`，调用 FitOffline()，再把 warmup 恢复成原来的长度（pop_back 掉刚加的）。
- **问题**：FitOffline() 会**重算并覆盖** `theta_` 和 `bias_`，且是在“warmup + 当前 online 全量”上拟合；恢复 warmup 后，online 缓冲仍保留，但下次增量又会重新把同一批 online 再加进去，相当于每次增量用的“在线数据”是累积的，而 warmup 不变。若 online 数据分布漂移，模型会逐渐偏向新数据；若希望“只对最近一段在线数据”做增量，需要明确窗口或衰减，而不是无限累积 online_*。

### 3.6 Save/Load 与动作集一致性

- Save 只写 `theta_.size()`、`theta_`、`bias_`、trained_；Load 按保存的 size 读入。
- **问题**：若将来修改 `BuildDiscreteActionSet`（例如放宽“最多 2 个非零”或改 delta 集合），动作数变化，`theta_.size() = 4 + num_actions` 会变，旧模型文件与新代码不兼容，Load 后维度对不上或静默错误。建议在 Save 时写入“动作集版本”或 num_actions，Load 时校验。

### 3.7 线程与统计时序

- AdaptiveRLThread 每 60s 醒一次；StatisticsThread 也是每 60s 写一次 `minute_stats`。
- **问题**：若两者不同步，可能出现“RL 醒来时本分钟的 stats 还没 push”，则读到的是上一分钟；或同一分钟被统计了两次。当前实现是 RL 先 sleep 60s 再读 `minute_stats.back()`，统计线程也在每分钟末 push，逻辑上可行，但依赖两者节奏一致；若统计线程因负载偶尔延迟，RL 可能连续两次读到同一分钟。可考虑用“epoch 序号”或时间戳对齐，避免重复使用同一分钟。

### 3.8 约束与归一化尺度

- 状态特征归一化用 `s.L_p95 / L_max`、`s.dL_p95 / L_max` 等；ConstraintCost 里也用 L_max、H_max 做分母。
- **问题**：若实际 L_p95 长期远小于 L_max（例如 L_max=100 而实际 5～10），则 c_L 几乎恒为 0，约束项对 loss 贡献小，学习信号弱；且特征尺度小，若与 action one-hot 混在一起，可能需要不同的正则或学习率。可考虑对 L、H 使用更贴近实际分布的 scale，或对约束项做缩放。

### 3.9 T0 与 train/test 语义

- 代码里 `use_heuristic = train_mode || (epoch <= T0_epochs)`：train 模式下**始终**用 heuristic；test 模式下前 T0 个 epoch 也用 heuristic，之后用 bandit。
- **问题**：README 的 Phase 2 是“在线学习”，即边跑边用 bandit 并可能更新模型；当前 test 模式是“加载已训练模型 + 前 T0 分钟仍用 heuristic”，与“一上来就用 bandit”的直觉略有差异。若希望 test 时从第一分钟就用 bandit，可设 T0=0 或单独分支。

### 3.10 无 hardness predictor 时 H 的代理

- 使用 `1.0/(1.0+avg_ndc)` 作为 H：NDC 大 → 代理 H 小。
- **问题**：NDC 与“查询难度”的语义不完全一致；且 NDC 数值可能很大（例如上万），导致代理 H 接近 0，dH 和约束 c_H、c_ΔH 几乎不起作用，RL 主要在看 L_p95。若希望无 predictor 时仍做 recall/hardness 导向的调整，需要更贴合的代理（例如 1-recall 或基于低 recall 查询比例）。

---

## 四、小结与建议优先级

| 优先级 | 问题 | 建议 |
|--------|------|------|
| 高 | 因果 lag：label 用当前 s_t 的 C(s_t) | 明确用 (prev_s, prev_a) 预测“下一分钟”的 C 或 loss，或至少文档说明当前语义 |
| 高 | Uncertainty 为常数，无真实探索 | 实现与 (s,a) 或访问次数相关的 uncertainty（如 LinUCB 风格） |
| 中 | 启发式动作稀疏，D_0 动作单一 | Phase 0 加小随机扰动或 ε-greedy，丰富动作分布 |
| 中 | 参数更新公式与 README 不一致 | 可选：实现加性更新并对比乘性 |
| 中 | Save/Load 与动作集版本 | 保存/校验动作集版本或 num_actions，避免静默不兼容 |
| 低 | 线性模型表达能力 | 需要时加 s×a 交互或小型 MLP |
| 低 | 无 predictor 时 H 代理弱 | 换更贴合的代理或明确标注“无 predictor 时 RL 主要控延迟” |

以上为对 Ours-RL 强化学习部分的梳理与可能存在的问题分析；实现与 README 在整体框架上一致，主要差异和风险集中在因果时序、探索策略、数据分布与模型兼容性几处。
