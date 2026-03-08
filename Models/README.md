## Trained Models

#### Version-2
mlp: 
decision_tree: max_leaf_nodes=4096
random_forest: max_leaf_nodes=4096; num_tree=500
gbdt:          max_leaf_nodes=4096; num_tree=500

================================================================================
Per-request inference latency (ms) — mean / median / p99
================================================================================
  mlp                   mean=    0.74 ms  median=    0.73 ms  p99=    0.81 ms  std=0.03 ms
  decision_tree         mean=    0.09 ms  median=    0.08 ms  p99=    0.10 ms  std=0.00 ms
  random_forest         mean=  198.33 ms  median=  197.87 ms  p99=  319.87 ms  std=24.54 ms
  gbdt                  mean=    1.66 ms  median=    1.45 ms  p99=    5.34 ms  std=0.86 ms


<img src="./model_path/t2i-10M-v2/hardness_vs_prediction_4096.pdf" width=800>


#### Version-3
mlp: 32
decision_tree: max_leaf_nodes=8192
random_forest: max_leaf_nodes=8192; num_tree=200
gbdt:          max_leaf_nodes=8192; num_tree=200  // 效果更差（latency大幅上涨），适合更浅的数

================================================================================
Per-request inference latency (ms) — mean / median / p99
================================================================================
  mlp                   mean=    0.87 ms  median=    0.87 ms  p99=    0.98 ms  std=0.03 ms
  decision_tree         mean=    0.09 ms  median=    0.08 ms  p99=    0.10 ms  std=0.00 ms
  random_forest         mean=   99.93 ms  median=   96.98 ms  p99=  234.30 ms  std=25.11 ms
  gbdt                  mean=    7.69 ms  median=    6.78 ms  p99=   14.41 ms  std=6.03 ms  

<img src="./model_path/t2i-10M-v3/hardness_vs_prediction.pdf" width=800>


#### Version-4
mlp: 增加参数
mlp_sep: 新增
decision_tree: max_leaf_nodes=8192
random_forest: max_leaf_nodes=2048; num_tree=2000
gbdt:          max_leaf_nodes=2048; num_tree=2000

================================================================================
Per-request inference latency (ms) — mean / median / p99    // batch_size = 1 只是单独模型预测hardness的延迟
================================================================================
mlp                   mean=    0.88 ms  median=    0.87 ms  p99=    0.95 ms  std=0.04 ms
mlp_sep               mean=    0.42 ms  median=    0.42 ms  p99=    0.47 ms  std=0.01 ms
decision_tree         mean=    0.09 ms  median=    0.09 ms  p99=    0.10 ms  std=0.00 ms
random_forest         mean=  699.98 ms  median=  693.51 ms  p99=  835.30 ms  std=46.43 ms
gbdt                  mean=    2.62 ms  median=    1.97 ms  p99=   13.45 ms  std=2.23 ms 

<img src="./model_path/t2i-10M-v4/hardness_vs_prediction.pdf" width=800>

#### mlp_sep
- 把特征按组拆开，每组一个小 MLP，再拼起来做融合。
    - Budget tower（5维）：5 → 64 → 32
    - Distance distribution tower（7维）：7 → 64 → 32
    - Dynamics tower（1维）：1 → 32（或直接拼进去）
    - 融合 head：(32+32+32=96) → 32 → 1
- 这类结构的优势：
    - 让网络先在“同语义特征组”内学习组合（例如分位数关系、预算内部关系）
    - 再学习跨组交互（预算×距离分布，预算×动态）

#### top-400 hardest querys，evaluate acc:
| models       | acc    |
| ------------ | ------ |
| mlp          | 0.8325 |
| mlp_seq      | 0.8325 |
| decision_tree| 0.75   |
| random_forest| 0.755  |
| gbdt         | 0.865  |


#### 不同 batch_size下 latency
- 隔离thread - background上做 （top-1）
- 单项 test，看下合适batch
- Measuring gbdt with single CPU core
    batch_size=  1  mean_latency=0.87 ms
    batch_size=  2  mean_latency=1.27 ms
    batch_size=  4  mean_latency=1.97 ms
    batch_size=  8  mean_latency=3.44 ms
    batch_size= 16  mean_latency=6.29 ms      // 差不多是一次普通search的latency
    batch_size= 32  mean_latency=12.10 ms
    batch_size= 64  mean_latency=23.96 ms
    batch_size=128  mean_latency=47.55 ms
    batch_size=256  mean_latency=92.00 ms


#### 模型迁移C++
=== C++ LightGBM predictor correlation test (400 queries) ===
  N queries:     400
  Correlation:   0.957352
  MSE:           0.811110
  MAE:           0.892593

=== Latency vs batch_size (single CPU core, 100 runs per size) ===
  batch_size   mean_ms   P55_ms   P95_ms   P99_ms
  ----------   -------   ------   ------   ------
           1     0.155    0.153    0.181    0.199
           2     0.359    0.360    0.386    0.392
           4     0.847    0.842    0.897    0.914
           8     1.845    1.837    1.934    1.943
          16     3.664    3.649    3.904    4.072
          32     7.623    7.538    8.181    8.281
          64    15.249   15.231   15.626   16.102
         128    32.706   32.043   36.298   38.650
         256    65.366   65.059   66.698   69.267

# TODO: delete 超参 -> RL 
- 解决问题：什么时候开始修复/清理？
  - Repair（每 k 的窗口，抽 t 个 query 修复图）：倾向于 提升质量/降低 hardness，但可能 增加 edge。
  - Cleanup（每 m 周期，抽 n 个 page 删边）：倾向于 降低 edge/降低 latency，但可能 伤害质量/提高 hardness。
  - trade off

- Adaptive Adjustment (RL)
  - 关注指标：
    - hardness score：一定时间窗口内，top-k query mean hardness，记为 H，以及变化率 $\Delta H$，不显著上升
    - latency：L(mean, p50, p95), 及其变化率 $\Delta L$，保持区间稳定

  - MDP: 
    - States $s_t$ over last epoch (epoch = 1 min)
      - latency约束 $L_{p95}$  和   $\Delta L_{p95}$;        
      - hardness约束 $H(t)$  和   $\Delta H(t)$;             
    - Actions: 不输出绝对值，而是输出相对调整
      - $a_t = {\Delta k_t, \Delta t_t, \Delta m_t, \Delta n_t}$
      - $k_t = clip(k_{t-1} + \rho^{\Delta k_t}, k_{min}, k_max)$
      - $t_t = clip(t_{t-1} + \rho^{\Delta t_t}, t_{min}, t_{max})$
      - $m_t = clip(m_{t-1} + \rho^{\Delta m_t}, m_{min}, m_{max})$
      - $n_t = clip(n_{t-1} + \rho^{\Delta n_t}, n_{min}, n_{max})$

      - $\rho = 1.1$ 小步探索
      - 每次只允许修改 1 ~ 2 个参数: recall 优先级 > latency, 所以优先调整repair强度{k, t}, 其次调整cleanup强度 {m, n}
    
    - Transition:
      - repair + cleanup 不同配置下的后续查询负载 (hradness + latency)
    
    - Constraint:
      - Latency bound：
        $$c_L(t) = \max\!\left(0,\frac{L_{p95}(t)-L_{\max}}{L_{\max}}\right)$$

      - Latency drift bound：
        $$c_{\Delta L}(t) = \max\!\left(0,\frac{\Delta L_{p95}(t)-\epsilon_L}{L_{\max}}\right)$$

      - Hardness bound：
        $$ c_H(t) = \max\!\left(0,\frac{H(t)-H_{\max}}{H_{\max}}\right)$$

      - Hardness drift bound：
        $$c_{\Delta H}(t) = \max\!\left(0,\frac{\Delta H(t)-\epsilon_H}{H_{\max}}\right)$$

      - 将约束合并为总 violation cost：
      $$C(t)=w_L c_L(t)+w_{\Delta L}c_{\Delta L}(t)+w_H c_H(t)+w_{\Delta H}c_{\Delta H}(t)$$

    - optimization target
      - 目标时稳定 latency + recall/hardness
      - 最小化violation cost
        - Primary objective：
          $$\min\ \mathbb{E}[C(t)]$$

        - Action regularization：抑制参数震荡
          $$R(t)=\lVert\Delta k_t\rVert_1+\lVert\Delta t_t\rVert_1+\lVert\Delta m_t\rVert_1+\lVert\Delta n_t\rVert_1$$

        - 单步 loss（越小越好）：
          $$\ell(t)=C(t)+\lambda_R R(t)$$

    - Learner： Constrained contextual Bandit
      - actions 主要影响下一窗口的 $L_{p95}$ 与 $H$（以及其 drift），并且你只需要稳定控制。因此可以将其近似为：$\ell(t+1) \approx f(s_t, a_t)$. 即：给定当前状态摘要 $s_t$，选动作 $a_t$ 来最小化下一 epoch 的损失 $\ell(t+1)$。这正是 contextual bandit 的结构（单步反馈，不需要 replay 的 env）。

      - Instantiation（AE recommended）：Conservative Contextual Bandit（LinUCB/Thompson）
        - 设动作集合为离散档位的 delta-action（你已经把动作离散化小步化了）。
        - 学一个模型 $\hat{f}_\theta(s,a)$ 预测 $\ell$，或预测 $(L_{p95}, H, \Delta L, \Delta H)$ 再计算 $\hat{\ell}$。
        - 用 UCB/TS 做 exploration，但只在“安全域”内探索。

    - Training
      - Phase 0：Safe warm-up dataset（bootstrapped offline）
        - 用启发式控制器 $a^{\text{heur}}$（你 ablation 里的 heuristic）运行 $T_0$ 个 epoch（例如 30–120 分钟或固定 query 数）。
        - 记录数据集：$D_0 = \{(s_t, a_t, \ell(t+1))\}_{t=1}^{T_0}$; 这里的 $\ell(t+1)$ 用上面定义的 violation loss 直接算。
        - 这一步的目的是：让学习器从“可行域附近”开始，减少探索风险。
      - Phase 1：Offline initialization（supervised fit）
        - 在 $D_0$ 上训练一个初始预测器 (mlp)：
          - Direct loss model：$\hat{f}_\theta(s,a) \approx \ell$
          - 或者 multi-head metric model：预测 $\widehat{L_{p95}}, \widehat{H}, \widehat{\Delta L}, \widehat{\Delta H}$，再合成 $\hat{\ell}$
      - Phase 2：Online learning（bandit loop with safety projection）
        - 每个 epoch：
          - 1. 观测 $s_t$
          - 2. 在候选动作集合 $A(s_t)$ 中选择动作  
              - Conservative-UCB：
                $a_t = \arg\min_{a \in A(s_t)} \ \hat{f}_\theta(s_t,a) - \beta \cdot \text{uncertainty}(s_t,a)$
              - 但只允许在启发式动作的邻域内：
                $\|a - a_t^{\text{heur}}\|_0 \le 2 \quad (\text{最多改 2 个参数})$
          - 3. 执行动作得到 $\ell(t+1)$
          - 4. 将新样本加入在线数据集 $D$，做增量更新（每 $U$ 个 epoch 更新一次）

- repair_interval_sec 就是 k
- hardness_heap_size 就是 t
- epoch_duration_ms 就是 m
- pending_delete_page_num_init 就是 n

- 消融实验
  - static静态参数
  - Heuristic 动态参数
    - 优先保护recall: 在 hardness score 恶化时，优先repair
    - latency 持续增加：优化cleanup
  - Ours





# SSD上的内容
# AI工具