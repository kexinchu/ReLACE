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
# SSD上的内容
# AI工具