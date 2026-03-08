

## Runtime Service（main.cc 统一入口与逻辑）

`ourslib/main.cc` 实现**统一运行时更新服务**：前台 Search / Insert / Delete，后台基于 Hardness 或 Recall 的图修复，以及 Pending Delete、Lazy Delete、统计与自适应参数。入口为 `RunRuntimeUpdateService()`；可执行文件为 `test_ours`（通过 `TEST_OURS_RUN_SERVICE` 编译）或主程序 `main`，二者均调用该函数。

### 9.1 文件角色与入口

| 符号 / 文件 | 说明 |
|------------|------|
| `RunRuntimeUpdateService(int argc, char* argv[])` | 服务主函数：解析参数、加载数据与索引、启动所有线程、运行指定时长后收尾。声明于 `run_runtime_service.h`。 |
| `main()` | 当未定义 `TEST_OURS_RUN_SERVICE` 时编译，直接调用 `RunRuntimeUpdateService(argc, argv)`。 |
| `test_ours` | 当定义 `TEST_OURS_RUN_SERVICE` 时，`test_ours.cc` 仅调用 `RunRuntimeUpdateService()` 并处理 `--help`，与 main 使用同一套逻辑。 |

### 9.2 超参数（HyperParams）

所有可调参数集中在文件顶部 `namespace HyperParams` 中：

| 参数 | 含义 | 典型值 |
|------|------|--------|
| `k` | 查询 top-k | 100 |
| `ef_search` | 查询时 efSearch | 1000 |
| `ef_repair` | 后台 repair 时 efSearch | 2000 |
| `repair_topk` | repair 使用的 top-k NN 数量 | 100 |
| `search_qps_total` | 总搜索 QPS | 1000 |
| `insert_qps_total` / `delete_qps_total` | 总插入/删除 QPS | 126 / 14（约 9:1） |
| `num_search_threads` | 搜索线程数 | 8 |
| `hardness_heap_size` | 后台保留的最难查询数量 | 100 |
| `hardness_queue_max` | 特征队列最大长度 | 10000 |
| `batch_predict_size` | 批量预测大小 | 64 |
| `repair_interval_sec` | 后台 repair 周期（秒） | 1 |
| `epoch_duration_ms` / `pending_delete_page_num_init` | Pending Delete 周期与每轮页数 | 3000 / 8 |
| `warmup_sec` / `warmup_queries` | 预热时长（秒）与预热查询数 | 60 / 1000 |

### 9.3 RunRuntimeUpdateService 主流程概览

```
1. 解析命令行参数（base_index_path, train_query_path, train_gt_path, additional_vector_path, metric, result_dir, K, duration_minutes, result_file, hardness_model_path）
2. 加载数据：train queries、train GT（或现场生成）、additional vectors（插入用，必须与 base 不同）
3. 确定 metric（ip_float / l2_float），加载索引 HNSW_Ours；若提供 hardness_model_path 则加载 predictor
4. 按测试时长与插入 QPS 计算所需容量，必要时 index->resize(new_max)
5. 创建结果文件（CSV 表头），初始化全局插入 ID：next_global_insert_id = index->n
6. 启动 Pending Delete：StartPendingDelete(epoch_duration_ms, page_num)
7. 启动 Lazy Delete：StartLazyDelete()
8. 根据是否加载 predictor 二选一启动后台修复线程：
   - 有 predictor → HardnessRepairThread
   - 无 predictor → ConnectivityEnhancementThread
9. 启动 AdaptiveParamsThread（每 30 分钟根据最近 5 分钟统计调整 page_num）
10. Warm-up：执行 warmup_queries 次 search，并补齐到 warmup_sec（如 1 分钟）
11. 启动 num_search_threads 个 TestThread（前台 Search + Insert + Delete）
12. 启动 StatisticsThread（每分钟汇总 recall/ndc/latency 等并写 CSV）
13. 睡眠 duration_minutes 分钟
14. 设置 stop_test=true，依次 StopPendingDelete(true)、StopLazyDelete(true)，join 所有线程，释放索引，输出最终统计
```

### 9.4 前台：TestThread

单线程内按时间间隔交替执行 **Search、Insert、Delete**，保证总 QPS：

- **Search**：每 `search_interval_ms`（如 1000/125≈8ms）一次；随机选 query，若**已加载 hardness predictor** 则调用 `searchKnnWithLightweightMetrics`，提取 13 维特征并入队 `hardness_feature_queue`（含 query 向量），否则仅 `searchKnn`。计算 recall、ndc、latency，写入 `query_results_buffer`。
- **Insert**：每 `insert_interval_ms` 一次；从 `next_global_insert_id` 原子取新 ID，从 additional_vectors 随机取向量，调用 `InsertPoint`；成功则入队 `inserted_ids_queue` 供后续删除，并对插入得到的 search 结果做 **NGFixOptimized**（用插入时的 top-k 候选增强连通性）。
- **Delete**：按 9:1 比例，当“本线程自上次 delete 以来已插入 ≥9 个”或到达 delete 间隔且有待删节点时，从 `inserted_ids_queue` 取一个 ID，调用 `DeletePoint`（标记 lazy delete）。

全局原子计数：`total_searches`、`total_inserts`、`successful_inserts`、`failed_inserts`、`total_deletes`、`successful_deletes`、`failed_deletes`。

### 9.5 后台：HardnessRepairThread（有 predictor 时）

**目标**：预测不阻塞查询；在后台根据 hardness 分数选“最难”的查询做图修复。

- **输入**：全局队列 `hardness_feature_queue`（由 TestThread 在 search 后入队 13 维特征 + query 向量）。
- **每轮**：
  1. **Drain 队列 + 批量预测**：从队列取最多 `batch_predict_size` 条，拼成 `flat_features`，调用 `index->predictHardnessBatch` 得到分数。
  2. **维护最小堆**：按 hardness 分数保留 top `hardness_heap_size` 个（堆顶为当前最易的，新分数更高则替换堆顶）。
  3. **周期 repair**：每 `repair_interval_sec` 秒，从堆中取出若干条（最多 `repair_topk`），对每条：`searchKnn(..., ef_repair, ndc)` 取 top-100 NN，再 `NGFixOptimized(query_vec, nn_ids, nn_count, nn_count)` 做图修复。
- Pending Delete 逻辑不变，仍由独立线程/机制处理；本线程只做“最难查询”的 NGFix。

### 9.6 后台：ConnectivityEnhancementThread（无 predictor 时）

**目标**：没有 hardness 模型时，用 **recall** 作为“难度”指标，对低 recall 查询做 NGFix。

- 从 `query_results_buffer` 读本秒的查询结果，将 recall < 0.98 的加入**最小堆**（按 recall 排序，堆顶为 recall 最高的即“最易”）。
- 每秒从堆中取出最多 MAX_HARD_QUERIES（如 400）条，用 **train_gt** 作为 GT，对每条调用 `NGFixOptimized(query_data, gt, k, k)`；可多线程并行执行多条。
- 不消费 hardness 队列（无 predictor 时前台也不入队）。

### 9.7 其他线程

- **StatisticsThread**：每分钟取 `query_results_buffer`（并清空），计算 query_count、avg_recall、avg_ndc、avg_latency_ms、latency_p95_ms，与 total_searches/inserts/deletes、index->n 等一起打印并追加到 result_file（CSV）。
- **RuntimeControllerThread (RFC)**：Training-Free Runtime Controller。每 1 分钟（1 epoch）根据 `minute_stats` 的 Lp95、H=1-recall 做遥测 → EWMA 平滑 → 约束违反（eL/eDL/eH/eDH）→ 双环 PI（抗积分饱和）→ uC、uR → 仲裁与 rate limit → 映射到 (k,t,m,n)。参数：**k=repair_interval_sec**，**t=hardness_heap_size**，**m=epoch_duration_ms**，**n=pending_delete_page_num_init**。阈值（按实际 Lp95~8ms、recall 0.89–0.99 校调）：Lmax=12ms、epsL=1ms；Hmax=0.05（recall≥0.95）、epsH=0.005；参数范围 k∈[1,8]、t∈[80,400]、m∈[2000,5000]、n∈[2,16]；前 2 个 epoch 不触发 emergency；首样本初始化 Lbar/Hbar；非有限/越界或当分钟 query_count<100 则跳过；`minute_stats` 仅保留最近 120 条。

### 9.8 数据流与关键结构小结

| 名称 | 类型 | 作用 |
|------|------|------|
| `hardness_feature_queue` | queue\<HardnessQueueItem\> + mutex | 前台 search 入队 (features, query_vec)，HardnessRepairThread 消费并预测、入堆 |
| `query_results_buffer` | vector\<QueryResult\> + mutex | 每次 search 后写入 (query_idx, recall, ndc, latency_ms)；StatisticsThread 每分钟读取并清空；ConnectivityEnhancementThread 读副本更新 recall 堆 |
| `inserted_ids_queue` | queue\<id_t\> + mutex | 插入成功的 ID 入队，Delete 时出队并 DeletePoint |
| `stop_test` | atomic\<bool\> | 为 true 时所有线程退出 |
| `minute_stats` | vector\<MinuteStats\> | 每分钟统计快照（本实现中主要用于 CSV 与自适应逻辑） |

整体上，**main.cc** 把“搜索 + 插入 + 删除 + 基于 hardness/recall 的后台修复 + Pending Delete + Lazy Delete + 统计与自适应”统一在一个服务中，通过 HyperParams 和命令行参数配置，便于复现与调参。

---
