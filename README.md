# ReLACE: Runtime Lightweight Adaptive Connectivity Enhancement for Large-Scale ANNS Graphs

## 我们要解决什么问题？
- 图索引在 OOD 查询时，会面临精度下降/search 开销增加的问题，
- 而多模态使得 OOD-ANNS 场景更广泛
- 像 RoarGraph 这类“离线用大量历史查询做二分图投影+连通性增强”的方法构建重、依赖足量历史查询，且难以适配查询分布漂移。

## Related Works
- OOD-DiskANN
- RoarGraph
- NGFix
具体的见：[notes](./ANNS-Paper-Read.md)

## Motivation
- 现有工作的缺点
    - 历史query选择：
        - OOD-DiskANN 和 RoarGraph中 是offline选择，evaluation中使用的全部train querys
        - NGFix 生成能够支持在线选择query来在线update，但是query选择逻辑是random select (从最新query中)
        - 问题：query选择过多会增加图的连通性，导致query latency增加；query选择过少会因为连通性不足导致
    - 并不是"真正"的runtime update —— 只是支持局部重构
        - deletion / insertion 都需要partial rebuild
        - NGFix需要 28.5% 的full-rebuild time for insertion + partial-rebuild；6.8% for deletion + update
        - 这些rebuild的时间内：
            - recall 无法保证
            - 读 + 写同时存在，QPS/Latency 无法保证 (一次性更新的量比较大)

- Motivation Test: 
    - Insert cause recall reduce
        - 基于 10M 数据（初始10M，新增的2M从base.1B.bin中读取10B-12B）; efSearch=100

        |efSearch|InsertPercentage|InsertCount|Recall|NDC|SearchLatency|
        |--|--|--|--|--|--|
        |100|0|-|0.909613|3744.57|0.774261|
        |100|1|0.1M|0.907068|3735.51|0.780484|
        |100|2|0.2M|0.904059|3727.32|0.778327|
        |100|3|0.3M|0.900597|3718.99|0.796216|
        |100|4|0.4M|0.896637|3710.58|0.822006|
        |100|5|0.5M|0.892326|3702.68|0.791957|
        |100|10|1.0M|0.869119|3661.93|0.816668|
        |100|15|1.5M|0.84428|3627.42|0.817817|
        |100|20|2M|0.819832|3589.71|0.807405|

        - 基于 10M 数据（初始10M，新增的2M从base.1B.bin中读取10B-12B）；efSearch=1000

        |efSearch|InsertPercentage|InsertCount|Recall|NDC|SearchLatency|
        |--|--|--|--|--|--|
        |1000|0|-|**0.994221**|22043.9|5.11515|
        |1000|1|0.1M|**0.985722**|21980.8|5.1821|
        |1000|2|0.2M|**0.977256**|21921.9|5.06599|
        |1000|3|0.3M|**0.96863**|21863.5|5.1823|
        |1000|4|0.4M|**0.959947**|21806.2|5.23623|
        |1000|5|0.5M|**0.951089**|21748.7|5.26046|
        |1000|10|1M|**0.909409**|21479.6|5.37331|
        |1000|15|1.5M|**0.871255**|21238.3|5.28925|
        |1000|20|2M|**0.836046**|21006.7|5.23023|
    
    - lazy-deletion cause latency increase
        - **NGFix Search过程** (`ngfixlib/graph/hnsw_ngfix.h`):
        ```cpp
        for (int i = st; i < st + sz; ++i) {
            id_t candidate_id = outs[i];
            if (!q->is_visited(candidate_id)) {
                q->set_visited(candidate_id);
                float dist = getQueryDist(candidate_id, query_data);
                // 检查is_deleted (通过hash map实现)
                q->push(candidate_id, dist, is_deleted(candidate_id)); 
                ndc += 1;
            }
        }
        ```
        - 1. **`candidate_set`**: 用于搜索遍历，包含所有访问过的节点（包括deleted）
        - 2. **`top_candidates`**: 用于最终结果，只包含非deleted节点
        - 3. **`get_result()`**: 只从`top_candidates`返回结果

        | deletion_type       | efs | recall   | ndc     | latency_ms |
        | ------------------- | --- | -------- | ------- | ---------- |
        | lazy_deletion(1%)|100|0.913052|<span style="color: red;">3789.43</span>|0.7871|
        | lazy_deletion(2%)|100|0.904602|<span style="color: red;">3816</span>|0.7930|
        | lazy_deletion(3%)|100|0.896121|<span style="color: red;">3843.34</span>|0.8015|
        | lazy_deletion(4%)|100|0.887440|<span style="color: red;">3874.36</span>|0.8070|
        | lazy_deletion(5%)|100|0.879137|<span style="color: red;">4043.92</span>|0.7877|
        | lazy_deletion(10%)|100|0.837139|<span style="color: red;">4166.06</span>|0.8262|
        | lazy_deletion(15%)|100|0.793129|<span style="color: red;">4224.19</span>|0.8561|
        | lazy_deletion(20%)|100|0.749664|<span style="color: red;">4411.20</span>|0.9280|


        | deletion_type       | efs | recall   | ndc     | latency_ms |
        | ------------------- | --- | -------- | ------- | ---------- |
        | real_deletion(1%)|100|0.912217|<span style="color: red;">3723.79</span>|0.8105|
        | real_deletion(2%)|100|0.902970|<span style="color: red;">3694.1</span>|0.8211|
        | real_deletion(3%)|100|0.893473|<span style="color: red;">3669.60</span>|0.7925|
        | real_deletion(4%)|100|0.883507|<span style="color: red;">3641.24</span>|0.7704|
        | real_deletion(5%)|100|0.874935|<span style="color: red;">3627.4</span>|0.7656|
        | real_deletion(10%)|100|0.835004|<span style="color: red;">3525.76</span>|0.7587|
        | real_deletion(15%)|100|0.788526|<span style="color: red;">3466.13</span>|0.7575|
        | real_deletion(20%)|100|0.741852|<span style="color: red;">3449.60</span>|0.7624|

        - 随机读取增加了 page fault ()

    - 读+写/删除 对 ANNS search造成的扰动
        - 处理参数
            - Delete QPS: 128
            - Query QPS: 128
            - total insert/delete： 1000
            - 每200次insert/delete触发一次graph 更新
        - Insert + Query 并发测试  

            | 场景 | 查询数 | 平均延迟 | P50延迟 | P95延迟 | P99延迟 |
            |------|--------|---------|---------|---------|---------|
            | **重建期间** | 2792 | 5.680 ms | 5.299 ms | 9.829 ms | 13.203 ms |
            | **非重建期间** | 1002 | 5.130 ms | 5.016 ms | 7.360 ms | 8.556 ms |
            | **差异** | - | +10.7% | +5.6% | +33.5% | +54.3% |

        - Delete + Query 并发测试 (1000次删除，每200次触发NGFix Rebuild)

            | 场景 | 查询数 | 平均延迟 | P50延迟 | P95延迟 | P99延迟 |
            |------|--------|---------|---------|---------|---------|
            | **重建期间** | 1143 | 5.809 ms | 5.307 ms | 9.501 ms | 21.533 ms |
            | **非重建期间** | 998 | 5.008 ms | 4.944 ms | 7.295 ms | 8.822 ms |
            | **差异** | - | +16.0% | +7.3% | +30.3% | +144.1% |

        - rebuild：删除20%的 addiitonal edge (未删除edge之前 recall 是0.921263)

            | stage                    | efs | recall   | ndc     | latency_ms |
            | ------------------------ | --- | -------- | ------- | ---------- |
            | after_deletion(20%)      | 100 | 0.905184 | 3527.19 | 0.7926     |
            | rebuild(10% train query) | 100 | 0.915501 | 3729.49 | 0.9743     |
            | rebuild(20% train query) | 100 | 0.917597 | 3781.90 | 0.9779     |
            | rebuild(30% train query) | 100 | 0.918783 | 3804.41 | 0.9799     |
            | rebuild(40% train query) | 100 | 0.919596 | 3816.52 | 1.1052     |
            | rebuild(50% train query) | 100 | 0.919820 | 3826.88 | 0.9665     |
            | rebuild(60% train query) | 100 | 0.920440 | 3834.78 | 0.9976     |
            | rebuild(70% train query) | 100 | 0.920432 | 3841.03 | 0.9854     |
            | rebuild(80% train query) | 100 | 0.920505 | 3846.83 | 1.0069     |
            | rebuild(90% train query) | 100 | 0.920889 | 3852.87 | 0.9918     |
            | rebuild(100% train query) | 100 | 0.921077 | 3860.05 | 1.0109    |

    - 关于选择query：是否query选择越多越好呢？以及对latency的影响

        |efSearch|Ratio|Average_Out_Degree|Recall|
        |--|--|--|--|
        |100|10%|26.557|0.851296|
        |100|20%|29.7809|0.875614|
        |100|30%|32.4183|0.891834|
        |100|40%|34.6572|0.90127|
        |100|50%|36.6017|0.906989|
        |100|100%|43.2198|0.921263|

- 我们的目标
    - 真正的 runtime update + OOD
    - 注意这里主要是应对 query 与 base-data 的distribution gap
        - 针对新 base-data node的insert；
            - node y 本身就被插入到index中，并且与相关的top-kANN直接通过 y 相连
            - 所以对于这些top-kANN (a,b,c) 不需要额外做图修复

            <img src="./pictures/insert-node.png" width=400>

            |efSearch|NGFix_Search|NGFix_Total|ReLACE_Search|ReLACE_Total|
            | ------ | ---------- | --------- | ----------- | ---------- |
            | 100  | 0.4886  | 0.4886 | 0.4718 | 0.4718 |
            | 200  | 0.8150  | 0.8150 | 0.8012 | 0.8012 |
            | 300  | 1.0996  | 1.0996 | 1.3692 | 1.3692 |
            | 400  | 1.6067  | 1.6067 | 1.5919 | 1.5919 |
            | 500  | 1.8790  | 1.8790 | 1.7002 | 1.7002 |
            | 1000 | 2.9904  | 2.9904 | 3.3135 | 3.3136 |
            | 1500 | 5.0934  | 5.0934 | 5.0580 | 5.0580 |
            | 2000 | 6.0755  | 6.0755 | 5.5592 | 5.5592 |

        - 针对 base-data node的delete；删除node之后会破坏连通性，需要Connectivity Enhance。
            - 不需要 search 过程
            - 以删除node y为例，选择所有指向y的node(eg, a,b,c); 和所有y指向的node（eg， d,e,f,g）；得到的node集合：(a,b,c,d,e,f,g)
            - 以y为query，优化这个node集合的局部连通性 (latency ms)
            - 也可以考虑DRAM + 解决self-consistency [TODO]

            <img src="./pictures/delete-sample.jpg" width=300>

            |efSearch|NGFix_Delete(ms)|ReLACE_Search(ms)|ReLACE_Delete(ms)|ReLACE_Optimize(ms)|ReLACE_Total(ms)|
            |--|--|--|--|--|--|
            |200|0.0(lazy)|0.7020|0.0032(update edge)|0.1115(更新连通性)|0.8167|
        
        - 针对 OOD-query 造成的Index-update；
            - 基于 selected hard query
            - 先Search，再修复连通性

            <img src="./pictures/insert-query.png" width=400>

    - [TODO]考虑不同的硬件特性?

- Challenges
    - 如何选择query？ 合适数量 + 需要的query 来指导 graph update
        - 定义 hard query
        - 识别 hard query (极低成本)
    - runtime 实现 connectivity enhancement
        - 使用后台thread处理，“hard query”/deletion造成的局部增强
        - 删除node的 incoming edge 怎么获取？
            - 常规方法是触发一次search
        - 当前单次 insert / deletion / NGFix update的开销
    - “过期edge“ 会拖慢在线search
        - 因为这部分OOD图连通性增强增加的 edge 都是跟query相关的，当query负载改变时，这部分就可能“过期”
        - 但是在ANNS Search中，一个node y被访问，其所有“out-degree” node都会参与distance计算，即使并不会被选择进入下一步，所以才需要delete “过期”的edge。
        - NGFix/RoarGraph等方法是基于全部重建或者局部重建（定时删除线上20% 的edge + partial rebuid）
        - 大范围删除edge会影响图的连通性，造成图的recall降低
        - delte part of additional egdes affect recall

        | efSearch |   1%   |   2%   |   3%   |   4%   |   5%   |   10%  |   15%  |
        |----------|--------|--------|--------|--------|--------|--------|--------|
        |   100    | 0.9194 | 0.9194 | 0.9186 | 0.9183 | 0.9172 | 0.9137 | 0.9092 |
        |   200    | 0.9610 | 0.9610 | 0.9603 | 0.9603 | 0.9599 | 0.9584 | 0.9561 |
        |   300    | 0.9757 | 0.9757 | 0.9753 | 0.9753 | 0.9749 | 0.9737 | 0.9724 |
        |   400    | 0.9825 | 0.9825 | 0.9823 | 0.9822 | 0.9819 | 0.9811 | 0.9801 |
        |   500    | 0.9864 | 0.9864 | 0.9863 | 0.9863 | 0.9860 | 0.9855 | 0.9846 |
        |  1000    | 0.9948 | 0.9948 | 0.9947 | 0.9947 | 0.9946 | 0.9944 | 0.9940 |
        |  1500    | 0.9970 | 0.9970 | 0.9970 | 0.9970 | 0.9969 | 0.9968 | 0.9968 | 
        |  2000    | 0.9981 | 0.9981 | 0.9981 | 0.9981 | 0.9981 | 0.9980 | 0.9979 |

    - 并发一致性 (读QPS > 写QPS)

## Solutions
- 1. **低成本**检测 hard query (easy query 说明当前的图结构已经很好支持了)
    - <del>stage 0: 前沿扰动率 FC（Frontier Churn） + 访问节点数 </del>
        - <del>定义：束搜索 (beam search) 最后两轮前沿集合替换率的平均值/高分位。直觉：铺不开时，前沿反复被更近的候选挤掉，抖动大。</del>
        - <del>计算：在现有候选队列更新时顺手计数；O(1) 额外。</del>
        - <del>触发：FC(q) > P90(FC) ⇒ 疑似 hard。</del>
        - <del>candidate的结果都比result set的结果大</del>
    
    - <del>stage 0: top-K 返回值相似度 (Cohesion)</del>

    - <del>stage 0: top-K margin: 最后两个NN之间的distance</del>

    - stage 0: NDC 
    - stage 1: 轻量二次检索的一致性检测（小幅加 efSearch）+ 自一致性差异
        - 可以复用第一次search的 candidates sets，继续检索；成本 (b'−b)/b
        - 直觉：easy query 已经获得了足够多的Top NN，所以小幅增加efSearch不会大幅改变 返回的top-K
        // result sets
        // - efSearch = 100 => [id,...]100
        // - efSearch = 200 => [id,...][id,...]
    - stage 1,扰动稳定性 (Jitter) (差异比)
        - 对查询向量做极小扰动 `q' = normalize(q + ε·noise)`, `ε ∈ [0.01, 0.05]`.
        - 再跑一次相同配置，`J = 1 − |R_b(q) ∩ R_b(q')| / k`
        - 阈值 > P90
    
    <img src="./pictures/query_hardness_scatter_plots.png" width=1000>

    - ml方法：hardness方法([paper](https://arxiv.org/pdf/2505.19001))
        - 方法 GBDT (Gradient Boosted Decision Trees)
            - 论文中的效果：100课树，tree_depth=5/6/7; 推理效果 0.03ms
        - Test效果
            - TODO：图的变化对拟合曲线的变化；需要理论解释为什么这样做？

        <img src="./pictures/hardness_predictor_scatter.png" width=800>
    
    - 额外测试： https://deploy.laion.ai/8f83b608504d46bb81708ec86e912220/embeddings/

    ```shell
    # Motivation Test; target recall = 92.13% when efSearch=100； 仅需要52%的query即可取得相同的效果
    === Results ===
    Total queries processed: 10000000
    Hard queries found: 5213335
    Hard query percentage: 52.13% 
    Processing time: 13669641 ms

    === Final Index Info ===
    current number of elements: 10000000
    max number of elements: 10000000
    Average out-degree: 49.00
    Average Capacity: 51.47
    entry point: 7596402
    ```

- 2. 低成本的近似 EH + Graph update
    - 当前的成本
        - 当前的 EH 计算需要计算矩阵(在subgraph中对每个node pair需要BFS search一遍 => O(M^2) )
        - Graph update 需要执行多次（k < M^2）, 且需要更新EH矩阵 => O(k * M^2)
    
    - 性能瓶颈分析

        - 基于10M数据，1000个queries的测试结果

            | 模块 | 平均延迟 (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 占总时间 | 占所属类别 | 备注 |
            | ---- | ----- | ---- | -------- | -------- | ---------- | ---------- | ---------- |
            | **① EH 矩阵计算（CalculateHardness）** | **0.385** | 0.394 | 0.553 | 0.616 | **34.11%** | – | EH本身较快 |
            | **② 其他逻辑（总计）** | **0.743** | – | – | – | **65.89%** | 100% | 包含2.1~2.3 |
            | ▸ 2.1 f matrix 初始化（Prepare Bitset）| 0.017 | – | – | – | 1.48% | 2.24% | negligible |
            | ▸ 2.2 getDefectsFixingEdges（距离+排序+选边）| **0.616** | 0.541 | 1.241 | 1.328 | **54.67%** | **82.96%** | 最大瓶颈 |
            | ▸ 2.3 Add Edges（锁+add_ngfix_neighbors）| 0.110 | – | – | – | 9.75%  | 14.80% | 随图状态波动 |
            | **③ 总 NGFix 时间** | **1.127** | 1.056 | 1.736 | 2.340 | 100% | – | end-to-end |

        
    - 如何减小 EH 计算量？ 
        - 回归 ANNS query的本质：检索难度 而不是 局部的escape hardness；
            - 从局部的一个node访问到其他全部top-kann node的hardness
            - 局部图的连通性：连通 = 可达 => 按照可达性划分成多个group，增加edge between groups 即可
        - 直观的，减少 M 即可减小 EH矩阵的 size； 而对于相互可达 (hardnes < 阈值τ) 的 kNN pairs，不需要参与计算
            - 类似Steiner-Hardness中 NSG 方法:

            <img src="./pictures/NSG-steiner-hardness.jpeg" width=600>

            - 采取分组策略：2跳内可达的视为相同group; demo 测试了100个query
            ```shell
            Average M (original node count): 100
            Average m (group count): 39.71
            Average reduction: 60.29%
            Min reduction: 23%
            Max reduction: 85%
            Average original EH latency: 371.54 us
            Average grouped EH latency: 235.72 us
            Speedup: 1.57619x
            Original matrix size (avg): 10000
            Grouped matrix size (avg): 1576.88
            Matrix size reduction: 84.2312%
            ```
        
        - 减少subgraph中的 edge 数目：
            - 构造 τ-可达子图 Gt: 在第一遍BFS过程中，“删除”subgraph中的 “明显困难的” 边；（按照与q的距离排序）；
    
    - 如何减小 getDefectsFixingEdges 的计算开销
        - distance 计算 + 排序操作

        ```c
        std::vector<std::pair<float, std::pair<int,int> > > vs;
        for(int i = 0; i < Nq; ++i){
            for(int j = 0; j < Nq; ++j){
                if(f[i][j] == 1) {continue;}
                int u = gt[i];
                int v = gt[j]; 
                float d = getDist(u, v);
                vs.push_back({d,{i,j}});
            }
        }
        std::sort(vs.begin(), vs.end());
        ```

        - 优化EH之后，可以减少 node 的数量，也就可以减少distance计算的数量
        - 排序：其实每一轮只需要得到 distance 最大的结果，所以这里并不需要full sort
        - 多轮处理之间，可以共享这个distance矩阵，避免重复计算
    
    - 删除节点 A 的 incoming edge 如何获取？
        - 两跳局部扫描（1-hop/2-hop）：候选集合 $𝐶=Γ(𝐴)∪⋃_{𝑢∈Γ(𝐴)}Γ(𝑢)$（A 的邻居 + 邻居的邻居）;对 𝐶 中每个节点检查其出邻接表是否包含 A，有则删。
            - 为什么有效：近邻图的边大多局部（近似 RNG/NSG 结构），指向 A 的边极大概率来自 A 周边的 1–2 跳。
            - 复杂度 graph 出度为M，O(M^2), M 一般不超过 64； 且不需要距离计算，只需要读取 c 的neighbor list
        - 近邻检索候选（“以 A 为查询”的小 ef 搜索） ：用 A 自身向量做一次 小束宽检索（ef ≪ 在线 ef），取前若干近邻节点为候选，检查其出邻接表是否含 A
            - 符合graph生成的过程逻辑
        - 对于可能遗漏的edge，需要实现在线 search 过程中，支持识别 + 删除
    
    - 局部结果：
        - 降低了AVG Insert开销约 35.85%; single insert速度增加了1.55倍
        - 与上面减少的query量一起看，最多可以提速到NGFix的 3.36 倍
        - 通过 GroundTruth 结果更新的（测试中没有包含search开销，但是search开销对于两种方法是接近一致的）

        | 模块 | 平均延迟 (ms) | P50 (ms) | P95 (ms) | P99 (ms) | 占总时间 | 备注 |
        |------|---------------|----------|----------|----------|-----------|-------|
        | **① CalculateHardnessGrouped** | **0.179** | 0.171 | 0.193 | 0.380 | **24.79%** | EH 局部 hardness 计算 |
        | ② 预处理阶段（Prepare Bitset | 0.019 | 0.019 | 0.021 | 0.022 | 2.64% | negligible |
        | **③ getDefectsFixingEdges（距离+排序+选边）** | **0.261** | 0.263 | 0.341 | 0.436 | **36.09%** | **最大瓶颈** |
        | ④ Add Edges | 0.025 | 0.020 | 0.045 | 0.055 | 3.49% | 加边加锁开销小 |
        | **⑤ Other Overhead** | **0.238** | 0.234 | 0.256 | 0.264 | **32.98%** | 包含一次group分组遍历 |
        | **⑥ TOTAL Latency** | **0.723** | 0.707 | 0.903 | 1.072 | 100% | – | end-to-end |

- 3. “过期”更新
    - 问题分析：
        - NGFix随机删除 20% additonal edge；然后再重建的过程 => 隐藏逻辑是：不再被使用的edge直接被删除，仍然需要的edge删除后会被重建。
        - 角度1: 实际上如果新增的边没有参与query过程的话，它除了会影响index size之外（不重要），并不影响ANNS性能。 =》 所以我们更应该关注被search到的node，清除这些node中的“过期edge” 
            - 问题1，如果index存储在ssd上，只是search，不应该造成对SSD的 write 操作
        - edge 和 node数量都非常大，不适合增加 per-node/per-edge metadata；也不适合LRU
        - 角度2: 从边的角度来看，因为在ANNS search 过程中，node a被选中，则其所有边和对应的 neighbors都会参与distance计算，但是只有 dist(q,b) < min(dist(q, candidate)) 时；node b才会被选中；那也就只有edge “a->b” 是有效的边  =》 不需要知道哪条边最“过期”，只需要保护有效的边即可。
        
    - 可以考虑在 runtime update graph 时，新增edge的同时，删除一些edge
        - 如何识别“哪条additianal edge”应该被删除呢
            - random delete可能导致局部图连通性被破坏
        - 一种简单方法是限制additional edge的out-degree
            - NGFix使用48作为out-degree的出度阈值，但是约93.5%的node的additional edge味超过阈值
            - 异构的out-degree threshold

            | Additonal Edge Num | Summary Percentage |
            | --------- | ------------------ |
            | **0–10**  | **40.41%**         |
            | **11–20** | **22.22%**         |
            | **21–30** | **13.54%**         |
            | **31–40** | **8.52%**          |
            | **41–47** | **8.80%**          |
            | **48**    | **6.49%**          |

    - 角度2 的一个初步方法
        - 后台threat执行，
        - 不对图中所有节点/边处理，每次只选择一个局部图（存在DRAM中，可以按 SSD page 随机选择）
        - 设定一个全局 epoch 和 page_num
        - 每个epoch开始时随机选择相应数量的的pages，将其中存储的node标记为 “过期” (node set)
        - 每次访问到这些node时，将 “选中”的 有效边 记录在 “in-serve” set中 （in DRAM）
        - 在epoch结束时，随机选择这些nodes‘ additional edge，如果不是 有效边，删除它
        - 可能会误删，但是可以重建回来，只要最终结果recall稳定，平滑即可

- 4. 并发一致性
    - backend thread 写 vs. user thread 读冲突





## 实验安排
- Overall 开销对比
    - 对比 Faiss-IVF, Faiss-HNSW, DiskANN, NGFix, Quake
    - OOD 的工作 - 对比的
    - 动态更新下的数据变化
        - recall vs. time
        - latency vs. time
    - search performance
        - QPS vs. recall
    
    - latency 的std
    
    - 2025-12-30
    <img src="./pictures/runtime_update_comparison.png" width=1200>

- 消融
    - query选择：实现相同平均acc下，使用的query数量
        - predictor 的精度分析 
            - 不同的数据集，下的predictor精度
        - predictor 的开销分析
        - insert/update一段时间之后，图变更对predictor的影响 (x轴是时间， y轴是精度/latency)； 
            - Text2Image已完成；
            - LAION 排队在跑

    - adaptive scheduling: {k, t, m, n}
        - 固定参数 
        - adaptive 方法 
            - repair： 优先保证recall
            - cleanup： 优化latency
        - RL 方法

        - x轴是时间，y轴是recall / latency

        进度： Text2Image完成；LAION还差RL的数据

    - 图修复效果分析
        - repair latency (修复过程中加边的开销 - 含计算)
        - delete latency (real deletion 的开销)
            - lazy delete
            - hash map / list -> 持续增长 -> 图越来越大
        - 过期边删除 latency

    - scalbility测试，增减core
    - 有burst的场景下，是否能够处理
    
    
    - batch size改变的场景 
    - quake 图4
    - S: search, U: update, M: maintenance, T: overall total





## predictor 预测选择的特征
- Search Budget，描述这一轮search已经花了多少effort
    - efSearch  size of search budgets
    - ndis      Number of distance computations
    - nstep     search steps
    - ninsert   Number of updates in the NN result set
    - nexpand   从candidate PQ中pop出来并访问其neighbors的节点个数

- NN Distance: 当前返回的top-k的质量
    - dclosest     top-k中最近node的distance
    - dfurthest    最远的node的distance
    - davg
    - dvar
    - dp25
    - dp50
    - dp75

- Distance Dynamics: 当前搜索是否已经收敛（进入neighbor region）
    - d_k the distance 变化in last windows


- 搜索过程本身就包含了大量关于“搜索是否收敛”的信号，所以predictor不能跟图结构绑定，应该只用在线search trace 统计信息
- 如何表示搜索过程“难”？
    - steps search过程访问了多少个node？
    - ndc
    - result candidate 被更新的次数
- 静态分析（result set： NN 距离“分布很窄” → 搜索稳定 → recall 已经靠近最终值）搜索是否收敛
    - mean distance
    - variance distance
    - median distance
    - 25% distance
    - 75% distance
    - mean distance
    - max distance （max - min 表示局部NN的稳定性， 如果max-min大，还没有走到有效局部）
- 识别局部连通性不足：搜索前沿无法跨越必要的图边界，导致 search 被困在错误 basin 或探索效率极低 （下面的指标应该是list）
    - Plateau：连通性不足常表现为：已经扩展了很多节点，但“最优距离/第 k 距离”长期不再显著改善（plateau），同时候选池仍在原地打转
        - best1(t), best1(t-W) // no need
        - bestk(t), bestk(t-W)
        - W 是一个固定的时间窗口，$\epsilon$ 是一个很小的小数；可以计算 $slope_k = \frac{bestk(t-W) - bestk(t)}{best(t-W) + \epsilon}$
    - Exploration-Efficiency
        - 连通性不足时，扩展出的邻居里真正“有效推进前沿”的比例很低；候选池反复插入/淘汰，没有多少search被放入candidate queue中
        - 每次expand的neighbor中，有多少进入到candidate queue中 effective_expand_ratio
    - 局部子图proxy
        - 在一个“导航性良好”的图里，搜索会很快进入一个局部高聚集区域，导致node的neighbors大量属于revisit
        - back_edge_rate

## predictor loss function
- 不简单是：recall比较低 or search过程比较难。而是“触发修复的收益”
- $R_ef(q)$ 表示当前efSearch下的recall@k； $R_max(q)$ 表示当前index下oracle得到的最大recall@k
    $$g(q) = max(0, R_max(q) - R_ef(q))$$
- 期望收益回归
    $$\mathcal{L}_{\text{MSE}}(\theta)=\sum_{q}\big(\hat g_{\theta}(x_q)-g(q)\big)^2.$$


## 训练数据获取
- 对每条训练 query：用不同的efSearch在index 跑 search；收集数据
    - x = 上面 11 个特征
    - y = g(q)
    - y_max = oracle下的recall精度

## 测试指标
- 定义hardness
    - 最稳的 ground truth 是 empirical hardness / effort：达到某个 recall 阈值所需的距离计算量（或访问节点数）
    - Or: Fixed budget 下的 recall 损失：1−recall(q;B)。hard query 在同预算下 recall 更差
    - 优点：
        - 与平台/图结构无关

- hardness的价值在于排序（哪个query更hard），不是精确的拟合绝对数值
    - Spearman/Kendall 排序一致性 （衡量预测 hardness 排序与真实 effort 排序的一致性）
    - Precision@p%：(被选中的query中有多少是真hard；选择5%/10%最hard的query)
    - Recall@p%: (真实hard中，被预测器抓住了多少；选择5%/10%最hard的query)

- 最后：budget reallocation收益
    - 需要多少query能够取得相同的功效



## 数据集

|Datasets|Link|Distance|Type|
|--|--|--|--|
|Text2Image-10M|https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search?|InnerProduct|Text,Image|
|DEEP-10M|https://research.yandex.com/blog/benchmarks-for-billion-scale-similarity-search?|Cosine|Image|
|SIFT-10M|http://corpus-texmex.irisa.fr/|Euclide|Image|
|LAION-10M|https://www.kaggle.com/datasets/romainbeaumont/laion400m|Cosine|Text,Image|
|WebVid-2.5M|https://github.com/matchyc/RoarGraph/blob/main/prepare_data.sh|Cosine|Text,Video|
|MainSearch-11.2M|https://zenodo.org/records/17257137|InnerProduct|Text,Image|

| Component   | ms (avg)   | Share | Notes |
|------------|------------|-------|--------|
| **dist**   | ~6.7–7.2   | ~60%  | `getQueryDist` (SIMD already; bottleneck = memory latency) |
| **other**  | ~2.3–2.6   | ~21%  | Loop, visited list, prefetch, branches |
| **heap_push** | ~0.58–0.71 | ~6%  | QuadHeap push + possible top_candidates trim |
| **neighbors** | ~0.52–0.71 | ~5%  | `getNeighbors` (pointer + metadata; cache-bound) |
| **lock**    | ~0.34–0.43 | ~3%  | Per-node `shared_lock` |
| **heap_pop**  | ~0.12–0.15 | ~1%  | `get_next_id` |
| **get_worst** | ~0.11–0.13 | ~1%  | Sampled every 50 hops |


### 执行
cd /path/to/OOD-ANNS/Ours/build/test
./test_ours --base_index_path /path/to/OOD-ANNS/data/Text2Image10M/partial_rebuild.index \
  --train_query_path /path/to/OOD-ANNS/data/comparison_10M/query.test.8M.fbin \
  --train_gt_path /path/to/OOD-ANNS/data/comparison_10M/test.gt.8M.bin \
  --additional_vector_path /path/to/OOD-ANNS/data/Text2Image10M/base.additional.10M.fbin \
  --metric ip_float \
  --result_dir /path/to/OOD-ANNS/Results/Text2Image-10M \
  --K 100 \
  --duration_minutes 300 \
  --hardness_model_path /path/to/OOD-ANNS/Models/model_path/t2i-10M-v4/model_gbdt_2000.txt


./test_ours --base_index_path /path/to/OOD-ANNS/data/LAION10M/partial_build.index \
  --train_query_path /path/to/OOD-ANNS/data/LAION10M/query.test.8M.fbin \
  --train_gt_path /path/to/OOD-ANNS/data/LAION10M/test.gt.8M.bin \
  --additional_vector_path /path/to/OOD-ANNS/data/LAION10M/base.additional.10M.fbin \
  --metric ip_float \
  --result_dir /path/to/OOD-ANNS/Results/LAION-10M \
  --K 100 \
  --duration_minutes 300 \
  --hardness_model_path /path/to/OOD-ANNS/Models/model_path/t2i-10M-v4/model_gbdt_2000.txt

### 测试roargraph
- RoarGraph 是静态索引，不支持数据更新；（不参与比较）


### 测试diskann
./tests/runtime_update_diskann \
  --base_data_path /path/to/OOD-ANNS/data/Text2Image10M/base.10M.fbin \
  --diskann_index_path /path/to/OOD-ANNS/data/Text2Image10M/t2i10m_diskann.index \
  --train_query_path /path/to/OOD-ANNS/data/comparison_10M/query.test.8M.fbin \
  --train_gt_path /path/to/OOD-ANNS/data/comparison_10M/train.gt.8M.bin \
  --additional_vector_path /path/to/OOD-ANNS/data/Text2Image10M/base.additional.10M.fbin \
  --metric ip_float \
  --result_dir /path/to/OOD-ANNS/Results/Text2Image-10M-DiskANN \
  --K 100 --duration_minutes 300

./tests/runtime_update_diskann \
  --base_index_path /path/to/OOD-ANNS/data/LAION10M/partial_build.index.base \
  --diskann_index_path /path/to/OOD-ANNS/data/LAION10M/diskann.index \
  --train_query_path /path/to/OOD-ANNS/data/LAION10M/query.test.8M.fbin \
  --train_gt_path /path/to/OOD-ANNS/data/LAION10M/test.gt.8M.bin \
  --additional_vector_path /path/to/OOD-ANNS/data/LAION10M/base.additional.10M.fbin \
  --metric ip_float \
  --result_dir /path/to/OOD-ANNS/Results/LAION-10M-DiskANN \
  --K 100 --duration_minutes 300

### 测试 FAISS
python3 /path/to/RoarGraph/faiss_runtime_test/runtime_test.py \
  --base_data_path         /path/to/OOD-ANNS/data/Text2Image10M/base.10M.fbin \
  --additional_vector_path /path/to/OOD-ANNS/data/Text2Image10M/base.additional.10M.fbin \
  --query_path             /path/to/OOD-ANNS/data/comparison_10M/query.test.8M.fbin \
  --gt_path                /path/to/OOD-ANNS/data/comparison_10M/test.gt.8M.bin \
  --metric ip  --hnsw_m 16  --hnsw_efc 500  --ef_search 1000  --K 100 \
  --duration_minutes 300  --warmup_seconds 60 \
  --result_dir  /path/to/OOD-ANNS/Results/Text2Image-10M-FAISS \
  --result_file runtime_faiss_300min.csv




./test/test_build_ngfix_recall \
    --base_data_path /path/to/OOD-ANNS/data/LAION10M/base.10M.fbin \
    --train_query_path /path/to/OOD-ANNS/data/LAION10M/query.train.2M.fbin \
    --train_gt_path /path/to/OOD-ANNS/data/LAION10M/train.gt.2M.bin \
    --test_query_path /path/to/OOD-ANNS/data/LAION10M/query.10k.fbin \
    --test_gt_path /path/to/OOD-ANNS/data/LAION10M/gt.10k.ibin \
    --output_index_path /path/to/OOD-ANNS/data/LAION10M/partial_build.index \
    --metric ip_float \
    --M 16 --MEX 48 --efC 500 --K 100 --ef_search 1000
