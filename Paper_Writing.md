# ReLACE: Runtime Lightweight Adaptive Connectivity Enhancement for Large-Scale ANNS Graphs

## 我们要解决什么问题？
- 图索引在 OOD 查询时，会面临精度下降/search 开销增加的问题，(图结构被破坏，现有方法都需要定期重建)
- Motivation Test
    - 重建期间
    - 重建过程中

## Challenges - 为什么别人没有做到实时的 OOD 修复？
- 缺少cheap + 可靠的在线信号
    - 核心：
        - 什么时候开始更新：识别图连通性不足 -》 什么时候触发修复
        - 用什么query来修复
    - OOD 是“查询分布—数据分布”错位的问题。离线方法可用训练/验证集或全图结构指标；线上只能依赖一次检索产生的极少量遥测。
    - 所有Query均用于OOD修复，引入难以想象的计算复杂度
    - 需要低成本 + 召回强相关的method，作出稳健的在线判断 (从局部连通图的角度来展示连通性)
    - Motivation Test
        - 有些query 对图修复无效 vs. 有些query有效？
            - 视觉上：在base.index中，最hard的1M query vs 最eazy的1M query 的数据分布
                - 结合下图来直观的展示 eazy/hard query

                <img src="./pictures/OOD-ANNS-distribution.png" width=800>

                - 取得相同recall下，eazy Q 和 hard Q之间的latency/ndc差异
                - eazy query / hard query node分布半径/LID差距
                    
                    | - | Easy Queries | Hard Queries | 差距 |
                    |------|-------------|--------------|------|
                    | Mean Radius | 0.500055 | 0.549724 | +9.9% |
                    | Mean LID | 38.73 | 62.37 | +61.0% |

                    ```shell
                    ### Mean Radius (平均半径)
                    - 定义：query到所有GT neighbors的平均距离
                    - 意义：表示GT neighbors的平均分布半径
                    - 单位：距离单位（IP metric: 1 - dot product）

                    ### LID (Local Intrinsic Dimensionality)
                    - 定义：局部内在维度，衡量数据在局部区域的内在复杂度
                    - 计算公式：LID = -k / sum(log(d_i / d_k))
                    - 意义：
                    - 低LID：数据在局部区域更集中，更容易搜索
                    - 高LID：数据在局部区域更分散，搜索更困难
                    - 范围：通常1-200，对于高维数据（200维）通常在20-100之间
                    ```

            - 效果上：挑选 1M eazy query  + 1M hard query 来分别进行graph增强，展示efSearch = 100， 200，300，400，500，1000，2000 下的search recall，ndc，latency  (可以改成 QPS vs. recall的结果)
                - recall

                    |efSearch|base.index|with eazy 1M query| with hard 1M query|
                    |--|--|--|--|
                    |100|0.734012|0.799695|0.845843|
                    |200|0.837577|0.878869|0.919010|
                    |300|0.882337|0.912623|0.946899|
                    |400|0.908090|0.931102|0.960235|
                    |500|0.923914|0.942844|0.968894|
                    |1000|0.960993|0.970576|0.986186|
                    |2000|0.980909|0.985742|0.994033|

                    <img src="./pictures/base_easy_hard_recall_qps.png" width=600>
                
                - 因为hard query能带来更强的graph优化效果

                    |-|bas.index|eazy_query_1M.index|hard_query_1M.index|
                    |--|--|--|--|
                    |节点数|10M|10M|10M|
                    |平均出度|21.1409|23.3215|28.8737|
                    |每个query平均新增edge|-|21.81|77.33|
                    |相比base出度增加|-|2.18%|7.73%|

- 在线结构修复的性能风险（Offline-Batch Augmentation vs. Online-Greedy Patching 范式）
    - 核心：如何控制修复的开销
        - 在哪里加 + 加多少 （effective edge； 加个示意图）
        - 加边过程中的开销
        - 删除stall边
    <!-- - 在线结构修改存在路径扰动与局部连通性的改变，直接威胁 recall 与 latency
        - 新增的边修改search path，导致search过程中访问额外的边；我们只在最有必要新增边的位置新增边
        - 判断连通性 - (分组)
        - 迭代的更新，最小化边的改动 -->
    <!-- - 写-读干扰：集中结构更新时段引发search latency恶化（看P95/P99）
        - 避免集中更新，均摊开销 -->
    - 修补过期：查询分布漂移之后，曾经新增的“过期边”不再有效，反而持续增加search成本/开销
        - 过期边删除
        - adaptive 删除 (引入ML方法来优化如何选择；一些features)
    - Motivation Test
        - 后台图修复线程 不同QPS对性能的影响？（读写干扰 - Query）
            - 构造测试threat，测试QPS（单CPU）；记录这些query的recall，latency，ndc等信息；
            - 同时 后台启动修复线程（简单测试过程即可，不需要判断query的hardness，每个后台修复线程分别以10%，20%，30%。40%，50%，60%，70%，80%，90%，100% 的概率随机选择search query，并使NGFix方法来启动图修复）；
            - NGFix 多线程修复会引入冲突 segmentation fault；需要改造NGFix，增加写数据的锁控制
        - 连通性改变：同一个sub-graph中，新增的边的价值是不一样的
            - 增加1条边，扩展多个node之间的连通性
    - 全局粒度的对比：加了多少edge，有多少edge是有效的（被多次访问）；有哪些edge删除后重建的

## Design
- 挑战1：在线可判定（Observability）

- 挑战2: 稳定的在线OOD图修复
    - micro-surgery控制，极小力度 + 局部图 + 可撤销