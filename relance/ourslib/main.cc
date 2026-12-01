/**
 * Unified runtime-update service: search (foreground) + insert/delete + background hardness-based repair.
 * All tunable hyperparameters are in HyperParams at the top of this file.
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
#include "ourslib/utils/repair_candidates.h"
#include "tools/result_evaluation.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <iomanip>
#include <unordered_set>
#include <shared_mutex>
#include <ctime>
#include <mutex>
#include <queue>
#include <algorithm>
#include <functional>
#include <sstream>
#include <pthread.h>
#include <sched.h>
#include <cstdlib>
#include <cstring>
#include <x86intrin.h>

using namespace ours;

// ============ Hyperparameters (edit here) ============
namespace HyperParams {
    // Search / index
    const size_t k = 100;
    const size_t ef_search = 1000;
    const size_t ef_repair = 2000;           // efSearch for repair (live search to find current NN)
    size_t repair_topk = 100;                // repair top-N hardest queries per interval [800]
    // Throughput
    const double search_qps_total = 1000.0;
    const double insert_qps_total = 126.0;
    const double delete_qps_total = 14.0;
    const size_t num_search_threads = 8;
    // Hardness + repair (background)
    size_t hardness_heap_size = repair_topk;  // keep top N hardest queries (overridable via --param_t)
    const size_t hardness_queue_max = 10000; // cap feature queue size
    const size_t batch_predict_size = 64;    // batch size for predictor
    int repair_interval_sec = 4;             // run repair every N seconds (overridable via --param_k)
    size_t repair_num_threads = 4;           // parallel NGFix worker threads
    size_t scheduler_budget_ms = 100;        // max repair wall time admitted per cycle (0 = unlimited)
    // Pending delete (overridable via --param_m / --param_n)
    size_t epoch_duration_ms = 4000;
    size_t pending_delete_page_num_init = 4;
    // Warm-up
    const int warmup_sec = 60;
    const size_t warmup_queries = 1000;
    // CPU affinity: pin repair/scoring thread to this core (-1 = no pinning)
    // Override at runtime via --repair_cpu_core (e.g. 8, 24, 40) when running multiple experiments
    int repair_cpu_core = 8;
}
// =====================================================

// Global variables for test control
std::atomic<bool> stop_test{false};
std::atomic<size_t> total_searches{0};
std::atomic<size_t> total_inserts{0};
std::atomic<size_t> successful_inserts{0};
std::atomic<size_t> failed_inserts{0};
std::atomic<size_t> total_deletes{0};
std::atomic<size_t> successful_deletes{0};
std::atomic<size_t> failed_deletes{0};
std::atomic<size_t> next_global_insert_id{0};  // Global atomic counter for insert IDs to avoid conflicts across threads

// Thread-safe queue for inserted node IDs (for deletion)
std::mutex inserted_ids_mutex;
std::queue<id_t> inserted_ids_queue;  // Queue of inserted node IDs available for deletion

// Statistics per minute
struct MinuteStats {
    size_t query_count;
    double avg_recall;
    double avg_ndc;
    double avg_latency_ms;
    std::chrono::system_clock::time_point timestamp;
};

// Thread-safe queue for query results
struct QueryResult {
    size_t query_idx;  // Index of the query in train_queries
    float recall;
    size_t ndc;
    double latency_ms;
    double lock_ms;
    double dist_ms;
    double feature_ms;
};

std::mutex stats_mutex;
std::vector<QueryResult> query_results_buffer;
std::vector<MinuteStats> minute_stats;

// Edge repair statistics (reset per minute)
std::atomic<size_t> repair_edges_added{0};       // edges added by background repair (NGFix)
std::atomic<size_t> repair_edges_added_total{0};
std::atomic<size_t> repair_queries_processed{0};  // queries repaired by background thread, reset each minute
std::atomic<size_t> repair_queries_total{0};      // lifetime queries repaired by background thread
std::atomic<size_t> insert_edges_added{0};        // edges added during insert optimization
std::atomic<size_t> insert_edges_added_total{0};
std::atomic<size_t> pending_edges_removed_total{0};
std::atomic<size_t> deleted_vertices_returned{0};
std::atomic<size_t> premature_id_reuse{0};
std::atomic<size_t> stalled_measurement_intervals{0};
std::atomic<uint64_t> scoring_busy_ns{0};
std::atomic<uint64_t> repair_acquisition_busy_ns{0};

fairness::QueryStats g_fairness_query_stats;
std::string g_dataset_name = "unknown";
std::string g_config_id = "default";
int g_seed = 42;
std::string g_run_summary_file;
std::string g_correctness_file;
double g_search_qps_total = HyperParams::search_qps_total;
double g_insert_qps_total = HyperParams::insert_qps_total;
double g_delete_qps_total = HyperParams::delete_qps_total;
size_t g_foreground_threads = HyperParams::num_search_threads;
std::string g_selection_mode = "predicted";
std::string g_maintenance_mode = "full";
bool g_periodic_ngfix = false;
std::atomic<bool> g_eval_pause{false};
float* g_checkpoint_queries = nullptr;
size_t g_checkpoint_nq = 0;
size_t g_checkpoint_dim = 0;
std::string g_checkpoint_csv;
bool g_repair_served_window = false;
std::mutex g_served_mu;
std::unordered_set<size_t> g_served_ids;
bool g_batched_relace = false;
size_t g_rebuild_interval_min = 5;
size_t g_periodic_query_count = 1000000;
size_t g_periodic_efC = 1200;
size_t g_periodic_threads = 32;
size_t g_periodic_target_sec = 0;
bool g_trace_enabled = true;
bool g_scoring_enabled = true;
bool g_repair_enabled = true;
bool g_cleanup_enabled = true;
double g_score_threshold = 0.1;
std::atomic<size_t> g_selection_candidates{0};
std::atomic<size_t> g_selection_enqueued{0};
double g_ns_per_cycle = 0.3;
std::atomic<uint32_t> g_epoch_max_score_bits{0};
std::mutex g_epoch_lat_mu;
std::vector<double> g_epoch_latencies;
std::mutex g_epoch_score_mu;
std::vector<float> g_epoch_scores;
std::atomic<uint64_t> g_rule_count[4]{};
double g_rule_L0_ms = -1.0;
bool g_live_scheduler = false;
double g_score_p50 = -1.0;
double g_score_p90 = -1.0;
std::atomic<int> g_admission_allowance{100};
std::atomic<bool> g_scheduler_ready{true};

double PercentileSorted(std::vector<double> values, double q) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    size_t idx = values.size() == 1 ? 0
        : static_cast<size_t>((values.size() - 1) * q);
    return values[idx];
}

double RelativeHardness(float score) {
    double denom = g_score_p90 - g_score_p50;
    if (!(denom > 1e-8) || !std::isfinite(score)) return 0.0;
    double r = (static_cast<double>(score) - g_score_p50) / denom;
    if (r < 0.0) return 0.0;
    if (r > 1.0) return 1.0;
    return r;
}

double CalibrateNsPerCycle() {
    auto t0 = std::chrono::steady_clock::now();
    unsigned long long c0 = __rdtsc();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    unsigned long long c1 = __rdtsc();
    double ns = std::chrono::duration<double, std::nano>(
        std::chrono::steady_clock::now() - t0).count();
    if (c1 <= c0 || ns <= 0.0) return 0.3;
    return ns / static_cast<double>(c1 - c0);
}

void ObserveRepairScore(float score) {
    uint32_t bits = 0;
    static_assert(sizeof(float) == sizeof(uint32_t), "float bits");
    std::memcpy(&bits, &score, sizeof(bits));
    uint32_t cur = g_epoch_max_score_bits.load(std::memory_order_relaxed);
    while (true) {
        float cur_score = 0.0f;
        std::memcpy(&cur_score, &cur, sizeof(cur_score));
        if (cur != 0 && cur_score >= score) break;
        if (g_epoch_max_score_bits.compare_exchange_weak(
                cur, bits, std::memory_order_relaxed)) break;
    }
    std::lock_guard<std::mutex> lock(g_epoch_score_mu);
    g_epoch_scores.push_back(score);
}

void ObserveSearchLatency(double latency_ms) {
    std::lock_guard<std::mutex> lock(g_epoch_lat_mu);
    g_epoch_latencies.push_back(latency_ms);
}

// Query schedule: shuffled permutation + per-minute frontier
// Built at startup (before test threads launch), read-only afterwards.
std::vector<size_t> g_shuffled_queries;
std::chrono::steady_clock::time_point g_test_start_time;
size_t g_queries_minute1 = 60000;   // fresh queries consumed in minute 1
size_t g_new_per_minute  = 33222;   // new queries introduced each subsequent minute

// Threshold for identifying newly inserted nodes (set once at startup)
std::atomic<size_t> g_initial_index_size{0};

// Queue for background hardness prediction (off critical path)
struct HardnessQueueItem {
    std::vector<float> features;  // 13 floats
    size_t query_idx;             // index in train_queries for GT lookup
};
std::mutex hardness_queue_mutex;
std::queue<HardnessQueueItem> hardness_feature_queue;
std::vector<size_t> trace_queue_samples;  // guarded by hardness_queue_mutex
std::atomic<size_t> trace_queue_observations{0};
std::atomic<size_t> trace_queue_max{0};
std::atomic<size_t> skipped_traces{0};

// Dynamic GT buffer: recent search top-k results per query
// Repair thread combines these with static train_gt for richer NGFix input
std::shared_mutex dynamic_gt_rwlock;
std::unordered_map<size_t, std::vector<int>> dynamic_gt_map;

// Explicit opt-in paths; legacy retains historical experiment behavior.
std::string g_repair_neighbor_source = "legacy";
RepairSeedCache g_repair_seed_cache(1000);

size_t RepairSelectedQuery(HNSW_Ours<float>* index, float* query, size_t query_id,
                          int* labels, size_t label_stride, size_t k) {
    if (g_repair_neighbor_source == "legacy") {
        size_t nq=std::min(k,label_stride);
        return index->NGFixOptimized(query,labels+query_id*label_stride,nq,nq);
    }
    // Live acquisition never reads labels; only the historical branch above does.
    std::vector<int> neighbors;
    {
        fairness::BusyTimer acquisition_timer(repair_acquisition_busy_ns);
        auto result=acquireRepairCandidates(*index,query,query_id,
            search_reuse::Options{std::min<size_t>(k,100),HyperParams::ef_repair,100000,false},
            g_repair_neighbor_source=="seed"?&g_repair_seed_cache:nullptr);
        if (result.top.size()<2) return 0;
        for(auto p:result.top)neighbors.push_back(static_cast<int>(p.second));
    }
    return index->NGFixOptimized(query,neighbors.data(),neighbors.size(),neighbors.size());
}


// Calculate recall
float CalculateRecall(const std::vector<std::pair<float, id_t>>& results, int* gt, size_t k, bool debug = false) {
    std::unordered_set<id_t> gt_set;
    for(size_t i = 0; i < k; ++i) {
        gt_set.insert(gt[i]);
    }

    size_t acc = 0;
    for(const auto& p : results) {
        if(gt_set.find(p.second) != gt_set.end()) {
            acc++;
            gt_set.erase(p.second);
        }
    }
    
    float recall = (float)acc / k;
    
    // Debug output for first few queries
    static std::atomic<size_t> debug_count{0};
    if(debug && debug_count.fetch_add(1) < 5) {
        std::cout << "[DEBUG Recall] acc=" << acc << "/" << k << ", recall=" << recall << std::endl;
        if(acc == 0 && results.size() > 0) {
            std::cout << "  [DEBUG] First 5 GT IDs: ";
            for(size_t i = 0; i < std::min((size_t)5, k); ++i) {
                std::cout << gt[i] << " ";
            }
            std::cout << std::endl;
            std::cout << "  [DEBUG] First 5 Result IDs: ";
            for(size_t i = 0; i < std::min((size_t)5, results.size()); ++i) {
                std::cout << results[i].second << " ";
            }
            std::cout << std::endl;
        }
    }
    
    return recall;
}

// Shared repair heap with deduplication (protected by mutex).
// Uses a sorted multimap (score -> query_idx) + an unordered_map (query_idx -> score) for O(log N) dedup.
struct RepairHeapItem { float score; size_t query_idx; };
std::mutex repair_heap_mutex;
struct DeduplicatedRepairHeap {
    std::multimap<float, size_t> sorted_map;
    std::unordered_map<size_t, float> idx_to_score;
    size_t max_size = 1000;

    size_t size() const { return idx_to_score.size(); }

    void push(float score, size_t query_idx) {
        auto it = idx_to_score.find(query_idx);
        if (it != idx_to_score.end()) {
            if (score > it->second) {
                auto range = sorted_map.equal_range(it->second);
                for (auto r = range.first; r != range.second; ++r) {
                    if (r->second == query_idx) { sorted_map.erase(r); break; }
                }
                it->second = score;
                sorted_map.emplace(score, query_idx);
            }
            return;
        }
        if (idx_to_score.size() < max_size) {
            idx_to_score[query_idx] = score;
            sorted_map.emplace(score, query_idx);
        } else {
            auto lowest = sorted_map.begin();
            if (score > lowest->first) {
                idx_to_score.erase(lowest->second);
                sorted_map.erase(lowest);
                idx_to_score[query_idx] = score;
                sorted_map.emplace(score, query_idx);
            }
        }
    }

    std::vector<RepairHeapItem> drain_top(size_t n) {
        std::vector<RepairHeapItem> result;
        result.reserve(std::min(n, idx_to_score.size()));
        auto it = sorted_map.end();
        for (size_t i = 0; i < n && it != sorted_map.begin(); ++i) {
            --it;
            result.push_back({it->first, it->second});
        }
        for (auto& item : result) {
            idx_to_score.erase(item.query_idx);
            auto range = sorted_map.equal_range(item.score);
            for (auto r = range.first; r != range.second; ++r) {
                if (r->second == item.query_idx) { sorted_map.erase(r); break; }
            }
        }
        return result;
    }

    std::vector<RepairHeapItem> snapshot_top(size_t n) const {
        std::vector<RepairHeapItem> result;
        result.reserve(std::min(n, idx_to_score.size()));
        auto it = sorted_map.end();
        for (size_t i = 0; i < n && it != sorted_map.begin(); ++i) {
            --it;
            result.push_back({it->first, it->second});
        }
        return result;
    }
} g_repair_heap;

// Test thread: QPS=1000 search + QPS=140 insert；extract test informations(latency, recall.)
// gt_dim: number of GT elements per query row (stride for train_gt); when loaded from file may differ from k
void TestThread(HNSW_Ours<float>* index,
                float* train_queries,
                int* train_gt,
                size_t gt_dim,
                float* additional_vectors,
                size_t num_train_queries,
                size_t num_additional_vectors,
                size_t vecdim,
                size_t k,
                size_t ef_search,
                size_t worker_id) {

    // Derive an independent but repeatable stream for each worker. Using wall
    // time or std::thread::id here would make --seed insufficient to reproduce
    // the generated query/vector sequence.
    std::seed_seq worker_seed{
        static_cast<uint32_t>(g_seed),
        static_cast<uint32_t>(worker_id),
        static_cast<uint32_t>(0x52454c41u)};
    std::mt19937 rng(worker_seed);
    std::uniform_int_distribution<size_t> vector_dist(0, num_additional_vectors >0 ? num_additional_vectors - 1 : 0);

    // Schedule-based query selection:
    //   Minute 1  (t < 60s)  : pick uniformly from shuffled[0 .. g_queries_minute1)
    //   Minute m  (m >= 2)   : g_new_per_minute new queries + fill to 60k from history
    auto getNextQueryIdx = [&]() -> size_t {
        const size_t N = g_shuffled_queries.size();
        if (N == 0) return 0;

        double elapsed_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - g_test_start_time).count();
        size_t minute_idx = static_cast<size_t>(elapsed_s / 60.0);  // 0-based

        if (minute_idx == 0 || g_queries_minute1 >= N) {
            // Minute 1: fresh queries only
            size_t hi = std::min(g_queries_minute1, N);
            std::uniform_int_distribution<size_t> d(0, hi - 1);
            return g_shuffled_queries[d(rng)];
        }

        // Frontier for the PREVIOUS minute (all queries seen so far)
        size_t frontier_prev = std::min(N,
            g_queries_minute1 + (minute_idx - 1) * g_new_per_minute);
        // Frontier for the CURRENT minute (newly introduced this minute)
        size_t frontier_curr = std::min(N,
            g_queries_minute1 + minute_idx * g_new_per_minute);

        size_t n_new = frontier_curr - frontier_prev;  // may be 0 if pool exhausted

        // Decide new vs historical with exact ratio: n_new / 60000
        std::uniform_int_distribution<size_t> coin(0, 59999);
        if (n_new > 0 && coin(rng) < n_new) {
            // New: pick from [frontier_prev, frontier_curr)
            std::uniform_int_distribution<size_t> d(frontier_prev, frontier_curr - 1);
            return g_shuffled_queries[d(rng)];
        } else {
            // Historical: pick from [0, frontier_prev) — fall back to curr if empty
            size_t hi = (frontier_prev > 0) ? frontier_prev : frontier_curr;
            std::uniform_int_distribution<size_t> d(0, hi - 1);
            return g_shuffled_queries[d(rng)];
        }
    };
    
    // Rate control: 125 QPS per thread (8 threads = 1000 QPS total) + 126 QPS insert total + 14 QPS delete total (9:1 ratio)
    // Insert and delete are distributed across 8 threads
    const double search_interval_ms = 1000.0 / (g_search_qps_total / g_foreground_threads);
    const double insert_interval_ms = 1000.0 / (g_insert_qps_total / g_foreground_threads);
    const double delete_interval_ms = 1000.0 / (g_delete_qps_total / g_foreground_threads);
    
    auto last_search_time = std::chrono::steady_clock::now();
    auto last_insert_time = std::chrono::steady_clock::now();
    auto last_delete_time = std::chrono::steady_clock::now();
    
    // Insert IDs are now managed by global atomic counter (next_global_insert_id)
    // Each thread will get unique IDs atomically when inserting
    size_t insert_count_since_last_delete = 0;  // Track insert count for 9:1 ratio
    
    while(!stop_test.load()) {
        if (g_eval_pause.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        auto now = std::chrono::steady_clock::now();
        
        // FIXED: Use target time point instead of elapsed time to ensure accurate QPS
        // This ensures we achieve target QPS even if operation latency > interval
        auto search_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            now - last_search_time).count() / 1000.0;
        
        if(search_elapsed >= search_interval_ms) {
            // Skip search if no training queries (avoids out-of-bounds access)
            if (num_train_queries == 0) {
                last_search_time = std::chrono::steady_clock::now();
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                continue;
            }
            // Perform search
            size_t q_idx = getNextQueryIdx();
            if (g_repair_served_window) {
                std::lock_guard<std::mutex> served_lock(g_served_mu);
                g_served_ids.insert(q_idx);
            }
            float* query_data = train_queries + q_idx * vecdim;
            int* gt = train_gt + q_idx * gt_dim;
            
            try {
                auto t0 = std::chrono::high_resolution_clock::now();
                size_t ndc = 0;
                std::vector<std::pair<float, id_t>> results;
                double lock_ms = 0.0;
                double dist_ms = 0.0;
                double feature_ms = 0.0;
                double search_wall_ms = 0.0;
                if (g_trace_enabled) {
                    index->BeginForegroundSearchProfile();
                    auto [res, ndc_out, lw_metrics] = index->searchKnnWithLightweightMetrics(
                        query_data, k, ef_search, ndc, 0.2f);
                    auto profile = index->EndForegroundSearchProfile();
                    lock_ms = static_cast<double>(profile.lock_ns) / 1e6;
                    dist_ms = static_cast<double>(profile.dist_cycles) * g_ns_per_cycle / 1e6;
                    results = res;
                    ndc = ndc_out;
                    auto t1 = std::chrono::high_resolution_clock::now();
                    search_wall_ms = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
                    std::vector<float> features = extractHardnessFeatures<float>(lw_metrics, ndc, ef_search, results, k);
                    if (g_trace_enabled) {
                        std::lock_guard<std::mutex> lock(hardness_queue_mutex);
                        if (hardness_feature_queue.size() < HyperParams::hardness_queue_max) {
                            HardnessQueueItem item;
                            item.features = std::move(features);
                            item.query_idx = q_idx;
                            hardness_feature_queue.push(std::move(item));
                        } else {
                            skipped_traces.fetch_add(1, std::memory_order_relaxed);
                        }
                        size_t queue_size = hardness_feature_queue.size();
                        size_t observed = trace_queue_max.load(std::memory_order_relaxed);
                        while(queue_size > observed && !trace_queue_max.compare_exchange_weak(
                            observed, queue_size, std::memory_order_relaxed)) {}
                        if(trace_queue_observations.fetch_add(1, std::memory_order_relaxed) % 100 == 0)
                            trace_queue_samples.push_back(queue_size);
                    }
                    auto t2 = std::chrono::high_resolution_clock::now();
                    feature_ms = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count() / 1000.0;
                    static std::atomic<size_t> latency_sample_count{0};
                    static std::atomic<double> sum_search_ms{0}, sum_feature_queue_ms{0};
                    double search_ms = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
                    double feature_queue_ms = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count() / 1000.0;
                    sum_search_ms.store(sum_search_ms.load() + search_ms);
                    sum_feature_queue_ms.store(sum_feature_queue_ms.load() + feature_queue_ms);
                    size_t c = latency_sample_count.fetch_add(1) + 1;
                    if (c % 5000 == 0) {
                        std::cout << "[Latency breakdown] last " << c << " searches: avg search="
                                  << (sum_search_ms.load() / c) << " ms, avg feature+queue="
                                  << (sum_feature_queue_ms.load() / c) << " ms" << std::endl;
                    }
                } else {
                    results = index->searchKnn(query_data, k, ef_search, ndc);
                }
                // Optional live acquisition keeps bounded same-query seed IDs.
                if(g_repair_enabled && g_repair_neighbor_source == "seed")
                    g_repair_seed_cache.put(q_idx, results);
                auto search_end = std::chrono::high_resolution_clock::now();

                for(const auto& result : results) {
                    // Deletion can legitimately occur immediately after the
                    // search's return linearization point.  Live/deleted
                    // validation is therefore performed inside searchKnn while
                    // holding its shared deletion lock; only an invalid ID is
                    // an invariant violation at this layer.
                    if(result.second >= index->max_elements)
                        deleted_vertices_returned.fetch_add(1, std::memory_order_relaxed);
                }

                double latency_ms = std::chrono::duration_cast<std::chrono::microseconds>(
                    search_end - t0).count() / 1000.0;
                if (search_wall_ms <= 0.0) search_wall_ms = latency_ms;

                size_t recall_k = std::min(k, gt_dim);
                static std::atomic<size_t> recall_debug_count{0};
                bool recall_debug = (recall_debug_count.fetch_add(1) < 5);
                float recall = CalculateRecall(results, gt, recall_k, recall_debug);

                {
                    std::lock_guard<std::mutex> lock(stats_mutex);
                    query_results_buffer.push_back({q_idx, recall, ndc, latency_ms, lock_ms, dist_ms, feature_ms});
                }
                g_fairness_query_stats.add(latency_ms, recall);
                ObserveSearchLatency(latency_ms);

                if (g_selection_mode == "oracle" || g_selection_mode == "random") {
                    float selection_score = 0.0f;
                    if (g_selection_mode == "oracle") {
                        selection_score = 1.0f - recall;
                    } else {
                        selection_score = std::generate_canonical<float, 24>(rng);
                    }
                    g_selection_candidates.fetch_add(1);
                    if (selection_score > g_score_threshold) {
                        std::lock_guard<std::mutex> lock(repair_heap_mutex);
                        g_repair_heap.max_size = HyperParams::hardness_heap_size;
                        g_repair_heap.push(selection_score, q_idx);
                        g_selection_enqueued.fetch_add(1);
                    }
                }

                // Preserve the historical path for reproducing older experiments.
                if(g_repair_enabled && g_repair_neighbor_source == "legacy" && results.size() >= k) {
                    std::vector<int> search_ids;
                    search_ids.reserve(k);
                    for(size_t ri = 0; ri < k && ri < results.size(); ++ri) {
                        search_ids.push_back((int)results[ri].second);
                    }
                    std::unique_lock<std::shared_mutex> wlock(dynamic_gt_rwlock);
                    dynamic_gt_map[q_idx] = std::move(search_ids);
                }

                total_searches.fetch_add(1);
                // FIXED: Update to target time point to maintain accurate QPS
                // If latency > interval, we schedule next operation immediately
                // This ensures we achieve target QPS even under high latency
                last_search_time += std::chrono::microseconds((int64_t)(search_interval_ms * 1000));
                if(last_search_time > now) {
                    // If we're ahead of schedule, reset to now to avoid accumulating delay
                last_search_time = now;
                }
            } catch(...) {
                // Ignore errors, but still update time to maintain QPS
                last_search_time += std::chrono::microseconds((int64_t)(search_interval_ms * 1000));
                if(last_search_time > now) {
                    last_search_time = now;
                }
            }
        }
        
        // Check if we should do an insert (126 QPS total, distributed across 8 threads)
        // Each thread handles insert_interval_ms interval
        auto insert_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            now - last_insert_time).count() / 1000.0;
        
        if(insert_elapsed >= insert_interval_ms) {
            // Perform insert - use additional vectors (should never be nullptr due to validation)
            if(additional_vectors == nullptr || num_additional_vectors == 0) {
                if (additional_vectors == nullptr)
                    std::cerr << "[INSERT ERROR] Additional vectors not available! This should not happen." << std::endl;
                last_insert_time = std::chrono::steady_clock::now();
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                continue;
            }
            
            // Get next insert ID atomically (thread-safe across multiple threads)
            id_t new_id = next_global_insert_id.fetch_add(1);
            
            // Check if we've reached max_elements
            if(new_id >= index->max_elements) {
                // Skip if we've reached max
                last_insert_time = std::chrono::steady_clock::now();
                continue;
            }
            
            // Use additional vectors - IMPORTANT: These should be different from base data
            size_t vec_idx = vector_dist(rng);
            float* vec_data = additional_vectors + vec_idx * vecdim;
            
            try {
                size_t n_before = index->GetLiveCount();
                size_t efC = 2000;  // Increased from 200 to 2000 for better neighbor selection
                
                // Perform the insert (this adds M base neighbors)
                // InsertPoint now returns the search results from HNSWBottomLayerInsertion
                // This avoids redundant search - we reuse the results from insertion
                auto search_results = index->InsertPoint(new_id, efC, vec_data);
                
                // Verify insert actually happened
                size_t n_after = index->GetLiveCount();
                
                // InsertPoint succeeded (no exception thrown), so insert definitely happened
                // The atomic fetch_add guarantees n was incremented by 1, even if concurrent deletes
                // reduced the total n value. We trust the atomic operation.
                bool insert_succeeded = true;  // Trust InsertPoint's atomic operation
                
                if(insert_succeeded) {
                    // Insert succeeded
                    // Insert succeeded - n increased
                    // Add to queue for potential deletion (thread-safe)
                    {
                        std::lock_guard<std::mutex> lock(inserted_ids_mutex);
                        inserted_ids_queue.push(new_id);
                    }
                    successful_inserts.fetch_add(1);
                    insert_count_since_last_delete++;
                    
                    // OPTIMIZATION: After insert, run NGFixOptimized using the top-k neighbors
                    // returned by InsertPoint search (reuses the search, no extra scan).
                    if (g_repair_enabled) try {
                        size_t min_results_needed = std::max((size_t)HyperParams::k, (size_t)20);
                        if(search_results.size() >= min_results_needed) {
                            size_t actual_k = std::min(search_results.size(), (size_t)HyperParams::k);
                            int* gt_array = new int[actual_k];
                            for(size_t i = 0; i < actual_k; ++i) {
                                gt_array[i] = search_results[i].second;
                            }
                            size_t edges = index->NGFixOptimized(vec_data, gt_array, actual_k, actual_k);
                            insert_edges_added.fetch_add(edges);
                            insert_edges_added_total.fetch_add(edges);
                            delete[] gt_array;
                        }
                    } catch(const std::exception& e) {
                        static std::atomic<size_t> opt_error_count{0};
                        if(opt_error_count.fetch_add(1) < 5) {
                            std::cerr << "[INSERT OPTIMIZE ERROR] id=" << new_id << ": " << e.what() << std::endl;
                        }
                    } catch(...) {}
                    
                    // Log first few successful inserts for verification
                    static std::atomic<size_t> log_count{0};
                    if(log_count.fetch_add(1) < 10) {
                        std::cout << "[INSERT VERIFY] Success: id=" << new_id 
                                  << ", n: " << n_before << " -> " << n_after
                                  << ", vec_idx=" << vec_idx 
                                  << " (from additional_vectors)" << std::endl;
                    }
                } else {
                    // Insert failed - node not in valid range or other error
                    failed_inserts.fetch_add(1);
                    // Only log if it's a significant decrease (likely real failure, not just concurrent deletes)
                    if(n_after < n_before - 5) {
                        std::cerr << "[INSERT ERROR] Insert likely failed: id=" << new_id
                                  << ", n_before=" << n_before << ", n_after=" << n_after 
                                  << " (decreased by " << (n_before - n_after) << ")" << std::endl;
                    }
                }
                
                // next_insert_id is now managed by atomic counter, no need to increment here
                total_inserts.fetch_add(1);
                // FIXED: Update to target time point to maintain accurate QPS
                last_insert_time += std::chrono::microseconds((int64_t)(insert_interval_ms * 1000));
                if(last_insert_time > now) {
                last_insert_time = now;
                }
            } catch(const std::exception& e) {
                failed_inserts.fetch_add(1);
                total_inserts.fetch_add(1);
                std::cerr << "[INSERT EXCEPTION] id=" << new_id << ": " << e.what() << std::endl;
            } catch(...) {
                failed_inserts.fetch_add(1);
                total_inserts.fetch_add(1);
                std::cerr << "[INSERT EXCEPTION] id=" << new_id << ": unknown error" << std::endl;
            }
        }
        
        // Check if we should do a delete (14 QPS total, maintaining 9:1 ratio with insert)
        // FIXED: Target is 9:1 ratio (126 insert / 14 delete = 9:1)
        // Each thread should delete when accumulated 9 inserts (per thread) OR time interval elapsed
        // With 8 threads, each thread handles 15.75 insert QPS, so each thread should handle 15.75/9 = 1.75 delete QPS
        auto delete_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            now - last_delete_time).count() / 1000.0;
        
        // Delete condition: we have 9+ inserts accumulated (9:1 ratio) OR time interval elapsed (to prevent starvation)
        // FIXED: Changed from 10 to 9 to match 9:1 ratio
        // A zero delete rate is a valid experiment configuration (for example,
        // the 95:5 search/insert overhead ablation).  Do not let the historical
        // 9:1 fallback silently re-enable deletes in that case.
        bool should_delete = g_delete_qps_total > 0.0 &&
                            ((insert_count_since_last_delete >= 9) ||
                             (delete_elapsed >= delete_interval_ms && insert_count_since_last_delete > 0));
        
        if(should_delete) {
            // Try to get an inserted node ID to delete
            id_t node_to_delete = 0;
            bool has_node_to_delete = false;
            
            {
                std::lock_guard<std::mutex> lock(inserted_ids_mutex);
                if(!inserted_ids_queue.empty()) {
                    node_to_delete = inserted_ids_queue.front();
                    inserted_ids_queue.pop();
                    has_node_to_delete = true;
                }
            }
            
            if(has_node_to_delete) {
                try {
                    size_t n_before_delete = index->GetLiveCount();
                    
                    // Check if node is still valid (not already deleted)
                    if(node_to_delete < index->max_elements && node_to_delete < index->n.load() && 
                       !index->is_deleted(node_to_delete)) {
                        
                        // Store insert count before resetting
                        size_t insert_count_before_delete = insert_count_since_last_delete;
                        
                        // Perform delete
                        index->DeletePoint(node_to_delete);
                        
                        size_t n_after_delete = index->GetLiveCount();
                        successful_deletes.fetch_add(1);
                        insert_count_since_last_delete = 0;  // Reset counter after successful delete
                        
                        // Log first few successful deletes for verification
                        // Note: n doesn't decrease immediately - lazy delete will process it after 1s
                        static std::atomic<size_t> delete_log_count{0};
                        if(delete_log_count.fetch_add(1) < 10) {
                            std::cout << "[DELETE MARK] Marked for lazy delete: id=" << node_to_delete 
                                      << ", n: " << n_before_delete << " (will be truly deleted after 1s if not accessed)" 
                                      << " (insert_count was " << insert_count_before_delete << ")" << std::endl;
                        }
                    } else {
                        // Node already deleted or invalid, skip but don't count as failed
                        static std::atomic<size_t> skip_log_count{0};
                        if(skip_log_count.fetch_add(1) < 5) {
                            std::cout << "[DELETE SKIP] Node " << node_to_delete 
                                      << " already deleted or invalid (n=" << index->n.load() 
                                      << ", max=" << index->max_elements << ")" << std::endl;
                        }
                        // Don't increment failed_deletes for this case, just try next time
                        // But reset counter if we had enough inserts
                        if(insert_count_since_last_delete >= 9) {
                            insert_count_since_last_delete = 0;
                        }
                    }
                    
                    total_deletes.fetch_add(1);
                    // FIXED: Update to target time point to maintain accurate QPS
                    last_delete_time += std::chrono::microseconds((int64_t)(delete_interval_ms * 1000));
                    if(last_delete_time > now) {
                    last_delete_time = now;
                    }
                } catch(const std::exception& e) {
                    failed_deletes.fetch_add(1);
                    total_deletes.fetch_add(1);
                    static std::atomic<size_t> delete_error_count{0};
                    if(delete_error_count.fetch_add(1) < 5) {
                        std::cerr << "[DELETE EXCEPTION] id=" << node_to_delete << ": " << e.what() << std::endl;
                    }
                    last_delete_time = now;
                    // Reset counter on error if we had enough inserts
                    if(insert_count_since_last_delete >= 9) {
                        insert_count_since_last_delete = 0;
                    }
                } catch(...) {
                    failed_deletes.fetch_add(1);
                    total_deletes.fetch_add(1);
                    static std::atomic<size_t> delete_error_count{0};
                    if(delete_error_count.fetch_add(1) < 5) {
                        std::cerr << "[DELETE EXCEPTION] id=" << node_to_delete << ": unknown error" << std::endl;
                    }
                    last_delete_time = now;
                    // Reset counter on error if we had enough inserts
                    if(insert_count_since_last_delete >= 9) {
                        insert_count_since_last_delete = 0;
                    }
                }
            } else {
                // No nodes available for deletion yet, wait for more inserts
                // Only update time if we've waited long enough to prevent busy waiting
                if(delete_elapsed >= delete_interval_ms * 2) {
                    last_delete_time = now;  // Prevent too frequent checks
                    // If we have enough inserts but no nodes to delete, log it
                    if(insert_count_since_last_delete >= 9) {
                        static std::atomic<size_t> no_node_warning_count{0};
                        if(no_node_warning_count.fetch_add(1) < 5) {
                            std::cout << "[DELETE WARNING] Have " << insert_count_since_last_delete 
                                      << " inserts but no nodes in queue for deletion" << std::endl;
                        }
                        // Reset counter to prevent accumulation
                        insert_count_since_last_delete = 0;
                    }
                }
            }
        }
        
        // Small sleep to avoid busy waiting
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// Cooldown removed — allow queries to be re-repaired freely

// Trace-only ablation consumer. It models the handoff to the next pipeline
// stage without running the predictor, preventing an artificial unbounded
// queue from dominating the memory measurement.
void TraceDrainThread() {
    while(!stop_test.load()) {
        {
            std::lock_guard<std::mutex> lock(hardness_queue_mutex);
            size_t to_drop = std::min(hardness_feature_queue.size(), HyperParams::batch_predict_size);
            for(size_t i = 0; i < to_drop; ++i) hardness_feature_queue.pop();
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

// Scoring thread: drain hardness_feature_queue → predict → push to g_repair_heap.
// Runs independently from repair so scoring never stalls while repair is working.
void HardnessScoringThread(HNSW_Ours<float>* index,
                           size_t vecdim,
                           int thread_id,
                           int cpu_core) {
    const size_t n_features = 13;
    const size_t batch_size = HyperParams::batch_predict_size; // 64
    const size_t heap_size  = HyperParams::hardness_heap_size; // 1000

    // Pin to dedicated CPU core
    if (cpu_core >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu_core, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    std::cout << "[HardnessScoringThread-" << thread_id << "] Started (batch=" << batch_size
              << ", heap=" << heap_size << ", core=" << cpu_core << ")" << std::endl;

    std::vector<float> flat_features;
    std::vector<float> pred_scores;
    std::vector<size_t> query_idx_batch;
    size_t scoring_log_count = 0;

    while (!stop_test.load()) {
        flat_features.clear();
        pred_scores.clear();
        query_idx_batch.clear();
        {
            std::lock_guard<std::mutex> lock(hardness_queue_mutex);
            size_t to_take = std::min(hardness_feature_queue.size(), batch_size);
            for (size_t i = 0; i < to_take && !hardness_feature_queue.empty(); ++i) {
                HardnessQueueItem item = std::move(hardness_feature_queue.front());
                hardness_feature_queue.pop();
                if (item.features.size() != n_features) continue;
                for (float f : item.features) flat_features.push_back(f);
                query_idx_batch.push_back(item.query_idx);
            }
        }
        if (!query_idx_batch.empty() && index->hasHardnessPredictor()) {
            fairness::BusyTimer scoring_timer(scoring_busy_ns);
            pred_scores.resize(query_idx_batch.size());
            auto t_pred_start = std::chrono::high_resolution_clock::now();
            index->predictHardnessBatch(flat_features.data(), n_features, query_idx_batch.size(), pred_scores.data());
            auto t_pred_end = std::chrono::high_resolution_clock::now();
            double pred_ms = std::chrono::duration_cast<std::chrono::microseconds>(t_pred_end - t_pred_start).count() / 1000.0;
            size_t pushed = 0;
            {
                std::lock_guard<std::mutex> lock(repair_heap_mutex);
                g_repair_heap.max_size = heap_size;
                for (size_t i = 0; i < query_idx_batch.size(); ++i) {
                    float score = 1.0f - pred_scores[i];  // 原始model输出是 pred_score[i] = recall，这里转换为hardness [1-hardness]
                    ObserveRepairScore(score);
                    g_selection_candidates.fetch_add(1);
                    if (score > g_score_threshold) {
                        g_repair_heap.push(score, query_idx_batch[i]);
                        pushed++;
                        g_selection_enqueued.fetch_add(1);
                    }
                }
            }
            scoring_log_count++;
            if (scoring_log_count % 100 == 0) {
                std::cout << "[ScoringDiag-" << thread_id << "] cycle=" << scoring_log_count
                          << " drained=" << query_idx_batch.size()
                          << " pred_ms=" << pred_ms
                          << " pushed=" << pushed
                          << " heap=" << g_repair_heap.size() << std::endl;
            }
        }

        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::cout << "[HardnessScoringThread-" << thread_id << "] Stopped" << std::endl;
}

// Repair thread: periodically drain g_repair_heap and enforce the configured
// worker/admission/time budget while applying NGFix.
void HardnessRepairThread(HNSW_Ours<float>* index,
                          float* train_queries,
                          int* train_gt,
                          size_t gt_dim,
                          size_t num_train_queries,
                          size_t vecdim,
                          size_t k) {
    const size_t repair_topk  = HyperParams::repair_topk;      // 800
    const int    interval_sec = HyperParams::repair_interval_sec; // 1
    const size_t configured_workers = HyperParams::repair_num_threads;
    const size_t scheduler_budget_ms = HyperParams::scheduler_budget_ms;

    std::cout << "[HardnessRepairThread] Started (repair top-" << repair_topk
              << ", static GT, " << configured_workers << " parallel workers"
              << ", scheduler budget=" << scheduler_budget_ms << " ms/cycle)" << std::endl;

    size_t total_repaired = 0;
    static size_t repair_log_count = 0;

    // Diagnostic: track unique queries and new node counts
    std::unordered_set<size_t> all_repaired_queries;  // all-time unique query set
    std::unordered_set<size_t> minute_repaired_queries; // per-minute unique queries
    size_t minute_new_queries = 0;  // queries not seen in any previous minute
    size_t minute_total_new_nodes = 0;  // total new nodes found across all queries this minute
    size_t minute_total_merged_size = 0; // total merged GT size
    auto diag_minute_start = std::chrono::steady_clock::now();


    while (!stop_test.load()) {
        auto cycle_start = std::chrono::steady_clock::now();

        // Drain heap under lock (already deduplicated)
        size_t admit = repair_topk;
        if (g_live_scheduler) {
            if (!g_scheduler_ready.load()) admit = 0;
            else admit = static_cast<size_t>(std::max(0, g_admission_allowance.load()));
        }
        std::vector<RepairHeapItem> to_repair;
        if (admit > 0) {
            std::lock_guard<std::mutex> lock(repair_heap_mutex);
            to_repair = g_repair_heap.drain_top(admit);
        }

        if (!to_repair.empty() && !stop_test.load()) {
            const size_t num_workers = std::min(to_repair.size(), configured_workers);
            const size_t queries_per_worker = (to_repair.size() + num_workers - 1) / num_workers;
            std::vector<std::thread> workers;
            std::atomic<size_t> atomic_repaired{0};
            std::atomic<size_t> batch_new_nodes_total{0};
            std::atomic<size_t> batch_merged_size_total{0};
            const auto budget_deadline = std::chrono::steady_clock::now()
                + std::chrono::milliseconds(scheduler_budget_ms);

            for (size_t t = 0; t < num_workers; ++t) {
                workers.emplace_back([&, t]() {
                    // Pin each worker to its own CPU core
                    if (HyperParams::repair_cpu_core >= 0) {
                        cpu_set_t cpuset;
                        CPU_ZERO(&cpuset);
                        CPU_SET(HyperParams::repair_cpu_core + 2 + static_cast<int>(t), &cpuset);
                        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
                    }

                    size_t start_idx = t * queries_per_worker;
                    size_t end_idx = std::min(start_idx + queries_per_worker, to_repair.size());
                    for (size_t i = start_idx; i < end_idx; ++i) {
                        if (stop_test.load()) break;
                        if (scheduler_budget_ms > 0 &&
                            std::chrono::steady_clock::now() >= budget_deadline) break;
                        size_t q_idx = to_repair[i].query_idx;
                        if (q_idx >= num_train_queries) continue;
                        float* query_data = train_queries + q_idx * vecdim;
                        try {
                            size_t edges = RepairSelectedQuery(index, query_data, q_idx, train_gt, gt_dim, k);
                            atomic_repaired.fetch_add(1);
                            repair_edges_added.fetch_add(edges);
                            repair_edges_added_total.fetch_add(edges);
                        } catch (...) {}
                    }
                });
            }
            for (auto& w : workers) w.join();
            size_t batch_repaired = atomic_repaired.load();
            total_repaired += batch_repaired;
            repair_queries_processed.fetch_add(batch_repaired);
            repair_queries_total.fetch_add(batch_repaired);

            // Diagnostic: track unique queries
            for (auto& item : to_repair) {
                size_t qid = item.query_idx;
                minute_repaired_queries.insert(qid);
                if (all_repaired_queries.find(qid) == all_repaired_queries.end()) {
                    minute_new_queries++;
                    all_repaired_queries.insert(qid);
                }
            }
            minute_total_new_nodes += batch_new_nodes_total.load();
            minute_total_merged_size += batch_merged_size_total.load();

        }

        // Log repair stats every 10 intervals
        repair_log_count++;
        if (repair_log_count % 10 == 0 && total_repaired > 0) {
            std::cout << "[HardnessRepairThread] total_repaired=" << total_repaired
                      << ", this_batch=" << to_repair.size() << std::endl;
        }

        // Diagnostic: per-minute unique query stats
        auto diag_now = std::chrono::steady_clock::now();
        auto diag_elapsed = std::chrono::duration_cast<std::chrono::seconds>(diag_now - diag_minute_start).count();
        if (diag_elapsed >= 60) {
            size_t minute_unique = minute_repaired_queries.size();
            size_t avg_new_nodes = minute_unique > 0 ? minute_total_new_nodes / minute_unique : 0;
            size_t avg_merged = minute_unique > 0 ? minute_total_merged_size / minute_unique : 0;
            std::cout << "[RepairDiag] minute_unique_queries=" << minute_unique
                      << ", new_queries_never_seen=" << minute_new_queries
                      << ", all_time_unique=" << all_repaired_queries.size()
                      << ", avg_new_nodes_per_q=" << avg_new_nodes
                      << ", avg_merged_gt_size=" << avg_merged
                      << ", cooldown_size=0(disabled)"
                      << std::endl;
            minute_repaired_queries.clear();
            minute_new_queries = 0;
            minute_total_new_nodes = 0;
            minute_total_merged_size = 0;
            diag_minute_start = diag_now;
        }


        auto cycle_end = std::chrono::steady_clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(cycle_end - cycle_start).count();
        auto sleep_ms = std::max(0, interval_sec * 1000 - static_cast<int>(elapsed_ms));
        if (sleep_ms > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    std::cout << "[HardnessRepairThread] Stopped (total_repaired=" << total_repaired << ")" << std::endl;
}

// NGFix-C periodic execution with ReLACE score selection.
// Each round repairs g_periodic_query_count queries: the hardest scored queries
// first, then a seed-stable shuffle fill so the repair volume matches NGFix-C.
static float DotProduct(const float* a, const float* b, size_t d) {
    float s = 0.f;
    for (size_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

// Exact top-10 on the live corpus, then one search pass over the fixed 10k probes.
// Foreground inserts and searches stay paused so the corpus does not move mid-scan.
static void EvaluateFreshCheckpoint(HNSW_Ours<float>* index, size_t round_id, size_t k, size_t ef_search) {
    if (g_checkpoint_nq == 0 || g_checkpoint_queries == nullptr) return;
    if (g_checkpoint_dim != index->dim) {
        std::cerr << "[FreshGT] dim mismatch, skip round " << round_id << std::endl;
        return;
    }
    struct PauseGuard {
        PauseGuard() { g_eval_pause.store(true); }
        ~PauseGuard() { g_eval_pause.store(false); }
    } pause;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    std::cout << "[FreshGT] round " << round_id << " start" << std::endl;

    const size_t upper = index->n.load();
    const size_t dim = index->dim;
    const size_t topk = 10;
    const size_t eval_k = std::min(k, topk);
    std::vector<size_t> live;
    live.reserve(upper);
    for (size_t id = 0; id < upper; ++id) {
        if (!index->is_deleted(id)) live.push_back(id);
    }
    const size_t nlive = live.size();
    auto t_gt = std::chrono::steady_clock::now();
    std::vector<float> packed(nlive * dim);
    for (size_t i = 0; i < nlive; ++i)
        memcpy(packed.data() + i * dim, index->getData(static_cast<id_t>(live[i])), dim * sizeof(float));

    const size_t nq = g_checkpoint_nq;
    std::vector<int> gt(nq * topk, -1);
    const size_t tile = 32;
    const unsigned nthreads = 16;
    auto* space = index->query_space;
    for (size_t q0 = 0; q0 < nq; q0 += tile) {
        const size_t qb = std::min(tile, nq - q0);
        struct Heap {
            float dist[10];
            size_t id[10];
            int n = 0;
            void consider(float d, size_t id_) {
                if (n < 10) { dist[n] = d; id[n] = id_; ++n; return; }
                int worst = 0;
                for (int t = 1; t < 10; ++t) if (dist[t] > dist[worst]) worst = t;
                if (d < dist[worst]) { dist[worst] = d; id[worst] = id_; }
            }
        };
        std::vector<std::vector<Heap>> local(nthreads, std::vector<Heap>(qb));
        std::atomic<size_t> next_i{0};
        const size_t chunk = 8192;
        std::vector<std::thread> pool;
        pool.reserve(nthreads);
        for (unsigned t = 0; t < nthreads; ++t) {
            pool.emplace_back([&, t]() {
                while (true) {
                    size_t begin = next_i.fetch_add(chunk);
                    if (begin >= nlive) break;
                    size_t end = std::min(nlive, begin + chunk);
                    for (size_t i = begin; i < end; ++i) {
                        const float* v = packed.data() + i * dim;
                        for (size_t j = 0; j < qb; ++j) {
                            float d = space->dist_func(v, g_checkpoint_queries + (q0 + j) * dim);
                            local[t][j].consider(d, live[i]);
                        }
                    }
                }
            });
        }
        for (auto& w : pool) w.join();
        for (size_t j = 0; j < qb; ++j) {
            std::vector<std::pair<float, size_t>> row;
            for (unsigned t = 0; t < nthreads; ++t) {
                for (int s = 0; s < local[t][j].n; ++s)
                    row.emplace_back(local[t][j].dist[s], local[t][j].id[s]);
            }
            std::sort(row.begin(), row.end(), [](auto& a, auto& b) { return a.first < b.first; });
            size_t keep = std::min(row.size(), topk);
            for (size_t t = 0; t < keep; ++t)
                gt[(q0 + j) * topk + t] = static_cast<int>(row[t].second);
        }
    }
    double gt_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gt).count();

    auto t_search = std::chrono::steady_clock::now();
    std::vector<double> lats(nq, 0.0);
    std::vector<double> recalls(nq, 0.0);
    std::atomic<size_t> next_q{0};
    const unsigned search_threads = 8;
    std::vector<std::thread> searchers;
    searchers.reserve(search_threads);
    for (unsigned t = 0; t < search_threads; ++t) {
        searchers.emplace_back([&]() {
            while (true) {
                size_t q = next_q.fetch_add(1);
                if (q >= nq) break;
                auto t0 = std::chrono::steady_clock::now();
                size_t ndc = 0;
                auto results = index->searchKnn(g_checkpoint_queries + q * dim, eval_k, ef_search, ndc);
                lats[q] = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                std::unordered_set<int> truth;
                for (size_t s = 0; s < eval_k; ++s) truth.insert(gt[q * topk + s]);
                size_t hit = 0;
                for (const auto& p : results) {
                    if (truth.erase(static_cast<int>(p.second))) hit++;
                }
                recalls[q] = static_cast<double>(hit) / static_cast<double>(eval_k);
            }
        });
    }
    for (auto& w : searchers) w.join();
    double recall_sum = 0.0;
    for (double r : recalls) recall_sum += r;
    double search_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_search).count();
    std::sort(lats.begin(), lats.end());
    auto pct = [&](double q) {
        if (lats.empty()) return 0.0;
        size_t idx = (size_t)((lats.size() - 1) * q);
        return lats[idx];
    };
    double mean = 0.0;
    for (double x : lats) mean += x;
    if (!lats.empty()) mean /= static_cast<double>(lats.size());
    double recall = nq ? recall_sum / static_cast<double>(nq) : 0.0;
    double p95 = pct(0.95);
    double p99 = pct(0.99);
    std::cout << "[FreshGT] round " << round_id
              << " n_live=" << nlive
              << " recall@10=" << recall
              << " mean_ms=" << mean
              << " p95_ms=" << p95
              << " p99_ms=" << p99
              << " gt_sec=" << gt_sec
              << " search_sec=" << search_sec << std::endl;
    if (!g_checkpoint_csv.empty()) {
        bool fresh = !std::ifstream(g_checkpoint_csv).good();
        std::ofstream out(g_checkpoint_csv, std::ios::app);
        if (fresh)
            out << "round,n_live,n_queries,recall_at_10,mean_latency_ms,p95_latency_ms,p99_latency_ms,gt_sec,search_sec\n";
        out << round_id << "," << nlive << "," << nq << "," << recall << ","
            << mean << "," << p95 << "," << p99 << "," << gt_sec << "," << search_sec << "\n";
    }
}

void PeriodicNgfixThread(HNSW_Ours<float>* index,
                         float* train_queries,
                         int* train_gt,
                         size_t gt_dim,
                         size_t num_train_queries,
                         size_t vecdim,
                         size_t k,
                         const std::string& rebuild_csv) {
    const size_t cap = std::min(g_periodic_query_count, num_train_queries);
    const size_t threads = std::max<size_t>(1, g_periodic_threads);
    {
        std::ofstream out(rebuild_csv);
        out << "round,window_used,score_selected,shuffle_fill,repaired,passes,delete_sec,remove_sec,repair_sec,total_sec\n";
    }
    std::cout << "[PeriodicNgfix] interval=" << g_rebuild_interval_min
              << " min, source=" << (g_repair_served_window ? "served_window" : "topk")
              << ", cap=" << cap << ", threads=" << threads
              << ", efC=" << g_periodic_efC
              << ", target_sec=" << g_periodic_target_sec << std::endl;
    auto start = std::chrono::steady_clock::now();
    size_t round = 0;
    std::unordered_set<size_t> previous_ids;
    while (!stop_test.load()) {
        round++;
        auto target = start + std::chrono::minutes(g_rebuild_interval_min * round);
        while (!stop_test.load() && std::chrono::steady_clock::now() < target) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        if (stop_test.load()) break;

        std::vector<size_t> query_ids;
        size_t score_selected = 0;
        size_t shuffle_fill = 0;
        size_t window_used = 0;
        if (g_repair_served_window) {
            std::lock_guard<std::mutex> served_lock(g_served_mu);
            query_ids.assign(g_served_ids.begin(), g_served_ids.end());
            window_used = query_ids.size();
            g_served_ids.clear();
            score_selected = window_used;
        } else {
            query_ids.reserve(cap);
            std::unordered_set<size_t> chosen;
            {
                std::lock_guard<std::mutex> lock(repair_heap_mutex);
                auto top = g_repair_heap.snapshot_top(cap);
                for (auto& item : top) {
                    if (item.query_idx >= num_train_queries) continue;
                    if (chosen.insert(item.query_idx).second) query_ids.push_back(item.query_idx);
                }
                score_selected = query_ids.size();
            }
            for (size_t idx : g_shuffled_queries) {
                if (query_ids.size() >= cap) break;
                if (chosen.insert(idx).second) query_ids.push_back(idx);
            }
            shuffle_fill = query_ids.size() - score_selected;
            window_used = query_ids.size();
        }
        size_t overlap_prev = 0;
        for (size_t id : query_ids)
            if (previous_ids.count(id)) overlap_prev++;
        std::cout << "\n>>> [REBUILD] Round " << round
                  << " window_used=" << window_used
                  << " score_selected=" << score_selected
                  << " shuffle_fill=" << shuffle_fill
                  << " total=" << query_ids.size()
                  << " overlap_with_previous=" << overlap_prev << std::endl;

        auto t_all = std::chrono::steady_clock::now();
        auto t0 = t_all;
        index->DeleteAllFlagPointsByNGFix(g_periodic_efC, threads);
        double delete_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        auto t1 = std::chrono::steady_clock::now();
        index->PartialRemoveEdges(0.2f);
        double remove_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();

        auto t2 = std::chrono::steady_clock::now();
        const auto repair_deadline = t2 + std::chrono::seconds(g_periodic_target_sec);
        std::atomic<size_t> repaired{0};
        size_t passes = 0;
        if (!query_ids.empty()) {
            while (!stop_test.load()) {
                passes++;
                std::atomic<size_t> next_i{0};
                std::vector<std::thread> workers;
                workers.reserve(threads);
                for (size_t t = 0; t < threads; ++t) {
                    workers.emplace_back([&]() {
                        while (!stop_test.load()) {
                            if (g_periodic_target_sec > 0 &&
                                std::chrono::steady_clock::now() >= repair_deadline) break;
                            size_t i = next_i.fetch_add(1);
                            if (i >= query_ids.size()) break;
                            size_t q_idx = query_ids[i];
                            float* qdata = train_queries + q_idx * vecdim;
                            int* gt = train_gt + q_idx * gt_dim;
                            size_t gt_size = std::min(gt_dim, (size_t)100);
                            try {
                                index->NGFixBlocking(qdata, gt, std::min(gt_size, (size_t)100), std::min(gt_size, (size_t)100));
                                if (gt_size >= 5)
                                    index->RFix(qdata, gt, std::min(gt_size, (size_t)10), g_periodic_efC);
                                index->NGFixBlocking(qdata, gt, std::min(gt_size, k), std::min(gt_size, k));
                                repaired.fetch_add(1);
                            } catch (...) {}
                        }
                    });
                }
                for (auto& w : workers) w.join();
                if (g_periodic_target_sec == 0) break;
                if (std::chrono::steady_clock::now() >= repair_deadline) break;
            }
        }
        double repair_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
        size_t done = repaired.load();
        repair_queries_processed.fetch_add(done);
        repair_queries_total.fetch_add(done);
        std::cout << ">>> [REBUILD] Round " << round << " done in " << total_sec
                  << "s (delete=" << delete_sec << " remove=" << remove_sec
                  << " repair=" << repair_sec << " repaired=" << done
                  << " passes=" << passes << ")" << std::endl;
        previous_ids.clear();
        previous_ids.insert(query_ids.begin(), query_ids.end());
        EvaluateFreshCheckpoint(index, round, k, HyperParams::ef_search);
        std::ofstream out(rebuild_csv, std::ios::app);
        out << round << "," << window_used << "," << score_selected << "," << shuffle_fill << "," << done << ","
            << passes << "," << delete_sec << "," << remove_sec << "," << repair_sec << "," << total_sec << "\n";
    }
    std::cout << "[PeriodicNgfix] Stopped" << std::endl;
}

// ReLACE admission stays at top-100 every 4 seconds. The admitted queries are
// held and repaired together every g_rebuild_interval_min minutes, with the
// same NGFixOptimized call and the same four workers.
void BatchedRelaceThread(HNSW_Ours<float>* index,
                         float* train_queries,
                         int* train_gt,
                         size_t gt_dim,
                         size_t num_train_queries,
                         size_t vecdim,
                         size_t k,
                         const std::string& batch_csv) {
    const size_t repair_topk = HyperParams::repair_topk;
    const int interval_sec = std::max(1, HyperParams::repair_interval_sec);
    const size_t workers_n = std::max<size_t>(1, HyperParams::repair_num_threads);
    {
        std::ofstream out(batch_csv);
        out << "round,admitted,repaired,edges,repair_sec\n";
    }
    std::cout << "[BatchedRelace] admit top-" << repair_topk << " every " << interval_sec
              << "s, execute every " << g_rebuild_interval_min
              << " min, workers=" << workers_n << ", NGFixOptimized" << std::endl;

    std::vector<size_t> pending;
    std::vector<std::thread> burst_workers;
    std::shared_ptr<std::atomic<size_t>> burst_next;
    std::shared_ptr<std::atomic<size_t>> burst_done;
    std::shared_ptr<std::atomic<size_t>> burst_repaired;
    std::shared_ptr<std::atomic<size_t>> burst_edges;
    size_t burst_admitted = 0;
    size_t burst_round = 0;
    auto burst_t0 = std::chrono::steady_clock::now();

    auto finish_burst = [&]() {
        if (burst_workers.empty()) return;
        for (auto& w : burst_workers) w.join();
        burst_workers.clear();
        double repair_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - burst_t0).count();
        size_t repaired = burst_repaired->load();
        size_t edges = burst_edges->load();
        repair_queries_processed.fetch_add(repaired);
        repair_queries_total.fetch_add(repaired);
        repair_edges_added.fetch_add(edges);
        repair_edges_added_total.fetch_add(edges);
        std::cout << ">>> [BATCH] Round " << burst_round << " done in " << repair_sec
                  << "s admitted=" << burst_admitted << " repaired=" << repaired
                  << " edges=" << edges << std::endl;
        std::ofstream out(batch_csv, std::ios::app);
        out << burst_round << "," << burst_admitted << "," << repaired << ","
            << edges << "," << repair_sec << "\n";
    };

    auto start = std::chrono::steady_clock::now();
    auto next_admit = start;
    auto next_batch = start + std::chrono::minutes(g_rebuild_interval_min);
    while (!stop_test.load()) {
        auto now = std::chrono::steady_clock::now();
        if (now >= next_admit) {
            std::vector<RepairHeapItem> admitted;
            {
                std::lock_guard<std::mutex> lock(repair_heap_mutex);
                admitted = g_repair_heap.drain_top(repair_topk);
            }
            for (auto& item : admitted) {
                if (item.query_idx < num_train_queries) pending.push_back(item.query_idx);
            }
            next_admit += std::chrono::seconds(interval_sec);
        }
        if (!burst_workers.empty() && burst_done->load() == workers_n) finish_burst();
        if (burst_workers.empty() && now >= next_batch) {
            burst_round++;
            burst_admitted = pending.size();
            auto ids = std::make_shared<std::vector<size_t>>(std::move(pending));
            pending.clear();
            burst_next = std::make_shared<std::atomic<size_t>>(0);
            burst_done = std::make_shared<std::atomic<size_t>>(0);
            burst_repaired = std::make_shared<std::atomic<size_t>>(0);
            burst_edges = std::make_shared<std::atomic<size_t>>(0);
            burst_t0 = std::chrono::steady_clock::now();
            std::cout << "\n>>> [BATCH] Round " << burst_round
                      << " admitted=" << burst_admitted << std::endl;
            auto next_idx = burst_next;
            auto n_repaired = burst_repaired;
            auto n_edges = burst_edges;
            auto n_done = burst_done;
            for (size_t t = 0; t < workers_n; ++t) {
                burst_workers.emplace_back([=]() {
                    if (HyperParams::repair_cpu_core >= 0) {
                        cpu_set_t cpuset;
                        CPU_ZERO(&cpuset);
                        CPU_SET(HyperParams::repair_cpu_core + 2 + static_cast<int>(t), &cpuset);
                        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
                    }
                    while (true) {
                        size_t i = next_idx->fetch_add(1);
                        if (i >= ids->size()) break;
                        size_t q_idx = (*ids)[i];
                        float* query_data = train_queries + q_idx * vecdim;
                        try {
                            size_t edges = RepairSelectedQuery(index, query_data, q_idx, train_gt, gt_dim, k);
                            n_repaired->fetch_add(1);
                            n_edges->fetch_add(edges);
                        } catch (...) {}
                    }
                    n_done->fetch_add(1);
                });
            }
            next_batch += std::chrono::minutes(g_rebuild_interval_min);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!burst_workers.empty()) finish_burst();
    std::cout << "[BatchedRelace] Stopped pending=" << pending.size() << std::endl;
}

// Fallback: when no hardness predictor, use recall-based heap and NGFix with train_gt
// gt_dim: number of GT elements per query row (stride for train_gt)
void ConnectivityEnhancementThread(HNSW_Ours<float>* index,
                                    float* train_queries,
                                    int* train_gt,
                                    size_t gt_dim,
                                    size_t num_train_queries,
                                    size_t vecdim,
                                    size_t k,
                                    size_t ef_search) {
    
    std::cout << "[ConnectivityEnhancementThread] Started (optimized: 1s interval, top 100 hardest queries)" << std::endl;
    
    // Min-heap to maintain top 100 hardest queries (lowest recall = hardest)
    // Using pair<recall, QueryResult> where recall is the key for comparison
    auto compare = [](const std::pair<float, QueryResult>& a, const std::pair<float, QueryResult>& b) {
        return a.first > b.first;  // Min-heap: higher recall (less hard) at top
    };
    std::priority_queue<std::pair<float, QueryResult>, 
                       std::vector<std::pair<float, QueryResult>>, 
                       decltype(compare)> hardness_heap(compare);
    
    // OPTIMIZED: Increased from 200 to 400 to process more hard queries per second
    // This helps maintain recall stability by fixing more graph connectivity issues
    const size_t MAX_HARD_QUERIES = 400;
    
    // Statistics for logging
    static size_t second_count = 0;
    static size_t total_processed_last_10_seconds = 0;
    
    while(!stop_test.load()) {
        auto second_start = std::chrono::steady_clock::now();
        
        // Collect queries from buffer during this second
        // FIXED: Don't clear the buffer - StatisticsThread needs it for minute-level stats
        // Instead, we'll just read a copy without clearing
        std::vector<QueryResult> current_second_queries;
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            current_second_queries = query_results_buffer;
            // DO NOT clear - StatisticsThread needs to accumulate queries for minute stats
        }
        
        // Update hardness heap with queries from this second
        // Heap accumulates across seconds until it reaches MAX_HARD_QUERIES
        size_t hard_queries_this_second = 0;
        for(const auto& result : current_second_queries) {
            if(result.recall < 0.98f) {  // Only consider queries with recall < 98%
                hard_queries_this_second++;
                if(hardness_heap.size() < MAX_HARD_QUERIES) {
                    // Heap not full, add directly
                    hardness_heap.push({result.recall, result});
                } else {
                    // Heap is full, check if this query is harder than the easiest in heap
                    if(result.recall < hardness_heap.top().first) {
                        // This query is harder (lower recall), replace the easiest
                        hardness_heap.pop();
                        hardness_heap.push({result.recall, result});
                    }
                }
            }
        }
        
        // Debug: log heap status (every 10 seconds)
        static size_t debug_second_count = 0;
        debug_second_count++;
        if(debug_second_count % 10 == 0) {
            std::cout << "[ConnectivityEnhancementThread] This second: collected " 
                      << current_second_queries.size() << " queries, " 
                      << hard_queries_this_second << " hard queries, heap size: " 
                      << hardness_heap.size() << std::endl;
        }
        
        // At the end of each second, process top 100 hard queries from the heap
        // Heap accumulates across seconds until it reaches MAX_HARD_QUERIES
        // Each second, we process up to MAX_HARD_QUERIES and then clear the heap
        if(!hardness_heap.empty() && !stop_test.load()) {
            // Extract queries from heap to process (up to MAX_HARD_QUERIES)
            std::vector<std::pair<float, QueryResult>> hard_queries_to_process;
            size_t to_process = std::min(hardness_heap.size(), MAX_HARD_QUERIES);
            
            // Extract top queries from heap
            while(!hardness_heap.empty() && hard_queries_to_process.size() < to_process) {
                hard_queries_to_process.push_back(hardness_heap.top());
                hardness_heap.pop();
            }
            
            // OPTIMIZED: Parallel processing of hard queries using std::thread
            // This significantly speeds up graph connectivity enhancement
            // Each query is independent, so parallel processing is safe
            size_t processed_count = 0;
            const size_t num_threads = std::min(hard_queries_to_process.size(), (size_t)8);  // Use up to 8 threads
            const size_t queries_per_thread = (hard_queries_to_process.size() + num_threads - 1) / num_threads;
            
            std::vector<std::thread> workers;
            std::atomic<size_t> atomic_processed_count{0};
            
            for(size_t t = 0; t < num_threads; ++t) {
                workers.emplace_back([&, t]() {
                    size_t start_idx = t * queries_per_thread;
                    size_t end_idx = std::min(start_idx + queries_per_thread, hard_queries_to_process.size());
                    
                    for(size_t i = start_idx; i < end_idx; ++i) {
                        if(stop_test.load()) break;
                        
                        const auto& [recall_val, result] = hard_queries_to_process[i];
                        size_t q_idx = result.query_idx;
                        if(q_idx >= num_train_queries) continue;
                        
                        float* query_data = train_queries + q_idx * vecdim;

                        try {
                            size_t edges = RepairSelectedQuery(index, query_data, q_idx, train_gt, gt_dim, k);
                            atomic_processed_count.fetch_add(1);
                            repair_edges_added.fetch_add(edges);
                            repair_edges_added_total.fetch_add(edges);
                        } catch(...) {}
                    }
                });
            }
            
            // Wait for all threads to complete
            for(auto& worker : workers) {
                worker.join();
            }
            
            processed_count = atomic_processed_count.load();
            
            // Log processing stats (every 10 seconds to avoid spam)
            // Accumulate count over 10 seconds
            second_count++;
            total_processed_last_10_seconds += processed_count;
            
            if(second_count % 10 == 0) {
                std::cout << "[ConnectivityEnhancementThread] Processed " << total_processed_last_10_seconds 
                          << " hard queries in last 10 seconds (avg " 
                          << (total_processed_last_10_seconds / 10) << " per second)" << std::endl;
                total_processed_last_10_seconds = 0;  // Reset for next 10 seconds
            }
            
            // IMPORTANT: Do NOT clear the heap - let it accumulate across seconds
            // This allows the heap to build up to 100 hard queries even if each second
            // only has a few hard queries. We process up to 100 each second, but the
            // heap continues to accumulate until it reaches 100.
            // Only clear if we processed all queries (heap is already empty)
        }
        
        // Sleep until next second (ensure exactly 1 second interval)
        auto second_end = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            second_end - second_start).count();
        auto sleep_time_ms = 1000 - elapsed;
        if(sleep_time_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_time_ms));
        }
    }
    
    std::cout << "[ConnectivityEnhancementThread] Stopped" << std::endl;
}

// Fixed mode only records the four rules. Live mode applies them: H_t is the
// epoch P95 of relative hardness, L0 comes from a maintenance-off interval,
// and the next epoch's admission allowance steps by 25.
void RuleObserverThread(HNSW_Ours<float>* index, const std::string& rules_file) {
    const double alpha = 0.8;
    const double beta = 1.2;
    const double Hmax = g_live_scheduler ? 0.15 : 0.05;
    const int k_calibration_epochs = g_live_scheduler ? 15 : 0;
    std::ofstream out(rules_file);
    if (out.is_open()) {
        out << "epoch,n_queries,n_scores,L_t_p95_ms,H_t,H_mean,H_p95,L0_ms,rule,admission\n";
    }
    std::vector<double> calib_latencies;
    std::vector<float> calib_scores;
    size_t epoch = 0;
    while (!stop_test.load()) {
        for (int i = 0; i < 4 && !stop_test.load(); ++i)
            std::this_thread::sleep_for(std::chrono::seconds(1));
        if (stop_test.load()) break;

        std::vector<double> latencies;
        {
            std::lock_guard<std::mutex> lock(g_epoch_lat_mu);
            latencies.swap(g_epoch_latencies);
        }
        uint32_t bits = g_epoch_max_score_bits.exchange(0, std::memory_order_relaxed);
        float score_max = 0.0f;
        std::memcpy(&score_max, &bits, sizeof(score_max));
        if (!std::isfinite(score_max) || score_max < 0.0f) score_max = 0.0f;

        std::vector<float> scores;
        {
            std::lock_guard<std::mutex> lock(g_epoch_score_mu);
            scores.swap(g_epoch_scores);
        }
        double H_mean = 0.0;
        double H_p95 = 0.0;
        if (!scores.empty()) {
            double sum = 0.0;
            for (float s : scores) sum += s;
            H_mean = sum / static_cast<double>(scores.size());
            std::vector<double> raw(scores.begin(), scores.end());
            H_p95 = PercentileSorted(raw, 0.95);
        }
        double L_t = PercentileSorted(latencies, 0.95);

        if (g_live_scheduler && static_cast<int>(epoch) < k_calibration_epochs) {
            calib_latencies.insert(calib_latencies.end(), latencies.begin(), latencies.end());
            calib_scores.insert(calib_scores.end(), scores.begin(), scores.end());
            g_admission_allowance.store(0);
            if (index) index->UpdatePendingDeleteParams(HyperParams::epoch_duration_ms, 0);
            if (out.is_open()) {
                out << epoch << "," << latencies.size() << "," << scores.size() << ","
                    << L_t << ",0,0,0,0,0,0\n";
                out.flush();
            }
            ++epoch;
            if (static_cast<int>(epoch) == k_calibration_epochs) {
                g_rule_L0_ms = PercentileSorted(calib_latencies, 0.95);
                if (g_score_p50 < 0.0 || g_score_p90 < 0.0) {
                    std::vector<double> raw(calib_scores.begin(), calib_scores.end());
                    g_score_p50 = PercentileSorted(raw, 0.50);
                    g_score_p90 = PercentileSorted(raw, 0.90);
                }
                g_admission_allowance.store(100);
                g_scheduler_ready.store(true);
                std::cout << "[RuleObserver] calibration L0_ms=" << g_rule_L0_ms
                          << " s_p50=" << g_score_p50
                          << " s_p90=" << g_score_p90
                          << " n_scores=" << calib_scores.size() << std::endl;
                if (!(g_score_p90 - g_score_p50 > 1e-4)) {
                    std::cout << "[RuleObserver] relative-hardness denominator is near zero; "
                              << "H_t will stay near 0 and Rule 2 will not match." << std::endl;
                }
            }
            continue;
        }

        double H_t = score_max;
        if (g_live_scheduler) {
            std::vector<double> relative;
            relative.reserve(scores.size());
            for (float s : scores) relative.push_back(RelativeHardness(s));
            H_t = PercentileSorted(relative, 0.95);
        } else if (epoch == 0) {
            g_rule_L0_ms = L_t;
        }
        double L0 = g_rule_L0_ms;
        double Lmin = alpha * L0;
        double Lmax = beta * L0;
        int rule = 4;
        if (L_t > Lmax) rule = 1;
        else if (H_t > Hmax) rule = 2;
        else if (L_t > Lmin) rule = 3;
        if (rule >= 1 && rule <= 4)
            g_rule_count[rule - 1].fetch_add(1, std::memory_order_relaxed);
        int admission = g_live_scheduler ? g_admission_allowance.load() : static_cast<int>(HyperParams::repair_topk);
        if (g_live_scheduler) {
            if (rule == 1) admission = 0;
            else if (rule == 2) admission = std::min(100, admission + 25);
            else if (rule == 3) admission = std::max(0, admission - 25);
            g_admission_allowance.store(admission);
            size_t pages = (rule == 1 || rule == 3) ? HyperParams::pending_delete_page_num_init : 0;
            if (index) index->UpdatePendingDeleteParams(HyperParams::epoch_duration_ms, pages);
        }
        ++epoch;
        if (out.is_open()) {
            out << (epoch) << "," << latencies.size() << "," << scores.size() << ","
                << L_t << "," << H_t << "," << H_mean << "," << H_p95 << ","
                << L0 << "," << rule << "," << admission << "\n";
            out.flush();
        }
    }
    std::cout << "[RuleObserver] epochs=" << epoch
              << " rule1=" << g_rule_count[0].load()
              << " rule2=" << g_rule_count[1].load()
              << " rule3=" << g_rule_count[2].load()
              << " rule4=" << g_rule_count[3].load()
              << " L0_ms=" << g_rule_L0_ms
              << " live=" << g_live_scheduler << std::endl;
}

// Adaptive parameter adjustment thread: adjusts page_num based on recent performance (last 5 minutes)
// All parameters are fixed; this thread only sleeps until stop_test.
void AdaptiveParamsThread(HNSW_Ours<float>* index, const std::string& result_file) {
    std::cout << "[AdaptiveParamsThread] Started (params FIXED, no adjustment)" << std::endl;
    while (!stop_test.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    std::cout << "[AdaptiveParamsThread] Stopped" << std::endl;
}
// ---- original body archived below (no longer active) ----
[[maybe_unused]] static void AdaptiveParamsThread_disabled(HNSW_Ours<float>* index, const std::string& result_file) {
    const size_t ADJUSTMENT_INTERVAL_MINUTES = 30;
    const size_t ANALYSIS_WINDOW_MINUTES = 5;  // Analyze last 5 minutes of data
    const double CHANGE_THRESHOLD_PCT = 1.0;  // Threshold: 1% change to trigger adjustment
    size_t adjustment_count = 0;
    
    // Store previous round's statistics to avoid recomputation
    bool has_previous_round = false;
    double prev_round_avg_ndc = 0.0;
    double prev_round_avg_latency = 0.0;
    double prev_round_avg_recall = 0.0;
    
    // Helper function to parse CSV row
    struct StatRow {
        double recall;
        double ndc;
        double latency;
    };
    
    auto parse_csv_row = [](const std::string& line) -> StatRow {
        StatRow row = {0.0, 0.0, 0.0};
        std::istringstream iss(line);
        std::string token;
        size_t col = 0;
        
        while(std::getline(iss, token, ',')) {
            if(col == 2) {  // avg_recall
                row.recall = std::stod(token);
            } else if(col == 3) {  // avg_ndc
                row.ndc = std::stod(token);
            } else if(col == 4) {  // avg_latency_ms
                row.latency = std::stod(token);
                break;
            }
            col++;
        }
        return row;
    };
    
    // Wait for first adjustment interval (wake every 1s to check stop_test to avoid hang on join)
    for(int m = 0; m < ADJUSTMENT_INTERVAL_MINUTES * 60 && !stop_test.load(); ++m) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    if(stop_test.load()) { std::cout << "[AdaptiveParamsThread] Stopped" << std::endl; return; }
    
    while(!stop_test.load()) {
        if(stop_test.load()) break;
        
        adjustment_count++;
        std::cout << "\n[AdaptiveParamsThread] Starting parameter adjustment #" << adjustment_count << std::endl;
        
        // Read CSV file to get recent statistics
        std::ifstream in(result_file);
        if(!in.is_open()) {
            std::cerr << "[AdaptiveParamsThread] Warning: Cannot open result file: " << result_file << std::endl;
            for(int m = 0; m < ADJUSTMENT_INTERVAL_MINUTES * 60 && !stop_test.load(); ++m)
                std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        
        // Read all lines
        std::vector<std::string> lines;
        std::string line;
        while(std::getline(in, line)) {
            if(!line.empty() && line.find("timestamp") == std::string::npos) {  // Skip header
                lines.push_back(line);
            }
        }
        in.close();
        
        if(lines.size() < ANALYSIS_WINDOW_MINUTES) {
            std::cout << "[AdaptiveParamsThread] Not enough data yet (" << lines.size() 
                      << " minutes, need " << ANALYSIS_WINDOW_MINUTES << ")" << std::endl;
            for(int m = 0; m < ADJUSTMENT_INTERVAL_MINUTES * 60 && !stop_test.load(); ++m)
                std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        
        // Get last 5 minutes of data (most recent 5 minutes)
        size_t start_idx = lines.size() >= ANALYSIS_WINDOW_MINUTES ? 
                          lines.size() - ANALYSIS_WINDOW_MINUTES : 0;
        
        // Parse and calculate average for current 5 minutes
        std::vector<StatRow> current_stats;
        for(size_t i = start_idx; i < lines.size(); ++i) {
            current_stats.push_back(parse_csv_row(lines[i]));
        }
        
        if(current_stats.empty()) {
            std::cout << "[AdaptiveParamsThread] Not enough data points" << std::endl;
            for(int m = 0; m < ADJUSTMENT_INTERVAL_MINUTES * 60 && !stop_test.load(); ++m)
                std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        
        // Calculate average for current 5 minutes
        double current_avg_ndc = 0.0;
        double current_avg_latency = 0.0;
        double current_avg_recall = 0.0;
        for(const auto& stat : current_stats) {
            current_avg_ndc += stat.ndc;
            current_avg_latency += stat.latency;
            current_avg_recall += stat.recall;
        }
        current_avg_ndc /= current_stats.size();
        current_avg_latency /= current_stats.size();
        current_avg_recall /= current_stats.size();
        
        // Calculate changes compared to previous round (30 minutes ago)
        double ndc_change_pct = 0.0;
        double latency_change_pct = 0.0;
        double recall_change_pct = 0.0;
        
        if(has_previous_round) {
            if(prev_round_avg_ndc > 0.0) {
                ndc_change_pct = ((current_avg_ndc - prev_round_avg_ndc) / prev_round_avg_ndc) * 100.0;
            }
            if(prev_round_avg_latency > 0.0) {
                latency_change_pct = ((current_avg_latency - prev_round_avg_latency) / prev_round_avg_latency) * 100.0;
            }
            if(prev_round_avg_recall > 0.0) {
                recall_change_pct = ((current_avg_recall - prev_round_avg_recall) / prev_round_avg_recall) * 100.0;
            }
        }
        
        std::cout << "[AdaptiveParamsThread] Analysis (last " << ANALYSIS_WINDOW_MINUTES << " minutes):" << std::endl;
        if(has_previous_round) {
            std::cout << "  Previous round (30 min ago, last " << ANALYSIS_WINDOW_MINUTES << " min): NDC=" 
                      << prev_round_avg_ndc << ", Latency=" << prev_round_avg_latency 
                      << "ms, Recall=" << prev_round_avg_recall << std::endl;
        }
        std::cout << "  Current round (last " << ANALYSIS_WINDOW_MINUTES << " min): NDC=" << current_avg_ndc 
                  << ", Latency=" << current_avg_latency << "ms, Recall=" << current_avg_recall << std::endl;
        if(has_previous_round) {
            std::cout << "  Changes (percentage): NDC=" << std::showpos << std::fixed << std::setprecision(2) 
                      << ndc_change_pct << "%, Latency=" << latency_change_pct 
                      << "%, Recall=" << recall_change_pct << "%" << std::noshowpos << std::endl;
        }
        
        // Get current parameters
        auto [current_epoch_ms, current_page_num] = index->GetPendingDeleteParams();
        const size_t FIXED_EPOCH_MS = HyperParams::epoch_duration_ms;
        std::cout << "  Current params: epoch_duration_ms=" << current_epoch_ms 
                  << " (FIXED at " << FIXED_EPOCH_MS << "ms), page_num=" << current_page_num << std::endl;
        
        // Decision logic
        bool should_adjust = false;
        size_t new_page_num = current_page_num;
        
        if(!has_previous_round) {
            std::cout << "  Decision: No previous round data for comparison, keeping current params" << std::endl;
            // Save current round statistics for next time
            has_previous_round = true;
            prev_round_avg_ndc = current_avg_ndc;
            prev_round_avg_latency = current_avg_latency;
            prev_round_avg_recall = current_avg_recall;
        } else {
            // Check if NDC change exceeds threshold (1%)
            if(std::abs(ndc_change_pct) >= CHANGE_THRESHOLD_PCT) {
                // Calculate new page_num: round(ndc_change_pct * 100) + current_page_num
                int page_num_delta = static_cast<int>(std::round(ndc_change_pct));
                long long new_page_num_long = static_cast<long long>(current_page_num);
                if (recall_change_pct < -1.0){ // recall decrease, should decrease page_num
                    new_page_num_long -= std::max<long long>(page_num_delta, 1);
                } else {
                    if (ndc_change_pct > 0) { // ndc increase, should increase page_num
                        new_page_num_long += page_num_delta;
                    } else {
                        // ndc decrease, should decrease page_num
                        new_page_num_long -= std::max<long long>(page_num_delta, 1);
                    }
                }
                
                // Ensure page_num is at least 1
                if(new_page_num_long < 1) {
                    new_page_num = 1;
                    should_adjust = true;
                    std::cout << "  Decision: NDC change=" << std::fixed << std::setprecision(2) 
                                << ndc_change_pct << "%, calculated page_num_delta=" << page_num_delta 
                                << ", but limiting to minimum 1" << std::endl;
                } else {
                    new_page_num = static_cast<size_t>(new_page_num_long);
                    should_adjust = true;
                    std::cout << "  Decision: NDC change=" << std::fixed << std::setprecision(2) 
                                << ndc_change_pct << "%, page_num_delta=" << page_num_delta 
                                << " -> adjusting page_num: " << current_page_num << " -> " << new_page_num << std::endl;
                }
                
                // Save current round statistics for next time
                prev_round_avg_ndc = current_avg_ndc;
                prev_round_avg_latency = current_avg_latency;
                prev_round_avg_recall = current_avg_recall;
            }
        }
        
        // Apply adjustment
        if(should_adjust) {
            // Always keep epoch_duration_ms fixed at 3000ms
            index->UpdatePendingDeleteParams(FIXED_EPOCH_MS, new_page_num);
            std::cout << "  Applied: epoch_duration_ms=" << FIXED_EPOCH_MS 
                      << " (FIXED), page_num=" << new_page_num << std::endl;
        }
        
        std::cout << std::endl;
        
        // Wait for next adjustment interval (wake every 1s to check stop_test)
        for(int m = 0; m < ADJUSTMENT_INTERVAL_MINUTES * 60 && !stop_test.load(); ++m) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }
    
    std::cout << "[AdaptiveParamsThread_disabled] Stopped" << std::endl;
}

// Statistics collection thread: collect stats every minute (wake every 1s to check stop_test to avoid hang on join)
void StatisticsThread(HNSW_Ours<float>* index,
                      size_t vecdim,
                      size_t k,
                      size_t ef_search,
                      const std::string& result_file) {
    
    auto start_time = std::chrono::steady_clock::now();
    size_t minute_count = 0;
    
    while(!stop_test.load()) {
        for(int i = 0; i < 60; ++i) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if(stop_test.load()) break;
        }
        
        minute_count++;
        auto now = std::chrono::steady_clock::now();
        
        // Collect statistics from buffer
        std::vector<QueryResult> current_results;
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            current_results = query_results_buffer;
            query_results_buffer.clear();  // Clear for next minute
        }
        
        if(current_results.empty()) {
            // A full one-minute interval with no completed foreground query is
            // observable evidence of a deadlock or sustained service stall.
            // Partial shutdown intervals are excluded from this counter.
            if(!stop_test.load())
                stalled_measurement_intervals.fetch_add(1, std::memory_order_relaxed);
            std::cout << "\n[Minute " << minute_count << "] No queries in this minute" << std::endl;
            continue;
        }
        
        // Calculate statistics
        size_t query_count = current_results.size();
        double sum_recall = 0.0;
        double sum_ndc = 0.0;
        double sum_latency = 0.0;
        double sum_lock = 0.0;
        double sum_dist = 0.0;
        double sum_feature = 0.0;
        
        for(const auto& result : current_results) {
            sum_recall += result.recall;
            sum_ndc += result.ndc;
            sum_latency += result.latency_ms;
            sum_lock += result.lock_ms;
            sum_dist += result.dist_ms;
            sum_feature += result.feature_ms;
        }
        
        double avg_recall = sum_recall / query_count;
        double avg_ndc = sum_ndc / query_count;
        double avg_latency = sum_latency / query_count;
        
        // Latency percentiles (over search queries in this minute)
        std::vector<double> latencies;
        latencies.reserve(query_count);
        for(const auto& result : current_results) {
            latencies.push_back(result.latency_ms);
        }
        std::sort(latencies.begin(), latencies.end());
        size_t p95_idx = (query_count > 1) ? (size_t)((query_count - 1) * 0.95) : 0;
        size_t p99_idx = (query_count > 1) ? (size_t)((query_count - 1) * 0.99) : 0;
        double latency_p95_ms = latencies[p95_idx];
        double latency_p99_ms = latencies[p99_idx];
        double avg_lock_ms = sum_lock / query_count;
        double avg_dist_ms = sum_dist / query_count;
        double avg_feature_ms = sum_feature / query_count;
        double avg_other_ms = std::max(0.0, avg_latency - avg_lock_ms - avg_dist_ms - avg_feature_ms);
        double tail_lock = 0.0, tail_dist = 0.0, tail_other = 0.0, tail_feature = 0.0;
        size_t tail_n = 0;
        for (const auto& result : current_results) {
            if (result.latency_ms + 1e-9 < latency_p95_ms) continue;
            tail_lock += result.lock_ms;
            tail_dist += result.dist_ms;
            tail_feature += result.feature_ms;
            tail_other += std::max(0.0, result.latency_ms - result.lock_ms - result.dist_ms - result.feature_ms);
            ++tail_n;
        }
        if (tail_n > 0) {
            tail_lock /= tail_n;
            tail_dist /= tail_n;
            tail_other /= tail_n;
            tail_feature /= tail_n;
        }
        double mean_out_degree = index->SampleMeanOutDegree();
        double rss_gb = 0.0;
        {
            std::ifstream rss_in("/proc/self/status");
            std::string rss_line;
            while (std::getline(rss_in, rss_line)) {
                if (rss_line.rfind("VmRSS:", 0) == 0) {
                    std::istringstream rss_iss(rss_line);
                    std::string key;
                    double kb = 0.0;
                    rss_iss >> key >> kb;
                    rss_gb = kb / (1024.0 * 1024.0);
                    break;
                }
            }
        }
        
        MinuteStats stats;
        stats.query_count = query_count;
        stats.avg_recall = avg_recall;
        stats.avg_ndc = avg_ndc;
        stats.avg_latency_ms = avg_latency;
        stats.timestamp = std::chrono::system_clock::now();
        
        minute_stats.push_back(stats);
        
        // Get current index size
        size_t current_index_size = index->GetLiveCount();

        // Get and reset edge statistics for this minute
        size_t minute_repair_edges = repair_edges_added.exchange(0);
        size_t minute_repair_queries = repair_queries_processed.exchange(0);
        size_t minute_insert_edges = insert_edges_added.exchange(0);
        auto edge_stats = index->GetAndResetEdgeStats();
        pending_edges_removed_total.fetch_add(edge_stats.pending_edges_removed, std::memory_order_relaxed);
        double lock_wait_p99_us = index->GetNodeLockWaitP99Us(true);
        size_t lazy_delete_backlog = index->GetLazyDeleteBacklog();
        size_t retired_object_backlog = index->GetRetiredObjectBacklog();
        size_t pending_node_backlog = index->get_pending_nodes_size();
        size_t trace_queue_size = 0;
        {
            std::lock_guard<std::mutex> lock(hardness_queue_mutex);
            trace_queue_size = hardness_feature_queue.size();
        }
        // Snapshot outcome counters once per row.  The worker records the
        // outcome immediately before/after its separate attempted counter, so
        // independently loading all three atomics can produce a transient row
        // such as successful_inserts > total_inserts.  Deriving attempts from
        // the two terminal outcomes makes every exported minute internally
        // consistent without pausing foreground workers.
        const size_t snapshot_successful_inserts = successful_inserts.load();
        const size_t snapshot_failed_inserts = failed_inserts.load();
        const size_t snapshot_total_inserts =
            snapshot_successful_inserts + snapshot_failed_inserts;
        const size_t snapshot_successful_deletes = successful_deletes.load();
        const size_t snapshot_failed_deletes = failed_deletes.load();
        const size_t snapshot_total_deletes =
            snapshot_successful_deletes + snapshot_failed_deletes;
        const size_t snapshot_total_searches = total_searches.load();

        // Print statistics (all metrics below are over queries that participated in search this minute)
        std::cout << "\n=== Minute " << minute_count << " Statistics ===" << std::endl;
        std::cout << "Search query count: " << query_count << std::endl;
        std::cout << "Search queries recall (avg): " << std::fixed << std::setprecision(4) << avg_recall << std::endl;
        std::cout << "Search queries NDC (avg): " << std::fixed << std::setprecision(2) << avg_ndc << std::endl;
        std::cout << "Search latency (ms): mean=" << std::fixed << std::setprecision(2) << avg_latency
                  << ", p95=" << latency_p95_ms << ", p99=" << latency_p99_ms
                  << "; mean lock/dist/other/feature=" << avg_lock_ms << "/" << avg_dist_ms
                  << "/" << avg_other_ms << "/" << avg_feature_ms
                  << "; tail lock/dist/other/feature=" << tail_lock << "/" << tail_dist
                  << "/" << tail_other << "/" << tail_feature
                  << "; out-degree=" << mean_out_degree
                  << "; rss_gb=" << rss_gb << std::endl;
        std::cout << "--- Edge Statistics (this minute) ---" << std::endl;
        std::cout << "  Repair: queries_repaired=" << minute_repair_queries
                  << ", edges_added=" << minute_repair_edges << std::endl;
        std::cout << "  Insert optimization: edges_added=" << minute_insert_edges << std::endl;
        std::cout << "  PendingDelete: nodes_processed=" << edge_stats.pending_nodes_processed
                  << ", edges_checked=" << edge_stats.pending_edges_checked
                  << ", edges_removed=" << edge_stats.pending_edges_removed << std::endl;
        int64_t net_edges = (int64_t)(minute_repair_edges + minute_insert_edges)
                          - (int64_t)edge_stats.pending_edges_removed;
        // Feed net_edge_change to index for adaptive deletion rate
        index->SetRecentNetEdgeChange(net_edges);
        std::cout << "  Net edge change: " << std::showpos << net_edges << std::noshowpos << std::endl;
        std::cout << "  Lock wait P99: " << lock_wait_p99_us << " us"
                  << ", lazy backlog=" << lazy_delete_backlog
                  << ", retired-object backlog=" << retired_object_backlog
                  << ", pending-node backlog=" << pending_node_backlog << std::endl;
        std::cout << "Total searches: " << snapshot_total_searches << std::endl;
        std::cout << "Total inserts (attempted): " << snapshot_total_inserts << std::endl;
        std::cout << "Successful inserts: " << snapshot_successful_inserts << std::endl;
        std::cout << "Failed inserts: " << snapshot_failed_inserts << std::endl;
        std::cout << "Total deletes (attempted): " << snapshot_total_deletes << std::endl;
        std::cout << "Successful deletes: " << snapshot_successful_deletes << std::endl;
        std::cout << "Failed deletes: " << snapshot_failed_deletes << std::endl;
        std::cout << "Insert/Delete ratio: " << std::fixed << std::setprecision(2)
                  << (snapshot_successful_inserts > 0 ? (double)snapshot_successful_inserts / std::max((size_t)1, snapshot_successful_deletes) : 0.0)
                  << ":1" << std::endl;
        std::cout << "Current index size (n): " << current_index_size << std::endl;

        // Save to file
        std::ofstream out(result_file, std::ios::app);
        if(out.is_open()) {
            auto time_t = std::chrono::system_clock::to_time_t(stats.timestamp);
            out << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S") << ","
                << query_count << ","
                << avg_recall << ","
                << avg_ndc << ","
                << avg_latency << ","
                << latency_p95_ms << ","
                << latency_p99_ms << ","
                << snapshot_total_searches << ","
                << snapshot_total_inserts << ","
                << snapshot_successful_inserts << ","
                << snapshot_failed_inserts << ","
                << snapshot_total_deletes << ","
                << snapshot_successful_deletes << ","
                << snapshot_failed_deletes << ","
                << current_index_size << ","
                << minute_repair_edges << ","
                << minute_repair_queries << ","
                << minute_insert_edges << ","
                << edge_stats.pending_edges_removed << ","
                << edge_stats.pending_edges_checked << ","
                << net_edges << ","
                << lock_wait_p99_us << ","
                << lazy_delete_backlog << ","
                << pending_node_backlog << ","
                << index->GetMaxLazyDeleteBacklog() << ","
                << index->GetMaxPendingNodeBacklog() << ","
                << retired_object_backlog << ","
                << index->GetMaxRetiredObjectBacklog() << ","
                << trace_queue_size << ","
                << skipped_traces.load(std::memory_order_relaxed) << ","
                << avg_lock_ms << ","
                << avg_dist_ms << ","
                << avg_other_ms << ","
                << avg_feature_ms << ","
                << tail_lock << ","
                << tail_dist << ","
                << tail_other << ","
                << tail_feature << ","
                << mean_out_degree << ","
                << rss_gb << ","
                << g_rule_count[0].load() << ","
                << g_rule_count[1].load() << ","
                << g_rule_count[2].load() << ","
                << g_rule_count[3].load() << "\n";
            out.close();
        }

        // Flush the final (possibly partial) interval before exiting.  Without
        // this, runs ending exactly on a minute boundary can produce a CSV with
        // only its header because the controller sets stop_test first.
        if(stop_test.load()) break;
    }
}

int RunRuntimeUpdateService(int argc, char* argv[]) {
    g_ns_per_cycle = CalibrateNsPerCycle();
    std::cout << "Cycle timer: " << g_ns_per_cycle << " ns/cycle" << std::endl;
    // Parse arguments
    std::unordered_map<std::string, std::string> paths;
    for(int i = 0; i < argc; ++i) {
        std::string arg = argv[i];
        if(arg == "--base_index_path" && i + 1 < argc)
            paths["base_index_path"] = argv[++i];
        if(arg == "--train_query_path" && i + 1 < argc)
            paths["train_query_path"] = argv[++i];
        if(arg == "--train_gt_path" && i + 1 < argc)
            paths["train_gt_path"] = argv[++i];
        if(arg == "--additional_vector_path" && i + 1 < argc)
            paths["additional_vector_path"] = argv[++i];
        if(arg == "--metric" && i + 1 < argc)
            paths["metric"] = argv[++i];
        if(arg == "--result_dir" && i + 1 < argc)
            paths["result_dir"] = argv[++i];
        if(arg == "--K" && i + 1 < argc)
            paths["K"] = argv[++i];
        if(arg == "--duration_minutes" && i + 1 < argc)
            paths["duration_minutes"] = argv[++i];
        if(arg == "--warmup_seconds" && i + 1 < argc)
            paths["warmup_seconds"] = argv[++i];
        if(arg == "--result_file" && i + 1 < argc)
            paths["result_file"] = argv[++i];
        if(arg == "--hardness_model_path" && i + 1 < argc)
            paths["hardness_model_path"] = argv[++i];
        if(arg == "--checkpoint_query_path" && i + 1 < argc)
            paths["checkpoint_query_path"] = argv[++i];
        if(arg == "--repair_query_source" && i + 1 < argc)
            paths["repair_query_source"] = argv[++i];
        if(arg == "--repair_cpu_core" && i + 1 < argc)
            paths["repair_cpu_core"] = argv[++i];
        if(arg == "--repair_topk" && i + 1 < argc)
            paths["repair_topk"] = argv[++i];
        if(arg == "--repair_workers" && i + 1 < argc)
            paths["repair_workers"] = argv[++i];
        if(arg == "--scheduler_budget_ms" && i + 1 < argc)
            paths["scheduler_budget_ms"] = argv[++i];
        if(arg == "--param_k" && i + 1 < argc)
            paths["param_k"] = argv[++i];
        if(arg == "--param_t" && i + 1 < argc)
            paths["param_t"] = argv[++i];
        if(arg == "--param_m" && i + 1 < argc)
            paths["param_m"] = argv[++i];
        if(arg == "--param_n" && i + 1 < argc)
            paths["param_n"] = argv[++i];
        if(arg == "--dataset" && i + 1 < argc)
            paths["dataset"] = argv[++i];
        if(arg == "--config_id" && i + 1 < argc)
            paths["config_id"] = argv[++i];
        if(arg == "--seed" && i + 1 < argc)
            paths["seed"] = argv[++i];
        if(arg == "--run_summary_file" && i + 1 < argc)
            paths["run_summary_file"] = argv[++i];
        if(arg == "--correctness_file" && i + 1 < argc)
            paths["correctness_file"] = argv[++i];
        if(arg == "--search_qps" && i + 1 < argc)
            paths["search_qps"] = argv[++i];
        if(arg == "--insert_qps" && i + 1 < argc)
            paths["insert_qps"] = argv[++i];
        if(arg == "--delete_qps" && i + 1 < argc)
            paths["delete_qps"] = argv[++i];
        if(arg == "--foreground_threads" && i + 1 < argc)
            paths["foreground_threads"] = argv[++i];
        if(arg == "--repair_neighbor_source" && i + 1 < argc)
            paths["repair_neighbor_source"] = argv[++i];
        if(arg == "--selection_mode" && i + 1 < argc)
            paths["selection_mode"] = argv[++i];
        if(arg == "--maintenance_mode" && i + 1 < argc)
            paths["maintenance_mode"] = argv[++i];
        if(arg == "--score_threshold" && i + 1 < argc)
            paths["score_threshold"] = argv[++i];
        if(arg == "--repair_schedule" && i + 1 < argc)
            paths["repair_schedule"] = argv[++i];
        if(arg == "--scheduler" && i + 1 < argc)
            paths["scheduler"] = argv[++i];
        if(arg == "--score_p50" && i + 1 < argc)
            paths["score_p50"] = argv[++i];
        if(arg == "--score_p90" && i + 1 < argc)
            paths["score_p90"] = argv[++i];
        if(arg == "--rebuild_interval_min" && i + 1 < argc)
            paths["rebuild_interval_min"] = argv[++i];
        if(arg == "--repair_query_count" && i + 1 < argc)
            paths["repair_query_count"] = argv[++i];
        if(arg == "--repair_efC" && i + 1 < argc)
            paths["repair_efC"] = argv[++i];
        if(arg == "--num_rebuild_threads" && i + 1 < argc)
            paths["num_rebuild_threads"] = argv[++i];
        if(arg == "--repair_target_sec" && i + 1 < argc)
            paths["repair_target_sec"] = argv[++i];
    }

    // Default values
    std::string base_index_path = paths["base_index_path"];
    std::string train_query_path = paths["train_query_path"];
    std::string train_gt_path = paths["train_gt_path"];
    std::string additional_vector_path = paths["additional_vector_path"];
    std::string result_dir = paths.count("result_dir") ? paths["result_dir"] : "./data/runtime_update_test";
    std::string result_file_name = paths.count("result_file") ? paths["result_file"] : "runtime_update_results_adaptive_params_ours.csv";
    std::string metric_str = paths.count("metric") ? paths["metric"] : "ip_float";
    size_t k = paths.count("K") ? std::stoi(paths["K"]) : HyperParams::k;
    size_t duration_minutes = paths.count("duration_minutes") ? std::stoi(paths["duration_minutes"]) : 60;
    size_t warmup_seconds = paths.count("warmup_seconds") ? std::stoul(paths["warmup_seconds"]) : 60;
    size_t ef_search = HyperParams::ef_search;
    if (paths.count("repair_cpu_core"))
        HyperParams::repair_cpu_core = std::stoi(paths["repair_cpu_core"]);
    if (paths.count("repair_topk")) {
        HyperParams::repair_topk = static_cast<size_t>(std::stoi(paths["repair_topk"]));
        if (!paths.count("param_t"))
            HyperParams::hardness_heap_size = HyperParams::repair_topk;
    }
    if (paths.count("repair_workers"))
        HyperParams::repair_num_threads = static_cast<size_t>(std::stoul(paths["repair_workers"]));
    if (paths.count("scheduler_budget_ms"))
        HyperParams::scheduler_budget_ms = static_cast<size_t>(std::stoul(paths["scheduler_budget_ms"]));
    if (HyperParams::repair_num_threads == 0) {
        std::cerr << "ERROR: --repair_workers must be positive" << std::endl;
        return 2;
    }
    // Override k/t/m/n from command line
    if (paths.count("param_k"))
        HyperParams::repair_interval_sec = std::stoi(paths["param_k"]);
    if (paths.count("param_t"))
        HyperParams::hardness_heap_size = static_cast<size_t>(std::stoi(paths["param_t"]));
    if (paths.count("param_m"))
        HyperParams::epoch_duration_ms = static_cast<size_t>(std::stoi(paths["param_m"]));
    if (paths.count("param_n"))
        HyperParams::pending_delete_page_num_init = static_cast<size_t>(std::stoi(paths["param_n"]));
    if (paths.count("dataset")) g_dataset_name = paths["dataset"];
    if (paths.count("config_id")) g_config_id = paths["config_id"];
    if (paths.count("seed")) g_seed = std::stoi(paths["seed"]);
    if (paths.count("run_summary_file")) g_run_summary_file = paths["run_summary_file"];
    if (paths.count("correctness_file")) g_correctness_file = paths["correctness_file"];
    if (paths.count("search_qps")) g_search_qps_total = std::stod(paths["search_qps"]);
    if (paths.count("insert_qps")) g_insert_qps_total = std::stod(paths["insert_qps"]);
    if (paths.count("delete_qps")) g_delete_qps_total = std::stod(paths["delete_qps"]);
    if (paths.count("foreground_threads")) g_foreground_threads = std::stoul(paths["foreground_threads"]);
    if (g_foreground_threads == 0) {
        std::cerr << "ERROR: --foreground_threads must be positive" << std::endl;
        return 2;
    }
    if (paths.count("scheduler")) {
        if (paths["scheduler"] == "live") g_live_scheduler = true;
        else if (paths["scheduler"] != "fixed") {
            std::cerr << "ERROR: --scheduler must be fixed or live" << std::endl;
            return 2;
        }
    }
    if (g_live_scheduler) {
        g_scheduler_ready.store(false);
        g_admission_allowance.store(0);
    }
    if (paths.count("score_p50")) g_score_p50 = std::stod(paths["score_p50"]);
    if (paths.count("score_p90")) g_score_p90 = std::stod(paths["score_p90"]);
    if (paths.count("repair_neighbor_source")) g_repair_neighbor_source = paths["repair_neighbor_source"];
    if (g_repair_neighbor_source != "legacy" && g_repair_neighbor_source != "fresh" && g_repair_neighbor_source != "seed") {
        std::cerr << "ERROR: --repair_neighbor_source must be legacy, fresh, or seed" << std::endl;
        return 2;
    }
    std::cout << "Repair neighbor source: " << g_repair_neighbor_source
              << " (live modes: ef=2000, max_ndc=100000, seed cache <=1000 queries)" << std::endl;
    if (paths.count("selection_mode")) g_selection_mode = paths["selection_mode"];
    if (paths.count("maintenance_mode")) g_maintenance_mode = paths["maintenance_mode"];
    if (g_maintenance_mode == "off") {
        g_trace_enabled = g_scoring_enabled = g_repair_enabled = g_cleanup_enabled = false;
    } else if (g_maintenance_mode == "trace") {
        g_trace_enabled = true;
        g_scoring_enabled = g_repair_enabled = g_cleanup_enabled = false;
    } else if (g_maintenance_mode == "score") {
        g_trace_enabled = g_scoring_enabled = true;
        g_repair_enabled = g_cleanup_enabled = false;
    } else if (g_maintenance_mode == "repair") {
        g_trace_enabled = g_scoring_enabled = g_repair_enabled = true;
        g_cleanup_enabled = false;
    } else if (g_maintenance_mode == "full") {
        g_trace_enabled = g_scoring_enabled = g_repair_enabled = g_cleanup_enabled = true;
    } else {
        std::cerr << "ERROR: --maintenance_mode must be one of off, trace, score, repair, full" << std::endl;
        return 2;
    }
    if (paths.count("rebuild_interval_min"))
        g_rebuild_interval_min = static_cast<size_t>(std::stoul(paths["rebuild_interval_min"]));
    if (paths.count("repair_query_count"))
        g_periodic_query_count = static_cast<size_t>(std::stoul(paths["repair_query_count"]));
    if (paths.count("repair_efC"))
        g_periodic_efC = static_cast<size_t>(std::stoul(paths["repair_efC"]));
    if (paths.count("num_rebuild_threads"))
        g_periodic_threads = static_cast<size_t>(std::stoul(paths["num_rebuild_threads"]));
    if (paths.count("repair_target_sec"))
        g_periodic_target_sec = static_cast<size_t>(std::stoul(paths["repair_target_sec"]));
    if (paths.count("repair_schedule")) {
        const std::string& schedule = paths["repair_schedule"];
        if (schedule == "periodic_ngfix") {
            // NGFix periodic execution stays; only the candidate source changes.
            // ReLACE's 4-second repair and continuous cleanup stay off.
            g_periodic_ngfix = true;
            g_trace_enabled = true;
            g_scoring_enabled = true;
            g_repair_enabled = false;
            g_cleanup_enabled = false;
            HyperParams::hardness_heap_size = g_periodic_query_count;
        } else if (schedule == "batched_relace") {
            // Same top-100 / 4s admission and NGFixOptimized repair. Execution
            // waits until the batch interval. Cleanup stays as configured.
            g_batched_relace = true;
            g_trace_enabled = true;
            g_scoring_enabled = true;
            g_repair_enabled = true;
        } else {
            std::cerr << "ERROR: --repair_schedule must be periodic_ngfix or batched_relace" << std::endl;
            return 2;
        }
    }
    if (paths.count("repair_query_source")) {
        const std::string& source = paths["repair_query_source"];
        if (source == "served_window") g_repair_served_window = true;
        else if (source != "topk") {
            std::cerr << "ERROR: --repair_query_source must be topk or served_window" << std::endl;
            return 2;
        }
    }
    if (g_periodic_ngfix && g_repair_neighbor_source != "legacy") {
        std::cerr << "ERROR: live neighbor modes apply to ReLACE repair, not periodic_ngfix" << std::endl;
        return 2;
    }
    if (paths.count("score_threshold")) g_score_threshold = std::stod(paths["score_threshold"]);
    if (g_selection_mode == "less_selective") {
        g_selection_mode = "predicted";
        if (!paths.count("score_threshold")) g_score_threshold = 0.05;
    } else if (g_selection_mode == "more_selective") {
        g_selection_mode = "predicted";
        if (!paths.count("score_threshold")) g_score_threshold = 0.20;
    }

    std::cout << "=== Runtime Update End-to-End Test ===" << std::endl;
    std::cout << "Base index: " << base_index_path << std::endl;
    std::cout << "Train queries: " << train_query_path << std::endl;
    std::cout << "Train GT: " << train_gt_path << std::endl;
    std::cout << "Additional vectors: " << additional_vector_path << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "ef_search: " << ef_search << std::endl;
    std::cout << "Duration: " << duration_minutes << " minutes; warm-up: " << warmup_seconds << " seconds" << std::endl;
    std::cout << "Search QPS: " << g_search_qps_total << std::endl;
    std::cout << "Insert QPS: " << g_insert_qps_total << std::endl;
    std::cout << "Delete QPS: " << g_delete_qps_total << std::endl;
    std::cout << "Foreground threads: " << g_foreground_threads << std::endl;
    std::cout << "Selection mode: " << g_selection_mode
              << " (score_threshold=" << g_score_threshold << ")" << std::endl;
    std::cout << "Maintenance mode: " << g_maintenance_mode
              << " (trace=" << g_trace_enabled << ", scoring=" << g_scoring_enabled
              << ", repair=" << g_repair_enabled << ", cleanup=" << g_cleanup_enabled << ")" << std::endl;
    std::cout << "Graph repair hooks: " << (g_repair_enabled ? "ENABLED" : "DISABLED") << std::endl;
    std::cout << std::endl;
    
    // Load data
    size_t train_number = 0;
    size_t train_gt_dim = 0, vecdim = 0;
    size_t additional_number = 0, additional_vecdim = 0;
    
    auto train_query = LoadData<float>(train_query_path, train_number, vecdim);
    
    // Determine metric first (needed for both GT loading and index loading)
    Metric metric;
    if(metric_str == "ip_float") {
        metric = IP_float;
    } else if(metric_str == "l2_float") {
        metric = L2_float;
    } else {
        std::cerr << "ERROR: Unsupported metric type." << std::endl;
        delete[] train_query;
        return 1;
    }
    
    // Load GT data if provided, otherwise generate it
    int* train_gt = nullptr;
    size_t actual_train_number = train_number;
    
    if(!train_gt_path.empty()) {
        std::cout << "=== Loading Ground Truth from File ===" << std::endl;
        train_gt = LoadData<int>(train_gt_path, actual_train_number, train_gt_dim);
        
        if(train_gt_dim < k) {
            std::cerr << "WARNING: GT dimension (" << train_gt_dim 
                      << ") is less than K (" << k << "). Using available GT." << std::endl;
        }
        
        if(actual_train_number != train_number) {
            std::cerr << "WARNING: GT number (" << actual_train_number 
                      << ") != Query number (" << train_number << "). Using minimum." << std::endl;
            actual_train_number = std::min(actual_train_number, train_number);
        }
        
        std::cout << "Loaded " << actual_train_number << " GT entries, dimension: " << train_gt_dim << std::endl;
        if(actual_train_number > 0 && train_gt_dim > 0) {
            std::cout << "  First GT row (first 5 IDs): ";
            for(size_t i = 0; i < std::min((size_t)5, train_gt_dim); ++i) std::cout << train_gt[i] << " ";
            std::cout << std::endl;
        }
        auto qbase = train_query_path.find_last_of("/\\");
        auto gbase = train_gt_path.find_last_of("/\\");
        std::string qname = (qbase != std::string::npos) ? train_query_path.substr(qbase + 1) : train_query_path;
        std::string gname = (gbase != std::string::npos) ? train_gt_path.substr(gbase + 1) : train_gt_path;
        bool q_is_test = (qname.find("test") != std::string::npos);
        bool g_is_train = (gname.find("train") != std::string::npos);
        if(q_is_test && g_is_train) {
            std::cerr << "WARNING: Query file looks like TEST set (\"" << qname << "\") but GT file looks like TRAIN set (\"" << gname << "\"). "
                      << "Recall will be wrong unless GT was computed for the same queries. Use a GT file that matches your query file (e.g. query.gt.8M.bin for query.test.8M.fbin)." << std::endl;
        }
        std::cout << std::endl;
    } else {
        // Generate GT if not provided
        std::cout << "=== No GT file provided, generating GT ===" << std::endl;
        
        std::cout << "Loading index for GT generation..." << std::endl;
        auto index_for_gt = new HNSW_Ours<float>(metric, base_index_path, false);
        
        size_t index_dim = index_for_gt->dim;
        if(index_dim != vecdim) {
            std::cerr << "ERROR: Dimension mismatch! Index=" << index_dim 
                      << ", Query=" << vecdim << std::endl;
            delete index_for_gt;
            delete[] train_query;
            return 1;
        }
        
        // Limit number of queries for GT generation
        size_t max_queries_for_gt = std::min(train_number, (size_t)10000);
        actual_train_number = max_queries_for_gt;
        train_gt = new int[actual_train_number * k];
        size_t gt_ef_search = 2000;
        
        std::cout << "Generating GT for " << actual_train_number << " queries using ef_search=" 
                  << gt_ef_search << "..." << std::endl;
        
        #pragma omp parallel for schedule(dynamic) num_threads(16)
        for(size_t i = 0; i < actual_train_number; ++i) {
            float* query_data = train_query + i * vecdim;
            size_t ndc = 0;
            auto results = index_for_gt->searchKnn(query_data, k, gt_ef_search, ndc);
            
            int* gt = train_gt + i * k;
            for(size_t j = 0; j < std::min(results.size(), k); ++j) {
                gt[j] = results[j].second;
            }
            for(size_t j = results.size(); j < k; ++j) {
                gt[j] = -1;
            }
            
            if((i + 1) % 1000 == 0) {
                std::cout << "  Generated GT for " << (i + 1) << "/" << actual_train_number << " queries" << std::endl;
            }
        }
        
        delete index_for_gt;
        std::cout << "GT generation complete!" << std::endl;
        std::cout << std::endl;
    }
    
    // Update train_number to actual used; gt_dim = valid GT elements per row (file: train_gt_dim, generated: k)
    train_number = actual_train_number;
    size_t gt_dim = (train_gt_path.empty() ? k : train_gt_dim);
    if (train_number == 0) {
        std::cerr << "ERROR: No training queries (train_number == 0). Cannot run test." << std::endl;
        delete[] train_query;
        if (train_gt) delete[] train_gt;
        return 1;
    }
    
    float* additional_vectors = nullptr;
    
    // Load additional vectors - REQUIRED for this test
    // These vectors should be DIFFERENT from the base index data to ensure real inserts occur
    if(additional_vector_path.empty()) {
        std::cerr << "ERROR: --additional_vector_path is REQUIRED!" << std::endl;
        std::cerr << "This test requires distinct additional vectors (different from base index data)" << std::endl;
        std::cerr << "to verify that real insert operations are occurring." << std::endl;
        std::cerr << "Please provide: --additional_vector_path /path/to/base.additional.10M.fbin" << std::endl;
        delete[] train_query;
        delete[] train_gt;
        return 1;
    }
    
    std::cout << "=== Loading Additional Vectors (for insert operations) ===" << std::endl;
    auto loaded_additional = LoadData<float>(additional_vector_path, additional_number, additional_vecdim);
    if(additional_vecdim != vecdim) {
        std::cerr << "ERROR: Additional vector file dimension mismatch!" << std::endl;
        std::cerr << "  Expected dimension: " << vecdim << std::endl;
        std::cerr << "  Got dimension: " << additional_vecdim << std::endl;
        delete[] train_query;
        delete[] train_gt;
        delete[] loaded_additional;
        return 1;
    }
    if(additional_number == 0) {
        std::cerr << "ERROR: Additional vector file contains no vectors!" << std::endl;
        delete[] train_query;
        delete[] train_gt;
        delete[] loaded_additional;
        return 1;
    }
    
    additional_vectors = loaded_additional;
    std::cout << "Successfully loaded " << additional_number << " additional vectors from: " << additional_vector_path << std::endl;
    std::cout << "These vectors are DIFFERENT from base index data - will be used for insert operations." << std::endl;
    
    std::cout << "Loaded " << train_number << " training queries" << std::endl;
    std::cout << "Loaded " << additional_number << " additional vectors" << std::endl;
    std::cout << "Vector dimension: " << vecdim << std::endl;
    std::cout << "Train GT source: "
              << (train_gt_path.empty() ? "generated" : "precomputed file")
              << ", row stride=" << gt_dim
              << ", evaluating top-" << std::min(k, gt_dim) << std::endl;
    
    // Debug: Check first few GT values
    if(train_number > 0) {
        std::cout << "\n[DEBUG] First query GT sample (first 10 IDs): ";
        int* first_gt = train_gt;
        for(size_t i = 0; i < std::min((size_t)10, k); ++i) {
            std::cout << first_gt[i] << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
    
    std::cout << "=== Loading Index (for testing) ===" << std::endl;
    auto index = new HNSW_Ours<float>(metric, base_index_path, false);
    index->SetPendingDeleteSeed(static_cast<uint64_t>(g_seed));
    // Native dynamic-index modes must not inherit ReLACE's insert/delete repair
    // hooks; otherwise the "maintenance off" baseline still performs NGFix.
    index->disable_insert_ngfix_salvage.store(!g_repair_enabled);
    index->disable_delete_repair.store(!g_repair_enabled);
    // Baseline and repair-only deliberately retain logical tombstones during
    // the timed window; Full ReLACE enables physical reclamation.  All modes
    // receive a deterministic post-run adjacency purge before validation.
    index->use_flag_only_delete.store(!g_cleanup_enabled && g_delete_qps_total > 0.0);
    index->printGraphInfo();
    bool needs_predictor = g_scoring_enabled && (g_selection_mode == "predicted");
    if(needs_predictor && paths.count("hardness_model_path") && !paths["hardness_model_path"].empty()) {
        if(index->loadHardnessPredictor(paths["hardness_model_path"]))
            std::cout << "Hardness predictor loaded (background repair)" << std::endl;
        else
            std::cerr << "Failed to load hardness model" << std::endl;
    } else if (needs_predictor) {
        std::cerr << "WARNING: predicted selection requested without --hardness_model_path; falling back to oracle recall selection." << std::endl;
        g_selection_mode = "oracle";
    }
    
    // Check if we need to resize for inserts
    size_t current_n = index->n.load();
    size_t current_max = index->max_elements;
    std::cout << "Index max_elements: " << current_max << std::endl;
    std::cout << "Index current n: " << current_n << std::endl;
    
    // Calculate required capacity: ensure enough for test duration
    // 126 QPS insert = 126 * 60 = 7560 inserts per minute
    size_t inserts_needed = (size_t)((duration_minutes + 1) * 60 * g_insert_qps_total);
    // Size for the configured run instead of forcing every dataset/run to 12M.
    // A fixed 12M floor made short LAION ablations allocate roughly two million
    // unused nodes on every invocation and dominated both startup time and RSS.
    const size_t capacity_slack = 10000;
    size_t required_max = current_n + inserts_needed + capacity_slack;
    
    // For long tests (10h = 600min), we need: 10M + 0.72M + 0.5M ≈ 11.22M
    // But let's cap at a reasonable maximum (e.g., 20M) to avoid excessive memory
    size_t max_reasonable = 20000000;  // Cap at 20M
    size_t new_max = std::min(required_max, max_reasonable);  // Cap at maximum
    
    if(new_max > current_max) {
        std::cout << "\n=== Resizing Index to Allow Inserts ===" << std::endl;
        std::cout << "Current max_elements: " << current_max << std::endl;
        std::cout << "Target max_elements: " << new_max << std::endl;
        std::cout << "Expected inserts in " << duration_minutes << " minutes: " << inserts_needed << std::endl;
        std::cout << "Resizing..." << std::endl;
        index->resize(new_max);
        std::cout << "Resize complete. New max_elements: " << index->max_elements << std::endl;
        std::cout << "Remaining capacity for inserts: " << (index->max_elements - current_n) << std::endl;
    } else {
        std::cout << "Index already has enough capacity" << std::endl;
    }
    std::cout << std::endl;
    
    // Create result file
    std::string result_file = result_dir + "/" + result_file_name;
    std::ofstream out(result_file);
    if(out.is_open()) {
        out << "timestamp,query_count,avg_recall,avg_ndc,avg_latency_ms,latency_p95_ms,latency_p99_ms,total_searches,total_inserts,successful_inserts,failed_inserts,total_deletes,successful_deletes,failed_deletes,index_size,repair_edges_added,repair_queries,insert_edges_added,pending_edges_removed,pending_edges_checked,net_edge_change,lock_wait_p99_us,lazy_delete_backlog,pending_node_backlog,max_lazy_delete_backlog,max_pending_node_backlog,retired_object_backlog,max_retired_object_backlog,trace_queue_size,skipped_traces,avg_lock_ms,avg_dist_ms,avg_other_ms,avg_feature_ms,tail_lock_ms,tail_dist_ms,tail_other_ms,tail_feature_ms,mean_out_degree,rss_gb,rule1_cum,rule2_cum,rule3_cum,rule4_cum\n";
        out.close();
    }
    if (paths.count("checkpoint_query_path") && !paths["checkpoint_query_path"].empty()) {
        g_checkpoint_queries = LoadData<float>(paths["checkpoint_query_path"], g_checkpoint_nq, g_checkpoint_dim);
        if (g_checkpoint_dim != vecdim) {
            std::cerr << "ERROR: checkpoint query dim " << g_checkpoint_dim
                      << " != index dim " << vecdim << std::endl;
            return 2;
        }
        g_checkpoint_csv = result_file;
        auto dot = g_checkpoint_csv.rfind('.');
        if (dot == std::string::npos) g_checkpoint_csv += ".fresh_gt.csv";
        else g_checkpoint_csv.insert(dot, ".fresh_gt");
        std::cout << "Fresh-GT checkpoint: " << g_checkpoint_nq
                  << " queries -> " << g_checkpoint_csv << std::endl;
    }
    
    // Log initial index state
    size_t initial_index_size = index->GetLiveCount();
    g_initial_index_size.store(initial_index_size);
    size_t remaining_capacity = index->max_elements - index->n.load();
    std::cout << "\n=== Initial Index State ===" << std::endl;
    std::cout << "Initial index size (n): " << initial_index_size << std::endl;
    std::cout << "Max elements: " << index->max_elements << std::endl;
    std::cout << "Remaining capacity for inserts: " << remaining_capacity << std::endl;
    
    // Warn if index is full
    if(remaining_capacity == 0) {
        std::cerr << "\n*** WARNING: Index is FULL! ***" << std::endl;
        std::cerr << "No insert operations can be performed because index has reached max_elements." << std::endl;
        std::cerr << "Expected insert rate: 100 QPS" << std::endl;
        std::cerr << "Expected inserts in " << duration_minutes << " minutes: " << (100 * 60 * duration_minutes) << std::endl;
        std::cerr << "But index capacity is 0, so no inserts will occur!" << std::endl;
        std::cerr << "\nTo test insert operations, use an index with:" << std::endl;
        std::cerr << "  max_elements > current n (e.g., max_elements >= " << (initial_index_size + 100 * 60 * duration_minutes) << ")" << std::endl;
        std::cerr << "********************************\n" << std::endl;
    } else if(remaining_capacity < 100 * 60 * duration_minutes) {
        std::cerr << "\n*** WARNING: Limited insert capacity ***" << std::endl;
        std::cerr << "Remaining capacity (" << remaining_capacity << ") is less than expected inserts (" 
                  << (100 * 60 * duration_minutes) << ")" << std::endl;
        std::cerr << "Some insert operations will fail when capacity is reached." << std::endl;
        std::cerr << "******************************\n" << std::endl;
    }
    
    // Verify additional_vectors is valid (should never be nullptr at this point due to earlier checks)
    if(additional_vectors == nullptr) {
        std::cerr << "ERROR: Additional vectors not loaded! This should not happen." << std::endl;
        delete[] train_query;
        delete[] train_gt;
        delete index;
        return 1;
    }
    
    std::cout << "\n=== Insert Data Verification ===" << std::endl;
    std::cout << "Using additional vectors from: " << additional_vector_path << std::endl;
    std::cout << "Number of additional vectors available: " << additional_number << std::endl;
    std::cout << "These vectors are DIFFERENT from base index data." << std::endl;
    std::cout << "Insert operations will read from this file to ensure real inserts occur." << std::endl;
    std::cout << std::endl;
    
    // Start pending delete mechanism to clean up expired additional edges (2.4 keep pending delete)
    std::cout << "\n=== Pending Delete Mechanism ===" << std::endl;
    size_t epoch_duration_ms = HyperParams::epoch_duration_ms;
    size_t page_num = HyperParams::pending_delete_page_num_init;
    // Adjustment logic:
    // - If NDC increases > 1% OR latency increases > 1%: page_num += 1
    // - If both NDC and latency decrease significantly: page_num -= 1
    if (g_cleanup_enabled) index->StartPendingDelete(epoch_duration_ms, page_num);
    std::cout << (g_cleanup_enabled ? "Pending delete enabled: " : "Pending delete disabled: ")
              << "epoch_duration=" << epoch_duration_ms
              << "ms (FIXED), page_num=" << page_num << " (ADAPTIVE, initial value)" << std::endl;
    std::cout << "This will periodically clean up expired additional edges to prevent graph growth." << std::endl;
    std::cout << "page_num will be adjusted every 30 minutes based on recent performance:" << std::endl;
    std::cout << "  - Increase if: NDC increases > 2% OR latency increases > 1%" << std::endl;
    std::cout << "  - Decrease if: Both NDC and latency decrease significantly" << std::endl;
    std::cout << std::endl;
    
    // Start lazy delete mechanism for node deletion
    // This handles real deletion of nodes that haven't been accessed in 1 second
    std::cout << "\n=== Lazy Delete Mechanism ===" << std::endl;
    if (g_cleanup_enabled) index->StartLazyDelete();
    std::cout << (g_cleanup_enabled ? "Lazy delete enabled" : "Lazy delete disabled")
              << ": nodes are reclaimed after the grace period only when enabled." << std::endl;
    std::cout << "This maintains graph connectivity while live-count and allocated-ID bounds remain separate." << std::endl;
    std::cout << std::endl;
    
    // Initialize global insert ID counter from current index size (thread-safe)
    next_global_insert_id.store(index->n.load());
    std::cout << "Initialized global insert ID counter: " << next_global_insert_id.load() << std::endl;
    
    // Warm-up phase: 1 minute for system initialization and warm-up
    std::cout << "\n=== Warm-up Phase (" << warmup_seconds << " seconds) ===" << std::endl;
    std::cout << "Initializing index structures, warming up CPU cache, memory allocator, etc." << std::endl;
    std::cout << "No query/insert/delete operations during warm-up." << std::endl;
    
    // Start background threads: scoring (queue->predict->heap) + repair (heap->NGFix parallel)
    std::thread scoring_thread_1, scoring_thread_2;
    std::thread repair_thread;
    std::thread periodic_thread;
    if (g_scoring_enabled && g_selection_mode == "predicted" && index->hasHardnessPredictor()) {
        int base_core = HyperParams::repair_cpu_core;
        scoring_thread_1 = std::thread(HardnessScoringThread, index, vecdim, 0, base_core);
        scoring_thread_2 = std::thread(HardnessScoringThread, index, vecdim, 1, base_core >= 0 ? base_core + 1 : -1);
        if (g_repair_enabled && !g_batched_relace)
            repair_thread = std::thread(HardnessRepairThread, index, train_query, train_gt, gt_dim, train_number, vecdim, k);
    } else if (g_trace_enabled && !g_scoring_enabled) {
        scoring_thread_1 = std::thread(TraceDrainThread);
    } else if (g_repair_enabled && !g_batched_relace && (g_selection_mode == "oracle" || g_selection_mode == "random")) {
        repair_thread = std::thread(HardnessRepairThread, index, train_query, train_gt, gt_dim, train_number, vecdim, k);
    } else if (g_repair_enabled && !g_batched_relace) {
        repair_thread = std::thread(ConnectivityEnhancementThread, index, train_query, train_gt, gt_dim, train_number, vecdim, k, ef_search);
    }

    std::thread adaptive_params_thread;
    if (g_cleanup_enabled) adaptive_params_thread = std::thread(AdaptiveParamsThread, index, result_file);
    
    // Warm-up: perform some dummy operations to warm up CPU cache, branch predictor, etc.
    // This helps reduce initial latency spikes
    std::cout << "Warming up system..." << std::endl;
    auto warmup_start = std::chrono::steady_clock::now();
    
    // Perform some dummy searches to warm up the system
    // This helps with CPU cache, branch prediction, memory allocation, etc.
    const size_t warmup_queries = 1000;
    std::cout << "Performing " << warmup_queries << " dummy queries for warm-up..." << std::endl;
    for(size_t i = 0; i < warmup_queries; ++i) {
        size_t query_idx = i % train_number;
        size_t ndc = 0;
        auto results = index->searchKnn(train_query + query_idx * vecdim, k, ef_search, ndc);
        (void)results;  // Suppress unused variable warning
    }
    
    // Wait until the configured warm-up period has passed.
    auto warmup_elapsed = std::chrono::steady_clock::now() - warmup_start;
    auto warmup_remaining = std::chrono::seconds(warmup_seconds) - warmup_elapsed;
    if(warmup_remaining.count() > 0) {
        std::cout << "Waiting " << std::chrono::duration_cast<std::chrono::seconds>(warmup_remaining).count() 
                  << " seconds to complete warm-up..." << std::endl;
        std::this_thread::sleep_for(warmup_remaining);
    }
    
    std::cout << "Warm-up phase complete. Starting actual test..." << std::endl;
    std::cout << std::endl;
    index->ResetNodeLockWaitHistograms();
    index->ResetMaintenanceBusySeconds();
    scoring_busy_ns.store(0, std::memory_order_relaxed);
    repair_acquisition_busy_ns.store(0, std::memory_order_relaxed);
    
    // Build shuffled query order for schedule-based selection (done once, read-only in threads)
    std::cout << "=== Building shuffled query schedule ===" << std::endl;
    g_shuffled_queries.resize(train_number);
    std::iota(g_shuffled_queries.begin(), g_shuffled_queries.end(), 0);
    { std::mt19937 srng(g_seed); std::shuffle(g_shuffled_queries.begin(), g_shuffled_queries.end(), srng); }
    g_queries_minute1 = std::min((size_t)60000, train_number);
    {
        size_t remaining     = train_number > g_queries_minute1 ? train_number - g_queries_minute1 : 0;
        size_t remaining_min = duration_minutes > 1 ? duration_minutes - 1 : 1;
        g_new_per_minute     = (remaining + remaining_min - 1) / remaining_min;  // ceiling div
    }
    g_test_start_time = std::chrono::steady_clock::now();
    std::cout << "  Minute 1 : " << g_queries_minute1 << " fresh queries" << std::endl;
    std::cout << "  Minute 2+: " << g_new_per_minute << " new + "
              << (60000 - std::min((size_t)60000, g_new_per_minute)) << " historical per minute" << std::endl;
    std::cout << std::endl;

    // Start test threads after warm-up
    // FIXED: Create 8 test threads, each with 125 QPS (total 1000 QPS)
    const size_t num_test_threads = g_foreground_threads;
    EvaluateFreshCheckpoint(index, 0, k, ef_search);
    std::vector<std::thread> test_threads;
    for(size_t i = 0; i < num_test_threads; ++i) {
        test_threads.emplace_back(TestThread, index, train_query, train_gt, gt_dim, additional_vectors,
                           train_number, additional_number, vecdim, k, ef_search, i);
    }
    
    if (g_periodic_ngfix) {
        std::string rebuild_csv = result_file;
        auto dot = rebuild_csv.rfind('.');
        if (dot == std::string::npos) rebuild_csv += ".rebuilds.csv";
        else rebuild_csv.insert(dot, ".rebuilds");
        std::cout << "Periodic NGFix rebuild log: " << rebuild_csv << std::endl;
        periodic_thread = std::thread(PeriodicNgfixThread, index, train_query, train_gt, gt_dim,
                                      train_number, vecdim, k, rebuild_csv);
    }
    if (g_batched_relace) {
        std::string batch_csv = result_file;
        auto dot = batch_csv.rfind('.');
        if (dot == std::string::npos) batch_csv += ".batches.csv";
        else batch_csv.insert(dot, ".batches");
        std::cout << "Batched ReLACE log: " << batch_csv << std::endl;
        periodic_thread = std::thread(BatchedRelaceThread, index, train_query, train_gt, gt_dim,
                                      train_number, vecdim, k, batch_csv);
    }

    std::thread stats_thread(StatisticsThread, index, vecdim, k, ef_search, result_file);
    std::string rules_file = result_file;
    auto dot = rules_file.rfind('.');
    if (dot == std::string::npos) rules_file += ".rules.csv";
    else rules_file.insert(dot, ".rules");
    std::thread rule_thread(RuleObserverThread, index, rules_file);
    std::cout << "Rule observation file: " << rules_file << std::endl;
    
    std::cout << "=== Started test threads ===" << std::endl;
    std::cout << "Test will run for " << duration_minutes << " minutes (after 1-minute warm-up)" << std::endl;
    std::cout << std::endl;
    
    // Wait for duration
    std::this_thread::sleep_for(std::chrono::minutes(duration_minutes));
    // Freeze the performance denominator at the end of the offered-load
    // window. Thread shutdown and the optional full-graph correctness scan are
    // validation overhead, not foreground service time.
    const auto measurement_end_time = std::chrono::steady_clock::now();
    const double measured_graph_maintenance_seconds = index->GetMaintenanceBusySeconds();
    const double measured_acquisition_busy_seconds =
        static_cast<double>(repair_acquisition_busy_ns.load(std::memory_order_relaxed)) / 1e9;
    const double measured_scoring_busy_seconds =
        static_cast<double>(scoring_busy_ns.load(std::memory_order_relaxed)) / 1e9;
    
    // Stop test
    std::cout << "\n=== Stopping Test ===" << std::endl;
    stop_test.store(true);

    // Quiesce every foreground/scoring/repair writer before the deterministic
    // shutdown reclamation sweep.  The maintenance window is already excluded
    // from measured service time by measurement_end_time above.
    for(auto& t : test_threads) {
        t.join();
    }
    if (repair_thread.joinable()) repair_thread.join();
    if (periodic_thread.joinable()) periodic_thread.join();
    if (scoring_thread_1.joinable()) scoring_thread_1.join();
    if (scoring_thread_2.joinable()) scoring_thread_2.join();
    
    // Stop pending delete mechanism
    std::cout << "Stopping pending delete mechanism..." << std::endl;
    if (g_cleanup_enabled) index->StopPendingDelete(true);  // Wait for cleanup to complete
    
    // Stop lazy delete mechanism
    std::cout << "Stopping lazy delete mechanism..." << std::endl;
    if (g_cleanup_enabled) index->StopLazyDelete(true);  // Wait for cleanup to complete
    else index->PurgeAllDeletedAdjacency();  // post-window safety validation only
    
    // Get final index state before deleting index
    size_t final_index_size = index->GetLiveCount();
    size_t index_size_increase = final_index_size - initial_index_size;
    
    // StatisticsThread and AdaptiveParamsThread wake every 1s, so these joins
    // complete quickly after stop_test is set.
    stats_thread.join();
    if (rule_thread.joinable()) rule_thread.join();
    if (adaptive_params_thread.joinable()) adaptive_params_thread.join();

    std::vector<size_t> queue_samples;
    {
        std::lock_guard<std::mutex> lock(hardness_queue_mutex);
        queue_samples = trace_queue_samples;
    }
    std::sort(queue_samples.begin(), queue_samples.end());
    auto queue_percentile = [&](double percentile) -> size_t {
        if(queue_samples.empty()) return 0;
        size_t index = static_cast<size_t>((queue_samples.size() - 1) * percentile);
        return queue_samples[std::min(index, queue_samples.size() - 1)];
    };
    const size_t trace_queue_p50 = queue_percentile(0.50);
    const size_t trace_queue_p95 = queue_percentile(0.95);
    const double lifetime_lock_wait_p95_us = index->GetLifetimeNodeLockWaitP95Us();
    const double lifetime_lock_wait_p99_us = index->GetLifetimeNodeLockWaitP99Us();

    if (!g_correctness_file.empty()) {
        auto validation = index->ValidateGraph(next_global_insert_id.load());
        size_t total_graph_mutations = successful_inserts.load() + successful_deletes.load()
            + insert_edges_added_total.load() + repair_edges_added_total.load()
            + pending_edges_removed_total.load();
        std::ofstream correctness(g_correctness_file);
        if (!correctness.is_open()) {
            std::cerr << "ERROR: cannot write correctness file: " << g_correctness_file << std::endl;
            return 3;
        }
        correctness << "dataset,config_id,deleted_vertices_returned,invalid_adjacency_references,premature_id_reuse,degree_bound_violations,deadlocks_stalls,total_graph_mutations,scanned_vertices,scanned_edges,lock_wait_p95_us,lock_wait_p99_us\n"
                    << g_dataset_name << "," << g_config_id << ","
                    << deleted_vertices_returned.load() << ","
                    << validation.invalid_adjacency_references << ","
                    << premature_id_reuse.load() << ","
                    << validation.degree_bound_violations << ","
                    << stalled_measurement_intervals.load() << ","
                    << total_graph_mutations << ","
                    << validation.scanned_vertices << ","
                    << validation.scanned_edges << ","
                    << lifetime_lock_wait_p95_us << ","
                    << lifetime_lock_wait_p99_us << "\n";
        std::cout << "Correctness: deleted_returned=" << deleted_vertices_returned.load()
                  << ", invalid_refs=" << validation.invalid_adjacency_references
                  << ", premature_reuse=" << premature_id_reuse.load()
                  << ", degree_violations=" << validation.degree_bound_violations
                  << ", stalled_intervals=" << stalled_measurement_intervals.load()
                  << ", total_mutations=" << total_graph_mutations << std::endl;
    }
    
    std::cout << "\n=== Test Complete ===" << std::endl;
    std::cout << "Total searches: " << total_searches.load() << std::endl;
    std::cout << "Total inserts (attempted): " << total_inserts.load() << std::endl;
    std::cout << "Successful inserts: " << successful_inserts.load() << std::endl;
    std::cout << "Failed inserts: " << failed_inserts.load() << std::endl;
    std::cout << "Total deletes (attempted): " << total_deletes.load() << std::endl;
    std::cout << "Successful deletes: " << successful_deletes.load() << std::endl;
    std::cout << "Failed deletes: " << failed_deletes.load() << std::endl;
    std::cout << "Final Insert/Delete ratio: " << std::fixed << std::setprecision(2) 
              << (successful_inserts.load() > 0 ? (double)successful_inserts.load() / std::max((size_t)1, successful_deletes.load()) : 0.0) 
              << ":1" << std::endl;
    std::cout << "Initial index size: " << initial_index_size << std::endl;
    std::cout << "Final index size: " << final_index_size << std::endl;
    std::cout << "Index size increase: " << index_size_increase << std::endl;
    std::cout << "Selection candidates: " << g_selection_candidates.load()
              << ", enqueued_for_repair=" << g_selection_enqueued.load()
              << ", repaired=" << repair_queries_total.load()
              << std::endl;

    auto fairness_snapshot = g_fairness_query_stats.snapshot();
    double wall_seconds = std::chrono::duration<double>(
        measurement_end_time - g_test_start_time).count();
    double goodput_qps = wall_seconds > 0.0 ? (double)fairness_snapshot.query_count / wall_seconds : 0.0;
    double maintenance_budget = wall_seconds > 0.0
        ? (measured_graph_maintenance_seconds + measured_scoring_busy_seconds + measured_acquisition_busy_seconds) / wall_seconds : 0.0;
    std::cout << "\n=== Fairness Summary ===" << std::endl;
    std::cout << "Queries: " << fairness_snapshot.query_count
              << ", recall@K=" << std::fixed << std::setprecision(6) << fairness_snapshot.mean_recall
              << ", avg=" << fairness_snapshot.avg_latency_ms
              << " ms, p95=" << fairness_snapshot.p95_latency_ms
              << " ms, p99=" << fairness_snapshot.p99_latency_ms
              << " ms, p99.9=" << fairness_snapshot.p999_latency_ms
              << " ms, goodput=" << goodput_qps
              << " qps, maintenance_budget=" << maintenance_budget
              << " core-s/s" << std::endl;
    if (!g_run_summary_file.empty()) {
        const size_t generated_searches = static_cast<size_t>(
            g_search_qps_total * duration_minutes * 60.0);
        const size_t generated_ops = static_cast<size_t>(
            (g_search_qps_total + g_insert_qps_total + g_delete_qps_total)
            * duration_minutes * 60.0);
        const size_t completed_ops = fairness_snapshot.query_count
            + successful_inserts.load() + successful_deletes.load();
        std::ostringstream notes;
        notes << "relance_runtime;repair_neighbor_source=" << g_repair_neighbor_source
              << ";selection=" << g_selection_mode
              << ";maintenance_mode=" << g_maintenance_mode
              << ";repair_schedule=" << (g_batched_relace ? "batched_relace" : (g_periodic_ngfix ? "periodic_ngfix" : "relace_continuous"))
              << ";rebuild_interval_min=" << g_rebuild_interval_min
              << ";periodic_query_count=" << g_periodic_query_count
              << ";periodic_threads=" << g_periodic_threads
              << ";periodic_efC=" << g_periodic_efC
              << ";delete_policy=" << (g_cleanup_enabled ? "physical_reclamation" : "flag_only")
              << ";id_allocator=monotonic_no_reuse"
              << ";foreground_threads=" << g_foreground_threads
              << ";gt_source=" << (train_gt_path.empty() ? "generated" : "precomputed")
              << ";gt_row_dim=" << gt_dim
              << ";recall_k=" << std::min(k, gt_dim)
              << ";maintenance_timer=thread_cpu"
              << ";generated_searches=" << generated_searches
              << ";completed_searches=" << fairness_snapshot.query_count
              << ";dropped_searches=" << (generated_searches > fairness_snapshot.query_count
                    ? generated_searches - fairness_snapshot.query_count : 0)
              << ";generated_ops=" << generated_ops
              << ";completed_ops=" << completed_ops
              << ";dropped_ops=" << (generated_ops > completed_ops ? generated_ops - completed_ops : 0)
              << ";successful_inserts=" << successful_inserts.load()
              << ";failed_inserts=" << failed_inserts.load()
              << ";successful_deletes=" << successful_deletes.load()
              << ";failed_deletes=" << failed_deletes.load()
              << ";threshold=" << g_score_threshold
              << ";candidates=" << g_selection_candidates.load()
              << ";enqueued=" << g_selection_enqueued.load()
              << ";repaired=" << repair_queries_total.load()
              << ";repair_edges_added=" << repair_edges_added_total.load()
              << ";repair_interval_sec=" << HyperParams::repair_interval_sec
              << ";repair_topk=" << HyperParams::repair_topk
              << ";repair_workers=" << HyperParams::repair_num_threads
              << ";scheduler_budget_ms=" << HyperParams::scheduler_budget_ms
              << ";scoring_busy_seconds=" << measured_scoring_busy_seconds
              << ";repair_acquisition_busy_seconds=" << measured_acquisition_busy_seconds
              << ";trace_queue_p50=" << trace_queue_p50
              << ";trace_queue_p95=" << trace_queue_p95
              << ";trace_queue_max=" << trace_queue_max.load(std::memory_order_relaxed)
              << ";skipped_traces=" << skipped_traces.load(std::memory_order_relaxed)
              << ";lock_wait_p95_us=" << lifetime_lock_wait_p95_us
              << ";lock_wait_p99_us=" << lifetime_lock_wait_p99_us
              << ";max_lazy_delete_backlog=" << index->GetMaxLazyDeleteBacklog()
              << ";max_retired_object_backlog=" << index->GetMaxRetiredObjectBacklog()
              << ";max_pending_node_backlog=" << index->GetMaxPendingNodeBacklog();
        fairness::appendRunSummary(
            g_run_summary_file, g_dataset_name, "ReLACE", g_config_id, g_seed,
            wall_seconds / 3600.0, fairness_snapshot, goodput_qps, maintenance_budget,
            "n/a", g_selection_mode, "selective", notes.str());
    }

    delete index;
    
    // Verify inserts actually happened
    if(g_insert_qps_total > 0.0 && successful_inserts.load() == 0) {
        std::cerr << "\n*** ERROR: No successful inserts occurred! ***" << std::endl;
        std::cerr << "Please check:" << std::endl;
        std::cerr << "1. Index max_elements is large enough" << std::endl;
        std::cerr << "2. Insert operations are not failing silently" << std::endl;
        std::cerr << "3. Additional vectors file is valid: " << additional_vector_path << std::endl;
    } else if(g_insert_qps_total > 0.0 && index_size_increase == 0) {
        std::cerr << "\n*** WARNING: Index size did not increase despite successful inserts! ***" << std::endl;
        std::cerr << "This may indicate an issue with insert verification." << std::endl;
    } else if(g_insert_qps_total > 0.0) {
        std::cout << "\n*** SUCCESS: Inserts verified - index size increased by " << index_size_increase << " points ***" << std::endl;
    } else {
        std::cout << "\nInsert stream disabled; vector set remained fixed for exact-GT evaluation." << std::endl;
    }
    
    std::cout << "Results saved to: " << result_file << std::endl;

    return 0;
}

#ifndef TEST_OURS_RUN_SERVICE
int main(int argc, char* argv[]) {
    return RunRuntimeUpdateService(argc, argv);
}
#endif
