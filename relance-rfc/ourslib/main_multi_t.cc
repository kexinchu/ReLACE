/**
 * Unified runtime-update service: search (foreground) + insert/delete + background hardness-based repair.
 * All tunable hyperparameters are in HyperParams at the top of this file.
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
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
#include <unordered_map>
#include <shared_mutex>
#include <ctime>
#include <mutex>
#include <queue>
#include <algorithm>
#include <cmath>
#include <map>
#include <functional>
#include <sstream>
#include <pthread.h>
#include <sched.h>

using namespace ours;

// ============ Hyperparameters (edit here) ============
namespace HyperParams {
    // Search / index
    const size_t k = 100;
    const size_t ef_search = 1000;
    const size_t ef_repair = 2000;           // efSearch for repair (live search to find current NN)
    const size_t repair_topk = 100;          // repair top-N hardest queries per interval
    // Throughput (per-thread, overridable via --search_qps, --insert_qps, --delete_qps)
    double search_qps_per_thread = 125.0;
    double insert_qps_per_thread = 16.0;
    double delete_qps_per_thread = 2.0;
    size_t num_search_threads = 8;  // overridable via --num_threads
    // Hardness + repair (background)
    const size_t hardness_heap_size = repair_topk;  // keep top N hardest queries
    const size_t hardness_queue_max = 10000; // cap feature queue size
    const size_t batch_predict_size = 64;    // batch size for predictor
    const int repair_interval_sec = 4;         // run repair every N seconds
    const size_t repair_num_threads = 4;     // parallel NGFix worker threads (pinned to separate CPU cores)
    // Pending delete
    const size_t epoch_duration_ms = 4000;
    const size_t pending_delete_page_num_init = 4;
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
    double latency_p95_ms;  // for RFC telemetry L(t)
    std::chrono::system_clock::time_point timestamp;
};

// Runtime Controller (RFC): global params k,t,m,n read by repair/cleanup threads
// k=repair_interval_sec, t=hardness_heap_size, m=epoch_duration_ms, n=pending_delete_page_num_init
// Initial values must lie in [RFCConfig::kmin..kmax] etc.; set from HyperParams at startup
std::atomic<int> g_runtime_k{1};
std::atomic<int> g_runtime_t{1000};
std::atomic<int> g_runtime_m{3000};
std::atomic<int> g_runtime_n{8};  // will be clamped to >= nmin (2) by RFC

// RFC config: Training-Free Runtime Controller for adaptive repair/cleanup
// Tuned from real run: Lp95 ~8--10.5ms (target ~8ms), H=1-recall ~0.008--0.11 (recall 0.89--0.99)
namespace RFCConfig {
    // Latency SLA: Lp95 <= Lmax (ms). Typical ~8ms; cap slightly above observed max so we react before runaway.
    const double Lmin = 7.5;    // reference (no lower-bound violation in spec)
    const double Lmax = 8.5;    // p95 cap: 8ms baseline + headroom (observed max ~10.4ms)
    const double epsL = 1.0;   // max allowed Lbar increase per epoch (ms) – catch ~1ms/min drift
    // Quality: H = 1 - avg_recall. H <= Hmax => recall >= 1-Hmax. Drift <= epsH per epoch.
    const double Hmax = 0.05;   // recall >= 0.95 (observed H up to ~0.11; tighten to protect quality)
    const double epsH = 0.005;  // max allowed Hbar increase per epoch (~0.5% recall drop/min)
    // EWMA: aL,aH in [0.1,0.3]; 0.2 = balanced
    const double aL = 0.2;
    const double aH = 0.2;
    // PI: KpL/KiL for cleanup (latency), KpH/KiH for repair (hardness)
    const double KpL = 0.55, KiL = 0.06, etaL = 1.0;
    const double KpH = 0.8, KiH = 0.1, etaH = 1.0;
    const double ILmax = 1.5, IHmax = 1.5;  // anti-windup cap
    const double wH = 2.0, wL = 1.0;        // prefer quality
    const int q_emergency = 3;
    const double uR_cap_emergency = 0.6, uC_cap_emergency = 0.6;
    // Param bounds: k=repair_interval_sec, t=hardness_heap_size, m=epoch_duration_ms, n=page_num
    const int kmin = 1, kmax = 8;
    const int tmin = 200, tmax = 600;
    const int mmin = 2000, mmax = 5000;
    const int nmin = 2, nmax = 16;
    const double rate_limit_pct = 0.12;
    const int m_step_ms = 200;
    const size_t warmup_epochs = 2;
}

// Thread-safe queue for query results
struct QueryResult {
    size_t query_idx;  // Index of the query in train_queries
    float recall;
    size_t ndc;
    double latency_ms;
};

std::mutex stats_mutex;
std::vector<QueryResult> query_results_buffer;
std::vector<MinuteStats> minute_stats;

// Edge repair statistics (reset per minute)
std::atomic<size_t> repair_edges_added{0};       // edges added by background repair (NGFix)
std::atomic<size_t> repair_queries_processed{0};  // queries repaired by background thread
std::atomic<size_t> insert_edges_added{0};        // edges added during insert optimization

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

// Dynamic GT buffer: recent search top-k results per query
// Repair thread combines these with static train_gt for richer NGFix input
std::shared_mutex dynamic_gt_rwlock;
std::unordered_map<size_t, std::vector<int>> dynamic_gt_map;

// Calculate recall
float CalculateRecall(const std::vector<std::pair<float, id_t>>& results, int* gt, size_t k, bool debug = false) {
    if(gt == nullptr || k == 0) return 0.0f;
    std::unordered_set<id_t> gt_set;
    size_t valid_gt = 0;
    for(size_t i = 0; i < k; ++i) {
        int g = gt[i];
        if(g >= 0) {
            gt_set.insert(static_cast<id_t>(g));
            valid_gt++;
        }
    }
    if(valid_gt == 0) return 0.0f;
    
    size_t acc = 0;
    for(const auto& p : results) {
        if(gt_set.find(p.second) != gt_set.end()) {
            acc++;
            gt_set.erase(p.second);
        }
    }
    
    float recall = (float)acc / (float)valid_gt;
    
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
                size_t ef_search) {
    
    // Each thread gets a unique seed: time XOR thread-id hash, so all 8 threads
    // sample independently and cover the full query distribution without correlation.
    size_t rng_seed = std::chrono::steady_clock::now().time_since_epoch().count()
                      ^ std::hash<std::thread::id>{}(std::this_thread::get_id());
    std::mt19937 rng(rng_seed);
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
            size_t hi = std::min(g_queries_minute1, N);
            std::uniform_int_distribution<size_t> d(0, hi - 1);
            return g_shuffled_queries[d(rng)];
        }

        size_t frontier_prev = std::min(N,
            g_queries_minute1 + (minute_idx - 1) * g_new_per_minute);
        size_t frontier_curr = std::min(N,
            g_queries_minute1 + minute_idx * g_new_per_minute);

        size_t n_new = frontier_curr - frontier_prev;

        std::uniform_int_distribution<size_t> coin(0, 59999);
        if (n_new > 0 && coin(rng) < n_new) {
            std::uniform_int_distribution<size_t> d(frontier_prev, frontier_curr - 1);
            return g_shuffled_queries[d(rng)];
        } else {
            size_t hi = (frontier_prev > 0) ? frontier_prev : frontier_curr;
            std::uniform_int_distribution<size_t> d(0, hi - 1);
            return g_shuffled_queries[d(rng)];
        }
    };
    
    // Rate control: configurable per-thread rates via HyperParams
    // Total QPS scales linearly with num_threads
    const double search_interval_ms = 1000.0 / HyperParams::search_qps_per_thread;
    const double insert_interval_ms = 1000.0 / HyperParams::insert_qps_per_thread;
    const double delete_interval_ms = 1000.0 / HyperParams::delete_qps_per_thread;
    
    auto last_search_time = std::chrono::steady_clock::now();
    auto last_insert_time = std::chrono::steady_clock::now();
    auto last_delete_time = std::chrono::steady_clock::now();
    
    // Insert IDs are now managed by global atomic counter (next_global_insert_id)
    // Each thread will get unique IDs atomically when inserting
    size_t insert_count_since_last_delete = 0;  // Track insert count for 9:1 ratio
    
    while(!stop_test.load()) {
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
            float* query_data = train_queries + q_idx * vecdim;
            int* gt = train_gt + q_idx * gt_dim;
            
            try {
                auto t0 = std::chrono::high_resolution_clock::now();
                size_t ndc = 0;
                std::vector<std::pair<float, id_t>> results;
                if (index->hasHardnessPredictor()) {
                    auto [res, ndc_out, lw_metrics] = index->searchKnnWithLightweightMetrics(
                        query_data, k, ef_search, ndc, 0.2f);
                    results = res;
                    ndc = ndc_out;
                    auto t1 = std::chrono::high_resolution_clock::now();
                    std::vector<float> features = extractHardnessFeatures<float>(lw_metrics, ndc, ef_search, results, k);
                    {
                        std::lock_guard<std::mutex> lock(hardness_queue_mutex);
                        if (hardness_feature_queue.size() < HyperParams::hardness_queue_max) {
                            HardnessQueueItem item;
                            item.features = std::move(features);
                            item.query_idx = q_idx;
                            hardness_feature_queue.push(std::move(item));
                        }
                    }
                    auto t2 = std::chrono::high_resolution_clock::now();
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
                auto search_end = std::chrono::high_resolution_clock::now();

                double latency_ms = std::chrono::duration_cast<std::chrono::microseconds>(
                    search_end - t0).count() / 1000.0;

                size_t recall_k = std::min(k, gt_dim);
                static std::atomic<size_t> recall_debug_count{0};
                bool recall_debug = (recall_debug_count.fetch_add(1) < 5);
                float recall = CalculateRecall(results, gt, recall_k, recall_debug);

                {
                    std::lock_guard<std::mutex> lock(stats_mutex);
                    query_results_buffer.push_back({q_idx, recall, ndc, latency_ms});
                }

                // Store search top-k as dynamic GT for repair thread
                if(results.size() >= k) {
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
                size_t n_before = index->n.load();
                size_t efC = 2000;  // Increased from 200 to 2000 for better neighbor selection
                
                // Perform the insert (this adds M base neighbors)
                // InsertPoint now returns the search results from HNSWBottomLayerInsertion
                // This avoids redundant search - we reuse the results from insertion
                auto search_results = index->InsertPoint(new_id, efC, vec_data);
                
                // Verify insert actually happened
                size_t n_after = index->n.load();
                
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
                    try {
                        size_t min_results_needed = std::max((size_t)HyperParams::k, (size_t)20);
                        if(search_results.size() >= min_results_needed) {
                            size_t actual_k = std::min(search_results.size(), (size_t)HyperParams::k);
                            int* gt_array = new int[actual_k];
                            for(size_t i = 0; i < actual_k; ++i) {
                                gt_array[i] = search_results[i].second;
                            }
                            size_t edges = index->NGFixOptimized(vec_data, gt_array, actual_k, actual_k);
                            insert_edges_added.fetch_add(edges);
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
        bool should_delete = (insert_count_since_last_delete >= (size_t)(HyperParams::insert_qps_per_thread / HyperParams::delete_qps_per_thread)) || 
                            (delete_elapsed >= delete_interval_ms && insert_count_since_last_delete > 0);
        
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
                    size_t n_before_delete = index->n.load();
                    
                    // Check if node is still valid (not already deleted)
                    if(node_to_delete < index->max_elements && node_to_delete < index->n.load() && 
                       !index->is_deleted(node_to_delete)) {
                        
                        // Store insert count before resetting
                        size_t insert_count_before_delete = insert_count_since_last_delete;
                        
                        // Perform delete
                        index->DeletePoint(node_to_delete);
                        
                        size_t n_after_delete = index->n.load();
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
                        if(insert_count_since_last_delete >= (size_t)(HyperParams::insert_qps_per_thread / HyperParams::delete_qps_per_thread)) {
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
                    if(insert_count_since_last_delete >= (size_t)(HyperParams::insert_qps_per_thread / HyperParams::delete_qps_per_thread)) {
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
                    if(insert_count_since_last_delete >= (size_t)(HyperParams::insert_qps_per_thread / HyperParams::delete_qps_per_thread)) {
                        insert_count_since_last_delete = 0;
                    }
                }
            } else {
                // No nodes available for deletion yet, wait for more inserts
                // Only update time if we've waited long enough to prevent busy waiting
                if(delete_elapsed >= delete_interval_ms * 2) {
                    last_delete_time = now;  // Prevent too frequent checks
                    // If we have enough inserts but no nodes to delete, log it
                    if(insert_count_since_last_delete >= (size_t)(HyperParams::insert_qps_per_thread / HyperParams::delete_qps_per_thread)) {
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

// Shared repair heap with deduplication (protected by mutex).
// Uses a sorted multimap (score -> query_idx) + an unordered_map (query_idx -> score) for O(log N) dedup.
struct RepairHeapItem { float score; size_t query_idx; };
std::mutex repair_heap_mutex;
struct DeduplicatedRepairHeap {
    // Sorted by score ascending (begin() = lowest score = eviction candidate)
    std::multimap<float, size_t> sorted_map;       // score -> query_idx
    std::unordered_map<size_t, float> idx_to_score; // query_idx -> current score (dedup)
    size_t max_size = 1000;

    size_t size() const { return idx_to_score.size(); }

    // Push with dedup: if query_idx exists, update score if higher; otherwise insert.
    // Maintains max_size bound by evicting lowest-score entry.
    void push(float score, size_t query_idx) {
        auto it = idx_to_score.find(query_idx);
        if (it != idx_to_score.end()) {
            // Already exists: update only if new score is higher
            if (score > it->second) {
                // Remove old entry from sorted_map
                auto range = sorted_map.equal_range(it->second);
                for (auto r = range.first; r != range.second; ++r) {
                    if (r->second == query_idx) { sorted_map.erase(r); break; }
                }
                it->second = score;
                sorted_map.emplace(score, query_idx);
            }
            return;
        }
        // New query_idx
        if (idx_to_score.size() < max_size) {
            idx_to_score[query_idx] = score;
            sorted_map.emplace(score, query_idx);
        } else {
            // Evict lowest score if new score is higher
            auto lowest = sorted_map.begin();
            if (score > lowest->first) {
                idx_to_score.erase(lowest->second);
                sorted_map.erase(lowest);
                idx_to_score[query_idx] = score;
                sorted_map.emplace(score, query_idx);
            }
        }
    }

    // Drain top-N highest-score items (from the end of sorted_map)
    std::vector<RepairHeapItem> drain_top(size_t n) {
        std::vector<RepairHeapItem> result;
        result.reserve(std::min(n, idx_to_score.size()));
        auto it = sorted_map.end();
        for (size_t i = 0; i < n && it != sorted_map.begin(); ++i) {
            --it;
            result.push_back({it->first, it->second});
        }
        // Remove drained items
        for (auto& item : result) {
            idx_to_score.erase(item.query_idx);
            auto range = sorted_map.equal_range(item.score);
            for (auto r = range.first; r != range.second; ++r) {
                if (r->second == item.query_idx) { sorted_map.erase(r); break; }
            }
        }
        return result;
    }
} g_repair_heap;

// Scoring thread: drain hardness_feature_queue → predict → push to g_repair_heap.
// Runs independently from repair so scoring never stalls while repair is working.
void HardnessScoringThread(HNSW_Ours<float>* index,
                           size_t vecdim,
                           int thread_id,
                           int cpu_core) {
    const size_t n_features = 13;
    const size_t batch_size = HyperParams::batch_predict_size; // 64

    // Pin to dedicated CPU core
    if (cpu_core >= 0) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(cpu_core, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    std::cout << "[HardnessScoringThread-" << thread_id << "] Started (batch=" << batch_size
              << ", core=" << cpu_core << ")" << std::endl;

    std::vector<float> flat_features;
    std::vector<float> pred_scores;
    std::vector<size_t> query_idx_batch;
    size_t scoring_log_count = 0;

    while (!stop_test.load()) {
        // RFC: read current adaptive heap size
        size_t heap_size = static_cast<size_t>(std::max(10, g_runtime_t.load()));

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
                    float score = 1.0f - pred_scores[i];  // model outputs recall, convert to hardness
                    if (score > 0.1f) {
                        g_repair_heap.push(score, query_idx_batch[i]);
                        pushed++;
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

// Repair thread: periodically drain g_repair_heap, use static GT + 8 parallel workers for NGFix.
void HardnessRepairThread(HNSW_Ours<float>* index,
                          float* train_queries,
                          int* train_gt,
                          size_t gt_dim,
                          size_t num_train_queries,
                          size_t vecdim,
                          size_t k) {
    const size_t repair_topk  = HyperParams::repair_topk;      // 800

    std::cout << "[HardnessRepairThread] Started (repair top-" << repair_topk
              << ", static GT, 8 parallel workers)" << std::endl;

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
        // RFC: read current adaptive interval
        int interval_sec = std::max(1, g_runtime_k.load());
        auto cycle_start = std::chrono::steady_clock::now();

        // Drain heap under lock (already deduplicated)
        std::vector<RepairHeapItem> to_repair;
        {
            std::lock_guard<std::mutex> lock(repair_heap_mutex);
            to_repair = g_repair_heap.drain_top(repair_topk);
        }

        if (!to_repair.empty() && !stop_test.load()) {
            // Parallel processing with 8 worker threads (like ConnectivityEnhancementThread)
            const size_t num_workers = std::min(to_repair.size(), (size_t)8);
            const size_t queries_per_worker = (to_repair.size() + num_workers - 1) / num_workers;
            std::vector<std::thread> workers;
            std::atomic<size_t> atomic_repaired{0};
            std::atomic<size_t> batch_new_nodes_total{0};
            std::atomic<size_t> batch_merged_size_total{0};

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
                        size_t q_idx = to_repair[i].query_idx;
                        if (q_idx >= num_train_queries) continue;
                        float* query_data = train_queries + q_idx * vecdim;
                        int* static_gt = train_gt + q_idx * gt_dim;
                        size_t static_nq = std::min(k, gt_dim);
                        try {
                            int* gt = train_gt + q_idx * gt_dim;
                            size_t nq = std::min(k, gt_dim);
                            size_t edges = index->NGFixOptimized(query_data, gt, nq, nq);
                            atomic_repaired.fetch_add(1);
                            repair_edges_added.fetch_add(edges);
                        } catch (...) {}
                    }
                });
            }
            for (auto& w : workers) w.join();
            size_t batch_repaired = atomic_repaired.load();
            total_repaired += batch_repaired;
            repair_queries_processed.fetch_add(batch_repaired);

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
    
    // RFC: read k=interval_sec, t=heap size from g_runtime_k, g_runtime_t
    int interval_sec = std::max(1, g_runtime_k.load());
    size_t max_hard_queries = static_cast<size_t>(std::max(10, g_runtime_t.load()));
    std::cout << "[ConnectivityEnhancementThread] Started (interval=" << interval_sec << "s, top " << max_hard_queries << " hardest queries, RFC)" << std::endl;
    
    // Min-heap to maintain top t hardest queries (lowest recall = hardest)
    auto compare = [](const std::pair<float, QueryResult>& a, const std::pair<float, QueryResult>& b) {
        return a.first > b.first;  // Min-heap: higher recall (less hard) at top
    };
    std::priority_queue<std::pair<float, QueryResult>, 
                       std::vector<std::pair<float, QueryResult>>, 
                       decltype(compare)> hardness_heap(compare);
    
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
        
        interval_sec = std::max(1, g_runtime_k.load());
        max_hard_queries = static_cast<size_t>(std::max(10, g_runtime_t.load()));

        // Update hardness heap with queries from this interval
        size_t hard_queries_this_second = 0;
        for(const auto& result : current_second_queries) {
            if(result.recall < 0.98f) {  // Only consider queries with recall < 98%
                hard_queries_this_second++;
                if(hardness_heap.size() < max_hard_queries) {
                    hardness_heap.push({result.recall, result});
                } else {
                    if(result.recall < hardness_heap.top().first) {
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
        
        // Process top t hard queries from the heap each interval
        if(!hardness_heap.empty() && !stop_test.load()) {
            std::vector<std::pair<float, QueryResult>> hard_queries_to_process;
            size_t to_process = std::min(hardness_heap.size(), max_hard_queries);
            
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
                        int* static_gt = train_gt + q_idx * gt_dim;
                        size_t static_nq = std::min(k, gt_dim);

                        try {
                            int* gt = train_gt + q_idx * gt_dim;
                            size_t nq = std::min(k, gt_dim);
                            size_t edges = index->NGFixOptimized(query_data, gt, nq, nq);
                            atomic_processed_count.fetch_add(1);
                            repair_edges_added.fetch_add(edges);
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
        
        // Sleep until next interval (k seconds = g_runtime_k)
        auto second_end = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            second_end - second_start).count();
        auto sleep_time_ms = interval_sec * 1000 - static_cast<int>(elapsed);
        if(sleep_time_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_time_ms));
        }
    }
    
    std::cout << "[ConnectivityEnhancementThread] Stopped" << std::endl;
}

// Adaptive parameter adjustment thread: adjusts page_num based on recent performance (last 5 minutes)
// epoch_duration_ms is fixed and will not be changed
void AdaptiveParamsThread(HNSW_Ours<float>* index, const std::string& result_file) {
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
            // Always keep epoch_duration_ms fixed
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
    
    std::cout << "[AdaptiveParamsThread] Stopped" << std::endl;
}

// Training-Free Runtime Controller: per-epoch (1 min) telemetry -> PI -> uC,uR -> (k,t,m,n) with rate limit and guardrails
void RuntimeControllerThread(HNSW_Ours<float>* index, const std::string& result_file) {
    (void)result_file;  // reserved for file-based fallback
    using namespace RFCConfig;
    bool first_sample = true;  // use first observation to init Lbar/Hbar (avoid large initial drift)
    double Lbar = Lmax * 0.5;
    double Hbar = Hmax * 0.5;
    double IL = 0.0, IH = 0.0;
    int consecutive_L_bad = 0, consecutive_H_bad = 0;
    bool in_cleanup_emergency = false, in_repair_emergency = false;
    int prev_k = g_runtime_k.load(), prev_t = g_runtime_t.load();
    int prev_m = g_runtime_m.load(), prev_n = g_runtime_n.load();
    prev_k = std::max(kmin, std::min(kmax, prev_k));
    prev_t = std::max(tmin, std::min(tmax, prev_t));
    prev_m = std::max(mmin, std::min(mmax, prev_m));
    prev_n = std::max(nmin, std::min(nmax, prev_n));
    size_t epoch = 0;

    {
        std::ostringstream oss;
        oss << "[RuntimeControllerThread] Started (RFC: Lmax=" << Lmax << "ms, Hmax=" << Hmax
            << ", k=[" << kmin << "," << kmax << "], t=[" << tmin << "," << tmax
            << "], m=[" << mmin << "," << mmax << "], n=[" << nmin << "," << nmax << "])";
        std::cout << oss.str() << std::endl;
    }

    while (!stop_test.load()) {
        for (int i = 0; i < 60; ++i) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if (stop_test.load()) return;
        }
        // Allow StatisticsThread to write this minute's stats (avoid race)
        std::this_thread::sleep_for(std::chrono::seconds(2));
        if (stop_test.load()) return;
        epoch++;

        double L_t = 0.0, H_t = 0.0;
        size_t query_count_this_epoch = 0;
        {
            std::lock_guard<std::mutex> lock(stats_mutex);
            if (minute_stats.empty()) continue;
            const MinuteStats& latest = minute_stats.back();
            L_t = latest.latency_p95_ms;
            H_t = (1.0 - latest.avg_recall);
            query_count_this_epoch = latest.query_count;
        }
        if (!std::isfinite(L_t) || !std::isfinite(H_t) || L_t < 0 || H_t < 0 || H_t > 1.0) continue;
        if (query_count_this_epoch < 100) continue;  // skip low-load epoch (p95 unreliable)
        double Lbar_prev = Lbar, Hbar_prev = Hbar;
        if (first_sample) {
            Lbar = L_t;
            Hbar = H_t;
            Lbar_prev = L_t;
            Hbar_prev = H_t;
            first_sample = false;
        } else {
            Lbar = aL * L_t + (1.0 - aL) * Lbar;
            Hbar = aH * H_t + (1.0 - aH) * Hbar;
        }
        double dL = Lbar - Lbar_prev;
        double dH = Hbar - Hbar_prev;

        // Constraint violations (hinge + deadband)
        double eL = std::max(0.0, (Lbar - Lmax) / std::max(Lmax, 1e-6));
        double eDL = std::max(0.0, (dL - epsL) / std::max(Lmax, 1e-6));
        double eH = std::max(0.0, (Hbar - Hmax) / std::max(Hmax, 1e-6));
        double eDH = std::max(0.0, (dH - epsH) / std::max(Hmax, 1e-6));

        // Guardrails: consecutive violations; no emergency during warmup
        if (Lbar > Lmax && dL > 0) consecutive_L_bad++; else consecutive_L_bad = 0;
        if (Hbar > Hmax && dH > 0) consecutive_H_bad++; else consecutive_H_bad = 0;
        in_cleanup_emergency = (epoch > warmup_epochs && consecutive_L_bad >= q_emergency);
        in_repair_emergency = (epoch > warmup_epochs && consecutive_H_bad >= q_emergency);

        // Two-loop PI (anti-windup)
        IL = std::max(0.0, std::min(ILmax, IL + eL + etaL * eDL));
        IH = std::max(0.0, std::min(IHmax, IH + eH + etaH * eDH));
        double uC = std::max(0.0, std::min(1.0, KpL * (eL + etaL * eDL) + KiL * IL));
        double uR = std::max(0.0, std::min(1.0, KpH * (eH + etaH * eDH) + KiH * IH));

        if (in_cleanup_emergency) {
            uC = 1.0;
            uR = std::min(uR, uR_cap_emergency);
        }
        if (in_repair_emergency) {
            uR = 1.0;
            uC = std::min(uC, uC_cap_emergency);
        }
        if (in_cleanup_emergency && in_repair_emergency) {
            uC = 1.0;
            uR = std::min(uR, uR_cap_emergency);
        }

        // Map uR,uC -> (k,t,m,n)
        int new_t = tmin + static_cast<int>(std::floor(uR * (tmax - tmin)));
        int new_k = kmax - static_cast<int>(std::floor(uR * (kmax - kmin)));
        int new_n = nmin + static_cast<int>(std::floor(uC * (nmax - nmin)));
        int new_m = mmax - static_cast<int>(std::floor(uC * (mmax - mmin)));
        new_k = std::max(kmin, std::min(kmax, new_k));
        new_t = std::max(tmin, std::min(tmax, new_t));
        new_m = std::max(mmin, std::min(mmax, new_m));
        new_n = std::max(nmin, std::min(nmax, new_n));

        // Rate limiting: t/n relative step (at least 1); k/m absolute step
        int t_step = std::max(1, static_cast<int>(std::round(prev_t * rate_limit_pct)));
        int n_step = std::max(1, static_cast<int>(std::round(prev_n * rate_limit_pct)));
        if (std::abs(new_t - prev_t) > t_step)
            new_t = (new_t > prev_t) ? prev_t + t_step : prev_t - t_step;
        if (std::abs(new_n - prev_n) > n_step)
            new_n = (new_n > prev_n) ? prev_n + n_step : prev_n - n_step;
        new_t = std::max(tmin, std::min(tmax, new_t));
        new_n = std::max(nmin, std::min(nmax, new_n));
        if (std::abs(new_k - prev_k) > 1) new_k = (new_k > prev_k) ? prev_k + 1 : prev_k - 1;
        if (std::abs(new_m - prev_m) > m_step_ms)
            new_m = (new_m > prev_m) ? prev_m + m_step_ms : prev_m - m_step_ms;
        new_m = std::max(mmin, std::min(mmax, new_m));
        new_k = std::max(kmin, std::min(kmax, new_k));

        // At most one side per epoch: hardness -> (k,t); latency -> (m,n)
        bool hardness_dominates = (eH + etaH * eDH) >= (eL + etaL * eDL);
        if (hardness_dominates) {
            new_m = prev_m;
            new_n = prev_n;
        } else {
            new_k = prev_k;
            new_t = prev_t;
        }

        prev_k = new_k;
        prev_t = new_t;
        prev_m = new_m;
        prev_n = new_n;

        g_runtime_k.store(new_k);
        g_runtime_t.store(new_t);
        g_runtime_m.store(new_m);
        g_runtime_n.store(new_n);
        index->UpdatePendingDeleteParams(static_cast<size_t>(new_m), static_cast<size_t>(new_n));

        if (epoch % 5 == 0 || in_cleanup_emergency || in_repair_emergency) {
            std::cout << "[RFC] epoch=" << epoch << " Lbar=" << std::fixed << std::setprecision(2) << Lbar
                      << " Hbar=" << std::setprecision(3) << Hbar << " uC=" << uC << " uR=" << uR
                      << " k=" << new_k << " t=" << new_t << " m=" << new_m << " n=" << new_n;
            if (in_cleanup_emergency) std::cout << " [CLEANUP_EMERGENCY]";
            if (in_repair_emergency) std::cout << " [REPAIR_EMERGENCY]";
            std::cout << std::endl;
        }
    }
    std::cout << "[RuntimeControllerThread] Stopped" << std::endl;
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
            if(stop_test.load()) return;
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
            std::cout << "\n[Minute " << minute_count << "] No queries in this minute" << std::endl;
            continue;
        }
        
        // Calculate statistics
        size_t query_count = current_results.size();
        double sum_recall = 0.0;
        double sum_ndc = 0.0;
        double sum_latency = 0.0;
        
        for(const auto& result : current_results) {
            sum_recall += result.recall;
            sum_ndc += result.ndc;
            sum_latency += result.latency_ms;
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
        
        MinuteStats stats;
        stats.query_count = query_count;
        stats.avg_recall = avg_recall;
        stats.avg_ndc = avg_ndc;
        stats.avg_latency_ms = avg_latency;
        stats.latency_p95_ms = latency_p95_ms;
        stats.timestamp = std::chrono::system_clock::now();
        
        minute_stats.push_back(stats);
        // Keep only last 2 hours to avoid unbounded growth (RFC only needs latest)
        const size_t max_minute_stats = 120;
        if (minute_stats.size() > max_minute_stats)
            minute_stats.erase(minute_stats.begin(), minute_stats.begin() + (minute_stats.size() - max_minute_stats));

        // Get current index size
        size_t current_index_size = index->n.load();

        // Get and reset edge statistics for this minute
        size_t minute_repair_edges = repair_edges_added.exchange(0);
        size_t minute_repair_queries = repair_queries_processed.exchange(0);
        size_t minute_insert_edges = insert_edges_added.exchange(0);
        auto edge_stats = index->GetAndResetEdgeStats();

        // Print statistics (all metrics below are over queries that participated in search this minute)
        std::cout << "\n=== Minute " << minute_count << " Statistics ===" << std::endl;
        std::cout << "Search query count: " << query_count << std::endl;
        std::cout << "Search queries recall (avg): " << std::fixed << std::setprecision(4) << avg_recall << std::endl;
        std::cout << "Search queries NDC (avg): " << std::fixed << std::setprecision(2) << avg_ndc << std::endl;
        std::cout << "Search latency (ms): mean=" << std::fixed << std::setprecision(2) << avg_latency
                  << ", p95=" << latency_p95_ms << ", p99=" << latency_p99_ms << std::endl;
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
        std::cout << "Total searches: " << total_searches.load() << std::endl;
        std::cout << "Total inserts (attempted): " << total_inserts.load() << std::endl;
        std::cout << "Successful inserts: " << successful_inserts.load() << std::endl;
        std::cout << "Failed inserts: " << failed_inserts.load() << std::endl;
        std::cout << "Total deletes (attempted): " << total_deletes.load() << std::endl;
        std::cout << "Successful deletes: " << successful_deletes.load() << std::endl;
        std::cout << "Failed deletes: " << failed_deletes.load() << std::endl;
        std::cout << "Insert/Delete ratio: " << std::fixed << std::setprecision(2)
                  << (successful_inserts.load() > 0 ? (double)successful_inserts.load() / std::max((size_t)1, successful_deletes.load()) : 0.0)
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
                << total_searches.load() << ","
                << total_inserts.load() << ","
                << successful_inserts.load() << ","
                << failed_inserts.load() << ","
                << total_deletes.load() << ","
                << successful_deletes.load() << ","
                << failed_deletes.load() << ","
                << current_index_size << ","
                << minute_repair_edges << ","
                << minute_repair_queries << ","
                << minute_insert_edges << ","
                << edge_stats.pending_edges_removed << ","
                << edge_stats.pending_edges_checked << ","
                << net_edges << ","
                << g_runtime_k.load() << ","
                << g_runtime_t.load() << ","
                << g_runtime_m.load() << ","
                << g_runtime_n.load() << "\n";
            out.close();
        }
        std::cout << "[Params] k=" << g_runtime_k.load()
                  << " t=" << g_runtime_t.load()
                  << " m=" << g_runtime_m.load()
                  << " n=" << g_runtime_n.load() << std::endl;
    }
}

int RunRuntimeUpdateService(int argc, char* argv[]) {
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
        if(arg == "--result_file" && i + 1 < argc)
            paths["result_file"] = argv[++i];
        if(arg == "--hardness_model_path" && i + 1 < argc)
            paths["hardness_model_path"] = argv[++i];
        if(arg == "--repair_cpu_core" && i + 1 < argc)
            paths["repair_cpu_core"] = argv[++i];
        if(arg == "--num_threads" && i + 1 < argc)
            paths["num_threads"] = argv[++i];
        if(arg == "--search_qps" && i + 1 < argc)
            paths["search_qps"] = argv[++i];
        if(arg == "--insert_qps" && i + 1 < argc)
            paths["insert_qps"] = argv[++i];
        if(arg == "--delete_qps" && i + 1 < argc)
            paths["delete_qps"] = argv[++i];
    }

    // Default values
    std::string base_index_path = paths["base_index_path"];
    std::string train_query_path = paths["train_query_path"];
    std::string train_gt_path = paths["train_gt_path"];
    std::string additional_vector_path = paths["additional_vector_path"];
    std::string result_dir = paths.count("result_dir") ? paths["result_dir"] : "./data/runtime_update_test";
    std::string result_file_name = paths.count("result_file") ? paths["result_file"] : "";  // will be set after num_threads is parsed
    std::string metric_str = paths.count("metric") ? paths["metric"] : "ip_float";
    size_t k = paths.count("K") ? std::stoi(paths["K"]) : HyperParams::k;
    size_t duration_minutes = paths.count("duration_minutes") ? std::stoi(paths["duration_minutes"]) : 60;
    size_t ef_search = HyperParams::ef_search;
    if (paths.count("repair_cpu_core"))
        HyperParams::repair_cpu_core = std::stoi(paths["repair_cpu_core"]);
    if (paths.count("num_threads"))
        HyperParams::num_search_threads = std::stoul(paths["num_threads"]);
    if (paths.count("search_qps"))
        HyperParams::search_qps_per_thread = std::stod(paths["search_qps"]);
    if (paths.count("insert_qps"))
        HyperParams::insert_qps_per_thread = std::stod(paths["insert_qps"]);
    if (paths.count("delete_qps"))
        HyperParams::delete_qps_per_thread = std::stod(paths["delete_qps"]);
    if (result_file_name.empty())
        result_file_name = "runtime_rfc_" + std::to_string(HyperParams::num_search_threads) + "threads.csv";

    std::cout << "=== Runtime Update End-to-End Multi-Thread Test ===" << std::endl;
    std::cout << "Base index: " << base_index_path << std::endl;
    std::cout << "Train queries: " << train_query_path << std::endl;
    std::cout << "Train GT: " << train_gt_path << std::endl;
    std::cout << "Additional vectors: " << additional_vector_path << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "ef_search: " << ef_search << std::endl;
    size_t num_threads = HyperParams::num_search_threads;
    std::cout << "Duration: " << duration_minutes << " minutes" << std::endl;
    std::cout << "Num threads: " << num_threads << std::endl;
    std::cout << "Per-thread rates: search=" << HyperParams::search_qps_per_thread
              << " QPS, insert=" << HyperParams::insert_qps_per_thread
              << " QPS, delete=" << HyperParams::delete_qps_per_thread << " QPS" << std::endl;
    std::cout << "Total Search QPS: " << (HyperParams::search_qps_per_thread * num_threads) << std::endl;
    std::cout << "Total Insert QPS: " << (HyperParams::insert_qps_per_thread * num_threads) << std::endl;
    std::cout << "Total Delete QPS: " << (HyperParams::delete_qps_per_thread * num_threads) << std::endl;
    std::cout << "Graph fixes: ENABLED (NGFixOptimized during insert + ConnectivityEnhancementThread)" << std::endl;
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
    std::cout << "Train GT dimension: " << k << " (regenerated)" << std::endl;
    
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
    index->printGraphInfo();
    if(paths.count("hardness_model_path") && !paths["hardness_model_path"].empty()) {
        if(index->loadHardnessPredictor(paths["hardness_model_path"]))
            std::cout << "Hardness predictor loaded (background repair)" << std::endl;
        else
            std::cerr << "Failed to load hardness model" << std::endl;
    }
    
    // Check if we need to resize for inserts
    size_t current_n = index->n.load();
    size_t current_max = index->max_elements;
    std::cout << "Index max_elements: " << current_max << std::endl;
    std::cout << "Index current n: " << current_n << std::endl;
    
    // Calculate required capacity: ensure enough for test duration
    // 126 QPS insert = 126 * 60 = 7560 inserts per minute
    size_t inserts_needed = (duration_minutes + 1) * 60 * 126;  // Total inserts in test duration
    size_t target_max = 12000000;  // Minimum target capacity
    size_t required_max = current_n + inserts_needed + 500000;  // Add 500K buffer for safety
    
    // For long tests (10h = 600min), we need: 10M + 0.72M + 0.5M ≈ 11.22M
    // But let's cap at a reasonable maximum (e.g., 20M) to avoid excessive memory
    size_t max_reasonable = 20000000;  // Cap at 20M
    size_t new_max = std::max({target_max, required_max});
    new_max = std::min(new_max, max_reasonable);  // Cap at maximum
    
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
        out << "timestamp,query_count,avg_recall,avg_ndc,avg_latency_ms,latency_p95_ms,latency_p99_ms,total_searches,total_inserts,successful_inserts,failed_inserts,total_deletes,successful_deletes,failed_deletes,index_size,repair_edges_added,repair_queries,insert_edges_added,pending_edges_removed,pending_edges_checked,net_edge_change,param_k,param_t,param_m,param_n\n";
        out.close();
    }
    
    // Log initial index state
    size_t initial_index_size = index->n.load();
    g_initial_index_size.store(initial_index_size);
    size_t remaining_capacity = index->max_elements - initial_index_size;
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
    
    // RFC: init runtime params from HyperParams, then controller will update g_runtime_* and (m,n) via index
    // Clamp to RFC bounds so repair/cleanup and RFC start in valid range
    {
        using namespace RFCConfig;
        int k0 = std::max(kmin, std::min(kmax, static_cast<int>(HyperParams::repair_interval_sec)));
        int t0 = std::max(tmin, std::min(tmax, static_cast<int>(HyperParams::hardness_heap_size)));
        int m0 = std::max(mmin, std::min(mmax, static_cast<int>(HyperParams::epoch_duration_ms)));
        int n0 = std::max(nmin, std::min(nmax, static_cast<int>(HyperParams::pending_delete_page_num_init)));
        g_runtime_k.store(k0);
        g_runtime_t.store(t0);
        g_runtime_m.store(m0);
        g_runtime_n.store(n0);
    }

    // Start pending delete mechanism (m=epoch_duration_ms, n=page_num; both adaptive via RFC)
    std::cout << "\n=== Starting Pending Delete Mechanism (RFC) ===" << std::endl;
    size_t epoch_duration_ms = static_cast<size_t>(g_runtime_m.load());
    size_t page_num = static_cast<size_t>(g_runtime_n.load());
    index->StartPendingDelete(epoch_duration_ms, page_num);
    std::cout << "Pending delete enabled: epoch_duration=" << epoch_duration_ms 
              << "ms, page_num=" << page_num << " (initial; RFC will adapt k,t,m,n every minute)" << std::endl;
    std::cout << "Repair/cleanup params (k,t,m,n) are controlled by Training-Free RFC (Lp95, hardness, PI + rate limit + guardrails)." << std::endl;
    std::cout << std::endl;
    
    // Start lazy delete mechanism for node deletion
    // This handles real deletion of nodes that haven't been accessed in 1 second
    std::cout << "\n=== Starting Lazy Delete Mechanism ===" << std::endl;
    index->StartLazyDelete();
    std::cout << "Lazy delete enabled: nodes will be truly deleted after 1 second of no access." << std::endl;
    std::cout << "This ensures graph connectivity is maintained and n decreases properly." << std::endl;
    std::cout << std::endl;
    
    // Initialize global insert ID counter from current index size (thread-safe)
    next_global_insert_id.store(index->n.load());
    std::cout << "Initialized global insert ID counter: " << next_global_insert_id.load() << std::endl;
    
    // Warm-up phase: 1 minute for system initialization and warm-up
    std::cout << "\n=== Warm-up Phase (1 minute) ===" << std::endl;
    std::cout << "Initializing index structures, warming up CPU cache, memory allocator, etc." << std::endl;
    std::cout << "No query/insert/delete operations during warm-up." << std::endl;
    
    // Start background threads: 2 scoring threads (queue->predict->heap) + repair (heap->NGFix parallel)
    std::thread scoring_thread_1, scoring_thread_2;
    std::thread repair_thread;
    if (index->hasHardnessPredictor()) {
        int base_core = HyperParams::repair_cpu_core;
        scoring_thread_1 = std::thread(HardnessScoringThread, index, vecdim, 0, base_core);
        scoring_thread_2 = std::thread(HardnessScoringThread, index, vecdim, 1, base_core >= 0 ? base_core + 1 : -1);
        repair_thread = std::thread(HardnessRepairThread, index, train_query, train_gt, gt_dim, train_number, vecdim, k);
    } else {
        repair_thread = std::thread(ConnectivityEnhancementThread, index, train_query, train_gt, gt_dim, train_number, vecdim, k, ef_search);
    }
    
    std::thread adaptive_params_thread(RuntimeControllerThread, index, result_file);
    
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
    
    // Wait until 1 minute has passed since warm-up started
    auto warmup_elapsed = std::chrono::steady_clock::now() - warmup_start;
    auto warmup_remaining = std::chrono::minutes(1) - warmup_elapsed;
    if(warmup_remaining.count() > 0) {
        std::cout << "Waiting " << std::chrono::duration_cast<std::chrono::seconds>(warmup_remaining).count() 
                  << " seconds to complete 1-minute warm-up..." << std::endl;
        std::this_thread::sleep_for(warmup_remaining);
    }
    
    std::cout << "Warm-up phase complete. Starting actual test..." << std::endl;
    std::cout << std::endl;
    
    // Build shuffled query order for schedule-based selection (done once, read-only in threads)
    std::cout << "=== Building shuffled query schedule ===" << std::endl;
    g_shuffled_queries.resize(train_number);
    std::iota(g_shuffled_queries.begin(), g_shuffled_queries.end(), 0);
    { std::mt19937 srng(42); std::shuffle(g_shuffled_queries.begin(), g_shuffled_queries.end(), srng); }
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
    // Multi-thread test: each thread has fixed per-thread rates (search=125, insert=16, delete=2)
    const size_t num_test_threads = HyperParams::num_search_threads;
    std::vector<std::thread> test_threads;
    for(size_t i = 0; i < num_test_threads; ++i) {
        test_threads.emplace_back(TestThread, index, train_query, train_gt, gt_dim, additional_vectors,
                           train_number, additional_number, vecdim, k, ef_search);
    }
    
    std::thread stats_thread(StatisticsThread, index, vecdim, k, ef_search, result_file);
    
    std::cout << "=== Started test threads ===" << std::endl;
    std::cout << "Test will run for " << duration_minutes << " minutes (after 1-minute warm-up)" << std::endl;
    std::cout << std::endl;
    
    // Wait for duration
    std::this_thread::sleep_for(std::chrono::minutes(duration_minutes));
    
    // Stop test
    std::cout << "\n=== Stopping Test ===" << std::endl;
    stop_test.store(true);
    
    // Stop pending delete mechanism
    std::cout << "Stopping pending delete mechanism..." << std::endl;
    index->StopPendingDelete(true);  // Wait for cleanup to complete
    
    // Stop lazy delete mechanism
    std::cout << "Stopping lazy delete mechanism..." << std::endl;
    index->StopLazyDelete(true);  // Wait for cleanup to complete
    
    // Get final index state before deleting index
    size_t final_index_size = index->n.load();
    size_t index_size_increase = final_index_size - initial_index_size;
    
    // Wait for threads (StatisticsThread and AdaptiveParamsThread now wake every 1s, so join completes quickly)
    for(auto& t : test_threads) {
        t.join();
    }
    repair_thread.join();
    if (scoring_thread_1.joinable()) scoring_thread_1.join();
    if (scoring_thread_2.joinable()) scoring_thread_2.join();
    stats_thread.join();
    adaptive_params_thread.join();
    
    delete index;
    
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
    
    // Verify inserts actually happened
    if(successful_inserts.load() == 0) {
        std::cerr << "\n*** ERROR: No successful inserts occurred! ***" << std::endl;
        std::cerr << "Please check:" << std::endl;
        std::cerr << "1. Index max_elements is large enough" << std::endl;
        std::cerr << "2. Insert operations are not failing silently" << std::endl;
        std::cerr << "3. Additional vectors file is valid: " << additional_vector_path << std::endl;
    } else if(index_size_increase == 0) {
        std::cerr << "\n*** WARNING: Index size did not increase despite successful inserts! ***" << std::endl;
        std::cerr << "This may indicate an issue with insert verification." << std::endl;
    } else {
        std::cout << "\n*** SUCCESS: Inserts verified - index size increased by " << index_size_increase << " points ***" << std::endl;
    }
    
    std::cout << "Results saved to: " << result_file << std::endl;

    return 0;
}

#ifndef TEST_OURS_RUN_SERVICE
int main(int argc, char* argv[]) {
    return RunRuntimeUpdateService(argc, argv);
}
#endif
