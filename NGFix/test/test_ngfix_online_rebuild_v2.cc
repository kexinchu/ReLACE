/**
 * NGFix Online Rebuild Test v2
 *
 * Uses the explicitly supplied GT instead of generating approximate AKNN GT.
 * Queries are assigned SEQUENTIALLY: minute m -> queries [m*60000, (m+1)*60000).
 *
 * Flow:
 *   Phase 0: Optional bulk insert (disabled by the exact-GT frontier runner)
 *   Phase 1 (min 0 ~ rebuild_start): Normal search/insert/delete
 *   Phase 2 (rebuild): NGFix repair
 *   Phase 3 (mode 2 only): Batch process accumulated insert/delete
 *   Phase 4 (post_rebuild): Normal search/insert/delete until 100 min total
 */
#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <iomanip>
#include <sstream>
#include <unordered_set>
#include <unordered_map>
#include <mutex>
#include <queue>
#include <numeric>
#include <algorithm>
#include <cmath>

using namespace ngfixlib;

// ==================== Global control ====================
std::atomic<bool> stop_test{false};
std::atomic<size_t> total_searches{0};
std::atomic<size_t> successful_inserts{0};
std::atomic<size_t> failed_inserts{0};
std::atomic<size_t> successful_deletes{0};
std::atomic<size_t> failed_deletes{0};
fairness::QueryStats g_fairness_query_stats;
std::string g_dataset_name = "unknown";
std::string g_config_id = "default";
std::string g_run_summary_file;
int g_seed = 42;
double g_search_qps_total = 1000.0;
double g_insert_qps_total = 126.0;
double g_delete_qps_total = 14.0;
size_t g_foreground_threads = 8;
std::chrono::steady_clock::time_point g_run_start_time;
std::chrono::steady_clock::time_point g_measurement_end_time;
double g_measured_maintenance_seconds = 0.0;

// Query schedule - sequential
std::atomic<size_t> g_next_query_idx{0};
size_t g_total_queries = 0;  // total queries available in updated GT

// Insert ID allocation
std::atomic<size_t> next_insert_id_global{0};
size_t base_index_size = 0;

// Inserted-node queue for deletion
std::mutex inserted_ids_mutex;
std::queue<id_t> inserted_ids_queue;

// Rebuild status
enum RebuildPhase { PHASE_WAIT, PHASE_DELETE_CLEANUP, PHASE_REMOVE_EDGES,
                    PHASE_NGFIX, PHASE_BATCH_PROCESS, PHASE_DONE };
std::atomic<int> rebuild_phase{PHASE_WAIT};
std::atomic<size_t> rebuild_queries_done{0};
std::atomic<size_t> rebuild_queries_total{0};
std::atomic<bool>   rebuild_finished{false};

// Insert/delete pause control
std::atomic<bool> pause_insert_delete{false};
std::atomic<int64_t> rate_limiter_reset_epoch{0};

// Test mode (1 or 2)
int test_mode = 1;

// ==================== Per-minute stats ====================
struct QueryResult {
    float recall;
    size_t ndc;
    double latency_ms;
};

std::mutex stats_mutex;
std::vector<QueryResult> query_results_buffer;

float CalculateRecall(const std::vector<std::pair<float, id_t>>& results,
                      int* gt, size_t k) {
    std::unordered_set<id_t> gt_set;
    for (size_t i = 0; i < k; ++i) {
        if (gt[i] >= 0) gt_set.insert(gt[i]);
    }
    if (gt_set.empty()) return 0.0f;
    size_t acc = 0;
    for (const auto& p : results) {
        if (gt_set.count(p.second)) { ++acc; gt_set.erase(p.second); }
    }
    return (float)acc / k;
}

size_t CountNGFixEdges(HNSW_NGFix<float>* index) {
    fairness::BusyTimer maintenance_timer(index->maintenance_busy_ns);
    size_t total = 0;
    size_t n = index->n.load();
    for (size_t i = 0; i < n; ++i) {
        auto neighbors = index->Graph[i].get_neighbors();
        total += GET_NGFIX_SZ((uint8_t*)neighbors);
    }
    return total;
}

// ==================== Test thread ====================
void TestThread(HNSW_NGFix<float>* index,
                float* train_query, int* updated_gt, size_t gt_dim,
                float* additional_vectors,
                size_t train_number, size_t add_number,
                size_t vecdim, size_t k, size_t ef_search,
                size_t worker_id) {

    std::seed_seq worker_seed{
        static_cast<uint32_t>(g_seed),
        static_cast<uint32_t>(worker_id),
        static_cast<uint32_t>(0x4e474658u)};
    std::mt19937 rng(worker_seed);
    std::uniform_int_distribution<size_t> vec_dist(0, add_number - 1);

    double search_interval_ms = 1000.0 / (g_search_qps_total / g_foreground_threads);
    double insert_interval_ms = 1000.0 / (g_insert_qps_total / g_foreground_threads);
    double delete_interval_ms = 1000.0 / (g_delete_qps_total / g_foreground_threads);

    auto now = std::chrono::steady_clock::now();
    auto last_search = now, last_insert = now, last_delete = now;
    size_t inserts_since_delete = 0;
    int64_t my_reset_epoch = 0;

    while (!stop_test.load()) {
        now = std::chrono::steady_clock::now();

        // Rate limiter reset (after mode 2 batch processing)
        int64_t cur_epoch = rate_limiter_reset_epoch.load();
        if (cur_epoch > my_reset_epoch) {
            last_insert = now;
            last_delete = now;
            my_reset_epoch = cur_epoch;
        }

        // --- Search (sequential query assignment, wrapped for long fairness runs) ---
        double se = std::chrono::duration<double, std::milli>(now - last_search).count();
        if (se >= search_interval_ms) {
            size_t query_seq = g_next_query_idx.fetch_add(1);
            if (g_total_queries > 0) {
                size_t qi = query_seq % g_total_queries;
                float* qdata = train_query + qi * vecdim;
                int* gt = updated_gt + qi * gt_dim;

                auto t0 = std::chrono::steady_clock::now();
                size_t ndc = 0;
                auto result = index->searchKnn(qdata, k, ef_search, ndc);
                auto t1 = std::chrono::steady_clock::now();

                float recall = CalculateRecall(result, gt, k);
                double lat = std::chrono::duration<double, std::milli>(t1 - t0).count();

                { std::lock_guard<std::mutex> lk(stats_mutex);
                  query_results_buffer.push_back({recall, ndc, lat}); }
                g_fairness_query_stats.add(lat, recall);
                total_searches.fetch_add(1);
            }

            last_search += std::chrono::microseconds((int64_t)(search_interval_ms * 1000));
            if (last_search > now) last_search = now;
        }

        // --- Insert (skip if paused) ---
        if (!pause_insert_delete.load()) {
            double ie = std::chrono::duration<double, std::milli>(now - last_insert).count();
            if (ie >= insert_interval_ms) {
                size_t vec_idx = vec_dist(rng);
                float* vec = additional_vectors + vec_idx * vecdim;
                id_t new_id = next_insert_id_global.fetch_add(1);

                try {
                    index->InsertPoint(new_id, 200, vec);
                    successful_inserts.fetch_add(1);
                    inserts_since_delete++;
                    { std::lock_guard<std::mutex> lk(inserted_ids_mutex);
                      inserted_ids_queue.push(new_id); }
                } catch (...) { failed_inserts.fetch_add(1); }

                last_insert += std::chrono::microseconds((int64_t)(insert_interval_ms * 1000));
                if (last_insert > now) last_insert = now;
            }
        } else {
            last_insert = now;
        }

        // --- Delete (skip if paused, only delete inserted nodes) ---
        if (!pause_insert_delete.load()) {
            double de = std::chrono::duration<double, std::milli>(now - last_delete).count();
            if (de >= delete_interval_ms && inserts_since_delete >= 9) {
                id_t node_del = 0;
                bool has = false;
                { std::lock_guard<std::mutex> lk(inserted_ids_mutex);
                  if (!inserted_ids_queue.empty()) {
                      node_del = inserted_ids_queue.front();
                      inserted_ids_queue.pop();
                      has = true;
                  }
                }
                if (has) {
                    try {
                        if (node_del >= base_index_size && !index->is_deleted(node_del)) {
                            index->DeletePointByFlag(node_del);
                            successful_deletes.fetch_add(1);
                            inserts_since_delete = 0;
                        } else { failed_deletes.fetch_add(1); }
                    } catch (...) { failed_deletes.fetch_add(1); }
                }
                last_delete += std::chrono::microseconds((int64_t)(delete_interval_ms * 1000));
                if (last_delete > now) last_delete = now;
            } else if (de >= delete_interval_ms * 2) {
                last_delete += std::chrono::microseconds((int64_t)(delete_interval_ms * 1000));
                if (last_delete > now) last_delete = now;
                if (inserts_since_delete >= 10) inserts_since_delete = 0;
            }
        } else {
            last_delete = now;
        }

        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// ==================== Rebuild thread ====================
void RebuildThread(HNSW_NGFix<float>* index,
                   float* repair_queries, int* repair_gt, size_t repair_gt_dim,
                   size_t num_repair_queries,
                   float* additional_vectors, size_t add_number,
                   size_t vecdim, size_t k, size_t rebuild_interval_min,
                   size_t repair_efC, size_t num_rebuild_threads) {

    auto start = std::chrono::steady_clock::now();
    size_t rebuild_round = 0;
    while (!stop_test.load()) {
        rebuild_round++;
        auto target = start + std::chrono::minutes(rebuild_interval_min * rebuild_round);
        while (!stop_test.load() && std::chrono::steady_clock::now() < target) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        if (stop_test.load()) return;

    rebuild_finished.store(false);
    auto t_all = std::chrono::steady_clock::now();
    std::cout << "\n>>> [REBUILD] Round " << rebuild_round
              << " (interval=" << rebuild_interval_min << " min)" << std::endl;

    if (test_mode == 2) {
        pause_insert_delete.store(true);
        std::cout << "\n>>> [REBUILD] Mode 2: Insert/delete PAUSED" << std::endl;
    } else {
        std::cout << "\n>>> [REBUILD] Mode 1: Insert/delete continues" << std::endl;
    }

    // Step 1: DeleteAllFlagPointsByNGFix
    rebuild_phase.store(PHASE_DELETE_CLEANUP);
    size_t pending_deletes = index->delete_ids.size();
    std::cout << ">>> [REBUILD] Step 1: DeleteAllFlagPointsByNGFix (" << pending_deletes << " pending)" << std::endl;
    auto t0 = std::chrono::steady_clock::now();
    index->DeleteAllFlagPointsByNGFix(repair_efC, num_rebuild_threads);
    double delete_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << ">>>   Done in " << std::fixed << std::setprecision(1) << delete_sec << "s" << std::endl;

    // Step 2: PartialRemoveEdges(0.2)
    rebuild_phase.store(PHASE_REMOVE_EDGES);
    size_t edges_before = CountNGFixEdges(index);
    std::cout << ">>> [REBUILD] Step 2: PartialRemoveEdges(0.2)  (edges: " << edges_before << ")" << std::endl;
    auto t2 = std::chrono::steady_clock::now();
    index->PartialRemoveEdges(0.2);
    double remove_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    size_t edges_after = CountNGFixEdges(index);
    size_t edges_removed = (edges_before > edges_after) ? edges_before - edges_after : 0;
    std::cout << ">>>   Done in " << remove_sec << "s  (removed " << edges_removed
              << ", remaining " << edges_after << ")" << std::endl;

    // Step 3: NGFix+RFix
    rebuild_phase.store(PHASE_NGFIX);
    rebuild_queries_total.store(num_repair_queries);
    rebuild_queries_done.store(0);
    std::cout << ">>> [REBUILD] Step 3: NGFix+RFix on " << num_repair_queries
              << " queries (" << num_rebuild_threads << " threads)" << std::endl;

    auto t4 = std::chrono::steady_clock::now();
    std::atomic<size_t> next_query_idx{0};

    auto worker = [&]() {
        while (!stop_test.load()) {
            size_t qi = next_query_idx.fetch_add(1);
            if (qi >= num_repair_queries) break;

            float* qdata = repair_queries + qi * vecdim;
            int* gt = repair_gt + qi * repair_gt_dim;
            size_t gt_size = std::min((size_t)repair_gt_dim, (size_t)100);

            index->NGFix(qdata, gt, std::min(gt_size, (size_t)100), std::min(gt_size, (size_t)100), repair_gt_dim);
            if (gt_size >= 5)
                index->RFix(qdata, gt, std::min(gt_size, (size_t)10), repair_efC);
            index->NGFix(qdata, gt, std::min(gt_size, k), std::min(gt_size, k), repair_gt_dim);

            size_t done = rebuild_queries_done.fetch_add(1) + 1;
            if (done % 100000 == 0)
                std::cout << ">>> [REBUILD] Progress: " << done << " / " << num_repair_queries << std::endl;
        }
    };

    std::vector<std::thread> workers;
    for (size_t i = 0; i < num_rebuild_threads; ++i)
        workers.emplace_back(worker);
    for (auto& w : workers) w.join();

    double query_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t4).count();
    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
    size_t edges_final = CountNGFixEdges(index);

    std::cout << "\n>>> [REBUILD] Repair complete!" << std::endl;
    std::cout << ">>>   DeleteAllFlag: " << std::setprecision(1) << delete_sec << "s" << std::endl;
    std::cout << ">>>   RemoveEdges:   " << remove_sec << "s (removed " << edges_removed << ")" << std::endl;
    std::cout << ">>>   QueryRepair:   " << query_sec << "s (" << num_repair_queries << " queries)" << std::endl;
    std::cout << ">>>   Total:         " << total_sec << "s" << std::endl;
    std::cout << ">>>   Edges: " << edges_before << " -> " << edges_after << " -> " << edges_final << std::endl;

    // Mode 2: Batch process
    if (test_mode == 2) {
        rebuild_phase.store(PHASE_BATCH_PROCESS);
        double pause_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_all).count();
        size_t batch_inserts = (size_t)(pause_sec * g_insert_qps_total);
        size_t batch_deletes = (size_t)(pause_sec * g_delete_qps_total);

        std::cout << "\n>>> [BATCH] Pause=" << std::setprecision(1) << pause_sec
                  << "s  Inserts=" << batch_inserts << "  Deletes=" << batch_deletes << std::endl;

        auto tb0 = std::chrono::steady_clock::now();
        std::mt19937 batch_rng(static_cast<uint32_t>(g_seed) ^ 77777u);
        std::uniform_int_distribution<size_t> vec_dist(0, add_number - 1);

        for (size_t i = 0; i < batch_inserts && !stop_test.load(); ++i) {
            float* vec = additional_vectors + vec_dist(batch_rng) * vecdim;
            id_t new_id = next_insert_id_global.fetch_add(1);
            try {
                index->InsertPoint(new_id, 200, vec);
                successful_inserts.fetch_add(1);
                { std::lock_guard<std::mutex> lk(inserted_ids_mutex);
                  inserted_ids_queue.push(new_id); }
            } catch (...) { failed_inserts.fetch_add(1); }
            if ((i + 1) % 100000 == 0)
                std::cout << ">>>   Batch insert: " << (i+1) << " / " << batch_inserts << std::endl;
        }

        size_t batch_del_ok = 0;
        for (size_t i = 0; i < batch_deletes && !stop_test.load(); ++i) {
            id_t del_id = 0;
            bool has = false;
            { std::lock_guard<std::mutex> lk(inserted_ids_mutex);
              if (!inserted_ids_queue.empty()) {
                  del_id = inserted_ids_queue.front();
                  inserted_ids_queue.pop();
                  has = true;
              }
            }
            if (has && del_id >= base_index_size && !index->is_deleted(del_id)) {
                try { index->DeletePointByFlag(del_id); successful_deletes.fetch_add(1); batch_del_ok++; }
                catch (...) { failed_deletes.fetch_add(1); }
            }
        }

        double batch_sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tb0).count();
        std::cout << ">>> [BATCH] Done in " << batch_sec << "s  (inserted "
                  << batch_inserts << ", deleted " << batch_del_ok
                  << ", index n=" << index->n.load() << ")" << std::endl;

        pause_insert_delete.store(false);
        rate_limiter_reset_epoch.fetch_add(1);
        std::cout << ">>> [BATCH] Insert/delete RESUMED" << std::endl;
    }

    rebuild_phase.store(PHASE_DONE);
    rebuild_finished.store(true);
    }
}

// ==================== Statistics thread ====================
void StatisticsThread(HNSW_NGFix<float>* index,
                      const std::string& result_file,
                      size_t total_test_min) {
    size_t minute_count = 0;
    auto test_start = std::chrono::steady_clock::now();

    while (!stop_test.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(60));
        if (stop_test.load()) break;
        minute_count++;

        std::vector<QueryResult> cur;
        { std::lock_guard<std::mutex> lk(stats_mutex);
          cur.swap(query_results_buffer); }

        size_t qc = cur.size();
        if (qc == 0) continue;

        double sum_recall = 0, sum_ndc = 0, sum_lat = 0;
        for (auto& r : cur) { sum_recall += r.recall; sum_ndc += r.ndc; sum_lat += r.latency_ms; }
        double avg_recall = sum_recall / qc, avg_ndc = sum_ndc / qc, avg_latency = sum_lat / qc;

        std::vector<double> lats;
        lats.reserve(qc);
        for (auto& r : cur) lats.push_back(r.latency_ms);
        std::sort(lats.begin(), lats.end());
        auto pct = [&](double p) {
            size_t idx = static_cast<size_t>((qc - 1) * p);
            if (idx >= qc) idx = qc - 1;
            return lats[idx];
        };
        double p50 = pct(0.50), p95 = pct(0.95), p99 = pct(0.99), p999 = pct(0.999);

        int rp = rebuild_phase.load();
        size_t rb_done = rebuild_queries_done.load(), rb_total = rebuild_queries_total.load();
        size_t idx_size = index->n.load();
        size_t queries_consumed = g_next_query_idx.load();

        const char* phase_str = "normal";
        if (rp == PHASE_DELETE_CLEANUP) phase_str = "delete_cleanup";
        else if (rp == PHASE_REMOVE_EDGES) phase_str = "remove_edges";
        else if (rp == PHASE_NGFIX) phase_str = "ngfix_repair";
        else if (rp == PHASE_BATCH_PROCESS) phase_str = "batch_process";
        else if (rp == PHASE_DONE) phase_str = "post_rebuild";

        std::cout << "\n=== Min " << minute_count << " [" << phase_str << "] ==="
                  << "  Q=" << qc << "  recall=" << std::fixed << std::setprecision(4) << avg_recall
                  << "  lat=" << std::setprecision(2) << avg_latency << "ms"
                  << "  ndc=" << std::setprecision(0) << avg_ndc
                  << "  ins=" << successful_inserts.load() << "  del=" << successful_deletes.load()
                  << "  n=" << idx_size
                  << "  queries_used=" << queries_consumed << "/" << g_total_queries;
        if (rp == PHASE_NGFIX)
            std::cout << "  rebuild=" << rb_done << "/" << rb_total;
        std::cout << std::endl;

        // CSV
        std::ofstream out(result_file, std::ios::app);
        if (out.is_open()) {
            out << minute_count << ","
                << qc << ","
                << std::fixed << std::setprecision(6) << avg_recall << ","
                << std::setprecision(3) << avg_latency << ","
                << std::setprecision(3) << p50 << ","
                << std::setprecision(3) << p95 << ","
                << std::setprecision(3) << p99 << ","
                << std::setprecision(3) << p999 << ","
                << std::setprecision(1) << avg_ndc << ","
                << successful_inserts.load() << ","
                << successful_deletes.load() << ","
                << idx_size << ","
                << phase_str << ","
                << rb_done << "," << rb_total << ","
                << queries_consumed << "\n";
            out.close();
        }

        // Stop after total_test_min
        double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - test_start).count() / 60.0;
        if (elapsed >= total_test_min) {
            std::cout << "\n>>> Reached " << total_test_min << " min. Stopping." << std::endl;
            g_measurement_end_time = std::chrono::steady_clock::now();
            g_measured_maintenance_seconds = index->GetMaintenanceBusySeconds();
            stop_test.store(true);
        }
    }
}

// ==================== main ====================
int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a[0] == '-' && i + 1 < argc) {
            while (!a.empty() && a[0] == '-') a = a.substr(1);
            args[a] = argv[++i];
        }
    }
    auto get = [&](const std::string& key, const std::string& def = "") -> std::string {
        return args.count(key) ? args[key] : def;
    };

    std::string base_index_path       = get("base_index_path");
    std::string train_query_path      = get("train_query_path");
    std::string updated_gt_path       = get("updated_gt_path");     // PRE-COMPUTED updated GT
    std::string additional_vector_path= get("additional_vector_path");
    std::string repair_query_path     = get("repair_query_path");
    std::string repair_gt_path        = get("repair_gt_path");
    std::string result_dir            = get("result_dir", ".");
    std::string metric_str            = get("metric", "ip_float");
    size_t k                          = std::stoul(get("K", "100"));
    size_t ef_search                  = std::stoul(get("ef_search", "1000"));
    size_t rebuild_start_min          = std::stoul(get("rebuild_start_min", "10"));
    size_t total_test_min             = std::stoul(get("total_test_min", "100"));
    size_t pre_insert_count           = std::stoul(get("pre_insert_count", "2000000"));
    size_t repair_query_count         = std::stoul(get("repair_query_count", "2000000"));
    size_t max_search_queries         = std::stoul(get("max_search_queries", "0"));
    size_t repair_efC                 = std::stoul(get("repair_efC", "1500"));
    size_t num_rebuild_threads        = std::stoul(get("num_rebuild_threads", "4"));
    size_t max_query_count            = std::stoul(get("max_query_count", "0"));
    test_mode                         = std::stoi(get("mode", "1"));
    g_dataset_name                    = get("dataset", "unknown");
    g_config_id                       = get("config_id", "default");
    g_seed                            = std::stoi(get("seed", "42"));
    g_run_summary_file                = get("run_summary_file", "");
    g_search_qps_total                = std::stod(get("search_qps", "1000"));
    g_insert_qps_total                = std::stod(get("insert_qps", "126"));
    g_delete_qps_total                = std::stod(get("delete_qps", "14"));
    g_foreground_threads              = std::stoul(get("foreground_threads", "8"));
    std::string throttle_level        = get("throttle_level", "unthrottled");
    std::string repair_budget_label   = get("repair_batch_or_budget", std::to_string(repair_query_count));

    if (base_index_path.empty() || train_query_path.empty() ||
        updated_gt_path.empty() || additional_vector_path.empty() ||
        repair_query_path.empty() || repair_gt_path.empty() ||
        g_foreground_threads == 0) {
        std::cerr << "Usage: " << argv[0] << "\n"
                  << "  --base_index_path PATH\n"
                  << "  --train_query_path PATH\n"
                  << "  --updated_gt_path PATH      (pre-computed updated GT)\n"
                  << "  --additional_vector_path PATH\n"
                  << "  --repair_query_path PATH\n"
                  << "  --repair_gt_path PATH\n"
                  << "  [--mode 1|2]\n"
                  << "  [--rebuild_start_min 10] [--total_test_min 100]\n"
                  << "  [--pre_insert_count 2000000] [--repair_query_count 2000000]\n"
                  << "  [--max_search_queries 0] (0 = use all GT rows)\n"
                  << "  [--foreground_threads 8]\n"
                  << "  [--num_rebuild_threads 4]\n";
        return 1;
    }

    std::cout << "=== NGFix Online Rebuild Test v2 (Mode " << test_mode << ") ===" << std::endl;
    std::cout << "Using pre-computed updated GT (sequential queries)" << std::endl;
    std::cout << "Index:          " << base_index_path << std::endl;
    std::cout << "Updated GT:     " << updated_gt_path << std::endl;
    std::cout << "Rebuild interval " << rebuild_start_min << " min, total " << total_test_min << " min" << std::endl;
    std::cout << "QPS: search=" << g_search_qps_total
              << " insert=" << g_insert_qps_total
              << " delete=" << g_delete_qps_total
              << ", foreground threads=" << g_foreground_threads
              << std::endl << std::endl;

    // --- Load data ---
    // Load pre-computed updated GT first; long fairness runs wrap query ids, so
    // the online query array only needs rows that have corresponding GT.
    size_t gt_n = 0, gt_dim = 0;
    int* updated_gt = max_search_queries > 0
        ? LoadDataLimit<int>(updated_gt_path, gt_n, gt_dim, max_search_queries)
        : LoadData<int>(updated_gt_path, gt_n, gt_dim);
    std::cout << "Updated GT: " << gt_n << " queries x " << gt_dim << " neighbors" << std::endl;

    size_t train_number = 0, vecdim = 0;
    size_t query_limit = max_query_count > 0 ? std::min(max_query_count, gt_n) : gt_n;
    auto train_query = LoadDataLimit<float>(train_query_path, train_number, vecdim, query_limit);

    if (gt_n > train_number) {
        std::cout << "Query file limited to " << train_number
                  << " rows; query assignment will wrap within this range." << std::endl;
    }
    g_total_queries = std::min(gt_n, train_number);

    size_t add_number = 0, add_dim = 0;
    auto additional_vectors = LoadData<float>(additional_vector_path, add_number, add_dim);

    size_t repair_file_n = 0, repair_dim = 0;
    bool repair_queries_alias_train = (repair_query_path == train_query_path);
    float* repair_queries_all = nullptr;
    if (repair_queries_alias_train) {
        repair_queries_all = train_query;
        repair_file_n = train_number;
        repair_dim = vecdim;
        std::cout << "Repair queries reuse online query buffer" << std::endl;
    } else {
        repair_queries_all = LoadData<float>(repair_query_path, repair_file_n, repair_dim);
    }
    size_t actual_repair_count = std::min(repair_query_count, repair_file_n);

    size_t repair_gt_n = 0, repair_gt_dim = 0;
    int* repair_gt_all = LoadDataLimit<int>(repair_gt_path, repair_gt_n, repair_gt_dim, repair_file_n);
    std::cout << "Repair GT: " << repair_gt_n << " entries, dim=" << repair_gt_dim << std::endl;

    // Shuffle and select repair queries + matching GT
    std::vector<size_t> repair_indices(repair_file_n);
    std::iota(repair_indices.begin(), repair_indices.end(), 0);
    { std::mt19937 rng(g_seed); std::shuffle(repair_indices.begin(), repair_indices.end(), rng); }

    float* repair_queries = new float[actual_repair_count * vecdim];
    int* repair_gt = new int[actual_repair_count * repair_gt_dim];
    for (size_t i = 0; i < actual_repair_count; ++i) {
        size_t orig_idx = repair_indices[i];
        memcpy(repair_queries + i * vecdim,
               repair_queries_all + orig_idx * vecdim, sizeof(float) * vecdim);
        if (orig_idx < repair_gt_n)
            memcpy(repair_gt + i * repair_gt_dim,
                   repair_gt_all + orig_idx * repair_gt_dim, repair_gt_dim * sizeof(int));
    }
    if (!repair_queries_alias_train) delete[] repair_queries_all;
    delete[] repair_gt_all;

    // --- Metric ---
    ngfixlib::Metric metric;
    if (metric_str == "ip_float") metric = ngfixlib::IP_float;
    else if (metric_str == "l2_float") metric = ngfixlib::L2_float;
    else { std::cerr << "Unknown metric" << std::endl; return 1; }

    // --- Load index ---
    std::cout << "\n=== Loading Index ===" << std::endl;
    auto* index = new HNSW_NGFix<float>(metric, base_index_path);
    index->printGraphInfo();

    base_index_size = index->n.load();
    next_insert_id_global.store(base_index_size);

    size_t expected_online_inserts = static_cast<size_t>(
        std::ceil(total_test_min * 60.0 * g_insert_qps_total));
    size_t required_capacity = base_index_size + pre_insert_count
                             + expected_online_inserts + 10000;
    size_t new_max = std::max(index->max_elements, required_capacity);
    std::cout << "Resizing: " << index->max_elements << " -> " << new_max << std::endl;
    index->resize(new_max);

    // =========================================================
    // Phase 0: Bulk insert 2M vectors (9:1 insert:delete ratio)
    // =========================================================
    std::cout << "\n=== Phase 0: Inserting " << pre_insert_count << " vectors ===" << std::endl;
    auto pre_start = std::chrono::steady_clock::now();
    size_t pre_insert_ok = 0, pre_delete_ok = 0;
    std::mt19937 pre_rng(static_cast<uint32_t>(g_seed) ^ 99999u);
    std::uniform_int_distribution<size_t> pre_vec_dist(0, add_number - 1);
    std::queue<id_t> pre_delete_queue;

    for (size_t i = 0; i < pre_insert_count; ++i) {
        float* vec = additional_vectors + pre_vec_dist(pre_rng) * vecdim;
        id_t new_id = next_insert_id_global.fetch_add(1);
        try {
            index->InsertPoint(new_id, 200, vec);
            pre_insert_ok++;
            pre_delete_queue.push(new_id);
            if (pre_insert_ok % 10 == 0 && !pre_delete_queue.empty()) {
                id_t del_id = pre_delete_queue.front();
                pre_delete_queue.pop();
                if (!index->is_deleted(del_id)) { index->DeletePointByFlag(del_id); pre_delete_ok++; }
            }
        } catch (...) {}
        if ((i + 1) % 200000 == 0)
            std::cout << "  " << (i+1) << "/" << pre_insert_count
                      << "  ins=" << pre_insert_ok << "  del=" << pre_delete_ok << std::endl;
    }

    double pre_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - pre_start).count();
    std::cout << "Phase 0 done in " << std::fixed << std::setprecision(1) << pre_sec
              << "s  (ins=" << pre_insert_ok << " del=" << pre_delete_ok
              << " n=" << index->n.load() << ")" << std::endl;

    while (!pre_delete_queue.empty()) {
        inserted_ids_queue.push(pre_delete_queue.front());
        pre_delete_queue.pop();
    }

    // --- Result file ---
    std::string mode_str = (test_mode == 1) ? "mode1" : "mode2";
    std::string result_file = result_dir + "/ngfix_online_rebuild_v2_" + mode_str + ".csv";
    { std::ofstream out(result_file);
      out << "minute,query_count,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,"
          << "p99_latency_ms,p999_latency_ms,avg_ndc,cumul_inserts,cumul_deletes,index_size,"
          << "phase,rebuild_done,rebuild_total,queries_consumed\n"; }
    std::cout << "\nResults -> " << result_file << std::endl;

    // --- Warm-up ---
    for (size_t i = 0; i < 1000; ++i) {
        size_t ndc = 0;
        index->searchKnn(train_query + (i % train_number) * vecdim, k, ef_search, ndc);
    }

    // Reset counters
    successful_inserts.store(0); failed_inserts.store(0);
    successful_deletes.store(0); failed_deletes.store(0);
    g_next_query_idx.store(0);
    index->ResetMaintenanceBusySeconds();

    // --- Launch threads ---
    std::cout << "\n=== Starting test (Mode " << test_mode << ", "
              << total_test_min << " min) ===\n" << std::endl;
    g_run_start_time = std::chrono::steady_clock::now();

    std::vector<std::thread> test_threads;
    for (size_t i = 0; i < g_foreground_threads; ++i)
        test_threads.emplace_back(TestThread, index,
            train_query, updated_gt, gt_dim, additional_vectors,
            train_number, add_number, vecdim, k, ef_search, i);

    std::thread stats_thread(StatisticsThread, index, result_file, total_test_min);

    std::thread rebuild_thread(RebuildThread, index,
        repair_queries, repair_gt, repair_gt_dim, actual_repair_count,
        additional_vectors, add_number,
        vecdim, k, rebuild_start_min, repair_efC, num_rebuild_threads);

    // No AKNN GT thread — using pre-computed GT

    rebuild_thread.join();
    stats_thread.join();
    stop_test.store(true);
    for (auto& t : test_threads) t.join();

    std::cout << "\n=== Test Complete (Mode " << test_mode << ") ===" << std::endl;
    std::cout << "Searches: " << total_searches.load()
              << "  Inserts: " << successful_inserts.load()
              << "  Deletes: " << successful_deletes.load() << std::endl;
    std::cout << "Queries consumed: " << g_next_query_idx.load() << " / " << g_total_queries << std::endl;
    std::cout << "Results: " << result_file << std::endl;
    auto fairness_snapshot = g_fairness_query_stats.snapshot();
    double wall_seconds = std::chrono::duration<double>(
        g_measurement_end_time - g_run_start_time).count();
    double goodput_qps = wall_seconds > 0.0 ? (double)fairness_snapshot.query_count / wall_seconds : 0.0;
    double maintenance_budget = wall_seconds > 0.0 ? g_measured_maintenance_seconds / wall_seconds : 0.0;
    std::cout << "Fairness summary: queries=" << fairness_snapshot.query_count
              << " recall@K=" << fairness_snapshot.mean_recall
              << " avg=" << fairness_snapshot.avg_latency_ms
              << " p95=" << fairness_snapshot.p95_latency_ms
              << " p99=" << fairness_snapshot.p99_latency_ms
              << " p99.9=" << fairness_snapshot.p999_latency_ms
              << " goodput=" << goodput_qps
              << " budget=" << maintenance_budget << std::endl;
    if (!g_run_summary_file.empty()) {
        std::ostringstream notes;
        notes << "ngfix_online_rebuild_v2"
              << ";foreground_threads=" << g_foreground_threads
              << ";search_qps=" << g_search_qps_total
              << ";insert_qps=" << g_insert_qps_total
              << ";delete_qps=" << g_delete_qps_total
              << ";gt_source=precomputed"
              << ";gt_row_dim=" << gt_dim
              << ";recall_k=" << std::min(k, gt_dim)
              << ";maintenance_timer=thread_cpu"
              << ";repair_workers=" << num_rebuild_threads
              << ";repair_queries=" << actual_repair_count
              << ";repair_efC=" << repair_efC;
        fairness::appendRunSummary(
            g_run_summary_file, g_dataset_name, "NGFix", g_config_id, g_seed,
            wall_seconds / 3600.0, fairness_snapshot, goodput_qps, maintenance_budget,
            std::to_string(rebuild_start_min), throttle_level, repair_budget_label,
            notes.str());
    }

    delete index;
    delete[] train_query;
    delete[] updated_gt;
    delete[] additional_vectors;
    delete[] repair_queries;
    delete[] repair_gt;
    return 0;
}
