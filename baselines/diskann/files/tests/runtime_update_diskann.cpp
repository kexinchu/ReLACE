/**
 * DiskANN runtime update test: concurrent search + insert + lazy-delete.
 * No online graph repair (DiskANN does not support NGFix).
 * Periodic consolidate_deletes runs in a background thread.
 *
 * Build from base data:
 *   ./runtime_update_diskann \
 *     --base_data_path /path/to/base.fbin \
 *     --train_query_path /path/to/query.fbin \
 *     --train_gt_path /path/to/gt.bin \
 *     --additional_vector_path /path/to/additional.fbin \
 *     --metric ip_float \
 *     --result_dir /path/to/results \
 *     --K 100 --duration_minutes 300
 *
 * Load pre-built DiskANN index (must have been built with enable_tags=true):
 *   same as above but add:  --diskann_index_path /path/to/saved_index
 *   (If the index file exists it is loaded; otherwise it is built and saved there.)
 */

#include "index.h"
#include "utils.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <random>
#include <iomanip>
#include <unordered_set>
#include <mutex>
#include <queue>
#include <algorithm>
#include <sstream>
#include <numeric>
#include <omp.h>

#ifndef _WINDOWS
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// ============ Hyperparameters ============
namespace HyperParams {
    const size_t   k                    = 100;
    const unsigned L_search             = 1000;  // ef_search equivalent
    const double   search_qps_total     = 1000.0;
    const double   insert_qps_total     = 126.0;
    const double   delete_qps_total     = 14.0;
    const size_t   num_threads          = 8;     // search + insert + delete threads
    const int      consolidate_interval = 30;    // consolidate_deletes every N seconds
    // Build params (used when building index from scratch)
    const unsigned R                    = 64;
    const unsigned L_build              = 100;
    const float    alpha                = 1.2f;
    const unsigned C                    = 500;
    const unsigned num_build_threads    = 32;
}
// =========================================

using TagT = uint32_t;

// Global test-control state
std::atomic<bool>   stop_test{false};
std::atomic<size_t> total_searches{0};
std::atomic<size_t> total_inserts{0};
std::atomic<size_t> successful_inserts{0};
std::atomic<size_t> failed_inserts{0};
std::atomic<size_t> total_deletes{0};
std::atomic<size_t> successful_deletes{0};
std::atomic<size_t> failed_deletes{0};
// Next tag to assign to inserted points (initialized to base_n + 1 before test)
std::atomic<TagT>   next_insert_tag{0};

// Queue of inserted tags available for lazy-delete
std::mutex          inserted_tags_mutex;
std::queue<TagT>    inserted_tags_queue;

// Per-query result buffer for per-minute statistics
struct QueryResult {
    size_t query_idx;
    float  recall;
    double latency_ms;
};
std::mutex               stats_mutex;
std::vector<QueryResult> query_results_buffer;

// ---- Per-query recall (1-indexed tags vs 0-indexed GT) ----
// DiskANN tags for base data: tag = original_idx + 1 (tag=0 is reserved).
// GT IDs from file are 0-indexed original indices.
static float PerQueryRecall(const TagT* result_tags, size_t n_results,
                             const uint32_t* gt, size_t gt_k, size_t k) {
    size_t valid = std::min({gt_k, k, n_results > 0 ? k : (size_t)0});
    if (valid == 0) return 0.0f;
    std::unordered_set<uint32_t> gt_set;
    for (size_t i = 0; i < std::min(gt_k, k); ++i)
        gt_set.insert(gt[i]);  // 0-indexed
    size_t acc = 0;
    for (size_t i = 0; i < n_results; ++i) {
        TagT tag = result_tags[i];
        if (tag > 0 && gt_set.count(tag - 1)) {  // tag-1 = original 0-indexed ID
            acc++;
            gt_set.erase(tag - 1);
        }
    }
    return (float)acc / (float)std::min(gt_k, k);
}

// ---- Test thread: search + insert + lazy-delete at target QPS ----
void TestThread(diskann::Index<float, TagT>* index,
                float*    queries,            // aligned queries (stride = query_aligned_dim)
                size_t    query_aligned_dim,
                uint32_t* gt_ids,
                size_t    gt_dim,
                float*    additional_vectors, // aligned additional vectors
                size_t    additional_aligned_dim,
                size_t    num_queries,
                size_t    num_additional,
                size_t    k,
                unsigned  L_search) {

    std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count());
    std::uniform_int_distribution<size_t> query_dist(0, num_queries > 0 ? num_queries - 1 : 0);
    std::uniform_int_distribution<size_t> vec_dist(0, num_additional > 0 ? num_additional - 1 : 0);

    const double search_interval_ms = 1000.0 / (HyperParams::search_qps_total / HyperParams::num_threads);
    const double insert_interval_ms = 1000.0 / (HyperParams::insert_qps_total / HyperParams::num_threads);
    const double delete_interval_ms = 1000.0 / (HyperParams::delete_qps_total / HyperParams::num_threads);

    auto last_search = std::chrono::steady_clock::now();
    auto last_insert = std::chrono::steady_clock::now();
    auto last_delete = std::chrono::steady_clock::now();
    size_t inserts_since_delete = 0;

    // Pre-allocate result buffers
    std::vector<TagT>    result_tags(k);
    std::vector<float>   result_dists(k);
    std::vector<float*>  res_vecs;

    while (!stop_test.load()) {
        auto now = std::chrono::steady_clock::now();

        // --- Search ---
        double search_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            now - last_search).count() / 1000.0;
        if (search_elapsed >= search_interval_ms && num_queries > 0) {
            size_t q = query_dist(rng);
            float*    qdata = queries + q * query_aligned_dim;
            uint32_t* gt    = gt_ids + q * gt_dim;
            try {
                auto t0 = std::chrono::high_resolution_clock::now();
                res_vecs.clear();
                size_t n_res = index->search_with_tags(qdata, k, L_search,
                                                        result_tags.data(),
                                                        result_dists.data(),
                                                        res_vecs);
                auto t1 = std::chrono::high_resolution_clock::now();
                double lat = std::chrono::duration_cast<std::chrono::microseconds>(
                    t1 - t0).count() / 1000.0;
                float recall = PerQueryRecall(result_tags.data(), n_res, gt,
                                              std::min(gt_dim, k), k);
                {
                    std::lock_guard<std::mutex> lk(stats_mutex);
                    query_results_buffer.push_back({q, recall, lat});
                }
                total_searches.fetch_add(1);
            } catch (...) {}
            last_search += std::chrono::microseconds((int64_t)(search_interval_ms * 1000));
            if (last_search > now) last_search = now;
        }

        // --- Insert ---
        double insert_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            now - last_insert).count() / 1000.0;
        if (insert_elapsed >= insert_interval_ms && num_additional > 0) {
            TagT new_tag = next_insert_tag.fetch_add(1);
            size_t vi = vec_dist(rng);
            float* vdata = additional_vectors + vi * additional_aligned_dim;
            try {
                int ret = index->insert_point(vdata, new_tag);
                if (ret == 0) {
                    {
                        std::lock_guard<std::mutex> lk(inserted_tags_mutex);
                        inserted_tags_queue.push(new_tag);
                    }
                    successful_inserts.fetch_add(1);
                    inserts_since_delete++;
                } else {
                    failed_inserts.fetch_add(1);
                }
            } catch (...) {
                failed_inserts.fetch_add(1);
            }
            total_inserts.fetch_add(1);
            last_insert += std::chrono::microseconds((int64_t)(insert_interval_ms * 1000));
            if (last_insert > now) last_insert = now;
        }

        // --- Lazy-delete (9:1 insert:delete ratio) ---
        double delete_elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
            now - last_delete).count() / 1000.0;
        bool should_delete = (inserts_since_delete >= 9) ||
                             (delete_elapsed >= delete_interval_ms && inserts_since_delete > 0);
        if (should_delete) {
            TagT tag_to_del = 0;
            bool has_tag = false;
            {
                std::lock_guard<std::mutex> lk(inserted_tags_mutex);
                if (!inserted_tags_queue.empty()) {
                    tag_to_del = inserted_tags_queue.front();
                    inserted_tags_queue.pop();
                    has_tag = true;
                }
            }
            if (has_tag) {
                try {
                    int ret = index->lazy_delete(tag_to_del);
                    if (ret == 0) {
                        successful_deletes.fetch_add(1);
                        inserts_since_delete = 0;
                    } else {
                        failed_deletes.fetch_add(1);
                        if (inserts_since_delete >= 9) inserts_since_delete = 0;
                    }
                } catch (...) {
                    failed_deletes.fetch_add(1);
                    if (inserts_since_delete >= 9) inserts_since_delete = 0;
                }
                total_deletes.fetch_add(1);
                last_delete += std::chrono::microseconds((int64_t)(delete_interval_ms * 1000));
                if (last_delete > now) last_delete = now;
            } else {
                if (delete_elapsed >= delete_interval_ms * 2) {
                    last_delete = now;
                    if (inserts_since_delete >= 9) inserts_since_delete = 0;
                }
            }
        }

        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// ---- Background consolidation thread ----
void ConsolidateThread(diskann::Index<float, TagT>* index) {
    const int interval_sec  = HyperParams::consolidate_interval;
    const unsigned nthreads = std::max(1u, HyperParams::num_build_threads / 2);

    diskann::Parameters params;
    params.Set<unsigned>("L",           HyperParams::L_build);
    params.Set<unsigned>("R",           HyperParams::R);
    params.Set<unsigned>("C",           HyperParams::C);
    params.Set<float>   ("alpha",       HyperParams::alpha);
    params.Set<bool>    ("saturate_graph", false);
    params.Set<unsigned>("num_rnds",    1);
    params.Set<unsigned>("num_threads", nthreads);

    std::cout << "[ConsolidateThread] Started (interval=" << interval_sec
              << "s, threads=" << nthreads << ")" << std::endl;

    size_t consol_count = 0;
    while (!stop_test.load()) {
        for (int s = 0; s < interval_sec && !stop_test.load(); ++s)
            std::this_thread::sleep_for(std::chrono::seconds(1));
        if (stop_test.load()) break;

        try {
            auto t0 = std::chrono::steady_clock::now();
            auto report = index->consolidate_deletes(params);
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();

            if (report._status == diskann::consolidation_report::status_code::SUCCESS) {
                consol_count++;
                if (consol_count % 5 == 1 || report._slots_released > 0) {
                    std::cout << "[ConsolidateThread] #" << consol_count
                              << " active=" << report._active_points
                              << " released=" << report._slots_released
                              << " time=" << elapsed_ms << "ms" << std::endl;
                }
            } else if (report._status == diskann::consolidation_report::status_code::LOCK_FAIL) {
                std::cout << "[ConsolidateThread] Lock contention, will retry next cycle" << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "[ConsolidateThread] Exception: " << e.what() << std::endl;
        } catch (...) {}
    }
    // Final consolidation on exit
    try {
        index->consolidate_deletes(params);
    } catch (...) {}
    std::cout << "[ConsolidateThread] Stopped" << std::endl;
}

// ---- Per-minute statistics thread ----
void StatisticsThread(diskann::Index<float, TagT>* index,
                      const std::string& result_file) {
    size_t minute_count = 0;

    while (!stop_test.load()) {
        for (int i = 0; i < 60; ++i) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            if (stop_test.load()) return;
        }
        minute_count++;

        std::vector<QueryResult> results;
        {
            std::lock_guard<std::mutex> lk(stats_mutex);
            results = std::move(query_results_buffer);
            query_results_buffer.clear();
        }

        if (results.empty()) {
            std::cout << "\n[Minute " << minute_count << "] No queries recorded." << std::endl;
            continue;
        }

        size_t  qcnt = results.size();
        double  sum_recall = 0, sum_lat = 0;
        for (const auto& r : results) { sum_recall += r.recall; sum_lat += r.latency_ms; }
        double avg_recall  = sum_recall / qcnt;
        double avg_latency = sum_lat    / qcnt;

        std::vector<double> lats;
        lats.reserve(qcnt);
        for (const auto& r : results) lats.push_back(r.latency_ms);
        std::sort(lats.begin(), lats.end());
        double p95 = lats[(size_t)((qcnt - 1) * 0.95)];
        double p99 = lats[(size_t)((qcnt - 1) * 0.99)];

        size_t idx_size = index->get_num_points();

        std::cout << "\n=== Minute " << minute_count << " Statistics ===" << std::endl;
        std::cout << "Search query count: "    << qcnt    << std::endl;
        std::cout << "Recall@K (avg): "        << std::fixed << std::setprecision(4) << avg_recall  << std::endl;
        std::cout << "Latency (ms): mean="     << std::setprecision(2) << avg_latency
                  << " p95=" << p95 << " p99=" << p99     << std::endl;
        std::cout << "Total searches: "        << total_searches.load()   << std::endl;
        std::cout << "Inserts (ok/fail): "     << successful_inserts.load() << " / " << failed_inserts.load() << std::endl;
        std::cout << "Lazy-deletes (ok/fail): "<< successful_deletes.load() << " / " << failed_deletes.load() << std::endl;
        std::cout << "Index size: "            << idx_size << std::endl;

        std::ofstream out(result_file, std::ios::app);
        if (out.is_open()) {
            auto now    = std::chrono::system_clock::now();
            auto time_t = std::chrono::system_clock::to_time_t(now);
            out << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S") << ","
                << qcnt       << ","
                << avg_recall << ","
                << avg_latency << ","
                << p95         << ","
                << p99         << ","
                << total_searches.load()     << ","
                << total_inserts.load()      << ","
                << successful_inserts.load() << ","
                << failed_inserts.load()     << ","
                << total_deletes.load()      << ","
                << successful_deletes.load() << ","
                << failed_deletes.load()     << ","
                << idx_size                  << "\n";
            out.close();
        }
    }
}

// ---- Main test runner ----
int RunRuntimeUpdateTest(int argc, char* argv[]) {
    // --- Argument parsing ---
    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.size() > 2 && a[0] == '-' && a[1] == '-' && i + 1 < argc)
            args[a.substr(2)] = argv[++i];
    }
    auto get = [&](const std::string& k, const std::string& def = "") {
        return args.count(k) ? args.at(k) : def;
    };

    std::string base_data_path     = get("base_data_path");    // fbin for building index
    std::string diskann_index_path = get("diskann_index_path");// save/load DiskANN index
    std::string ood_query_path     = get("ood_query_path");   // fbin for OOD enhancement (optional)
    std::string query_path         = get("train_query_path");
    std::string gt_path            = get("train_gt_path");
    std::string additional_path    = get("additional_vector_path");
    std::string result_dir         = get("result_dir",   "./results");
    std::string result_file_name   = get("result_file",  "diskann_runtime_update.csv");
    std::string metric_str         = get("metric",       "ip_float");
    size_t k               = args.count("K")                ? std::stoul(args["K"])                : HyperParams::k;
    size_t duration_min    = args.count("duration_minutes") ? std::stoul(args["duration_minutes"]) : 300;
    unsigned L_search      = HyperParams::L_search;

    if (query_path.empty() || gt_path.empty() || additional_path.empty()) {
        std::cerr << "ERROR: --train_query_path, --train_gt_path, and "
                     "--additional_vector_path are required." << std::endl;
        return 1;
    }
    if (base_data_path.empty() && diskann_index_path.empty()) {
        std::cerr << "ERROR: Provide --base_data_path (to build index) "
                     "or --diskann_index_path (to load existing DiskANN index)." << std::endl;
        return 1;
    }

    // --- Metric ---
    diskann::Metric metric;
    if (metric_str == "ip_float") {
        metric = diskann::Metric::INNER_PRODUCT;
    } else if (metric_str == "l2_float") {
        metric = diskann::Metric::L2;
    } else {
        std::cerr << "ERROR: Unsupported metric '" << metric_str
                  << "'. Use ip_float or l2_float." << std::endl;
        return 1;
    }

    std::cout << "=== DiskANN Runtime Update Test ===" << std::endl;
    std::cout << "Metric:           " << metric_str      << std::endl;
    std::cout << "K:                " << k               << std::endl;
    std::cout << "L_search:         " << L_search        << std::endl;
    std::cout << "Duration:         " << duration_min    << " minutes" << std::endl;
    std::cout << "Search QPS:       " << HyperParams::search_qps_total << std::endl;
    std::cout << "Insert QPS:       " << HyperParams::insert_qps_total << std::endl;
    std::cout << "Delete QPS:       " << HyperParams::delete_qps_total << std::endl;
    std::cout << "Consolidate every: " << HyperParams::consolidate_interval << "s" << std::endl;
    std::cout << std::endl;

    // --- Load queries ---
    float*  queries       = nullptr;
    size_t  query_num     = 0, query_dim = 0, query_aligned_dim = 0;
    diskann::load_aligned_bin<float>(query_path, queries, query_num, query_dim, query_aligned_dim);
    std::cout << "Loaded " << query_num << " queries, dim=" << query_dim
              << " (aligned=" << query_aligned_dim << ")" << std::endl;

    // --- Load ground truth ---
    uint32_t* gt_ids   = nullptr;
    float*    gt_dists = nullptr;
    size_t    gt_num   = 0, gt_dim = 0;
    diskann::load_truthset(gt_path, gt_ids, gt_dists, gt_num, gt_dim);
    std::cout << "Loaded GT: " << gt_num << " entries, dim=" << gt_dim << std::endl;
    if (gt_num != query_num) {
        std::cerr << "WARNING: GT count (" << gt_num << ") != query count ("
                  << query_num << "). Using min." << std::endl;
        query_num = std::min(query_num, gt_num);
    }
    if (gt_dim < k) {
        std::cerr << "WARNING: GT dim (" << gt_dim << ") < K (" << k
                  << "). Recall may be underestimated." << std::endl;
    }

    // --- Load additional vectors ---
    float*  additional_vectors    = nullptr;
    size_t  additional_num        = 0;
    size_t  additional_dim        = 0;
    size_t  additional_aligned_dim = 0;
    diskann::load_aligned_bin<float>(additional_path, additional_vectors,
                                     additional_num, additional_dim,
                                     additional_aligned_dim);
    std::cout << "Loaded " << additional_num << " additional vectors, dim=" << additional_dim
              << " (aligned=" << additional_aligned_dim << ")" << std::endl;
    if (additional_dim != query_dim) {
        std::cerr << "ERROR: additional vector dim (" << additional_dim
                  << ") != query dim (" << query_dim << ")." << std::endl;
        diskann::aligned_free(queries);
        diskann::aligned_free(additional_vectors);
        delete[] gt_ids; delete[] gt_dists;
        return 1;
    }

    // --- Build parameters ---
    diskann::Parameters build_params;
    build_params.Set<unsigned>("L",              HyperParams::L_build);
    build_params.Set<unsigned>("R",              HyperParams::R);
    build_params.Set<unsigned>("C",              HyperParams::C);
    build_params.Set<float>   ("alpha",          HyperParams::alpha);
    build_params.Set<bool>    ("saturate_graph", false);
    build_params.Set<unsigned>("num_rnds",       1);
    build_params.Set<unsigned>("num_threads",    HyperParams::num_build_threads);

    // --- Determine index capacity ---
    // Allow room for inserts: 126 QPS * 60 s/min * duration_min + 500K buffer
    const size_t expected_inserts = (size_t)(HyperParams::insert_qps_total * 60.0 * duration_min);
    const size_t insert_buffer    = 500000;

    // --- Build or load index ---
    size_t base_num = 0, base_dim = 0;
    bool   need_build = true;

    if (!diskann_index_path.empty()) {
        // Check if index file already exists
        std::ifstream chk(diskann_index_path);
        if (chk.good()) {
            need_build = false;
            std::cout << "Found existing DiskANN index at: " << diskann_index_path << std::endl;
        }
        chk.close();
    }

    // Get base data metadata (needed for capacity calculation even when loading)
    if (!base_data_path.empty()) {
        diskann::get_bin_metadata(base_data_path, base_num, base_dim);
        std::cout << "Base data: " << base_num << " points, dim=" << base_dim << std::endl;
    }

    // Max elements for index: base_num + room for inserts
    // If loading without base_data_path, we'll set max_points = 20M (generous upper bound)
    size_t max_points;
    if (base_num > 0) {
        max_points = std::max((size_t)12000000UL,
                              base_num + expected_inserts + insert_buffer);
        max_points = std::min(max_points, (size_t)25000000UL);  // cap at 25M
    } else {
        max_points = 20000000UL;  // fallback when loading without base data
    }
    std::cout << "Index max_points: " << max_points << std::endl;

    // Construct the dynamic index with tags and concurrent consolidation
    auto index = new diskann::Index<float, TagT>(
        metric,
        query_dim,    // dim
        max_points,   // max_points (capacity for inserts)
        true,         // dynamic_index
        build_params, // indexParameters
        build_params, // searchParameters (same L/R/alpha)
        true,         // enable_tags
        true          // concurrent_consolidate (allows consolidate alongside inserts)
    );

    if (need_build) {
        if (base_data_path.empty()) {
            std::cerr << "ERROR: No existing index found and no --base_data_path provided." << std::endl;
            delete index;
            return 1;
        }
        std::cout << "\n=== Building DiskANN Index from base data ===" << std::endl;
        std::cout << "Building with R=" << HyperParams::R
                  << " L=" << HyperParams::L_build
                  << " alpha=" << HyperParams::alpha
                  << " threads=" << HyperParams::num_build_threads << std::endl;

        // Load base data (aligned)
        float*  base_data        = nullptr;
        size_t  aligned_dim_base = 0;
        size_t  bd_n = 0, bd_d  = 0;
        diskann::load_aligned_bin<float>(base_data_path, base_data, bd_n, bd_d, aligned_dim_base);
        base_num = bd_n;

        // Assign 1-indexed tags: tag[j] = j + 1  (tag=0 is reserved in DiskANN)
        std::vector<TagT> base_tags(base_num);
        std::iota(base_tags.begin(), base_tags.end(), static_cast<TagT>(1));

        auto t_build_start = std::chrono::steady_clock::now();
        index->build(base_data, base_num, build_params, base_tags);
        double build_sec = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - t_build_start).count();
        std::cout << "Build complete in " << build_sec << "s. Points: "
                  << index->get_num_points() << std::endl;

        diskann::aligned_free(base_data);

        // OOD enhancement (robustVamana): improve graph for out-of-distribution queries
        if (!ood_query_path.empty()) {
            std::cout << "\n=== Applying OOD Enhancement (RobustVamana) ===" << std::endl;
            float*  ood_data = nullptr;
            size_t  ood_n = 0, ood_d = 0, ood_aligned = 0;
            diskann::load_aligned_bin<float>(ood_query_path, ood_data, ood_n, ood_d, ood_aligned);
            std::cout << "Loaded " << ood_n << " OOD training queries, dim=" << ood_d << std::endl;

            auto t_ood_start = std::chrono::steady_clock::now();
            index->ood_enhance(ood_data, ood_n, ood_d,
                               HyperParams::R, HyperParams::L_build);
            double ood_sec = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - t_ood_start).count();
            std::cout << "OOD enhancement complete in " << ood_sec << "s." << std::endl;

            diskann::aligned_free(ood_data);
        }

        // Save index if path provided.
        // compact_before_save=true moves the frozen point to _data[_nd] so
        // the saved layout is consistent when loading with any max_points.
        if (!diskann_index_path.empty()) {
            std::cout << "Saving index to: " << diskann_index_path << std::endl;
            index->save(diskann_index_path.c_str(), true);
            std::cout << "Index saved." << std::endl;
        }
    } else {
        std::cout << "\n=== Loading DiskANN Index ===" << std::endl;
        // Load with enough search threads; load will auto-resize if file_n > max_points
        index->load(diskann_index_path.c_str(), HyperParams::num_build_threads, L_search);
        std::cout << "Index loaded. Points: " << index->get_num_points() << std::endl;
    }

    // Enable delete before any lazy_delete calls
    index->enable_delete();

    // Initialize insert-tag counter:
    // Base data uses tags 1..base_n; new inserts start from base_n+1.
    size_t actual_base_n = index->get_num_points();
    next_insert_tag.store(static_cast<TagT>(actual_base_n + 1));
    std::cout << "Index has " << actual_base_n << " points. "
              << "Insert tags will start from " << next_insert_tag.load() << std::endl;

    // --- Debug: verify search returns correct tags and non-zero recall ---
    {
        std::cout << "\n=== Index Status ===" << std::endl;
        index->print_status();
        std::cout << "\n=== Search Verification (first 5 queries) ===" << std::endl;
        std::vector<TagT>   dbg_tags(k, 0);
        std::vector<float>  dbg_dists(k, 0);
        std::vector<float*> dbg_vecs;
        for (size_t qi = 0; qi < 5; ++qi) {
            dbg_vecs.clear();
            size_t n_res = index->search_with_tags(
                queries + qi * query_aligned_dim, k, L_search,
                dbg_tags.data(), dbg_dists.data(), dbg_vecs);
            uint32_t* gt = gt_ids + qi * gt_dim;
            float recall = PerQueryRecall(dbg_tags.data(), n_res, gt, std::min(gt_dim, k), k);
            std::cout << "  Q[" << qi << "]: n_res=" << n_res
                      << "  first3_tags=[" << dbg_tags[0] << "," << dbg_tags[1] << "," << dbg_tags[2] << "]"
                      << "  first3_gt=[" << gt[0] << "," << gt[1] << "," << gt[2] << "]"
                      << "  recall=" << recall << std::endl;
        }
    }

    // --- Create result file with header ---
    std::string result_file = result_dir + "/" + result_file_name;
    {
        std::ofstream hdr(result_file);
        if (hdr.is_open()) {
            hdr << "timestamp,query_count,avg_recall,avg_latency_ms,"
                << "latency_p95_ms,latency_p99_ms,"
                << "total_searches,total_inserts,successful_inserts,failed_inserts,"
                << "total_deletes,successful_deletes,failed_deletes,index_size\n";
        }
    }

    // --- Warm-up ---
    std::cout << "\n=== Warm-up Phase (1 minute) ===" << std::endl;
    {
        std::vector<TagT>  wm_tags(k);
        std::vector<float> wm_dists(k);
        std::vector<float*> wm_vecs;
        auto warmup_start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < 1000 && i < query_num; ++i) {
            wm_vecs.clear();
            index->search_with_tags(queries + i * query_aligned_dim, k, L_search,
                                    wm_tags.data(), wm_dists.data(), wm_vecs);
        }
        auto warmup_elapsed = std::chrono::steady_clock::now() - warmup_start;
        auto warmup_remaining = std::chrono::minutes(1) - warmup_elapsed;
        if (warmup_remaining.count() > 0) {
            std::cout << "Waiting "
                      << std::chrono::duration_cast<std::chrono::seconds>(warmup_remaining).count()
                      << "s to complete warm-up..." << std::endl;
            std::this_thread::sleep_for(warmup_remaining);
        }
    }
    std::cout << "Warm-up complete. Starting test..." << std::endl << std::endl;

    // --- Start threads ---
    const size_t num_test_threads = HyperParams::num_threads;
    std::vector<std::thread> test_threads;
    test_threads.reserve(num_test_threads);
    for (size_t i = 0; i < num_test_threads; ++i) {
        test_threads.emplace_back(TestThread,
            index,
            queries, query_aligned_dim,
            gt_ids, gt_dim,
            additional_vectors, additional_aligned_dim,
            query_num, additional_num,
            k, L_search);
    }

    std::thread consolidate_thread(ConsolidateThread, index);
    std::thread stats_thread(StatisticsThread, index, result_file);

    std::cout << "=== Test running for " << duration_min << " minutes ===" << std::endl;

    // --- Wait ---
    std::this_thread::sleep_for(std::chrono::minutes(duration_min));

    // --- Stop ---
    std::cout << "\n=== Stopping Test ===" << std::endl;
    stop_test.store(true);

    for (auto& t : test_threads) t.join();
    consolidate_thread.join();
    stats_thread.join();

    // --- Final summary ---
    size_t final_n = index->get_num_points();
    std::cout << "\n=== Test Complete ===" << std::endl;
    std::cout << "Total searches:        " << total_searches.load()     << std::endl;
    std::cout << "Total inserts:         " << total_inserts.load()      << std::endl;
    std::cout << "  Successful:          " << successful_inserts.load() << std::endl;
    std::cout << "  Failed:              " << failed_inserts.load()     << std::endl;
    std::cout << "Total lazy-deletes:    " << total_deletes.load()      << std::endl;
    std::cout << "  Successful:          " << successful_deletes.load() << std::endl;
    std::cout << "  Failed:              " << failed_deletes.load()     << std::endl;
    std::cout << "Initial index size:    " << actual_base_n             << std::endl;
    std::cout << "Final index size:      " << final_n                   << std::endl;
    std::cout << "Results saved to:      " << result_file               << std::endl;

    delete index;
    diskann::aligned_free(queries);
    diskann::aligned_free(additional_vectors);
    delete[] gt_ids;
    if (gt_dists) delete[] gt_dists;

    return 0;
}

int main(int argc, char* argv[]) {
    return RunRuntimeUpdateTest(argc, argv);
}
