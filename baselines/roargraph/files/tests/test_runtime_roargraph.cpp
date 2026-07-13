/**
 * RoarGraph runtime test: continuous search for N minutes (default 300),
 * exporting per-minute recall, latency, CMPs, and QPS to CSV.
 *
 * RoarGraph is a static index — no online inserts, deletes, or repair.
 * Thread model:
 *   - num_search_threads TestThreads, each running at (target_qps / num_threads) QPS
 *   - 1 StatisticsThread, collecting per-minute aggregates and writing CSV
 */

#include <omp.h>
#include <algorithm>
#include <atomic>
#include <boost/program_options.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "efanna2e/distance.h"
#include "efanna2e/neighbor.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "index_bipartite.h"

namespace po = boost::program_options;

// ============ Hyperparameters ============
namespace HyperParams {
    const size_t k           = 100;
    const uint32_t L_pq      = 1000;   // priority-queue size (ef_search equivalent)
    const double target_qps  = 1000.0; // total search QPS across all threads
    const size_t num_search_threads = 8;
}
// =========================================

// ---- Global control ----
std::atomic<bool> stop_test{false};
std::atomic<size_t> total_searches{0};

// ---- Per-query result collected by search threads ----
struct QueryResult {
    float    recall;
    uint32_t cmps;      // distance comparisons (NDC equivalent)
    double   latency_ms;
};

std::mutex              results_mutex;
std::vector<QueryResult> results_buffer;

// ---- Recall helper ----
static float ComputeRecall(const uint32_t *res, const uint32_t *gt, uint32_t k, uint32_t gt_dim) {
    std::unordered_set<uint32_t> gt_set(gt, gt + std::min(k, gt_dim));
    uint32_t hits = 0;
    for (uint32_t i = 0; i < k; ++i) {
        if (gt_set.count(res[i])) ++hits;
    }
    return (float)hits / (float)std::min(k, gt_dim);
}

// ---- Search thread ----
// Each thread uses thread_id as the visited-list pool slot.
void TestThread(efanna2e::IndexBipartite *index,
                const float              *queries,
                const uint32_t           *gt,
                uint32_t                  q_pts,
                uint32_t                  gt_dim,
                uint32_t                  q_dim,
                uint32_t                  k,
                uint32_t                  L_pq,
                size_t                    thread_id,
                size_t                    num_threads) {
    const double per_thread_qps = HyperParams::target_qps / (double)num_threads;
    const double interval_ms    = 1000.0 / per_thread_qps;

    efanna2e::Parameters params;
    params.Set<uint32_t>("L_pq", L_pq);

    std::mt19937 rng(std::chrono::steady_clock::now().time_since_epoch().count()
                     ^ (thread_id * 0x9e3779b9ULL));
    std::uniform_int_distribution<uint32_t> query_dist(0, q_pts - 1);

    // Per-thread result buffer
    std::vector<uint32_t> res(k);
    std::vector<float>    res_dists(k);

    auto last_time = std::chrono::steady_clock::now();

    while (!stop_test.load()) {
        auto now     = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                             now - last_time).count() / 1000.0;

        if (elapsed < interval_ms) {
            std::this_thread::sleep_for(std::chrono::microseconds(
                (int64_t)((interval_ms - elapsed) * 1000)));
            last_time = std::chrono::steady_clock::now();
        } else {
            last_time = now;
        }

        uint32_t q_idx  = query_dist(rng);
        const float *qv = queries + (size_t)q_idx * q_dim;

        std::fill(res.begin(), res.end(), 0);
        std::fill(res_dists.begin(), res_dists.end(), 0.0f);

        size_t qid = thread_id;  // visited-list pool slot
        try {
            auto t0  = std::chrono::high_resolution_clock::now();
            auto ret = index->SearchRoarGraph(qv, k, qid, params, res.data(), res_dists);
            auto t1  = std::chrono::high_resolution_clock::now();

            double lat_ms = std::chrono::duration_cast<std::chrono::microseconds>(
                                t1 - t0).count() / 1000.0;
            float recall  = ComputeRecall(res.data(), gt + (size_t)q_idx * gt_dim, k, gt_dim);

            {
                std::lock_guard<std::mutex> lock(results_mutex);
                results_buffer.push_back({recall, ret.first, lat_ms});
            }
            total_searches.fetch_add(1);
        } catch (...) {
            // ignore and continue
        }
    }
}

// ---- Statistics thread: collect per-minute stats and write CSV ----
void StatisticsThread(const std::string &result_file) {
    size_t minute_count = 0;

    while (!stop_test.load()) {
        // Sleep 60 s, checking stop every 1 s
        for (int s = 0; s < 60 && !stop_test.load(); ++s)
            std::this_thread::sleep_for(std::chrono::seconds(1));

        ++minute_count;

        std::vector<QueryResult> cur;
        {
            std::lock_guard<std::mutex> lock(results_mutex);
            cur.swap(results_buffer);
        }

        if (cur.empty()) {
            std::cout << "\n[Minute " << minute_count << "] No queries recorded.\n";
            continue;
        }

        size_t n = cur.size();
        double sum_recall = 0, sum_cmps = 0, sum_lat = 0;
        for (auto &r : cur) {
            sum_recall += r.recall;
            sum_cmps   += r.cmps;
            sum_lat    += r.latency_ms;
        }
        double avg_recall = sum_recall / n;
        double avg_cmps   = sum_cmps   / n;
        double avg_lat    = sum_lat    / n;
        double qps_actual = n / 60.0;

        // Percentiles
        std::vector<double> lats;
        lats.reserve(n);
        for (auto &r : cur) lats.push_back(r.latency_ms);
        std::sort(lats.begin(), lats.end());
        double p95 = lats[(size_t)((n - 1) * 0.95)];
        double p99 = lats[(size_t)((n - 1) * 0.99)];

        // Console
        std::cout << "\n=== Minute " << minute_count << " ===\n"
                  << std::fixed << std::setprecision(4)
                  << "  Queries  : " << n << "\n"
                  << "  QPS      : " << std::setprecision(2) << qps_actual << "\n"
                  << "  Recall   : " << std::setprecision(4) << avg_recall << "\n"
                  << "  CMPs(avg): " << std::setprecision(2) << avg_cmps << "\n"
                  << "  Latency  : mean=" << avg_lat
                  << " ms, p95=" << p95 << " ms, p99=" << p99 << " ms\n"
                  << "  Total searches so far: " << total_searches.load() << "\n";

        // CSV row: timestamp,minute,query_count,qps,avg_recall,avg_cmps,avg_latency_ms,p95_ms,p99_ms,total_searches
        auto tp     = std::chrono::system_clock::now();
        auto time_t = std::chrono::system_clock::to_time_t(tp);
        std::ofstream out(result_file, std::ios::app);
        if (out.is_open()) {
            out << std::put_time(std::localtime(&time_t), "%Y-%m-%d %H:%M:%S") << ","
                << minute_count << ","
                << n << ","
                << std::fixed << std::setprecision(4) << qps_actual << ","
                << avg_recall << ","
                << std::setprecision(2) << avg_cmps << ","
                << avg_lat << ","
                << p95 << ","
                << p99 << ","
                << total_searches.load() << "\n";
        }
    }
}

int main(int argc, char **argv) {
    std::string base_data_file;
    std::string query_file;
    std::string gt_file;
    std::string projection_index_file;
    std::string dist_str;
    std::string result_dir  = "./results";
    std::string result_file_name = "runtime_roargraph_results.csv";
    uint32_t    k            = (uint32_t)HyperParams::k;
    uint32_t    L_pq         = (uint32_t)HyperParams::L_pq;
    uint32_t    num_threads  = (uint32_t)HyperParams::num_search_threads;
    uint32_t    duration_min = 300;
    int         warmup_sec   = 60;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()
            ("help,h", "Print help")
            ("base_data_path",
             po::value<std::string>(&base_data_file)->required(),
             "Base data file (.fbin)")
            ("query_path",
             po::value<std::string>(&query_file)->required(),
             "Query file (.fbin)")
            ("gt_path",
             po::value<std::string>(&gt_file)->required(),
             "Ground-truth file (binary, ids only)")
            ("projection_index_path",
             po::value<std::string>(&projection_index_file)->required(),
             "RoarGraph projection index file")
            ("dist",
             po::value<std::string>(&dist_str)->default_value("ip"),
             "Distance metric: l2 | ip | cosine")
            ("k",
             po::value<uint32_t>(&k)->default_value(k),
             "Top-k")
            ("L_pq",
             po::value<uint32_t>(&L_pq)->default_value(L_pq),
             "Priority-queue size (ef_search)")
            ("num_threads,T",
             po::value<uint32_t>(&num_threads)->default_value(num_threads),
             "Number of search threads")
            ("duration_minutes",
             po::value<uint32_t>(&duration_min)->default_value(duration_min),
             "Test duration in minutes")
            ("warmup_seconds",
             po::value<int>(&warmup_sec)->default_value(warmup_sec),
             "Warm-up duration in seconds")
            ("result_dir",
             po::value<std::string>(&result_dir)->default_value(result_dir),
             "Directory for result CSV")
            ("result_file",
             po::value<std::string>(&result_file_name)->default_value(result_file_name),
             "Result CSV filename");

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) { std::cout << desc; return 0; }
        po::notify(vm);
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << "\n" << desc;
        return -1;
    }

    // ---- Load data ----
    uint32_t base_num, base_dim;
    efanna2e::load_meta<float>(base_data_file.c_str(), base_num, base_dim);

    uint32_t q_pts, q_dim;
    efanna2e::load_meta<float>(query_file.c_str(), q_pts, q_dim);
    float *query_data_raw = nullptr;
    efanna2e::load_data<float>(query_file.c_str(), q_pts, q_dim, query_data_raw);
    // data_align may change q_dim to the aligned value
    float *query_data = efanna2e::data_align(query_data_raw, q_pts, q_dim);

    uint32_t gt_pts, gt_dim;
    uint32_t *gt_ids = nullptr;
    // Use load_meta (not load_gt_meta) because our GT files are IDs-only.
    // load_gt_meta expects IDs+dists (checks points_num*2), which would fail.
    efanna2e::load_meta<uint32_t>(gt_file.c_str(), gt_pts, gt_dim);
    efanna2e::load_gt_data<uint32_t>(gt_file.c_str(), gt_pts, gt_dim, gt_ids);

    if (q_pts != gt_pts) {
        std::cerr << "WARNING: query count (" << q_pts << ") != GT count (" << gt_pts
                  << "). Using minimum.\n";
        q_pts = std::min(q_pts, gt_pts);
    }
    if (gt_dim < k) {
        std::cerr << "WARNING: GT dimension (" << gt_dim << ") < k (" << k
                  << "). Recall may be underestimated.\n";
    }

    // ---- Metric ----
    efanna2e::Metric dist_metric = efanna2e::INNER_PRODUCT;
    if      (dist_str == "l2")     dist_metric = efanna2e::L2;
    else if (dist_str == "cosine") dist_metric = efanna2e::COSINE;
    std::cout << "Distance metric: " << dist_str << "\n";

    // ---- Load index ----
    std::cout << "\n=== Loading RoarGraph Index ===\n";
    efanna2e::IndexBipartite index(q_dim, base_num, dist_metric, nullptr);
    index.LoadSearchNeededData(base_data_file.c_str(), "");  // no sampled-query file needed for search
    std::cout << "Loading projection graph: " << projection_index_file << "\n";
    index.LoadProjectionGraph(projection_index_file.c_str());

    if (index.need_normalize) {
        std::cout << "Normalizing query data...\n";
        for (uint32_t i = 0; i < q_pts; ++i)
            efanna2e::normalize<float>(query_data + (size_t)i * q_dim, q_dim);
    }

    index.InitVisitedListPool(num_threads);

    // ---- Print config ----
    std::cout << "\n=== Runtime Test Configuration ===\n"
              << "  Base data      : " << base_data_file << " (" << base_num << " pts, dim=" << base_dim << ")\n"
              << "  Query file     : " << query_file << " (" << q_pts << " queries)\n"
              << "  GT file        : " << gt_file << "\n"
              << "  Index          : " << projection_index_file << "\n"
              << "  k              : " << k << "\n"
              << "  L_pq           : " << L_pq << "\n"
              << "  Search threads : " << num_threads << "\n"
              << "  Target QPS     : " << HyperParams::target_qps << "\n"
              << "  Duration       : " << duration_min << " minutes\n"
              << "  Warm-up        : " << warmup_sec << " seconds\n\n";

    // ---- Warm-up ----
    std::cout << "=== Warm-up Phase (" << warmup_sec << " s) ===\n";
    {
        efanna2e::Parameters wp;
        wp.Set<uint32_t>("L_pq", L_pq);
        std::vector<uint32_t> wres(k);
        std::vector<float>    wdists(k);
        auto warmup_start = std::chrono::steady_clock::now();
        size_t wi = 0;
        while (true) {
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - warmup_start).count();
            if (elapsed >= warmup_sec) break;
            size_t qid = 0;
            index.SearchRoarGraph(query_data + (wi % q_pts) * q_dim, k, qid, wp,
                                  wres.data(), wdists);
            ++wi;
        }
        std::cout << "Warm-up complete (" << wi << " queries).\n\n";
    }

    // ---- Create result CSV ----
    std::string result_path = result_dir + "/" + result_file_name;
    {
        std::ofstream out(result_path);
        if (!out.is_open()) {
            std::cerr << "ERROR: Cannot open result file: " << result_path << "\n";
            return 1;
        }
        out << "timestamp,minute,query_count,qps,avg_recall,avg_cmps,"
               "avg_latency_ms,p95_latency_ms,p99_latency_ms,total_searches\n";
    }

    // ---- Launch threads ----
    std::vector<std::thread> search_threads;
    for (size_t t = 0; t < num_threads; ++t) {
        search_threads.emplace_back(TestThread,
                                    &index,
                                    query_data, gt_ids,
                                    q_pts, gt_dim, q_dim,
                                    k, L_pq,
                                    t, num_threads);
    }
    std::thread stats_thread(StatisticsThread, result_path);

    std::cout << "=== Test Started (" << duration_min << " minutes) ===\n";

    // ---- Run ----
    std::this_thread::sleep_for(std::chrono::minutes(duration_min));

    // ---- Stop ----
    std::cout << "\n=== Stopping Test ===\n";
    stop_test.store(true);

    for (auto &t : search_threads) t.join();
    stats_thread.join();

    // ---- Summary ----
    std::cout << "\n=== Test Complete ===\n"
              << "  Total searches : " << total_searches.load() << "\n"
              << "  Results saved  : " << result_path << "\n";

    delete[] query_data;
    delete[] gt_ids;
    return 0;
}
