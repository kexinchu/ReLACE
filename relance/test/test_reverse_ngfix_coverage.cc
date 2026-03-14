/**
 * Experiment: Measure coverage of InsertPoint candidates for reverse NGFix edges.
 *
 * When a new node X is inserted, InsertPoint returns ~efC candidates sorted by distance.
 * candidates[0..M0-1] become base neighbors (bidirectional).
 * candidates[M0..M0+R] are "near but not connected" — potential reverse edge targets.
 *
 * Question: For queries that should find X but can't (via normal ef search),
 * does the normal search visit any of candidates[M0..M0+R]?
 * If yes → adding a reverse edge from that candidate to X would directly help.
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <atomic>
#include <fstream>

using namespace ours;

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--base_index_path" && i+1 < argc)       args["base_index_path"] = argv[++i];
        if (a == "--additional_vector_path" && i+1 < argc) args["additional_vector_path"] = argv[++i];
        if (a == "--test_query_path" && i+1 < argc)        args["test_query_path"] = argv[++i];
        if (a == "--metric" && i+1 < argc)                 args["metric"] = argv[++i];
        if (a == "--num_inserts" && i+1 < argc)            args["num_inserts"] = argv[++i];
        if (a == "--num_test_queries" && i+1 < argc)       args["num_test_queries"] = argv[++i];
        if (a == "--efC" && i+1 < argc)                    args["efC"] = argv[++i];
        if (a == "--ef_search" && i+1 < argc)              args["ef_search"] = argv[++i];
        if (a == "--ef_high" && i+1 < argc)                args["ef_high"] = argv[++i];
        if (a == "--K" && i+1 < argc)                      args["K"] = argv[++i];
        if (a == "--test_gt_path" && i+1 < argc)          args["test_gt_path"] = argv[++i];
    }

    std::string base_index_path       = args["base_index_path"];
    std::string additional_vector_path = args["additional_vector_path"];
    std::string test_query_path       = args["test_query_path"];
    std::string metric_str  = args.count("metric") ? args["metric"] : "ip_float";
    size_t num_inserts      = args.count("num_inserts") ? std::stoul(args["num_inserts"]) : 50000;
    size_t num_test_queries = args.count("num_test_queries") ? std::stoul(args["num_test_queries"]) : 10000;
    size_t efC              = args.count("efC") ? std::stoul(args["efC"]) : 2000;
    size_t ef_search        = args.count("ef_search") ? std::stoul(args["ef_search"]) : 1000;
    size_t ef_high          = args.count("ef_high") ? std::stoul(args["ef_high"]) : 5000;
    size_t k                = args.count("K") ? std::stoul(args["K"]) : 100;

    if (base_index_path.empty() || additional_vector_path.empty() || test_query_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " --base_index_path PATH --additional_vector_path PATH --test_query_path PATH\n"
                  << "  [--metric ip_float] [--num_inserts 50000] [--num_test_queries 10000]\n"
                  << "  [--efC 2000] [--ef_search 1000] [--ef_high 5000] [--K 100]\n";
        return 1;
    }

    Metric metric;
    if (metric_str == "ip_float")       metric = IP_float;
    else if (metric_str == "l2_float")  metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    // ===== Load base index =====
    std::cout << "=== Loading base index ===" << std::endl;
    auto* index = new HNSW_Ours<float>(metric, base_index_path, false);
    size_t dim = index->dim;
    size_t original_n = index->n;
    // Infer M0 from the first node's base graph neighbors
    auto [nb0, sz0, st0] = index->getBaseGraphNeighbors(0);
    size_t M0 = 32;  // default: 2*M where M=16
    std::cout << "Loaded: n=" << original_n << ", dim=" << dim
              << ", M0=" << M0 << " (assumed)" << std::endl;

    // Resize if needed
    size_t needed = original_n + num_inserts + 1000;
    if (needed > index->max_elements) {
        std::cout << "Resizing index: " << index->max_elements << " -> " << needed << std::endl;
        index->resize(needed);
    }

    // ===== Load additional vectors =====
    std::cout << "\n=== Loading additional vectors ===" << std::endl;
    size_t add_num = 0, add_dim = 0;
    auto* additional = LoadData<float>(additional_vector_path, add_num, add_dim);
    num_inserts = std::min(num_inserts, add_num);
    std::cout << "Loaded " << add_num << " additional vectors, using " << num_inserts << std::endl;

    // ===== Phase 1: Insert new nodes, save candidates =====
    std::cout << "\n=== Phase 1: Inserting " << num_inserts << " new nodes (parallel) ===" << std::endl;

    size_t max_save = 600;  // Save top 600 candidates (covers R up to ~570)
    struct InsertInfo {
        id_t node_id;
        std::vector<id_t> candidate_ids;  // sorted by distance from InsertPoint search
    };
    std::vector<InsertInfo> insert_infos(num_inserts);

    auto t_insert_start = std::chrono::high_resolution_clock::now();
    std::atomic<size_t> insert_progress{0};

    #pragma omp parallel for schedule(dynamic) num_threads(32)
    for (size_t i = 0; i < num_inserts; i++) {
        id_t new_id = original_n + i;
        float* vec = additional + i * dim;
        auto candidates = index->InsertPoint(new_id, efC, vec);

        insert_infos[i].node_id = new_id;
        size_t save_count = std::min(candidates.size(), max_save);
        insert_infos[i].candidate_ids.reserve(save_count);
        for (size_t j = 0; j < save_count; j++) {
            insert_infos[i].candidate_ids.push_back(candidates[j].second);
        }

        size_t p = insert_progress.fetch_add(1) + 1;
        if (p % 50000 == 0) {
            auto t_now = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(t_now - t_insert_start).count() / 1000.0;
            #pragma omp critical
            std::cout << "  Inserted " << p << "/" << num_inserts
                      << " (" << std::fixed << std::setprecision(1) << elapsed << "s)" << std::endl;
        }
    }
    auto t_insert_end = std::chrono::high_resolution_clock::now();
    double insert_sec = std::chrono::duration_cast<std::chrono::milliseconds>(t_insert_end - t_insert_start).count() / 1000.0;
    std::cout << "Insertion done. Time: " << std::fixed << std::setprecision(1) << insert_sec << "s" << std::endl;
    std::cout << "Index size after insert: " << index->n.load() << std::endl;

    // Build lookup: new_node_id → insert_info index
    std::unordered_map<id_t, size_t> new_node_to_idx;
    new_node_to_idx.reserve(num_inserts);
    for (size_t i = 0; i < num_inserts; i++) {
        new_node_to_idx[insert_infos[i].node_id] = i;
    }

    // ===== Load test queries =====
    std::cout << "\n=== Loading test queries ===" << std::endl;
    size_t test_num = 0, test_dim = 0;
    auto* test_queries = LoadData<float>(test_query_path, test_num, test_dim);
    num_test_queries = std::min(num_test_queries, test_num);
    std::cout << "Using " << num_test_queries << " test queries" << std::endl;

    // ===== Phase 1.5: Old node recall (using pre-computed GT) =====
    std::string test_gt_path = args.count("test_gt_path") ? args["test_gt_path"] : "";
    int* test_gt = nullptr;
    size_t gt_num = 0, gt_dim = 0;
    if (!test_gt_path.empty()) {
        test_gt = LoadData<int>(test_gt_path, gt_num, gt_dim);
        std::cout << "\n=== Phase 1.5: Old node recall AFTER " << num_inserts << " inserts ===" << std::endl;
        size_t nq_recall = std::min({num_test_queries, gt_num});
        std::vector<float> recalls(nq_recall);
        #pragma omp parallel for schedule(dynamic, 256) num_threads(16)
        for (size_t i = 0; i < nq_recall; i++) {
            float* q = test_queries + i * dim;
            int* g = test_gt + i * gt_dim;
            size_t ndc = 0;
            auto results = index->searchKnn(q, k, ef_search, ndc);
            std::unordered_set<id_t> gt_set;
            for (size_t j = 0; j < std::min(k, gt_dim); j++) gt_set.insert(g[j]);
            size_t hit = 0;
            for (auto& [d, id] : results) {
                if (gt_set.count(id)) hit++;
            }
            recalls[i] = (float)hit / std::min(k, gt_dim);
        }
        double sum = 0;
        for (size_t i = 0; i < nq_recall; i++) sum += recalls[i];
        std::cout << "Old node recall (K=" << k << ", ef=" << ef_search << "): "
                  << std::fixed << std::setprecision(6) << (sum / nq_recall)
                  << " (over " << nq_recall << " queries)" << std::endl;
    }

    // ===== Phase 2: Measure coverage =====
    std::cout << "\n=== Phase 2: Measuring reverse edge coverage ===" << std::endl;
    std::cout << "For each query: ef_high=" << ef_high << " (pseudo GT) vs ef_search="
              << ef_search << " (normal), K=" << k << std::endl;

    std::vector<size_t> R_values = {4, 8, 16, 32, 64, 128, 256, 512};

    // Per-R coverage stats (against top-k normal results)
    struct RStats {
        std::atomic<size_t> covered{0};
        std::atomic<size_t> total{0};
    };
    std::vector<RStats> r_stats_topk(R_values.size());
    // Per-R coverage stats (against top-ef extended results — proxy for visited nodes)
    std::vector<RStats> r_stats_ext(R_values.size());

    // Global stats
    std::atomic<size_t> total_new_in_pseudogt{0};
    std::atomic<size_t> total_new_found{0};
    std::atomic<size_t> total_new_missed{0};
    std::atomic<size_t> queries_with_new_in_gt{0};
    std::atomic<size_t> queries_with_missed_new{0};

    // Also measure: among found new nodes, how many were in candidates[0..M0]?
    std::atomic<size_t> found_via_base{0};

    auto t_search_start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic, 64) num_threads(16)
    for (size_t qi = 0; qi < num_test_queries; qi++) {
        float* q = test_queries + qi * dim;
        size_t ndc1 = 0, ndc2 = 0;

        // High-ef search → pseudo GT (what SHOULD be found)
        auto pseudo_gt = index->searchKnn(q, k, ef_high, ndc1);

        // Normal-ef search → extended results (top ef_search, proxy for visited nodes)
        auto extended = index->searchKnn(q, ef_search, ef_search, ndc2);

        // Build sets
        std::unordered_set<id_t> topk_set;       // top-k from normal search
        std::unordered_set<id_t> extended_set;    // top-ef from normal search (proxy for visited)
        for (size_t i = 0; i < std::min(extended.size(), k); i++) {
            topk_set.insert(extended[i].second);
        }
        for (auto& [d, id] : extended) {
            extended_set.insert(id);
        }

        // Find new nodes in pseudo GT
        bool has_new = false;
        bool has_missed = false;
        for (auto& [d, id] : pseudo_gt) {
            if (id < original_n) continue;  // not a new node
            has_new = true;
            total_new_in_pseudogt.fetch_add(1);

            bool in_topk = topk_set.count(id) > 0;
            if (in_topk) {
                total_new_found.fetch_add(1);
                // Check if found via base neighbors
                auto it = new_node_to_idx.find(id);
                if (it != new_node_to_idx.end()) {
                    auto& info = insert_infos[it->second];
                    for (size_t j = 0; j < std::min((size_t)M0, info.candidate_ids.size()); j++) {
                        if (topk_set.count(info.candidate_ids[j])) {
                            found_via_base.fetch_add(1);
                            break;
                        }
                    }
                }
                continue;
            }

            // This new node was MISSED by normal search
            has_missed = true;
            total_new_missed.fetch_add(1);

            auto it = new_node_to_idx.find(id);
            if (it == new_node_to_idx.end()) continue;
            auto& info = insert_infos[it->second];

            // For each R value, check coverage
            for (size_t ri = 0; ri < R_values.size(); ri++) {
                size_t R = R_values[ri];
                size_t end_idx = std::min(M0 + R, info.candidate_ids.size());
                bool covered_topk = false;
                bool covered_ext = false;

                for (size_t j = M0; j < end_idx; j++) {
                    id_t cand = info.candidate_ids[j];
                    if (!covered_topk && topk_set.count(cand))    covered_topk = true;
                    if (!covered_ext  && extended_set.count(cand)) covered_ext = true;
                    if (covered_topk && covered_ext) break;
                }

                r_stats_topk[ri].total.fetch_add(1);
                if (covered_topk) r_stats_topk[ri].covered.fetch_add(1);

                r_stats_ext[ri].total.fetch_add(1);
                if (covered_ext) r_stats_ext[ri].covered.fetch_add(1);
            }
        }

        if (has_new)    queries_with_new_in_gt.fetch_add(1);
        if (has_missed) queries_with_missed_new.fetch_add(1);

        if ((qi + 1) % 2000 == 0) {
            #pragma omp critical
            std::cout << "  Processed " << (qi+1) << "/" << num_test_queries
                      << " queries, missed so far: " << total_new_missed.load() << std::endl;
        }
    }

    auto t_search_end = std::chrono::high_resolution_clock::now();
    double search_sec = std::chrono::duration_cast<std::chrono::milliseconds>(t_search_end - t_search_start).count() / 1000.0;

    // ===== Report Results =====
    std::cout << "\n========================================" << std::endl;
    std::cout << "REVERSE NGFIX COVERAGE ANALYSIS" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Base index: " << original_n << " nodes" << std::endl;
    std::cout << "New nodes inserted: " << num_inserts << std::endl;
    std::cout << "Test queries: " << num_test_queries << std::endl;
    std::cout << "efC=" << efC << ", ef_search=" << ef_search
              << ", ef_high=" << ef_high << ", K=" << k << ", M0=" << M0 << std::endl;
    std::cout << "Search time: " << std::fixed << std::setprecision(1) << search_sec << "s" << std::endl;

    size_t t_gt  = total_new_in_pseudogt.load();
    size_t t_fnd = total_new_found.load();
    size_t t_mis = total_new_missed.load();
    std::cout << "\n--- New Node Reachability ---" << std::endl;
    std::cout << "Queries with new nodes in pseudo-GT: " << queries_with_new_in_gt.load()
              << " / " << num_test_queries << std::endl;
    std::cout << "Queries with MISSED new nodes:       " << queries_with_missed_new.load()
              << " / " << num_test_queries << std::endl;
    std::cout << "Total new node appearances in GT:     " << t_gt << std::endl;
    std::cout << "  Found by normal search:             " << t_fnd
              << " (" << std::fixed << std::setprecision(1) << (t_gt > 0 ? 100.0*t_fnd/t_gt : 0) << "%)" << std::endl;
    std::cout << "  Missed by normal search:            " << t_mis
              << " (" << std::fixed << std::setprecision(1) << (t_gt > 0 ? 100.0*t_mis/t_gt : 0) << "%)" << std::endl;

    std::cout << "\n--- Coverage: candidates[M0..M0+R] in TOP-K normal results ---" << std::endl;
    std::cout << "(If search result contains a candidate, reverse edge would help)" << std::endl;
    std::cout << std::left << std::setw(8) << "R"
              << std::setw(12) << "Covered"
              << std::setw(12) << "Missed"
              << std::setw(14) << "Coverage%" << std::endl;
    std::cout << std::string(46, '-') << std::endl;
    for (size_t ri = 0; ri < R_values.size(); ri++) {
        size_t c = r_stats_topk[ri].covered.load();
        size_t t = r_stats_topk[ri].total.load();
        double pct = t > 0 ? 100.0 * c / t : 0;
        std::cout << std::left << std::setw(8) << R_values[ri]
                  << std::setw(12) << c
                  << std::setw(12) << t
                  << std::fixed << std::setprecision(2) << pct << "%" << std::endl;
    }

    std::cout << "\n--- Coverage: candidates[M0..M0+R] in TOP-EF extended results ---" << std::endl;
    std::cout << "(Proxy for 'search visited this node')" << std::endl;
    std::cout << std::left << std::setw(8) << "R"
              << std::setw(12) << "Covered"
              << std::setw(12) << "Missed"
              << std::setw(14) << "Coverage%" << std::endl;
    std::cout << std::string(46, '-') << std::endl;
    for (size_t ri = 0; ri < R_values.size(); ri++) {
        size_t c = r_stats_ext[ri].covered.load();
        size_t t = r_stats_ext[ri].total.load();
        double pct = t > 0 ? 100.0 * c / t : 0;
        std::cout << std::left << std::setw(8) << R_values[ri]
                  << std::setw(12) << c
                  << std::setw(12) << t
                  << std::fixed << std::setprecision(2) << pct << "%" << std::endl;
    }

    std::cout << "\n========================================" << std::endl;

    delete[] additional;
    delete[] test_queries;
    if (test_gt) delete[] test_gt;
    delete index;
    return 0;
}
