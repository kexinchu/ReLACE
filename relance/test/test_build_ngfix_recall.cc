/**
 * Build HNSW_Ours from base vectors, test recall before/after NGFixOptimized.
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <atomic>

using namespace ours;

float CalculateRecall(const std::vector<std::pair<float, id_t>>& results, int* gt, size_t k) {
    std::unordered_set<id_t> gt_set;
    for (size_t i = 0; i < k; ++i) gt_set.insert(gt[i]);
    size_t acc = 0;
    for (const auto& p : results) {
        if (gt_set.count(p.second)) { acc++; gt_set.erase(p.second); }
    }
    return (float)acc / k;
}

double TestRecall(HNSW_Ours<float>* index, float* queries, int* gt, size_t gt_dim,
                  size_t num_queries, size_t dim, size_t k, size_t ef_search) {
    std::vector<float> per_query_recall(num_queries);
    auto t_start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic, 256) num_threads(16)
    for (size_t i = 0; i < num_queries; ++i) {
        float* q = queries + i * dim;
        int* g   = gt + i * gt_dim;
        size_t ndc = 0;
        auto results = index->searchKnn(q, k, ef_search, ndc);
        per_query_recall[i] = CalculateRecall(results, g, k);
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count() / 1000.0;

    double sum = 0;
    for (size_t i = 0; i < num_queries; ++i) sum += per_query_recall[i];
    double avg = sum / num_queries;

    std::cout << "  Queries: " << num_queries << ", Recall: " << std::fixed << std::setprecision(6) << avg
              << ", Time: " << std::setprecision(2) << sec << "s, QPS: " << std::setprecision(0) << (num_queries / sec) << std::endl;
    return avg;
}

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--base_data_path" && i+1 < argc)       args["base_data_path"] = argv[++i];
        if (a == "--base_index_path" && i+1 < argc)       args["base_index_path"] = argv[++i];
        if (a == "--output_index_path" && i+1 < argc)     args["output_index_path"] = argv[++i];
        if (a == "--train_query_path" && i+1 < argc)      args["train_query_path"] = argv[++i];
        if (a == "--train_gt_path" && i+1 < argc)         args["train_gt_path"] = argv[++i];
        if (a == "--test_query_path" && i+1 < argc)       args["test_query_path"] = argv[++i];
        if (a == "--test_gt_path" && i+1 < argc)          args["test_gt_path"] = argv[++i];
        if (a == "--metric" && i+1 < argc)                args["metric"] = argv[++i];
        if (a == "--M" && i+1 < argc)                     args["M"] = argv[++i];
        if (a == "--MEX" && i+1 < argc)                   args["MEX"] = argv[++i];
        if (a == "--efC" && i+1 < argc)                   args["efC"] = argv[++i];
        if (a == "--K" && i+1 < argc)                     args["K"] = argv[++i];
        if (a == "--ef_search" && i+1 < argc)             args["ef_search"] = argv[++i];
        if (a == "--num_test_queries" && i+1 < argc)      args["num_test_queries"] = argv[++i];
        if (a == "--min_eh_first")                          args["min_eh_first"] = "1";
    }

    std::string base_data_path    = args["base_data_path"];
    std::string base_index_path   = args.count("base_index_path") ? args["base_index_path"] : "";
    std::string output_index_path = args["output_index_path"];
    std::string train_query_path  = args["train_query_path"];
    std::string train_gt_path     = args["train_gt_path"];
    std::string test_query_path   = args["test_query_path"];
    std::string test_gt_path      = args["test_gt_path"];
    std::string metric_str        = args.count("metric") ? args["metric"] : "ip_float";
    size_t M                      = args.count("M") ? std::stoul(args["M"]) : 16;
    size_t MEX                    = args.count("MEX") ? std::stoul(args["MEX"]) : 48;
    size_t efC                    = args.count("efC") ? std::stoul(args["efC"]) : 500;
    size_t k                      = args.count("K") ? std::stoul(args["K"]) : 100;
    size_t ef_search              = args.count("ef_search") ? std::stoul(args["ef_search"]) : 1000;
    size_t num_test_queries       = args.count("num_test_queries") ? std::stoul(args["num_test_queries"]) : 100000;
    bool min_eh_first             = args.count("min_eh_first") > 0;

    Metric metric;
    if (metric_str == "ip_float")       metric = IP_float;
    else if (metric_str == "l2_float")  metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    HNSW_Ours<float>* index = nullptr;
    size_t vecdim = 0;

    // ===== Phase 1: Build or Load Index =====
    if (!base_index_path.empty()) {
        // Load existing index
        std::cout << "=== Phase 1: Loading existing index ===" << std::endl;
        std::cout << "Path: " << base_index_path << std::endl;
        index = new HNSW_Ours<float>(metric, base_index_path, false);
        vecdim = index->dim;
        std::cout << "Loaded. n=" << index->n << ", dim=" << vecdim << std::endl;
    } else if (!base_data_path.empty()) {
        // Build from vectors
        std::cout << "=== Phase 1: Building HNSW_Ours from base vectors ===" << std::endl;
        std::cout << "Data: " << base_data_path << std::endl;
        std::cout << "M=" << M << ", MEX=" << MEX << ", efC=" << efC << std::endl;

        size_t base_number = 0;
        auto base_data = LoadData<float>(base_data_path, base_number, vecdim);
        std::cout << "Loaded " << base_number << " vectors, dim=" << vecdim << std::endl;

        auto build_start = std::chrono::high_resolution_clock::now();
        index = new HNSW_Ours<float>(metric, vecdim, base_number, M, MEX);
        index->InsertPoint(0, efC, base_data);

        #pragma omp parallel for schedule(dynamic) num_threads(32)
        for (size_t i = 1; i < base_number; ++i) {
            index->InsertPoint(i, efC, base_data + i * vecdim);
            if (i % 500000 == 0) {
                #pragma omp critical
                std::cout << "  Inserted " << i << " / " << base_number << std::endl;
            }
        }
        auto build_end = std::chrono::high_resolution_clock::now();
        double build_sec = std::chrono::duration_cast<std::chrono::milliseconds>(build_end - build_start).count() / 1000.0;
        std::cout << "Build complete. n=" << index->n << ", time=" << std::fixed << std::setprecision(1) << build_sec << "s" << std::endl;

        // Save base index
        std::string base_save = output_index_path + ".base";
        std::cout << "Saving base index to: " << base_save << std::endl;
        index->StoreIndex(base_save);
        std::cout << "Base index saved." << std::endl;

        delete[] base_data;
    } else {
        std::cerr << "ERROR: Provide --base_data_path or --base_index_path\n";
        return 1;
    }

    // ===== Phase 2: Load test data =====
    std::cout << "\n=== Phase 2: Loading test data ===" << std::endl;
    size_t test_number = 0, test_dim = 0;
    auto test_query = LoadData<float>(test_query_path, test_number, test_dim);
    std::cout << "Loaded " << test_number << " test queries" << std::endl;

    size_t test_gt_number = 0, test_gt_dim = 0;
    auto test_gt = LoadData<int>(test_gt_path, test_gt_number, test_gt_dim);
    std::cout << "Loaded " << test_gt_number << " test GT" << std::endl;

    size_t nq = std::min({test_number, test_gt_number, num_test_queries});

    // ===== Phase 3: Test recall BEFORE NGFix =====
    std::cout << "\n=== Phase 3: Recall BEFORE NGFixOptimized ===" << std::endl;
    double recall_before = TestRecall(index, test_query, test_gt, test_gt_dim, nq, vecdim, k, ef_search);

    // ===== Phase 4: Apply NGFixOptimized =====
    std::cout << "\n=== Phase 4: NGFixOptimized Repair ===" << std::endl;
    size_t train_number = 0, train_dim = 0;
    auto train_query = LoadData<float>(train_query_path, train_number, train_dim);
    std::cout << "Loaded " << train_number << " training queries" << std::endl;

    size_t train_gt_number = 0, train_gt_dim = 0;
    auto train_gt = LoadData<int>(train_gt_path, train_gt_number, train_gt_dim);
    std::cout << "Loaded " << train_gt_number << " training GT" << std::endl;

    size_t num_train = std::min(train_number, train_gt_number);
    std::cout << "Running NGFixOptimized on " << num_train << " queries"
              << (min_eh_first ? " (min EH first)" : " (max EH first)") << "..." << std::endl;

    std::atomic<size_t> total_edges_added{0};
    std::atomic<size_t> progress{0};
    auto repair_start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic, 16) num_threads(16)
    for (size_t i = 0; i < num_train; ++i) {
        float* q = train_query + i * train_dim;
        int*   g = train_gt + i * train_gt_dim;
        size_t Nq = std::min(train_gt_dim, k);
        try {
            size_t edges = index->NGFixOptimized(q, g, Nq, Nq, min_eh_first);
            total_edges_added.fetch_add(edges);
        } catch (...) {}

        size_t p = progress.fetch_add(1) + 1;
        if (p % 100000 == 0) {
            #pragma omp critical
            std::cout << "  NGFix: " << p << "/" << num_train
                      << ", edges added: " << total_edges_added.load() << std::endl;
        }
    }

    auto repair_end = std::chrono::high_resolution_clock::now();
    double repair_sec = std::chrono::duration_cast<std::chrono::milliseconds>(repair_end - repair_start).count() / 1000.0;
    std::cout << "NGFixOptimized done. Edges added: " << total_edges_added.load()
              << ", Time: " << std::fixed << std::setprecision(1) << repair_sec << "s" << std::endl;

    // ===== Phase 5: Test recall AFTER NGFix =====
    std::cout << "\n=== Phase 5: Recall AFTER NGFixOptimized ===" << std::endl;
    double recall_after = TestRecall(index, test_query, test_gt, test_gt_dim, nq, vecdim, k, ef_search);

    // ===== Phase 6: Save repaired index =====
    if (!output_index_path.empty()) {
        std::cout << "\n=== Phase 6: Saving repaired index ===" << std::endl;
        index->StoreIndex(output_index_path);
        std::cout << "Saved to: " << output_index_path << std::endl;
    }

    // ===== Summary =====
    std::cout << "\n========================================" << std::endl;
    std::cout << "SUMMARY" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Recall BEFORE NGFix: " << std::fixed << std::setprecision(6) << recall_before << std::endl;
    std::cout << "Recall AFTER  NGFix: " << std::fixed << std::setprecision(6) << recall_after << std::endl;
    std::cout << "Improvement:         " << std::fixed << std::setprecision(6) << (recall_after - recall_before) << std::endl;
    std::cout << "Edges added:         " << total_edges_added.load() << std::endl;
    std::cout << "========================================" << std::endl;

    delete[] test_query;
    delete[] test_gt;
    delete[] train_query;
    delete[] train_gt;
    delete index;
    return 0;
}
