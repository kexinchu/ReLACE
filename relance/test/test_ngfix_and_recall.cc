/**
 * Load an index, run NGFixOptimized with training queries, save the repaired index,
 * then test recall with test queries (with per-batch reporting).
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

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--base_index_path" && i+1 < argc)     args["base_index_path"] = argv[++i];
        if (a == "--output_index_path" && i+1 < argc)    args["output_index_path"] = argv[++i];
        if (a == "--train_query_path" && i+1 < argc)     args["train_query_path"] = argv[++i];
        if (a == "--train_gt_path" && i+1 < argc)        args["train_gt_path"] = argv[++i];
        if (a == "--test_query_path" && i+1 < argc)      args["test_query_path"] = argv[++i];
        if (a == "--test_gt_path" && i+1 < argc)         args["test_gt_path"] = argv[++i];
        if (a == "--metric" && i+1 < argc)               args["metric"] = argv[++i];
        if (a == "--K" && i+1 < argc)                    args["K"] = argv[++i];
        if (a == "--ef_search" && i+1 < argc)            args["ef_search"] = argv[++i];
        if (a == "--num_test_queries" && i+1 < argc)     args["num_test_queries"] = argv[++i];
        if (a == "--batch_size" && i+1 < argc)           args["batch_size"] = argv[++i];
        if (a == "--output_csv" && i+1 < argc)           args["output_csv"] = argv[++i];
    }

    std::string base_index_path  = args["base_index_path"];
    std::string output_index_path = args["output_index_path"];
    std::string train_query_path = args["train_query_path"];
    std::string train_gt_path    = args["train_gt_path"];
    std::string test_query_path  = args["test_query_path"];
    std::string test_gt_path     = args["test_gt_path"];
    std::string metric_str       = args.count("metric") ? args["metric"] : "ip_float";
    size_t k                     = args.count("K") ? std::stoul(args["K"]) : 100;
    size_t ef_search             = args.count("ef_search") ? std::stoul(args["ef_search"]) : 1000;
    size_t num_test_queries      = args.count("num_test_queries") ? std::stoul(args["num_test_queries"]) : 100000;
    size_t batch_size            = args.count("batch_size") ? std::stoul(args["batch_size"]) : 80000;
    std::string output_csv       = args.count("output_csv") ? args["output_csv"] : "";

    if (base_index_path.empty() || train_query_path.empty() || train_gt_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " --base_index_path PATH --train_query_path PATH --train_gt_path PATH\n"
                  << "  --output_index_path PATH [--test_query_path PATH --test_gt_path PATH]\n"
                  << "  [--metric ip_float] [--K 100] [--ef_search 1000] [--num_test_queries 100000]\n"
                  << "  [--batch_size 80000] [--output_csv results.csv]\n";
        return 1;
    }

    Metric metric;
    if (metric_str == "ip_float")       metric = IP_float;
    else if (metric_str == "l2_float")  metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    // ===== Phase 1: Load index =====
    std::cout << "=== Phase 1: Loading Index ===" << std::endl;
    std::cout << "Index: " << base_index_path << std::endl;
    auto* index = new HNSW_Ours<float>(metric, base_index_path, false);
    size_t vecdim = index->dim;
    std::cout << "Index loaded. dim=" << vecdim << ", n=" << index->n << std::endl;

    // ===== Phase 2: Load training data and run NGFixOptimized =====
    std::cout << "\n=== Phase 2: NGFixOptimized Repair ===" << std::endl;
    size_t train_number = 0, train_dim = 0;
    auto train_query = LoadData<float>(train_query_path, train_number, train_dim);
    std::cout << "Loaded " << train_number << " training queries, dim=" << train_dim << std::endl;

    size_t train_gt_number = 0, train_gt_dim = 0;
    auto train_gt = LoadData<int>(train_gt_path, train_gt_number, train_gt_dim);
    std::cout << "Loaded " << train_gt_number << " training GT entries, dim=" << train_gt_dim << std::endl;

    size_t num_train = std::min(train_number, train_gt_number);
    std::cout << "Running NGFixOptimized on " << num_train << " queries..." << std::endl;

    std::atomic<size_t> total_edges_added{0};
    std::atomic<size_t> progress{0};
    auto repair_start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic, 16) num_threads(16)
    for (size_t i = 0; i < num_train; ++i) {
        float* query = train_query + i * train_dim;
        int*   gt    = train_gt + i * train_gt_dim;
        size_t Nq    = std::min(train_gt_dim, k);

        try {
            size_t edges = index->NGFixOptimized(query, gt, Nq, Nq);
            total_edges_added.fetch_add(edges);
        } catch (...) {
            // NGFix failure is non-fatal
        }

        size_t p = progress.fetch_add(1) + 1;
        if (p % 100000 == 0) {
            #pragma omp critical
            std::cout << "  NGFix progress: " << p << " / " << num_train
                      << ", edges added so far: " << total_edges_added.load() << std::endl;
        }
    }

    auto repair_end = std::chrono::high_resolution_clock::now();
    double repair_sec = std::chrono::duration_cast<std::chrono::milliseconds>(repair_end - repair_start).count() / 1000.0;
    std::cout << "NGFixOptimized complete!" << std::endl;
    std::cout << "  Total edges added: " << total_edges_added.load() << std::endl;
    std::cout << "  Time: " << std::fixed << std::setprecision(2) << repair_sec << " sec" << std::endl;

    // ===== Phase 3: Save repaired index =====
    if (!output_index_path.empty()) {
        std::cout << "\n=== Phase 3: Saving Repaired Index ===" << std::endl;
        std::cout << "Saving to: " << output_index_path << std::endl;
        index->StoreIndex(output_index_path);
        std::cout << "Index saved." << std::endl;
    }

    // ===== Phase 4: Test recall =====
    if (!test_query_path.empty() && !test_gt_path.empty()) {
        std::cout << "\n=== Phase 4: Testing Recall ===" << std::endl;

        size_t test_number = 0, test_dim = 0;
        auto test_query = LoadData<float>(test_query_path, test_number, test_dim);
        std::cout << "Loaded " << test_number << " test queries, dim=" << test_dim << std::endl;

        size_t test_gt_number = 0, test_gt_dim = 0;
        auto test_gt = LoadData<int>(test_gt_path, test_gt_number, test_gt_dim);
        std::cout << "Loaded " << test_gt_number << " test GT entries, dim=" << test_gt_dim << std::endl;

        size_t nq = std::min({test_number, test_gt_number, num_test_queries});
        std::cout << "Testing " << nq << " queries, K=" << k << ", ef_search=" << ef_search << std::endl;

        std::vector<float> per_query_recall(nq);
        auto t_start = std::chrono::high_resolution_clock::now();

        #pragma omp parallel for schedule(dynamic, 256) num_threads(16)
        for (size_t i = 0; i < nq; ++i) {
            float* q  = test_query + i * test_dim;
            int*   gt = test_gt + i * test_gt_dim;
            size_t ndc = 0;
            auto results = index->searchKnn(q, k, ef_search, ndc);
            per_query_recall[i] = CalculateRecall(results, gt, k);
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        double test_sec = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count() / 1000.0;

        // Overall recall
        double overall_sum = 0.0;
        for (size_t i = 0; i < nq; ++i) overall_sum += per_query_recall[i];
        double overall_recall = overall_sum / nq;

        std::cout << "\n=== Test Results ===" << std::endl;
        std::cout << "Total queries:  " << nq << std::endl;
        std::cout << "Overall Recall: " << std::fixed << std::setprecision(6) << overall_recall << std::endl;
        std::cout << "Total time:     " << std::fixed << std::setprecision(2) << test_sec << " sec" << std::endl;
        std::cout << "Throughput:     " << std::fixed << std::setprecision(0) << (nq / test_sec) << " QPS" << std::endl;

        // Per-batch recall
        size_t num_batches = (nq + batch_size - 1) / batch_size;
        std::cout << "\n=== Per-Batch Recall (batch_size=" << batch_size << ") ===" << std::endl;
        std::cout << std::left << std::setw(12) << "Batch"
                  << std::setw(16) << "QueryRange"
                  << std::setw(12) << "Count"
                  << std::setw(14) << "AvgRecall" << std::endl;
        std::cout << std::string(54, '-') << std::endl;

        std::ofstream csv;
        if (!output_csv.empty()) {
            csv.open(output_csv);
            csv << "batch_id,start_idx,end_idx,count,avg_recall\n";
        }

        for (size_t b = 0; b < num_batches; ++b) {
            size_t start = b * batch_size;
            size_t end   = std::min(start + batch_size, nq);
            size_t count = end - start;
            double batch_sum = 0.0;
            for (size_t i = start; i < end; ++i) batch_sum += per_query_recall[i];
            double batch_recall = batch_sum / count;

            std::cout << std::left << std::setw(12) << b
                      << std::setw(16) << (std::to_string(start) + "-" + std::to_string(end - 1))
                      << std::setw(12) << count
                      << std::fixed << std::setprecision(6) << batch_recall << std::endl;

            if (csv.is_open()) {
                csv << b << "," << start << "," << (end - 1) << "," << count << ","
                    << std::fixed << std::setprecision(6) << batch_recall << "\n";
            }
        }

        if (csv.is_open()) {
            csv << "overall,0," << (nq - 1) << "," << nq << ","
                << std::fixed << std::setprecision(6) << overall_recall << "\n";
            csv.close();
            std::cout << "\nResults saved to: " << output_csv << std::endl;
        }

        delete[] test_query;
        delete[] test_gt;
    }

    delete[] train_query;
    delete[] train_gt;
    delete index;
    return 0;
}
