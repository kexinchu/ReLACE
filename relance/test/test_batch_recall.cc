/**
 * Test batch recall: load an index, search all queries, report overall recall
 * and per-batch recall (e.g., every 80k queries).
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
        if (a == "--index_path" && i+1 < argc)   args["index_path"] = argv[++i];
        if (a == "--query_path" && i+1 < argc)    args["query_path"] = argv[++i];
        if (a == "--gt_path" && i+1 < argc)       args["gt_path"] = argv[++i];
        if (a == "--metric" && i+1 < argc)        args["metric"] = argv[++i];
        if (a == "--K" && i+1 < argc)             args["K"] = argv[++i];
        if (a == "--ef_search" && i+1 < argc)     args["ef_search"] = argv[++i];
        if (a == "--batch_size" && i+1 < argc)    args["batch_size"] = argv[++i];
        if (a == "--num_queries" && i+1 < argc)   args["num_queries"] = argv[++i];
        if (a == "--output" && i+1 < argc)        args["output"] = argv[++i];
    }

    std::string index_path  = args["index_path"];
    std::string query_path  = args["query_path"];
    std::string gt_path     = args["gt_path"];
    std::string metric_str  = args.count("metric") ? args["metric"] : "ip_float";
    size_t k                = args.count("K") ? std::stoul(args["K"]) : 100;
    size_t ef_search        = args.count("ef_search") ? std::stoul(args["ef_search"]) : 1000;
    size_t batch_size       = args.count("batch_size") ? std::stoul(args["batch_size"]) : 80000;
    size_t max_queries      = args.count("num_queries") ? std::stoul(args["num_queries"]) : 0; // 0 = all
    std::string output_file = args.count("output") ? args["output"] : "";

    if (index_path.empty() || query_path.empty() || gt_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " --index_path PATH --query_path PATH --gt_path PATH\n"
                  << "  [--metric ip_float|l2_float] [--K 100] [--ef_search 1000]\n"
                  << "  [--batch_size 80000] [--num_queries 0] [--output results.csv]\n";
        return 1;
    }

    std::cout << "=== Batch Recall Test ===" << std::endl;
    std::cout << "Index:      " << index_path << std::endl;
    std::cout << "Queries:    " << query_path << std::endl;
    std::cout << "GT:         " << gt_path << std::endl;
    std::cout << "K:          " << k << std::endl;
    std::cout << "ef_search:  " << ef_search << std::endl;
    std::cout << "Batch size: " << batch_size << std::endl;
    std::cout << std::endl;

    // Determine metric
    Metric metric;
    if (metric_str == "ip_float")       metric = IP_float;
    else if (metric_str == "l2_float")  metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    // Load queries
    size_t query_number = 0, query_dim = 0;
    auto query_data = LoadData<float>(query_path, query_number, query_dim);
    std::cout << "Loaded " << query_number << " queries, dim=" << query_dim << std::endl;

    // Load GT
    size_t gt_number = 0, gt_dim = 0;
    auto gt_data = LoadData<int>(gt_path, gt_number, gt_dim);
    std::cout << "Loaded " << gt_number << " GT entries, dim=" << gt_dim << std::endl;

    // Determine actual query count
    size_t num_queries = std::min(query_number, gt_number);
    if (max_queries > 0 && max_queries < num_queries) num_queries = max_queries;
    std::cout << "Testing " << num_queries << " queries" << std::endl;

    if (gt_dim < k) {
        std::cerr << "WARNING: GT dim (" << gt_dim << ") < K (" << k << ")\n";
    }

    // Load index
    std::cout << "\n=== Loading Index ===" << std::endl;
    HNSW_Ours<float>* index = nullptr;
    try {
        index = new HNSW_Ours<float>(metric, index_path, false);
        std::cout << "Index dim: " << index->dim << ", Query dim: " << query_dim << std::endl;
        if (index->dim != query_dim) {
            std::cerr << "ERROR: Dimension mismatch!\n";
            delete[] query_data; delete[] gt_data; delete index;
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR loading index: " << e.what() << std::endl;
        delete[] query_data; delete[] gt_data;
        return 1;
    }

    // Search all queries with OpenMP parallelism
    std::cout << "\n=== Searching ===" << std::endl;
    std::vector<float> per_query_recall(num_queries);

    auto t_start = std::chrono::high_resolution_clock::now();

    #pragma omp parallel for schedule(dynamic, 256) num_threads(16)
    for (size_t i = 0; i < num_queries; ++i) {
        float* query = query_data + i * query_dim;
        int*   gt    = gt_data + i * gt_dim;
        size_t ndc   = 0;
        auto results = index->searchKnn(query, k, ef_search, ndc);
        per_query_recall[i] = CalculateRecall(results, gt, k);

        if ((i + 1) % 100000 == 0) {
            #pragma omp critical
            std::cout << "  Processed " << (i + 1) << " / " << num_queries << " queries" << std::endl;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count() / 1000.0;

    // Compute overall recall
    double overall_sum = 0.0;
    for (size_t i = 0; i < num_queries; ++i) overall_sum += per_query_recall[i];
    double overall_recall = overall_sum / num_queries;

    std::cout << "\n=== Overall Results ===" << std::endl;
    std::cout << "Total queries:  " << num_queries << std::endl;
    std::cout << "Overall Recall: " << std::fixed << std::setprecision(6) << overall_recall << std::endl;
    std::cout << "Total time:     " << std::fixed << std::setprecision(2) << total_sec << " sec" << std::endl;
    std::cout << "Throughput:     " << std::fixed << std::setprecision(0) << (num_queries / total_sec) << " QPS" << std::endl;

    // Per-batch recall
    size_t num_batches = (num_queries + batch_size - 1) / batch_size;
    std::cout << "\n=== Per-Batch Recall (batch_size=" << batch_size << ", " << num_batches << " batches) ===" << std::endl;
    std::cout << std::left << std::setw(12) << "Batch"
              << std::setw(16) << "QueryRange"
              << std::setw(12) << "Count"
              << std::setw(14) << "AvgRecall" << std::endl;
    std::cout << std::string(54, '-') << std::endl;

    // Optionally write CSV
    std::ofstream csv;
    if (!output_file.empty()) {
        csv.open(output_file);
        csv << "batch_id,start_idx,end_idx,count,avg_recall\n";
    }

    for (size_t b = 0; b < num_batches; ++b) {
        size_t start = b * batch_size;
        size_t end   = std::min(start + batch_size, num_queries);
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

    // Append overall to CSV
    if (csv.is_open()) {
        csv << "overall,0," << (num_queries - 1) << "," << num_queries << ","
            << std::fixed << std::setprecision(6) << overall_recall << "\n";
        csv.close();
        std::cout << "\nResults saved to: " << output_file << std::endl;
    }

    delete index;
    delete[] query_data;
    delete[] gt_data;
    return 0;
}
