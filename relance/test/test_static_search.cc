/**
 * Static search test: single-threaded, sweep efSearch 100→2000 (step 100)
 * Output CSV: ef_search,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,p99_latency_ms,qps
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <unordered_set>
#include <unordered_map>

using namespace ours;

float CalculateRecall(const std::vector<std::pair<float, id_t>>& results,
                      const int* gt, size_t k) {
    std::unordered_set<id_t> gt_set;
    for (size_t i = 0; i < k; ++i) gt_set.insert(gt[i]);
    size_t acc = 0;
    for (const auto& p : results) {
        if (gt_set.count(p.second)) { acc++; gt_set.erase(p.second); }
    }
    return static_cast<float>(acc) / k;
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
        if (a == "--output" && i+1 < argc)        args["output"] = argv[++i];
    }

    std::string index_path  = args["index_path"];
    std::string query_path  = args["query_path"];
    std::string gt_path     = args["gt_path"];
    std::string metric_str  = args.count("metric") ? args["metric"] : "ip_float";
    size_t k                = args.count("K") ? std::stoul(args["K"]) : 100;
    std::string output_file = args.count("output") ? args["output"] : "static_search_relance.csv";

    if (index_path.empty() || query_path.empty() || gt_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " --index_path PATH --query_path PATH --gt_path PATH\n"
                  << "  [--metric ip_float|l2_float] [--K 100] [--output results.csv]\n";
        return 1;
    }

    Metric metric;
    if (metric_str == "ip_float")       metric = IP_float;
    else if (metric_str == "l2_float")  metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    size_t query_number = 0, query_dim = 0;
    auto query_data = LoadData<float>(query_path, query_number, query_dim);

    size_t gt_number = 0, gt_dim = 0;
    auto gt_data = LoadData<int>(gt_path, gt_number, gt_dim);

    size_t num_queries = std::min(query_number, gt_number);
    std::cout << "Queries: " << num_queries << ", dim: " << query_dim << ", K: " << k << std::endl;

    std::cout << "Loading index: " << index_path << std::endl;
    HNSW_Ours<float>* index = new HNSW_Ours<float>(metric, index_path, false);
    std::cout << "Index loaded. dim=" << index->dim << std::endl;

    std::vector<int> efs_list;
    for (int ef = 100; ef <= 2000; ef += 100) efs_list.push_back(ef);

    std::ofstream csv(output_file);
    csv << "ef_search,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,p99_latency_ms,qps\n";

    for (int efs : efs_list) {
        double total_recall = 0.0;
        std::vector<double> per_query_latency(num_queries);

        auto t_start = std::chrono::high_resolution_clock::now();

        for (size_t i = 0; i < num_queries; ++i) {
            float* query = query_data + i * query_dim;
            int*   gt    = gt_data + i * gt_dim;
            size_t ndc   = 0;

            auto qs = std::chrono::high_resolution_clock::now();
            auto results = index->searchKnn(query, k, efs, ndc);
            auto qe = std::chrono::high_resolution_clock::now();

            per_query_latency[i] = std::chrono::duration_cast<std::chrono::microseconds>(qe - qs).count() / 1000.0;
            total_recall += CalculateRecall(results, gt, k);
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        double total_sec = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count() / 1e6;

        double avg_recall = total_recall / num_queries;
        double qps = num_queries / total_sec;

        std::sort(per_query_latency.begin(), per_query_latency.end());
        double avg_latency = 0;
        for (auto v : per_query_latency) avg_latency += v;
        avg_latency /= num_queries;
        double p50 = per_query_latency[(size_t)(0.50 * num_queries)];
        double p95 = per_query_latency[(size_t)(0.95 * num_queries)];
        double p99 = per_query_latency[(size_t)(0.99 * num_queries)];

        std::cout << "efs=" << efs
                  << "  recall=" << std::fixed << std::setprecision(6) << avg_recall
                  << "  avg_lat=" << std::setprecision(4) << avg_latency
                  << "  p50=" << p50 << "  p95=" << p95 << "  p99=" << p99
                  << "  qps=" << std::setprecision(1) << qps << std::endl;

        csv << efs << "," << std::fixed << std::setprecision(6) << avg_recall
            << "," << std::setprecision(4) << avg_latency
            << "," << p50 << "," << p95 << "," << p99
            << "," << std::setprecision(2) << qps << "\n";
    }

    csv.close();
    std::cout << "\nResults saved to: " << output_file << std::endl;

    delete index;
    delete[] query_data;
    delete[] gt_data;
    return 0;
}
