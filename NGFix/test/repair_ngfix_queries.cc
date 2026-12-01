#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <chrono>
#include <iostream>
#include <unordered_map>

using namespace ngfixlib;

// Load every repair query and its ground-truth row, then run the same
// NGFix / NGFix / RFix sequence as build_hnsw_ngfix.cc. Queries stay paired
// with their own ground truth under OpenMP.
int main(int argc, char* argv[]) {
    int threads = 32;
    std::unordered_map<std::string, std::string> paths;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const std::string&) {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--train_query_path") paths["train_query_path"] = need(arg);
        else if (arg == "--train_gt_path") paths["train_gt_path"] = need(arg);
        else if (arg == "--base_graph_path") paths["base_graph_path"] = need(arg);
        else if (arg == "--metric") paths["metric"] = need(arg);
        else if (arg == "--result_index_path") paths["result_index_path"] = need(arg);
        else if (arg == "--threads") threads = std::stoi(need(arg));
    }
    if (!paths.count("train_query_path") || !paths.count("train_gt_path") ||
        !paths.count("base_graph_path") || !paths.count("metric") || !paths.count("result_index_path")) {
        std::cerr << "Usage: repair_ngfix_queries --train_query_path P --train_gt_path P "
                     "--base_graph_path P --metric ip_float --result_index_path P [--threads 32]\n";
        return 1;
    }

    Metric metric;
    if (paths["metric"] == "ip_float") metric = IP_float;
    else if (paths["metric"] == "l2_float") metric = L2_float;
    else throw std::runtime_error("unsupported metric");

    size_t nq = 0, d = 0, gt_n = 0, gt_d = 0;
    auto queries = LoadData<float>(paths["train_query_path"], nq, d);
    auto gts = LoadData<int>(paths["train_gt_path"], gt_n, gt_d);
    if (nq != gt_n) throw std::runtime_error("query count and ground-truth count differ");
    if (gt_d < 100) throw std::runtime_error("NGFix expects at least 100 ground-truth neighbors");
    if (threads < 1) threads = 1;

    auto index = new HNSW_NGFix<float>(metric, paths["base_graph_path"]);
    std::cout << "Repair index before NGFix:\n";
    index->printGraphInfo();
    std::cout << "repair queries=" << nq << " threads=" << threads << "\n";

    auto start = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int i = 0; i < static_cast<int>(nq); ++i) {
        if (i % 100 == 0) {
            #pragma omp critical
            std::cout << "repair query " << i << "\n";
        }
        float* q = queries + static_cast<size_t>(i) * d;
        int* gt = gts + static_cast<size_t>(i) * gt_d;
        index->NGFix(q, gt, 100, 100, gt_d);
        index->NGFix(q, gt, 10, 10, gt_d);
        index->RFix(q, gt, 10);
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
    std::cout << "NGFix repair latency: " << ms << " ms\n";
    std::cout << "Repair index after NGFix:\n";
    index->printGraphInfo();
    index->StoreIndex(paths["result_index_path"]);

    delete[] queries;
    delete[] gts;
    delete index;
    return 0;
}
