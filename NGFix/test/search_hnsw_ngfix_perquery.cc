#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <chrono>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ngfixlib;

namespace {

std::vector<int> DefaultEfList(int k) {
    if (k == 100) {
        return {100, 110, 120, 130, 140, 150, 160, 180, 200, 250, 300, 400, 500, 800, 1000, 2000};
    }
    return {10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 300, 400, 500, 800, 1000};
}

std::vector<int> ParseEfList(const std::string& text) {
    std::vector<int> efss;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            efss.push_back(std::stoi(item));
        }
    }
    return efss;
}

struct QueryStat {
    float recall;
    size_t ndc;
    double latency_us;
};

QueryStat SearchOne(HNSW_NGFix<float>* searcher, const float* query, const int* gt, size_t k,
                    size_t gt_dim, int efs) {
    size_t ndc = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t0);
    auto aknns = searcher->searchKnn(const_cast<float*>(query), k, efs, ndc);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t1);
    double latency_us = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3;

    std::unordered_set<id_t> gtset;
    gtset.reserve(k * 2);
    for (size_t i = 0; i < k; ++i) {
        gtset.insert(gt[i]);
    }
    int acc = 0;
    for (size_t i = 0; i < k && i < aknns.size(); ++i) {
        auto it = gtset.find(aknns[i].second);
        if (it != gtset.end()) {
            ++acc;
            gtset.erase(it);
        }
    }
    (void)gt_dim;
    return QueryStat{static_cast<float>(acc) / static_cast<float>(k), ndc, latency_us};
}

}  // namespace

int main(int argc, char* argv[]) {
    int k = 10;
    int threads = 32;
    size_t max_queries = 0;
    std::string efs_text;
    std::unordered_map<std::string, std::string> paths;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&](const std::string& key) {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + key);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--test_query_path") paths["test_query_path"] = need(arg);
        else if (arg == "--test_gt_path") paths["test_gt_path"] = need(arg);
        else if (arg == "--metric") paths["metric"] = need(arg);
        else if (arg == "--index_path") paths["index_path"] = need(arg);
        else if (arg == "--summary_path") paths["summary_path"] = need(arg);
        else if (arg == "--per_query_path") paths["per_query_path"] = need(arg);
        else if (arg == "--K") k = std::stoi(need(arg));
        else if (arg == "--threads") threads = std::stoi(need(arg));
        else if (arg == "--max_queries") max_queries = std::stoull(need(arg));
        else if (arg == "--efs") efs_text = need(arg);
    }

    if (!paths.count("test_query_path") || !paths.count("test_gt_path") || !paths.count("index_path") ||
        !paths.count("summary_path") || !paths.count("per_query_path") || !paths.count("metric")) {
        std::cerr << "Usage: search_hnsw_ngfix_perquery --test_query_path P --test_gt_path P "
                     "--index_path P --metric ip_float --summary_path P --per_query_path P "
                     "[--K 10] [--threads 32] [--max_queries N] [--efs 10,20,100]\n";
        return 1;
    }

    size_t nq = 0, d = 0, gt_n = 0, gt_d = 0;
    auto queries = LoadData<float>(paths["test_query_path"], nq, d);
    auto gts = LoadData<int>(paths["test_gt_path"], gt_n, gt_d);
    if (nq != gt_n) {
        throw std::runtime_error("query count and ground-truth count differ");
    }
    if (gt_d < static_cast<size_t>(k)) {
        throw std::runtime_error("ground-truth width is smaller than K");
    }
    if (max_queries > 0 && max_queries < nq) {
        nq = max_queries;
    }

    Metric metric;
    if (paths["metric"] == "ip_float") metric = IP_float;
    else if (paths["metric"] == "l2_float") metric = L2_float;
    else throw std::runtime_error("unsupported metric");

    auto searcher = new HNSW_NGFix<float>(metric, paths["index_path"]);
    searcher->printGraphInfo();

    std::vector<int> efss = efs_text.empty() ? DefaultEfList(k) : ParseEfList(efs_text);
    if (threads < 1) threads = 1;

    std::vector<char> summary_buf(1 << 20);
    std::vector<char> per_query_buf(16 << 20);
    std::ofstream summary;
    std::ofstream per_query;
    summary.rdbuf()->pubsetbuf(summary_buf.data(), summary_buf.size());
    per_query.rdbuf()->pubsetbuf(per_query_buf.data(), per_query_buf.size());
    summary.open(paths["summary_path"]);
    per_query.open(paths["per_query_path"]);
    if (!summary || !per_query) {
        throw std::runtime_error("cannot open output files");
    }
    summary << "efs,recall,ndc,latency_ms,wall_ms\n";
    per_query << "query_id,efs,recall,latency_us,ndc\n";

    std::cout << "queries=" << nq << " dim=" << d << " gt_dim=" << gt_d << " K=" << k
              << " threads=" << threads << " ef_points=" << efss.size() << "\n";

    for (int efs : efss) {
        std::vector<QueryStat> stats(nq);
        auto wall0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(dynamic, 32) num_threads(threads)
        for (int i = 0; i < static_cast<int>(nq); ++i) {
            stats[i] = SearchOne(searcher, queries + static_cast<size_t>(i) * d,
                                  gts + static_cast<size_t>(i) * gt_d, k, gt_d, efs);
        }
        auto wall1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count() / nq;

        double recall = 0, ndc = 0, latency_us = 0;
        for (size_t i = 0; i < nq; ++i) {
            recall += stats[i].recall;
            ndc += stats[i].ndc;
            latency_us += stats[i].latency_us;
            per_query << i << ',' << efs << ',' << stats[i].recall << ','
                      << stats[i].latency_us << ',' << stats[i].ndc << '\n';
        }
        recall /= nq;
        ndc /= nq;
        double latency_ms = (latency_us / nq) / 1000.0;
        summary << efs << ',' << recall << ',' << ndc << ',' << latency_ms << ',' << wall_ms << '\n';
        summary.flush();
        per_query.flush();
        std::cout << "efs=" << efs << " recall=" << recall << " latency_ms=" << latency_ms
                  << " wall_ms=" << wall_ms << "\n";
    }

    delete[] queries;
    delete[] gts;
    delete searcher;
    return 0;
}
