#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ngfixlib;

// Paired against a full ef=1500 searchKnn on the same query, so a change in
// machine load does not look like a search improvement. The ef=100 seed search
// is not timed.

namespace {

double Mean(const std::vector<double>& v) {
    if (v.empty()) return 0;
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double Percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double rank = std::ceil(p / 100.0 * static_cast<double>(v.size())) - 1.0;
    size_t idx = static_cast<size_t>(std::max(0.0, rank));
    if (idx >= v.size()) idx = v.size() - 1;
    return v[idx];
}

std::vector<id_t> IdsOf(const std::vector<std::pair<float, id_t>>& ranked) {
    std::vector<id_t> ids;
    ids.reserve(ranked.size());
    for (auto [dist, id] : ranked) ids.push_back(id);
    return ids;
}

std::vector<std::pair<float, id_t>> FirstN(const std::vector<std::pair<float, id_t>>& v, size_t n) {
    if (v.size() <= n) return v;
    return {v.begin(), v.begin() + static_cast<long>(n)};
}

struct Method {
    std::string name;
    std::vector<double> ratio;
    std::vector<double> us;
    std::vector<double> ndc_ratio;
    size_t matched = 0;
};

}  // namespace

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&]() {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--index_path") args["index_path"] = need();
        else if (arg == "--query_path") args["query_path"] = need();
        else if (arg == "--out_dir") args["out_dir"] = need();
        else if (arg == "--metric") args["metric"] = need();
        else if (arg == "--max_queries") args["max_queries"] = need();
        else throw std::runtime_error("unknown argument " + arg);
    }
    if (!args.count("index_path") || !args.count("query_path") || !args.count("out_dir")) return 1;
    std::string metric_name = args.count("metric") ? args["metric"] : "ip_float";
    Metric metric = metric_name == "l2_float" ? L2_float : IP_float;

    const size_t k = 100;
    const size_t ef_aknn = 1500;
    const size_t ef_seed = 100;
    size_t nq = 0, dim = 0;
    size_t max_queries = args.count("max_queries") ? std::stoul(args["max_queries"]) : 0;
    float* queries = LoadData<float>(args["query_path"], nq, dim);
    if (max_queries > 0 && max_queries < nq) nq = max_queries;
    auto* index = new HNSW_NGFix<float>(metric, args["index_path"]);

    for (size_t i = 0; i < std::min<size_t>(8, nq); ++i) {
        size_t ndc = 0;
        index->searchKnn(queries + i * dim, k, ef_aknn, ndc);
    }

    std::vector<std::vector<id_t>> targets(nq);
    std::vector<double> a_ndc(nq), early_ndc(nq), a_us(nq), early_us(nq);
    size_t matched = 0;
    for (size_t i = 0; i < nq; ++i) {
        size_t ndc = 0;
        targets[i] = IdsOf(index->searchKnn(queries + i * dim, k, ef_aknn, ndc));
    }
    std::cout << "targets ready\n";

    auto time_base = [&]() {
        std::vector<double> us(nq);
        for (size_t i = 0; i < nq; ++i) {
            size_t ndc = 0;
            auto t0 = std::chrono::steady_clock::now();
            index->searchKnn(queries + i * dim, k, ef_aknn, ndc);
            auto t1 = std::chrono::steady_clock::now();
            us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            a_ndc[i] = static_cast<double>(ndc);
        }
        return us;
    };
    auto time_early = [&]() {
        std::vector<double> us(nq);
        size_t ok = 0;
        for (size_t i = 0; i < nq; ++i) {
            auto got = index->searchResumeUntilTarget(queries + i * dim, k, ef_seed, ef_aknn, targets[i]);
            us[i] = got.timed_us;
            early_ndc[i] = static_cast<double>(got.ndc);
            ok += got.matched;
        }
        matched = ok;
        return us;
    };

    const int rounds = 6;
    std::vector<double> round_ratio;
    for (int r = 0; r < rounds; ++r) {
        std::vector<double> base, early;
        if (r % 2 == 0) {
            base = time_base();
            early = time_early();
        } else {
            early = time_early();
            base = time_base();
        }
        double ratio = Mean(early) / Mean(base);
        round_ratio.push_back(ratio);
        std::cout << "round " << r << " order=" << (r % 2 == 0 ? "base_first" : "early_first")
                  << " base_us=" << Mean(base) << " early_us=" << Mean(early)
                  << " ratio=" << ratio << " improve=" << (1.0 - ratio)
                  << " match=" << matched << "\n";
        if (r == rounds - 1) {
            a_us = base;
            early_us = early;
        }
    }

    std::filesystem::create_directories(args["out_dir"]);
    std::ofstream summary(args["out_dir"] + "/summary.csv");
    summary << "round,ratio,improvement\n";
    for (size_t r = 0; r < round_ratio.size(); ++r) {
        summary << r << "," << round_ratio[r] << "," << (1.0 - round_ratio[r]) << "\n";
    }
    double ratio = Mean(round_ratio);
    double ndc_ratio = 0;
    for (size_t i = 0; i < nq; ++i) if (a_ndc[i] > 0) ndc_ratio += early_ndc[i] / a_ndc[i];
    ndc_ratio /= static_cast<double>(nq);
    summary << "mean," << ratio << "," << (1.0 - ratio) << "\n";
    std::cout << "early_entry rounds=" << rounds << " match=" << matched << "/" << nq
              << " mean_latency_ratio=" << ratio
              << " mean_improve=" << (1.0 - ratio)
              << " ndc_ratio=" << ndc_ratio << "\n";
    std::ofstream per(args["out_dir"] + "/per_query.csv");
    per << "query_id,a_us,early_us,a_ndc,early_ndc\n";
    for (size_t i = 0; i < nq; ++i) {
        per << i << "," << a_us[i] << "," << early_us[i] << "," << a_ndc[i] << "," << early_ndc[i] << "\n";
    }
    (void)Percentile;
    delete[] queries;
    delete index;
    return 0;
}
