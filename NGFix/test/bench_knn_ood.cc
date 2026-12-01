#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace ngfixlib;

// Neighbor acquisition used when an OOD method turns a historical query into
// edges. Measured on one HNSW graph so the distance function and the corpus
// match. Exact top-100 is the brute-force ground truth used by the NGFix
// paper, by RoarGraph (N_q=100), and by CDMG's exhaustive candidate step.
// The other rows are greedy searches at the list size each paper specifies.

namespace {

struct Spec {
    std::string name;
    size_t k = 0;
    size_t ef = 0;
    bool exact = false;
};

double Percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    double rank = std::ceil(p / 100.0 * static_cast<double>(values.size())) - 1.0;
    size_t idx = static_cast<size_t>(std::max(0.0, rank));
    if (idx >= values.size()) idx = values.size() - 1;
    return values[idx];
}

double Mean(const std::vector<double>& values) {
    if (values.empty()) return 0;
    return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
}

size_t Overlap(const std::vector<id_t>& got, const std::vector<id_t>& target) {
    std::unordered_set<id_t> have(target.begin(), target.end());
    size_t n = 0;
    for (id_t id : got) if (have.count(id)) n += 1;
    return n;
}

std::vector<id_t> ExactTop(HNSW_NGFix<float>* index, float* query, size_t k, size_t& ndc) {
    using Heap = std::priority_queue<std::pair<float, id_t>>;
    Heap worst;
    ndc = 0;
    size_t n = index->n.load();
    for (size_t id = 0; id < n; ++id) {
        if (index->is_deleted(static_cast<id_t>(id))) continue;
        float dist = index->getQueryDist(static_cast<id_t>(id), query);
        ndc += 1;
        if (worst.size() < k) {
            worst.push({dist, static_cast<id_t>(id)});
        } else if (dist < worst.top().first) {
            worst.pop();
            worst.push({dist, static_cast<id_t>(id)});
        }
    }
    std::vector<std::pair<float, id_t>> ranked;
    ranked.reserve(worst.size());
    while (!worst.empty()) {
        ranked.push_back(worst.top());
        worst.pop();
    }
    std::sort(ranked.begin(), ranked.end());
    std::vector<id_t> ids;
    ids.reserve(ranked.size());
    for (auto [dist, id] : ranked) ids.push_back(id);
    return ids;
}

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
        else if (arg == "--max_queries") args["max_queries"] = need();
        else if (arg == "--rounds") args["rounds"] = need();
        else if (arg == "--exact_rounds") args["exact_rounds"] = need();
        else if (arg == "--only") args["only"] = need();
        else if (arg == "--gt_path") args["gt_path"] = need();
        else throw std::runtime_error("unknown argument " + arg);
    }
    if (!args.count("index_path") || !args.count("query_path") || !args.count("out_dir")) {
        std::cerr << "Usage: bench_knn_ood --index_path P --query_path P --out_dir P "
                     "[--max_queries N] [--rounds 3] [--exact_rounds 1]\n";
        return 1;
    }
    int rounds = args.count("rounds") ? std::stoi(args["rounds"]) : 3;
    int exact_rounds = args.count("exact_rounds") ? std::stoi(args["exact_rounds"]) : 1;
    size_t max_queries = args.count("max_queries") ? std::stoul(args["max_queries"]) : 0;

    size_t nq = 0, dim = 0;
    float* queries = LoadData<float>(args["query_path"], nq, dim);
    if (max_queries > 0 && max_queries < nq) nq = max_queries;
    auto* index = new HNSW_NGFix<float>(IP_float, args["index_path"]);
    if (index->dim != dim) throw std::runtime_error("dimension mismatch");
    std::cout << "n=" << index->n.load() << " queries=" << nq << " dim=" << dim << "\n";

    const std::vector<Spec> specs = {
        {"exact_top100", 100, 0, true},
        {"ngfix_aknn_ef1500", 100, 1500, false},
        {"ood_diskann_L128_R64", 64, 128, false},
        {"robustvamana_L500_R64", 64, 500, false},
        {"cdmg_plus_greedy_L500", 100, 500, false},
        {"ood_diskann_L128_R100", 100, 128, false},
        {"robustvamana_L500_R100", 100, 500, false},
    };
    std::unordered_set<std::string> only;
    if (args.count("only")) {
        std::string list = args["only"];
        size_t start = 0;
        while (start <= list.size()) {
            size_t comma = list.find(',', start);
            only.insert(list.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    auto selected = [&](const Spec& spec) { return only.empty() || only.count(spec.name); };

    std::vector<std::vector<id_t>> exact(nq);
    std::vector<std::vector<double>> us(specs.size(), std::vector<double>(nq, 0));
    std::vector<std::vector<double>> ndc(specs.size(), std::vector<double>(nq, 0));
    std::vector<double> overlap(specs.size(), 0);

    auto run_one = [&](size_t s, size_t i, std::vector<id_t>* ids) {
        const Spec& spec = specs[s];
        float* q = queries + i * dim;
        size_t count = 0;
        std::vector<std::pair<float, id_t>> ranked;
        auto t0 = std::chrono::steady_clock::now();
        if (spec.exact) {
            auto top = ExactTop(index, q, spec.k, count);
            if (ids) *ids = top;
        } else {
            ranked = index->searchKnn(q, spec.k, spec.ef, count);
            if (ids) {
                ids->clear();
                for (auto [dist, id] : ranked) ids->push_back(id);
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        (void)ranked;
        return std::make_pair(std::chrono::duration<double, std::micro>(t1 - t0).count(), static_cast<double>(count));
    };

    if (args.count("gt_path")) {
        std::ifstream in(args["gt_path"], std::ios::binary);
        uint32_t gn = 0, gk = 0;
        in.read(reinterpret_cast<char*>(&gn), 4);
        in.read(reinterpret_cast<char*>(&gk), 4);
        if (!in || gn < nq || gk < 100) throw std::runtime_error("ground truth is shorter than the query set");
        std::vector<int32_t> raw(static_cast<size_t>(nq) * gk);
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * 4));
        if (!in) throw std::runtime_error("failed to read ground truth");
        for (size_t i = 0; i < nq; ++i) {
            exact[i].resize(100);
            for (size_t j = 0; j < 100; ++j) exact[i][j] = static_cast<id_t>(raw[i * gk + j]);
        }
        size_t checks = std::min<size_t>(2, nq);
        for (size_t i = 0; i < checks; ++i) {
            size_t count = 0;
            auto top = ExactTop(index, queries + i * dim, 100, count);
            if (top.size() != 100 || Overlap(top, exact[i]) != 100) {
                throw std::runtime_error("ground truth does not match an exact scan, query " + std::to_string(i));
            }
        }
        overlap[0] = 100;
        std::cout << "loaded gt and matched exact scan on " << checks << " queries\n";
    } else {
    for (size_t i = 0; i < std::min<size_t>(2, nq); ++i) run_one(0, i, nullptr);
    std::cout << "exact warmup done\n";

    for (int r = 0; r < exact_rounds; ++r) {
        for (size_t i = 0; i < nq; ++i) {
            std::vector<id_t> top;
            auto [t, c] = run_one(0, i, r == 0 ? &top : nullptr);
            us[0][i] += t;
            ndc[0][i] += c;
            if (r == 0) exact[i] = std::move(top);
            if ((i + 1) % 50 == 0) std::cout << "exact " << (i + 1) << "/" << nq << " round " << r << "\n";
        }
    }
    for (size_t i = 0; i < nq; ++i) {
        us[0][i] /= exact_rounds;
        ndc[0][i] /= exact_rounds;
    }
    overlap[0] = static_cast<double>(specs[0].k);
    }

    for (size_t i = 0; i < std::min<size_t>(8, nq); ++i) {
        for (size_t s = 1; s < specs.size(); ++s) {
            if (selected(specs[s])) run_one(s, i, nullptr);
        }
    }
    std::cout << "greedy warmup done\n";

    for (size_t s = 1; s < specs.size(); ++s) {
        if (!selected(specs[s])) continue;
        std::vector<double> ov(nq, 0);
        for (int r = 0; r < rounds; ++r) {
            for (size_t i = 0; i < nq; ++i) {
                std::vector<id_t> got;
                auto [t, c] = run_one(s, i, r == rounds - 1 ? &got : nullptr);
                us[s][i] += t;
                ndc[s][i] += c;
                if (r == rounds - 1) {
                    size_t m = std::min(got.size(), exact[i].size());
                    ov[i] = static_cast<double>(Overlap(got, {exact[i].begin(), exact[i].begin() + static_cast<long>(m)}));
                }
            }
        }
        for (size_t i = 0; i < nq; ++i) {
            us[s][i] /= rounds;
            ndc[s][i] /= rounds;
        }
        overlap[s] = Mean(ov);
        std::cout << specs[s].name << " done overlap_with_exact=" << overlap[s] << "\n";
    }

    std::filesystem::create_directories(args["out_dir"]);
    std::ofstream summary(args["out_dir"] + "/summary.csv");
    summary << "method,k,ef,latency_us_mean,latency_us_p50,latency_us_p90,latency_us_p99,ndc_mean,overlap_with_exact_prefix\n";
    auto emit = [&](std::ostream& os, size_t s) {
        os << specs[s].name << "," << specs[s].k << "," << (specs[s].exact ? 0 : specs[s].ef) << ","
           << Mean(us[s]) << "," << Percentile(us[s], 50) << "," << Percentile(us[s], 90) << ","
           << Percentile(us[s], 99) << "," << Mean(ndc[s]) << "," << overlap[s] << "\n";
    };
    for (size_t s = 0; s < specs.size(); ++s) {
        if (s == 0 && args.count("gt_path") && !selected(specs[0])) continue;
        if (s > 0 && !selected(specs[s])) continue;
        emit(summary, s);
        emit(std::cout, s);
    }
    std::ofstream per(args["out_dir"] + "/per_query.csv");
    per << "query_id";
    for (const auto& spec : specs) per << "," << spec.name << "_us," << spec.name << "_ndc";
    per << "\n";
    for (size_t i = 0; i < nq; ++i) {
        per << i;
        for (size_t s = 0; s < specs.size(); ++s) per << "," << us[s][i] << "," << ndc[s][i];
        per << "\n";
    }
    delete[] queries;
    delete index;
    return 0;
}
