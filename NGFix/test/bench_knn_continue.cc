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
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace ngfixlib;

// Method A: NGFix's repair AKNN. build_hnsw_ngfix_aknn searches with
// efC_AKNN (default 1500) and NGFix then consumes the top-100 (Nq=100).
// The beam width is ef, so top-100 of searchKnn(k=100, ef=1500) is the
// top-100 NGFix would read from AKNNGroundTruth(..., 500, 1500).
//
// Method B: an ordinary top-100 search (default ef=100) is not timed.
// Search then resumes from those neighbors, raising ef until the top-100
// id set matches method A. Only that continuation is timed.

namespace {

struct QueryRow {
    double a_us = 0;
    size_t a_ndc = 0;
    size_t seed_overlap = 0;
    double b_us = 0;
    size_t b_ndc = 0;
    size_t b_final_ef = 0;
    size_t b_overlap = 0;
    int b_matched = 0;
    int b_already = 0;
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
    for (id_t id : got) {
        if (have.count(id)) n += 1;
    }
    return n;
}

bool SameSet(const std::vector<id_t>& a, const std::vector<id_t>& b) {
    return a.size() == b.size() && Overlap(a, b) == a.size();
}

std::vector<id_t> IdsOf(const std::vector<std::pair<float, id_t>>& ranked) {
    std::vector<id_t> ids;
    ids.reserve(ranked.size());
    for (auto [dist, id] : ranked) ids.push_back(id);
    return ids;
}

void WriteIbin(const std::string& path, const std::vector<int32_t>& flat, uint32_t n, uint32_t d) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char*>(&n), 4);
    out.write(reinterpret_cast<const char*>(&d), 4);
    out.write(reinterpret_cast<const char*>(flat.data()), static_cast<std::streamsize>(flat.size() * sizeof(int32_t)));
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
        else if (arg == "--metric") args["metric"] = need();
        else if (arg == "--k") args["k"] = need();
        else if (arg == "--ef_aknn") args["ef_aknn"] = need();
        else if (arg == "--ef_normal") args["ef_normal"] = need();
        else if (arg == "--ef_step") args["ef_step"] = need();
        else if (arg == "--ef_max") args["ef_max"] = need();
        else if (arg == "--warmup") args["warmup"] = need();
        else if (arg == "--max_queries") args["max_queries"] = need();
        else throw std::runtime_error("unknown argument " + arg);
    }
    for (const char* key : {"index_path", "query_path", "out_dir"}) {
        if (!args.count(key)) {
            std::cerr << "Usage: bench_knn_continue --index_path P --query_path P --out_dir P "
                         "[--metric ip_float] [--k 100] [--ef_aknn 1500] [--ef_normal 100] "
                         "[--ef_step 10] [--ef_max 8000] [--warmup 32] [--max_queries N]\n";
            return 1;
        }
    }

    std::string metric_name = args.count("metric") ? args["metric"] : "ip_float";
    Metric metric;
    if (metric_name == "ip_float") metric = IP_float;
    else if (metric_name == "l2_float") metric = L2_float;
    else throw std::runtime_error("unsupported metric");

    size_t k = args.count("k") ? std::stoul(args["k"]) : 100;
    size_t ef_aknn = args.count("ef_aknn") ? std::stoul(args["ef_aknn"]) : 1500;
    size_t ef_normal = args.count("ef_normal") ? std::stoul(args["ef_normal"]) : 100;
    size_t ef_step = args.count("ef_step") ? std::stoul(args["ef_step"]) : 10;
    size_t ef_max = args.count("ef_max") ? std::stoul(args["ef_max"]) : 8000;
    size_t warmup = args.count("warmup") ? std::stoul(args["warmup"]) : 32;
    size_t max_queries = args.count("max_queries") ? std::stoul(args["max_queries"]) : 0;
    if (ef_normal < k) throw std::runtime_error("ef_normal must be >= k");
    if (ef_aknn < k) throw std::runtime_error("ef_aknn must be >= k");

    size_t nq = 0, dim = 0;
    float* queries = LoadData<float>(args["query_path"], nq, dim);
    if (max_queries > 0 && max_queries < nq) nq = max_queries;
    std::cout << "index=" << args["index_path"] << "\n"
              << "queries=" << nq << " dim=" << dim << " k=" << k
              << " ef_aknn=" << ef_aknn << " ef_normal=" << ef_normal
              << " ef_step=" << ef_step << " ef_max=" << ef_max << "\n";

    auto* index = new HNSW_NGFix<float>(metric, args["index_path"]);
    std::cout << "loaded index n=" << index->n.load() << " dim=" << index->dim << "\n";
    if (index->dim != dim) throw std::runtime_error("query dimension does not match index");

    auto search_a = [&](size_t i) {
        size_t ndc = 0;
        float* q = queries + i * dim;
        return index->searchKnn(q, k, ef_aknn, ndc);
    };
    auto search_seed = [&](size_t i) {
        size_t ndc = 0;
        float* q = queries + i * dim;
        return index->searchKnn(q, k, ef_normal, ndc);
    };

    size_t warm_n = std::min(warmup, nq);
    for (size_t i = 0; i < warm_n; ++i) {
        auto target = IdsOf(search_a(i));
        auto seeds = search_seed(i);
        if (!SameSet(IdsOf(seeds), target)) {
            index->searchFromSeedsUntilMatch(queries + i * dim, seeds, target, ef_normal, ef_step, ef_max);
        }
    }
    std::cout << "warmup=" << warm_n << "\n";

    std::vector<QueryRow> rows(nq);
    std::vector<int32_t> a_ids(nq * k, -1);
    std::vector<int32_t> seed_ids(nq * k, -1);
    std::vector<int32_t> b_ids(nq * k, -1);
    std::vector<std::vector<id_t>> targets(nq);
    std::vector<std::vector<std::pair<float, id_t>>> seeds(nq);

    for (size_t i = 0; i < nq; ++i) {
        size_t ndc = 0;
        auto t0 = std::chrono::steady_clock::now();
        auto ranked = index->searchKnn(queries + i * dim, k, ef_aknn, ndc);
        auto t1 = std::chrono::steady_clock::now();
        rows[i].a_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        rows[i].a_ndc = ndc;
        targets[i] = IdsOf(ranked);
        if (targets[i].size() != k) throw std::runtime_error("method A returned fewer than k neighbors");
        for (size_t j = 0; j < k; ++j) a_ids[i * k + j] = static_cast<int32_t>(targets[i][j]);
        if ((i + 1) % 100 == 0) std::cout << "method A " << (i + 1) << "/" << nq << "\n";
    }

    for (size_t i = 0; i < nq; ++i) {
        seeds[i] = search_seed(i);
        auto ids = IdsOf(seeds[i]);
        if (ids.size() != k) throw std::runtime_error("normal search returned fewer than k neighbors");
        rows[i].seed_overlap = Overlap(ids, targets[i]);
        for (size_t j = 0; j < k; ++j) seed_ids[i * k + j] = static_cast<int32_t>(ids[j]);
    }
    std::cout << "method B seeds recorded (untimed)\n";

    for (size_t i = 0; i < nq; ++i) {
        auto seed_only = IdsOf(seeds[i]);
        if (SameSet(seed_only, targets[i])) {
            rows[i].b_us = 0;
            rows[i].b_ndc = 0;
            rows[i].b_final_ef = ef_normal;
            rows[i].b_overlap = k;
            rows[i].b_matched = 1;
            rows[i].b_already = 1;
            for (size_t j = 0; j < k; ++j) b_ids[i * k + j] = static_cast<int32_t>(seed_only[j]);
        } else {
            auto t0 = std::chrono::steady_clock::now();
            auto cont = index->searchFromSeedsUntilMatch(
                queries + i * dim, seeds[i], targets[i], ef_normal, ef_step, ef_max);
            auto t1 = std::chrono::steady_clock::now();
            rows[i].b_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            rows[i].b_ndc = cont.ndc;
            rows[i].b_final_ef = cont.final_ef;
            rows[i].b_overlap = cont.overlap;
            rows[i].b_matched = cont.matched ? 1 : 0;
            for (size_t j = 0; j < cont.topk.size() && j < k; ++j) {
                b_ids[i * k + j] = static_cast<int32_t>(cont.topk[j]);
            }
        }
        if ((i + 1) % 100 == 0) std::cout << "method B " << (i + 1) << "/" << nq << "\n";
    }

    std::string out_dir = args["out_dir"];
    std::filesystem::create_directories(out_dir);
    WriteIbin(out_dir + "/method_a_top100.ibin", a_ids, static_cast<uint32_t>(nq), static_cast<uint32_t>(k));
    WriteIbin(out_dir + "/method_b_seed_top100.ibin", seed_ids, static_cast<uint32_t>(nq), static_cast<uint32_t>(k));
    WriteIbin(out_dir + "/method_b_final_top100.ibin", b_ids, static_cast<uint32_t>(nq), static_cast<uint32_t>(k));

    std::ofstream per(out_dir + "/per_query.csv");
    per << "query_id,a_latency_us,a_ndc,seed_overlap,b_latency_us,b_ndc,b_final_ef,b_overlap,b_matched,b_already\n";
    std::vector<double> a_us, b_us, a_ndc, b_ndc, seed_ov, final_ef;
    size_t matched = 0, already = 0, b_faster = 0;
    for (size_t i = 0; i < nq; ++i) {
        const auto& r = rows[i];
        per << i << ',' << r.a_us << ',' << r.a_ndc << ',' << r.seed_overlap << ','
            << r.b_us << ',' << r.b_ndc << ',' << r.b_final_ef << ',' << r.b_overlap << ','
            << r.b_matched << ',' << r.b_already << '\n';
        a_us.push_back(r.a_us);
        b_us.push_back(r.b_us);
        a_ndc.push_back(static_cast<double>(r.a_ndc));
        b_ndc.push_back(static_cast<double>(r.b_ndc));
        seed_ov.push_back(static_cast<double>(r.seed_overlap));
        final_ef.push_back(static_cast<double>(r.b_final_ef));
        matched += r.b_matched;
        already += r.b_already;
        if (r.b_us < r.a_us) b_faster += 1;
    }

    auto emit = [&](std::ostream& os) {
        os << "queries," << nq << "\n";
        os << "k," << k << "\n";
        os << "ef_aknn," << ef_aknn << "\n";
        os << "ef_normal," << ef_normal << "\n";
        os << "ef_step," << ef_step << "\n";
        os << "ef_max," << ef_max << "\n";
        os << "matched," << matched << "\n";
        os << "already_matched_by_normal_search," << already << "\n";
        os << "b_faster_queries," << b_faster << "\n";
        os << "a_latency_us_mean," << Mean(a_us) << "\n";
        os << "a_latency_us_p50," << Percentile(a_us, 50) << "\n";
        os << "a_latency_us_p90," << Percentile(a_us, 90) << "\n";
        os << "a_latency_us_p99," << Percentile(a_us, 99) << "\n";
        os << "b_latency_us_mean," << Mean(b_us) << "\n";
        os << "b_latency_us_p50," << Percentile(b_us, 50) << "\n";
        os << "b_latency_us_p90," << Percentile(b_us, 90) << "\n";
        os << "b_latency_us_p99," << Percentile(b_us, 99) << "\n";
        os << "a_ndc_mean," << Mean(a_ndc) << "\n";
        os << "b_ndc_mean," << Mean(b_ndc) << "\n";
        os << "seed_overlap_mean," << Mean(seed_ov) << "\n";
        os << "b_final_ef_mean," << Mean(final_ef) << "\n";
        os << "b_final_ef_p50," << Percentile(final_ef, 50) << "\n";
        os << "b_final_ef_p90," << Percentile(final_ef, 90) << "\n";
        double a_mean = Mean(a_us);
        double b_mean = Mean(b_us);
        os << "mean_latency_ratio_b_over_a," << (a_mean > 0 ? b_mean / a_mean : 0) << "\n";
        os << "mean_ndc_ratio_b_over_a," << (Mean(a_ndc) > 0 ? Mean(b_ndc) / Mean(a_ndc) : 0) << "\n";
    };
    std::ofstream summary(out_dir + "/summary.csv");
    emit(summary);
    emit(std::cout);

    delete[] queries;
    delete index;
    return 0;
}
