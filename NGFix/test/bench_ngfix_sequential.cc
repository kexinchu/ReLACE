#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <time.h>
#include <unordered_set>
#include <vector>

using namespace ngfixlib;

// One core, one query at a time: search, then the stock NGFix rebuild
// (NGFix 100, NGFix 10, RFix). No OpenMP, no overlap between search and repair.

static double thread_cpu_ms() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) / 1e6;
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>((v.size() - 1) * p);
    return v[idx];
}

int main(int argc, char** argv) {
    std::string index_path, query_path, gt_path, out_path, set_name = "queries";
    int limit = 1000;
    int k = 10;
    int ef_search = 1000;
    int efc = 1500;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&]() {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--index") index_path = need();
        else if (arg == "--queries") query_path = need();
        else if (arg == "--gt") gt_path = need();
        else if (arg == "--out") out_path = need();
        else if (arg == "--set") set_name = need();
        else if (arg == "--limit") limit = std::stoi(need());
        else if (arg == "--ef") ef_search = std::stoi(need());
        else if (arg == "--efc") efc = std::stoi(need());
        else if (arg == "--k") k = std::stoi(need());
        else throw std::runtime_error("unknown arg " + arg);
    }
    if (index_path.empty() || query_path.empty() || gt_path.empty() || out_path.empty()) {
        std::cerr << "Usage: bench_ngfix_sequential --index P --queries P --gt P --out P "
                     "[--set name] [--limit 1000] [--ef 1000] [--efc 1500] [--k 10]\n";
        return 1;
    }

    size_t nquery = 0, dim = 0, ngt = 0, gt_d = 0;
    float* queries = LoadData<float>(query_path, nquery, dim);
    int* gts = LoadData<int>(gt_path, ngt, gt_d);
    if (nquery != ngt) throw std::runtime_error("query/gt count mismatch");
    if (limit < 0 || static_cast<size_t>(limit) > nquery) limit = static_cast<int>(nquery);
    if (gt_d < 100) throw std::runtime_error("NGFix Nq=100 needs at least 100 ground-truth neighbors");

    std::cout << "set=" << set_name << " queries=" << limit
              << " dim=" << dim << " gt_d=" << gt_d
              << " efSearch=" << ef_search << " RFix_efC=" << efc
              << " single-thread sequential\n";

    auto* index = new HNSW_NGFix<float>(IP_float, index_path);
    if (index->dim != dim) throw std::runtime_error("query dim != index dim");
    std::cout << "index n=" << index->n.load() << "\n";

    std::vector<double> search_ms, ngfix100_ms, ngfix10_ms, rfix_ms, total_ms;
    search_ms.reserve(limit);
    double search_sum = 0, n100_sum = 0, n10_sum = 0, rfix_sum = 0;
    double recall_sum = 0;
    uint64_t ndc_sum = 0;
    size_t skipped = 0;
    uint64_t expand_before = index->rfix_expand_count.load();

    std::ofstream per(out_path + ".perquery.csv");
    per << "query_id,recall,ndc,search_ms,ngfix100_ms,ngfix10_ms,rfix_ms,total_ms,rfix_expanded\n";
    per.setf(std::ios::fixed);
    per.precision(4);

    for (int i = 0; i < limit; ++i) {
        float* q = queries + static_cast<size_t>(i) * dim;
        int* gt = gts + static_cast<size_t>(i) * gt_d;
        bool ok = true;
        for (size_t j = 0; j < gt_d; ++j) {
            if (gt[j] < 0 || static_cast<size_t>(gt[j]) >= index->n.load()) ok = false;
        }
        if (!ok) {
            skipped += 1;
            continue;
        }

        size_t ndc = 0;
        double t0 = thread_cpu_ms();
        auto hits = index->searchKnn(q, static_cast<size_t>(k), static_cast<size_t>(ef_search), ndc);
        double t1 = thread_cpu_ms();
        index->NGFix(q, gt, 100, 100, gt_d);
        double t2 = thread_cpu_ms();
        index->NGFix(q, gt, 10, 10, gt_d);
        double t3 = thread_cpu_ms();
        uint64_t exp0 = index->rfix_expand_count.load();
        index->RFix(q, gt, 10, static_cast<size_t>(efc));
        double t4 = thread_cpu_ms();
        bool expanded = index->rfix_expand_count.load() > exp0;

        std::unordered_set<int> truth;
        for (int j = 0; j < k; ++j) truth.insert(gt[j]);
        int acc = 0;
        for (int j = 0; j < k && j < static_cast<int>(hits.size()); ++j) {
            if (truth.count(static_cast<int>(hits[j].second))) acc += 1;
        }
        double recall = static_cast<double>(acc) / k;
        double s_ms = t1 - t0;
        double a_ms = t2 - t1;
        double b_ms = t3 - t2;
        double r_ms = t4 - t3;
        search_ms.push_back(s_ms);
        ngfix100_ms.push_back(a_ms);
        ngfix10_ms.push_back(b_ms);
        rfix_ms.push_back(r_ms);
        total_ms.push_back(s_ms + a_ms + b_ms + r_ms);
        search_sum += s_ms;
        n100_sum += a_ms;
        n10_sum += b_ms;
        rfix_sum += r_ms;
        recall_sum += recall;
        ndc_sum += ndc;
        per << i << "," << recall << "," << ndc << "," << s_ms << "," << a_ms << ","
            << b_ms << "," << r_ms << "," << (s_ms + a_ms + b_ms + r_ms) << ","
            << (expanded ? 1 : 0) << "\n";
        if (i % 100 == 0) {
            std::cout << "NGFIX_SEQ_PROGRESS {\"set\":\"" << set_name << "\",\"query\":" << i
                      << ",\"search_ms\":" << search_sum << ",\"rebuild_ms\":" << (n100_sum + n10_sum + rfix_sum)
                      << "}" << std::endl;
        }
    }

    size_t n = search_ms.size();
    uint64_t expands = index->rfix_expand_count.load() - expand_before;
    std::ofstream out(out_path);
    out.setf(std::ios::fixed);
    out.precision(3);
    out << "set,queries,skipped,index_n,ef_search,efc,recall_at_10,search_ms,ngfix100_ms,ngfix10_ms,rfix_ms,"
           "rebuild_ms,total_ms,search_per_query_ms,rebuild_per_query_ms,total_per_query_ms,"
           "search_p50_ms,search_p99_ms,rfix_p50_ms,rfix_p99_ms,ndc_per_query,rfix_expansions\n";
    double q = std::max<size_t>(n, 1);
    double rebuild = n100_sum + n10_sum + rfix_sum;
    out << set_name << "," << n << "," << skipped << "," << index->n.load() << ","
        << ef_search << "," << efc << "," << (recall_sum / q) << ","
        << search_sum << "," << n100_sum << "," << n10_sum << "," << rfix_sum << ","
        << rebuild << "," << (search_sum + rebuild) << ","
        << (search_sum / q) << "," << (rebuild / q) << "," << ((search_sum + rebuild) / q) << ","
        << percentile(search_ms, 0.50) << "," << percentile(search_ms, 0.99) << ","
        << percentile(rfix_ms, 0.50) << "," << percentile(rfix_ms, 0.99) << ","
        << (ndc_sum / q) << "," << expands << "\n";

    std::cout << "NGFIX_SEQ_DONE set=" << set_name
              << " queries=" << n
              << " recall@10=" << (recall_sum / q)
              << " search_ms=" << search_sum
              << " ngfix100_ms=" << n100_sum
              << " ngfix10_ms=" << n10_sum
              << " rfix_ms=" << rfix_sum
              << " rebuild_ms=" << rebuild
              << " total_ms=" << (search_sum + rebuild)
              << " rfix_expansions=" << expands
              << " ndc_per_query=" << (ndc_sum / q)
              << "\n";

    delete index;
    delete[] queries;
    delete[] gts;
    return 0;
}
