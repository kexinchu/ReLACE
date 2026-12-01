#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

using namespace ngfixlib;

// One core, two tasks. Search is a fixed query set. Repair is one of the four
// 1k sets and runs the stock NGFix sequence. Phases:
//   off:    search alone on the original graph
//   during: search and repair are both runnable on the same core
//   after:  search alone on the repaired graph

static double thread_cpu_ms() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) / 1e6;
}

static double wall_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t idx = static_cast<size_t>((v.size() - 1) * p);
    return v[idx];
}

static double mean(const std::vector<double>& v) {
    if (v.empty()) return 0;
    double s = 0;
    for (double x : v) s += x;
    return s / static_cast<double>(v.size());
}

struct SearchBatch {
    std::vector<double> wall_ms;
    std::vector<double> cpu_ms;
    std::vector<double> ndc;
};

static SearchBatch search_n(HNSW_NGFix<float>* index, float* queries, size_t nquery, size_t dim,
                            size_t count, size_t k, size_t ef) {
    SearchBatch b;
    b.wall_ms.reserve(count);
    b.cpu_ms.reserve(count);
    b.ndc.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        float* q = queries + (i % nquery) * dim;
        size_t ndc = 0;
        double c0 = thread_cpu_ms();
        double w0 = wall_ms();
        index->searchKnn(q, k, ef, ndc);
        double w1 = wall_ms();
        double c1 = thread_cpu_ms();
        b.wall_ms.push_back(w1 - w0);
        b.cpu_ms.push_back(c1 - c0);
        b.ndc.push_back(static_cast<double>(ndc));
    }
    return b;
}

static void write_phase(std::ofstream& out, const std::string& set_name, const std::string& phase,
                        const SearchBatch& b, double repair_wall, double repair_cpu, size_t repair_n,
                        uint64_t expansions) {
    out << set_name << "," << phase << "," << b.wall_ms.size() << ","
        << mean(b.wall_ms) << "," << percentile(b.wall_ms, 0.50) << ","
        << percentile(b.wall_ms, 0.95) << "," << percentile(b.wall_ms, 0.99) << ","
        << mean(b.cpu_ms) << "," << percentile(b.cpu_ms, 0.50) << ","
        << percentile(b.cpu_ms, 0.99) << "," << mean(b.ndc) << ","
        << repair_wall << "," << repair_cpu << "," << repair_n << "," << expansions << "\n";
    std::cout << "INTERFERE " << set_name << " " << phase
              << " n=" << b.wall_ms.size()
              << " wall_p50=" << percentile(b.wall_ms, 0.50)
              << " wall_p99=" << percentile(b.wall_ms, 0.99)
              << " cpu_p50=" << percentile(b.cpu_ms, 0.50)
              << " ndc=" << mean(b.ndc)
              << " repair_wall_ms=" << repair_wall
              << " repair_cpu_ms=" << repair_cpu
              << std::endl;
}

int main(int argc, char** argv) {
    std::string index_path, search_path, repair_query_path, repair_gt_path, out_path, set_name = "repair";
    int search_count = 1000;
    int repair_limit = 1000;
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
        else if (arg == "--search_queries") search_path = need();
        else if (arg == "--repair_queries") repair_query_path = need();
        else if (arg == "--repair_gt") repair_gt_path = need();
        else if (arg == "--out") out_path = need();
        else if (arg == "--set") set_name = need();
        else if (arg == "--search_count") search_count = std::stoi(need());
        else if (arg == "--repair_limit") repair_limit = std::stoi(need());
        else if (arg == "--ef") ef_search = std::stoi(need());
        else if (arg == "--efc") efc = std::stoi(need());
        else throw std::runtime_error("unknown arg " + arg);
    }
    if (index_path.empty() || search_path.empty() || repair_query_path.empty() ||
        repair_gt_path.empty() || out_path.empty()) {
        std::cerr << "Usage: bench_search_repair_interfere --index P --search_queries P "
                     "--repair_queries P --repair_gt P --out P [--set name]\n";
        return 1;
    }

    size_t nsearch = 0, search_dim = 0, nrepair = 0, repair_dim = 0, ngt = 0, gt_d = 0;
    float* search_q = LoadData<float>(search_path, nsearch, search_dim);
    float* repair_q = LoadData<float>(repair_query_path, nrepair, repair_dim);
    int* repair_gt = LoadData<int>(repair_gt_path, ngt, gt_d);
    if (nrepair != ngt) throw std::runtime_error("repair query/gt count mismatch");
    if (search_dim != repair_dim) throw std::runtime_error("search/repair dim mismatch");
    if (repair_limit < 0 || static_cast<size_t>(repair_limit) > nrepair) repair_limit = static_cast<int>(nrepair);
    if (search_count < 1) search_count = 1;
    if (gt_d < 100) throw std::runtime_error("repair GT shorter than 100");

    auto* index = new HNSW_NGFix<float>(IP_float, index_path);
    if (index->dim != search_dim) throw std::runtime_error("dim mismatch with index");
    std::cout << "set=" << set_name << " index_n=" << index->n.load()
              << " search_queries=" << nsearch << " repair_queries=" << repair_limit
              << " ef=" << ef_search << " efc=" << efc << std::endl;

    const size_t k_sz = static_cast<size_t>(k);
    const size_t ef_sz = static_cast<size_t>(ef_search);
    SearchBatch off = search_n(index, search_q, nsearch, search_dim, static_cast<size_t>(search_count), k_sz, ef_sz);

    std::atomic<bool> repair_started{false};
    std::atomic<bool> repair_done{false};
    double repair_wall = 0;
    double repair_cpu = 0;
    uint64_t expand0 = index->rfix_expand_count.load();
    std::thread repair([&]() {
        repair_started.store(true, std::memory_order_release);
        double c0 = thread_cpu_ms();
        double w0 = wall_ms();
        for (int i = 0; i < repair_limit; ++i) {
            float* q = repair_q + static_cast<size_t>(i) * repair_dim;
            int* gt = repair_gt + static_cast<size_t>(i) * gt_d;
            bool ok = true;
            for (size_t j = 0; j < gt_d; ++j) {
                if (gt[j] < 0 || static_cast<size_t>(gt[j]) >= index->n.load()) ok = false;
            }
            if (!ok) continue;
            index->NGFix(q, gt, 100, 100, gt_d);
            index->NGFix(q, gt, 10, 10, gt_d);
            index->RFix(q, gt, 10, static_cast<size_t>(efc));
        }
        repair_cpu = thread_cpu_ms() - c0;
        repair_wall = wall_ms() - w0;
        repair_done.store(true, std::memory_order_release);
    });

    while (!repair_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    SearchBatch during;
    size_t issued = 0;
    while (!repair_done.load(std::memory_order_acquire)) {
        size_t slot = static_cast<size_t>(issued % static_cast<size_t>(search_count));
        if (slot >= nsearch) slot %= nsearch;
        float* q = search_q + slot * search_dim;
        size_t ndc = 0;
        double c0 = thread_cpu_ms();
        double w0 = wall_ms();
        index->searchKnn(q, k_sz, ef_sz, ndc);
        double w1 = wall_ms();
        double c1 = thread_cpu_ms();
        during.wall_ms.push_back(w1 - w0);
        during.cpu_ms.push_back(c1 - c0);
        during.ndc.push_back(static_cast<double>(ndc));
        issued += 1;
    }
    repair.join();
    uint64_t expansions = index->rfix_expand_count.load() - expand0;

    SearchBatch after = search_n(index, search_q, nsearch, search_dim, static_cast<size_t>(search_count), k_sz, ef_sz);

    std::ofstream out(out_path);
    out.setf(std::ios::fixed);
    out.precision(3);
    out << "set,phase,search_n,wall_mean_ms,wall_p50_ms,wall_p95_ms,wall_p99_ms,"
           "cpu_mean_ms,cpu_p50_ms,cpu_p99_ms,ndc_mean,repair_wall_ms,repair_cpu_ms,repair_n,rfix_expansions\n";
    write_phase(out, set_name, "off", off, 0, 0, 0, 0);
    write_phase(out, set_name, "during", during, repair_wall, repair_cpu, static_cast<size_t>(repair_limit), expansions);
    write_phase(out, set_name, "after", after, 0, 0, static_cast<size_t>(repair_limit), expansions);

    delete index;
    delete[] search_q;
    delete[] repair_q;
    delete[] repair_gt;
    std::cout << "INTERFERE_DONE " << set_name << std::endl;
    return 0;
}
