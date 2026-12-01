// For one repaired graph, record whether each evaluation search scans a
// directed edge that is present after repair and absent before it.

#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <omp.h>

using namespace ngfixlib;

static std::vector<std::vector<uint32_t>> Adjacency(HNSW_NGFix<float>* index) {
    const size_t n = index->n.load();
    std::vector<std::vector<uint32_t>> adj(n);
    for (size_t u = 0; u < n; ++u) {
        auto [outs, sz, st] = index->getNeighbors(static_cast<id_t>(u));
        adj[u].reserve(static_cast<size_t>(sz));
        for (int i = st; i < st + sz; ++i) {
            adj[u].push_back(static_cast<uint32_t>(outs[i]));
        }
        std::sort(adj[u].begin(), adj[u].end());
        adj[u].erase(std::unique(adj[u].begin(), adj[u].end()), adj[u].end());
    }
    return adj;
}

int main(int argc, char** argv) {
    std::string base_path, repair_path, query_path, out_path;
    int threads = 16;
    int k = 10;
    int ef = 100;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need = [&]() {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return std::string(argv[++i]);
        };
        if (arg == "--base") base_path = need();
        else if (arg == "--repair") repair_path = need();
        else if (arg == "--queries") query_path = need();
        else if (arg == "--out") out_path = need();
        else if (arg == "--threads") threads = std::stoi(need());
        else if (arg == "--k") k = std::stoi(need());
        else if (arg == "--ef") ef = std::stoi(need());
        else throw std::runtime_error("unknown arg " + arg);
    }
    if (base_path.empty() || repair_path.empty() || query_path.empty() || out_path.empty()) {
        std::cerr << "Usage: bench_edge_coverage --base P --repair P --queries P --out P "
                     "[--threads 16] [--k 10] [--ef 100]\n";
        return 1;
    }

    size_t nq = 0, dim = 0;
    float* queries = LoadData<float>(query_path, nq, dim);
    std::cout << "queries=" << nq << " dim=" << dim << std::endl;

    std::cout << "load base" << std::endl;
    auto* base = new HNSW_NGFix<float>(IP_float, base_path);
    if (base->dim != dim) throw std::runtime_error("base dim mismatch");
    auto base_adj = Adjacency(base);
    const size_t base_n = base_adj.size();
    delete base;
    std::cout << "base_n=" << base_n << std::endl;

    std::cout << "load repair" << std::endl;
    auto* repair = new HNSW_NGFix<float>(IP_float, repair_path);
    if (repair->dim != dim) throw std::runtime_error("repair dim mismatch");
    const size_t repair_n = repair->n.load();
    const size_t n = std::min(base_n, repair_n);
    std::vector<uint32_t> off(n + 1);
    std::vector<uint32_t> dest;
    size_t added = 0;
    for (size_t u = 0; u < n; ++u) {
        off[u] = static_cast<uint32_t>(dest.size());
        auto [outs, sz, st] = repair->getNeighbors(static_cast<id_t>(u));
        std::vector<uint32_t> cur;
        cur.reserve(static_cast<size_t>(sz));
        for (int i = st; i < st + sz; ++i) cur.push_back(static_cast<uint32_t>(outs[i]));
        std::sort(cur.begin(), cur.end());
        cur.erase(std::unique(cur.begin(), cur.end()), cur.end());
        const auto& prev = base_adj[u];
        size_t i = 0, j = 0;
        while (i < cur.size()) {
            if (j == prev.size() || cur[i] < prev[j]) {
                dest.push_back(cur[i]);
                ++added;
                ++i;
            } else if (cur[i] == prev[j]) {
                ++i;
                ++j;
            } else {
                ++j;
            }
        }
        if (dest.size() > static_cast<size_t>(UINT32_MAX)) {
            throw std::runtime_error("added-edge CSR exceeds uint32");
        }
    }
    off[n] = static_cast<uint32_t>(dest.size());
    base_adj.clear();
    base_adj.shrink_to_fit();
    std::cout << "repair_n=" << repair_n << " added_edges=" << added << std::endl;

    std::vector<uint8_t> hit(nq);
    #pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
    for (int qi = 0; qi < static_cast<int>(nq); ++qi) {
        float* q = queries + static_cast<size_t>(qi) * dim;
        bool touched = repair->searchScansAddedEdge(q, static_cast<size_t>(k), static_cast<size_t>(ef),
                                                    n, off.data(), dest.data());
        hit[static_cast<size_t>(qi)] = touched ? 1 : 0;
    }
    size_t covered = 0;
    for (uint8_t h : hit) covered += h;
    std::cout << "covered=" << covered << " of " << nq << std::endl;

    std::ofstream out(out_path, std::ios::binary);
    uint64_t nq64 = nq;
    uint64_t added64 = added;
    out.write(reinterpret_cast<const char*>(&nq64), sizeof(nq64));
    out.write(reinterpret_cast<const char*>(&added64), sizeof(added64));
    out.write(reinterpret_cast<const char*>(hit.data()), static_cast<std::streamsize>(nq));
    if (!out) throw std::runtime_error("failed to write " + out_path);
    delete repair;
    delete[] queries;
    return 0;
}
