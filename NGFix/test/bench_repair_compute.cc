#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <bitset>
#include <chrono>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace ngfixlib;

// Repair-selection cost only. searchKnn / RFix / searchCloserPoints are not called.
// Fine-grained is the standard NGFix pair objective (CalculateHardness +
// getDefectsFixingEdges). Coarse-grained is the grouped path in
// HNSW_Ours::NGFixOptimized (2-hop groups, group-index hardness, EH-heap
// selection). S is clamped to the ground-truth row length: the stock NGFix()
// call uses S = min(MAX_S, 2*Nq), which reads past a top-100 GT row.

struct Cost {
    uint64_t hardness_ns = 0;
    uint64_t select_ns = 0;
    uint64_t install_ns = 0;
    uint64_t dist_evals = 0;
    uint64_t dist_ns = 0;
    uint64_t pair_checks = 0;
    uint64_t same_group_skips = 0;
    uint64_t reachable_skips = 0;
    uint64_t closure_steps = 0;
    uint64_t neighbor_scans = 0;
    uint64_t edges_proposed = 0;
    uint64_t groups = 0;
    uint64_t fallback = 0;
    uint64_t inf_pairs = 0;
    uint64_t finite_pairs = 0;
    uint64_t queries = 0;
};

static uint64_t ns_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now() - t0)
        .count();
}

static void install_edges(
    HNSW_NGFix<float>* index,
    const std::unordered_map<id_t, std::vector<std::pair<id_t, uint16_t>>>& edges,
    Cost& c) {
    auto t0 = std::chrono::steady_clock::now();
    size_t mex = index->mex();
    for (auto& [u, vs] : edges) {
        if (u >= index->n) continue;
        for (auto [v, eh] : vs) {
            if (v >= index->n) continue;
            index->Graph[u].add_ngfix_neighbors(v, eh, mex);
            c.edges_proposed += 1;
        }
    }
    c.install_ns += ns_since(t0);
}

static bool gt_in_range(HNSW_NGFix<float>* index, const int* gt, size_t s) {
    for (size_t i = 0; i < s; ++i) {
        if (gt[i] < 0 || static_cast<size_t>(gt[i]) >= index->n) return false;
    }
    return true;
}

static void fine_one(HNSW_NGFix<float>* index, float* query, int* gt, size_t Nq, size_t Kh, size_t S, Cost& c) {
    auto t0 = std::chrono::steady_clock::now();
    auto H = index->CalculateHardness(gt, Nq, Kh, S);
    c.hardness_ns += ns_since(t0);
    c.closure_steps += S * S;

    std::vector<std::bitset<MAX_Nq>> f(Nq);
    uint64_t zeros = 0;
    uint64_t finite = 0;
    uint64_t infs = 0;
    for (size_t i = 0; i < Nq; ++i) {
        for (size_t j = 0; j < Nq; ++j) {
            bool reachable = H[i][j] <= Kh;
            f[i][j] = reachable;
            if (H[i][j] == EH_INF) infs += 1;
            else finite += 1;
            if (!reachable) zeros += 1;
        }
    }
    c.pair_checks += static_cast<uint64_t>(Nq) * Nq;
    c.dist_evals += zeros;
    c.inf_pairs += infs;
    c.finite_pairs += finite;

    auto t1 = std::chrono::steady_clock::now();
    auto edges = index->getDefectsFixingEdges(f.data(), H, query, gt, Nq, Kh);
    c.select_ns += ns_since(t1);
    install_edges(index, edges, c);
    c.queries += 1;
}

// Production grouping: directed 2-hop BFS, global visited, groups[0] is the seed.
static std::vector<std::vector<int>> group_nodes(HNSW_NGFix<float>* index, int* node_ids, size_t M, Cost& c) {
    std::vector<std::vector<int>> groups;
    std::unordered_set<int> visited;
    std::unordered_set<int> node_set;
    node_set.reserve(M * 2);
    for (size_t i = 0; i < M; ++i) node_set.insert(node_ids[i]);

    std::unordered_map<int, std::vector<int>> adj;
    adj.reserve(M * 2);
    for (size_t i = 0; i < M; ++i) {
        int u = node_ids[i];
        if (u < 0 || static_cast<size_t>(u) >= index->max_elements) continue;
        c.neighbor_scans += 1;
        auto [neighbors, sz, st] = index->getNeighbors(u);
        for (int j = st; j < st + sz; ++j) {
            int v = neighbors[j];
            if (v < 0 || static_cast<size_t>(v) >= index->max_elements) continue;
            if (node_set.find(v) != node_set.end()) adj[u].push_back(v);
        }
    }

    for (size_t i = 0; i < M; ++i) {
        int start = node_ids[i];
        if (visited.count(start)) continue;
        std::vector<int> group;
        std::queue<std::pair<int, int>> bfs;
        std::unordered_set<int> in_group;
        bfs.push({start, 0});
        in_group.insert(start);
        visited.insert(start);
        group.push_back(start);
        while (!bfs.empty()) {
            auto [cur, hops] = bfs.front();
            bfs.pop();
            if (hops >= 2) continue;
            auto it = adj.find(cur);
            if (it == adj.end()) continue;
            for (int nb : it->second) {
                if (!in_group.count(nb) && !visited.count(nb)) {
                    in_group.insert(nb);
                    visited.insert(nb);
                    group.push_back(nb);
                    bfs.push({nb, hops + 1});
                }
            }
        }
        if (!group.empty()) groups.push_back(std::move(group));
    }
    return groups;
}

static std::unordered_map<id_t, std::vector<std::pair<id_t, uint16_t>>> coarse_select(
    HNSW_NGFix<float>* index,
    std::vector<std::bitset<MAX_Nq>>& f,
    const std::vector<std::vector<uint16_t>>& H,
    int* gt,
    size_t Nq,
    const std::vector<int>* groups_of,
    Cost& c) {
    bool use_grouping = groups_of && !groups_of->empty();
    std::vector<std::pair<uint16_t, std::pair<int, int>>> candidates;
    candidates.reserve(use_grouping ? Nq * 2 : Nq * Nq / 2);
    for (int i = 0; i < static_cast<int>(Nq); ++i) {
        if (use_grouping && (*groups_of)[i] < 0) continue;
        int g_i = use_grouping ? (*groups_of)[i] : -1;
        for (int j = i + 1; j < static_cast<int>(Nq); ++j) {
            c.pair_checks += 1;
            if (f[i][j]) {
                c.reachable_skips += 1;
                continue;
            }
            if (use_grouping) {
                int g_j = (*groups_of)[j];
                if (g_i >= 0 && g_j >= 0 && g_i == g_j) {
                    c.same_group_skips += 1;
                    continue;
                }
            }
            uint16_t eh = H[i][j];
            int u = gt[i];
            int v = gt[j];
            c.dist_evals += 1;
            auto td = std::chrono::steady_clock::now();
            (void)index->getDist(u, v);
            c.dist_ns += ns_since(td);
            candidates.push_back({eh, {i, j}});
        }
    }
    std::unordered_map<id_t, std::vector<std::pair<id_t, uint16_t>>> edges;
    if (candidates.empty()) return edges;
    auto cmp = [](const auto& a, const auto& b) { return a.first < b.first; };
    std::make_heap(candidates.begin(), candidates.end(), cmp);
    size_t iterations = 0;
    while (!candidates.empty()) {
        iterations += 1;
        std::pop_heap(candidates.begin(), candidates.end(), cmp);
        auto [eh, ij] = candidates.back();
        candidates.pop_back();
        int i = ij.first;
        int j = ij.second;
        if (f[i][j]) continue;
        edges[gt[i]].push_back({gt[j], eh});
        f[i][j] = 1;
        for (size_t k = 0; k < Nq; ++k) {
            if (f[k][i]) f[k] |= f[j];
        }
        if (candidates.size() > 200 && iterations % 100 == 0) {
            size_t w = 0;
            for (size_t r = 0; r < candidates.size(); ++r) {
                auto [e2, p2] = candidates[r];
                if (!f[p2.first][p2.second]) {
                    if (w != r) candidates[w] = candidates[r];
                    w += 1;
                }
            }
            candidates.resize(w);
            if (!candidates.empty()) std::make_heap(candidates.begin(), candidates.end(), cmp);
        }
    }
    return edges;
}

static void coarse_one(HNSW_NGFix<float>* index, float* query, int* gt, size_t Nq, size_t Kh, size_t S, Cost& c) {
    auto t0 = std::chrono::steady_clock::now();
    size_t total = std::min(Nq, S);
    auto groups = group_nodes(index, gt, total, c);
    size_t m = groups.size();
    c.groups += m;

    // Same fallback as CalculateHardnessGroupedWithMapping: full hardness, then the
    // undirected EH-heap selector (group pointer is cleared, so it is not fine selection).
    if (m == 0 || m >= total * 7 / 10) {
        c.fallback += 1;
        auto H = index->CalculateHardness(gt, Nq, Kh, S);
        c.hardness_ns += ns_since(t0);
        c.closure_steps += static_cast<uint64_t>(S) * S;
        std::vector<std::bitset<MAX_Nq>> f(Nq);
        for (size_t i = 0; i < Nq; ++i) {
            for (size_t j = 0; j < Nq; ++j) {
                f[i][j] = (H[i][j] <= Kh);
                if (H[i][j] == EH_INF) c.inf_pairs += 1;
                else c.finite_pairs += 1;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        auto edges = coarse_select(index, f, H, gt, Nq, nullptr, c);
        c.select_ns += ns_since(t1);
        install_edges(index, edges, c);
        c.queries += 1;
        return;
    }

    std::unordered_map<int, int> node_to_group;
    node_to_group.reserve(total * 2);
    std::vector<int> node_idx_to_group(Nq, -1);
    for (size_t gid = 0; gid < groups.size(); ++gid) {
        for (int id : groups[gid]) node_to_group[id] = static_cast<int>(gid);
    }
    for (size_t idx = 0; idx < total; ++idx) {
        auto it = node_to_group.find(gt[idx]);
        if (it != node_to_group.end()) node_idx_to_group[idx] = it->second;
    }

    std::unordered_map<int, std::vector<int>> gq;
    for (size_t gid = 0; gid < groups.size(); ++gid) {
        if (groups[gid].empty()) continue;
        int u = groups[gid][0];
        if (u < 0 || static_cast<size_t>(u) >= index->max_elements) continue;
        c.neighbor_scans += 1;
        std::unordered_set<int> seen;
        auto [neighbors, sz, st] = index->getNeighbors(u);
        for (int j = st; j < st + sz; ++j) {
            int v = neighbors[j];
            auto it = node_to_group.find(v);
            if (it == node_to_group.end()) continue;
            int vg = it->second;
            if (vg != static_cast<int>(gid) && !seen.count(vg)) {
                gq[static_cast<int>(gid)].push_back(vg);
                seen.insert(vg);
            }
        }
    }

    std::vector<std::vector<uint16_t>> Hg(m, std::vector<uint16_t>(m, EH_INF));
    for (size_t i = 0; i < m; ++i) Hg[i][i] = static_cast<uint16_t>(i);
    for (auto& [gid, nbs] : gq) {
        for (int nb : nbs) {
            if (gid >= 0 && nb >= 0 && static_cast<size_t>(nb) < m) {
                Hg[gid][nb] = static_cast<uint16_t>(std::max(gid, nb));
            }
        }
    }
    for (size_t h = 0; h < m; ++h) {
        for (size_t i = 0; i < m; ++i) {
            if (Hg[i][h] == EH_INF) continue;
            for (size_t j = 0; j < m; ++j) {
                c.closure_steps += 1;
                if (Hg[h][j] == EH_INF) continue;
                uint16_t mx = std::max(Hg[i][h], Hg[h][j]);
                uint16_t neu = std::max(std::max(static_cast<uint16_t>(i), static_cast<uint16_t>(j)),
                                         std::max(static_cast<uint16_t>(h), mx));
                if (Hg[i][j] == EH_INF || neu < Hg[i][j]) Hg[i][j] = neu;
            }
        }
    }

    std::vector<std::vector<uint16_t>> H(Nq, std::vector<uint16_t>(Nq, EH_INF));
    std::vector<int> valid;
    valid.reserve(total);
    for (size_t i = 0; i < total; ++i) {
        if (node_idx_to_group[i] >= 0) valid.push_back(static_cast<int>(i));
    }
    for (size_t a = 0; a < valid.size(); ++a) {
        int i = valid[a];
        int gi = node_idx_to_group[i];
        for (size_t b = 0; b < valid.size(); ++b) {
            int j = valid[b];
            int gj = node_idx_to_group[j];
            H[i][j] = Hg[gi][gj];
        }
    }
    c.hardness_ns += ns_since(t0);

    std::vector<std::bitset<MAX_Nq>> f(Nq);
    for (size_t i = 0; i < Nq; ++i) {
        for (size_t j = 0; j < Nq; ++j) {
            f[i][j] = (H[i][j] <= Kh);
            if (H[i][j] == EH_INF) c.inf_pairs += 1;
            else c.finite_pairs += 1;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    auto edges = coarse_select(index, f, H, gt, Nq, &node_idx_to_group, c);
    c.select_ns += ns_since(t1);
    install_edges(index, edges, c);
    c.queries += 1;
}

static void write_row(std::ofstream& out, const std::string& set_name, const std::string& method,
                      size_t nq, size_t kh, size_t s, const Cost& c) {
    double q = std::max<uint64_t>(c.queries, 1);
    auto ms = [](uint64_t ns) { return ns / 1e6; };
    out << set_name << "," << method << "," << c.queries << "," << nq << "," << kh << "," << s << ","
        << ms(c.hardness_ns) << "," << ms(c.select_ns) << "," << ms(c.install_ns) << ","
        << ms(c.hardness_ns + c.select_ns + c.install_ns) << "," << ms(c.dist_ns) << ","
        << c.dist_evals << "," << c.pair_checks << "," << c.same_group_skips << "," << c.reachable_skips << ","
        << c.closure_steps << ","
        << c.neighbor_scans << "," << c.edges_proposed << "," << c.groups << ","
        << c.fallback << "," << c.inf_pairs << "," << c.finite_pairs << ","
        << (c.dist_evals / q) << "," << (c.edges_proposed / q) << "," << (c.groups / q) << "\n";
    std::cout << "COST " << set_name << " " << method
              << " queries=" << c.queries
              << " compute_ms=" << ms(c.hardness_ns + c.select_ns)
              << " install_ms=" << ms(c.install_ns)
              << " total_ms=" << ms(c.hardness_ns + c.select_ns + c.install_ns)
              << " dist_evals=" << c.dist_evals
              << " pair_checks=" << c.pair_checks
              << " edges=" << c.edges_proposed
              << " avg_groups=" << (c.groups / q)
              << " fallback=" << c.fallback
              << " inf_pairs=" << c.inf_pairs
              << "\n";
}

int main(int argc, char** argv) {
    std::string index_path, query_path, gt_path, out_path, set_name = "queries";
    size_t nq = 100;
    size_t kh = 100;
    int limit = 1000;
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
        else if (arg == "--nq") nq = std::stoul(need());
        else if (arg == "--kh") kh = std::stoul(need());
        else if (arg == "--limit") limit = std::stoi(need());
        else throw std::runtime_error("unknown arg " + arg);
    }
    if (index_path.empty() || query_path.empty() || gt_path.empty() || out_path.empty()) {
        std::cerr << "Usage: bench_repair_compute --index P --queries P --gt P --out P "
                     "[--set name] [--nq 100] [--kh 100] [--limit 1000]\n";
        return 1;
    }

    size_t nquery = 0, dim = 0, ngt = 0, gt_d = 0;
    float* queries = LoadData<float>(query_path, nquery, dim);
    int* gts = LoadData<int>(gt_path, ngt, gt_d);
    if (nquery != ngt) throw std::runtime_error("query/gt count mismatch");
    if (limit < 0 || static_cast<size_t>(limit) > nquery) limit = static_cast<int>(nquery);
    if (nq > gt_d) throw std::runtime_error("Nq exceeds ground-truth width");
    if (nq > MAX_Nq) throw std::runtime_error("Nq exceeds MAX_Nq");
    // Stock NGFix: S = min(MAX_S, 2*Nq). Clamp to the stored ground-truth width.
    size_t S = std::min(std::min(MAX_S, 2 * nq), gt_d);
    size_t stock_S = std::min(MAX_S, 2 * nq);
    std::cout << "set=" << set_name << " queries=" << limit << " dim=" << dim
              << " gt_d=" << gt_d << " Nq=" << nq << " Kh=" << kh
              << " S_used=" << S << " stock_NGFix_S=" << stock_S << "\n";
    if (stock_S > gt_d) {
        std::cout << "BUG stock NGFix() would read S=" << stock_S
                  << " from a ground-truth row of length " << gt_d
                  << "; this bench clamps S to " << S << "\n";
    }

    auto run = [&](const std::string& method, bool coarse, size_t pass_nq, size_t pass_kh, size_t pass_s) {
        std::cout << "load index for " << method << "\n";
        auto* index = new HNSW_NGFix<float>(IP_float, index_path);
        if (index->dim != dim) throw std::runtime_error("query dim != index dim");
        Cost cost;
        size_t skipped = 0;
        for (int i = 0; i < limit; ++i) {
            float* q = queries + static_cast<size_t>(i) * dim;
            int* gt = gts + static_cast<size_t>(i) * gt_d;
            if (!gt_in_range(index, gt, pass_s)) {
                skipped += 1;
                continue;
            }
            if (coarse) coarse_one(index, q, gt, pass_nq, pass_kh, pass_s, cost);
            else fine_one(index, q, gt, pass_nq, pass_kh, pass_s, cost);
            if (i % 100 == 0) {
                std::cout << "REPAIR_COST_PROGRESS {\"set\":\"" << set_name << "\",\"method\":\""
                          << method << "\",\"query\":" << i << "}\n";
            }
        }
        if (skipped) std::cout << "skipped_oob " << method << " " << skipped << "\n";
        delete index;
        return cost;
    };

    // One fresh index per method. Fine applies the Nq=100 pass, then the Nq=10
    // pass on that updated graph, matching repair_ngfix_queries.cc and omitting RFix.
    auto run_fine = [&]() {
        std::cout << "load index for fine\n";
        auto* index = new HNSW_NGFix<float>(IP_float, index_path);
        if (index->dim != dim) throw std::runtime_error("query dim != index dim");
        Cost pass100;
        Cost pass10;
        size_t s10 = std::min<size_t>(std::min(MAX_S, static_cast<size_t>(20)), gt_d);
        for (int i = 0; i < limit; ++i) {
            float* q = queries + static_cast<size_t>(i) * dim;
            int* gt = gts + static_cast<size_t>(i) * gt_d;
            if (!gt_in_range(index, gt, S)) continue;
            fine_one(index, q, gt, nq, kh, S, pass100);
            if (gt_d >= 20) fine_one(index, q, gt, 10, 10, s10, pass10);
            if (i % 100 == 0) {
                std::cout << "REPAIR_COST_PROGRESS {\"set\":\"" << set_name
                          << "\",\"method\":\"fine\",\"query\":" << i << "}\n";
            }
        }
        delete index;
        return std::pair<Cost, Cost>{pass100, pass10};
    };
    auto [fine100, fine10] = run_fine();
    Cost coarse = run("coarse", true, nq, kh, S);

    std::ofstream out(out_path);
    out << "set,method,queries,nq,kh,s,hardness_ms,select_ms,install_ms,total_ms,dist_ms,"
           "dist_evals,pair_checks,same_group_skips,reachable_skips,closure_steps,neighbor_scans,edges_proposed,groups,"
           "fallback,inf_pairs,finite_pairs,dist_per_query,edges_per_query,groups_per_query\n";
    out.setf(std::ios::fixed);
    out.precision(3);
    write_row(out, set_name, "fine_nq100", nq, kh, S, fine100);
    write_row(out, set_name, "fine_nq10_after100", 10, 10, std::min<size_t>(20, gt_d), fine10);
    write_row(out, set_name, "coarse_nq100", nq, kh, S, coarse);

    delete[] queries;
    delete[] gts;
    std::cout << "REPAIR_COST_DONE {\"set\":\"" << set_name << "\",\"out\":\"" << out_path << "\"}\n";
    return 0;
}
