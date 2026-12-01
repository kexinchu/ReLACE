#include "ngfixlib/graph/hnsw_ngfix.h"
#include "tools/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace ngfixlib;

// Method A is the kNN NGFix repair consumes. AKNNGroundTruth searches with
// efC_AKNN (default 1500) and NGFix keeps Nq=100 of that beam. searchKnn(k=100,
// ef=1500) returns that same top-100.
//
// Method B first runs an ordinary top-100 search. That pass is not timed. It
// records the top-100 and a position bitmap of every visited node: one bit per
// node id, packed into 128-bit words. The 100 result slots also fit in one
// 128-bit mask (bit i set when that neighbor was expanded). The timed part
// resumes from this state, raising ef until the closest 100 ids match method A.

namespace {

struct alignas(16) Word128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

struct VisitBitmap {
    std::vector<Word128> words;
    size_t nbits = 0;

    VisitBitmap() = default;
    explicit VisitBitmap(size_t n) : words((n + 127) / 128), nbits(n) {}

    void set(size_t i) {
        Word128& w = words[i >> 7];
        unsigned b = static_cast<unsigned>(i & 127);
        if (b < 64) w.lo |= 1ull << b;
        else w.hi |= 1ull << (b - 64);
    }

    bool test(size_t i) const {
        const Word128& w = words[i >> 7];
        unsigned b = static_cast<unsigned>(i & 127);
        if (b < 64) return (w.lo >> b) & 1ull;
        return (w.hi >> (b - 64)) & 1ull;
    }

    void prefetch(size_t i) const {
        _mm_prefetch(reinterpret_cast<const char*>(&words[i >> 7]), _MM_HINT_T0);
    }
};

struct Item {
    float dist = 0;
    id_t id = 0;
    bool deleted = false;
    bool expanded = false;
};

struct Farther {
    bool operator()(const Item& a, const Item& b) const {
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.id < b.id;
    }
};

struct Closer {
    bool operator()(const Item& a, const Item& b) const {
        if (a.dist != b.dist) return a.dist > b.dist;
        return a.id < b.id;
    }
};

using Beam = std::priority_queue<Item, std::vector<Item>, Farther>;
using Near = std::priority_queue<Item, std::vector<Item>, Closer>;

struct Snapshot {
    VisitBitmap visited;
    std::vector<Item> beam;
    std::vector<Item> pending;
    std::vector<Item> held;
    std::vector<id_t> topk;
    uint64_t mask_lo = 0;
    uint64_t mask_hi = 0;
    size_t visited_nodes = 0;
    size_t expanded_in_topk = 0;
};

struct ContResult {
    double us = 0;
    double restore_us = 0;
    size_t ndc = 0;
    size_t final_ef = 0;
    size_t overlap = 0;
    bool matched = false;
    std::vector<id_t> topk;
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

std::vector<id_t> IdsOf(const std::vector<std::pair<float, id_t>>& ranked) {
    std::vector<id_t> ids;
    ids.reserve(ranked.size());
    for (auto [dist, id] : ranked) ids.push_back(id);
    return ids;
}

size_t Overlap(const std::vector<id_t>& got, const std::vector<id_t>& target) {
    std::unordered_set<id_t> have(target.begin(), target.end());
    size_t n = 0;
    for (id_t id : got) if (have.count(id)) n += 1;
    return n;
}

bool SameSet(const std::vector<id_t>& a, const std::vector<id_t>& b) {
    return a.size() == b.size() && Overlap(a, b) == a.size();
}

void SetMaskBit(uint64_t& lo, uint64_t& hi, int i) {
    if (i < 64) lo |= 1ull << i;
    else hi |= 1ull << (i - 64);
}

void WriteIbin(const std::string& path, const std::vector<int32_t>& flat, uint32_t n, uint32_t d) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    out.write(reinterpret_cast<const char*>(&n), 4);
    out.write(reinterpret_cast<const char*>(&d), 4);
    out.write(reinterpret_cast<const char*>(flat.data()), static_cast<std::streamsize>(flat.size() * sizeof(int32_t)));
}

std::vector<Item> DumpBeam(const Beam& beam) {
    auto copy = beam;
    std::vector<Item> items;
    items.reserve(copy.size());
    while (!copy.empty()) {
        items.push_back(copy.top());
        copy.pop();
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.id < b.id;
    });
    return items;
}

Snapshot Capture(HNSW_NGFix<float>* index, float* query, size_t k, size_t ef) {
    Search_QuadHeap q(static_cast<uint32_t>(ef), index->visited_list_pool_);
    Snapshot snap;
    snap.visited = VisitBitmap(index->max_elements);
    struct Seen { float dist; bool deleted; };
    std::unordered_map<id_t, Seen> meta;
    meta.reserve(4096);
    std::unordered_set<id_t> expanded;
    expanded.reserve(4096);

    auto touch = [&](id_t id, float dist, bool deleted) {
        snap.visited.set(id);
        meta.emplace(id, Seen{dist, deleted});
    };

    if (index->entry_point >= index->max_elements) throw std::runtime_error("invalid entry point");
    id_t ep = static_cast<id_t>(index->entry_point);
    float dist0 = index->getQueryDist(ep, query);
    bool del0 = index->is_deleted(ep);
    q.push(ep, dist0, del0);
    q.set_visited(ep);
    touch(ep, dist0, del0);

    bool paused = false;
    float paused_dist = 0;
    id_t paused_id = 0;
    while (!q.is_empty()) {
        auto cur = q.get_next_id();
        float dist = -cur.first;
        id_t node_id = cur.second;
        if (q.top_candidates.size() > 0 && dist > q.get_dist_bound()) {
            paused = true;
            paused_dist = dist;
            paused_id = node_id;
            break;
        }
        expanded.insert(node_id);
        if (node_id >= index->max_elements) continue;
        std::shared_lock<std::shared_mutex> lock(index->getNodeLock(node_id));
        auto [outs, sz, st] = index->getNeighbors(node_id);
        int end = static_cast<int>(st) + static_cast<int>(sz);
        for (int i = static_cast<int>(st); i < end; ++i) {
            id_t cid = outs[i];
            if (cid >= index->max_elements) continue;
            if (i + 1 < end) q.prefetch_visited_list(outs[i + 1]);
            if (q.is_visited(cid)) continue;
            q.set_visited(cid);
            float cd = index->getQueryDist(cid, query);
            bool deleted = index->is_deleted(cid);
            q.push(cid, cd, deleted);
            touch(cid, cd, deleted);
        }
    }

    std::unordered_set<id_t> in_beam;
    std::unordered_set<id_t> in_pending;
    for (auto [dist, id] : q.top_candidates.get_all_elements()) {
        in_beam.insert(id);
        snap.beam.push_back(Item{dist, id, false, true});
    }
    for (auto [neg_dist, id] : q.candidate_set.get_all_elements()) {
        in_pending.insert(id);
        auto it = meta.find(id);
        bool deleted = it == meta.end() ? index->is_deleted(id) : it->second.deleted;
        snap.pending.push_back(Item{-neg_dist, id, deleted, false});
    }
    if (paused && !in_pending.count(paused_id)) {
        in_pending.insert(paused_id);
        auto it = meta.find(paused_id);
        bool deleted = it == meta.end() ? index->is_deleted(paused_id) : it->second.deleted;
        snap.pending.push_back(Item{paused_dist, paused_id, deleted, false});
    }
    q.releaseVisitedList();

    for (auto [id, seen] : meta) {
        if (in_beam.count(id) || in_pending.count(id)) continue;
        snap.held.push_back(Item{seen.dist, id, seen.deleted, expanded.count(id) > 0});
    }
    std::sort(snap.beam.begin(), snap.beam.end(), [](const Item& a, const Item& b) {
        if (a.dist != b.dist) return a.dist < b.dist;
        return a.id < b.id;
    });
    snap.topk.reserve(std::min(k, snap.beam.size()));
    for (size_t i = 0; i < snap.beam.size() && i < k; ++i) {
        snap.topk.push_back(snap.beam[i].id);
        if (expanded.count(snap.beam[i].id)) {
            SetMaskBit(snap.mask_lo, snap.mask_hi, static_cast<int>(i));
            snap.expanded_in_topk += 1;
        }
    }
    snap.visited_nodes = meta.size();
    return snap;
}

struct Resume {
    VisitBitmap visited;
    Search_QuadHeap q;
    Near held;

    Resume(uint32_t ef, const std::shared_ptr<VisitedListPool>& pool) : q(ef, pool) {}
};

Resume Prepare(HNSW_NGFix<float>* index, const Snapshot& snap, size_t ef_start) {
    Resume state(static_cast<uint32_t>(ef_start), index->visited_list_pool_);
    state.visited = snap.visited;
    for (const Item& it : snap.beam) state.q.top_candidates.push({it.dist, it.id});
    for (const Item& it : snap.pending) state.q.candidate_set.push({-it.dist, it.id});
    for (const Item& it : snap.held) state.held.push(it);
    return state;
}

std::vector<id_t> ClosestIds(Search_QuadHeap& q, size_t k) {
    auto ranked = q.top_candidates.get_all_elements();
    if (ranked.size() > k) {
        std::nth_element(ranked.begin(), ranked.begin() + static_cast<long>(k), ranked.end());
        ranked.resize(k);
    }
    std::sort(ranked.begin(), ranked.end());
    std::vector<id_t> ids;
    ids.reserve(ranked.size());
    for (auto [dist, id] : ranked) ids.push_back(id);
    return ids;
}

ContResult Continue(HNSW_NGFix<float>* index, float* query, Resume& state,
                    const std::vector<id_t>& target, size_t ef_start, size_t ef_step, size_t ef_max,
                    bool stop_on_match) {
    ContResult out;
    const size_t k = target.size();
    std::unordered_set<id_t> target_set(target.begin(), target.end());
    size_t ef = ef_start;
    size_t ndc = 0;
    Search_QuadHeap& q = state.q;

    auto overlap_now = [&](const std::vector<id_t>& ids) {
        size_t n = 0;
        for (id_t id : ids) if (target_set.count(id)) n += 1;
        return n;
    };
    auto matched = [&](const std::vector<id_t>& ids) {
        return ids.size() == k && overlap_now(ids) == k;
    };
    auto take = [&](float dist) {
        return q.top_candidates.size() < q.L || dist < q.get_dist_bound();
    };
    auto push_beam = [&](float dist, id_t id, bool deleted) {
        if (deleted) return;
        q.top_candidates.push({dist, id});
        while (q.top_candidates.size() > q.L) q.top_candidates.pop();
    };
    auto admit_new = [&](float dist, id_t id, bool deleted) {
        state.visited.set(id);
        if (!take(dist)) {
            state.held.push(Item{dist, id, deleted, false});
            return;
        }
        q.candidate_set.push({-dist, id});
        push_beam(dist, id, deleted);
    };
    auto readmit = [&]() {
        while (!state.held.empty()) {
            Item it = state.held.top();
            if (!take(it.dist)) break;
            state.held.pop();
            if (!it.expanded) q.candidate_set.push({-it.dist, it.id});
            push_beam(it.dist, it.id, it.deleted);
        }
    };
    auto expand = [&]() {
        while (!q.candidate_set.empty()) {
            auto cur = q.candidate_set.top();
            q.candidate_set.pop();
            float dist = -cur.first;
            id_t node_id = cur.second;
            if (q.top_candidates.size() > 0 && dist > q.get_dist_bound()) {
                q.candidate_set.push(cur);
                break;
            }
            if (node_id >= index->max_elements) continue;
            std::shared_lock<std::shared_mutex> lock(index->getNodeLock(node_id));
            auto [outs, sz, st] = index->getNeighbors(node_id);
            int end = static_cast<int>(st) + static_cast<int>(sz);
            for (int i = static_cast<int>(st); i < end; ++i) {
                id_t cid = outs[i];
                if (cid >= index->max_elements) continue;
                if (i + 1 < end) state.visited.prefetch(outs[i + 1]);
                if (state.visited.test(cid)) continue;
                float cd = index->getQueryDist(cid, query);
                ndc += 1;
                admit_new(cd, cid, index->is_deleted(cid));
            }
        }
    };

    auto t0 = std::chrono::steady_clock::now();
    std::vector<id_t> ids = ClosestIds(q, k);
    while (true) {
        if (stop_on_match && matched(ids)) break;
        if (ef >= ef_max) break;
        size_t next = std::min(ef_max, ef + ef_step);
        if (next == ef) break;
        ef = next;
        q.L = static_cast<uint32_t>(ef);
        readmit();
        expand();
        ids = ClosestIds(q, k);
        if (q.candidate_set.empty() && state.held.empty()) break;
    }
    auto t1 = std::chrono::steady_clock::now();
    q.releaseVisitedList();
    out.us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    out.ndc = ndc;
    out.final_ef = ef;
    out.topk = std::move(ids);
    out.overlap = overlap_now(out.topk);
    out.matched = matched(out.topk);
    return out;
}

ContResult TimeContinue(HNSW_NGFix<float>* index, float* query, const Snapshot& snap,
                        const std::vector<id_t>& target, size_t ef_start, size_t ef_step, size_t ef_max,
                        bool stop_on_match) {
    auto t0 = std::chrono::steady_clock::now();
    Resume state = Prepare(index, snap, ef_start);
    auto t1 = std::chrono::steady_clock::now();
    ContResult out = Continue(index, query, state, target, ef_start, ef_step, ef_max, stop_on_match);
    out.restore_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return out;
}

struct PaperTarget {
    std::string name;
    std::string source;
    size_t k = 0;
    size_t ef = 0;
    bool exact = false;
};

std::vector<id_t> ExactTop(HNSW_NGFix<float>* index, float* query, size_t k) {
    std::priority_queue<std::pair<float, id_t>> heap;
    size_t n = index->n.load();
    for (size_t i = 0; i < n; ++i) {
        id_t id = static_cast<id_t>(i);
        if (index->is_deleted(id)) continue;
        float dist = index->getQueryDist(id, query);
        if (heap.size() < k) heap.push({dist, id});
        else if (dist < heap.top().first) {
            heap.pop();
            heap.push({dist, id});
        }
    }
    std::vector<std::pair<float, id_t>> ranked;
    while (!heap.empty()) {
        ranked.push_back(heap.top());
        heap.pop();
    }
    std::sort(ranked.begin(), ranked.end());
    return IdsOf(ranked);
}

std::vector<id_t> Prefix(const std::vector<id_t>& ids, size_t k) {
    if (ids.size() <= k) return ids;
    return {ids.begin(), ids.begin() + static_cast<long>(k)};
}

void RunPapers(HNSW_NGFix<float>* index, float* queries, size_t nq, size_t dim,
               const std::string& out_dir, size_t ef_normal, size_t ef_step, size_t ef_max, int rounds) {
    const std::vector<PaperTarget> targets = {
        {"ngfix_aknn", "NGFix Sec 5.1 greedy AKNN, L=1500, Nq=100", 100, 1500, false},
        {"robustvamana_L500", "RobustVamana as set in RoarGraph, L=500, R=64", 64, 500, false},
        {"ood_diskann_L128", "OOD-DiskANN RobustVamana, L=128, R=64", 64, 128, false},
        {"exact_top100", "NGFix brute-force Nq=100 and RoarGraph l_b=100", 100, 0, true},
        {"exact_top500", "NGFix brute-force MaxS=500", 500, 0, true},
    };

    std::cout << "capturing ef=" << ef_normal << " snapshots\n";
    std::vector<Snapshot> snaps(nq);
    for (size_t i = 0; i < nq; ++i) {
        snaps[i] = Capture(index, queries + i * dim, ef_normal, ef_normal);
        if ((i + 1) % 100 == 0) std::cout << "snapshots " << (i + 1) << "/" << nq << "\n";
    }

    for (size_t i = 0; i < std::min<size_t>(8, nq); ++i) {
        size_t ndc = 0;
        index->searchKnn(queries + i * dim, ef_normal, ef_normal, ndc);
    }

    struct Agg {
        std::vector<double> native_us;
        std::vector<double> resume_us;
        std::vector<double> native_ndc;
        std::vector<double> resume_ndc;
        std::vector<double> overlap;
        std::vector<double> seed_overlap;
        std::vector<double> final_ef;
        size_t matched = 0;
    };
    std::vector<Agg> aggs(targets.size());
    for (size_t t = 0; t < targets.size(); ++t) {
        aggs[t].native_us.assign(nq, 0);
        aggs[t].resume_us.assign(nq, 0);
        aggs[t].native_ndc.assign(nq, 0);
        aggs[t].resume_ndc.assign(nq, 0);
        aggs[t].overlap.assign(nq, 0);
        aggs[t].seed_overlap.assign(nq, 0);
        aggs[t].final_ef.assign(nq, 0);
    }

    std::vector<std::vector<id_t>> exact500(nq);
    std::vector<double> exact_us(nq, 0);
    std::cout << "exact scan top-500\n";
    for (size_t i = 0; i < nq; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        exact500[i] = ExactTop(index, queries + i * dim, 500);
        auto t1 = std::chrono::steady_clock::now();
        exact_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if ((i + 1) % 20 == 0) {
            std::cout << "exact " << (i + 1) << "/" << nq
                      << " last_ms=" << (exact_us[i] / 1000.0) << "\n";
        }
    }

    auto seed_ids = [&](size_t i, size_t k) {
        std::vector<id_t> ids;
        for (size_t j = 0; j < snaps[i].beam.size() && j < k; ++j) ids.push_back(snaps[i].beam[j].id);
        return ids;
    };

    for (int r = 0; r < rounds; ++r) {
        for (size_t t = 0; t < targets.size(); ++t) {
            const auto& spec = targets[t];
            if (spec.exact && r > 0) continue;
            std::vector<double> native(nq, 0), resum(nq, 0), nndc(nq, 0), rndc(nq, 0);
            size_t matched = 0;
            for (size_t i = 0; i < nq; ++i) {
                std::vector<id_t> target;
                size_t ndc = 0;
                if (spec.exact) {
                    target = spec.k == 500 ? exact500[i] : Prefix(exact500[i], spec.k);
                    native[i] = exact_us[i];
                    nndc[i] = static_cast<double>(index->n.load());
                } else {
                    auto t0 = std::chrono::steady_clock::now();
                    auto ranked = index->searchKnn(queries + i * dim, spec.k, spec.ef, ndc);
                    auto t1 = std::chrono::steady_clock::now();
                    native[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    nndc[i] = static_cast<double>(ndc);
                    target = IdsOf(ranked);
                }
                auto seed = seed_ids(i, spec.k);
                aggs[t].seed_overlap[i] = static_cast<double>(Overlap(seed, target));
                if (SameSet(seed, target)) {
                    resum[i] = 0;
                    rndc[i] = 0;
                    aggs[t].overlap[i] = static_cast<double>(spec.k);
                    aggs[t].final_ef[i] = static_cast<double>(ef_normal);
                    matched += 1;
                    continue;
                }
                size_t cap = spec.exact ? ef_max : spec.ef;
                auto got = TimeContinue(index, queries + i * dim, snaps[i], target, ef_normal, ef_step, cap, true);
                resum[i] = got.us;
                rndc[i] = static_cast<double>(got.ndc);
                aggs[t].overlap[i] = static_cast<double>(got.overlap);
                aggs[t].final_ef[i] = static_cast<double>(got.final_ef);
                matched += got.matched ? 1 : 0;
            }
            for (size_t i = 0; i < nq; ++i) {
                aggs[t].native_us[i] += native[i];
                aggs[t].resume_us[i] += resum[i];
                aggs[t].native_ndc[i] += nndc[i];
                aggs[t].resume_ndc[i] += rndc[i];
            }
            aggs[t].matched = matched;
            std::cout << "round " << r << " " << spec.name
                      << " native_us=" << Mean(native)
                      << " resume_us=" << Mean(resum)
                      << " matched=" << matched << "/" << nq << "\n";
        }
    }

    int graph_rounds = rounds;
    for (size_t t = 0; t < targets.size(); ++t) {
        int used = targets[t].exact ? 1 : graph_rounds;
        for (size_t i = 0; i < nq; ++i) {
            aggs[t].native_us[i] /= used;
            aggs[t].resume_us[i] /= used;
            aggs[t].native_ndc[i] /= used;
            aggs[t].resume_ndc[i] /= used;
        }
    }

    std::filesystem::create_directories(out_dir);
    std::ofstream summary(out_dir + "/summary.csv");
    summary << "method,source,k,list_size,exact,native_us_mean,native_us_p50,native_us_p90,"
               "resume_us_mean,resume_us_p50,resume_us_p90,ratio_resume_over_native,"
               "native_ndc_mean,resume_ndc_mean,ndc_ratio,matched,seed_overlap_mean,"
               "final_overlap_mean,final_ef_mean,final_ef_p90\n";
    std::cout << "\n";
    for (size_t t = 0; t < targets.size(); ++t) {
        const auto& spec = targets[t];
        const auto& a = aggs[t];
        double native_mean = Mean(a.native_us);
        double resume_mean = Mean(a.resume_us);
        double ratio = native_mean > 0 ? resume_mean / native_mean : 0;
        summary << spec.name << ",\"" << spec.source << "\"," << spec.k << ","
                << (spec.exact ? 0 : spec.ef) << "," << (spec.exact ? 1 : 0) << ","
                << native_mean << "," << Percentile(a.native_us, 50) << "," << Percentile(a.native_us, 90) << ","
                << resume_mean << "," << Percentile(a.resume_us, 50) << "," << Percentile(a.resume_us, 90) << ","
                << ratio << ","
                << Mean(a.native_ndc) << "," << Mean(a.resume_ndc) << ","
                << (Mean(a.native_ndc) > 0 ? Mean(a.resume_ndc) / Mean(a.native_ndc) : 0) << ","
                << a.matched << "," << Mean(a.seed_overlap) << "," << Mean(a.overlap) << ","
                << Mean(a.final_ef) << "," << Percentile(a.final_ef, 90) << "\n";
        std::cout << spec.name << " native_ms=" << (native_mean / 1000.0)
                  << " resume_ms=" << (resume_mean / 1000.0)
                  << " ratio=" << ratio
                  << " matched=" << a.matched << "/" << nq
                  << " seed_overlap=" << Mean(a.seed_overlap)
                  << " final_ef=" << Mean(a.final_ef) << "\n";
    }
    summary.close();

    std::ofstream per(out_dir + "/per_query.csv");
    per << "query_id";
    for (const auto& spec : targets) {
        per << "," << spec.name << "_native_us," << spec.name << "_resume_us,"
            << spec.name << "_overlap," << spec.name << "_final_ef";
    }
    per << "\n";
    for (size_t i = 0; i < nq; ++i) {
        per << i;
        for (size_t t = 0; t < targets.size(); ++t) {
            per << "," << aggs[t].native_us[i] << "," << aggs[t].resume_us[i]
                << "," << aggs[t].overlap[i] << "," << aggs[t].final_ef[i];
        }
        per << "\n";
    }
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
        else if (arg == "--rounds") args["rounds"] = need();
        else if (arg == "--warmup") args["warmup"] = need();
        else if (arg == "--max_queries") args["max_queries"] = need();
        else if (arg == "--suite") args["suite"] = need();
        else throw std::runtime_error("unknown argument " + arg);
    }
    for (const char* key : {"index_path", "query_path", "out_dir"}) {
        if (!args.count(key)) {
            std::cerr << "Usage: bench_knn_bitmap --index_path P --query_path P --out_dir P "
                         "[--metric ip_float] [--k 100] [--ef_aknn 1500] [--ef_normal 100] "
                         "[--ef_step 10] [--ef_max 8000] [--rounds 3] [--warmup 32] [--max_queries N]\n";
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
    int rounds = args.count("rounds") ? std::stoi(args["rounds"]) : 3;
    size_t warmup = args.count("warmup") ? std::stoul(args["warmup"]) : 32;
    size_t max_queries = args.count("max_queries") ? std::stoul(args["max_queries"]) : 0;
    if (k == 0 || k > 128) throw std::runtime_error("k must be in 1..128 so the expanded mask fits in 128 bits");
    if (ef_normal < k || ef_aknn < k) throw std::runtime_error("ef must be >= k");
    if (rounds < 1) throw std::runtime_error("rounds must be >= 1");

    size_t nq = 0, dim = 0;
    float* queries = LoadData<float>(args["query_path"], nq, dim);
    if (max_queries > 0 && max_queries < nq) nq = max_queries;
    std::cout << "index=" << args["index_path"] << "\n"
              << "queries=" << nq << " dim=" << dim << " k=" << k
              << " ef_aknn=" << ef_aknn << " ef_normal=" << ef_normal
              << " ef_step=" << ef_step << " ef_max=" << ef_max
              << " rounds=" << rounds << "\n";

    auto* index = new HNSW_NGFix<float>(metric, args["index_path"]);
    std::cout << "loaded index n=" << index->n.load() << " dim=" << index->dim << "\n";
    if (index->dim != dim) throw std::runtime_error("query dimension does not match index");
    if (args.count("suite") && args["suite"] == "papers") {
        RunPapers(index, queries, nq, dim, args["out_dir"], ef_normal, ef_step, ef_max, rounds);
        delete[] queries;
        delete index;
        return 0;
    }

    auto search_a = [&](size_t i, size_t& ndc) {
        ndc = 0;
        return index->searchKnn(queries + i * dim, k, ef_aknn, ndc);
    };

    size_t check_n = std::min<size_t>(8, nq);
    for (size_t i = 0; i < check_n; ++i) {
        size_t ndc = 0;
        auto fresh_normal = IdsOf(index->searchKnn(queries + i * dim, k, ef_normal, ndc));
        auto snap = Capture(index, queries + i * dim, k, ef_normal);
        if (!SameSet(snap.topk, fresh_normal)) {
            throw std::runtime_error("captured top-100 does not match searchKnn at ef_normal");
        }
        auto target = IdsOf(search_a(i, ndc));
        auto full = TimeContinue(index, queries + i * dim, snap, target, ef_normal, ef_step, ef_max, true);
        if (!full.matched) {
            std::cerr << "resume mismatch query=" << i
                      << " overlap=" << full.overlap << "/" << k
                      << " final_ef=" << full.final_ef
                      << " visited=" << snap.visited_nodes
                      << " expanded_in_topk=" << snap.expanded_in_topk << "\n";
            throw std::runtime_error("resume did not reach method A top-100");
        }
    }
    std::cout << "resume_check=" << check_n << "\n";

    size_t warm_n = std::min(warmup, nq);
    for (size_t i = 0; i < warm_n; ++i) {
        size_t ndc = 0;
        auto target = IdsOf(search_a(i, ndc));
        auto snap = Capture(index, queries + i * dim, k, ef_normal);
        if (!SameSet(snap.topk, target)) {
            TimeContinue(index, queries + i * dim, snap, target, ef_normal, ef_step, ef_max, true);
        }
    }
    std::cout << "warmup=" << warm_n << "\n";

    std::vector<std::vector<id_t>> targets(nq);
    std::vector<Snapshot> snaps(nq);
    std::vector<double> a_us(nq, 0), b_us(nq, 0), a_ndc(nq, 0), b_ndc(nq, 0);
    std::vector<double> seed_ov(nq, 0), final_ef(nq, 0), visited_n(nq, 0), expanded_n(nq, 0), restore_us(nq, 0);
    std::vector<int> matched(nq, 0), already(nq, 0);
    std::vector<int32_t> a_ids(nq * k, -1), seed_ids(nq * k, -1), b_ids(nq * k, -1);
    std::vector<uint64_t> masks(nq * 2, 0);

    for (size_t i = 0; i < nq; ++i) {
        snaps[i] = Capture(index, queries + i * dim, k, ef_normal);
        if (snaps[i].topk.size() != k) throw std::runtime_error("normal search returned fewer than k neighbors");
        for (size_t j = 0; j < k; ++j) seed_ids[i * k + j] = static_cast<int32_t>(snaps[i].topk[j]);
        masks[i * 2] = snaps[i].mask_lo;
        masks[i * 2 + 1] = snaps[i].mask_hi;
        visited_n[i] = static_cast<double>(snaps[i].visited_nodes);
        expanded_n[i] = static_cast<double>(snaps[i].expanded_in_topk);
        if ((i + 1) % 100 == 0) std::cout << "snapshots " << (i + 1) << "/" << nq << "\n";
    }
    std::cout << "method B snapshots recorded (untimed)\n";

    auto time_a = [&]() {
        std::vector<double> us(nq), ndc(nq);
        for (size_t i = 0; i < nq; ++i) {
            size_t count = 0;
            auto t0 = std::chrono::steady_clock::now();
            auto ranked = search_a(i, count);
            auto t1 = std::chrono::steady_clock::now();
            us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
            ndc[i] = static_cast<double>(count);
            if (targets[i].empty()) {
                targets[i] = IdsOf(ranked);
                if (targets[i].size() != k) throw std::runtime_error("method A returned fewer than k neighbors");
                for (size_t j = 0; j < k; ++j) a_ids[i * k + j] = static_cast<int32_t>(targets[i][j]);
            }
        }
        return std::make_pair(us, ndc);
    };
    auto time_b = [&]() {
        std::vector<double> us(nq), ndc(nq), restore(nq);
        for (size_t i = 0; i < nq; ++i) {
            seed_ov[i] = static_cast<double>(Overlap(snaps[i].topk, targets[i]));
            if (SameSet(snaps[i].topk, targets[i])) {
                us[i] = 0;
                ndc[i] = 0;
                restore[i] = 0;
                matched[i] = 1;
                already[i] = 1;
                final_ef[i] = static_cast<double>(ef_normal);
                for (size_t j = 0; j < k; ++j) b_ids[i * k + j] = static_cast<int32_t>(snaps[i].topk[j]);
                continue;
            }
            auto got = TimeContinue(index, queries + i * dim, snaps[i], targets[i], ef_normal, ef_step, ef_max, true);
            us[i] = got.us;
            ndc[i] = static_cast<double>(got.ndc);
            restore[i] = got.restore_us;
            matched[i] = got.matched ? 1 : 0;
            already[i] = 0;
            final_ef[i] = static_cast<double>(got.final_ef);
            for (size_t j = 0; j < k; ++j) b_ids[i * k + j] = -1;
            for (size_t j = 0; j < got.topk.size() && j < k; ++j) b_ids[i * k + j] = static_cast<int32_t>(got.topk[j]);
        }
        return std::make_tuple(us, ndc, restore);
    };

    std::vector<double> round_ratio;
    for (int r = 0; r < rounds; ++r) {
        std::vector<double> aus, andc, bus, bndc, restore;
        if (r % 2 == 0) {
            auto a = time_a();
            aus = a.first;
            andc = a.second;
            auto b = time_b();
            bus = std::get<0>(b);
            bndc = std::get<1>(b);
            restore = std::get<2>(b);
        } else {
            auto b = time_b();
            bus = std::get<0>(b);
            bndc = std::get<1>(b);
            restore = std::get<2>(b);
            auto a = time_a();
            aus = a.first;
            andc = a.second;
        }
        for (size_t i = 0; i < nq; ++i) {
            a_us[i] += aus[i];
            b_us[i] += bus[i];
            a_ndc[i] += andc[i];
            b_ndc[i] += bndc[i];
            restore_us[i] += restore[i];
        }
        double ratio = Mean(bus) / Mean(aus);
        round_ratio.push_back(ratio);
        std::cout << "round " << r << " order=" << (r % 2 == 0 ? "A_first" : "B_first")
                  << " A_us=" << Mean(aus) << " B_us=" << Mean(bus)
                  << " ratio=" << ratio << " matched=" << std::accumulate(matched.begin(), matched.end(), 0) << "\n";
    }
    for (size_t i = 0; i < nq; ++i) {
        a_us[i] /= rounds;
        b_us[i] /= rounds;
        a_ndc[i] /= rounds;
        b_ndc[i] /= rounds;
        restore_us[i] /= rounds;
    }

    std::string out_dir = args["out_dir"];
    std::filesystem::create_directories(out_dir);
    WriteIbin(out_dir + "/method_a_top100.ibin", a_ids, static_cast<uint32_t>(nq), static_cast<uint32_t>(k));
    WriteIbin(out_dir + "/method_b_seed_top100.ibin", seed_ids, static_cast<uint32_t>(nq), static_cast<uint32_t>(k));
    WriteIbin(out_dir + "/method_b_final_top100.ibin", b_ids, static_cast<uint32_t>(nq), static_cast<uint32_t>(k));
    {
        std::ofstream mask(out_dir + "/method_b_topk_expanded_mask.u128", std::ios::binary);
        uint32_t n32 = static_cast<uint32_t>(nq);
        uint32_t bits = 128;
        mask.write(reinterpret_cast<const char*>(&n32), 4);
        mask.write(reinterpret_cast<const char*>(&bits), 4);
        mask.write(reinterpret_cast<const char*>(masks.data()), static_cast<std::streamsize>(masks.size() * sizeof(uint64_t)));
    }
    {
        const size_t words = snaps.empty() ? 0 : snaps[0].visited.words.size();
        std::ofstream bits(out_dir + "/method_b_visited_bitmap.bin", std::ios::binary);
        uint32_t n32 = static_cast<uint32_t>(nq);
        uint32_t word_bits = 128;
        uint64_t nbits = snaps.empty() ? 0 : snaps[0].visited.nbits;
        uint64_t words64 = words;
        bits.write(reinterpret_cast<const char*>(&n32), 4);
        bits.write(reinterpret_cast<const char*>(&word_bits), 4);
        bits.write(reinterpret_cast<const char*>(&nbits), 8);
        bits.write(reinterpret_cast<const char*>(&words64), 8);
        for (size_t i = 0; i < nq; ++i) {
            bits.write(reinterpret_cast<const char*>(snaps[i].visited.words.data()),
                       static_cast<std::streamsize>(words * sizeof(Word128)));
        }
    }

    std::ofstream per(out_dir + "/per_query.csv");
    per << "query_id,a_latency_us,a_ndc,seed_overlap,b_latency_us,b_ndc,b_final_ef,b_matched,b_already,"
           "visited_nodes,topk_expanded,restore_us\n";
    size_t n_matched = 0, n_already = 0, b_faster = 0;
    for (size_t i = 0; i < nq; ++i) {
        per << i << ',' << a_us[i] << ',' << a_ndc[i] << ',' << seed_ov[i] << ','
            << b_us[i] << ',' << b_ndc[i] << ',' << final_ef[i] << ','
            << matched[i] << ',' << already[i] << ','
            << visited_n[i] << ',' << expanded_n[i] << ',' << restore_us[i] << '\n';
        n_matched += matched[i];
        n_already += already[i];
        if (b_us[i] < a_us[i]) b_faster += 1;
    }

    auto emit = [&](std::ostream& os) {
        os << "queries," << nq << "\n";
        os << "k," << k << "\n";
        os << "ef_aknn," << ef_aknn << "\n";
        os << "ef_normal," << ef_normal << "\n";
        os << "ef_step," << ef_step << "\n";
        os << "ef_max," << ef_max << "\n";
        os << "rounds," << rounds << "\n";
        os << "bitmap_word_bits,128\n";
        os << "topk_expanded_mask_bits,128\n";
        os << "matched," << n_matched << "\n";
        os << "already_matched_by_normal_search," << n_already << "\n";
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
        os << "visited_nodes_mean," << Mean(visited_n) << "\n";
        os << "topk_expanded_mean," << Mean(expanded_n) << "\n";
        os << "restore_us_mean," << Mean(restore_us) << "\n";
        os << "b_final_ef_mean," << Mean(final_ef) << "\n";
        os << "b_final_ef_p50," << Percentile(final_ef, 50) << "\n";
        os << "b_final_ef_p90," << Percentile(final_ef, 90) << "\n";
        double a_mean = Mean(a_us);
        double b_mean = Mean(b_us);
        os << "mean_latency_ratio_b_over_a," << (a_mean > 0 ? b_mean / a_mean : 0) << "\n";
        os << "mean_ndc_ratio_b_over_a," << (Mean(a_ndc) > 0 ? Mean(b_ndc) / Mean(a_ndc) : 0) << "\n";
        os << "round_ratio_mean," << Mean(round_ratio) << "\n";
    };
    std::ofstream summary(out_dir + "/summary.csv");
    emit(summary);
    emit(std::cout);

    delete[] queries;
    delete index;
    return 0;
}
