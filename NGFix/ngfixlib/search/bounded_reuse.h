#pragma once
// Ground-truth-free, bounded single-layer beam search. Graph must provide
// entry_point, n, max_elements, is_deleted, getQueryDist, getNeighbors,
// and getNodeLock. No target-neighbor set is accepted by this API.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace search_reuse {
using Id = uint32_t;
using Neighbor = std::pair<float, Id>;
struct Seen {
    Id id;
    float distance;
    bool expanded = false;
};
struct Snapshot {
    std::vector<Seen> seen;
    std::vector<Neighbor> top;
    size_t bytes() const { return seen.size()*sizeof(Seen) + top.size()*sizeof(Neighbor); }
};
struct Result {
    std::vector<Neighbor> top;
    Snapshot snapshot;
    size_t ndc = 0;
    size_t expansions = 0;
    bool budget_exhausted = false;
};
struct Options {
    size_t k = 100;
    size_t ef = 1500;
    size_t max_ndc = 100000;
    bool capture = false;
};

// Full snapshots may only be resumed against an unchanged graph and query.
// For delayed online repair, use seed IDs and recompute distances instead.
template<class Graph, class T>
Result run(Graph& graph, T* query, Options options,
           const std::vector<Neighbor>& seeds = {}, const Snapshot* snapshot = nullptr,
           bool unchanged_graph = false, bool recompute_seed_distances = false) {
    if (!options.k || options.ef < options.k || !options.max_ndc)
        throw std::invalid_argument("invalid bounded-search budget");
    if (snapshot && !unchanged_graph)
        throw std::invalid_argument("full continuation requires an unchanged graph");
    Result out;
    std::vector<Seen> seen;
    std::unordered_map<Id, size_t> positions;
    const size_t reserve = std::min<size_t>(std::max<size_t>(options.ef * 8, 1024), 65536);
    seen.reserve(reserve);
    positions.reserve(reserve);
    std::priority_queue<Neighbor> best;
    std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>> frontier;
    const size_t n = graph.n.load();
    auto valid = [&](Id id) { return id < n && id < graph.max_elements; };
    auto live = [&](Id id) { return valid(id) && !graph.is_deleted(id); };
    auto keep = [&](Neighbor p) {
        if (best.size() < options.ef || p < best.top()) {
            best.push(p);
            if (best.size() > options.ef) best.pop();
            return true;
        }
        return false;
    };
    auto insert_seen = [&](Id id, float distance, bool expanded) {
        if (!valid(id) || positions.count(id)) return;
        positions.emplace(id, seen.size());
        seen.push_back({id, distance, expanded});
        const bool eligible = live(id) ? keep({distance,id}) : true;
        if (!expanded && eligible) frontier.push({distance,id});
    };
    if (snapshot) {
        seen = snapshot->seen;
        positions.reserve(seen.size()+reserve);
        for (size_t i=0;i<seen.size();++i) {
            positions.emplace(seen[i].id,i);
            if (live(seen[i].id)) keep({seen[i].distance,seen[i].id});
        }
        // Reconsider previously pruned candidates when widening the beam.
        for (const auto& item:seen)
            if (valid(item.id) && !item.expanded &&
                (best.size()<options.ef || Neighbor{item.distance,item.id}<=best.top()))
                frontier.push({item.distance,item.id});
    } else {
        for (auto [distance,id]:seeds) {
            if (!live(id) || positions.count(id)) continue;
            if (recompute_seed_distances) {
                if (out.ndc == options.max_ndc) { out.budget_exhausted=true; break; }
                distance=graph.getQueryDist(id,query); ++out.ndc;
            }
            insert_seen(id,distance,false);
        }
        if (frontier.empty()) {
            Id entry=static_cast<Id>(graph.entry_point);
            if (!valid(entry)) throw std::runtime_error("invalid graph entry point");
            if (out.ndc < options.max_ndc) {
                insert_seen(entry,graph.getQueryDist(entry,query),false); ++out.ndc;
            }
        }
    }
    while (!frontier.empty() && !out.budget_exhausted) {
        Neighbor cur=frontier.top();
        if (best.size()>=options.ef && cur>best.top()) break;
        frontier.pop();
        const size_t pos=positions.at(cur.second);
        if (seen[pos].expanded) continue;
        // Copy neither pointers nor adjacency across lock release.
        std::shared_lock<std::shared_mutex> lock(graph.getNodeLock(cur.second));
        auto [neighbors,size,start]=graph.getNeighbors(cur.second);
        for (int i=start;i<start+size;++i) {
            Id id=neighbors[i];
            if (!valid(id) || positions.count(id)) continue;
            if (out.ndc==options.max_ndc) { out.budget_exhausted=true; break; }
            const float distance=graph.getQueryDist(id,query); ++out.ndc;
            insert_seen(id,distance,false);
        }
        if (!out.budget_exhausted) seen[pos].expanded=true;
        ++out.expansions;
    }
    while (!best.empty()) {
        auto p=best.top();best.pop();
        if (live(p.second)) out.top.push_back(p);
    }
    std::sort(out.top.begin(),out.top.end());
    if (out.top.size()>options.k) out.top.resize(options.k);
    if (options.capture) {
        seen.shrink_to_fit();
        out.snapshot.seen=std::move(seen);
        out.snapshot.top=out.top;
    }
    return out;
}
} // namespace search_reuse
