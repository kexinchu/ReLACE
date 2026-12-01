#pragma once
#include "ngfixlib/search/bounded_reuse.h"
#include <deque>
#include <mutex>
#include <unordered_map>

namespace ours {
// Optional online seed cache. Scores and seeds are independent: repair uses
// the latest retained observation of the same query, with fresh distances.
// FIFO eviction bounds ownership even when a candidate is never admitted.
class RepairSeedCache {
 public:
    explicit RepairSeedCache(size_t capacity=1000):capacity_(capacity){}
    template<class Neighbors> void put(size_t query_id,const Neighbors& neighbors) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!capacity_) return;
        if (!entries_.count(query_id)) {
            if (entries_.size()==capacity_) { entries_.erase(order_.front());order_.pop_front(); }
            order_.push_back(query_id);
        }
        auto& entry=entries_[query_id];entry.clear();entry.reserve(100);
        for(const auto& p:neighbors) {
            if(entry.size()==100)break;
            entry.push_back(static_cast<search_reuse::Id>(p.second));
        }
    }
    std::vector<search_reuse::Neighbor> get(size_t query_id) {
        std::lock_guard<std::mutex> guard(mutex_);
        std::vector<search_reuse::Neighbor> result;
        auto it=entries_.find(query_id);
        if(it!=entries_.end()) for(auto id:it->second)result.emplace_back(0.0f,id);
        return result;
    }
 private:
    size_t capacity_;
    std::mutex mutex_;
    std::deque<size_t> order_;
    std::unordered_map<size_t,std::vector<search_reuse::Id>> entries_;
};

// This API has no label input. No expanded flags or cached distances survive
// graph updates. A cache miss (or all-deleted seeds) restarts at the entry.
template<class Graph,class T>
search_reuse::Result acquireRepairCandidates(Graph& graph,T* query,size_t query_id,
        search_reuse::Options budget,RepairSeedCache* cache=nullptr) {
    auto seeds=cache?cache->get(query_id):std::vector<search_reuse::Neighbor>{};
    return search_reuse::run(graph,query,budget,seeds,nullptr,false,true);
}
} // namespace ours
