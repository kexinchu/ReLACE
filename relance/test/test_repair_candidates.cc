#include "ourslib/utils/repair_candidates.h"
#include <atomic>
#include <cassert>
#include <cmath>
#include <iostream>
#include <tuple>
struct Graph {
    std::atomic<size_t> n{8};size_t max_elements=8,entry_point=0;
    std::vector<std::vector<uint32_t>> edges{{1},{2},{},{},{},{},{},{}};
    std::vector<std::shared_mutex> locks=std::vector<std::shared_mutex>(8);
    std::vector<bool> deleted=std::vector<bool>(8,false);
    bool is_deleted(uint32_t id){return deleted[id];}
    float getQueryDist(uint32_t id,float* q){return std::abs(float(id)-*q);}
    std::shared_mutex& getNodeLock(uint32_t id){return locks[id];}
    auto getNeighbors(uint32_t id){return std::make_tuple(edges[id].data(),int(edges[id].size()),0);}
};
int main(){
    using namespace search_reuse;
    Graph graph;float query=7;
    ours::RepairSeedCache cache(2);
    auto serving=run(graph,&query,Options{2,2,100,false});
    cache.put(10,serving.top);
    graph.edges[2].push_back(7); // Repair must scan new adjacency of a saved seed.
    auto repair=ours::acquireRepairCandidates(graph,&query,10,Options{2,8,100,false},&cache);
    assert(repair.top[0].second==7);
    graph.deleted[7]=true;
    cache.put(10,repair.top);
    auto filtered=ours::acquireRepairCandidates(graph,&query,10,Options{2,8,100,false},&cache);
    for(auto p:filtered.top)assert(p.second!=7);
    std::vector<Neighbor> changed{{0,1}};
    cache.put(11,changed);cache.put(12,changed);
    assert(cache.get(10).empty()); // Capacity is enforced by FIFO eviction.
    auto fallback=ours::acquireRepairCandidates(graph,&query,10,Options{2,8,100,false},&cache);
    auto fresh=ours::acquireRepairCandidates(graph,&query,10,Options{2,8,100,false});
    assert(fallback.top==fresh.top);
    changed={{0,2}};cache.put(11,changed);
    assert(cache.get(11).size()==1 && cache.get(11)[0].second==2);
    ours::RepairSeedCache disabled(0);disabled.put(1,changed);assert(disabled.get(1).empty());
    std::cout<<"live seed cache, changed adjacency, deletion, eviction and fallback tests passed\n";
}
