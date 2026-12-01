#include "ngfixlib/search/bounded_reuse.h"
#include <atomic>
#include <cassert>
#include <cmath>
#include <iostream>
#include <mutex>
#include <tuple>
struct Graph {
 std::atomic<size_t> n{8};size_t max_elements=8,entry_point=0;
 std::vector<std::vector<uint32_t>> edges{{1,2},{0,3,4},{0,5},{1,6},{1,7},{2,7},{3,7},{4,5,6}};
 std::vector<std::shared_mutex> locks=std::vector<std::shared_mutex>(8);
 std::vector<bool> deleted=std::vector<bool>(8,false);
 bool is_deleted(uint32_t id){return deleted[id];}
 float getQueryDist(uint32_t id,float* q){return std::abs(float(id)-*q);}
 std::shared_mutex& getNodeLock(uint32_t id){return locks[id];}
 auto getNeighbors(uint32_t id){return std::make_tuple(edges[id].data(),int(edges[id].size()),0);}
};
int main(){
 Graph g;float q=7;using namespace search_reuse;
 auto small=run(g,&q,Options{2,2,100,true});
 auto fresh=run(g,&q,Options{2,8,100,false});
 auto resumed=run(g,&q,Options{2,8,100,false},{},&small.snapshot,true);
 auto seeded=run(g,&q,Options{2,8,100,false},small.top,nullptr,false,true);
 assert(fresh.top==resumed.top && fresh.top==seeded.top);
 assert(fresh.top[0].second==7 && fresh.top[1].second==6);
 assert(small.ndc+resumed.ndc<=8);
 auto cap=run(g,&q,Options{2,8,3,false});assert(cap.ndc==3 && cap.budget_exhausted);
 bool rejected=false;try{run(g,&q,Options{2,8,100,false},{},&small.snapshot);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 g.deleted[7]=true;
 auto filtered=run(g,&q,Options{2,8,100,false},{{0,7},{0,99}},nullptr,false,true);
 assert(filtered.top.size()==2 && filtered.top[0].second==6);
 // Seed distances must be recomputed after vector/query changes.
 q=0;auto new_query=run(g,&q,Options{2,8,100,false},small.top,nullptr,false,true);
 assert(new_query.top[0].second==0);
 std::cout<<"bounded search, continuation, seed validation, budget and stale-state tests passed\n";
}
