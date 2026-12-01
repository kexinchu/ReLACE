#include "ngfixlib/graph/hnsw_ngfix.h"
#include "ngfixlib/search/bounded_reuse.h"
#include "tools/data_loader.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <string>

using Clock=std::chrono::steady_clock;
double micros(Clock::time_point t){return std::chrono::duration<double,std::micro>(Clock::now()-t).count();}

int main(int argc,char** argv) {
    std::map<std::string,std::string> args;
    const std::vector<std::string> allowed={"--index","--queries","--out","--count","--rounds","--seed-ef","--repair-ef","--max-ndc","--rng-seed"};
    for(int i=1;i<argc;i+=2){
        if(i+1>=argc || std::find(allowed.begin(),allowed.end(),argv[i])==allowed.end())
            throw std::runtime_error("unknown argument; this benchmark does not accept ground truth");
        args[argv[i]]=argv[i+1];
    }
    for(auto key:{"--index","--queries","--out"}) if(!args.count(key)) throw std::runtime_error("missing argument");
    auto number=[&](std::string k,size_t d){return args.count(k)?std::stoull(args[k]):d;};
    const size_t count=number("--count",1000),rounds=number("--rounds",3),seed_ef=number("--seed-ef",100),repair_ef=number("--repair-ef",1500),max_ndc=number("--max-ndc",100000);
    size_t nq=0,dim=0;
    float* queries=LoadData<float>(args["--queries"],nq,dim);
    if(nq<count || seed_ef<100 || repair_ef<seed_ef || !rounds) throw std::runtime_error("invalid experiment dimensions");
    ngfixlib::HNSW_NGFix<float> index(ngfixlib::IP_float,args["--index"]);
    if(dim!=index.dim)throw std::runtime_error("dimension mismatch");
    std::filesystem::create_directories(args["--out"]);
    std::ofstream rows(args["--out"]+"/measurements.csv"),ids(args["--out"]+"/neighbors.csv");
    rows<<"round,query,method,latency_us,ndc,expansions,budget_exhausted,result_count,snapshot_bytes\n";
    ids<<"round,query,method,rank,id\n";
    rows<<std::setprecision(12);
    auto record=[&](size_t round,size_t q,const std::string& method,double us,const search_reuse::Result& result,size_t bytes){
        rows<<round<<','<<q<<','<<method<<','<<us<<','<<result.ndc<<','<<result.expansions<<','<<result.budget_exhausted<<','<<result.top.size()<<','<<bytes<<'\n';
        for(size_t j=0;j<result.top.size();++j)ids<<round<<','<<q<<','<<method<<','<<j<<','<<result.top[j].second<<'\n';
    };
    const search_reuse::Options initial{100,seed_ef,max_ndc,true},repair{100,repair_ef,max_ndc,false};
    // Warm-up uses no neighbor labels and is not included in reported samples.
    for(size_t i=0;i<std::min<size_t>(32,count);++i){
        auto s=search_reuse::run(index,queries+i*dim,initial);
        search_reuse::run(index,queries+i*dim,repair,s.top);
    }
    std::mt19937 rng(number("--rng-seed",42));
    std::vector<size_t> order(count);std::iota(order.begin(),order.end(),0);
    for(size_t round=0;round<rounds;++round){
        std::shuffle(order.begin(),order.end(),rng);
        for(size_t q:order){
            float* query=queries+q*dim;
            search_reuse::Result snap;
            // Randomize acquisition order so capture does not always pay the
            // cold-cache cost before its no-export and native baselines.
            std::vector<int> initial_methods={0,1,2};std::shuffle(initial_methods.begin(),initial_methods.end(),rng);
            for(int m:initial_methods){
                auto t0=Clock::now();search_reuse::Result result;std::string name;
                if(m==0){name="capture";result=search_reuse::run(index,query,initial);}
                if(m==1){name="serving";auto opts=initial;opts.capture=false;result=search_reuse::run(index,query,opts);}
                if(m==2){name="native_serving";auto native=index.searchKnn(query,100,seed_ef,result.ndc);for(auto p:native)result.top.emplace_back(p.first,p.second);std::sort(result.top.begin(),result.top.end());}
                double us=micros(t0);
                record(round,q,name,us,result,result.snapshot.bytes());
                if(m==0)snap=std::move(result);
            }
            std::vector<int> methods={0,1,2,3};std::shuffle(methods.begin(),methods.end(),rng);
            for(int m:methods){
                search_reuse::Result result;std::string name;
                auto t0=Clock::now();
                if(m==0){name="fresh";result=search_reuse::run(index,query,repair);}
                if(m==1){name="seed";result=search_reuse::run(index,query,repair,snap.top,nullptr,false,true);}
                if(m==2){name="continue";result=search_reuse::run(index,query,repair,{},&snap.snapshot,true);}
                if(m==3){name="saved";result.top=snap.top;}
                double us=micros(t0);
                record(round,q,name,us,result,m==2?snap.snapshot.bytes():snap.top.size()*sizeof(search_reuse::Neighbor));
            }
        }
        rows.flush();ids.flush();std::cout<<"round "<<round+1<<"/"<<rounds<<" completed\n"<<std::flush;
    }
    delete[] queries;
    std::cout<<"complete; all search outputs written before offline scoring\n";
}
