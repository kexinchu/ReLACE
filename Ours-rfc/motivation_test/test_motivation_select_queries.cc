#include "../../NGFix/ngfixlib/graph/hnsw_ngfix.h"
#include "../../NGFix/test/tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <chrono>
#include <omp.h>

using namespace ngfixlib;

// Calculate recall for a single query
float CalculateRecall(const std::vector<std::pair<float, id_t>>& results, int* gt, size_t k) {
    std::unordered_set<id_t> gt_set;
    for(size_t i = 0; i < k; ++i) {
        gt_set.insert(gt[i]);
    }
    
    size_t acc = 0;
    for(const auto& p : results) {
        if(gt_set.find(p.second) != gt_set.end()) {
            acc++;
            gt_set.erase(p.second);
        }
    }
    
    return (float)acc / k;
}

struct QueryRecall {
    size_t query_idx;
    float recall;
};

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> paths;
    for(int i = 0; i < argc; ++i) {
        std::string arg = argv[i];
        if(arg == "--base_index_path" && i + 1 < argc)
            paths["base_index_path"] = argv[++i];
        if(arg == "--train_query_path" && i + 1 < argc)
            paths["train_query_path"] = argv[++i];
        if(arg == "--train_gt_path" && i + 1 < argc)
            paths["train_gt_path"] = argv[++i];
        if(arg == "--metric" && i + 1 < argc)
            paths["metric"] = argv[++i];
        if(arg == "--output_dir" && i + 1 < argc)
            paths["output_dir"] = argv[++i];
        if(arg == "--K" && i + 1 < argc)
            paths["K"] = argv[++i];
        if(arg == "--ef_search" && i + 1 < argc)
            paths["ef_search"] = argv[++i];
        if(arg == "--num_select" && i + 1 < argc)
            paths["num_select"] = argv[++i];
        if(arg == "--num_threads" && i + 1 < argc)
            paths["num_threads"] = argv[++i];
    }
    
    // Default values
    std::string base_index_path = paths["base_index_path"];
    std::string train_query_path = paths["train_query_path"];
    std::string train_gt_path = paths["train_gt_path"];
    std::string metric_str = paths.count("metric") ? paths["metric"] : "ip_float";
    std::string output_dir = paths.count("output_dir") ? paths["output_dir"] : "./motivation_test";
    size_t k = paths.count("K") ? std::stoi(paths["K"]) : 100;
    size_t ef_search = paths.count("ef_search") ? std::stoul(paths["ef_search"]) : 1000;
    size_t num_select = paths.count("num_select") ? std::stoul(paths["num_select"]) : 1000000;
    int num_threads = paths.count("num_threads") ? std::stoi(paths["num_threads"]) : 64;
    
    std::cout << "=== Motivation Test: Select Easy/Hard Queries ===" << std::endl;
    std::cout << "Base index path: " << base_index_path << std::endl;
    std::cout << "Train query path: " << train_query_path << std::endl;
    std::cout << "Train GT path: " << train_gt_path << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "ef_search: " << ef_search << std::endl;
    std::cout << "Number to select: " << num_select << std::endl;
    std::cout << "Number of threads: " << num_threads << std::endl;
    std::cout << "Output directory: " << output_dir << std::endl;
    std::cout << std::endl;
    
    // Set OpenMP threads
    omp_set_num_threads(num_threads);
    std::cout << "OpenMP will use " << omp_get_max_threads() << " threads" << std::endl;
    std::cout << std::endl;
    
    // Determine metric
    Metric metric;
    if(metric_str == "ip_float") {
        metric = IP_float;
    } else if(metric_str == "l2_float") {
        metric = L2_float;
    } else {
        std::cerr << "ERROR: Unsupported metric type." << std::endl;
        return 1;
    }
    
    // Load base index
    std::cout << "=== Loading Base Index ===" << std::endl;
    HNSW_NGFix<float>* base_index = nullptr;
    try {
        base_index = new HNSW_NGFix<float>(metric, base_index_path);
        base_index->printGraphInfo();
    } catch(const std::exception& e) {
        std::cerr << "ERROR loading index: " << e.what() << std::endl;
        return 1;
    }
    
    // Load training queries
    std::cout << "=== Loading Training Queries ===" << std::endl;
    size_t train_query_number = 0;
    size_t train_query_vecdim = 0;
    float* train_query_data = LoadData<float>(train_query_path, train_query_number, train_query_vecdim);
    std::cout << "Loaded " << train_query_number << " training queries, dimension: " << train_query_vecdim << std::endl;
    
    // Load training ground truth
    std::cout << "=== Loading Training Ground Truth ===" << std::endl;
    size_t train_gt_number = 0;
    size_t train_gt_dim = 0;
    int* train_gt_data = LoadData<int>(train_gt_path, train_gt_number, train_gt_dim);
    std::cout << "Loaded " << train_gt_number << " GT entries, dimension: " << train_gt_dim << std::endl;
    
    if(train_gt_dim < k) {
        std::cerr << "WARNING: GT dimension (" << train_gt_dim 
                  << ") is less than K (" << k << "). Using available GT." << std::endl;
        k = train_gt_dim;
    }
    
    if(train_query_number != train_gt_number) {
        std::cerr << "WARNING: Query number (" << train_query_number 
                  << ") != GT number (" << train_gt_number << "). Using minimum." << std::endl;
        train_query_number = std::min(train_query_number, train_gt_number);
    }
    
    if(num_select * 2 > train_query_number) {
        std::cerr << "ERROR: Requested " << (num_select * 2) << " queries but only have " 
                  << train_query_number << " available." << std::endl;
        delete[] train_query_data;
        delete[] train_gt_data;
        delete base_index;
        return 1;
    }
    
    std::cout << std::endl;
    
    // Compute recall for all queries (parallel)
    std::cout << "=== Computing Recall for All Queries (Parallel) ===" << std::endl;
    std::vector<QueryRecall> query_recalls(train_query_number);
    
    auto compute_start = std::chrono::high_resolution_clock::now();
    
    // Parallel processing with OpenMP
    // Using dynamic schedule with chunk size 256 for better load balancing
    #pragma omp parallel for schedule(dynamic, 256) num_threads(num_threads)
    for(size_t i = 0; i < train_query_number; ++i) {
        // Progress reporting (thread-safe)
        if((i + 1) % 100000 == 0) {
            #pragma omp critical
            {
                std::cout << "  Processed " << (i + 1) << " / " << train_query_number << " queries" << std::endl;
            }
        }
        
        float* query = train_query_data + i * train_query_vecdim;
        int* gt = train_gt_data + i * train_gt_dim;
        
        size_t ndc = 0;
        auto results = base_index->searchKnn(query, k, ef_search, ndc);
        float recall = CalculateRecall(results, gt, k);
        
        query_recalls[i] = {i, recall};
    }
    
    auto compute_end = std::chrono::high_resolution_clock::now();
    auto compute_time = std::chrono::duration_cast<std::chrono::seconds>(
        compute_end - compute_start).count();
    std::cout << "Completed in " << compute_time << " seconds" << std::endl;
    std::cout << "Average speed: " << std::fixed << std::setprecision(2) 
              << (double)train_query_number / compute_time << " queries/second" << std::endl;
    std::cout << std::endl;
    
    // Sort by recall
    std::cout << "=== Sorting Queries by Recall ===" << std::endl;
    std::sort(query_recalls.begin(), query_recalls.end(), 
              [](const QueryRecall& a, const QueryRecall& b) {
                  return a.recall > b.recall;  // Descending order
              });
    
    // Select easy (highest recall) and hard (lowest recall) queries
    std::cout << "=== Selecting Easy and Hard Queries ===" << std::endl;
    std::vector<size_t> easy_indices, hard_indices;
    easy_indices.reserve(num_select);
    hard_indices.reserve(num_select);
    
    // Easy queries: top num_select
    for(size_t i = 0; i < num_select; ++i) {
        easy_indices.push_back(query_recalls[i].query_idx);
    }
    
    // Hard queries: bottom num_select
    for(size_t i = train_query_number - num_select; i < train_query_number; ++i) {
        hard_indices.push_back(query_recalls[i].query_idx);
    }
    
    std::cout << "Easy queries: recall range [" 
              << std::fixed << std::setprecision(4) 
              << query_recalls[0].recall << ", " 
              << query_recalls[num_select - 1].recall << "]" << std::endl;
    std::cout << "Hard queries: recall range [" 
              << std::fixed << std::setprecision(4)
              << query_recalls[train_query_number - num_select].recall << ", " 
              << query_recalls[train_query_number - 1].recall << "]" << std::endl;
    std::cout << std::endl;
    
    // Create output directory
    std::string cmd = "mkdir -p " + output_dir;
    system(cmd.c_str());
    
    // Save easy queries
    std::cout << "=== Saving Easy Queries ===" << std::endl;
    std::string easy_query_path = output_dir + "/easy_query.1M.fbin";
    std::string easy_gt_path = output_dir + "/easy_query.1M.gt.bin";
    
    std::ofstream easy_query_out(easy_query_path, std::ios::binary);
    std::ofstream easy_gt_out(easy_gt_path, std::ios::binary);
    
    uint32_t easy_n = num_select;
    uint32_t easy_query_dim = train_query_vecdim;
    uint32_t easy_gt_dim = train_gt_dim;
    
    easy_query_out.write((char*)&easy_n, sizeof(uint32_t));
    easy_query_out.write((char*)&easy_query_dim, sizeof(uint32_t));
    easy_gt_out.write((char*)&easy_n, sizeof(uint32_t));
    easy_gt_out.write((char*)&easy_gt_dim, sizeof(uint32_t));
    
    for(size_t idx : easy_indices) {
        float* query = train_query_data + idx * train_query_vecdim;
        int* gt = train_gt_data + idx * train_gt_dim;
        
        easy_query_out.write((char*)query, train_query_vecdim * sizeof(float));
        easy_gt_out.write((char*)gt, train_gt_dim * sizeof(int));
    }
    
    easy_query_out.close();
    easy_gt_out.close();
    std::cout << "Saved " << num_select << " easy queries to " << easy_query_path << std::endl;
    std::cout << "Saved " << num_select << " easy GT to " << easy_gt_path << std::endl;
    
    // Save hard queries
    std::cout << "=== Saving Hard Queries ===" << std::endl;
    std::string hard_query_path = output_dir + "/hard_query.1M.fbin";
    std::string hard_gt_path = output_dir + "/hard_query.1M.gt.bin";
    
    std::ofstream hard_query_out(hard_query_path, std::ios::binary);
    std::ofstream hard_gt_out(hard_gt_path, std::ios::binary);
    
    uint32_t hard_n = num_select;
    uint32_t hard_query_dim = train_query_vecdim;
    uint32_t hard_gt_dim = train_gt_dim;
    
    hard_query_out.write((char*)&hard_n, sizeof(uint32_t));
    hard_query_out.write((char*)&hard_query_dim, sizeof(uint32_t));
    hard_gt_out.write((char*)&hard_n, sizeof(uint32_t));
    hard_gt_out.write((char*)&hard_gt_dim, sizeof(uint32_t));
    
    for(size_t idx : hard_indices) {
        float* query = train_query_data + idx * train_query_vecdim;
        int* gt = train_gt_data + idx * train_gt_dim;
        
        hard_query_out.write((char*)query, train_query_vecdim * sizeof(float));
        hard_gt_out.write((char*)gt, train_gt_dim * sizeof(int));
    }
    
    hard_query_out.close();
    hard_gt_out.close();
    std::cout << "Saved " << num_select << " hard queries to " << hard_query_path << std::endl;
    std::cout << "Saved " << num_select << " hard GT to " << hard_gt_path << std::endl;
    
    std::cout << std::endl;
    std::cout << "=== Selection Complete ===" << std::endl;
    std::cout << "Easy query file: " << easy_query_path << std::endl;
    std::cout << "Easy GT file: " << easy_gt_path << std::endl;
    std::cout << "Hard query file: " << hard_query_path << std::endl;
    std::cout << "Hard GT file: " << hard_gt_path << std::endl;
    
    delete[] train_query_data;
    delete[] train_gt_data;
    delete base_index;
    
    return 0;
}

