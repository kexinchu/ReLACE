#include "../../NGFix/ngfixlib/graph/hnsw_ngfix.h"
#include "../../NGFix/test/tools/data_loader.h"
#include <iostream>
#include <chrono>
#include <omp.h>
#include <vector>
#include <algorithm>

using namespace ngfixlib;

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> paths;
    size_t k = 100;
    size_t ef_search_gt = 1000;  // Use larger efSearch to get better GT
    int num_threads = 64;
    
    for (int i = 0; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--base_index_path")
            paths["base_index_path"] = argv[i + 1];
        if (arg == "--query_data_path")
            paths["query_data_path"] = argv[i + 1];
        if (arg == "--metric")
            paths["metric"] = argv[i + 1];
        if (arg == "--result_index_path")
            paths["result_index_path"] = argv[i + 1];
        if (arg == "--K")
            k = std::stoi(argv[i + 1]);
        if (arg == "--ef_search_gt")
            ef_search_gt = std::stoi(argv[i + 1]);
        if (arg == "--num_threads")
            num_threads = std::stoi(argv[i + 1]);
    }

    std::string base_index_path = paths["base_index_path"];
    std::string query_data_path = paths["query_data_path"];
    std::string result_index_path = paths["result_index_path"];
    std::string metric_str = paths.count("metric") ? paths["metric"] : "ip_float";

    std::cout << "=== Optimizing Index with Query Data ===" << std::endl;
    std::cout << "Base index path: " << base_index_path << std::endl;
    std::cout << "Query data path: " << query_data_path << std::endl;
    std::cout << "Result index path: " << result_index_path << std::endl;
    std::cout << "Metric: " << metric_str << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "efSearch for GT: " << ef_search_gt << std::endl;
    std::cout << "Number of threads: " << num_threads << std::endl;
    std::cout << std::endl;

    // Set OpenMP threads
    omp_set_num_threads(num_threads);

    // Determine metric
    Metric metric;
    if(metric_str == "ip_float") {
        std::cout << "Using metric: IP (Inner Product)" << std::endl;
        metric = IP_float;
    } else if(metric_str == "l2_float") {
        std::cout << "Using metric: L2 (Euclidean Distance)" << std::endl;
        metric = L2_float;
    } else {
        std::cerr << "ERROR: Unsupported metric type: " << metric_str << std::endl;
        return 1;
    }

    // Load base index
    std::cout << "=== Loading Base Index ===" << std::endl;
    HNSW_NGFix<float>* index = nullptr;
    try {
        index = new HNSW_NGFix<float>(metric, base_index_path);
        index->printGraphInfo();
        std::cout << std::endl;
    } catch(const std::exception& e) {
        std::cerr << "ERROR loading index: " << e.what() << std::endl;
        return 1;
    }

    // Load query data
    std::cout << "=== Loading Query Data ===" << std::endl;
    size_t query_number = 0;
    size_t query_vecdim = 0;
    float* query_data = LoadData<float>(query_data_path, query_number, query_vecdim);
    std::cout << "Loaded " << query_number << " queries, dimension: " << query_vecdim << std::endl;
    
    size_t index_dim = index->dim;
    if(index_dim != query_vecdim) {
        std::cerr << "ERROR: Dimension mismatch! Index=" << index_dim 
                  << ", Query=" << query_vecdim << std::endl;
        delete[] query_data;
        delete index;
        return 1;
    }
    std::cout << std::endl;

    // Step 1: Generate GT for all queries by searching base index
    std::cout << "=== Step 1: Generating Ground Truth for Queries ===" << std::endl;
    std::vector<std::vector<int>> query_gt_list(query_number);
    
    auto gt_start = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
    for(size_t i = 0; i < query_number; ++i) {
        if(i % 100000 == 0 && i > 0) {
            #pragma omp critical
            {
                std::cout << "  Generated GT for " << i << " / " << query_number << " queries" << std::endl;
            }
        }
        
        float* query = query_data + i * query_vecdim;
        size_t ndc = 0;
        auto results = index->searchKnn(query, k, ef_search_gt, ndc);
        
        query_gt_list[i].resize(k);
        for(size_t j = 0; j < std::min(results.size(), (size_t)k); ++j) {
            query_gt_list[i][j] = results[j].second;
        }
        // If we got fewer than k results, pad with -1
        for(size_t j = results.size(); j < k; ++j) {
            query_gt_list[i][j] = -1;
        }
    }
    auto gt_end = std::chrono::high_resolution_clock::now();
    auto gt_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(gt_end - gt_start).count();
    std::cout << "GT generation completed in " << gt_time_ms << " ms" << std::endl;
    std::cout << std::endl;

    // Step 2: Optimize index with queries
    std::cout << "=== Step 2: Optimizing Index with Queries ===" << std::endl;
    auto opt_start = std::chrono::high_resolution_clock::now();
    
    #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
    for(size_t i = 0; i < query_number; ++i) {
        if(i % 100000 == 0 && i > 0) {
            #pragma omp critical
            {
                std::cout << "  Optimized with " << i << " / " << query_number << " queries" << std::endl;
            }
        }
        
        float* query = query_data + i * query_vecdim;
        
        // Count valid GT entries (non-negative)
        size_t valid_gt_count = 0;
        for(size_t j = 0; j < k; ++j) {
            if(query_gt_list[i][j] >= 0) {
                valid_gt_count++;
            } else {
                break;
            }
        }
        
        // Only optimize if we have valid GT
        if(valid_gt_count > 0) {
            int* gt = query_gt_list[i].data();
            size_t actual_k = std::min(valid_gt_count, (size_t)k);
            
            // Use NGFix to optimize the index
            try {
                index->NGFix(query, gt, actual_k, actual_k);
                // Also apply with smaller parameters for fine-tuning
                size_t fine_tune_k = std::min(actual_k, (size_t)10);
                if(fine_tune_k > 0) {
                    index->NGFix(query, gt, fine_tune_k, fine_tune_k);
                }
            } catch(const std::exception& e) {
                #pragma omp critical
                {
                    std::cerr << "Warning: NGFix failed for query " << i 
                              << ": " << e.what() << std::endl;
                }
            }
        }
    }
    
    auto opt_end = std::chrono::high_resolution_clock::now();
    auto opt_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(opt_end - opt_start).count();
    std::cout << "Optimization completed in " << opt_time_ms << " ms" << std::endl;
    std::cout << std::endl;

    // Step 3: Print updated index info
    std::cout << "=== Updated Index Information ===" << std::endl;
    index->printGraphInfo();
    std::cout << std::endl;

    // Step 4: Save optimized index
    std::cout << "=== Saving Optimized Index ===" << std::endl;
    index->StoreIndex(result_index_path);
    std::cout << "Optimized index saved to: " << result_index_path << std::endl;
    std::cout << std::endl;

    delete index;
    delete[] query_data;

    std::cout << "=== Optimization Complete ===" << std::endl;
    return 0;
}

