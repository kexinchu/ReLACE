#include "../../NGFix/ngfixlib/graph/hnsw_ngfix.h"
#include "../../NGFix/test/tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <chrono>
#include <sstream>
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

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> paths;
    for(int i = 0; i < argc; ++i) {
        std::string arg = argv[i];
        if(arg == "--index_path" && i + 1 < argc)
            paths["index_path"] = argv[++i];
        if(arg == "--test_query_path" && i + 1 < argc)
            paths["test_query_path"] = argv[++i];
        if(arg == "--test_gt_path" && i + 1 < argc)
            paths["test_gt_path"] = argv[++i];
        if(arg == "--metric" && i + 1 < argc)
            paths["metric"] = argv[++i];
        if(arg == "--output_file" && i + 1 < argc)
            paths["output_file"] = argv[++i];
        if(arg == "--K" && i + 1 < argc)
            paths["K"] = argv[++i];
        if(arg == "--num_queries" && i + 1 < argc)
            paths["num_queries"] = argv[++i];
        if(arg == "--ef_search_values" && i + 1 < argc)
            paths["ef_search_values"] = argv[++i];
    }
    
    // Default values
    std::string index_path = paths["index_path"];
    std::string test_query_path = paths["test_query_path"];
    std::string test_gt_path = paths["test_gt_path"];
    std::string metric_str = paths.count("metric") ? paths["metric"] : "ip_float";
    std::string output_file = paths.count("output_file") ? paths["output_file"] : "test_results.csv";
    size_t k = paths.count("K") ? std::stoi(paths["K"]) : 100;
    size_t num_queries = paths.count("num_queries") ? std::stoul(paths["num_queries"]) : 10000;
    
    // Parse efSearch values
    std::vector<size_t> ef_search_values;
    if(paths.count("ef_search_values")) {
        std::string ef_str = paths["ef_search_values"];
        std::stringstream ss(ef_str);
        std::string token;
        while(std::getline(ss, token, ',')) {
            ef_search_values.push_back(std::stoul(token));
        }
    } else {
        // Default efSearch values
        ef_search_values = {50, 100, 200, 300, 400, 500, 1000, 2000};
    }
    
    // Set number of threads (use 32 cores as requested)
    int num_threads = 32;
    omp_set_num_threads(num_threads);
    
    std::cout << "=== Motivation Test: Test Index with Different efSearch ===" << std::endl;
    std::cout << "Index path: " << index_path << std::endl;
    std::cout << "Test query path: " << test_query_path << std::endl;
    std::cout << "Test GT path: " << test_gt_path << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "Number of test queries: " << num_queries << std::endl;
    std::cout << "Number of threads: " << num_threads << std::endl;
    std::cout << "Output file: " << output_file << std::endl;
    std::cout << "efSearch values: ";
    for(size_t ef : ef_search_values) {
        std::cout << ef << " ";
    }
    std::cout << std::endl;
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
    
    // Load test queries
    std::cout << "=== Loading Test Queries ===" << std::endl;
    size_t test_query_number = 0;
    size_t test_query_vecdim = 0;
    float* test_query_data = LoadData<float>(test_query_path, test_query_number, test_query_vecdim);
    std::cout << "Loaded " << test_query_number << " test queries, dimension: " << test_query_vecdim << std::endl;
    
    if(test_query_number > num_queries) {
        test_query_number = num_queries;
        std::cout << "Using first " << num_queries << " queries" << std::endl;
    }
    
    // Load test ground truth
    std::cout << "=== Loading Test Ground Truth ===" << std::endl;
    size_t test_gt_number = 0;
    size_t test_gt_dim = 0;
    int* test_gt_data = LoadData<int>(test_gt_path, test_gt_number, test_gt_dim);
    std::cout << "Loaded " << test_gt_number << " GT entries, dimension: " << test_gt_dim << std::endl;
    
    if(test_gt_dim < k) {
        std::cerr << "WARNING: GT dimension (" << test_gt_dim 
                  << ") is less than K (" << k << "). Using available GT." << std::endl;
        k = test_gt_dim;
    }
    
    if(test_gt_number < test_query_number) {
        std::cerr << "WARNING: GT number (" << test_gt_number 
                  << ") is less than query number (" << test_query_number << "). Using minimum." << std::endl;
        test_query_number = std::min(test_gt_number, test_query_number);
    }
    
    // Load index
    std::cout << "=== Loading Index ===" << std::endl;
    HNSW_NGFix<float>* index = nullptr;
    try {
        index = new HNSW_NGFix<float>(metric, index_path);
        index->printGraphInfo();
        
        size_t index_dim = index->dim;
        if(index_dim != test_query_vecdim) {
            std::cerr << "ERROR: Dimension mismatch! Index=" << index_dim 
                      << ", Query=" << test_query_vecdim << std::endl;
            delete[] test_query_data;
            delete[] test_gt_data;
            delete index;
            return 1;
        }
    } catch(const std::exception& e) {
        std::cerr << "ERROR loading index: " << e.what() << std::endl;
        delete[] test_query_data;
        delete[] test_gt_data;
        return 1;
    }
    
    std::cout << std::endl;
    
    // Test with different efSearch values
    std::cout << "=== Testing with Different efSearch Values ===" << std::endl;
    
    std::ofstream out(output_file);
    if(!out.is_open()) {
        std::cerr << "ERROR: Cannot open output file: " << output_file << std::endl;
        delete[] test_query_data;
        delete[] test_gt_data;
        delete index;
        return 1;
    }
    
    // Write header
    out << "efSearch,recall,ndc,latency_ms,qps" << std::endl;
    
    for(size_t ef_search : ef_search_values) {
        std::cout << "Testing efSearch = " << ef_search << "..." << std::endl;
        
        double sum_recall = 0.0;
        double sum_latency_ms = 0.0;
        size_t sum_ndc = 0;
        
        auto test_start = std::chrono::high_resolution_clock::now();
        
        // Use OpenMP to parallelize query processing
        #pragma omp parallel for reduction(+:sum_recall,sum_latency_ms,sum_ndc) schedule(dynamic, 10)
        for(size_t i = 0; i < test_query_number; ++i) {
            if((i + 1) % 1000 == 0 && i > 0 && omp_get_thread_num() == 0) {
                std::cout << "  Processed " << (i + 1) << " / " << test_query_number << " queries" << std::endl;
            }
            
            float* query = test_query_data + i * test_query_vecdim;
            int* gt = test_gt_data + i * test_gt_dim;
            
            size_t ndc = 0;
            auto search_start = std::chrono::high_resolution_clock::now();
            auto results = index->searchKnn(query, k, ef_search, ndc);
            auto search_end = std::chrono::high_resolution_clock::now();
            
            double latency_ms = std::chrono::duration_cast<std::chrono::microseconds>(
                search_end - search_start).count() / 1000.0;
            
            float recall = CalculateRecall(results, gt, k);
            
            sum_recall += recall;
            sum_latency_ms += latency_ms;
            sum_ndc += ndc;
        }
        
        auto test_end = std::chrono::high_resolution_clock::now();
        auto total_time_seconds = std::chrono::duration_cast<std::chrono::microseconds>(
            test_end - test_start).count() / 1000000.0;  // Convert to seconds with decimal precision
        
        double avg_recall = sum_recall / test_query_number;
        double avg_latency_ms = sum_latency_ms / test_query_number;
        double avg_ndc = (double)sum_ndc / test_query_number;
        
        // Calculate QPS: queries per second
        double qps = (total_time_seconds > 0) ? (test_query_number / total_time_seconds) : 0.0;
        
        std::cout << "  Average Recall: " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
        std::cout << "  Average Latency (ms): " << std::fixed << std::setprecision(4) << avg_latency_ms << std::endl;
        std::cout << "  Average NDC: " << std::fixed << std::setprecision(2) << avg_ndc << std::endl;
        std::cout << "  Total time: " << std::fixed << std::setprecision(2) << total_time_seconds << " seconds" << std::endl;
        std::cout << "  QPS: " << std::fixed << std::setprecision(2) << qps << std::endl;
        std::cout << std::endl;
        
        // Write to file
        out << ef_search << ","
            << std::fixed << std::setprecision(6) << avg_recall << ","
            << std::fixed << std::setprecision(2) << avg_ndc << ","
            << std::fixed << std::setprecision(4) << avg_latency_ms << ","
            << std::fixed << std::setprecision(2) << qps << std::endl;
    }
    
    out.close();
    
    std::cout << "=== Evaluation Complete ===" << std::endl;
    std::cout << "Results saved to: " << output_file << std::endl;
    
    delete index;
    delete[] test_query_data;
    delete[] test_gt_data;
    
    return 0;
}

