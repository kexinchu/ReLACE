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
#include <sstream>
#include <cmath>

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

// Find efSearch that achieves target recall for a single query using binary search
size_t FindEfForTargetRecall(HNSW_NGFix<float>* index, float* query, int* gt, size_t k, 
                             float target_recall, size_t min_ef, size_t max_ef, 
                             size_t& final_ndc, double& final_latency_ms) {
    size_t left = min_ef;
    size_t right = max_ef;
    size_t best_ef = max_ef;
    float best_recall = 0.0f;
    size_t best_ndc = 0;
    double best_latency_ms = 0.0;
    
    // Binary search for efSearch that achieves target recall
    while(left <= right) {
        size_t mid = (left + right) / 2;
        
        size_t ndc = 0;
        auto search_start = std::chrono::high_resolution_clock::now();
        auto results = index->searchKnn(query, k, mid, ndc);
        auto search_end = std::chrono::high_resolution_clock::now();
        
        double latency_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            search_end - search_start).count() / 1000.0;
        
        float recall = CalculateRecall(results, gt, k);
        
        if(recall >= target_recall) {
            // Found a valid efSearch, save it and try smaller
            best_ef = mid;
            best_recall = recall;
            best_ndc = ndc;
            best_latency_ms = latency_ms;
            if(mid > min_ef) {
                right = mid - 1;
            } else {
                break;
            }
        } else {
            // Need larger efSearch
            left = mid + 1;
        }
    }
    
    // If we found a valid efSearch, use its values
    if(best_recall >= target_recall) {
        final_ndc = best_ndc;
        final_latency_ms = best_latency_ms;
    } else {
        // If we didn't find a valid efSearch, use max_ef values
        // This means even max_ef couldn't achieve target recall
        size_t ndc = 0;
        auto search_start = std::chrono::high_resolution_clock::now();
        auto results = index->searchKnn(query, k, max_ef, ndc);
        auto search_end = std::chrono::high_resolution_clock::now();
        
        final_latency_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            search_end - search_start).count() / 1000.0;
        final_ndc = ndc;
        best_ef = max_ef;  // Use max_ef as fallback
    }
    
    return best_ef;
}

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> paths;
    std::vector<float> target_recalls;
    
    // Parse arguments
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
        if(arg == "--output_dir" && i + 1 < argc)
            paths["output_dir"] = argv[++i];
        if(arg == "--K" && i + 1 < argc)
            paths["K"] = argv[++i];
        if(arg == "--num_queries" && i + 1 < argc)
            paths["num_queries"] = argv[++i];
        if(arg == "--target_recalls" && i + 1 < argc) {
            // Parse comma-separated recall values
            std::string recalls_str = argv[++i];
            std::istringstream iss(recalls_str);
            std::string token;
            while(std::getline(iss, token, ',')) {
                target_recalls.push_back(std::stof(token));
            }
        }
        if(arg == "--min_ef" && i + 1 < argc)
            paths["min_ef"] = argv[++i];
        if(arg == "--max_ef" && i + 1 < argc)
            paths["max_ef"] = argv[++i];
    }
    
    // Default values
    std::string index_path = paths["index_path"];
    std::string test_query_path = paths["test_query_path"];
    std::string test_gt_path = paths["test_gt_path"];
    std::string metric_str = paths.count("metric") ? paths["metric"] : "ip_float";
    std::string output_dir = paths.count("output_dir") ? paths["output_dir"] : "./motivation_test";
    size_t k = paths.count("K") ? std::stoi(paths["K"]) : 100;
    size_t num_queries = paths.count("num_queries") ? std::stoul(paths["num_queries"]) : 10000;
    size_t min_ef = paths.count("min_ef") ? std::stoul(paths["min_ef"]) : 50;
    size_t max_ef = paths.count("max_ef") ? std::stoul(paths["max_ef"]) : 2000;
    
    // Default target recalls if not specified
    if(target_recalls.empty()) {
        target_recalls = {0.70f, 0.80f, 0.85f, 0.90f, 0.95f};
    }
    
    std::cout << "=== Motivation Test: Recall Requirement Test ===" << std::endl;
    std::cout << "Index path: " << index_path << std::endl;
    std::cout << "Test query path: " << test_query_path << std::endl;
    std::cout << "Test GT path: " << test_gt_path << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "Number of test queries: " << num_queries << std::endl;
    std::cout << "Output directory: " << output_dir << std::endl;
    std::cout << "Target recalls: ";
    for(size_t i = 0; i < target_recalls.size(); ++i) {
        std::cout << target_recalls[i];
        if(i < target_recalls.size() - 1) std::cout << ", ";
    }
    std::cout << std::endl;
    std::cout << "efSearch range: [" << min_ef << ", " << max_ef << "]" << std::endl;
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
    
    // Create output directory if it doesn't exist
    std::string mkdir_cmd = "mkdir -p " + output_dir;
    system(mkdir_cmd.c_str());
    
    // Open per-query CSV files for each target recall
    std::vector<std::ofstream*> ndc_files;
    std::vector<std::ofstream*> latency_files;
    std::vector<std::string> ndc_filenames;
    std::vector<std::string> latency_filenames;
    
    for(size_t i = 0; i < target_recalls.size(); ++i) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << target_recalls[i];
        std::string recall_str = oss.str();
        // Replace . with _ for filename
        std::replace(recall_str.begin(), recall_str.end(), '.', '_');
        
        std::string ndc_filename = output_dir + "/ndc_recall_" + recall_str + ".csv";
        std::string latency_filename = output_dir + "/latency_recall_" + recall_str + ".csv";
        
        ndc_filenames.push_back(ndc_filename);
        latency_filenames.push_back(latency_filename);
        
        std::ofstream* ndc_file = new std::ofstream(ndc_filename);
        std::ofstream* latency_file = new std::ofstream(latency_filename);
        
        if(!ndc_file->is_open() || !latency_file->is_open()) {
            std::cerr << "ERROR: Cannot open output files for recall " << target_recalls[i] << std::endl;
            delete[] test_query_data;
            delete[] test_gt_data;
            delete index;
            for(auto* f : ndc_files) delete f;
            for(auto* f : latency_files) delete f;
            return 1;
        }
        
        *ndc_file << "query_id,ndc" << std::endl;
        *latency_file << "query_id,latency_ms" << std::endl;
        
        ndc_files.push_back(ndc_file);
        latency_files.push_back(latency_file);
    }
    
    // Summary file for mean values
    std::string summary_filename = output_dir + "/summary_mean.csv";
    std::ofstream summary_file(summary_filename);
    if(!summary_file.is_open()) {
        std::cerr << "ERROR: Cannot open summary file: " << summary_filename << std::endl;
        delete[] test_query_data;
        delete[] test_gt_data;
        delete index;
        for(auto* f : ndc_files) delete f;
        for(auto* f : latency_files) delete f;
        return 1;
    }
    
    summary_file << "target_recall,mean_ndc,mean_latency_ms" << std::endl;
    
    // Test each target recall
    std::cout << "=== Testing with Target Recall Requirements ===" << std::endl;
    
    for(size_t recall_idx = 0; recall_idx < target_recalls.size(); ++recall_idx) {
        float target_recall = target_recalls[recall_idx];
        std::cout << "\nTesting target recall = " << std::fixed << std::setprecision(2) << target_recall << "..." << std::endl;
        
        double sum_ndc = 0.0;
        double sum_latency_ms = 0.0;
        size_t valid_queries = 0;
        
        auto test_start = std::chrono::high_resolution_clock::now();
        
        for(size_t i = 0; i < test_query_number; ++i) {
            if((i + 1) % 1000 == 0 && i > 0) {
                std::cout << "  Processed " << (i + 1) << " / " << test_query_number << " queries" << std::endl;
            }
            
            float* query = test_query_data + i * test_query_vecdim;
            int* gt = test_gt_data + i * test_gt_dim;
            
            size_t ndc = 0;
            double latency_ms = 0.0;
            
            // Find efSearch that achieves target recall
            size_t ef_search = FindEfForTargetRecall(index, query, gt, k, target_recall, 
                                                      min_ef, max_ef, ndc, latency_ms);
            
            // Record per-query data
            *ndc_files[recall_idx] << i << "," << ndc << std::endl;
            *latency_files[recall_idx] << i << "," << std::fixed << std::setprecision(4) << latency_ms << std::endl;
            
            sum_ndc += ndc;
            sum_latency_ms += latency_ms;
            valid_queries++;
        }
        
        auto test_end = std::chrono::high_resolution_clock::now();
        auto total_time = std::chrono::duration_cast<std::chrono::seconds>(
            test_end - test_start).count();
        
        double mean_ndc = sum_ndc / valid_queries;
        double mean_latency_ms = sum_latency_ms / valid_queries;
        
        std::cout << "  Mean NDC: " << std::fixed << std::setprecision(2) << mean_ndc << std::endl;
        std::cout << "  Mean Latency (ms): " << std::fixed << std::setprecision(4) << mean_latency_ms << std::endl;
        std::cout << "  Valid queries: " << valid_queries << std::endl;
        std::cout << "  Total time: " << total_time << " seconds" << std::endl;
        
        // Write to summary file
        summary_file << std::fixed << std::setprecision(2) << target_recall << ","
                     << std::fixed << std::setprecision(2) << mean_ndc << ","
                     << std::fixed << std::setprecision(4) << mean_latency_ms << std::endl;
    }
    
    // Close all files
    for(auto* f : ndc_files) {
        f->close();
        delete f;
    }
    for(auto* f : latency_files) {
        f->close();
        delete f;
    }
    summary_file.close();
    
    std::cout << "\n=== Evaluation Complete ===" << std::endl;
    std::cout << "Per-query NDC files saved to: " << output_dir << "/ndc_recall_*.csv" << std::endl;
    std::cout << "Per-query latency files saved to: " << output_dir << "/latency_recall_*.csv" << std::endl;
    std::cout << "Summary file saved to: " << summary_filename << std::endl;
    
    delete index;
    delete[] test_query_data;
    delete[] test_gt_data;
    
    return 0;
}

