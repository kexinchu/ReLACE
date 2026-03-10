#include "../../NGFix/ngfixlib/graph/hnsw_ngfix.h"
#include "../../NGFix/test/tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <cmath>
#include <numeric>
#include <omp.h>

using namespace ngfixlib;

// Calculate distance for IP metric
float CalculateDistanceIP(const float* vec1, const float* vec2, size_t dim) {
    float dist = 0.0f;
    for(size_t i = 0; i < dim; ++i) {
        dist += vec1[i] * vec2[i];
    }
    return 1.0f - dist;  // IP distance: 1 - dot product
}

// Calculate distance for L2 metric
float CalculateDistanceL2(const float* vec1, const float* vec2, size_t dim) {
    float dist = 0.0f;
    for(size_t i = 0; i < dim; ++i) {
        float diff = vec1[i] - vec2[i];
        dist += diff * diff;
    }
    return std::sqrt(dist);
}

// Calculate LID (Local Intrinsic Dimensionality) using k-nearest neighbors
// LID = -k / sum(log(d_i / d_k)) where d_i are distances to k nearest neighbors
// Using maximum likelihood estimator
float CalculateLID(const std::vector<float>& distances, size_t k) {
    if(distances.size() < 2 || k < 2) {
        return 0.0f;
    }
    
    size_t actual_k = std::min(distances.size(), k);
    if(actual_k < 2) {
        return 0.0f;
    }
    
    // Use the maximum distance as d_k
    float d_k = distances[actual_k - 1];
    if(d_k < 1e-10f || d_k <= distances[0]) {
        // All distances are the same or invalid
        return 0.0f;
    }
    
    float sum_log = 0.0f;
    size_t valid_count = 0;
    
    // Calculate sum of log ratios, skipping if ratio is too close to 1
    for(size_t i = 0; i < actual_k - 1; ++i) {
        if(distances[i] > 1e-10f && distances[i] < d_k) {
            float ratio = distances[i] / d_k;
            if(ratio > 0.001f && ratio < 0.999f) {  // Avoid log(1) and log(0)
                sum_log += std::log(ratio);
                valid_count++;
            }
        }
    }
    
    if(valid_count < 2 || std::abs(sum_log) < 1e-10f) {
        return 0.0f;
    }
    
    float lid = -(float)valid_count / sum_log;
    
    // Sanity check: LID should be positive and reasonable (typically 1-200 for high-dim data)
    if(lid < 0.0f || lid > 1000.0f || !std::isfinite(lid)) {
        return 0.0f;
    }
    
    return lid;
}

struct GTStatistics {
    float mean_radius;
    float min_radius;
    float max_radius;
    float std_radius;
    float median_radius;
    float p25_radius;
    float p75_radius;
    float lid;
    float mean_distance_to_query;
};

GTStatistics CalculateGTStatistics(float* query, int* gt, size_t k, 
                                   float* base_data, size_t base_dim, 
                                   Metric metric) {
    GTStatistics stats = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    
    std::vector<float> distances;
    distances.reserve(k);
    
    float (*dist_func)(const float*, const float*, size_t) = nullptr;
    if(metric == IP_float) {
        dist_func = CalculateDistanceIP;
    } else if(metric == L2_float) {
        dist_func = CalculateDistanceL2;
    } else {
        return stats;
    }
    
    // Calculate distances from query to all GT neighbors
    for(size_t i = 0; i < k; ++i) {
        if(gt[i] < 0) continue;
        float* gt_vec = base_data + gt[i] * base_dim;
        float dist = dist_func(query, gt_vec, base_dim);
        distances.push_back(dist);
    }
    
    if(distances.empty()) {
        return stats;
    }
    
    // Sort distances
    std::sort(distances.begin(), distances.end());
    
    // Calculate statistics
    size_t n = distances.size();
    
    // Mean
    float sum = std::accumulate(distances.begin(), distances.end(), 0.0f);
    stats.mean_radius = sum / n;
    stats.mean_distance_to_query = stats.mean_radius;
    
    // Min/Max
    stats.min_radius = distances[0];
    stats.max_radius = distances[n - 1];
    
    // Median and percentiles
    if(n % 2 == 0) {
        stats.median_radius = (distances[n/2 - 1] + distances[n/2]) / 2.0f;
    } else {
        stats.median_radius = distances[n/2];
    }
    
    stats.p25_radius = distances[n / 4];
    stats.p75_radius = distances[3 * n / 4];
    
    // Standard deviation
    float variance = 0.0f;
    for(float d : distances) {
        float diff = d - stats.mean_radius;
        variance += diff * diff;
    }
    stats.std_radius = std::sqrt(variance / n);
    
    // Calculate LID
    stats.lid = CalculateLID(distances, k);
    
    return stats;
}

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> paths;
    for(int i = 0; i < argc; ++i) {
        std::string arg = argv[i];
        if(arg == "--base_data_path" && i + 1 < argc)
            paths["base_data_path"] = argv[++i];
        if(arg == "--easy_query_path" && i + 1 < argc)
            paths["easy_query_path"] = argv[++i];
        if(arg == "--easy_gt_path" && i + 1 < argc)
            paths["easy_gt_path"] = argv[++i];
        if(arg == "--hard_query_path" && i + 1 < argc)
            paths["hard_query_path"] = argv[++i];
        if(arg == "--hard_gt_path" && i + 1 < argc)
            paths["hard_gt_path"] = argv[++i];
        if(arg == "--metric" && i + 1 < argc)
            paths["metric"] = argv[++i];
        if(arg == "--output_file" && i + 1 < argc)
            paths["output_file"] = argv[++i];
        if(arg == "--K" && i + 1 < argc)
            paths["K"] = argv[++i];
        if(arg == "--num_queries" && i + 1 < argc)
            paths["num_queries"] = argv[++i];
        if(arg == "--num_threads" && i + 1 < argc)
            paths["num_threads"] = argv[++i];
    }
    
    // Default values
    std::string base_data_path = paths["base_data_path"];
    std::string easy_query_path = paths["easy_query_path"];
    std::string easy_gt_path = paths["easy_gt_path"];
    std::string hard_query_path = paths["hard_query_path"];
    std::string hard_gt_path = paths["hard_gt_path"];
    std::string metric_str = paths.count("metric") ? paths["metric"] : "ip_float";
    std::string output_file = paths.count("output_file") ? paths["output_file"] : "gt_statistics.csv";
    size_t k = paths.count("K") ? std::stoi(paths["K"]) : 100;
    size_t num_queries = paths.count("num_queries") ? std::stoul(paths["num_queries"]) : 1000000;
    int num_threads = paths.count("num_threads") ? std::stoi(paths["num_threads"]) : 64;
    
    std::cout << "=== GT Statistics Analysis ===" << std::endl;
    std::cout << "Base data path: " << base_data_path << std::endl;
    std::cout << "Easy query path: " << easy_query_path << std::endl;
    std::cout << "Hard query path: " << hard_query_path << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "Number of queries: " << num_queries << std::endl;
    std::cout << "Number of threads: " << num_threads << std::endl;
    std::cout << "Output file: " << output_file << std::endl;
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
    
    // Load base data
    std::cout << "=== Loading Base Data ===" << std::endl;
    size_t base_number = 0;
    size_t base_dim = 0;
    float* base_data = LoadData<float>(base_data_path, base_number, base_dim);
    std::cout << "Loaded " << base_number << " base vectors, dimension: " << base_dim << std::endl;
    std::cout << std::endl;
    
    // Load easy queries and GT
    std::cout << "=== Loading Easy Queries ===" << std::endl;
    size_t easy_query_number = 0;
    size_t easy_query_dim = 0;
    float* easy_query_data = LoadData<float>(easy_query_path, easy_query_number, easy_query_dim);
    std::cout << "Loaded " << easy_query_number << " easy queries, dimension: " << easy_query_dim << std::endl;
    
    size_t easy_gt_number = 0;
    size_t easy_gt_dim = 0;
    int* easy_gt_data = LoadData<int>(easy_gt_path, easy_gt_number, easy_gt_dim);
    std::cout << "Loaded " << easy_gt_number << " easy GT entries, dimension: " << easy_gt_dim << std::endl;
    std::cout << std::endl;
    
    // Load hard queries and GT
    std::cout << "=== Loading Hard Queries ===" << std::endl;
    size_t hard_query_number = 0;
    size_t hard_query_dim = 0;
    float* hard_query_data = LoadData<float>(hard_query_path, hard_query_number, hard_query_dim);
    std::cout << "Loaded " << hard_query_number << " hard queries, dimension: " << hard_query_dim << std::endl;
    
    size_t hard_gt_number = 0;
    size_t hard_gt_dim = 0;
    int* hard_gt_data = LoadData<int>(hard_gt_path, hard_gt_number, hard_gt_dim);
    std::cout << "Loaded " << hard_gt_number << " hard GT entries, dimension: " << hard_gt_dim << std::endl;
    std::cout << std::endl;
    
    if(base_dim != easy_query_dim || base_dim != hard_query_dim) {
        std::cerr << "ERROR: Dimension mismatch!" << std::endl;
        delete[] base_data;
        delete[] easy_query_data;
        delete[] easy_gt_data;
        delete[] hard_query_data;
        delete[] hard_gt_data;
        return 1;
    }
    
    if(easy_gt_dim < k) k = easy_gt_dim;
    if(hard_gt_dim < k) k = std::min(k, hard_gt_dim);
    
    size_t easy_num = std::min(easy_query_number, std::min(easy_gt_number, num_queries));
    size_t hard_num = std::min(hard_query_number, std::min(hard_gt_number, num_queries));
    
    // Set OpenMP threads
    omp_set_num_threads(num_threads);
    
    // Calculate statistics for easy queries
    std::cout << "=== Calculating Statistics for Easy Queries ===" << std::endl;
    std::vector<GTStatistics> easy_stats(easy_num);
    
    auto easy_start = std::chrono::high_resolution_clock::now();
    
    #pragma omp parallel for schedule(dynamic, 256) num_threads(num_threads)
    for(size_t i = 0; i < easy_num; ++i) {
        if((i + 1) % 100000 == 0) {
            #pragma omp critical
            {
                std::cout << "  Processed " << (i + 1) << " / " << easy_num << " easy queries" << std::endl;
            }
        }
        
        float* query = easy_query_data + i * easy_query_dim;
        int* gt = easy_gt_data + i * easy_gt_dim;
        
        easy_stats[i] = CalculateGTStatistics(query, gt, k, base_data, base_dim, metric);
    }
    
    auto easy_end = std::chrono::high_resolution_clock::now();
    auto easy_time = std::chrono::duration_cast<std::chrono::seconds>(easy_end - easy_start).count();
    std::cout << "Completed in " << easy_time << " seconds" << std::endl;
    std::cout << std::endl;
    
    // Calculate statistics for hard queries
    std::cout << "=== Calculating Statistics for Hard Queries ===" << std::endl;
    std::vector<GTStatistics> hard_stats(hard_num);
    
    auto hard_start = std::chrono::high_resolution_clock::now();
    
    #pragma omp parallel for schedule(dynamic, 256) num_threads(num_threads)
    for(size_t i = 0; i < hard_num; ++i) {
        if((i + 1) % 100000 == 0) {
            #pragma omp critical
            {
                std::cout << "  Processed " << (i + 1) << " / " << hard_num << " hard queries" << std::endl;
            }
        }
        
        float* query = hard_query_data + i * hard_query_dim;
        int* gt = hard_gt_data + i * hard_gt_dim;
        
        hard_stats[i] = CalculateGTStatistics(query, gt, k, base_data, base_dim, metric);
    }
    
    auto hard_end = std::chrono::high_resolution_clock::now();
    auto hard_time = std::chrono::duration_cast<std::chrono::seconds>(hard_end - hard_start).count();
    std::cout << "Completed in " << hard_time << " seconds" << std::endl;
    std::cout << std::endl;
    
    // Calculate aggregate statistics
    std::cout << "=== Aggregate Statistics ===" << std::endl;
    
    // Easy queries aggregate
    float easy_mean_radius = 0.0f, easy_mean_lid = 0.0f;
    float easy_mean_min = 0.0f, easy_mean_max = 0.0f;
    float easy_mean_std = 0.0f, easy_mean_median = 0.0f;
    float easy_mean_p25 = 0.0f, easy_mean_p75 = 0.0f;
    
    for(const auto& s : easy_stats) {
        easy_mean_radius += s.mean_radius;
        easy_mean_lid += s.lid;
        easy_mean_min += s.min_radius;
        easy_mean_max += s.max_radius;
        easy_mean_std += s.std_radius;
        easy_mean_median += s.median_radius;
        easy_mean_p25 += s.p25_radius;
        easy_mean_p75 += s.p75_radius;
    }
    easy_mean_radius /= easy_num;
    easy_mean_lid /= easy_num;
    easy_mean_min /= easy_num;
    easy_mean_max /= easy_num;
    easy_mean_std /= easy_num;
    easy_mean_median /= easy_num;
    easy_mean_p25 /= easy_num;
    easy_mean_p75 /= easy_num;
    
    // Hard queries aggregate
    float hard_mean_radius = 0.0f, hard_mean_lid = 0.0f;
    float hard_mean_min = 0.0f, hard_mean_max = 0.0f;
    float hard_mean_std = 0.0f, hard_mean_median = 0.0f;
    float hard_mean_p25 = 0.0f, hard_mean_p75 = 0.0f;
    
    for(const auto& s : hard_stats) {
        hard_mean_radius += s.mean_radius;
        hard_mean_lid += s.lid;
        hard_mean_min += s.min_radius;
        hard_mean_max += s.max_radius;
        hard_mean_std += s.std_radius;
        hard_mean_median += s.median_radius;
        hard_mean_p25 += s.p25_radius;
        hard_mean_p75 += s.p75_radius;
    }
    hard_mean_radius /= hard_num;
    hard_mean_lid /= hard_num;
    hard_mean_min /= hard_num;
    hard_mean_max /= hard_num;
    hard_mean_std /= hard_num;
    hard_mean_median /= hard_num;
    hard_mean_p25 /= hard_num;
    hard_mean_p75 /= hard_num;
    
    // Output results
    std::cout << "Easy Queries:" << std::endl;
    std::cout << "  Mean Radius: " << std::fixed << std::setprecision(6) << easy_mean_radius << std::endl;
    std::cout << "  Mean LID: " << std::fixed << std::setprecision(4) << easy_mean_lid << std::endl;
    std::cout << "  Mean Min Radius: " << std::fixed << std::setprecision(6) << easy_mean_min << std::endl;
    std::cout << "  Mean Max Radius: " << std::fixed << std::setprecision(6) << easy_mean_max << std::endl;
    std::cout << "  Mean Std Radius: " << std::fixed << std::setprecision(6) << easy_mean_std << std::endl;
    std::cout << "  Mean Median Radius: " << std::fixed << std::setprecision(6) << easy_mean_median << std::endl;
    std::cout << "  Mean P25 Radius: " << std::fixed << std::setprecision(6) << easy_mean_p25 << std::endl;
    std::cout << "  Mean P75 Radius: " << std::fixed << std::setprecision(6) << easy_mean_p75 << std::endl;
    std::cout << std::endl;
    
    std::cout << "Hard Queries:" << std::endl;
    std::cout << "  Mean Radius: " << std::fixed << std::setprecision(6) << hard_mean_radius << std::endl;
    std::cout << "  Mean LID: " << std::fixed << std::setprecision(4) << hard_mean_lid << std::endl;
    std::cout << "  Mean Min Radius: " << std::fixed << std::setprecision(6) << hard_mean_min << std::endl;
    std::cout << "  Mean Max Radius: " << std::fixed << std::setprecision(6) << hard_mean_max << std::endl;
    std::cout << "  Mean Std Radius: " << std::fixed << std::setprecision(6) << hard_mean_std << std::endl;
    std::cout << "  Mean Median Radius: " << std::fixed << std::setprecision(6) << hard_mean_median << std::endl;
    std::cout << "  Mean P25 Radius: " << std::fixed << std::setprecision(6) << hard_mean_p25 << std::endl;
    std::cout << "  Mean P75 Radius: " << std::fixed << std::setprecision(6) << hard_mean_p75 << std::endl;
    std::cout << std::endl;
    
    // Write to CSV
    std::ofstream out(output_file);
    if(!out.is_open()) {
        std::cerr << "ERROR: Cannot open output file: " << output_file << std::endl;
        delete[] base_data;
        delete[] easy_query_data;
        delete[] easy_gt_data;
        delete[] hard_query_data;
        delete[] hard_gt_data;
        return 1;
    }
    
    out << "query_type,mean_radius,mean_lid,mean_min_radius,mean_max_radius,mean_std_radius,mean_median_radius,mean_p25_radius,mean_p75_radius" << std::endl;
    out << "easy," << std::fixed << std::setprecision(6) 
        << easy_mean_radius << "," << easy_mean_lid << ","
        << easy_mean_min << "," << easy_mean_max << ","
        << easy_mean_std << "," << easy_mean_median << ","
        << easy_mean_p25 << "," << easy_mean_p75 << std::endl;
    out << "hard," << std::fixed << std::setprecision(6)
        << hard_mean_radius << "," << hard_mean_lid << ","
        << hard_mean_min << "," << hard_mean_max << ","
        << hard_mean_std << "," << hard_mean_median << ","
        << hard_mean_p25 << "," << hard_mean_p75 << std::endl;
    
    out.close();
    
    std::cout << "=== Results saved to: " << output_file << " ===" << std::endl;
    
    delete[] base_data;
    delete[] easy_query_data;
    delete[] easy_gt_data;
    delete[] hard_query_data;
    delete[] hard_gt_data;
    
    return 0;
}

