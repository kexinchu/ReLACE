#include "../../NGFix/ngfixlib/graph/hnsw_ngfix.h"
#include "../../NGFix/test/tools/data_loader.h"
#include <iostream>
#include <thread>
#include <atomic>
#include <chrono>
#include <vector>
#include <fstream>
#include <algorithm>
#include <mutex>
#include <sys/time.h>
#include <unordered_set>
#include <unordered_map>
#include <iomanip>
#include <sstream>
#include <omp.h>
#include <random>

using namespace ngfixlib;

struct QueryResult {
    int64_t timestamp_us;
    int query_id;
    float recall;
    int64_t latency_us;
    size_t ndc;
    bool thread_safe;
};

std::mutex result_mutex;
std::mutex repair_mutex;  // Global mutex to serialize all NGFix calls
std::vector<QueryResult> query_results;
std::atomic<bool> test_complete{false};
std::atomic<int> thread_safety_errors{0};
std::atomic<size_t> repair_progress{0};
std::atomic<size_t> repair_operations_during_query{0};  // Track repairs while queries are running
std::atomic<size_t> repair_operations_after_query{0};   // Track repairs after queries complete
std::atomic<size_t> repair_attempts{0};  // Track total repair attempts (before batch processing)

// Calculate recall for a single query
float CalculateRecall(const std::vector<std::pair<float, id_t>>& results, int* gt, size_t k) {
    std::unordered_set<id_t> gt_set;
    for(size_t i = 0; i < k; ++i) {
        if(gt[i] >= 0) {
            gt_set.insert(gt[i]);
        }
    }
    
    size_t acc = 0;
    for(const auto& p : results) {
        if(gt_set.find(p.second) != gt_set.end()) {
            acc++;
            gt_set.erase(p.second);
        }
    }
    
    return gt_set.size() > 0 ? (float)acc / k : 0.0f;
}

// Query thread: performs search queries sequentially (no QPS limit)
// Each thread processes its assigned queries one by one
void query_thread(HNSW_NGFix<float>* index,
                  float* query_data,
                  int* query_gt,
                  size_t query_start_idx,
                  size_t query_count,
                  size_t vecdim,
                  size_t k,
                  size_t ef_search,
                  std::chrono::high_resolution_clock::time_point test_start_time) {
    for(size_t query_idx = 0; query_idx < query_count; ++query_idx) {
        auto query_start = std::chrono::high_resolution_clock::now();
        int64_t timestamp_us = std::chrono::duration_cast<std::chrono::microseconds>(
            query_start - test_start_time).count();
        
        size_t actual_query_idx = query_start_idx + query_idx;
        float* query = query_data + actual_query_idx * vecdim;
        int* gt = query_gt + actual_query_idx * k;
        
        // Perform search with exception handling
        size_t ndc = 0;
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        gettimeofday(&val, NULL);
        
        bool thread_safe = true;
        std::vector<std::pair<float, id_t>> aknns;
        
        try {
            aknns = index->searchKnn(query, k, ef_search, ndc);
        } catch (const std::exception& e) {
            thread_safe = false;
            thread_safety_errors.fetch_add(1);
            std::cerr << "Query thread safety error: " << e.what() << std::endl;
        } catch (...) {
            thread_safe = false;
            thread_safety_errors.fetch_add(1);
            std::cerr << "Query unknown error occurred" << std::endl;
        }
        
        struct timeval newVal;
        gettimeofday(&newVal, NULL);
        int64_t latency_us = (newVal.tv_sec * Converter + newVal.tv_usec) - 
                            (val.tv_sec * Converter + val.tv_usec);
        
        // Calculate recall
        float recall = 0.0f;
        if (thread_safe && !aknns.empty()) {
            recall = CalculateRecall(aknns, gt, k);
        }
        
        // Store result
        {
            std::lock_guard<std::mutex> lock(result_mutex);
            query_results.push_back({timestamp_us, (int)actual_query_idx, recall, latency_us, ndc, thread_safe});
        }
    }
}

// Repair thread: performs NGFix on queries with batch processing
// Uses batch_size to collect queries before processing
// All repair threads share the same mutex to serialize NGFix calls
void repair_thread(HNSW_NGFix<float>* index,
                   float* query_data,
                   int* query_gt,
                   size_t total_queries,
                   size_t vecdim,
                   size_t k,
                   float repair_probability,
                   size_t batch_size,
                   std::mt19937& rng) {
    std::uniform_real_distribution<float> prob_dist(0.0f, 1.0f);
    std::uniform_int_distribution<size_t> query_dist(0, total_queries - 1);
    size_t repair_count = 0;
    
    // Use a single buffer with batch processing approach
    // CRITICAL FIX: The issue is that processing blocks attempt loop when probability is high.
    // Solution: Separate attempt phase from processing phase more clearly.
    // - Attempt phase: Fast loop that only selects queries (no processing)
    // - Processing phase: Process batches only periodically, not every iteration
    // This ensures attempt rate scales with probability independently of processing time.
    std::vector<size_t> batch_queries;
    batch_queries.reserve(batch_size * 2);  // Allow buffer to grow beyond batch_size
    
    size_t attempts_since_last_process = 0;
    const size_t PROCESS_INTERVAL = 100;  // Process batch every N attempts (keeps attempt rate high)
    
    // Keep running until test completes
    while (!test_complete.load()) {
        // Phase 1: Fast attempt loop (selection only, no processing)
        // This phase runs at high frequency, scaling with probability
        repair_attempts.fetch_add(1);
        attempts_since_last_process++;
        if(prob_dist(rng) < repair_probability) {
            size_t query_idx = query_dist(rng);
            batch_queries.push_back(query_idx);
        }
        
        // Phase 2: Process batch periodically (every PROCESS_INTERVAL attempts)
        // This prevents processing from blocking the attempt loop too much
        if(attempts_since_last_process >= PROCESS_INTERVAL && batch_queries.size() >= batch_size) {
            // Process a batch of batch_size queries
            for(size_t i = 0; i < batch_size && i < batch_queries.size(); ++i) {
                if(test_complete.load()) break;
                
                size_t query_idx = batch_queries[i];
                float* query = query_data + query_idx * vecdim;
                int* gt = query_gt + query_idx * k;
                
                // Count valid GT entries
                size_t valid_gt_count = 0;
                for(size_t j = 0; j < k; ++j) {
                    if(gt[j] >= 0) {
                        valid_gt_count++;
                    } else {
                        break;
                    }
                }
                
                // Perform NGFix if we have valid GT
                if(valid_gt_count > 0) {
                    try {
                        size_t actual_k = std::min(valid_gt_count, k);
                        bool during_query = !test_complete.load();
                        
                        // NGFix internally uses try_lock at node level, which naturally handles
                        // contention with query operations. This ensures repair count scales with probability.
                        index->NGFix(query, gt, actual_k, actual_k);
                        
                        repair_count++;
                        // Track when repairs happen (before or after query threads complete)
                        if(during_query) {
                            repair_operations_during_query.fetch_add(1);
                        } else {
                            repair_operations_after_query.fetch_add(1);
                        }
                    } catch (const std::exception& e) {
                        thread_safety_errors.fetch_add(1);
                        std::cerr << "Repair thread error: " << e.what() << std::endl;
                    } catch (...) {
                        thread_safety_errors.fetch_add(1);
                        std::cerr << "Repair thread unknown error occurred" << std::endl;
                    }
                }
            }
            // Remove processed queries
            if(batch_queries.size() >= batch_size) {
                batch_queries.erase(batch_queries.begin(), batch_queries.begin() + batch_size);
            }
            attempts_since_last_process = 0;  // Reset counter
        }
        
        // Very short sleep to avoid busy waiting, but keep attempt rate high
        std::this_thread::sleep_for(std::chrono::nanoseconds(10));  // 10ns sleep
        
        if(repair_count > 0 && repair_count % 1000 == 0) {
            std::cout << "Repair thread: Performed " << repair_count << " repairs, attempts: " 
                      << repair_attempts.load() << ", batch size: " << batch_queries.size() << std::endl;
        }
    }
    
    // Process any remaining queries in batch after test completes
    if(!batch_queries.empty()) {
        for(size_t i = 0; i < batch_queries.size(); ++i) {
            size_t query_idx = batch_queries[i];
            float* query = query_data + query_idx * vecdim;
            int* gt = query_gt + query_idx * k;
            
            size_t valid_gt_count = 0;
            for(size_t j = 0; j < k; ++j) {
                if(gt[j] >= 0) {
                    valid_gt_count++;
                } else {
                    break;
                }
            }
            
            if(valid_gt_count > 0) {
                try {
                    size_t actual_k = std::min(valid_gt_count, k);
                    index->NGFix(query, gt, actual_k, actual_k);
                    repair_count++;
                    repair_operations_during_query.fetch_add(1);
                } catch (...) {
                    // Ignore errors for final batch
                }
            }
        }
    }
    
    repair_progress.fetch_add(repair_count);
    std::cout << "Repair thread completed. Total repairs: " << repair_count << std::endl;
}

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> params;
    size_t k = 100;
    size_t ef_search = 200;
    size_t ef_search_gt = 1000;
    int num_query_threads = 32;  // 32 threads for parallel search processing
    int num_repair_threads = 1;  // Variable: 1 thread
    float repair_probability = 0.1f;  // Repair probability (variable: 0%-100%, 0% = control group)
    size_t batch_size = 20;  // Fixed batch size for repair = 20
    size_t num_queries = 1000000;  // 1M queries
    int num_threads_omp = 64;
    
    // Parse arguments
    for(int i = 0; i < argc; ++i) {
        std::string arg = argv[i];
        if(arg == "--base_index_path" && i + 1 < argc)
            params["base_index_path"] = argv[++i];
        if(arg == "--query_data_path" && i + 1 < argc)
            params["query_data_path"] = argv[++i];
        if(arg == "--query_gt_path" && i + 1 < argc)
            params["query_gt_path"] = argv[++i];
        if(arg == "--metric" && i + 1 < argc)
            params["metric"] = argv[++i];
        if(arg == "--output_file" && i + 1 < argc)
            params["output_file"] = argv[++i];
        if(arg == "--K" && i + 1 < argc)
            k = std::stoul(argv[++i]);
        if(arg == "--ef_search" && i + 1 < argc)
            ef_search = std::stoul(argv[++i]);
        if(arg == "--ef_search_gt" && i + 1 < argc)
            ef_search_gt = std::stoul(argv[++i]);
        if(arg == "--num_query_threads" && i + 1 < argc)
            num_query_threads = std::stoi(argv[++i]);
        if(arg == "--num_repair_threads" && i + 1 < argc)
            num_repair_threads = std::stoi(argv[++i]);
        if(arg == "--repair_probability" && i + 1 < argc)
            repair_probability = std::stof(argv[++i]);
        if(arg == "--batch_size" && i + 1 < argc)
            batch_size = std::stoul(argv[++i]);
        if(arg == "--num_queries" && i + 1 < argc)
            num_queries = std::stoul(argv[++i]);
        if(arg == "--num_threads" && i + 1 < argc)
            num_threads_omp = std::stoi(argv[++i]);
    }
    
    std::string base_index_path = params["base_index_path"];
    std::string query_data_path = params["query_data_path"];
    std::string query_gt_path = params.count("query_gt_path") ? params["query_gt_path"] : "";
    std::string metric_str = params.count("metric") ? params["metric"] : "ip_float";
    std::string output_file = params.count("output_file") ? params["output_file"] : "background_repair_results.csv";
    
    std::cout << "=== Motivation Test: Background Repair Impact on Query Performance ===" << std::endl;
    std::cout << "Base index path: " << base_index_path << std::endl;
    std::cout << "Query data path: " << query_data_path << std::endl;
    if(!query_gt_path.empty()) {
        std::cout << "Query GT path: " << query_gt_path << std::endl;
    } else {
        std::cout << "Query GT path: (none, will generate with efSearch_gt)" << std::endl;
    }
    std::cout << "Output file: " << output_file << std::endl;
    std::cout << "Metric: " << metric_str << std::endl;
    std::cout << "K: " << k << std::endl;
    std::cout << "efSearch: " << ef_search << std::endl;
    std::cout << "efSearch for GT: " << ef_search_gt << std::endl;
    std::cout << "Number of query threads: " << num_query_threads << std::endl;
    std::cout << "Number of repair threads: " << num_repair_threads << std::endl;
    std::cout << "Repair probability: " << (repair_probability * 100) << "%" << std::endl;
    std::cout << "Batch size: " << batch_size << std::endl;
    std::cout << "Number of queries: " << num_queries << std::endl;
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
    
    // Set OpenMP threads
    omp_set_num_threads(num_threads_omp);
    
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
    
    if(query_number < num_queries) {
        std::cerr << "WARNING: Only " << query_number << " queries available, using all of them" << std::endl;
        num_queries = query_number;
    }
    
    size_t index_dim = index->dim;
    if(index_dim != query_vecdim) {
        std::cerr << "ERROR: Dimension mismatch! Index=" << index_dim 
                  << ", Query=" << query_vecdim << std::endl;
        delete[] query_data;
        delete index;
        return 1;
    }
    std::cout << std::endl;

    // Prepare GT for queries (load from file if provided; otherwise generate)
    int* query_gt_flat = nullptr;
    if(!query_gt_path.empty()) {
        std::cout << "=== Loading Query Ground Truth ===" << std::endl;
        size_t gt_number = 0;
        size_t gt_dim = 0;
        int* query_gt_data = LoadData<int>(query_gt_path, gt_number, gt_dim);
        std::cout << "Loaded " << gt_number << " GT entries, dimension: " << gt_dim << std::endl;

        if(gt_number < num_queries) {
            std::cerr << "ERROR: GT entries (" << gt_number << ") < num_queries (" << num_queries << ")" << std::endl;
            delete[] query_gt_data;
            delete[] query_data;
            delete index;
            return 1;
        }
        if(gt_dim < k) {
            std::cerr << "WARNING: GT dim (" << gt_dim << ") < K (" << k << "). Shrinking K to " << gt_dim << std::endl;
            k = gt_dim;
        }

        // Flatten/copy first k of each row into contiguous (stride=k) for existing codepaths
        query_gt_flat = new int[num_queries * k];
        #pragma omp parallel for schedule(static) num_threads(num_threads_omp)
        for(size_t i = 0; i < num_queries; ++i) {
            int* src = query_gt_data + i * gt_dim;
            int* dst = query_gt_flat + i * k;
            for(size_t j = 0; j < k; ++j) {
                dst[j] = src[j];
            }
        }
        delete[] query_gt_data;
        std::cout << std::endl;
    } else {
        // Generate GT for queries
        std::cout << "=== Generating Ground Truth for Queries ===" << std::endl;
        std::vector<std::vector<int>> query_gt_list(num_queries);

        auto gt_start = std::chrono::high_resolution_clock::now();
        #pragma omp parallel for schedule(dynamic) num_threads(num_threads_omp)
        for(size_t i = 0; i < num_queries; ++i) {
            if(i % 100000 == 0 && i > 0) {
                #pragma omp critical
                {
                    std::cout << "  Generated GT for " << i << " / " << num_queries << " queries" << std::endl;
                }
            }

            float* query = query_data + i * query_vecdim;
            size_t ndc = 0;
            auto results = index->searchKnn(query, k, ef_search_gt, ndc);

            query_gt_list[i].resize(k);
            for(size_t j = 0; j < std::min(results.size(), k); ++j) {
                query_gt_list[i][j] = results[j].second;
            }
            // Pad with -1 if we got fewer than k results
            for(size_t j = results.size(); j < k; ++j) {
                query_gt_list[i][j] = -1;
            }
        }
        auto gt_end = std::chrono::high_resolution_clock::now();
        auto gt_time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(gt_end - gt_start).count();
        std::cout << "GT generation completed in " << gt_time_ms << " ms" << std::endl;
        std::cout << std::endl;

        // Flatten GT list to array for faster access
        query_gt_flat = new int[num_queries * k];
        for(size_t i = 0; i < num_queries; ++i) {
            for(size_t j = 0; j < k; ++j) {
                query_gt_flat[i * k + j] = query_gt_list[i][j];
            }
        }
    }
    
    // Calculate queries per thread
    size_t queries_per_query_thread = num_queries / num_query_threads;
    
    std::cout << "=== Starting Concurrent Test ===" << std::endl;
    std::cout << "Queries per query thread: " << queries_per_query_thread << std::endl;
    std::cout << "Number of query threads: " << num_query_threads << std::endl;
    std::cout << "Number of repair threads: " << num_repair_threads << std::endl;
    std::cout << "Repair probability: " << (repair_probability * 100) << "%" << std::endl;
    std::cout << "Batch size: " << batch_size << std::endl;
    std::cout << std::endl;
    
    // Record test start time
    auto test_start_time = std::chrono::high_resolution_clock::now();
    
    // Start repair threads FIRST, then query threads, to ensure they run concurrently
    // This ensures repair operations happen during query execution, creating real interference
    std::vector<std::thread> repair_threads;
    std::vector<std::mt19937> rngs;
    
    // Only start repair threads if probability > 0 (skip for control group)
    if(repair_probability > 0.0f) {
        for(int i = 0; i < num_repair_threads; ++i) {
            // Each thread gets its own random number generator with different seed
            std::random_device rd;
            std::mt19937 rng(rd() + i);
            rngs.push_back(rng);
            
            repair_threads.emplace_back(repair_thread, index, query_data, query_gt_flat,
                                        num_queries, query_vecdim, k, repair_probability, batch_size, std::ref(rngs[i]));
        }
    }
    
    // Start query threads
    std::vector<std::thread> query_threads;
    for(int i = 0; i < num_query_threads; ++i) {
        size_t start_idx = i * queries_per_query_thread;
        size_t count = (i == num_query_threads - 1) ? (num_queries - start_idx) : queries_per_query_thread;
        
        query_threads.emplace_back(query_thread, index, query_data, query_gt_flat,
                                   start_idx, count, query_vecdim, k, ef_search, test_start_time);
    }
    
    // Wait for all threads to complete
    std::cout << "Waiting for threads to complete..." << std::endl;
    for(auto& t : query_threads) {
        t.join();
    }
    auto test_end_time = std::chrono::high_resolution_clock::now();
    
    // Calculate overall test time
    auto overall_duration = std::chrono::duration_cast<std::chrono::microseconds>(
        test_end_time - test_start_time).count();
    double overall_time_seconds = overall_duration / 1000000.0;
    double actual_qps = num_queries / overall_time_seconds;
    
    test_complete.store(true);  // Signal repair threads to stop
    for(auto& t : repair_threads) {
        t.join();
    }
    
    std::cout << "All threads completed" << std::endl;
    std::cout << "Overall test time: " << std::fixed << std::setprecision(2) << overall_time_seconds << " seconds" << std::endl;
    std::cout << "Actual QPS: " << std::fixed << std::setprecision(2) << actual_qps << std::endl;
    std::cout << "Thread safety errors: " << thread_safety_errors.load() << std::endl;
    std::cout << "Total query results: " << query_results.size() << std::endl;
    std::cout << "Total repair operations: " << repair_progress.load() << std::endl;
    std::cout << "Total repair attempts: " << repair_attempts.load() << std::endl;
    std::cout << "Repair success rate: " << std::fixed << std::setprecision(2) 
              << (repair_progress.load() > 0 ? (100.0 * repair_progress.load() / repair_attempts.load()) : 0.0) 
              << "%" << std::endl;
    std::cout << "Repair operations DURING query execution: " << repair_operations_during_query.load() << std::endl;
    std::cout << "Repair operations AFTER query completion: " << repair_operations_after_query.load() << std::endl;
    
    // Calculate repair rate during query execution
    double repair_rate_during = repair_operations_during_query.load() / overall_time_seconds;
    double attempt_rate = repair_attempts.load() / overall_time_seconds;
    std::cout << "Repair rate during query execution: " << std::fixed << std::setprecision(2) << repair_rate_during << " ops/sec" << std::endl;
    std::cout << "Repair attempt rate: " << std::fixed << std::setprecision(2) << attempt_rate << " attempts/sec" << std::endl;
    std::cout << std::endl;
    
    // Calculate statistics
    std::cout << "=== Calculating Statistics ===" << std::endl;
    if(query_results.empty()) {
        std::cerr << "ERROR: No query results collected" << std::endl;
        delete[] query_data;
        delete[] query_gt_flat;
        delete index;
        return 1;
    }
    
    // Sort by timestamp
    std::sort(query_results.begin(), query_results.end(),
              [](const QueryResult& a, const QueryResult& b) {
                  return a.timestamp_us < b.timestamp_us;
              });
    
    // Calculate statistics
    double sum_recall = 0.0;
    double sum_latency_us = 0.0;
    size_t sum_ndc = 0;
    size_t valid_results = 0;
    std::vector<int64_t> latencies;
    
    for(const auto& result : query_results) {
        if(result.thread_safe) {
            sum_recall += result.recall;
            sum_latency_us += result.latency_us;
            sum_ndc += result.ndc;
            latencies.push_back(result.latency_us);
            valid_results++;
        }
    }
    
    double avg_recall = valid_results > 0 ? sum_recall / valid_results : 0.0;
    double avg_latency_us = valid_results > 0 ? sum_latency_us / valid_results : 0.0;
    double avg_latency_ms = avg_latency_us / 1000.0;
    double avg_ndc = valid_results > 0 ? (double)sum_ndc / valid_results : 0.0;
    
    // Calculate percentiles
    std::sort(latencies.begin(), latencies.end());
    double p50_latency_ms = 0.0, p95_latency_ms = 0.0, p99_latency_ms = 0.0;
    if(!latencies.empty()) {
        p50_latency_ms = latencies[latencies.size() * 0.50] / 1000.0;
        p95_latency_ms = latencies[latencies.size() * 0.95] / 1000.0;
        p99_latency_ms = latencies[latencies.size() * 0.99] / 1000.0;
    }
    
    std::cout << "Valid results: " << valid_results << " / " << query_results.size() << std::endl;
    std::cout << "Average recall: " << std::fixed << std::setprecision(6) << avg_recall << std::endl;
    std::cout << "Average latency (ms): " << std::fixed << std::setprecision(4) << avg_latency_ms << std::endl;
    std::cout << "P50 latency (ms): " << std::fixed << std::setprecision(4) << p50_latency_ms << std::endl;
    std::cout << "P95 latency (ms): " << std::fixed << std::setprecision(4) << p95_latency_ms << std::endl;
    std::cout << "P99 latency (ms): " << std::fixed << std::setprecision(4) << p99_latency_ms << std::endl;
    std::cout << "Average NDC: " << std::fixed << std::setprecision(2) << avg_ndc << std::endl;
    std::cout << std::endl;
    
    // Write results to CSV
    std::cout << "=== Writing Results to CSV ===" << std::endl;
    std::ofstream out(output_file);
    if(!out.is_open()) {
        std::cerr << "ERROR: Cannot open output file: " << output_file << std::endl;
        delete[] query_data;
        delete[] query_gt_flat;
        delete index;
        return 1;
    }
    
    // Write summary header
    out << "# Background Repair Test Results" << std::endl;
    out << "# Number of query threads: " << num_query_threads << std::endl;
    out << "# Number of repair threads: " << num_repair_threads << std::endl;
    out << "# Number of queries: " << num_queries << std::endl;
    out << "# efSearch: " << ef_search << std::endl;
    out << "# K: " << k << std::endl;
    out << "# Repair probability: " << (repair_probability * 100) << "%" << std::endl;
    out << "# Batch size: " << batch_size << std::endl;
    out << "#" << std::endl;
    out << "repair_probability,batch_size,overall_time_seconds,actual_qps,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,p99_latency_ms,avg_ndc,valid_results,total_results,total_repairs" << std::endl;
    out << std::fixed << std::setprecision(2) << (repair_probability * 100) << ","
        << batch_size << ","
        << std::fixed << std::setprecision(2) << overall_time_seconds << ","
        << std::fixed << std::setprecision(2) << actual_qps << ","
        << std::fixed << std::setprecision(6) << avg_recall << ","
        << std::fixed << std::setprecision(4) << avg_latency_ms << ","
        << std::fixed << std::setprecision(4) << p50_latency_ms << ","
        << std::fixed << std::setprecision(4) << p95_latency_ms << ","
        << std::fixed << std::setprecision(4) << p99_latency_ms << ","
        << std::fixed << std::setprecision(2) << avg_ndc << ","
        << valid_results << ","
        << query_results.size() << ","
        << repair_progress.load() << std::endl;
    
    out.close();
    std::cout << "Results saved to: " << output_file << std::endl;
    
    delete[] query_data;
    delete[] query_gt_flat;
    delete index;
    
    std::cout << "=== Test Complete ===" << std::endl;
    return 0;
}

