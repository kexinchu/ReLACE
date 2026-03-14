/**
 * Test predict recall: Load index, select 50 queries, sweep efSearch from 100 to 2000
 * (step 100, 20 values), producing 50*20=1000 rows per index.
 * For each (query, efSearch): capture features, predict via GBDT, compute actual recall.
 * Output CSV: query_idx, ef_search, predict_recall, actual_recall
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <random>
#include <numeric>

using namespace ours;

float CalculateRecall(const std::vector<std::pair<float, id_t>>& results, int* gt, size_t k) {
    std::unordered_set<id_t> gt_set;
    for (size_t i = 0; i < k; ++i) gt_set.insert(gt[i]);
    size_t acc = 0;
    for (const auto& p : results) {
        if (gt_set.count(p.second)) { acc++; gt_set.erase(p.second); }
    }
    return (float)acc / k;
}

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--index_path" && i+1 < argc)   args["index_path"] = argv[++i];
        if (a == "--query_path" && i+1 < argc)    args["query_path"] = argv[++i];
        if (a == "--gt_path" && i+1 < argc)       args["gt_path"] = argv[++i];
        if (a == "--model_path" && i+1 < argc)    args["model_path"] = argv[++i];
        if (a == "--metric" && i+1 < argc)        args["metric"] = argv[++i];
        if (a == "--K" && i+1 < argc)             args["K"] = argv[++i];
        if (a == "--num_queries" && i+1 < argc)   args["num_queries"] = argv[++i];
        if (a == "--output" && i+1 < argc)        args["output"] = argv[++i];
        if (a == "--seed" && i+1 < argc)          args["seed"] = argv[++i];
        if (a == "--max_trees" && i+1 < argc)     args["max_trees"] = argv[++i];
    }

    std::string index_path  = args["index_path"];
    std::string query_path  = args["query_path"];
    std::string gt_path     = args["gt_path"];
    std::string model_path  = args["model_path"];
    std::string metric_str  = args.count("metric") ? args["metric"] : "ip_float";
    size_t k                = args.count("K") ? std::stoul(args["K"]) : 100;
    size_t num_select       = args.count("num_queries") ? std::stoul(args["num_queries"]) : 50;
    std::string output_file = args.count("output") ? args["output"] : "predict_recall.csv";
    unsigned seed           = args.count("seed") ? std::stoul(args["seed"]) : 42;
    size_t max_trees        = args.count("max_trees") ? std::stoul(args["max_trees"]) : 2000;

    // efSearch sweep: 100, 200, 300, ..., 2000
    std::vector<size_t> ef_values;
    for (size_t ef = 100; ef <= 2000; ef += 100) {
        ef_values.push_back(ef);
    }

    if (index_path.empty() || query_path.empty() || gt_path.empty() || model_path.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " --index_path PATH --query_path PATH --gt_path PATH --model_path PATH\n"
                  << "  [--metric ip_float|l2_float] [--K 100]\n"
                  << "  [--num_queries 50] [--output predict_recall.csv] [--seed 42] [--max_trees 2000]\n";
        return 1;
    }

    std::cout << "=== Predict Recall Test (Multi-EF) ===" << std::endl;
    std::cout << "Index:      " << index_path << std::endl;
    std::cout << "Model:      " << model_path << std::endl;
    std::cout << "Queries:    " << query_path << " (select " << num_select << ")" << std::endl;
    std::cout << "GT:         " << gt_path << std::endl;
    std::cout << "K:          " << k << std::endl;
    std::cout << "efSearch:   100, 200, ..., 2000 (" << ef_values.size() << " values)" << std::endl;
    std::cout << "Total rows: " << num_select << " * " << ef_values.size()
              << " = " << num_select * ef_values.size() << std::endl;
    std::cout << "Output:     " << output_file << std::endl;
    std::cout << std::endl;

    // Determine metric
    Metric metric;
    if (metric_str == "ip_float")       metric = IP_float;
    else if (metric_str == "l2_float")  metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    // Load queries
    size_t query_number = 0, query_dim = 0;
    auto query_data = LoadData<float>(query_path, query_number, query_dim);
    std::cout << "Loaded " << query_number << " queries, dim=" << query_dim << std::endl;

    // Load GT
    size_t gt_number = 0, gt_dim = 0;
    auto gt_data = LoadData<int>(gt_path, gt_number, gt_dim);
    std::cout << "Loaded " << gt_number << " GT entries, dim=" << gt_dim << std::endl;

    size_t available = std::min(query_number, gt_number);
    if (num_select > available) num_select = available;

    // Randomly select num_select queries
    std::vector<size_t> all_indices(available);
    std::iota(all_indices.begin(), all_indices.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(all_indices.begin(), all_indices.end(), rng);
    std::vector<size_t> selected(all_indices.begin(), all_indices.begin() + num_select);
    std::sort(selected.begin(), selected.end());
    std::cout << "Selected " << num_select << " queries (seed=" << seed << ")" << std::endl;

    // Load index
    std::cout << "\n=== Loading Index ===" << std::endl;
    HNSW_Ours<float>* index = nullptr;
    try {
        index = new HNSW_Ours<float>(metric, index_path, false);
        std::cout << "Index loaded: n=" << index->n << ", dim=" << index->dim << std::endl;
        if (index->dim != query_dim) {
            std::cerr << "ERROR: Dimension mismatch!\n";
            delete[] query_data; delete[] gt_data; delete index;
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR loading index: " << e.what() << std::endl;
        delete[] query_data; delete[] gt_data;
        return 1;
    }

    // Load GBDT model
    std::cout << "\n=== Loading GBDT Model ===" << std::endl;
    if (!index->loadHardnessPredictor(model_path, max_trees)) {
        std::cerr << "ERROR: Failed to load model: " << model_path << std::endl;
        delete[] query_data; delete[] gt_data; delete index;
        return 1;
    }
    std::cout << "Model loaded successfully." << std::endl;

    // Search and predict: for each efSearch value, test all selected queries
    size_t total_rows = num_select * ef_values.size();
    // Layout: [ef_idx * num_select + query_idx]
    std::vector<float> actual_recalls(total_rows);
    std::vector<float> predicted_recalls(total_rows);

    std::cout << "\n=== Searching & Predicting ===" << std::endl;
    auto t_start = std::chrono::high_resolution_clock::now();

    for (size_t ei = 0; ei < ef_values.size(); ++ei) {
        size_t efs = ef_values[ei];
        std::cout << "  efSearch=" << efs << " ..." << std::flush;

        #pragma omp parallel for schedule(dynamic, 4) num_threads(8)
        for (size_t qi = 0; qi < num_select; ++qi) {
            size_t orig_idx = selected[qi];
            float* query = query_data + orig_idx * query_dim;
            int*   gt    = gt_data + orig_idx * gt_dim;
            size_t ndc   = 0;

            // Search with lightweight metrics
            auto [results, ndc_result, lw_metrics] = index->searchKnnWithLightweightMetrics(
                query, k, efs, ndc, 0.2f);

            // Extract features and predict
            std::vector<float> features = extractHardnessFeatures<float>(
                lw_metrics, ndc, efs, results, k);
            float predicted = index->hardness_predictor_->predict(features);

            size_t row = ei * num_select + qi;
            predicted_recalls[row] = predicted;
            actual_recalls[row] = CalculateRecall(results, gt, k);
        }

        // Per-ef stats
        double ef_avg_actual = 0.0, ef_avg_predicted = 0.0;
        for (size_t qi = 0; qi < num_select; ++qi) {
            size_t row = ei * num_select + qi;
            ef_avg_actual += actual_recalls[row];
            ef_avg_predicted += predicted_recalls[row];
        }
        ef_avg_actual /= num_select;
        ef_avg_predicted /= num_select;
        std::cout << " avg_recall=" << std::fixed << std::setprecision(4) << ef_avg_actual
                  << "  avg_predict=" << std::setprecision(4) << ef_avg_predicted << std::endl;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_start).count() / 1000.0;

    // Overall statistics
    double avg_actual = 0.0, avg_predicted = 0.0;
    for (size_t i = 0; i < total_rows; ++i) {
        avg_actual += actual_recalls[i];
        avg_predicted += predicted_recalls[i];
    }
    avg_actual /= total_rows;
    avg_predicted /= total_rows;

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Total rows:        " << total_rows << std::endl;
    std::cout << "Avg actual recall: " << std::fixed << std::setprecision(6) << avg_actual << std::endl;
    std::cout << "Avg predict score: " << std::fixed << std::setprecision(6) << avg_predicted << std::endl;
    std::cout << "Total time:        " << std::fixed << std::setprecision(2) << total_sec << " sec" << std::endl;

    // Write CSV
    std::ofstream csv(output_file);
    csv << "query_idx,ef_search,predict_recall,actual_recall\n";
    for (size_t ei = 0; ei < ef_values.size(); ++ei) {
        for (size_t qi = 0; qi < num_select; ++qi) {
            size_t row = ei * num_select + qi;
            csv << selected[qi] << ","
                << ef_values[ei] << ","
                << std::fixed << std::setprecision(6)
                << predicted_recalls[row] << ","
                << actual_recalls[row] << "\n";
        }
    }
    csv.close();
    std::cout << "Results saved to: " << output_file << std::endl;

    delete index;
    delete[] query_data;
    delete[] gt_data;
    return 0;
}
