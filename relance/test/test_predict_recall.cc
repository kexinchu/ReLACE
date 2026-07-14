/**
 * Test predict recall: two modes
 *
 * Mode A – random (default):
 *   Randomly selects --num_queries queries from the query file, sweeps
 *   efSearch 100→2000 (step 100), producing num_queries*20 rows per index.
 *
 * Mode B – query list (--query_list PATH):
 *   Loads a CSV of {query_id, ef_search} pairs (e.g. exported by
 *   export_test_query_list.py) and evaluates exactly those combinations.
 *   Uses seekg-based selective reading so the query/GT files are never
 *   loaded entirely into memory (safe for multi-GB files).
 *
 * Output CSV: query_idx, ef_search, predict_recall, actual_recall
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
#include <random>
#include <numeric>
#include <stdexcept>

using namespace ours;

// ─── helpers ──────────────────────────────────────────────────────────────────

float CalculateRecall(const std::vector<std::pair<float, id_t>>& results,
                      const int* gt, size_t k) {
    std::unordered_set<id_t> gt_set;
    for (size_t i = 0; i < k; ++i) gt_set.insert(gt[i]);
    size_t acc = 0;
    for (const auto& p : results) {
        if (gt_set.count(p.second)) { acc++; gt_set.erase(p.second); }
    }
    return static_cast<float>(acc) / k;
}

// Read one row from an open fbin/ibin file (header already consumed).
// offset_bytes = 8 (header) + row_idx * d * sizeof(T)
template<typename T>
std::vector<T> readRow(std::ifstream& fin, size_t row_idx, size_t d) {
    fin.seekg(static_cast<std::streamoff>(8LL + static_cast<long long>(row_idx) * d * sizeof(T)));
    std::vector<T> row(d);
    fin.read(reinterpret_cast<char*>(row.data()), d * sizeof(T));
    if (!fin) throw std::runtime_error("readRow: read failed at row " + std::to_string(row_idx));
    return row;
}

// Peek at the (n, d) header of an fbin/ibin file without loading data.
std::pair<uint32_t,uint32_t> peekHeader(const std::string& path) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) throw std::runtime_error("Cannot open: " + path);
    uint32_t n = 0, d = 0;
    fin.read(reinterpret_cast<char*>(&n), 4);
    fin.read(reinterpret_cast<char*>(&d), 4);
    return {n, d};
}

struct QueryPair {
    size_t query_id;
    size_t ef_search;
};

std::vector<QueryPair> loadQueryList(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Cannot open query list: " + path);
    std::vector<QueryPair> pairs;
    std::string line;
    std::getline(fin, line);  // skip header
    while (std::getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        std::string a, b;
        std::getline(ss, a, ',');
        std::getline(ss, b, ',');
        pairs.push_back({std::stoull(a), std::stoull(b)});
    }
    return pairs;
}

// ─── main ─────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--index_path"  && i+1 < argc) args["index_path"]  = argv[++i];
        if (a == "--query_path"  && i+1 < argc) args["query_path"]  = argv[++i];
        if (a == "--gt_path"     && i+1 < argc) args["gt_path"]     = argv[++i];
        if (a == "--model_path"  && i+1 < argc) args["model_path"]  = argv[++i];
        if (a == "--metric"      && i+1 < argc) args["metric"]      = argv[++i];
        if (a == "--K"           && i+1 < argc) args["K"]           = argv[++i];
        if (a == "--num_queries" && i+1 < argc) args["num_queries"] = argv[++i];
        if (a == "--output"      && i+1 < argc) args["output"]      = argv[++i];
        if (a == "--seed"        && i+1 < argc) args["seed"]        = argv[++i];
        if (a == "--max_trees"   && i+1 < argc) args["max_trees"]   = argv[++i];
        if (a == "--query_list"  && i+1 < argc) args["query_list"]  = argv[++i];
    }

    const std::string index_path  = args["index_path"];
    const std::string query_path  = args["query_path"];
    const std::string gt_path     = args["gt_path"];
    const std::string model_path  = args["model_path"];
    const std::string metric_str  = args.count("metric")   ? args["metric"]   : "ip_float";
    const size_t k                = args.count("K")        ? std::stoul(args["K"]) : 100;
    const size_t num_select       = args.count("num_queries") ? std::stoul(args["num_queries"]) : 50;
    const std::string output_file = args.count("output")   ? args["output"]   : "predict_recall.csv";
    const unsigned seed           = args.count("seed")     ? std::stoul(args["seed"]) : 42;
    const size_t max_trees        = args.count("max_trees")? std::stoul(args["max_trees"]) : 2000;
    const bool use_query_list     = args.count("query_list") > 0;

    if (index_path.empty() || query_path.empty() || gt_path.empty() || model_path.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " --index_path PATH --query_path PATH --gt_path PATH --model_path PATH\n"
                  << "  [--metric ip_float|l2_float] [--K 100]\n"
                  << "  [--num_queries 50] [--output predict_recall.csv] [--seed 42] [--max_trees 2000]\n"
                  << "  [--query_list PATH]   # CSV with header query_id,ef_search\n";
        return 1;
    }

    Metric metric;
    if      (metric_str == "ip_float") metric = IP_float;
    else if (metric_str == "l2_float") metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    // ── Load index ────────────────────────────────────────────────────────────
    std::cout << "=== Loading Index ===" << std::endl;
    HNSW_Ours<float>* index = nullptr;
    try {
        index = new HNSW_Ours<float>(metric, index_path, false);
        std::cout << "Index loaded: n=" << index->n << ", dim=" << index->dim << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "ERROR loading index: " << e.what() << std::endl;
        return 1;
    }

    // ── Load GBDT model ───────────────────────────────────────────────────────
    std::cout << "\n=== Loading GBDT Model ===" << std::endl;
    if (!index->loadHardnessPredictor(model_path, max_trees)) {
        std::cerr << "ERROR: Failed to load model: " << model_path << std::endl;
        delete index;
        return 1;
    }
    std::cout << "Model loaded (max_trees=" << max_trees << ")" << std::endl;

    // ═════════════════════════════════════════════════════════════════════════
    // MODE B – query list
    // ═════════════════════════════════════════════════════════════════════════
    if (use_query_list) {
        const std::string list_path = args["query_list"];
        std::cout << "\n=== Mode: Query List ===" << std::endl;
        std::cout << "Query list: " << list_path << std::endl;

        std::vector<QueryPair> pairs;
        try {
            pairs = loadQueryList(list_path);
        } catch (const std::exception& e) {
            std::cerr << "ERROR: " << e.what() << std::endl;
            delete index; return 1;
        }
        std::cout << "Loaded " << pairs.size() << " {query_id, ef_search} pairs" << std::endl;

        // Peek query/GT file headers (no full load)
        auto [qn, qd] = peekHeader(query_path);
        auto [gn, gd] = peekHeader(gt_path);
        std::cout << "Query file: n=" << qn << ", dim=" << qd << std::endl;
        std::cout << "GT file:    n=" << gn << ", dim=" << gd << std::endl;

        if (index->dim != qd) {
            std::cerr << "ERROR: Dimension mismatch (index=" << index->dim
                      << ", query=" << qd << ")\n";
            delete index; return 1;
        }

        // Open files for seekg-based row access
        std::ifstream qfin(query_path, std::ios::binary);
        std::ifstream gfin(gt_path,    std::ios::binary);
        if (!qfin || !gfin) {
            std::cerr << "ERROR: Cannot open query or GT file.\n";
            delete index; return 1;
        }
        // consume headers (already peeked above)
        { uint32_t tmp; qfin.read((char*)&tmp,4); qfin.read((char*)&tmp,4); }
        { uint32_t tmp; gfin.read((char*)&tmp,4); gfin.read((char*)&tmp,4); }

        // Sort pairs by query_id for cache-friendly seeks
        std::sort(pairs.begin(), pairs.end(), [](const QueryPair& a, const QueryPair& b){
            return a.query_id < b.query_id || (a.query_id == b.query_id && a.ef_search < b.ef_search);
        });

        std::cout << "\n=== Searching & Predicting ===" << std::endl;
        auto t_start = std::chrono::high_resolution_clock::now();

        std::ofstream csv(output_file);
        csv << "query_idx,ef_search,predict_recall,actual_recall\n";

        double sum_actual = 0.0, sum_predicted = 0.0;
        size_t processed = 0;

        for (const auto& p : pairs) {
            if (p.query_id >= qn || p.query_id >= gn) {
                std::cerr << "WARNING: query_id=" << p.query_id << " out of range, skipped.\n";
                continue;
            }

            std::vector<float> qvec;
            std::vector<int>   gtvec;
            try {
                qvec  = readRow<float>(qfin, p.query_id, qd);
                gtvec = readRow<int>  (gfin, p.query_id, gd);
            } catch (const std::exception& e) {
                std::cerr << "ERROR reading row " << p.query_id << ": " << e.what() << "\n";
                continue;
            }

            size_t ndc = 0;
            auto [results, ndc_result, lw_metrics] =
                index->searchKnnWithLightweightMetrics(qvec.data(), k, p.ef_search, ndc, 0.2f);

            std::vector<float> feats = extractHardnessFeatures<float>(
                lw_metrics, ndc, p.ef_search, results, k);
            float predicted = index->hardness_predictor_->predict(feats);
            float actual    = CalculateRecall(results, gtvec.data(), k);

            csv << p.query_id << ","
                << p.ef_search << ","
                << std::fixed << std::setprecision(6)
                << predicted << ","
                << actual << "\n";

            sum_predicted += predicted;
            sum_actual    += actual;
            ++processed;

            if (processed % 100 == 0) {
                std::cout << "  processed " << processed << "/" << pairs.size()
                          << "  avg_actual=" << std::fixed << std::setprecision(4)
                          << sum_actual / processed
                          << "  avg_predict=" << sum_predicted / processed
                          << std::endl;
            }
        }

        auto t_end = std::chrono::high_resolution_clock::now();
        double total_sec = std::chrono::duration_cast<std::chrono::milliseconds>(
            t_end - t_start).count() / 1000.0;

        std::cout << "\n=== Results ===" << std::endl;
        std::cout << "Processed rows:    " << processed << std::endl;
        std::cout << "Avg actual recall: " << std::fixed << std::setprecision(6)
                  << (processed ? sum_actual / processed : 0.0) << std::endl;
        std::cout << "Avg predict score: " << std::fixed << std::setprecision(6)
                  << (processed ? sum_predicted / processed : 0.0) << std::endl;
        std::cout << "Total time:        " << std::fixed << std::setprecision(2)
                  << total_sec << " sec" << std::endl;
        std::cout << "Results saved to:  " << output_file << std::endl;

        delete index;
        return 0;
    }

    // ═════════════════════════════════════════════════════════════════════════
    // MODE A – random query selection + full ef sweep (original behaviour)
    // ═════════════════════════════════════════════════════════════════════════

    // efSearch sweep: 100, 200, 300, ..., 2000
    std::vector<size_t> ef_values;
    for (size_t ef = 100; ef <= 2000; ef += 100) ef_values.push_back(ef);

    std::cout << "=== Predict Recall Test (Multi-EF, random mode) ===" << std::endl;
    std::cout << "Index:      " << index_path << std::endl;
    std::cout << "Model:      " << model_path << std::endl;
    std::cout << "Queries:    " << query_path << " (select " << num_select << ")" << std::endl;
    std::cout << "GT:         " << gt_path << std::endl;
    std::cout << "K:          " << k << std::endl;
    std::cout << "efSearch:   100, 200, ..., 2000 (" << ef_values.size() << " values)" << std::endl;
    std::cout << "Total rows: " << num_select << " * " << ef_values.size()
              << " = " << num_select * ef_values.size() << std::endl;
    std::cout << "Output:     " << output_file << std::endl << std::endl;

    // Load queries + GT entirely (only safe for small files)
    size_t query_number = 0, query_dim = 0;
    auto query_data = LoadData<float>(query_path, query_number, query_dim);
    size_t gt_number = 0, gt_dim = 0;
    auto gt_data = LoadData<int>(gt_path, gt_number, gt_dim);

    if (index->dim != query_dim) {
        std::cerr << "ERROR: Dimension mismatch!\n";
        delete[] query_data; delete[] gt_data; delete index;
        return 1;
    }

    size_t available = std::min(query_number, gt_number);
    size_t n_select  = std::min(num_select, available);

    std::vector<size_t> all_indices(available);
    std::iota(all_indices.begin(), all_indices.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(all_indices.begin(), all_indices.end(), rng);
    std::vector<size_t> selected(all_indices.begin(), all_indices.begin() + n_select);
    std::sort(selected.begin(), selected.end());
    std::cout << "Selected " << n_select << " queries (seed=" << seed << ")" << std::endl;

    size_t total_rows = n_select * ef_values.size();
    std::vector<float> actual_recalls(total_rows);
    std::vector<float> predicted_recalls(total_rows);

    std::cout << "\n=== Searching & Predicting ===" << std::endl;
    auto t_start = std::chrono::high_resolution_clock::now();

    for (size_t ei = 0; ei < ef_values.size(); ++ei) {
        size_t efs = ef_values[ei];
        std::cout << "  efSearch=" << efs << " ..." << std::flush;

        #pragma omp parallel for schedule(dynamic, 4) num_threads(8)
        for (size_t qi = 0; qi < n_select; ++qi) {
            size_t orig_idx = selected[qi];
            float* query = query_data + orig_idx * query_dim;
            int*   gt    = gt_data    + orig_idx * gt_dim;
            size_t ndc = 0;

            auto [results, ndc_result, lw_metrics] =
                index->searchKnnWithLightweightMetrics(query, k, efs, ndc, 0.2f);

            std::vector<float> feats = extractHardnessFeatures<float>(
                lw_metrics, ndc, efs, results, k);
            float predicted = index->hardness_predictor_->predict(feats);

            size_t row = ei * n_select + qi;
            predicted_recalls[row] = predicted;
            actual_recalls[row]    = CalculateRecall(results, gt, k);
        }

        double ef_avg_actual = 0.0, ef_avg_predicted = 0.0;
        for (size_t qi = 0; qi < n_select; ++qi) {
            size_t row = ei * n_select + qi;
            ef_avg_actual    += actual_recalls[row];
            ef_avg_predicted += predicted_recalls[row];
        }
        ef_avg_actual    /= n_select;
        ef_avg_predicted /= n_select;
        std::cout << " avg_recall=" << std::fixed << std::setprecision(4) << ef_avg_actual
                  << "  avg_predict=" << std::setprecision(4) << ef_avg_predicted << std::endl;
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double total_sec = std::chrono::duration_cast<std::chrono::milliseconds>(
        t_end - t_start).count() / 1000.0;

    double avg_actual = 0.0, avg_predicted = 0.0;
    for (size_t i = 0; i < total_rows; ++i) {
        avg_actual    += actual_recalls[i];
        avg_predicted += predicted_recalls[i];
    }
    avg_actual    /= total_rows;
    avg_predicted /= total_rows;

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Total rows:        " << total_rows << std::endl;
    std::cout << "Avg actual recall: " << std::fixed << std::setprecision(6) << avg_actual    << std::endl;
    std::cout << "Avg predict score: " << std::fixed << std::setprecision(6) << avg_predicted << std::endl;
    std::cout << "Total time:        " << std::fixed << std::setprecision(2) << total_sec << " sec" << std::endl;

    std::ofstream csv(output_file);
    csv << "query_idx,ef_search,predict_recall,actual_recall\n";
    for (size_t ei = 0; ei < ef_values.size(); ++ei) {
        for (size_t qi = 0; qi < n_select; ++qi) {
            size_t row = ei * n_select + qi;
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
