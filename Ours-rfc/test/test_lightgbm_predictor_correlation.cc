/**
 * Test C++ LightGBM predictor: load .bin features, load .txt model,
 * select 400 rows from test set, predict, compute correlation (same logic as
 * Models/scripts/test_models_accuracy.py).
 *
 * Model must be .txt (export from joblib in Python):
 *   joblib.load("model_gbdt.joblib").booster_.save_model("model_gbdt.txt")
 */

#include "ourslib/utils/lightgbm_predictor.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

// Paths relative to Ours/build/test/ (repo root = ../../../)
const char* DEFAULT_BIN = "../../../data/Text2Image10M/hardness_features_2000q.bin";
const char* DEFAULT_MODEL = "../../../Models/model_path/t2i-10M-v4/model_gbdt.txt";
constexpr size_t N_QUERIES = 400;
constexpr double TEST_RATIO = 0.2;
constexpr unsigned SEED = 42;

bool load_hardness_bin(const std::string& path,
                       std::vector<std::vector<float>>& features,
                       std::vector<float>& targets,
                       std::vector<float>& recalls) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t n_samples = 0, n_features = 0;
    f.read(reinterpret_cast<char*>(&n_samples), sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(&n_features), sizeof(uint64_t));
    if (!f || n_samples == 0 || n_features == 0) return false;
    features.resize(n_samples);
    for (uint64_t i = 0; i < n_samples; ++i) {
        features[i].resize(n_features);
        f.read(reinterpret_cast<char*>(features[i].data()), n_features * sizeof(float));
    }
    targets.resize(n_samples);
    recalls.resize(n_samples);
    f.read(reinterpret_cast<char*>(targets.data()), n_samples * sizeof(float));
    f.read(reinterpret_cast<char*>(recalls.data()), n_samples * sizeof(float));
    return static_cast<bool>(f);
}

void train_test_split(const std::vector<std::vector<float>>& features,
                      const std::vector<float>& targets,
                      const std::vector<float>& recalls,
                      double test_ratio,
                      unsigned seed,
                      std::vector<std::vector<float>>& X_test,
                      std::vector<float>& recalls_test) {
    size_t n = features.size();
    size_t n_test = static_cast<size_t>(n * test_ratio);
    if (n_test == 0) n_test = 1;
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(idx.begin(), idx.end(), rng);
    X_test.clear();
    recalls_test.clear();
    for (size_t i = n - n_test; i < n; ++i) {
        X_test.push_back(features[idx[i]]);
        recalls_test.push_back(recalls[idx[i]]);
    }
}

void select_n(const std::vector<std::vector<float>>& X_test,
              const std::vector<float>& recalls_test,
              size_t n_sel,
              unsigned seed,
              std::vector<std::vector<float>>& X_sel,
              std::vector<float>& recalls_sel) {
    size_t n = X_test.size();
    n_sel = std::min(n_sel, n);
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(idx.begin(), idx.end(), rng);
    X_sel.clear();
    recalls_sel.clear();
    for (size_t i = 0; i < n_sel; ++i) {
        X_sel.push_back(X_test[idx[i]]);
        recalls_sel.push_back(recalls_test[idx[i]]);
    }
}

void correlation_mse_mae(const std::vector<float>& pred,
                         const std::vector<float>& actual,
                         double& corr,
                         double& mse,
                         double& mae) {
    size_t n = pred.size();
    if (n == 0) { corr = 0; mse = 0; mae = 0; return; }
    double sum_p = 0, sum_a = 0;
    for (size_t i = 0; i < n; ++i) {
        sum_p += pred[i];
        sum_a += actual[i];
    }
    double mean_p = sum_p / n, mean_a = sum_a / n;
    double var_p = 0, var_a = 0, cov = 0;
    mse = 0;
    mae = 0;
    for (size_t i = 0; i < n; ++i) {
        double dp = pred[i] - mean_p, da = actual[i] - mean_a;
        var_p += dp * dp;
        var_a += da * da;
        cov += dp * da;
        double err = pred[i] - actual[i];
        mse += err * err;
        mae += std::fabs(err);
    }
    mse /= n;
    mae /= n;
    double sd_p = std::sqrt(var_p);
    double sd_a = std::sqrt(var_a);
    if (sd_p > 1e-12 && sd_a > 1e-12)
        corr = cov / (sd_p * sd_a);
    else
        corr = 0;
}

// Percentile from sorted latencies (0-based, 100 samples: P55≈idx 54, P95≈94, P99≈98)
double percentile(std::vector<double>& sorted, int p) {
    if (sorted.empty()) return 0;
    size_t idx = static_cast<size_t>(std::round((p / 100.0) * (sorted.size() - 1)));
    if (idx >= sorted.size()) idx = sorted.size() - 1;
    return sorted[idx];
}

constexpr int LATENCY_RUNS = 100;
constexpr size_t BATCH_SIZES[] = {1, 2, 4, 8, 16, 32, 64, 128, 256};
constexpr size_t NUM_BATCH_SIZES = sizeof(BATCH_SIZES) / sizeof(BATCH_SIZES[0]);

}  // namespace

int main(int argc, char** argv) {
    std::string bin_path = (argc > 1) ? argv[1] : DEFAULT_BIN;
    std::string model_path = (argc > 2) ? argv[2] : DEFAULT_MODEL;

    std::cout << "Loading data from " << bin_path << " ..." << std::endl;
    std::vector<std::vector<float>> features;
    std::vector<float> targets, recalls;
    if (!load_hardness_bin(bin_path, features, targets, recalls)) {
        std::cerr << "Failed to load .bin file." << std::endl;
        return 1;
    }
    std::cout << "  Samples: " << features.size() << ", Features: " << features[0].size() << std::endl;

    std::vector<std::vector<float>> X_test, X_sel;
    std::vector<float> recalls_test, recalls_sel;
    train_test_split(features, targets, recalls, TEST_RATIO, SEED, X_test, recalls_test);
    select_n(X_test, recalls_test, N_QUERIES, SEED + 1, X_sel, recalls_sel);
    std::cout << "  Selected " << X_sel.size() << " queries from test set." << std::endl;

    std::cout << "Loading model from " << model_path << " ..." << std::endl;
    ours::LightGBMPredictor predictor;
    if (!predictor.loadFromFile(model_path)) {
        std::cerr << "Failed to load model." << std::endl;
        return 1;
    }
    std::cout << "  Trees: " << predictor.numTrees() << ", Features: " << predictor.numFeatures() << std::endl;

    // Single CPU core for latency tests
    predictor.setNumThreads(1);

    // --- Correlation test first (400 queries) ---
    std::vector<float> pred(X_sel.size());
    for (size_t i = 0; i < X_sel.size(); ++i)
        pred[i] = predictor.predict(X_sel[i]);

    double corr, mse, mae;
    correlation_mse_mae(pred, recalls_sel, corr, mse, mae);

    std::cout << "\n=== C++ LightGBM predictor correlation test (400 queries) ===" << std::endl;
    std::cout << "  N queries:     " << X_sel.size() << std::endl;
    std::cout << "  Correlation:   " << std::fixed << std::setprecision(6) << corr << std::endl;
    std::cout << "  MSE:           " << mse << std::endl;
    std::cout << "  MAE:           " << mae << std::endl;
    std::cout << std::endl;

    // --- Latency test: same test batch (first batch_size queries), 100 runs per batch_size ---
    size_t n_features = predictor.numFeatures();
    const size_t max_batch = 256u;
    // Flatten first max_batch samples for predictBatch (row-major)
    std::vector<float> flat_batch(max_batch * n_features);
    for (size_t i = 0; i < max_batch && i < X_sel.size(); ++i)
        for (size_t j = 0; j < n_features; ++j)
            flat_batch[i * n_features + j] = X_sel[i][j];

    std::vector<float> out_preds(max_batch);

    std::cout << "=== Latency vs batch_size (single CPU core, 100 runs per size) ===" << std::endl;
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  batch_size   mean_ms   P55_ms   P95_ms   P99_ms" << std::endl;
    std::cout << "  ----------   -------   ------   ------   ------" << std::endl;

    for (size_t bi = 0; bi < NUM_BATCH_SIZES; ++bi) {
        size_t batch_size = BATCH_SIZES[bi];
        if (batch_size > X_sel.size()) continue;

        std::vector<double> latencies_ms;
        latencies_ms.reserve(LATENCY_RUNS);

        for (int r = 0; r < LATENCY_RUNS; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            if (batch_size == 1) {
                (void)predictor.predict(flat_batch.data(), n_features);
            } else {
                predictor.predictBatch(flat_batch.data(), n_features, batch_size, out_preds.data());
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = 1e-6 * std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            latencies_ms.push_back(ms);
        }

        std::sort(latencies_ms.begin(), latencies_ms.end());
        double mean_ms = 0;
        for (double x : latencies_ms) mean_ms += x;
        mean_ms /= latencies_ms.size();
        double p55 = percentile(latencies_ms, 55);
        double p95 = percentile(latencies_ms, 95);
        double p99 = percentile(latencies_ms, 99);

        std::cout << "  " << std::setw(10) << batch_size << "   "
                  << std::setw(7) << mean_ms << "   "
                  << std::setw(6) << p55 << "   "
                  << std::setw(6) << p95 << "   "
                  << std::setw(6) << p99 << std::endl;
    }
    std::cout << std::endl;
    return 0;
}
