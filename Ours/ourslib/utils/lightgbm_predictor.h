#pragma once

#include <string>
#include <vector>
#include <memory>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstddef>

namespace ours {

/**
 * LightGBM GBDT predictor for deployment and CPU inference only.
 * Supports models from Models/models/gbdt.py (e.g. n_estimators=2000, num_leaves=2048, learning_rate=0.05).
 * No training; load from file and predict only.
 * Optional CPU core limit via setNumThreads() for inference.
 *
 * Load format: .txt only (LightGBM native text format). Joblib (.joblib) is Python pickle and
 * cannot be read by C++; export from Python first:
 *   import joblib; m = joblib.load("model_gbdt.joblib"); m.booster_.save_model("model_gbdt.txt")
 */

// Tree stored in LightGBM-style arrays for cache-friendly traversal
struct LightGBMTree {
    std::vector<int> split_feature;   // [0..num_internal-1]
    std::vector<float> threshold;
    std::vector<int> left_child;     // >=0 internal index, <0 leaf (~idx = leaf_value index)
    std::vector<int> right_child;
    std::vector<float> leaf_value;   // [0..num_leaves-1]

    size_t num_internal() const { return split_feature.size(); }
    bool empty() const { return leaf_value.empty(); }

    // Single-sample prediction (inline-friendly)
    float predict(const float* features, size_t n_features) const {
        if (leaf_value.size() == 1u) return leaf_value[0];
        int node = 0;
        while (node >= 0) {
            int f = split_feature[node];
            if (f < 0 || (size_t)f >= n_features) return 0.0f;
            float v = features[f];
            node = (v <= threshold[node]) ? left_child[node] : right_child[node];
        }
        return leaf_value[~node];
    }

    float predict(const std::vector<float>& features) const {
        return predict(features.data(), features.size());
    }
};

class LightGBMPredictor {
public:
    LightGBMPredictor() : shrinkage_(0.1f), num_trees_(0), max_threads_(0) {}

    // Load model from file (LightGBM native text or legacy 5-column format)
    bool loadFromFile(const std::string& model_path);

    // Optional: limit inference to at most n CPU cores (0 = use default / all)
    void setNumThreads(int n) { max_threads_ = n; }
    int getNumThreads() const { return max_threads_; }

    // Truncate to first n trees (GBDT is additive; first trees contribute most).
    // Useful when the full model is too large for CPU cache (e.g. 2000×2048-leaf = 82MB).
    void setMaxTrees(size_t n) {
        if (n > 0 && n < trees_.size()) {
            trees_.resize(n);
            num_trees_ = n;
            // Log done in loadFromFile caller if needed
        }
    }

    // Single-sample prediction
    float predict(const std::vector<float>& features) const;
    float predict(const float* features, size_t n_features) const;

    // Batch prediction (optional threading when setNumThreads > 0)
    void predictBatch(const std::vector<float>& features_batch, size_t n_features, size_t n_samples,
                      std::vector<float>& out_predictions) const;
    void predictBatch(const float* features_batch, size_t n_features, size_t n_samples,
                      float* out_predictions) const;

    bool isLoaded() const { return !trees_.empty(); }
    size_t numTrees() const { return num_trees_; }
    size_t numFeatures() const { return num_features_; }

private:
    std::vector<LightGBMTree> trees_;
    float shrinkage_;
    size_t num_trees_;
    size_t num_features_{0};
    int max_threads_{0};

    // When legacy parser stops on "Tree=" or "shrinkage=", puts that line into next_line for caller
    bool parseTreeLegacy(std::istream& is, LightGBMTree& tree, std::string* next_line);
    bool parseTreeLightGBM(std::istream& is, LightGBMTree& tree, float& tree_shrinkage);
    bool parseLightGBMArray(const std::string& value, std::vector<int>& out);
    bool parseLightGBMArray(const std::string& value, std::vector<float>& out);
};

} // namespace ours
