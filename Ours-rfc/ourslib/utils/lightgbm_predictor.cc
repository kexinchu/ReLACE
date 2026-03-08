#include "lightgbm_predictor.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ours {

static inline void trimLine(std::string& line) {
    auto start = line.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) { line.clear(); return; }
    auto end = line.find_last_not_of(" \t\r\n");
    line = line.substr(start, end == std::string::npos ? std::string::npos : end - start + 1);
}

// Parse "key=value" line; returns true if key found and value written to out_value
static bool parseKeyValue(const std::string& line, const std::string& key, std::string& out_value) {
    if (line.size() < key.size() + 1 || line.compare(0, key.size(), key) != 0 || line[key.size()] != '=')
        return false;
    out_value = line.substr(key.size() + 1);
    trimLine(out_value);
    return true;
}

bool LightGBMPredictor::parseLightGBMArray(const std::string& value, std::vector<int>& out) {
    out.clear();
    std::istringstream iss(value);
    int v;
    while (iss >> v) out.push_back(v);
    return !out.empty();
}

bool LightGBMPredictor::parseLightGBMArray(const std::string& value, std::vector<float>& out) {
    out.clear();
    std::istringstream iss(value);
    float v;
    while (iss >> v) out.push_back(v);
    return !out.empty();
}

// Load one tree in LightGBM native text format (num_leaves= ... split_feature= ... etc.)
bool LightGBMPredictor::parseTreeLightGBM(std::istream& is, LightGBMTree& tree, float& tree_shrinkage) {
    tree = LightGBMTree();
    tree_shrinkage = 1.0f;
    std::string line, val;
    int num_leaves = 0;
    bool have_num_leaves = false;

    while (std::getline(is, line)) {
        trimLine(line);
        if (line.empty()) break;

        if (parseKeyValue(line, "num_leaves", val)) {
            num_leaves = std::stoi(val);
            have_num_leaves = true;
            continue;
        }
        if (parseKeyValue(line, "shrinkage", val)) {
            tree_shrinkage = std::stof(val);
            continue;
        }
        if (parseKeyValue(line, "split_feature", val)) {
            if (!parseLightGBMArray(val, tree.split_feature)) return false;
            continue;
        }
        if (parseKeyValue(line, "threshold", val)) {
            if (!parseLightGBMArray(val, tree.threshold)) return false;
            continue;
        }
        if (parseKeyValue(line, "left_child", val)) {
            if (!parseLightGBMArray(val, tree.left_child)) return false;
            continue;
        }
        if (parseKeyValue(line, "right_child", val)) {
            if (!parseLightGBMArray(val, tree.right_child)) return false;
            continue;
        }
        if (parseKeyValue(line, "leaf_value", val)) {
            if (!parseLightGBMArray(val, tree.leaf_value)) return false;
            continue;
        }
    }

    if (!have_num_leaves || num_leaves < 1) return false;
    size_t num_internal = static_cast<size_t>(num_leaves - 1);
    if (tree.split_feature.size() != num_internal ||
        tree.threshold.size() != num_internal ||
        tree.left_child.size() != num_internal ||
        tree.right_child.size() != num_internal ||
        tree.leaf_value.size() != static_cast<size_t>(num_leaves))
        return false;
    return true;
}

// Legacy format: lines with 5 numbers (split_feature threshold left_child right_child leaf_value)
struct LegacyNode {
    int split_feature, left_child, right_child;
    float threshold, leaf_value;
};
static bool parseLegacyNode(const std::string& line, LegacyNode& node) {
    std::istringstream iss(line);
    float t, lv;
    int sf, lc, rc;
    if (!(iss >> sf >> t >> lc >> rc >> lv)) return false;
    node.split_feature = sf;
    node.threshold = t;
    node.left_child = lc;
    node.right_child = rc;
    node.leaf_value = lv;
    if (sf == -1) { node.left_child = -1; node.right_child = -1; }
    return true;
}

bool LightGBMPredictor::parseTreeLegacy(std::istream& is, LightGBMTree& tree, std::string* next_line) {
    if (next_line) next_line->clear();
    std::vector<LegacyNode> nodes;
    std::string line;
    while (std::getline(is, line)) {
        trimLine(line);
        if (line.empty()) break;
        if (line.find("Tree=") == 0 || line.find("shrinkage=") == 0) {
            if (next_line) *next_line = line;
            break;
        }
        LegacyNode nd;
        if (parseLegacyNode(line, nd)) nodes.push_back(nd);
    }

    if (nodes.empty()) return false;

    // Map legacy node index -> internal index (>=0) or leaf index (~leaf_idx)
    std::vector<int> internal_idx(nodes.size(), -1), leaf_idx(nodes.size(), -1);
    int ni = 0, li = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].split_feature >= 0) internal_idx[i] = ni++;
        else leaf_idx[i] = li++;
    }

    tree.split_feature.clear();
    tree.threshold.clear();
    tree.left_child.clear();
    tree.right_child.clear();
    tree.leaf_value.clear();
    tree.leaf_value.resize(static_cast<size_t>(li), 0.0f);

    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].split_feature < 0) {
            tree.leaf_value[static_cast<size_t>(leaf_idx[i])] = nodes[i].leaf_value;
            continue;
        }
        tree.split_feature.push_back(nodes[i].split_feature);
        tree.threshold.push_back(nodes[i].threshold);
        int l = nodes[i].left_child, r = nodes[i].right_child;
        int ml = (l >= 0 && nodes[static_cast<size_t>(l)].split_feature >= 0) ? internal_idx[static_cast<size_t>(l)] : ~leaf_idx[static_cast<size_t>(l)];
        int mr = (r >= 0 && nodes[static_cast<size_t>(r)].split_feature >= 0) ? internal_idx[static_cast<size_t>(r)] : ~leaf_idx[static_cast<size_t>(r)];
        tree.left_child.push_back(ml);
        tree.right_child.push_back(mr);
    }
    return true;
}

bool LightGBMPredictor::loadFromFile(const std::string& model_path) {
    std::ifstream file(model_path);
    if (!file.is_open()) {
        std::cerr << "Failed to open model file: " << model_path << std::endl;
        return false;
    }

    trees_.clear();
    num_trees_ = 0;
    num_features_ = 0;
    shrinkage_ = 0.05f;

    // Detect format: look for LightGBM native "num_leaves=" (may be after long feature_infos line)
    std::string head(65536, '\0');
    file.read(&head[0], 65536);
    size_t read_len = file.gcount();
    head.resize(static_cast<size_t>(read_len));
    bool use_lgb_native = (head.find("num_leaves=") != std::string::npos);
    file.clear();
    file.seekg(0);

    std::string line;
    if (use_lgb_native) {
        while (std::getline(file, line)) {
            trimLine(line);
            if (line.empty()) continue;
            if (line.find("Tree=") == 0) {
                if (!std::getline(file, line)) continue;
                trimLine(line);
                if (line.empty()) continue;
            }
            if (line.find("num_leaves=") == 0) {
                std::string block = line + "\n";
                while (std::getline(file, line)) {
                    trimLine(line);
                    if (line.empty()) break;
                    block += line + "\n";
                }
                std::istringstream block_stream(block);
                LightGBMTree tree;
                float tree_shrinkage;
                if (parseTreeLightGBM(block_stream, tree, tree_shrinkage)) {
                    trees_.push_back(std::move(tree));
                    if (num_trees_ == 0 && !trees_.back().split_feature.empty()) {
                        int max_f = 0;
                        for (int f : trees_.back().split_feature) if (f > max_f) max_f = f;
                        num_features_ = static_cast<size_t>(max_f + 1);
                    }
                    num_trees_++;
                }
                continue;
            }
            if (line.find("learning_rate=") == 0) {
                std::string v = line.substr(14);
                trimLine(v);
                if (!v.empty()) shrinkage_ = std::stof(v);
            }
        }
        if (trees_.empty()) {
            file.clear();
            file.seekg(0);
            while (std::getline(file, line)) {
                trimLine(line);
                if (line.find("num_leaves=") != 0) continue;
                std::string block = line + "\n";
                while (std::getline(file, line)) {
                    trimLine(line);
                    if (line.empty()) break;
                    block += line + "\n";
                }
                std::istringstream block_stream(block);
                LightGBMTree tree;
                float tree_shrinkage;
                if (parseTreeLightGBM(block_stream, tree, tree_shrinkage)) {
                    trees_.push_back(std::move(tree));
                    if (num_trees_ == 0 && !trees_.back().split_feature.empty()) {
                        int max_f = 0;
                        for (int f : trees_.back().split_feature) if (f > max_f) max_f = f;
                        num_features_ = static_cast<size_t>(max_f + 1);
                    }
                    num_trees_++;
                }
            }
        }
    } else {
        // Legacy: Tree= then 5-column node lines
        bool in_tree = false;
        LightGBMTree current_tree;
        std::string next_line;
        while (std::getline(file, line)) {
            if (!next_line.empty()) { line = std::move(next_line); next_line.clear(); }
            trimLine(line);
            if (line.empty()) continue;
            if (line.find("shrinkage=") == 0) {
                shrinkage_ = std::stof(line.substr(10));
                continue;
            }
            if (line.find("Tree=") == 0) {
                if (in_tree && !current_tree.leaf_value.empty()) {
                    trees_.push_back(std::move(current_tree));
                    num_trees_++;
                }
                in_tree = true;
                if (!parseTreeLegacy(file, current_tree, &next_line)) current_tree = LightGBMTree();
                else {
                    if (num_trees_ == 0 && !current_tree.split_feature.empty()) {
                        int max_f = 0;
                        for (int f : current_tree.split_feature) if (f > max_f) max_f = f;
                        num_features_ = static_cast<size_t>(max_f + 1);
                    }
                }
                continue;
            }
        }
        if (in_tree && !current_tree.leaf_value.empty()) {
            trees_.push_back(std::move(current_tree));
            num_trees_++;
        }
    }

    file.close();
    if (trees_.empty()) {
        std::cerr << "No trees found in model file" << std::endl;
        return false;
    }
    num_trees_ = trees_.size();
    std::cout << "Loaded LightGBM model: " << num_trees_ << " trees, shrinkage=" << shrinkage_
              << ", num_features=" << num_features_ << std::endl;
    return true;
}

float LightGBMPredictor::predict(const std::vector<float>& features) const {
    return predict(features.data(), features.size());
}

float LightGBMPredictor::predict(const float* features, size_t n_features) const {
    if (trees_.empty()) return 0.0f;
    float sum = 0.0f;
    for (const auto& tree : trees_)
        sum += tree.predict(features, n_features);
    sum *= shrinkage_;
    return std::max(0.0f, std::min(1.0f, sum));
}

void LightGBMPredictor::predictBatch(const std::vector<float>& features_batch, size_t n_features, size_t n_samples,
                                     std::vector<float>& out_predictions) const {
    out_predictions.resize(n_samples);
    predictBatch(features_batch.data(), n_features, n_samples, out_predictions.data());
}

void LightGBMPredictor::predictBatch(const float* features_batch, size_t n_features, size_t n_samples,
                                     float* out_predictions) const {
    if (trees_.empty()) return;
#ifdef _OPENMP
    int nthreads = (max_threads_ > 0) ? max_threads_ : omp_get_max_threads();
    if (n_samples >= 4 && nthreads > 1) {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (size_t i = 0; i < n_samples; ++i) {
            float sum = 0.0f;
            for (const auto& tree : trees_)
                sum += tree.predict(features_batch + i * n_features, n_features);
            out_predictions[i] = std::max(0.0f, std::min(1.0f, sum * shrinkage_));
        }
    } else
#endif
    {
        for (size_t i = 0; i < n_samples; ++i)
            out_predictions[i] = predict(features_batch + i * n_features, n_features);
    }
}

} // namespace ours
