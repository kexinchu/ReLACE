/**
 * Partial rebuild batch test: HNSW_Ours + NGFixOptimized.
 * For i=0..9: load pre_index, insert 226800 new vectors, delete 20% ngfix edges on old nodes,
 * run NGFixOptimized with query.train.2M.fbin + train.gt.2M.bin, save to middle_index/partial_rebuild_{IDX}.index.
 */
#include "ourslib/graph/hnsw_ours.h"
#include "tools/data_loader.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <random>
#include <algorithm>
#include <cstring>

using namespace ours;
using namespace ngfixlib;

const size_t BATCH_SIZE = 226800;
const size_t NUM_ROUNDS = 10;
const size_t efC_insert = 500;
const double NGFIX_DELETE_RATIO = 0.20;

// Load a batch of vectors from fbin: batch_idx in [0, NUM_ROUNDS), returns vecdim; caller frees batch_data
float* LoadAdditionalBatch(const std::string& path, size_t batch_idx, size_t& vecdim) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) throw std::runtime_error("Cannot open: " + path);
    uint32_t n, d;
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    vecdim = d;
    size_t offset = (size_t)batch_idx * BATCH_SIZE * d * sizeof(float);
    if ((size_t)batch_idx * BATCH_SIZE + BATCH_SIZE > n)
        throw std::runtime_error("Batch " + std::to_string(batch_idx) + " exceeds " + std::to_string(n) + " vectors");
    fin.seekg(8 + offset);
    float* data = new float[BATCH_SIZE * d];
    fin.read((char*)data, BATCH_SIZE * d * sizeof(float));
    if (!fin) throw std::runtime_error("Failed to read batch from " + path);
    return data;
}


int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--base_index_path"    && i+1 < argc) args["base_index_path"]     = argv[++i];
        if (a == "--additional_path"     && i+1 < argc) args["additional_path"]    = argv[++i];
        if (a == "--train_query_path"    && i+1 < argc) args["train_query_path"]    = argv[++i];
        if (a == "--train_gt_path"       && i+1 < argc) args["train_gt_path"]       = argv[++i];
        if (a == "--output_dir"          && i+1 < argc) args["output_dir"]           = argv[++i];
        if (a == "--metric"              && i+1 < argc) args["metric"]               = argv[++i];
        if (a == "--num_rounds"          && i+1 < argc) args["num_rounds"]           = argv[++i];
    }

    std::string base_index_path  = args["base_index_path"];
    std::string additional_path  = args["additional_path"];
    std::string train_query_path = args["train_query_path"];
    std::string train_gt_path    = args["train_gt_path"];
    std::string output_dir       = args["output_dir"];
    std::string metric_str       = args.count("metric") ? args["metric"] : "ip_float";
    size_t num_rounds            = args.count("num_rounds") ? std::stoul(args["num_rounds"]) : NUM_ROUNDS;

    if (base_index_path.empty() || additional_path.empty() || train_query_path.empty() ||
        train_gt_path.empty() || output_dir.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " --base_index_path PATH --additional_path PATH"
                  << " --train_query_path PATH --train_gt_path PATH --output_dir DIR [--metric ip_float] [--num_rounds 10]\n";
        return 1;
    }

    Metric metric = (metric_str == "ip_float") ? IP_float : L2_float;
    std::string pre_index = base_index_path;

    std::cout << "=== Partial rebuild batch test ===" << std::endl;
    std::cout << "Base index: " << base_index_path << std::endl;
    std::cout << "Additional vectors: " << additional_path << std::endl;
    std::cout << "Train query: " << train_query_path << ", Train GT: " << train_gt_path << std::endl;
    std::cout << "Output dir: " << output_dir << std::endl;
    std::cout << "Batch size: " << BATCH_SIZE << ", Rounds: " << num_rounds << std::endl;

    std::cout << "Loading train queries and GT once (shared across rounds)..." << std::endl;
    size_t train_number = 0, train_dim = 0, train_gt_number = 0, train_gt_dim = 0;
    float* train_query = LoadData<float>(train_query_path, train_number, train_dim);
    int* train_gt = LoadData<int>(train_gt_path, train_gt_number, train_gt_dim);
    size_t num_train = std::min(train_number, train_gt_number);
    size_t k_ngfix = std::min((size_t)100, train_gt_dim);
    std::cout << "  Train queries: " << train_number << ", dim: " << train_dim
              << "; Train GT: " << train_gt_number << " x " << train_gt_dim
              << "; NGFix k=" << k_ngfix << std::endl;

    for (size_t i = 0; i < num_rounds; ++i) {
        size_t IDX = (i + 1) * 30;
        std::cout << "\n========== Round " << i << " IDX=" << IDX << " ==========" << std::endl;

        std::cout << "  Loading index: " << pre_index << std::endl;
        HNSW_Ours<float>* index = new HNSW_Ours<float>(metric, pre_index, false);
        size_t n_before = index->n.load();
        size_t old_node_bound = n_before;
        size_t vecdim = index->dim;

        if (index->max_elements < n_before + BATCH_SIZE) {
            size_t new_max = n_before + BATCH_SIZE + 1000000;
            std::cout << "  Resizing max_elements to " << new_max << std::endl;
            index->resize(new_max);
        }

        std::cout << "  Loading batch " << i << " (" << BATCH_SIZE << " vectors) from additional data..." << std::endl;
        float* batch_data = LoadAdditionalBatch(additional_path, i, vecdim);

        std::cout << "  Inserting " << BATCH_SIZE << " points (ids " << n_before << " .. " << (n_before + BATCH_SIZE - 1) << ")..." << std::endl;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (size_t j = 0; j < BATCH_SIZE; ++j) {
            index->InsertPoint((id_t)(n_before + j), efC_insert, batch_data + j * vecdim);
            if ((j + 1) % 50000 == 0)
                std::cout << "    inserted " << (j + 1) << "/" << BATCH_SIZE << std::endl;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double insert_sec = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "  Insert done in " << insert_sec << " s. n=" << index->n.load() << std::endl;
        delete[] batch_data;

        std::cout << "  Deleting 20% ngfix edges on old nodes (id < " << old_node_bound << ")..." << std::endl;
        size_t modified = index->DeleteRandomFractionOfNgfixEdgesForOldNodes(old_node_bound, NGFIX_DELETE_RATIO, 12345 + (unsigned)i);
        std::cout << "  Deleted 20% ngfix edges on " << modified << " old nodes." << std::endl;

        std::cout << "  Running NGFixOptimized on " << num_train << " queries (Nq=Kh=" << k_ngfix << ")..." << std::endl;
        auto t2 = std::chrono::high_resolution_clock::now();
        for (size_t q = 0; q < num_train; ++q) {
            float* qptr = train_query + q * train_dim;
            int* gptr = train_gt + q * train_gt_dim;
            try {
                index->NGFixOptimized(qptr, gptr, k_ngfix, k_ngfix);
            } catch (...) {}
            if ((q + 1) % 200000 == 0)
                std::cout << "    NGFix " << (q + 1) << "/" << num_train << std::endl;
        }
        auto t3 = std::chrono::high_resolution_clock::now();
        double ngfix_sec = std::chrono::duration<double>(t3 - t2).count();
        std::cout << "  NGFixOptimized done in " << ngfix_sec << " s." << std::endl;

        std::string out_path = output_dir + "/partial_rebuild_" + std::to_string(IDX) + ".index";
        std::cout << "  Saving index to " << out_path << " ..." << std::endl;
        index->StoreIndex(out_path);
        std::cout << "  Saved. n=" << index->n.load() << std::endl;
        delete index;

        pre_index = out_path;
    }

    delete[] train_query;
    delete[] train_gt;
    std::cout << "\n=== All " << num_rounds << " rounds completed. Final index: " << pre_index << " ===" << std::endl;
    return 0;
}
