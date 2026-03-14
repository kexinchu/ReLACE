/**
 * Convert an hnswlib format index (with optional "IHNf" magic header) to HNSW_Ours format.
 * Reads vectors and level-0 neighbors from hnswlib, builds HNSW_Ours index.
 */
#include "ourslib/graph/hnsw_ours.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cstring>
#include <unordered_map>

using namespace ours;

// Minimal hnswlib reader (level-0 only)
struct HnswlibIndex {
    size_t offsetLevel0_;
    size_t max_elements_;
    size_t cur_element_count;
    size_t size_data_per_element_;
    size_t label_offset_;
    size_t offsetData_;
    int maxlevel_;
    unsigned int enterpoint_node_;
    size_t maxM_;
    size_t maxM0_;
    size_t M_;
    double mult_;
    size_t ef_construction_;
    char* data_level0_memory_;

    size_t dim;
    size_t data_size;

    ~HnswlibIndex() { if (data_level0_memory_) free(data_level0_memory_); }

    float* getDataByInternalId(size_t id) const {
        return (float*)(data_level0_memory_ + id * size_data_per_element_ + offsetData_);
    }

    // Level-0 link list: first uint32 is count, then neighbor IDs
    uint32_t* get_linklist0(size_t id) const {
        return (uint32_t*)(data_level0_memory_ + id * size_data_per_element_ + offsetLevel0_);
    }

    size_t getListCount(size_t id) const {
        // linklistsizeint is unsigned short (2 bytes) in hnswlib
        unsigned short* ptr = (unsigned short*)(data_level0_memory_ + id * size_data_per_element_ + offsetLevel0_);
        return *ptr;
    }

    uint32_t* getNeighborList(size_t id) const {
        // After the 4-byte count header (linklistsizeint padded to 4 bytes)
        return (uint32_t*)(data_level0_memory_ + id * size_data_per_element_ + offsetLevel0_) + 1;
    }

    bool load(const std::string& path) {
        std::ifstream input(path, std::ios::binary);
        if (!input.is_open()) {
            std::cerr << "Cannot open file: " << path << std::endl;
            return false;
        }

        // Check for "IHNf" magic header
        char magic[4];
        input.read(magic, 4);
        if (memcmp(magic, "IHNf", 4) == 0) {
            std::cout << "Detected IHNf magic header, skipping 4 bytes" << std::endl;
            // Stay at offset 4
        } else {
            // No magic, rewind
            input.seekg(0, input.beg);
        }

        // Read hnswlib header
        input.read((char*)&offsetLevel0_, sizeof(offsetLevel0_));
        input.read((char*)&max_elements_, sizeof(max_elements_));
        input.read((char*)&cur_element_count, sizeof(cur_element_count));
        input.read((char*)&size_data_per_element_, sizeof(size_data_per_element_));
        input.read((char*)&label_offset_, sizeof(label_offset_));
        input.read((char*)&offsetData_, sizeof(offsetData_));
        input.read((char*)&maxlevel_, sizeof(maxlevel_));
        input.read((char*)&enterpoint_node_, sizeof(enterpoint_node_));
        input.read((char*)&maxM_, sizeof(maxM_));
        input.read((char*)&maxM0_, sizeof(maxM0_));
        input.read((char*)&M_, sizeof(M_));
        input.read((char*)&mult_, sizeof(mult_));
        input.read((char*)&ef_construction_, sizeof(ef_construction_));

        std::cout << "hnswlib index metadata:" << std::endl;
        std::cout << "  offsetLevel0_: " << offsetLevel0_ << std::endl;
        std::cout << "  max_elements_: " << max_elements_ << std::endl;
        std::cout << "  cur_element_count: " << cur_element_count << std::endl;
        std::cout << "  size_data_per_element_: " << size_data_per_element_ << std::endl;
        std::cout << "  label_offset_: " << label_offset_ << std::endl;
        std::cout << "  offsetData_: " << offsetData_ << std::endl;
        std::cout << "  maxlevel_: " << maxlevel_ << std::endl;
        std::cout << "  enterpoint_node_: " << enterpoint_node_ << std::endl;
        std::cout << "  maxM_: " << maxM_ << std::endl;
        std::cout << "  maxM0_: " << maxM0_ << std::endl;
        std::cout << "  M_: " << M_ << std::endl;
        std::cout << "  mult_: " << mult_ << std::endl;
        std::cout << "  ef_construction_: " << ef_construction_ << std::endl;

        // Sanity checks
        if (M_ > 256 || maxM0_ > 512 || cur_element_count > 100000000) {
            std::cerr << "ERROR: Metadata looks invalid. Format might be different." << std::endl;
            return false;
        }

        // Compute dim: data region = size_data_per_element_ - links - label
        size_t link_size = maxM0_ * sizeof(uint32_t) + sizeof(uint32_t); // linklistsizeint=4
        size_t label_size = sizeof(size_t); // labeltype = size_t = 8
        data_size = size_data_per_element_ - link_size - label_size;
        dim = data_size / sizeof(float);
        std::cout << "  Computed dim: " << dim << std::endl;
        std::cout << "  link_size: " << link_size << std::endl;

        // Read level-0 data
        data_level0_memory_ = (char*)malloc(cur_element_count * size_data_per_element_);
        if (!data_level0_memory_) {
            std::cerr << "ERROR: Cannot allocate memory for level-0 data" << std::endl;
            return false;
        }
        input.read(data_level0_memory_, cur_element_count * size_data_per_element_);

        std::cout << "Loaded " << cur_element_count << " elements" << std::endl;

        // Verify: print first node's data
        float* first_vec = getDataByInternalId(0);
        std::cout << "First vector (first 5 dims): ";
        for (size_t i = 0; i < std::min((size_t)5, dim); ++i) std::cout << first_vec[i] << " ";
        std::cout << std::endl;

        size_t first_count = getListCount(0);
        std::cout << "First node neighbor count: " << first_count << std::endl;

        return true;
    }
};

int main(int argc, char* argv[]) {
    std::unordered_map<std::string, std::string> args;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--input" && i+1 < argc)   args["input"] = argv[++i];
        if (a == "--output" && i+1 < argc)  args["output"] = argv[++i];
        if (a == "--metric" && i+1 < argc)  args["metric"] = argv[++i];
        if (a == "--MEX" && i+1 < argc)     args["MEX"] = argv[++i];
    }

    std::string input_path  = args["input"];
    std::string output_path = args["output"];
    std::string metric_str  = args.count("metric") ? args["metric"] : "ip_float";
    size_t MEX              = args.count("MEX") ? std::stoul(args["MEX"]) : 48;

    if (input_path.empty() || output_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " --input HNSWLIB_INDEX --output OURS_INDEX [--metric ip_float] [--MEX 48]\n";
        return 1;
    }

    Metric metric;
    if (metric_str == "ip_float")       metric = IP_float;
    else if (metric_str == "l2_float")  metric = L2_float;
    else { std::cerr << "ERROR: Unsupported metric.\n"; return 1; }

    // Load hnswlib index
    HnswlibIndex hnsw;
    hnsw.data_level0_memory_ = nullptr;
    if (!hnsw.load(input_path)) {
        std::cerr << "Failed to load hnswlib index" << std::endl;
        return 1;
    }

    size_t n = hnsw.cur_element_count;
    size_t dim = hnsw.dim;
    size_t M = hnsw.M_;
    size_t M0 = 2 * M;  // HNSW_Ours convention

    std::cout << "\n=== Converting to HNSW_Ours format ===" << std::endl;
    std::cout << "n=" << n << ", dim=" << dim << ", M=" << M << ", M0=" << M0 << ", MEX=" << MEX << std::endl;

    // Create HNSW_Ours index
    auto* index = new HNSW_Ours<float>(metric, dim, n, M, MEX);

    // Copy vectors
    std::cout << "Copying vectors..." << std::endl;
    for (size_t i = 0; i < n; ++i) {
        float* vec = hnsw.getDataByInternalId(i);
        index->SetData(i, vec);
        if (i % 1000000 == 0 && i > 0) {
            std::cout << "  Copied " << i << " / " << n << " vectors" << std::endl;
        }
    }
    index->n = n;
    index->entry_point = hnsw.enterpoint_node_;

    // Copy level-0 neighbors
    std::cout << "Copying graph structure..." << std::endl;
    for (size_t i = 0; i < n; ++i) {
        size_t count = hnsw.getListCount(i);
        uint32_t* neighbors = hnsw.getNeighborList(i);

        // Set neighbors in HNSW_Ours format
        std::vector<id_t> neighbor_list;
        for (size_t j = 0; j < count && j < M0; ++j) {
            if (neighbors[j] < n) {
                neighbor_list.push_back(neighbors[j]);
            }
        }
        index->Graph[i].set_neighbors(neighbor_list, M0);

        if (i % 1000000 == 0 && i > 0) {
            std::cout << "  Processed " << i << " / " << n << " nodes" << std::endl;
        }
    }

    // Save
    std::cout << "Saving to: " << output_path << std::endl;
    index->StoreIndex(output_path);
    std::cout << "Done!" << std::endl;

    delete index;
    return 0;
}
