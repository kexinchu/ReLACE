#pragma once

#include <memory>
#include <atomic>
#include <shared_mutex>
#include <bitset>
#include <unordered_set>
#include <unordered_map>
#include <map>
#include <type_traits>
#include <queue>
#include <random>
#include <algorithm>
#include <unordered_set>
#include <thread>
#include <chrono>
#include <mutex>
#include <iomanip>
#include <array>
#include <xmmintrin.h>
#include <x86intrin.h>
#include "node.h"
#include "../utils/search_list.h"
#include "../utils/visited_list.h"
#include "../utils/ssd_storage.h"
#include "../utils/lightgbm_predictor.h"
#include "../utils/fairness_stats.h"
#include "../metric/l2.h"
#include "../metric/ip.h"

using namespace ngfixlib;

static const size_t MAX_Nq = 300;
static const size_t MAX_S = 300;

namespace ours {

struct ForegroundProfileSlot {
    bool active = false;
    uint64_t lock_ns = 0;
    uint64_t dist_cycles = 0;
};

inline ForegroundProfileSlot& foregroundProfileSlot() {
    static thread_local ForegroundProfileSlot slot;
    return slot;
}

enum Metric{
    L2_float = 1,
    IP_float = 2,
};

// Forward declarations
template<typename T> class HNSW_Ours;

// Hard query detection utilities
struct HardnessMetrics {
    float hardness_score;      // From ML predictor or lightweight metrics
    float jitter;              // Jitter stability (Stage 1)
    bool is_hard;              // Final decision
};

// Extract predictor features: Search Budget (efSearch, ndis, nstep, ninsert, nexpand),
// NN Distance (dclosest, dfurthest, davg, dvar, dp25, dp50, dp75), Distance Dynamics (d_k)
template<typename T>
std::vector<float> extractHardnessFeatures(
    const typename HNSW_Ours<T>::LightweightMetrics& metrics,
    size_t ndc,
    size_t efSearch,
    const std::vector<std::pair<float, id_t>>& results,
    size_t k) {
    
    std::vector<float> features;
    
    // Search Budget
    float nef = (float)efSearch;
    float ndis = (float)ndc;
    float nstep = (float)metrics.nstep;
    float ninsert = (float)metrics.ninsert;
    float nexpand = (float)metrics.nexpand;
    features.push_back(nef);
    features.push_back(ndis);
    features.push_back(nstep);
    features.push_back(ninsert);
    features.push_back(nexpand);
    
    // NN Distance: current top-k quality
    float dclosest = 0.0f, dfurthest = 0.0f;
    if(!results.empty()) {
        dclosest = results[0].first;
        if(results.size() >= k) {
            dfurthest = results[k-1].first;
        } else {
            dfurthest = results.back().first;
        }
    }
    features.push_back(dclosest);
    features.push_back(dfurthest);
    
    float davg = 0.0f, dvar = 0.0f;
    float dp25 = 0.0f, dp50 = 0.0f, dp75 = 0.0f;
    if(!results.empty() && results.size() >= k) {
        std::vector<float> distances;
        for(size_t i = 0; i < k && i < results.size(); ++i) {
            distances.push_back(results[i].first);
        }
        std::sort(distances.begin(), distances.end());
        size_t n = distances.size();
        for(float d : distances) davg += d;
        davg /= n;
        for(float d : distances) {
            float diff = d - davg;
            dvar += diff * diff;
        }
        dvar /= n;
        const int pcts[] = {25, 50, 75};
        for(int i = 0; i < 3; ++i) {
            size_t idx = (n * pcts[i]) / 100;
            if(idx >= n) idx = n - 1;
            if(i == 0) dp25 = distances[idx];
            else if(i == 1) dp50 = distances[idx];
            else dp75 = distances[idx];
        }
    }
    features.push_back(davg);
    features.push_back(dvar);
    features.push_back(dp25);
    features.push_back(dp50);
    features.push_back(dp75);
    
    // Distance Dynamics: distance change in last windows
    features.push_back(metrics.d_k);
    
    return features;
}

// Offline hardness scoring: one search + optional ML predict. Used by test_ours.cc for
// selecting hardest queries for NGFix optimization. Not on the online search path.
template<typename T>
HardnessMetrics DetectHardQuery(HNSW_Ours<T>* searcher, T* query_data, size_t k, size_t ef, size_t dim) {
    HardnessMetrics metrics;
    metrics.is_hard = false;
    
    // Use lightweight metrics from search trace
    size_t ndc = 0;
    auto [results, ndc_result, lw_metrics] = searcher->searchKnnWithLightweightMetrics(
        query_data, k, ef, ndc, 0.2f);
    
    // Use ML predictor if available, otherwise fallback to lightweight metrics
    if(searcher->hasHardnessPredictor()) {
        // Extract features (same as training)
        std::vector<float> features = extractHardnessFeatures<T>(
            lw_metrics, ndc, ef, results, k);
        
        // Predict hardness using LightGBM model
        metrics.hardness_score = searcher->hardness_predictor_->predict(features);
    } else {
        // Fallback: hardness from nstep/ef and top1-last1 distance spread from results
        float hardness_score = 0.0f;
        if(lw_metrics.nstep > 0 && ef > 0) {
            float r_visit = (float)lw_metrics.nstep / ef;
            float top1_last1 = 0.0f;
            if(results.size() >= k) {
                top1_last1 = results[k-1].first - results[0].first;
            } else if(results.size() >= 2) {
                top1_last1 = results.back().first - results[0].first;
            }
            hardness_score = r_visit * 0.5f + (top1_last1 > 0 ? top1_last1 * 0.1f : 0.0f);
        }
        metrics.hardness_score = hardness_score;
    }
    
    // Stage 1: Jitter (perturbation stability) - only if needed
    // Skip jitter calculation if ML predictor is available and gives high confidence
    if(searcher->hasHardnessPredictor() && metrics.hardness_score < 0.2f) {
        // High confidence from ML, skip expensive jitter calculation
        metrics.jitter = 0.0f;
        metrics.is_hard = (metrics.hardness_score < 0.5f);
    } 
    
    return metrics;
}

// Node grouping: group nodes that are reachable within 2 hops
template<typename T>
std::vector<std::vector<int> > GroupNodesByReachability(
    HNSW_Ours<T>* searcher, 
    int* node_ids, 
    size_t M,
    int max_hops = 2) {
    
    std::vector<std::vector<int> > groups;
    std::unordered_set<int> visited;
    
    // Build node set for O(1) lookup
    std::unordered_set<int> node_set;
    for(size_t i = 0; i < M; ++i) {
        node_set.insert(node_ids[i]);
    }
    
    // Build adjacency list for the subgraph
    std::unordered_map<int, std::vector<int> > adj_list;
    for(size_t i = 0; i < M; ++i) {
        int u = node_ids[i];
        if(u >= searcher->max_elements) continue;
        
        try {
            auto [neighbors, sz, st] = searcher->getNeighbors(u);
            for(int j = st; j < st + sz; ++j) {
                int v = neighbors[j];
                if(v >= searcher->max_elements) continue;
                
                // O(1) lookup instead of O(M) linear search
                if(node_set.find(v) != node_set.end()) {
                    adj_list[u].push_back(v);
                }
            }
        } catch(...) {
            continue;
        }
    }
    
    // BFS to find connected components within max_hops
    for(size_t i = 0; i < M; ++i) {
        int start_node = node_ids[i];
        if(visited.find(start_node) != visited.end()) {
            continue;
        }
        
        std::vector<int> group;
        std::queue<std::pair<int, int> > bfs_queue; // {node, hops}
        std::unordered_set<int> group_visited;
        
        bfs_queue.push({start_node, 0});
        group_visited.insert(start_node);
        visited.insert(start_node);
        group.push_back(start_node);
        
        while(!bfs_queue.empty()) {
            auto [current, hops] = bfs_queue.front();
            bfs_queue.pop();
            
            if(hops >= max_hops) {
                continue;
            }
            
            // Add neighbors that are in our node set
            if(adj_list.find(current) != adj_list.end()) {
                for(int neighbor : adj_list[current]) {
                    if(group_visited.find(neighbor) == group_visited.end() && 
                       visited.find(neighbor) == visited.end()) {
                        group_visited.insert(neighbor);
                        visited.insert(neighbor);
                        group.push_back(neighbor);
                        bfs_queue.push({neighbor, hops + 1});
                    }
                }
            }
        }
        
        if(!group.empty()) {
            groups.push_back(group);
        }
    }
    
    return groups;
}

template<typename T>
class HNSW_Ours
{
private:
    // lock when updating neighbors 
    std::vector<std::shared_mutex> node_locks;
    size_t M0 = 0; // out-degree of base layer
    size_t M = 0;  // used for insertion
    size_t MEX = 0;
    float robust_prune_alpha_ = 1.2f; // Vamana-style occlusion pruning parameter (alpha >= 1.0)

public:
    std::vector<ngfixlib::node> Graph;
    char* vecdata;
    ngfixlib::Space<T>* space;
    ngfixlib::Space<T>* query_space; // used when q_bits != b_bits
    size_t dim;
    size_t entry_point = 0;
    size_t max_elements;
    // `n` is the exclusive allocated-ID high watermark.  It must never shrink:
    // inserted IDs are monotonic and graph/search bounds use this value.
    // `live_count` tracks non-reclaimed vertices for reporting and capacity
    // accounting independently of the ID namespace.
    std::atomic<size_t> n = 0;
    std::atomic<size_t> live_count = 0;
    std::shared_ptr<ngfixlib::VisitedListPool> visited_list_pool_{nullptr};
    
    // SSD storage (optional, if enabled)
    std::unique_ptr<SSDStorage> ssd_storage_;
    bool use_ssd_storage_{false};
    std::string ssd_index_path_;
    std::string ssd_vector_path_;
    
    std::shared_mutex delete_lock;
    std::unordered_set<id_t> delete_ids;
    std::atomic<size_t> current_timestamp{0};
    
    // Lazy delete mechanism for node deletion (separate from pending delete for edges)
    // Uses heap to track deleted nodes by last access time, batches real deletion
    struct DeletedNodeInfo {
        id_t node_id;
        std::chrono::steady_clock::time_point last_access_time;
        std::chrono::steady_clock::time_point delete_time;
        
        bool operator<(const DeletedNodeInfo& other) const {
            // Min-heap: nodes with older last_access_time have higher priority (should be deleted first)
            return last_access_time > other.last_access_time;
        }
    };
    std::shared_mutex lazy_delete_lock;
    std::priority_queue<DeletedNodeInfo, std::vector<DeletedNodeInfo>> lazy_delete_heap;  // Min-heap by last_access_time
    std::unordered_map<id_t, std::chrono::steady_clock::time_point> node_access_times;  // Track last access time for all nodes
    std::thread lazy_delete_thread;
    std::atomic<bool> should_stop_lazy_delete{false};
    std::atomic<bool> drain_lazy_delete_on_stop{false};
    std::atomic<bool> lazy_delete_enabled{false};
    std::atomic<bool> disable_delete_repair{false};      // ablation: skip NGFixOptimized in RealDeleteNode
    std::atomic<bool> disable_insert_ngfix_salvage{false}; // ablation: skip evicted-edge salvage into ngfix during insert
    std::atomic<bool> insert_use_base_graph_only{false};   // ablation: insert search only traverses base edges (no ngfix)
    std::atomic<bool> use_flag_only_delete{false};         // ablation: flag-only delete (no RealDeleteNode, like NGFix)
    
    // Pending delete mechanism for expired additional edges (page-based approach)
    std::shared_mutex pending_delete_lock;  // Lock for pending_delete_nodes set (for tracking, not for search)
    std::unordered_set<id_t> pending_delete_nodes;  // Set of pending nodes (for tracking/cleanup)
    // [node_id = 1] = true
    // [node_id = 2] 差不到
    std::vector<std::atomic<bool>> marked_pending_nodes;  // Lock-free array: marked_pending_nodes[node_id] = true if pending (for fast search check)
    std::shared_mutex in_serve_edges_lock;  // Lock only for in_serve_edges (less frequently accessed)
    std::unordered_map<id_t, std::unordered_map<id_t, bool> > in_serve_edges;  // in_serve_edges[start_node][end_node] = true (if edge is in-serve)
    
    // Epoch tracking for pending delete mechanism
    std::atomic<size_t> current_epoch{0};
    std::atomic<bool> pending_delete_enabled{false};
    std::atomic<bool> drain_pending_delete_on_stop{false};
    std::atomic<size_t> epoch_duration_ms{1000};  // Default 1 second per epoch
    std::atomic<size_t> page_num{10};  // Number of pages to select per epoch
    std::atomic<uint64_t> pending_delete_seed{42};
    size_t nodes_per_page;  // Number of nodes per page (calculated from page size)

    // Edge statistics counters (reset per minute by caller)
    std::atomic<size_t> pending_delete_edges_removed{0};
    std::atomic<size_t> pending_delete_edges_checked{0};
    std::atomic<size_t> pending_delete_nodes_processed{0};
    std::atomic<uint64_t> maintenance_busy_ns{0};
    // Log2 histogram of node-lock acquisition latency in nanoseconds. Atomic
    // buckets avoid introducing a measurement mutex into the search path.
    std::array<std::atomic<uint64_t>, 64> node_lock_wait_hist{};
    std::atomic<uint64_t> node_lock_wait_samples{0};
    std::array<std::atomic<uint64_t>, 64> lifetime_node_lock_wait_hist{};
    std::atomic<size_t> max_lazy_delete_backlog{0};
    std::atomic<size_t> retired_object_backlog{0};
    std::atomic<size_t> max_retired_object_backlog{0};
    std::atomic<size_t> max_pending_node_backlog{0};

    // Adaptive deletion rate: fed by caller based on net_edge_change per minute
    std::atomic<int64_t> recent_net_edge_change{0};
    
    // Thread-local buffer for in-serve edges to reduce lock contention
    struct ThreadLocalBuffer {
        std::vector<std::pair<id_t, id_t>> edges;  // (node_id, neighbor_id) pairs
        size_t epoch;
    };
    static ThreadLocalBuffer* GetThreadBuffer() {
        thread_local static ThreadLocalBuffer* buffer = nullptr;
        if(buffer == nullptr) {
            buffer = new ThreadLocalBuffer();
            buffer->epoch = 0;
        }
        return buffer;
    }
    std::atomic<size_t> buffer_flush_threshold{1000};  // Flush when buffer reaches this size (larger = less frequent locks)
    
    // Thread-local buffer for node access times to reduce lock contention
    struct NodeAccessTimeBuffer {
        std::unordered_map<id_t, std::chrono::steady_clock::time_point> access_times;
        size_t flush_count;
        static constexpr size_t FLUSH_THRESHOLD = 500;  // Flush every 500 updates (increased from 100 to reduce lock contention)
    };
    static NodeAccessTimeBuffer* GetAccessTimeBuffer() {
        thread_local static NodeAccessTimeBuffer* buffer = nullptr;
        if(buffer == nullptr) {
            buffer = new NodeAccessTimeBuffer();
            buffer->flush_count = 0;
        }
        return buffer;
    }
    
    std::thread pending_delete_thread;
    std::atomic<bool> should_stop_pending_delete{false};
    
    // Statistics for overhead measurement
    std::atomic<size_t> total_set_check_count{0};  // Total number of set checks
    std::atomic<size_t> total_set_insert_count{0};  // Total number of set inserts
    std::atomic<uint64_t> total_set_check_time_ns{0};  // Total time spent on set checks (nanoseconds)
    std::atomic<uint64_t> total_set_insert_time_ns{0};  // Total time spent on set inserts (nanoseconds)
    
    // Hardness predictor (LightGBM model)
    std::unique_ptr<LightGBMPredictor> hardness_predictor_{nullptr};
    
    size_t size_per_element = 0;

    HNSW_Ours(Metric metric, size_t dimension, size_t max_elements, size_t M_ = 16, size_t MEX_ = 48)
                : node_locks(max_elements), M(M_), MEX(MEX_) {
        M0 = 2*M;
        this->dim = dimension;
        this->max_elements = max_elements;
        this->size_per_element = dim*sizeof(T) + 1; // 8 bits for delete flag
        // Calculate nodes_per_page: assume 4KB page size, each node takes size_per_element bytes
        // For simplicity, use a fixed page size (e.g., 1024 nodes per page)
        this->nodes_per_page = 1024;  // Can be adjusted based on actual page size
        
        // Initialize lock-free marked_pending_nodes array
        marked_pending_nodes = std::vector<std::atomic<bool>>(max_elements);
        for(size_t i = 0; i < max_elements; ++i) {
            marked_pending_nodes[i].store(false, std::memory_order_relaxed);
        }

        if constexpr (std::is_same_v<T, float>) {
            if (metric == L2_float) {
                space = new ngfixlib::L2Space_float(dim);
                query_space = new ngfixlib::L2Space_float(dim);
            } else if(metric == IP_float) {
                space = new ngfixlib::IPSpace_float(dim);
                query_space = new ngfixlib::IPSpace_float(dim);
            } else {
                throw std::runtime_error("Error: Unsupported metric type.");
            }
        } else {
            throw std::runtime_error("Error: Unsupported metric type.");
        }   
        
        vecdata = new char[size_per_element*max_elements];
        Graph.resize(this->max_elements);
        visited_list_pool_ = std::shared_ptr<ngfixlib::VisitedListPool>(new ngfixlib::VisitedListPool(1, this->max_elements));
    }

    HNSW_Ours(Metric metric, std::string path, bool use_ssd = false) {
        this->use_ssd_storage_ = use_ssd;
        
        if(use_ssd) {
            // Load from SSD storage
            std::string meta_path = path + ".meta";
            std::ifstream input(meta_path, std::ios::binary);
            
            input.read((char*)&M, sizeof(M));
            input.read((char*)&M0, sizeof(M0));
            input.read((char*)&MEX, sizeof(MEX));
            input.read((char*)&n, sizeof(n));
            input.read((char*)&entry_point, sizeof(entry_point));
            input.read((char*)&dim, sizeof(dim));
            input.read((char*)&max_elements, sizeof(max_elements));
            this->size_per_element = dim*sizeof(T) + 1;
            this->nodes_per_page = 1024;
            
            if constexpr (std::is_same_v<T, float>) {
                if (metric == L2_float) {
                    space = new ngfixlib::L2Space_float(dim);
                    query_space = new ngfixlib::L2Space_float(dim);
                } else if(metric == IP_float) {
                    space = new ngfixlib::IPSpace_float(dim);
                    query_space = new ngfixlib::IPSpace_float(dim);
                } else {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            } else {
                throw std::runtime_error("Error: Unsupported metric type.");
            }
            
            // Initialize SSD storage
            ssd_index_path_ = path + ".index";
            ssd_vector_path_ = path + ".vector";
            ssd_storage_ = std::make_unique<SSDStorage>(ssd_index_path_, ssd_vector_path_, 
                                                        max_elements, dim, size_per_element);
            ssd_storage_->Initialize(false);  // Load existing
            
            // Still need Graph for compatibility (but data is in SSD)
            node_locks = std::vector<std::shared_mutex>(this->max_elements);
            Graph.reserve(this->max_elements);
            Graph.resize(this->max_elements);
            visited_list_pool_ = std::shared_ptr<ngfixlib::VisitedListPool>(new ngfixlib::VisitedListPool(1, this->max_elements));
            
            // Initialize lock-free marked_pending_nodes array
            marked_pending_nodes = std::vector<std::atomic<bool>>(max_elements);
            for(size_t i = 0; i < max_elements; ++i) {
                marked_pending_nodes[i].store(false, std::memory_order_relaxed);
            }
            
            // Allocate vecdata for compatibility (but will use SSD)
            vecdata = new char[size_per_element*max_elements];
        } else {
            // Original in-memory loading
            std::ifstream input(path, std::ios::binary);
            if(!input.is_open()) {
                throw std::runtime_error("Cannot open index file: " + path);
            }

            input.read((char*)&M, sizeof(M));
            input.read((char*)&M0, sizeof(M0));
            input.read((char*)&MEX, sizeof(MEX));
            input.read((char*)&n, sizeof(n));
            input.read((char*)&entry_point, sizeof(entry_point));
            input.read((char*)&dim, sizeof(dim));
            input.read((char*)&max_elements, sizeof(max_elements));
            
            // Validate dimension after reading
            if(!input.good() || dim == 0 || dim > 100000) {
                std::cerr << "ERROR: Failed to read valid dimension from index file" << std::endl;
                std::cerr << "  File: " << path << std::endl;
                std::cerr << "  Read dim: " << dim << std::endl;
                std::cerr << "  Stream good: " << input.good() << std::endl;
                throw std::runtime_error("Invalid dimension in index file");
            }
            
            this->size_per_element = dim*sizeof(T) + 1;
            this->nodes_per_page = 1024;
            
            if constexpr (std::is_same_v<T, float>) {
                if (metric == L2_float) {
                    space = new ngfixlib::L2Space_float(dim);
                    query_space = new ngfixlib::L2Space_float(dim);
                } else if(metric == IP_float) {
                    // Use local variable to ensure dim is valid
                    size_t local_dim = dim;
                    if(local_dim % 4 != 0) {
                        std::cerr << "ERROR: Dimension " << local_dim << " from index file is not divisible by 4" << std::endl;
                        throw std::runtime_error("Dimension must be divisible by 4 for IP metric");
                    }
                    space = new ngfixlib::IPSpace_float(local_dim);
                    query_space = new ngfixlib::IPSpace_float(local_dim);
                } else {
                    throw std::runtime_error("Error: Unsupported metric type.");
                }
            } else {
                throw std::runtime_error("Error: Unsupported metric type.");
            }

            vecdata = new char[size_per_element*max_elements];
            input.read(vecdata, max_elements*size_per_element);

            node_locks = std::vector<std::shared_mutex>(this->max_elements);
            Graph.reserve(this->max_elements);
            Graph.resize(this->max_elements);
            visited_list_pool_ = std::shared_ptr<ngfixlib::VisitedListPool>(new ngfixlib::VisitedListPool(1, this->max_elements));
            
            // Initialize lock-free marked_pending_nodes array
            marked_pending_nodes = std::vector<std::atomic<bool>>(max_elements);
            for(size_t i = 0; i < max_elements; ++i) {
                marked_pending_nodes[i].store(false, std::memory_order_relaxed);
            }

            for(int i = 0; i < n; ++i) {
                Graph[i].LoadIndex(input);
            }
        }
        live_count.store(n.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }

    ~HNSW_Ours() {
        StopPendingDelete();
        StopLazyDelete();
        
        // Flush all thread-local access time buffers before destruction
        // Note: This is best-effort - we can't force flush all threads' buffers
        // But we can flush the current thread's buffer if it exists
        NodeAccessTimeBuffer* buffer = GetAccessTimeBuffer();
        if(buffer != nullptr && !buffer->access_times.empty()) {
            FlushAccessTimeBuffer(buffer);
        }
        
        delete []vecdata;
        delete space;
        delete query_space;
    }

    void resize(size_t new_max_elements) {
        if(new_max_elements <= this->max_elements) {
            return;
        }
        
        auto new_vecdata = new char[size_per_element*new_max_elements];
        memcpy(new_vecdata, vecdata, size_per_element*max_elements);
        memset(new_vecdata + size_per_element*max_elements, 0,
               size_per_element*(new_max_elements - max_elements));
        delete []vecdata;
        vecdata = new_vecdata;

        this->max_elements = new_max_elements;
        node_locks = std::vector<std::shared_mutex>(new_max_elements);
        Graph.reserve(new_max_elements);
        Graph.resize(new_max_elements);
        visited_list_pool_.reset(new VisitedListPool(1, new_max_elements));
        
        // Resize lock-free marked_pending_nodes array
        size_t old_size = marked_pending_nodes.size();
        marked_pending_nodes = std::vector<std::atomic<bool>>(new_max_elements);
        for(size_t i = 0; i < new_max_elements; ++i) {
            marked_pending_nodes[i].store(false, std::memory_order_relaxed);
        }
        
        if(entry_point >= max_elements) {
            entry_point = 0;
        }
    }

    void StoreIndex(std::string path) {
        if(use_ssd_storage_ && ssd_storage_) {
            // For SSD storage, just sync to disk
            ssd_storage_->Sync();
            
            // Also save metadata to a separate file
            std::string meta_path = path + ".meta";
            std::ofstream output(meta_path, std::ios::binary);
            output.write((char*)&M, sizeof(M));
            output.write((char*)&M0, sizeof(M0));
            output.write((char*)&MEX, sizeof(MEX));
            output.write((char*)&n, sizeof(n));
            output.write((char*)&entry_point, sizeof(entry_point));
            output.write((char*)&dim, sizeof(dim));
            output.write((char*)&max_elements, sizeof(max_elements));
            return;
        }
        
        // Original in-memory storage
        std::ofstream output(path, std::ios::binary);

        output.write((char*)&M, sizeof(M));
        output.write((char*)&M0, sizeof(M0));
        output.write((char*)&MEX, sizeof(MEX));
        output.write((char*)&n, sizeof(n));
        output.write((char*)&entry_point, sizeof(entry_point));
        output.write((char*)&dim, sizeof(dim));
        output.write((char*)&max_elements, sizeof(max_elements));

        output.write(vecdata, max_elements*size_per_element);
        for(int i = 0; i < n; ++i) {
            Graph[i].StoreIndex(output);
        }
    }

    T* getData(id_t u) {
        if(u >= max_elements) {
            throw std::runtime_error("Error: getData id out of bounds.");
        }
        if(use_ssd_storage_ && ssd_storage_) {
            return (T*)ssd_storage_->GetVectorData(u);
        }
        return (T*)(vecdata + u*size_per_element + 1);
    }

    void SetData(id_t u, T* data) {
        __atomic_store_n(vecdata + u*size_per_element, static_cast<char>(false), __ATOMIC_RELEASE);
        if(use_ssd_storage_ && ssd_storage_) {
            ssd_storage_->SetVectorData(u, data);
        } else {
            memcpy(getData(u), data, sizeof(T)*dim);
        }
    }

    auto getNeighbors(id_t u) {
        auto tmp = Graph[u].get_neighbors();
        // [vector]
        return std::tuple{tmp, GET_SZ((uint8_t*)tmp), GET_NGFIX_CAPACITY((uint8_t*)tmp)-GET_NGFIX_SZ((uint8_t*)tmp) + 1};
    }

    auto getBaseGraphNeighbors(id_t u) {
        auto tmp = Graph[u].get_neighbors();
        return std::tuple{tmp, GET_SZ((uint8_t*)tmp)-GET_NGFIX_SZ((uint8_t*)tmp), GET_NGFIX_CAPACITY((uint8_t*)tmp) + 1};
    }

    float getDist(id_t u, id_t v) {
        return space->dist_func(getData(u), getData(v));
    }

    float getDist(id_t u, T* data) {
        return space->dist_func(getData(u), data);
    }

    inline float getQueryDist(id_t u, T* query_data) {
        return query_space->dist_func(getData(u), query_data);
    }

    std::vector<std::pair<float, id_t> > 
    getNeighborsByHeuristic(std::vector<std::pair<float, id_t> >& neighbor_candidates, const size_t M) {
        if (neighbor_candidates.size() < M) {
            return neighbor_candidates;
        }

        std::vector<std::pair<float, id_t> > return_list;

        for (auto [dist_to_query, cur_id] : neighbor_candidates) {
            if (return_list.size() >= M) {break;}
            bool good = true;
            // 检查当前候选节点与已选节点的距离
            for (auto [_, exist_id] : return_list) {
                float curdist = getDist(exist_id, cur_id);
                // 如果已选节点到候选节点的距离小于候选节点到query的距离
                // 说明已选节点更优，跳过该候选节点
                if (curdist < dist_to_query) {
                    good = false;
                    break;
                }
            }
            if (good) {
                return_list.push_back({dist_to_query, cur_id});
            }
        }

        return return_list;
    }

    // Vamana-style RobustPrune: select up to R diverse neighbors for node p
    // Enforces distance priority + occlusion/angle pruning via alpha parameter
    // alpha=1.0 is strict RNG pruning; alpha>1.0 preserves more long-range edges
    // candidates: (distance_to_p, node_id), modified in place
    std::vector<std::pair<float, id_t>> RobustPrune(
        id_t p,
        std::vector<std::pair<float, id_t>>& candidates,
        float alpha,
        size_t R)
    {
        // Sort by distance to p (closest first)
        std::sort(candidates.begin(), candidates.end());

        // Deduplicate, remove self, remove deleted/invalid nodes
        {
            std::unordered_set<id_t> seen;
            size_t write = 0;
            for (size_t i = 0; i < candidates.size(); i++) {
                id_t cid = candidates[i].second;
                if (cid == p) continue;
                if (cid >= max_elements) continue;
                if (is_deleted(cid)) continue;
                if (seen.insert(cid).second) {
                    candidates[write++] = candidates[i];
                }
            }
            candidates.resize(write);
        }

        std::vector<std::pair<float, id_t>> result;
        std::vector<bool> pruned(candidates.size(), false);

        for (size_t i = 0; i < candidates.size(); i++) {
            if (pruned[i]) continue;

            auto [dist_p_pstar, p_star] = candidates[i];
            result.push_back({dist_p_pstar, p_star});

            if (result.size() >= R) break;

            // Occlusion pruning: remove candidates that p_star "covers"
            // If alpha * dist(p*, v) <= dist(p, v), then v is reachable via p*
            for (size_t j = i + 1; j < candidates.size(); j++) {
                if (pruned[j]) continue;
                float dist_p_v = candidates[j].first;
                float dist_pstar_v = getDist(p_star, candidates[j].second);
                if (alpha * dist_pstar_v <= dist_p_v) {
                    pruned[j] = true;
                }
            }
        }

        return result;
    }

    void setRobustPruneAlpha(float alpha) { robust_prune_alpha_ = alpha; }
    float getRobustPruneAlpha() const { return robust_prune_alpha_; }

    // Returns search results for potential reuse (e.g., for NGFixOptimized)
    std::vector<std::pair<float, id_t> > HNSWBottomLayerInsertion(T* data, id_t cur_id, size_t efC) {
        size_t NDC = 0;
        auto res = insert_use_base_graph_only.load()
            ? searchKnnBaseGraphConstruction(data, efC, efC, NDC)
            : searchKnn(data, efC, efC, NDC);
        // Vamana-style RobustPrune: distance priority + occlusion diversity
        auto prune_candidates = res;
        auto neighbors = RobustPrune(cur_id, prune_candidates, robust_prune_alpha_, M0);
        
        if(cur_id >= max_elements || cur_id >= node_locks.size()) {
            throw std::runtime_error("Error: cur_id out of bounds in HNSWBottomLayerInsertion.");
        }
        
        { // add edge (cur_id, neighbor_id)
            std::unique_lock <std::shared_mutex> lock(node_locks[cur_id]);
            Graph[cur_id].replace_base_graph_neighbors(neighbors);
        }

        // add edge (neighbor_id, cur_id)
        // Collect evicted edges from all neighbors to add to cur_id's ngfix area.
        // When neighbor v evicts edge v→C (replaced by v→cur_id via RobustPrune),
        // we add C to cur_id's ngfix. This preserves the path: v→cur_id→C,
        // so searches that previously used v→C can still reach C through cur_id.
        std::vector<id_t> evicted_for_cur;

        for(auto [_, neighbor_id] : neighbors) {
            if(neighbor_id >= max_elements || neighbor_id >= node_locks.size()) {
                continue;
            }
            std::unique_lock <std::shared_mutex> lock(node_locks[neighbor_id]);
            auto [ids, sz, st] = getBaseGraphNeighbors(neighbor_id);
            if(sz < M0) {
                Graph[neighbor_id].add_base_graph_neighbors(cur_id);
            } else {
                // Gather candidates: current base neighbors + new node
                std::vector<std::pair<float, id_t>> candidates;
                candidates.reserve(sz + 1);
                candidates.push_back({getDist(neighbor_id, cur_id), cur_id});
                for (int j = st; j < st + sz; j++) {
                    id_t candidate_id = ids[j];
                    if (candidate_id >= max_elements) continue;
                    candidates.push_back({getDist(neighbor_id, candidate_id), candidate_id});
                }

                // Vamana-style RobustPrune for reverse edges
                auto selected = RobustPrune(neighbor_id, candidates, robust_prune_alpha_, M0);

                // Eviction salvage: pruned base edges go to neighbor's ngfix area
                {
                    std::unordered_set<id_t> selected_set;
                    selected_set.reserve(selected.size());
                    for (auto& [_, sid] : selected) selected_set.insert(sid);

                    auto* nb_ptr = Graph[neighbor_id].get_neighbors();
                    uint8_t ngfix_cap = GET_NGFIX_CAPACITY((uint8_t*)nb_ptr);
                    uint8_t ngfix_sz  = GET_NGFIX_SZ((uint8_t*)nb_ptr);
                    std::unordered_set<id_t> ngfix_set;
                    ngfix_set.reserve(ngfix_sz);
                    for (int ni = ngfix_cap - ngfix_sz + 1; ni <= (int)ngfix_cap; ++ni) {
                        ngfix_set.insert(nb_ptr[ni]);
                    }

                    if (!disable_insert_ngfix_salvage.load()) {
                    for (auto& [_, evicted_id] : candidates) {
                        if (selected_set.count(evicted_id)) continue;
                        if (evicted_id == cur_id) continue;
                        if (ngfix_set.count(evicted_id))   continue;
                        Graph[neighbor_id].add_ngfix_neighbors(evicted_id, (uint16_t)8, MEX);
                        // Also collect for cur_id's ngfix (connectivity inheritance)
                        evicted_for_cur.push_back(evicted_id);
                    }
                    }
                }

                Graph[neighbor_id].replace_base_graph_neighbors(selected);
            }
        }

        // Add evicted edges to cur_id's ngfix area (connectivity inheritance).
        // Skipped when disable_insert_ngfix_salvage=true (cleanup_only ablation).
        if (!disable_insert_ngfix_salvage.load() && !evicted_for_cur.empty()) {
            std::unique_lock<std::shared_mutex> lock(node_locks[cur_id]);
            for (id_t eid : evicted_for_cur) {
                if (eid < max_elements && eid != cur_id) {
                    Graph[cur_id].add_ngfix_neighbors(eid, (uint16_t)32, MEX);
                }
            }
        }

        return res;  // Return search results for potential reuse
    }

    // Returns search results from insertion (for potential reuse, e.g., NGFixOptimized)
    // Returns empty vector if n == 0 (first insertion)
    // FIXED: Use atomic operation to prevent race condition with concurrent deletes
    std::vector<std::pair<float, id_t> > InsertPoint(id_t id, size_t efC, T* vec) {
        if(id >= max_elements) {
            throw std::runtime_error("Error: id > max_elements.");
        }
        SetData(id, vec);
        auto data = getData(id);

        std::vector<std::pair<float, id_t> > search_results;
        size_t current_n = n.load();
        if(current_n != 0) {
            search_results = HNSWBottomLayerInsertion(data, id, efC);
        }
        // IDs are allocated monotonically, so n is an ID high watermark rather
        // than a live-node count.  Physical reclamation must not decrement it.
        const size_t required_upper_bound = static_cast<size_t>(id) + 1;
        size_t observed_upper_bound = n.load(std::memory_order_relaxed);
        while(observed_upper_bound < required_upper_bound &&
              !n.compare_exchange_weak(observed_upper_bound, required_upper_bound,
                                       std::memory_order_release,
                                       std::memory_order_relaxed)) {}
        size_t new_n = std::max(observed_upper_bound, required_upper_bound);
        live_count.fetch_add(1, std::memory_order_relaxed);
        if(new_n % 100000 == 0) {
            SetEntryPoint();
        }
        return search_results;
    }

    void set_deleted(id_t id) {
        __atomic_store_n(vecdata + id*size_per_element, static_cast<char>(true), __ATOMIC_RELEASE);
    }
    inline bool is_deleted(id_t id) {
        return __atomic_load_n(vecdata + id*size_per_element, __ATOMIC_ACQUIRE) != 0;
    }

    // Establish the search-return linearization point with respect to deletion.
    // Keep more than k candidates until this point so a concurrently deleted
    // top-k item can be replaced by the next live candidate.
    template<typename SearchQueue>
    std::vector<std::pair<float, id_t>> finalize_search_results(
            SearchQueue* queue, size_t k, size_t candidate_count) {
        auto candidates = queue->get_result(candidate_count);
        std::vector<std::pair<float, id_t>> results;
        results.reserve(std::min(k, candidates.size()));
        std::shared_lock<std::shared_mutex> lock(delete_lock);
        for(const auto& candidate : candidates) {
            if(candidate.second < max_elements && !is_deleted(candidate.second)) {
                results.push_back(candidate);
                if(results.size() == k) break;
            }
        }
        return results;
    }

    // Pending delete nodes operations (similar to set_deleted/is_deleted)
    // Lock-free implementation using atomic array
    // Even if there are minor read-write inconsistencies, it doesn't affect the search process
    void set_pending_node(id_t node_id) {
        if(!pending_delete_enabled.load()) {
            return;
        }
        if(node_id >= max_elements) {
            return;
        }
        // Lock-free write: directly set atomic bool
        marked_pending_nodes[node_id].store(true, std::memory_order_release);
        // Also update the set for tracking (with lock)
        std::unique_lock<std::shared_mutex> lock(pending_delete_lock);
        pending_delete_nodes.insert(node_id);
        size_t backlog = pending_delete_nodes.size();
        size_t observed = max_pending_node_backlog.load(std::memory_order_relaxed);
        while(backlog > observed && !max_pending_node_backlog.compare_exchange_weak(
                observed, backlog, std::memory_order_relaxed)) {}
    }
    
    // Batch set pending nodes - lock-free
    void set_pending_nodes_batch(const std::vector<id_t>& node_ids) {
        if(!pending_delete_enabled.load() || node_ids.empty()) {
            return;
        }
        // Lock-free batch update: directly set atomic bools
        for(id_t node_id : node_ids) {
            if(node_id < max_elements) {
                marked_pending_nodes[node_id].store(true, std::memory_order_release);
            }
        }
        // Also update the set for tracking (with lock)
        std::unique_lock<std::shared_mutex> lock(pending_delete_lock);
        pending_delete_nodes.insert(node_ids.begin(), node_ids.end());
        size_t backlog = pending_delete_nodes.size();
        size_t observed = max_pending_node_backlog.load(std::memory_order_relaxed);
        while(backlog > observed && !max_pending_node_backlog.compare_exchange_weak(
                observed, backlog, std::memory_order_relaxed)) {}
    }
    
    // Lock-free read - no locks needed!
    // Directly read from atomic array, completely lock-free
    // Use memory_order_relaxed since this is just a flag check, not a synchronization point
    bool is_pending_node(id_t node_id) {
        if(node_id >= max_elements) {
            return false;
        }
        // Lock-free read: directly read atomic bool with relaxed ordering for better performance
        return marked_pending_nodes[node_id].load(std::memory_order_relaxed);
    }
    
    // Lock-free clear: set all to false
    void clear_pending_node() {
        // First, get a copy of pending nodes to clear the atomic array
        std::unordered_set<id_t> nodes_to_clear;
        {
            std::shared_lock<std::shared_mutex> lock(pending_delete_lock);
            nodes_to_clear = pending_delete_nodes;
        }
        // Lock-free: set all atomic bools to false
        for(id_t node_id : nodes_to_clear) {
            if(node_id < max_elements) {
                marked_pending_nodes[node_id].store(false, std::memory_order_release);
            }
        }
        // Clear the set
        std::unique_lock<std::shared_mutex> lock(pending_delete_lock);
        pending_delete_nodes.clear();
    }
    
    // Get copy of pending nodes (for debugging/statistics)
    std::unordered_set<id_t> get_pending_nodes_copy() {
        std::shared_lock<std::shared_mutex> lock(pending_delete_lock);
        return pending_delete_nodes;
    }
    
    // Get count of pending nodes (for debugging/statistics)
    size_t get_pending_nodes_size() {
        std::shared_lock<std::shared_mutex> lock(pending_delete_lock);
        return pending_delete_nodes.size();
    }
    
    // In-serve edges operations
    void set_inserve_edge(id_t start_node, id_t end_node) {
        if(!pending_delete_enabled.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock<std::shared_mutex> lock(in_serve_edges_lock);
        in_serve_edges[start_node][end_node] = true;
    }
    
    // Batch set in-serve edges
    void set_inserve_edges_batch(const std::vector<std::pair<id_t, id_t> >& edges) {
        if(!pending_delete_enabled.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock<std::shared_mutex> lock(in_serve_edges_lock);
        for(const auto& [node_id, neighbor_id] : edges) {
            in_serve_edges[node_id][neighbor_id] = true;
        }
    }
    
    bool is_inserve_edge(id_t start_node, id_t end_node) {
        if(!pending_delete_enabled.load()) {
            return false;
        }
        std::shared_lock<std::shared_mutex> lock(in_serve_edges_lock);
        auto it = in_serve_edges.find(start_node);
        if(it == in_serve_edges.end()) {
            return false;
        }
        auto edge_it = it->second.find(end_node);
        return edge_it != it->second.end() && edge_it->second;
    }
    
    void clear_inserve_edges() {
        std::unique_lock<std::shared_mutex> lock(in_serve_edges_lock);
        in_serve_edges.clear();
    }

    // Mark node for lazy deletion (adds to heap, real deletion happens later)
    void DeletePoint(id_t id) {
        if(id >= max_elements || id >= n) {
            throw std::runtime_error("Error: id out of bounds in DeletePoint.");
        }
        
        // CRITICAL: Never delete the entry point - it would break all searches!
        if(id == entry_point) {
            return;
        }
        
        // Check if already deleted
        if(is_deleted(id)) {
            return;  // Already marked for deletion
        }
        
        // Mark as deleted first
        {
            // The marker transition and bookkeeping are one atomic deletion
            // event relative to final result validation.
            std::unique_lock<std::shared_mutex> lock(delete_lock);
            delete_ids.insert(id);
            set_deleted(id);
        }
        size_t retired = retired_object_backlog.fetch_add(1, std::memory_order_relaxed) + 1;
        size_t retired_max = max_retired_object_backlog.load(std::memory_order_relaxed);
        while(retired > retired_max && !max_retired_object_backlog.compare_exchange_weak(
                retired_max, retired, std::memory_order_relaxed)) {}
        live_count.fetch_sub(1, std::memory_order_relaxed);

        // Flag-only mode: retain the tombstone and its adjacency during the
        // timed window (like the native/NGFix baseline).
        if (use_flag_only_delete.load()) {
            return;
        }

        // Add to lazy delete heap with current access time (or delete time if never accessed)
        {
            std::unique_lock<std::shared_mutex> lock(lazy_delete_lock);
            auto now = std::chrono::steady_clock::now();
            auto last_access = node_access_times.find(id);
            auto access_time = (last_access != node_access_times.end()) ?
                              last_access->second : now;  // Use last access time, or now if never accessed

            DeletedNodeInfo info;
            info.node_id = id;
            info.last_access_time = access_time;
            info.delete_time = now;
            lazy_delete_heap.push(info);
            size_t backlog = lazy_delete_heap.size();
            size_t observed = max_lazy_delete_backlog.load(std::memory_order_relaxed);
            while(backlog > observed && !max_lazy_delete_backlog.compare_exchange_weak(
                    observed, backlog, std::memory_order_relaxed)) {}
        }
    }
    
    // Real delete: completely remove a node from the graph (called by lazy delete worker)
    // Strategy:
    //   1. Treat deleted node x as a "query", its neighbors as NN set
    //   2. Remove x from each direct neighbor's neighbor list (both base and ngfix)
    //   3. Use NGFixOptimized to optimize connectivity among x's neighbors
    //   4. For non-neighbor nodes that point to x: handled lazily
    //      - search skips deleted nodes (is_deleted check)
    //      - NGFix/update removes stale edges when encountered
    void RealDeleteNode(id_t id) {
        if(id >= max_elements || id >= n) {
            return;
        }

        if(!is_deleted(id)) {
            return;
        }

        // Step 1: Collect x's live neighbors and its vector data
        std::vector<id_t> neighbor_vec;
        T* x_data = nullptr;
        {
            std::shared_lock<std::shared_mutex> lock(node_locks[id]);
            auto [outs, sz, st] = getNeighbors(id);
            for(int j = st; j < st + sz; ++j) {
                id_t nid = outs[j];
                if(nid < max_elements && nid < n && !is_deleted(nid)) {
                    neighbor_vec.push_back(nid);
                }
            }
            x_data = getData(id);
        }

        // Step 2: Remove x from each direct neighbor's neighbor list
        for (id_t v : neighbor_vec) {
            if (v >= max_elements || v >= n || is_deleted(v)) continue;
            try {
                std::unique_lock<std::shared_mutex> lock_v(node_locks[v]);
                auto [outs, sz, st] = getNeighbors(v);

                uint8_t ngfix_sz_v = GET_NGFIX_SZ((uint8_t*)outs);
                uint8_t ngfix_cap_v = GET_NGFIX_CAPACITY((uint8_t*)outs);
                uint8_t base_sz_v = sz - ngfix_sz_v;

                // Remove x from ngfix neighbors
                std::vector<id_t> new_ngfix;
                for (int j = ngfix_cap_v - ngfix_sz_v; j < ngfix_cap_v; ++j) {
                    id_t nid = outs[j + 1];
                    if (nid != id && nid < max_elements && !is_deleted(nid)) {
                        new_ngfix.push_back(nid);
                    }
                }
                Graph[v].replace_ngfix_neighbors(new_ngfix);

                // Remove x from base graph neighbors
                std::vector<std::pair<float, id_t>> new_base;
                for (int j = ngfix_cap_v; j < ngfix_cap_v + base_sz_v; ++j) {
                    id_t nid = outs[j + 1];
                    if (nid != id && nid < max_elements && !is_deleted(nid)) {
                        new_base.push_back({0.0f, nid});
                    }
                }
                Graph[v].replace_base_graph_neighbors(new_base);
            } catch (...) {
                continue;
            }
        }

        // Step 3: Use NGFixOptimized to optimize connectivity among x's neighbors
        // Treat x as a query, its neighbors as the NN set (GT)
        // Skipped when disable_delete_repair=true (cleanup_only ablation mode).
        if (!disable_delete_repair.load() && neighbor_vec.size() >= 2 && x_data != nullptr) {
            try {
                size_t nq = std::min(neighbor_vec.size(), (size_t)MAX_Nq);
                int* gt_array = new int[nq];
                for (size_t i = 0; i < nq; ++i) {
                    gt_array[i] = neighbor_vec[i];
                }
                NGFixOptimized(x_data, gt_array, nq, nq);
                delete[] gt_array;
            } catch (...) {
                // NGFix failure is non-fatal
            }
        }

        // Step 4: Delete the node itself
        {
            std::unique_lock<std::shared_mutex> lock(node_locks[id]);
            Graph[id].delete_node();
        }

        // Remove from delete_ids and access_times
        {
            std::unique_lock<std::shared_mutex> lock(delete_lock);
            delete_ids.erase(id);
        }
        {
            std::unique_lock<std::shared_mutex> lock(lazy_delete_lock);
            node_access_times.erase(id);
        }

        retired_object_backlog.fetch_sub(1, std::memory_order_relaxed);
    }
    
    // Clean up edges pointing to deleted nodes (called during search)
    // Use try_lock to avoid blocking search operations
    void CleanupEdgesToDeletedNodes(id_t node_id) {
        if(node_id >= max_elements || node_id >= n) return;
        if(is_deleted(node_id)) return;  // Don't process if node itself is deleted
        
        // Try to acquire unique lock, but don't block if search is using shared lock
        std::unique_lock<std::shared_mutex> lock(node_locks[node_id], std::try_to_lock);
        if(!lock.owns_lock()) {
            // Couldn't acquire lock (search is using it), skip cleanup for now
            return;
        }
        
        try {
            auto [outs, sz, st] = getNeighbors(node_id);
            
            uint8_t ngfix_sz = GET_NGFIX_SZ((uint8_t*)outs);
            uint8_t ngfix_capacity = GET_NGFIX_CAPACITY((uint8_t*)outs);
            uint8_t base_sz = sz - ngfix_sz;
            
            bool has_deleted_neighbor = false;
            std::vector<id_t> new_ngfix_neighbors;
            for(int j = ngfix_capacity - ngfix_sz; j < ngfix_capacity; ++j) {
                id_t neighbor_id = outs[j + 1];
                if(neighbor_id < max_elements && neighbor_id < n && !is_deleted(neighbor_id)) {
                    new_ngfix_neighbors.push_back(neighbor_id);
                } else {
                    has_deleted_neighbor = true;
                }
            }
            
            std::vector<std::pair<float, id_t> > new_base_neighbors;
            for(int j = ngfix_capacity; j < ngfix_capacity + base_sz; ++j) {
                id_t neighbor_id = outs[j + 1];
                if(neighbor_id < max_elements && neighbor_id < n && !is_deleted(neighbor_id)) {
                    new_base_neighbors.push_back({0, neighbor_id});
                } else {
                    has_deleted_neighbor = true;
                }
            }
            
            if(has_deleted_neighbor) {
                Graph[node_id].replace_ngfix_neighbors(new_ngfix_neighbors);
                Graph[node_id].replace_base_graph_neighbors(new_base_neighbors);
            }
        } catch(...) {
            // Skip if error
        }
    }

    // Deterministic post-run reclamation sweep.  The online cleanup path uses
    // try_lock and may deliberately leave cold incoming edges for a later
    // visit.  A correctness checkpoint cannot accept those residual dangling
    // references, so StopLazyDelete(true) performs this blocking sweep after
    // the offered-load window has ended.
    size_t PurgeAllDeletedAdjacency() {
        if(live_count.load(std::memory_order_relaxed) == n.load(std::memory_order_relaxed))
            return 0;
        size_t removed = 0;
        const size_t upper = std::min(n.load(std::memory_order_acquire), max_elements);
        for(size_t node_id = 0; node_id < upper; ++node_id) {
            if(is_deleted(static_cast<id_t>(node_id))) continue;
            std::unique_lock<std::shared_mutex> lock(node_locks[node_id]);
            auto [outs, sz, st] = getNeighbors(static_cast<id_t>(node_id));
            uint8_t ngfix_size = GET_NGFIX_SZ((uint8_t*)outs);
            uint8_t ngfix_capacity = GET_NGFIX_CAPACITY((uint8_t*)outs);
            uint8_t base_size = sz >= ngfix_size ? sz - ngfix_size : 0;
            bool stale = false;
            std::vector<id_t> live_ngfix;
            std::vector<std::pair<float, id_t>> live_base;
            live_ngfix.reserve(ngfix_size);
            live_base.reserve(base_size);
            for(int j = ngfix_capacity - ngfix_size; j < ngfix_capacity; ++j) {
                id_t neighbor = outs[j + 1];
                if(neighbor < upper && !is_deleted(neighbor)) live_ngfix.push_back(neighbor);
                else { stale = true; ++removed; }
            }
            for(int j = ngfix_capacity; j < ngfix_capacity + base_size; ++j) {
                id_t neighbor = outs[j + 1];
                if(neighbor < upper && !is_deleted(neighbor)) live_base.push_back({0.0f, neighbor});
                else { stale = true; ++removed; }
            }
            if(stale) {
                Graph[node_id].replace_ngfix_neighbors(live_ngfix);
                Graph[node_id].replace_base_graph_neighbors(live_base);
            }
        }
        pending_delete_edges_removed.fetch_add(removed, std::memory_order_relaxed);
        return removed;
    }
    
    // Update node access time (called during search) - Use thread-local buffer
    void UpdateNodeAccessTime(id_t node_id) {
        if(node_id >= max_elements || node_id >= n) return;
        // Use relaxed memory order since this is already guarded by lazy_delete_enabled_cached check
        if(!lazy_delete_enabled.load(std::memory_order_relaxed)) return;
        
        auto now = std::chrono::steady_clock::now();
        NodeAccessTimeBuffer* buffer = GetAccessTimeBuffer();
        
        // Add to thread-local buffer
        buffer->access_times[node_id] = now;
        buffer->flush_count++;
        
        // Flush periodically to reduce lock contention
        if(buffer->flush_count >= NodeAccessTimeBuffer::FLUSH_THRESHOLD) {
            FlushAccessTimeBuffer(buffer);
        }
    }
    
    // Flush thread-local access time buffer to global map
    void FlushAccessTimeBuffer(NodeAccessTimeBuffer* buffer) {
        if(buffer == nullptr || buffer->access_times.empty()) {
            return;
        }
        
        // Batch update with single lock acquisition
        {
            std::unique_lock<std::shared_mutex> lock(lazy_delete_lock);
            for(const auto& [node_id, access_time] : buffer->access_times) {
                node_access_times[node_id] = access_time;
            }
        }
        
        // Clear buffer
        buffer->access_times.clear();
        buffer->flush_count = 0;
    }

    std::unordered_map<id_t, std::vector<id_t> > ComputeGq(int* gt, size_t S) 
    {
        std::unordered_map<id_t, std::vector<id_t> > G;
        std::unordered_set<id_t> Vq;
        for(int i = 0; i < S; ++i){
            Vq.insert(gt[i]);
        }
        for(int i = 0; i < S; ++i){
            int u = gt[i];
            if(u >= max_elements || u >= Graph.size()) {
                continue;
            }
            auto [ids, sz, st] = getNeighbors(u);
            for (int j = st; j < st + sz; ++j){
                id_t v = ids[j];
                if(v >= max_elements) {
                    continue;
                }
                if(Vq.find(v) == Vq.end()){
                    continue;
                }
                G[u].push_back(v);
            }
        }

        return G;
    }

    // Helper struct for returning both H and node_idx_to_group
    struct HardnessResult {
        std::vector<std::vector<uint16_t> > H;
        std::vector<int> node_idx_to_group;
    };
    
    // Optimized CalculateHardness with grouping - returns both H and mapping
    HardnessResult CalculateHardnessGroupedWithMapping(int* gt, size_t Nq, size_t Kh, size_t S, T* query_data) {
        HardnessResult result;
        
        // Step 1: Group nodes by 2-hop reachability
        auto groups = GroupNodesByReachability(this, gt, std::min(Nq, S), 2);
        size_t m = groups.size();
        size_t total_nodes = std::min(Nq, S);
        
        // Only use grouping if it significantly reduces the matrix size (at least 30% reduction)
        // This ensures we get the expected 84% computation reduction (from ~100 to ~40 groups)
        if(m == 0 || m >= total_nodes * 0.7) {
            // Fallback to original if grouping fails or doesn't reduce enough
            result.H = CalculateHardness(gt, Nq, Kh, S);
            result.node_idx_to_group.clear();
            return result;
        }
        
        // Step 2: Build efficient mappings (optimized to reduce map lookups)
        std::unordered_map<int, int> node_to_group_map;
        node_to_group_map.reserve(total_nodes);  // Pre-allocate to reduce rehashing
        result.node_idx_to_group.resize(Nq, -1);
        
        // Build node_to_group_map and node_idx_to_group in one pass
        for(size_t group_id = 0; group_id < groups.size(); ++group_id) {
            for(int node_id : groups[group_id]) {
                node_to_group_map[node_id] = group_id;
            }
        }
        
        // Build node_idx_to_group: for each node in gt, find its group
        // Use direct array access instead of map lookup for better performance
        for(int idx = 0; idx < (int)total_nodes; ++idx) {
            int node_id = gt[idx];
            auto it = node_to_group_map.find(node_id);
            if(it != node_to_group_map.end()) {
                result.node_idx_to_group[idx] = it->second;
            }
        }
        
        // Step 3: Build reduced graph Gq_grouped efficiently
        // Build Gq_grouped directly from groups without recomputing Gq
        std::unordered_map<int, std::vector<int> > Gq_grouped;
        Gq_grouped.reserve(m);  // Pre-allocate
        
        // For each group, check connections to other groups using representative nodes
        // Optimize: reduce memory allocations and improve cache locality
        for(size_t group_id = 0; group_id < groups.size(); ++group_id) {
            if(groups[group_id].empty()) continue;
            
            int u = groups[group_id][0];
            if(u >= max_elements) continue;
            
            std::unordered_set<int> connected_groups;
            connected_groups.reserve(std::min(m, (size_t)16));  // Optimize: smaller reserve
            
            try {
                auto [neighbors, sz, st] = getNeighbors(u);
                
                for(int j = st; j < st + sz; ++j) {
                    int v = neighbors[j];
                    if(v >= max_elements) continue;
                    
                    auto it = node_to_group_map.find(v);
                    if(it != node_to_group_map.end()) {
                        int v_group = it->second;
                        
                        if(v_group != (int)group_id && connected_groups.find(v_group) == connected_groups.end()) {
                            Gq_grouped[group_id].push_back(v_group);
                            connected_groups.insert(v_group);
                        }
                    }
                }
            } catch(...) {
                continue;
            }
        }
        
        // Step 4: Calculate hardness matrix for groups (m x m)
        std::vector<std::vector<uint16_t> > H_grouped;
        H_grouped.resize(m);
        for(size_t i = 0; i < m; ++i) {
            H_grouped[i].resize(m, ngfixlib::EH_INF);
        }
        
        // Initialize: groups are reachable to themselves
        for(size_t i = 0; i < m; ++i) {
            H_grouped[i][i] = i;
        }
        
        // Direct connections between groups
        for(auto [group_id, neighbor_groups] : Gq_grouped) {
            for(int neighbor_group_id : neighbor_groups) {
                if(group_id < m && neighbor_group_id >= 0 && neighbor_group_id < (int)m) {
                    size_t g1 = group_id;
                    size_t g2 = (size_t)neighbor_group_id;
                    H_grouped[g1][g2] = std::max(g1, g2);
                }
            }
        }
        
        // Transitive closure
        for(size_t h = 0; h < m; ++h) {
            for(size_t i = 0; i < m; ++i) {
                if(H_grouped[i][h] != ngfixlib::EH_INF) {
                    for(size_t j = 0; j < m; ++j) {
                        if(H_grouped[h][j] != ngfixlib::EH_INF) {
                            uint16_t max_val = std::max(H_grouped[i][h], H_grouped[h][j]);
                            uint16_t new_hardness = std::max({(uint16_t)i, (uint16_t)j, (uint16_t)h, max_val});
                            if(H_grouped[i][j] == ngfixlib::EH_INF || new_hardness < H_grouped[i][j]) {
                                H_grouped[i][j] = new_hardness;
                            }
                        }
                    }
                }
            }
        }
        
        // Step 5: Map back to original Nq x Nq matrix (only map nodes in groups)
        result.H.resize(Nq);
        for(int i = 0; i < (int)Nq; ++i){
            result.H[i].resize(Nq, ngfixlib::EH_INF);
        }
        
        // Pre-compute which indices have groups to avoid repeated checks
        std::vector<int> valid_indices;
        valid_indices.reserve(total_nodes);  // Pre-allocate
        for(int i = 0; i < (int)total_nodes; ++i) {  // Only check up to total_nodes
            if(result.node_idx_to_group[i] >= 0) {
                valid_indices.push_back(i);
            }
        }
        
        // Map group hardness to node pairs - only for nodes in groups
        // Use direct array access for better performance
        size_t num_valid = valid_indices.size();
        for(size_t idx_i = 0; idx_i < num_valid; ++idx_i) {
            int i = valid_indices[idx_i];
            int g_i = result.node_idx_to_group[i];
            if(g_i < 0 || g_i >= (int)m) continue;
            
            for(size_t idx_j = 0; idx_j < num_valid; ++idx_j) {
                int j = valid_indices[idx_j];
                int g_j = result.node_idx_to_group[j];
                if(g_j < 0 || g_j >= (int)m) continue;
                
                result.H[i][j] = H_grouped[g_i][g_j];
            }
        }
        
        return result;
    }
    
    // Optimized CalculateHardness with grouping (backward compatibility)
    std::vector<std::vector<uint16_t> > CalculateHardnessGrouped(int* gt, size_t Nq, size_t Kh, size_t S, T* query_data) {
        auto result = CalculateHardnessGroupedWithMapping(gt, Nq, Kh, S, query_data);
        return result.H;
    }

    // Original CalculateHardness (fallback)
    std::vector<std::vector<uint16_t> > CalculateHardness(int* gt, size_t Nq, size_t Kh, size_t S) 
    {
        auto Gq = ComputeGq(gt, S);
        std::unordered_map<id_t, uint16_t> p2rank;
        for(int i = 0; i < S; ++i){
            p2rank[gt[i]] = i;
        }
        
        std::vector<std::vector<uint16_t> > H;
        std::bitset<MAX_S> f[S];
        H.resize(Nq);
        for(int i = 0; i < Nq; ++i){
            H[i].resize(Nq, ngfixlib::EH_INF);
        }
        for(int h = 0; h < S; ++h){
            f[h][h] = 1;
            if(h < Nq){
                H[h][h] = h;
            }
        }

        for(auto [u, neighbors] : Gq){
            int i = p2rank[u];
            for(auto v : neighbors){
                int j = p2rank[v];
                f[i][j] = 1;
                if(i < Nq && j < Nq){
                    H[i][j] = std::max(i,j);
                }
            }
        }

        for(int h = 0; h < S; ++h){
            for(int i = 0; i < S; ++i){
                auto last = f[i];
                if(f[i][h]){
                    f[i] |= f[h];
                }
                last ^= f[i];
                if(i < Nq && last.count() > 0){
                    for(int j = 0; j < Nq; ++j){
                        if(last[j] == 1){
                            H[i][j] = std::max(std::max(i,j), h);
                        }
                    }
                }
            }
        }
        return H;
    }

    // Optimized getDefectsFixingEdges: use distance cache to avoid recomputing distances
    // Key optimization: cache distances for all node pairs, reuse throughout the function
    // For the same query, distances between nodes only need to be computed once
    auto getDefectsFixingEdgesOptimized(
        std::bitset<MAX_Nq> f[],
        std::vector<std::vector<uint16_t> >& H,
        T* query, int* gt, size_t Nq, size_t Kh,
        const std::vector<int>* node_idx_to_group_ptr = nullptr,
        std::vector<std::vector<float>>* dist_cache_ptr = nullptr,
        bool min_eh_first = false) {
        
        std::unordered_map<id_t, std::vector<std::pair<id_t, uint16_t> > > new_edges;

        bool use_grouping = (node_idx_to_group_ptr != nullptr && !node_idx_to_group_ptr->empty());
        bool use_cache = (dist_cache_ptr != nullptr);
        
        // Use provided cache or create a local one
        std::vector<std::vector<float>> local_cache;
        std::vector<std::vector<float>>* dist_cache = use_cache ? dist_cache_ptr : &local_cache;
        
        // Iterative approach: repeatedly select pair with max EH value, not max distance
        // Key optimizations:
        // 1. Distance only computed once for all pairs (cached)
        // 2. For grouped case, only compute distances for cross-group pairs (at most group_count * (group_count-1) pairs)
        // 3. Select based on EH matrix value (H[i][j]), not distance
        // 4. Use max-heap to efficiently find max EH value without full sort
        
        // Step 1: Pre-allocate dist_cache if needed (only once)
        if(!use_cache || dist_cache->empty()) {
            dist_cache->resize(Nq);
            for(int i = 0; i < (int)Nq; ++i) {
                (*dist_cache)[i].resize(Nq, -1.0f);
            }
        }
        
        // Step 2: Collect candidate pairs and compute distances in one pass
        // Optimize: use compact structure and reduce memory allocations
        std::vector<std::pair<uint16_t, std::pair<int, int>>> candidates;  // (EH_value, (i, j))
        // Estimate size: for grouped case, much fewer candidates
        size_t est_size = use_grouping ? (Nq * 2) : (Nq * Nq / 2);
        candidates.reserve(est_size);
        
        // Collect candidates and compute distances in one pass (optimize memory access)
        // Optimize: cache group lookups to reduce repeated array access
        const std::vector<int>& group_vec = use_grouping ? *node_idx_to_group_ptr : std::vector<int>();
        
        for(int i = 0; i < (int)Nq; ++i){
            if(use_grouping && group_vec[i] < 0) continue;  // Skip invalid groups early
            int g_i = use_grouping ? group_vec[i] : -1;
            
            for(int j = i + 1; j < (int)Nq; ++j){  // Only process upper triangle (i < j)
                if(f[i][j] == 1) {continue;}
                
                // Skip same-group pairs if using grouping
                if(use_grouping) {
                    int g_j = group_vec[j];
                    if(g_i >= 0 && g_j >= 0 && g_i == g_j) {
                        continue;
                    }
                }
                
                // Get EH value
                uint16_t eh_val = H[i][j];
                
                // Compute distance if not cached (only once)
                if((*dist_cache)[i][j] < 0) {
                    int u = gt[i];
                    int v = gt[j];
                    float d = getDist(u, v);
                    (*dist_cache)[i][j] = d;
                    (*dist_cache)[j][i] = d;  // Cache symmetric distance
                }
                
                candidates.push_back({eh_val, {i, j}});
            }
        }
        
        if(candidates.empty()) {
            return new_edges;
        }
        
        // Step 2: Build heap by EH value
        // min_eh_first=false (default): max-heap, largest EH at top
        // min_eh_first=true: min-heap, smallest EH at top
        auto heap_cmp = [min_eh_first](const auto& a, const auto& b) {
            return min_eh_first ? (a.first > b.first) : (a.first < b.first);
        };
        std::make_heap(candidates.begin(), candidates.end(), heap_cmp);

        // Step 3: Iteratively select pair with max/min EH value
        size_t iterations = 0;
        while(!candidates.empty()) {
            iterations++;

            // Get the pair with max/min EH value - O(1) to access, O(log n) to pop
            std::pop_heap(candidates.begin(), candidates.end(), heap_cmp);
            auto [eh_val, ij] = candidates.back();
            candidates.pop_back();
            
            auto [i, j] = ij;
            
            // Check if still unconnected (may have been connected by transitive closure)
            if(f[i][j] == 1) {
                continue;  // Skip, already connected
            }
            
            // Add the edge (pair with max EH)
            int u = gt[i];
            int v = gt[j];
            new_edges[u].push_back({v, eh_val});  // Use cached eh_val instead of H[i][j]
            
            f[i][j] = 1;
            
            // Update transitive closure efficiently - optimize inner loop
            // Use bitset operations which are very fast
            for(int k = 0; k < (int)Nq; ++k){
                if(f[k][i]){
                    f[k] |= f[j];
                }
            }
            
            // Periodically clean up heap: remove candidates that are now connected
            // Optimize: do cleanup less frequently (every 100 iterations) to reduce overhead
            if(candidates.size() > 200 && iterations % 100 == 0) {
                // Rebuild heap with only unconnected pairs
                size_t write_idx = 0;
                for(size_t read_idx = 0; read_idx < candidates.size(); ++read_idx) {
                    auto [eh, ij_pair] = candidates[read_idx];
                    auto [ii, jj] = ij_pair;
                    if(f[ii][jj] == 0) {  // Still unconnected
                        if(write_idx != read_idx) {
                            candidates[write_idx] = candidates[read_idx];
                        }
                        write_idx++;
                    }
                }
                candidates.resize(write_idx);
                if(!candidates.empty()) {
                    std::make_heap(candidates.begin(), candidates.end(), heap_cmp);
                }
            }
        }
        
        return new_edges;
    }

    // Original getDefectsFixingEdges
    auto getDefectsFixingEdges(
        std::bitset<MAX_Nq> f[],
        std::vector<std::vector<uint16_t> >& H,
        T* query, int* gt, size_t Nq, size_t Kh) {
        
        std::unordered_map<id_t, std::vector<std::pair<id_t, uint16_t> > > new_edges;

        std::vector<std::pair<float, std::pair<int,int> > > vs;
        for(int i = 0; i < (int)Nq; ++i){
            for(int j = 0; j < (int)Nq; ++j){
                if(f[i][j] == 1) {continue;}
                int u = gt[i];
                int v = gt[j]; 
                float d = getDist(u, v);
                vs.push_back({d,{i,j}});
            }
        }
        std::sort(vs.begin(), vs.end());

        for(auto [d, e] : vs){
            int s = e.first;
            int t = e.second;
            if(f[s][t] == 1) {continue;}

            int u = gt[s];
            int v = gt[t];

            new_edges[u].push_back({v, H[s][t]});

            f[s][t] = 1;
            for(int i = 0; i < (int)Nq; ++i){
                if(f[i][s]){
                    f[i] |= f[t];
                }
            }
        }
        return new_edges;
    }

    // Optimized NGFix with grouped EH calculation
    // Returns the number of edges actually attempted to add
    size_t NGFixOptimized(T* query, int* gt, size_t Nq = 100, size_t Kh = 100, bool min_eh_first = false) {
        fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
        if(Nq > MAX_Nq) {
            throw std::runtime_error("Error: Nq >= MAX_Nq.");
        }

        // Create distance cache that can be reused throughout this query's processing
        // This cache will be used in getDefectsFixingEdgesOptimized to avoid recomputing distances
        std::vector<std::vector<float>> dist_cache;

        // Use grouped hardness calculation with mapping
        auto hardness_result = CalculateHardnessGroupedWithMapping(gt, Nq, Kh, std::min(MAX_S, 2*Nq), query);
        auto& H = hardness_result.H;
        auto& node_idx_to_group = hardness_result.node_idx_to_group;

        std::bitset<MAX_Nq> f[Nq];
        for(int i = 0; i < (int)Nq; ++i){
            for(int j = 0; j < (int)Nq; ++j){
                f[i][j] = (H[i][j] <= Kh) ? 1 : 0;
            }
        }

        // Pass grouping info and distance cache to optimize distance calculations
        const std::vector<int>* group_ptr = node_idx_to_group.empty() ? nullptr : &node_idx_to_group;
        auto new_edges = getDefectsFixingEdgesOptimized(f, H, query, gt, Nq, Kh, group_ptr, &dist_cache, min_eh_first);

        size_t ts = current_timestamp.fetch_add(1);

        // Count edges attempted to add
        size_t edges_added = 0;

        // Use timed lock: wait up to 100us for write lock, retry up to 3 times
        for(auto [u, vs] : new_edges) {
            for (int attempt = 0; attempt < 3; ++attempt) {
                std::unique_lock<std::shared_mutex> lock(node_locks[u], std::try_to_lock);
                if (lock.owns_lock()) {
                    // Lazy cleanup: remove stale edges to deleted nodes while we hold the lock
                    if (lazy_delete_enabled.load(std::memory_order_relaxed)) {
                        auto [outs, sz, st] = getNeighbors(u);
                        uint8_t ngfix_sz_u = GET_NGFIX_SZ((uint8_t*)outs);
                        uint8_t ngfix_cap_u = GET_NGFIX_CAPACITY((uint8_t*)outs);
                        bool has_stale = false;
                        for (int j = ngfix_cap_u - ngfix_sz_u; j < ngfix_cap_u; ++j) {
                            if (is_deleted(outs[j + 1])) { has_stale = true; break; }
                        }
                        if (has_stale) {
                            std::vector<id_t> clean_ngfix;
                            for (int j = ngfix_cap_u - ngfix_sz_u; j < ngfix_cap_u; ++j) {
                                id_t nid = outs[j + 1];
                                if (nid < max_elements && !is_deleted(nid)) {
                                    clean_ngfix.push_back(nid);
                                }
                            }
                            Graph[u].replace_ngfix_neighbors(clean_ngfix);
                        }
                    }
                    for(auto [v, eh] : vs) {
                        if(Graph[u].add_ngfix_neighbors(v, eh, MEX)) {
                            edges_added++;
                        }
                    }
                    break;
                }
                // Brief spin before retry
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }

        // Clear distance cache after processing this query (memory cleanup)
        dist_cache.clear();
        return edges_added;
    }

    // Original NGFix
    void NGFix(T* query, int* gt, size_t Nq = 100, size_t Kh = 100) {
        fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
        if(Nq > MAX_Nq) {
            throw std::runtime_error("Error: Nq >= MAX_Nq.");
        }
        auto H = CalculateHardness(gt, Nq, Kh, std::min(MAX_S, 2*Nq));
        std::bitset<MAX_Nq> f[Nq];
        for(int i = 0; i < (int)Nq; ++i){
            for(int j = 0; j < (int)Nq; ++j){
                f[i][j] = (H[i][j] <= Kh) ? 1 : 0;
            }
        }
        auto new_edges = getDefectsFixingEdges(f, H, query, gt, Nq, Kh);
        
        size_t ts = current_timestamp.fetch_add(1);
        
        // Use timed lock with retry for original NGFix
        for(auto [u, vs] : new_edges) {
            for (int attempt = 0; attempt < 3; ++attempt) {
                std::unique_lock<std::shared_mutex> lock(node_locks[u], std::try_to_lock);
                if (lock.owns_lock()) {
                    for(auto [v, eh] : vs) {
                        Graph[u].add_ngfix_neighbors(v, eh, MEX);
                    }
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
    }

    // Blocking NGFix used by the periodic NGFix rebuild. The foreground path
    // keeps the try-lock variant above.
    void NGFixBlocking(T* query, int* gt, size_t Nq = 100, size_t Kh = 100) {
        fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
        if(Nq > MAX_Nq) {
            throw std::runtime_error("Error: Nq >= MAX_Nq.");
        }
        auto H = CalculateHardness(gt, Nq, Kh, std::min(MAX_S, 2*Nq));
        std::bitset<MAX_Nq> f[Nq];
        for(int i = 0; i < (int)Nq; ++i){
            for(int j = 0; j < (int)Nq; ++j){
                f[i][j] = (H[i][j] <= Kh) ? 1 : 0;
            }
        }
        auto new_edges = getDefectsFixingEdges(f, H, query, gt, Nq, Kh);
        for(auto [u, vs] : new_edges) {
            std::unique_lock<std::shared_mutex> lock(node_locks[u]);
            for(auto [v, eh] : vs) {
                Graph[u].add_ngfix_neighbors(v, eh, MEX);
            }
        }
    }

    void PartialRemoveEdges(float r) {
        fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
        const size_t upper = n.load();
        for(size_t i = 0; i < upper; ++i) {
            std::unique_lock<std::shared_mutex> lock(node_locks[i]);
            auto neighbors = Graph[i].neighbors;
            std::vector<id_t> new_neighbors;
            uint8_t ngfix_sz = GET_NGFIX_SZ((uint8_t*)neighbors);
            uint8_t ngfix_capacity = GET_NGFIX_CAPACITY((uint8_t*)neighbors);
            if(ngfix_sz == 0) {
                continue;
            }
            int st = ngfix_capacity - ngfix_sz;
            for(int j = st; j < std::max(1, (int)(ngfix_sz * (1.0 - r))) + st; ++j) {
                new_neighbors.push_back(neighbors[j + 1]);
            }
            Graph[i].replace_ngfix_neighbors(new_neighbors);
        }
    }

    std::vector<id_t> searchCloserPoints(T* query_data, size_t ef, size_t u, size_t& ndc) {
        Search_QuadHeap q0(ef, visited_list_pool_);
        auto q = &q0;
        std::vector<id_t> res;
        float dist_u_q = getQueryDist(u, query_data);
        q->push(u, dist_u_q, is_deleted(u));
        q->set_visited(u);
        while (!q->is_empty()) {
            std::pair<float, id_t> current_node_pair = q->get_next_id();
            id_t current_node_id = current_node_pair.second;
            float candidate_dist = -current_node_pair.first;
            if (candidate_dist > q->get_dist_bound()) break;
            if(current_node_id >= max_elements || current_node_id >= node_locks.size()) break;
            std::shared_lock<std::shared_mutex> lock(node_locks[current_node_id]);
            auto [outs, sz, st] = getNeighbors(current_node_id);
            for (int i = st; i < st + sz; ++i) {
                id_t candidate_id = outs[i];
                if(candidate_id >= max_elements) continue;
                if(i < st + sz - 1) q->prefetch_visited_list(outs[i + 1]);
                if (!q->is_visited(candidate_id)) {
                    q->set_visited(candidate_id);
                    float dist = getQueryDist(candidate_id, query_data);
                    if(dist < dist_u_q && !is_deleted(candidate_id)) res.push_back(candidate_id);
                    q->push(candidate_id, dist, is_deleted(candidate_id));
                    ndc += 1;
                }
            }
        }
        q->releaseVisitedList();
        return res;
    }

    void RFix(T* query, int* gt, size_t Nq = 10, size_t efC = 1500) {
        fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
        size_t ndc = 0;
        auto result = searchKnn(query, 1, Nq, ndc);
        if (result.empty()) return;
        id_t ANN = result[0].second;
        float d1 = result[0].first;
        float d2 = getQueryDist(gt[Nq - 1], query);
        if(d1 > d2) {
            auto res = searchCloserPoints(query, efC, ANN, ndc);
            id_t u = ANN;
            std::vector<std::pair<float, id_t>> candidates;
            for(auto i : res) candidates.push_back({getDist(u, i), i});
            std::sort(candidates.begin(), candidates.end());
            auto neighbors = getNeighborsByHeuristic(candidates, 6);
            std::unique_lock<std::shared_mutex> lock(node_locks[u]);
            for(auto [d, v] : neighbors) {
                Graph[u].add_ngfix_neighbors(v, MAX_S + 1, MEX);
            }
        }
    }

    // NGFix periodic delete cleanup: same steps as HNSW_NGFix::DeleteAllFlagPointsByNGFix.
    void DeleteAllFlagPointsByNGFix(size_t efC_delete = 500, size_t Threads = 32) {
        std::unordered_set<id_t> ids;
        {
            std::unique_lock<std::shared_mutex> lock(delete_lock);
            ids = delete_ids;
            delete_ids.clear();
        }
        std::unordered_map<id_t, std::unordered_set<id_t>> deleted_node_neighbors;
        for(auto deleted_id : ids) {
            if(deleted_id >= n.load()) continue;
            deleted_node_neighbors[deleted_id] = std::unordered_set<id_t>();
            std::shared_lock<std::shared_mutex> lock(node_locks[deleted_id]);
            auto [outs, sz, st] = getNeighbors(deleted_id);
            for(int j = st; j < st + sz; ++j) {
                id_t neighbor_id = outs[j];
                if(neighbor_id < n.load() && ids.find(neighbor_id) == ids.end()) {
                    deleted_node_neighbors[deleted_id].insert(neighbor_id);
                }
            }
        }
        const size_t upper = n.load();
        #pragma omp parallel num_threads(Threads)
        {
          fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
          #pragma omp for schedule(dynamic)
          for(size_t i = 0; i < upper; ++i) {
            if(ids.find(i) != ids.end()) continue;
            std::shared_lock<std::shared_mutex> lock_i(node_locks[i]);
            auto [i_outs, i_sz, i_st] = getNeighbors(i);
            for(int j = i_st; j < i_st + i_sz; ++j) {
                id_t neighbor_id = i_outs[j];
                if(neighbor_id < upper && ids.find(neighbor_id) != ids.end()) {
                    #pragma omp critical
                    {
                        auto it = deleted_node_neighbors.find(neighbor_id);
                        if(it != deleted_node_neighbors.end()) it->second.insert(i);
                    }
                }
            }
          }
        }
        #pragma omp parallel num_threads(Threads)
        {
          fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
          #pragma omp for schedule(dynamic)
          for(size_t i = 0; i < upper; ++i) {
            std::unique_lock<std::shared_mutex> lock_i(node_locks[i]);
            if(ids.find(i) != ids.end()) {
                Graph[i].delete_node();
            } else {
                auto [outs, sz, st] = getNeighbors(i);
                uint8_t ngfix_sz = GET_NGFIX_SZ((uint8_t*)outs);
                uint8_t ngfix_capacity = GET_NGFIX_CAPACITY((uint8_t*)outs);
                uint8_t base_sz = sz - ngfix_sz;
                std::vector<id_t> new_neighbors;
                for(int j = ngfix_capacity - ngfix_sz; j < ngfix_capacity; ++j) {
                    if(ids.find(outs[j + 1]) == ids.end()) new_neighbors.push_back(outs[j + 1]);
                }
                std::vector<std::pair<float, id_t>> new_neighbors2;
                for(int j = ngfix_capacity; j < ngfix_capacity + base_sz; ++j) {
                    if(ids.find(outs[j + 1]) == ids.end()) new_neighbors2.push_back({0, outs[j + 1]});
                }
                Graph[i].replace_ngfix_neighbors(new_neighbors);
                Graph[i].replace_base_graph_neighbors(new_neighbors2);
            }
          }
        }
        std::vector<id_t> v_ids(ids.begin(), ids.end());
        #pragma omp parallel for schedule(dynamic) num_threads(Threads)
        for(size_t i = 0; i < v_ids.size(); ++i) {
            id_t deleted_id = v_ids[i];
            auto found = deleted_node_neighbors.find(deleted_id);
            if(found == deleted_node_neighbors.end() || found->second.empty()) continue;
            std::vector<std::pair<float, id_t>> neighbor_distances;
            for(auto neighbor_id : found->second) {
                if(neighbor_id < n.load() && !is_deleted(neighbor_id)) {
                    neighbor_distances.push_back({getDist(deleted_id, neighbor_id), neighbor_id});
                }
            }
            std::sort(neighbor_distances.begin(), neighbor_distances.end());
            if(neighbor_distances.empty()) continue;
            size_t max_gt_size = 80;
            if(neighbor_distances.size() < 30) max_gt_size = std::min(neighbor_distances.size(), (size_t)50);
            else if(neighbor_distances.size() < 50) max_gt_size = 60;
            size_t gt_size = std::min(neighbor_distances.size(), max_gt_size);
            std::vector<int> gt(gt_size);
            for(size_t idx = 0; idx < gt_size; ++idx) gt[idx] = neighbor_distances[idx].second;
            size_t Nq, Kh;
            if(gt_size <= 10) { Nq = gt_size; Kh = gt_size; }
            else if(gt_size <= 20) { Nq = std::min(gt_size, (size_t)15); Kh = Nq; }
            else if(gt_size <= 40) { Nq = std::min(gt_size, (size_t)30); Kh = Nq; }
            else { Nq = std::min(gt_size, (size_t)50); Kh = Nq; }
            T* deleted_data = getData(deleted_id);
            NGFixBlocking(deleted_data, gt.data(), Nq, Kh);
            if(gt_size >= 10) {
                size_t Nq2 = std::min(gt_size, (size_t)10);
                NGFixBlocking(deleted_data, gt.data(), Nq2, Nq2);
            }
            if(gt_size >= 5) {
                RFix(deleted_data, gt.data(), std::min(gt_size, (size_t)10), efC_delete);
            }
        }
    }

    // Get incoming edges for a node (for deletion)
    std::vector<id_t> GetIncomingEdges(id_t node_id, size_t max_hops = 2) {
        std::vector<id_t> incoming;
        std::unordered_set<id_t> visited;
        
        // Method 1: Two-hop local scan
        std::queue<std::pair<id_t, int> > bfs_queue;
        bfs_queue.push({node_id, 0});
        visited.insert(node_id);
        
        while(!bfs_queue.empty()) {
            auto [current, hops] = bfs_queue.front();
            bfs_queue.pop();
            
            if(hops >= max_hops) continue;
            
            if(current >= max_elements) continue;
            
            try {
                auto [neighbors, sz, st] = getNeighbors(current);
                for(int i = st; i < st + sz; ++i) {
                    id_t neighbor = neighbors[i];
                    if(neighbor >= max_elements) continue;
                    
                    // Check if neighbor has edge to node_id
                    std::shared_lock <std::shared_mutex> lock(node_locks[neighbor]);
                    auto [neighbor_neighbors, neighbor_sz, neighbor_st] = getNeighbors(neighbor);
                    for(int j = neighbor_st; j < neighbor_st + neighbor_sz; ++j) {
                        if(neighbor_neighbors[j] == node_id) {
                            incoming.push_back(neighbor);
                            break;
                        }
                    }
                    
                    if(visited.find(neighbor) == visited.end() && hops < max_hops - 1) {
                        visited.insert(neighbor);
                        bfs_queue.push({neighbor, hops + 1});
                    }
                }
            } catch(...) {
                continue;
            }
        }
        
        return incoming;
    }

    void AKNNGroundTruth(T* query, int* gt, size_t k, size_t efC) {
        size_t ndc = 0;
        auto result = searchKnn(query, k, efC, ndc);
        for(int i = 0; i < k; ++i) {
            gt[i] = result[i].second;
        }
    }

    void SetEntryPoint() {
        T* centroid = new T[dim];
        memset(centroid, 0, sizeof(T)*dim);
        for(int i = 0; i < n; ++i) {
            if(is_deleted(i)) {continue;}
            auto data = getData(i);
            for(int d = 0; d < dim; ++d) {
                centroid[d] += data[d];
            }
        }

        for(int d = 0; d < dim; ++d) {
            centroid[d] /= n;
        }

        id_t ep = 0;
        float min_dis = std::numeric_limits<float>::max();
        for(int i = 0; i < n; ++i) {
            auto dis = space->dist_func(centroid, getData(i));
            if(dis < min_dis) {
                min_dis = dis;
                ep = i;
            }
        }
        entry_point = ep;
        delete []centroid;
    }

    std::vector<std::pair<float, id_t> > searchKnnBaseGraphConstruction(T* query_data, size_t k, size_t ef, size_t& ndc) {
        if(ef < k) {
            throw std::runtime_error("Error: efs < k.");
        }
        ngfixlib::Search_QuadHeap q0(ef, visited_list_pool_);
        auto q = &q0;

        if(entry_point >= max_elements || entry_point >= node_locks.size()) {
            return std::vector<std::pair<float, id_t>>();
        }

        float dist = getDist(entry_point, query_data);
        q->push(entry_point, dist, is_deleted(entry_point));
        q->set_visited(entry_point);
        while (!q->is_empty()) {
            std::pair<float, id_t> current_node_pair = q->get_next_id();
            id_t current_node_id = current_node_pair.second;

            float candidate_dist = -current_node_pair.first;
            bool flag_stop_search;
            flag_stop_search = candidate_dist > q->get_dist_bound();

            if (flag_stop_search) {
                break;
            }
            
            if(current_node_id >= max_elements || current_node_id >= node_locks.size()) {
                break;
            }
            
            auto lock_wait_start = std::chrono::steady_clock::now();
            std::shared_lock <std::shared_mutex> lock(node_locks[current_node_id]);
            RecordNodeLockWait(std::chrono::steady_clock::now() - lock_wait_start);
            auto [outs, sz, st] = getBaseGraphNeighbors(current_node_id);

            for (int i = st; i < st + sz; ++i) {
                id_t candidate_id = outs[i];
                if(candidate_id >= max_elements) {
                    continue;
                }
                if(i < st + sz - 1) {
                    q->prefetch_visited_list(outs[i+1]);
                }

                if (!q->is_visited(candidate_id)) {
                    q->set_visited(candidate_id);
                    float dist = getDist(candidate_id, query_data);
                    q->push(candidate_id, dist, is_deleted(candidate_id));

                    ndc += 1;
                }
            }
        }
        q->releaseVisitedList();
        auto res = q->get_result(k);

        return res;
    }

    std::vector<std::pair<float, id_t> > searchKnn(T* query_data, size_t k, size_t ef, size_t& ndc) {
        size_t hop_limit = std::numeric_limits<int>::max();
        size_t hop = 0;
        if(ef < k) {
            hop_limit = ef;
            ef = k;
        }

        // Cache atomic checks at function start to avoid repeated loads
        // Use relaxed memory order since these are just feature flags, not synchronization points
        bool lazy_delete_enabled_cached = lazy_delete_enabled.load(std::memory_order_relaxed);
        bool pending_delete_enabled_cached = pending_delete_enabled.load(std::memory_order_relaxed);

        ngfixlib::Search_QuadHeap q0(ef, visited_list_pool_);
        auto q = &q0;
        
        if(entry_point >= max_elements || entry_point >= node_locks.size()) {
            return std::vector<std::pair<float, id_t>>();
        }
        
        // Update entry point access time for lazy delete
        //     candidate 
        //     top_candidate 1000
        // Only update if entry point is marked for deletion (should rarely happen)
        if(lazy_delete_enabled_cached && is_deleted(entry_point)) {
            UpdateNodeAccessTime(entry_point);
        }
        
        // ndc += 1
        float dist = getQueryDist(entry_point, query_data);
        q->push(entry_point, dist, is_deleted(entry_point));
        q->set_visited(entry_point);
        while (!q->is_empty()) {
            if (hop > hop_limit) {
                break;
            }
            std::pair<float, id_t> current_node_pair = q->get_next_id();
            id_t current_node_id = current_node_pair.second;
            if(current_node_id < max_elements && current_node_id < Graph.size()) {
                _mm_prefetch((const char*)&Graph[current_node_id], _MM_HINT_T0);
            }

            float candidate_dist = -current_node_pair.first;
            bool flag_stop_search;
            flag_stop_search = candidate_dist > q->get_dist_bound();

            if (flag_stop_search) {
                break;
            }
            hop += 1;
            
            if(current_node_id >= max_elements || current_node_id >= node_locks.size()) {
                break;
            }
            
            // Update node access time for lazy delete
            // Only update access time if node is marked for deletion
            // This avoids unnecessary map insertions for nodes that are not being deleted
            if(lazy_delete_enabled_cached && is_deleted(current_node_id)) {
                UpdateNodeAccessTime(current_node_id);
            }
            
            // Clean up edges pointing to deleted nodes (sampling to reduce overhead)
            static thread_local size_t cleanup_counter = 0;
            if(lazy_delete_enabled_cached && (cleanup_counter++ % 10 == 0)) {
                CleanupEdgesToDeletedNodes(current_node_id);
            }

            // Check is_pending before acquiring lock (lock-free check)
            bool is_pending = false;
            if(pending_delete_enabled_cached) {
                is_pending = is_pending_node(current_node_id);
            }

            auto lock_wait_start = std::chrono::steady_clock::now();
            std::shared_lock <std::shared_mutex> lock(node_locks[current_node_id]);
            RecordNodeLockWait(std::chrono::steady_clock::now() - lock_wait_start);
            auto [outs, sz, st] = getNeighbors(current_node_id);

            // Early exit if no neighbors to process
            if(sz == 0) {
                continue;
            }

            for (int i = st; i < st + sz; ++i) {
                id_t candidate_id = outs[i];

                if(candidate_id >= max_elements) {
                    continue;
                }

                // Skip deleted nodes during search
                if(is_deleted(candidate_id)) {
                    continue;
                }

                // Prefetch next candidate's visited status and vector data
                if(i < st + sz - 1) {
                    q->prefetch_visited_list(outs[i+1]);
                    id_t next_id = outs[i + 1];
                    if(next_id < max_elements) {
                        if(use_ssd_storage_ && ssd_storage_) {
                            ssd_storage_->PrefetchVector(next_id);
                        } else {
                            const char* data_ptr = vecdata + next_id * size_per_element + 1;
                            _mm_prefetch(data_ptr, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 64, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 128, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 256, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 320, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 384, _MM_HINT_T0);
                        }
                        if(next_id < Graph.size()) {
                            _mm_prefetch((const char*)&Graph[next_id], _MM_HINT_T0);
                        }
                    }
                }

                if (!q->is_visited(candidate_id)) {
                    q->set_visited(candidate_id);
                    float dist = getQueryDist(candidate_id, query_data);
                    q->push(candidate_id, dist, is_deleted(candidate_id));

                    if(is_pending) {
                        RecordInServeEdge(current_node_id, candidate_id);
                    }

                    ndc += 1;
                }
            }
        }
        auto res = finalize_search_results(q, k, ef);
        q->releaseVisitedList();
        return res;
    }

    // Lightweight metrics for predictor features (aligned with collect_features.cc feature_names)
    // Used to build: nef, ndis, nstep, ninsert, nexpand, dclosest, dfurthest, davg, dvar, dp25, dp50, dp75, d_k
    struct LightweightMetrics {
        size_t nstep;        // S - Search steps (pop operations)
        size_t ninsert;      // Number of updates in the NN result set (push that succeed)
        size_t nexpand;      // Nodes popped from candidate PQ and neighbors visited
        float d_k;           // Distance change in last windows (convergence)
    };
    
    std::tuple<std::vector<std::pair<float, id_t> >, size_t, LightweightMetrics> 
    searchKnnWithLightweightMetrics(T* query_data, size_t k, size_t ef, size_t& ndc, float alpha = 0.2f) {
        size_t hop_limit = std::numeric_limits<int>::max();
        size_t hop = 0;
        if(ef < k) {
            hop_limit = ef;
            ef = k;
        }

        // Cache atomic checks at function start to avoid repeated loads
        // Use relaxed memory order since these are just feature flags, not synchronization points
        bool lazy_delete_enabled_cached = lazy_delete_enabled.load(std::memory_order_relaxed);
        bool pending_delete_enabled_cached = pending_delete_enabled.load(std::memory_order_relaxed);

        ngfixlib::Search_QuadHeap q0(ef, visited_list_pool_);
        Search_QuadHeap* q = &q0;
        
        if(entry_point >= max_elements || entry_point >= node_locks.size()) {
            LightweightMetrics empty_metrics = {0, 0, 0, 0.0f};
            return std::make_tuple(std::vector<std::pair<float, id_t>>(), 0, empty_metrics);
        }
        
        float dist = profiledQueryDist(entry_point, query_data);
        q->push(entry_point, dist, is_deleted(entry_point));
        q->set_visited(entry_point);
        
        LightweightMetrics metrics;
        metrics.nstep = 0;
        metrics.ninsert = 0;
        metrics.nexpand = 0;
        metrics.d_k = 0.0f;
        
        float d_worst_prev = std::numeric_limits<float>::max();
        size_t S_0 = std::min((size_t)std::ceil(alpha * ef), (size_t)1000);
        bool early_stage_captured = false;
        const float eps = 1e-6f;
        const size_t window_step = std::max((size_t)1, (size_t)20);
        float d_worst_prev_window = std::numeric_limits<float>::max();
        float d_worst_last_window = std::numeric_limits<float>::max();

        ndc = 1;
        // Sample metrics every N hops to match searchKnn latency (~5ms); fewer calls = less overhead
        const size_t metrics_sample_step = 50;
        float d_worst_cached = std::numeric_limits<float>::max();

        while (!q->is_empty()) {
            if (hop > hop_limit) {
                break;
            }

            if (hop % metrics_sample_step == 0) {
                d_worst_cached = q->get_worst_topk_dist(k);
            }
            float d_worst_current = d_worst_cached;

            if(d_worst_current < d_worst_prev - eps) {
                d_worst_prev = d_worst_current;
            }
            
            if(hop > 0 && (hop % window_step) == 0 && d_worst_current < std::numeric_limits<float>::max()) {
                d_worst_prev_window = d_worst_last_window;
                d_worst_last_window = d_worst_current;
            }
            
            if(!early_stage_captured && hop >= S_0) {
                if(d_worst_current < std::numeric_limits<float>::max()) {
                    early_stage_captured = true;
                }
            }
            
            std::pair<float, id_t> current_node_pair = q->get_next_id();
            id_t current_node_id = current_node_pair.second;
            if(current_node_id < max_elements && current_node_id < Graph.size()) {
                _mm_prefetch((const char*)&Graph[current_node_id], _MM_HINT_T0);
            }

            float candidate_dist = -current_node_pair.first;
            float dist_bound = q->get_dist_bound();
            bool flag_stop_search = candidate_dist > dist_bound;

            if (flag_stop_search) {
                break;
            }
            
            hop += 1;
            
            if(current_node_id >= max_elements || current_node_id >= node_locks.size()) {
                break;
            }
            
            // Update node access time for lazy delete
            // Only update access time if node is marked for deletion
            // This avoids unnecessary map insertions for nodes that are not being deleted
            if(lazy_delete_enabled_cached && is_deleted(current_node_id)) {
                UpdateNodeAccessTime(current_node_id);
            }
            
            // Check if node is pending before acquiring lock (lock-free check)
            bool is_pending = false;
            if(pending_delete_enabled_cached) {
                is_pending = is_pending_node(current_node_id);
            }

            // Clean up edges pointing to deleted nodes (sampling to reduce overhead)
            static thread_local size_t cleanup_counter = 0;
            if(lazy_delete_enabled_cached && (cleanup_counter++ % 10 == 0)) {
                CleanupEdgesToDeletedNodes(current_node_id);
            }

            auto lock_wait_start = std::chrono::steady_clock::now();
            std::shared_lock <std::shared_mutex> lock(node_locks[current_node_id]);
            RecordNodeLockWait(std::chrono::steady_clock::now() - lock_wait_start);
            auto [outs, sz, st] = getNeighbors(current_node_id);

            // Early exit if no neighbors to process
            if(sz == 0) {
                continue;
            }

            for (int i = st; i < st + sz; ++i) {
                id_t candidate_id = outs[i];

                if(candidate_id >= max_elements) {
                    continue;
                }

                // Skip deleted nodes during search
                if(is_deleted(candidate_id)) {
                    continue;
                }

                if(i < st + sz - 1) {
                    q->prefetch_visited_list(outs[i+1]);
                    id_t next_id = outs[i + 1];
                    if(next_id < max_elements) {
                        if(use_ssd_storage_ && ssd_storage_) {
                            ssd_storage_->PrefetchVector(next_id);
                        } else {
                            const char* data_ptr = vecdata + next_id * size_per_element + 1;
                            _mm_prefetch(data_ptr, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 64, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 128, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 256, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 320, _MM_HINT_T0);
                            _mm_prefetch(data_ptr + 384, _MM_HINT_T0);
                        }
                        if(next_id < Graph.size()) {
                            _mm_prefetch((const char*)&Graph[next_id], _MM_HINT_T0);
                        }
                    }
                }
                if (!q->is_visited(candidate_id)) {
                    q->set_visited(candidate_id);
                    float dist = profiledQueryDist(candidate_id, query_data);
                    q->push(candidate_id, dist, is_deleted(candidate_id));

                    if(is_pending) {
                        RecordInServeEdge(current_node_id, candidate_id);
                    }

                    // Update candidate node access time for lazy delete
                    if(lazy_delete_enabled_cached && is_deleted(candidate_id)) {
                        UpdateNodeAccessTime(candidate_id);
                    }
                    
                    ndc += 1;
                }
            }
        }
        
        auto res = finalize_search_results(q, k, ef);
        
        metrics.nstep = hop;
        metrics.nexpand = hop;
        metrics.ninsert = q->insert_count;
        
        float d_worst_final = std::numeric_limits<float>::max();
        if(res.size() >= k) {
            d_worst_final = res[k - 1].first;
        } else if(!res.empty()) {
            d_worst_final = res.back().first;
        }
        if(d_worst_last_window < std::numeric_limits<float>::max() && d_worst_final < std::numeric_limits<float>::max()) {
            metrics.d_k = d_worst_final - d_worst_last_window;
        } else if(d_worst_final < std::numeric_limits<float>::max() && d_worst_prev < std::numeric_limits<float>::max()) {
            metrics.d_k = d_worst_final - d_worst_prev;
        }
        
        q->releaseVisitedList();
        return std::make_tuple(res, ndc, metrics);
    }

    void printGraphInfo() {
        double avg_outdegree = 0;
        double avg_capacity = 0;

        std::cout << "current number of elements: " << n << "\n";
        std::cout << "max number of elements: " << max_elements << "\n";

        for(int i = 0; i < n; ++i) {
            avg_outdegree += GET_SZ((uint8_t*)Graph[i].neighbors);
            avg_capacity += GET_CAPACITY((uint8_t*)Graph[i].neighbors);
        }
        avg_outdegree /= n;
        avg_capacity /= n;
        std::cout << "Average out-degree: " << avg_outdegree << "\n";
        std::cout << "Average Capacity: " << avg_capacity << "\n";
        std::cout << "entry point: " << entry_point << "\n";
    }

    // Test-friendly accessors
    size_t getMEX() const { return MEX; }
    std::shared_mutex& getNodeLock(id_t id) { return node_locks[id]; }
    
    // ========== Pending Delete Mechanism for Expired Additional Edges ==========
    
    // Update pending delete parameters dynamically
    // Note: This is safe to call during execution because:
    // 1. page_num is atomic, so reads/writes are thread-safe
    // 2. PendingDeleteWorker reads page_num at the start of each epoch into a local variable
    // 3. The entire epoch uses the local variable, so changes to page_num only affect the next epoch
    void UpdatePendingDeleteParams(size_t epoch_duration_ms_, size_t page_num_) {
        // Use memory_order_release to ensure the new values are visible to other threads
        epoch_duration_ms.store(epoch_duration_ms_, std::memory_order_release);
        page_num.store(page_num_, std::memory_order_release);
    }
    
    // Get current pending delete parameters
    std::pair<size_t, size_t> GetPendingDeleteParams() {
        return {epoch_duration_ms.load(), page_num.load()};
    }

    void SetPendingDeleteSeed(uint64_t seed) {
        pending_delete_seed.store(seed, std::memory_order_relaxed);
    }

    // Read and reset edge statistics (call once per minute from stats thread)
    struct EdgeStats {
        size_t pending_edges_removed;
        size_t pending_edges_checked;
        size_t pending_nodes_processed;
    };
    EdgeStats GetAndResetEdgeStats() {
        EdgeStats s;
        s.pending_edges_removed = pending_delete_edges_removed.exchange(0);
        s.pending_edges_checked = pending_delete_edges_checked.exchange(0);
        s.pending_nodes_processed = pending_delete_nodes_processed.exchange(0);
        return s;
    }

    void SetRecentNetEdgeChange(int64_t net_change) {
        recent_net_edge_change.store(net_change, std::memory_order_relaxed);
    }

    // Get total ngfix edges across all nodes (expensive, use sparingly)
    size_t GetTotalNgfixEdges() {
        size_t total = 0;
        size_t current_n = n.load();
        for(size_t i = 0; i < current_n && i < max_elements; ++i) {
            if(is_deleted(i)) continue;
            try {
                std::shared_lock<std::shared_mutex> lock(node_locks[i], std::try_to_lock);
                if(!lock.owns_lock()) continue;
                auto [neighbors, sz, st] = getNeighbors(i);
                uint8_t ngfix_sz = GET_NGFIX_SZ((uint8_t*)neighbors);
                total += ngfix_sz;
            } catch(...) {}
        }
        return total;
    }

    // Start pending delete background thread
    void StartPendingDelete(size_t epoch_duration_ms_ = 1000, size_t page_num_ = 10) {
        if(pending_delete_enabled.load()) {
            return;  // Already started
        }
        
        epoch_duration_ms.store(epoch_duration_ms_);
        page_num.store(page_num_);
        pending_delete_enabled.store(true);
        drain_pending_delete_on_stop.store(false);
        should_stop_pending_delete.store(false);
        
        // Reset statistics
        total_set_check_count.store(0, std::memory_order_relaxed);
        total_set_insert_count.store(0, std::memory_order_relaxed);
        total_set_check_time_ns.store(0, std::memory_order_relaxed);
        total_set_insert_time_ns.store(0, std::memory_order_relaxed);
        
        pending_delete_thread = std::thread([this]() {
            this->PendingDeleteWorker();
        });
    }
    
    // Stop pending delete background thread
    void StopPendingDelete(bool wait_for_cleanup = false) {
        if(!pending_delete_enabled.load()) {
            return;
        }
        
        drain_pending_delete_on_stop.store(wait_for_cleanup);
        should_stop_pending_delete.store(true);
        
        if(wait_for_cleanup) {
            // Wait for current epoch to finish and cleanup to complete
            if(pending_delete_thread.joinable()) {
                pending_delete_thread.join();
            }
            // Now disable pending delete after cleanup
            pending_delete_enabled.store(false);
        } else {
            // Immediately disable pending delete (stops checks, but doesn't wait for cleanup)
            // This keeps the graph structure unchanged (additional edges remain)
            pending_delete_enabled.store(false);
            if(pending_delete_thread.joinable()) {
                pending_delete_thread.join();
            }
        }
    }
    
    // Start lazy delete background thread (for node deletion)
    void StartLazyDelete() {
        if(lazy_delete_enabled.load()) {
            return;  // Already started
        }
        
        lazy_delete_enabled.store(true);
        drain_lazy_delete_on_stop.store(false);
        should_stop_lazy_delete.store(false);
        
        lazy_delete_thread = std::thread([this]() {
            this->LazyDeleteWorker();
        });
    }
    
    // Stop lazy delete background thread
    void StopLazyDelete(bool wait_for_cleanup = false) {
        if(!lazy_delete_enabled.load()) {
            return;
        }
        
        drain_lazy_delete_on_stop.store(wait_for_cleanup);
        should_stop_lazy_delete.store(true);
        
        if(wait_for_cleanup) {
            // Process remaining nodes in heap before stopping
            if(lazy_delete_thread.joinable()) {
                lazy_delete_thread.join();
            }
            size_t purged = PurgeAllDeletedAdjacency();
            std::cout << "[LazyDelete] shutdown adjacency purge removed "
                      << purged << " stale edges" << std::endl;
            lazy_delete_enabled.store(false);
        } else {
            lazy_delete_enabled.store(false);
            if(lazy_delete_thread.joinable()) {
                lazy_delete_thread.join();
            }
        }
    }
    
    // Background worker thread for lazy delete
    void LazyDeleteWorker() {
        while(true) {
            auto cycle_start = std::chrono::steady_clock::now();
            const bool stopping = should_stop_lazy_delete.load();
            const bool draining = drain_lazy_delete_on_stop.load();
            if(stopping && !draining) break;
            
            // Process nodes that haven't been accessed in the last 1 second
            auto cutoff_time = std::chrono::steady_clock::now() - std::chrono::seconds(1);
            std::vector<id_t> nodes_to_delete;
            
            {
                std::unique_lock<std::shared_mutex> lock(lazy_delete_lock);
                while(!lazy_delete_heap.empty()) {
                    const auto& top = lazy_delete_heap.top();
                    
                    // Check if node hasn't been accessed in last 1 second
                    if((stopping && draining) || top.last_access_time < cutoff_time) {
                        nodes_to_delete.push_back(top.node_id);
                        lazy_delete_heap.pop();
                    } else {
                        // All remaining nodes have been accessed recently, stop
                        break;
                    }
                }
            }
            
            // Perform real deletion for nodes that haven't been accessed
            for(id_t node_id : nodes_to_delete) {
                try {
                    fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
                    RealDeleteNode(node_id);
                } catch(...) {
                    // Skip if error
                    continue;
                }
            }

            // StopLazyDelete(true) sets the flag and joins this worker.  In
            // that state the collection above ignores the grace cutoff and
            // drains the entire heap before the worker exits.
            if(stopping) break;
            
            // Sleep until next second
            auto cycle_end = std::chrono::steady_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                cycle_end - cycle_start).count();
            auto sleep_time_ms = 1000 - elapsed;
            if(sleep_time_ms > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(sleep_time_ms));
            }
        }
    }
    
    // Background worker thread for pending delete
    void PendingDeleteWorker() {
        while(!should_stop_pending_delete.load()) {
            // Read parameters at the start of each epoch into local variables
            // This ensures the entire epoch uses consistent values, even if parameters
            // are modified during the epoch execution
            size_t epoch_ms = epoch_duration_ms.load(std::memory_order_acquire);
            size_t pages = page_num.load(std::memory_order_acquire);
            
            // Step 1: Randomly select pages and mark nodes in those pages as pending delete
            {
                fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
                MarkNodesForDeletionByPages(pages);
            }
            
            // Step 2: Clear in-serve edges from previous epoch
            // Note: We don't flush thread buffers here - they will be flushed naturally
            // when threads access them next time (epoch check will trigger flush)
            clear_inserve_edges();
            
            // Step 3: Wait for the epoch to allow queries to access nodes and record in-serve edges
            std::this_thread::sleep_for(std::chrono::milliseconds(epoch_ms));
            
            const bool stopping = should_stop_pending_delete.load();
            if(stopping && !drain_pending_delete_on_stop.load()) {
                break;
            }
            
            // Step 5: At epoch end, remove additional edges that are not in in-serve set
            {
                fairness::BusyTimer maintenance_timer(maintenance_busy_ns);
                CleanupPendingDeleteEdges();
            }
            
            // Step 6: Flush dirty pages to SSD (if using SSD storage)
            if(use_ssd_storage_ && ssd_storage_) {
                ssd_storage_->FlushDirtyPages();
            }
            
            // Step 6: Clear pending_delete_nodes for next epoch
            clear_pending_node();

            current_epoch.fetch_add(1);
            if(stopping) break;
        }
    }
    
    // Mark nodes from randomly selected pages as pending delete
    void MarkNodesForDeletionByPages(size_t num_pages) {
        size_t num_nodes = n.load();
        if(num_nodes == 0) return;
        
        // Calculate total number of pages
        size_t total_pages = (num_nodes + nodes_per_page - 1) / nodes_per_page;
        if(total_pages == 0) return;
        
        num_pages = std::min(num_pages, total_pages);
        
        // Randomly select pages
        const uint64_t epoch = current_epoch.load(std::memory_order_relaxed);
        std::seed_seq page_seed{
            static_cast<uint32_t>(pending_delete_seed.load(std::memory_order_relaxed)),
            static_cast<uint32_t>(epoch),
            static_cast<uint32_t>(epoch >> 32),
            0x50414745u,
        };
        std::mt19937 gen(page_seed);
        std::uniform_int_distribution<size_t> page_dist(0, total_pages - 1);
        std::unordered_set<size_t> selected_pages;
        
        while(selected_pages.size() < num_pages) {
            selected_pages.insert(page_dist(gen));
        }
        
        // Collect nodes from selected pages (only those with additional edges)
        std::vector<id_t> nodes_to_mark;
        for(size_t page_id : selected_pages) {
            id_t page_start = page_id * nodes_per_page;
            id_t page_end = std::min((id_t)((page_id + 1) * nodes_per_page), (id_t)num_nodes);
            
            // Only mark nodes that have additional edges (ngfix edges)
            for(id_t node_id = page_start; node_id < page_end; ++node_id) {
                if(node_id >= max_elements || is_deleted(node_id)) continue;
                
            try {
                std::shared_lock<std::shared_mutex> node_lock(node_locks[node_id]);
                auto [neighbors, sz, st] = getNeighbors(node_id);
                uint8_t ngfix_sz = GET_NGFIX_SZ((uint8_t*)neighbors);
                
                if(ngfix_sz > 0) {
                        nodes_to_mark.push_back(node_id);
                }
            } catch(...) {
                continue;
                }
            }
        }
        
        // Batch update pending_delete_nodes with single lock acquisition
        // This reduces lock contention by acquiring lock only once instead of once per node
        if(!nodes_to_mark.empty()) {
            set_pending_nodes_batch(nodes_to_mark);
        }
        
        // Note: current_epoch is incremented in PendingDeleteWorker after the epoch completes
        // Do not increment it here to avoid double increment
    }
    
    // Clean up additional edges that are not in in-serve set
    void CleanupPendingDeleteEdges() {
        // Create a copy of pending_delete_nodes to avoid holding lock too long
        std::unordered_set<id_t> nodes_to_process = get_pending_nodes_copy();

        // Adaptive deletion rate based on recent net_edge_change
        // When net is large positive: delete more aggressively (up to 30%)
        // When net is near zero or negative: delete conservatively (down to 5%)
        int64_t net = recent_net_edge_change.load(std::memory_order_relaxed);
        int keep_out_of_100;
        if(net < -100000) {
            keep_out_of_100 = 98;   // 2% deletion — edge loss is severe
        } else if(net < 0) {
            keep_out_of_100 = 95;   // 5% deletion — net negative
        } else if(net < 500000) {
            keep_out_of_100 = 90;   // 10% deletion — moderate surplus
        } else if(net < 1000000) {
            keep_out_of_100 = 80;   // 20% deletion — baseline
        } else {
            keep_out_of_100 = 70;   // 30% deletion — large surplus
        }

        size_t edges_before_total = 0;
        size_t edges_after_total = 0;
        size_t nodes_processed = 0;

        for(const auto& node_id : nodes_to_process) {
            if(node_id >= max_elements) continue;

            // Remove edges from the graph
            // Use try_lock to avoid blocking search operations
            try {
                std::unique_lock<std::shared_mutex> node_lock(node_locks[node_id], std::try_to_lock);
                if(!node_lock.owns_lock()) {
                    // Couldn't acquire lock, skip this node
                    continue;
                }
                auto [neighbors, sz, st] = getNeighbors(node_id);

                uint8_t ngfix_sz = GET_NGFIX_SZ((uint8_t*)neighbors);
                uint8_t ngfix_capacity = GET_NGFIX_CAPACITY((uint8_t*)neighbors);

                if(ngfix_sz > 0) {
                    nodes_processed++;
                    edges_before_total += ngfix_sz;
                    int ngfix_start = ngfix_capacity - ngfix_sz;
                    std::vector<id_t> new_ngfix_neighbors;

                    for(int j = ngfix_start; j < ngfix_capacity; ++j) {
                        id_t neighbor_id = neighbors[j + 1];
                        // Keep edge if it's in in-serve map
                        if (is_inserve_edge(node_id, neighbor_id)) {
                            new_ngfix_neighbors.push_back(neighbor_id);
                        }
                        // Adaptive deletion: keep_out_of_100% retention for non-in-serve edges
                        else if (rand() % 100 < keep_out_of_100) {
                            new_ngfix_neighbors.push_back(neighbor_id);
                        }
                        // Otherwise, the edge will be deleted (not added to new_ngfix_neighbors)
                    }

                    edges_after_total += new_ngfix_neighbors.size();
                    // Replace ngfix neighbors
                    Graph[node_id].replace_ngfix_neighbors(new_ngfix_neighbors);
                }
            } catch(...) {
                // Skip this node if there's an error
                continue;
            }
        }

        pending_delete_edges_removed.fetch_add(edges_before_total - edges_after_total);
        pending_delete_edges_checked.fetch_add(edges_before_total);
        pending_delete_nodes_processed.fetch_add(nodes_processed);
    }
    
    // Record an edge as in-serve (called during search when edge is selected)
    // Note: is_pending_node is already checked in searchKnn, so we don't need to check again
    // Removed time measurement and redundant pending_delete_enabled check
    void RecordInServeEdge(id_t node_id, id_t neighbor_id) {
        // pending_delete_enabled is already checked in searchKnn before calling this
        // So we can skip the check here to reduce overhead
        
        ThreadLocalBuffer* buffer = GetThreadBuffer();
        
        // Use relaxed memory order for epoch check (only need to detect changes, not exact value)
        size_t current_ep = current_epoch.load(std::memory_order_relaxed);
        
        // Check if epoch changed (need to flush old buffer)
        // Only check epoch if buffer is not empty (common case optimization)
        if(buffer->edges.empty() || buffer->epoch != current_ep) {
            if(!buffer->edges.empty() && buffer->epoch != current_ep) {
                FlushThreadBuffer(buffer);
            }
            buffer->epoch = current_ep;
        }
        
        // Add to buffer (very fast - just vector push_back)
        buffer->edges.push_back({node_id, neighbor_id});
        total_set_insert_count.fetch_add(1, std::memory_order_relaxed);
        
        // Flush if buffer is full (larger threshold = less frequent locks)
        // Only check threshold if buffer size is close to threshold
        if(buffer->edges.size() >= buffer_flush_threshold.load(std::memory_order_relaxed)) {
            FlushThreadBuffer(buffer);
        }
    }
    
    // Flush thread-local buffer to global in_serve_edges
    void FlushThreadBuffer(ThreadLocalBuffer* buffer) {
        if(buffer == nullptr || buffer->edges.empty()) {
            return;
        }
        
        // Batch insert with single lock acquisition using batch function
        set_inserve_edges_batch(buffer->edges);
        buffer->edges.clear();
        buffer->edges.shrink_to_fit();  // Free memory
    }
    
    // Get statistics about pending delete edges
    struct PendingDeleteStats {
        size_t num_nodes_with_pending_deletes;
        size_t total_pending_edges;
        size_t total_in_serve_edges;
        size_t current_epoch_num;
        size_t total_set_checks;
        size_t total_set_inserts;
        uint64_t total_set_check_time_ns;
        uint64_t total_set_insert_time_ns;
    };
    
    PendingDeleteStats GetPendingDeleteStats() {
        PendingDeleteStats stats;
        stats.num_nodes_with_pending_deletes = get_pending_nodes_size();
        stats.current_epoch_num = current_epoch.load();
        stats.total_set_checks = total_set_check_count.load();
        stats.total_set_inserts = total_set_insert_count.load();
        stats.total_set_check_time_ns = total_set_check_time_ns.load();
        stats.total_set_insert_time_ns = total_set_insert_time_ns.load();
        return stats;
    }

    double GetMaintenanceBusySeconds() const {
        return (double)maintenance_busy_ns.load(std::memory_order_relaxed) / 1e9;
    }

    void ResetMaintenanceBusySeconds() {
        maintenance_busy_ns.store(0, std::memory_order_relaxed);
    }

    void BeginForegroundSearchProfile() {
        auto& slot = foregroundProfileSlot();
        slot.active = true;
        slot.lock_ns = 0;
        slot.dist_cycles = 0;
    }

    ForegroundProfileSlot EndForegroundSearchProfile() {
        auto& slot = foregroundProfileSlot();
        ForegroundProfileSlot out = slot;
        slot.active = false;
        slot.lock_ns = 0;
        slot.dist_cycles = 0;
        return out;
    }

    // Strided sample of stored out-degrees. A full scan of the live graph is
    // not on the search path; one sample per statistics interval is enough.
    double SampleMeanOutDegree(size_t samples = 8192) {
        size_t live_n = n.load();
        if (live_n == 0 || samples == 0) return 0.0;
        double sum = 0.0;
        size_t got = 0;
        size_t step = std::max<size_t>(1, live_n / samples);
        for (size_t i = 0; i < live_n && got < samples; i += step) {
            if (i >= Graph.size() || Graph[i].neighbors == nullptr) continue;
            sum += GET_SZ((uint8_t*)Graph[i].neighbors);
            ++got;
        }
        return got ? sum / static_cast<double>(got) : 0.0;
    }

    float profiledQueryDist(id_t id, T* query_data) {
        auto& slot = foregroundProfileSlot();
        if (!slot.active) return getQueryDist(id, query_data);
        unsigned long long c0 = __rdtsc();
        float dist = getQueryDist(id, query_data);
        slot.dist_cycles += __rdtsc() - c0;
        return dist;
    }

    template<class Rep, class Period>
    void RecordNodeLockWait(const std::chrono::duration<Rep, Period>& elapsed) {
        uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
        auto& slot = foregroundProfileSlot();
        if (slot.active) slot.lock_ns += ns;
        size_t bucket = 0;
        for(uint64_t value = ns; value > 1 && bucket + 1 < node_lock_wait_hist.size(); value >>= 1) ++bucket;
        node_lock_wait_hist[bucket].fetch_add(1, std::memory_order_relaxed);
        lifetime_node_lock_wait_hist[bucket].fetch_add(1, std::memory_order_relaxed);
        node_lock_wait_samples.fetch_add(1, std::memory_order_relaxed);
    }

    double GetNodeLockWaitP99Us(bool reset = false) {
        std::array<uint64_t, 64> counts{};
        uint64_t total = 0;
        for(size_t i = 0; i < counts.size(); ++i) {
            counts[i] = reset ? node_lock_wait_hist[i].exchange(0, std::memory_order_relaxed)
                              : node_lock_wait_hist[i].load(std::memory_order_relaxed);
            total += counts[i];
        }
        if(reset) node_lock_wait_samples.store(0, std::memory_order_relaxed);
        if(total == 0) return 0.0;
        uint64_t target = (total * 99 + 99) / 100, cumulative = 0;
        for(size_t i = 0; i < counts.size(); ++i) {
            cumulative += counts[i];
            if(cumulative >= target) {
                uint64_t upper_ns = i + 1 < counts.size() ? (uint64_t{1} << (i + 1)) : (uint64_t{1} << 63);
                return static_cast<double>(upper_ns) / 1000.0;
            }
        }
        return static_cast<double>(uint64_t{1} << 63) / 1000.0;
    }

    double GetLifetimeNodeLockWaitPercentileUs(unsigned percentile) const {
        std::array<uint64_t, 64> counts{};
        uint64_t total = 0;
        for(size_t i = 0; i < counts.size(); ++i) {
            counts[i] = lifetime_node_lock_wait_hist[i].load(std::memory_order_relaxed);
            total += counts[i];
        }
        if(total == 0) return 0.0;
        percentile = std::max(1u, std::min(100u, percentile));
        uint64_t target = (total * percentile + 99) / 100, cumulative = 0;
        for(size_t i = 0; i < counts.size(); ++i) {
            cumulative += counts[i];
            if(cumulative >= target) {
                uint64_t upper_ns = i + 1 < counts.size() ? (uint64_t{1} << (i + 1)) : (uint64_t{1} << 63);
                return static_cast<double>(upper_ns) / 1000.0;
            }
        }
        return static_cast<double>(uint64_t{1} << 63) / 1000.0;
    }

    double GetLifetimeNodeLockWaitP95Us() const { return GetLifetimeNodeLockWaitPercentileUs(95); }
    double GetLifetimeNodeLockWaitP99Us() const { return GetLifetimeNodeLockWaitPercentileUs(99); }

    void ResetNodeLockWaitHistograms() {
        for(auto& bucket : node_lock_wait_hist) bucket.store(0, std::memory_order_relaxed);
        for(auto& bucket : lifetime_node_lock_wait_hist) bucket.store(0, std::memory_order_relaxed);
        node_lock_wait_samples.store(0, std::memory_order_relaxed);
    }

    size_t GetLazyDeleteBacklog() {
        std::shared_lock<std::shared_mutex> lock(lazy_delete_lock);
        return lazy_delete_heap.size();
    }

    size_t GetLiveCount() const { return live_count.load(std::memory_order_relaxed); }
    size_t GetRetiredObjectBacklog() const {
        return retired_object_backlog.load(std::memory_order_relaxed);
    }
    size_t GetMaxRetiredObjectBacklog() const {
        return max_retired_object_backlog.load(std::memory_order_relaxed);
    }

    size_t GetMaxLazyDeleteBacklog() const { return max_lazy_delete_backlog.load(std::memory_order_relaxed); }
    size_t GetMaxPendingNodeBacklog() const { return max_pending_node_backlog.load(std::memory_order_relaxed); }

    struct GraphValidationResult {
        size_t invalid_adjacency_references = 0;
        size_t degree_bound_violations = 0;
        size_t scanned_vertices = 0;
        size_t scanned_edges = 0;
    };

    // Run only after worker threads have joined and StopLazyDelete(true) has
    // drained reclamation.  At that point references to tombstoned vertices are
    // dangling just like out-of-range IDs and must fail the safety gate.
    GraphValidationResult ValidateGraph(size_t allocated_id_upper_bound) {
        GraphValidationResult result;
        size_t upper = std::min({allocated_id_upper_bound, max_elements, Graph.size()});
        for(size_t i = 0; i < upper; ++i) {
            if(is_deleted(static_cast<id_t>(i))) continue;
            std::shared_lock<std::shared_mutex> lock(node_locks[i]);
            auto* neighbors = Graph[i].get_neighbors();
            if(neighbors == nullptr) { ++result.invalid_adjacency_references; continue; }
            size_t total = GET_SZ((uint8_t*)neighbors);
            size_t ngfix = GET_NGFIX_SZ((uint8_t*)neighbors);
            size_t capacity = GET_CAPACITY((uint8_t*)neighbors);
            size_t ngfix_capacity = GET_NGFIX_CAPACITY((uint8_t*)neighbors);
            size_t base = total >= ngfix ? total - ngfix : total;
            if(total > capacity || ngfix > ngfix_capacity || base > M0 || ngfix > MEX)
                ++result.degree_bound_violations;
            auto [outs, sz, st] = getNeighbors(static_cast<id_t>(i));
            for(size_t j = st; j < st + sz; ++j) {
                ++result.scanned_edges;
                if(outs[j] >= allocated_id_upper_bound || outs[j] >= max_elements
                   || is_deleted(outs[j]))
                    ++result.invalid_adjacency_references;
            }
            ++result.scanned_vertices;
        }
        return result;
    }
    
    // Load hardness predictor model
    bool loadHardnessPredictor(const std::string& model_path, size_t max_trees = 200) {
        hardness_predictor_ = std::make_unique<LightGBMPredictor>();
        bool success = hardness_predictor_->loadFromFile(model_path);
        if(!success) {
            hardness_predictor_.reset();
        } else {
            hardness_predictor_->setMaxTrees(max_trees);
            std::cout << "Hardness predictor: using " << hardness_predictor_->numTrees()
                      << " trees (max_trees=" << max_trees << ")" << std::endl;
        }
        return success;
    }
    
    // Check if hardness predictor is loaded
    bool hasHardnessPredictor() const {
        return hardness_predictor_ != nullptr && hardness_predictor_->isLoaded();
    }
    void predictHardnessBatch(const float* features_batch, size_t n_features, size_t n_samples, float* out_predictions) const {
        if (hardness_predictor_ && hardness_predictor_->isLoaded())
            hardness_predictor_->predictBatch(features_batch, n_features, n_samples, out_predictions);
    }
};

} // namespace ours
