/**
 * Static search test for RoarGraph: single-threaded, sweep L_pq 100→2000 (step 100)
 * Output CSV: ef_search,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,p99_latency_ms,qps
 *
 * This test loads GT as ids-only (.ibin format: [uint32 npts][uint32 dim][ids...])
 * unlike test_search_roargraph which requires GT with distances.
 */
#include <omp.h>
#include <algorithm>
#include <boost/program_options.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "efanna2e/distance.h"
#include "efanna2e/neighbor.h"
#include "efanna2e/parameters.h"
#include "efanna2e/util.h"
#include "index_bipartite.h"

namespace po = boost::program_options;

float ComputeRecall(uint32_t q_num, uint32_t k, uint32_t gt_dim,
                    uint32_t *res, uint32_t *gt) {
    uint32_t total_count = 0;
    for (uint32_t i = 0; i < q_num; i++) {
        std::vector<uint32_t> one_gt(gt + i * gt_dim, gt + i * gt_dim + k);
        std::vector<uint32_t> temp_res(res + i * k, res + i * k + k);
        for (auto p : one_gt) {
            if (std::find(temp_res.begin(), temp_res.end(), p) != temp_res.end())
                total_count++;
        }
    }
    return static_cast<float>(total_count) / (float)(k * q_num);
}

int main(int argc, char **argv) {
    std::string base_data_file, query_file, gt_file;
    std::string projection_index_save_file;
    std::string dist;
    uint32_t k;
    std::string evaluation_save_path;

    po::options_description desc{"Arguments"};
    try {
        desc.add_options()("help,h", "Print information on arguments");
        desc.add_options()("dist", po::value<std::string>(&dist)->required(),
                           "distance function <l2/ip/cosine>");
        desc.add_options()("base_data_path",
                           po::value<std::string>(&base_data_file)->required(),
                           "Input data file in bin format");
        desc.add_options()("query_path",
                           po::value<std::string>(&query_file)->required(),
                           "Query file in bin format");
        desc.add_options()("gt_path",
                           po::value<std::string>(&gt_file)->required(),
                           "Groundtruth file (ids only, .ibin format)");
        desc.add_options()("projection_index_save_path",
                           po::value<std::string>(&projection_index_save_file)->required(),
                           "Path to projection index file");
        desc.add_options()("k", po::value<uint32_t>(&k)->default_value(100),
                           "k nearest neighbors");
        desc.add_options()("evaluation_save_path",
                           po::value<std::string>(&evaluation_save_path)->required(),
                           "CSV output path");

        po::variables_map vm;
        po::store(po::parse_command_line(argc, argv, desc), vm);
        if (vm.count("help")) {
            std::cout << desc;
            return 0;
        }
        po::notify(vm);
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << '\n';
        return -1;
    }

    // Load base data metadata
    uint32_t base_num, base_dim;
    efanna2e::load_meta<float>(base_data_file.c_str(), base_num, base_dim);

    // Load query data
    uint32_t q_pts, q_dim;
    efanna2e::load_meta<float>(query_file.c_str(), q_pts, q_dim);
    float *query_data = nullptr;
    efanna2e::load_data<float>(query_file.c_str(), q_pts, q_dim, query_data);
    float *aligned_query_data = efanna2e::data_align(query_data, q_pts, q_dim);

    // Load GT (may contain ids + distances)
    uint32_t gt_pts, gt_dim;
    uint32_t *gt_ids = nullptr;
    efanna2e::load_gt_meta<uint32_t>(gt_file.c_str(), gt_pts, gt_dim);
    efanna2e::load_gt_data<uint32_t>(gt_file.c_str(), gt_pts, gt_dim, gt_ids);

    std::cout << "Queries: " << q_pts << ", dim: " << q_dim << ", K: " << k
              << ", GT dim: " << gt_dim << std::endl;

    // Set up metric
    efanna2e::Metric dist_metric;
    if (dist == "l2") {
        dist_metric = efanna2e::L2;
    } else if (dist == "ip") {
        dist_metric = efanna2e::INNER_PRODUCT;
    } else if (dist == "cosine") {
        dist_metric = efanna2e::COSINE;
    } else {
        std::cerr << "Unknown distance: " << dist << std::endl;
        return -1;
    }

    // Load index (single-threaded)
    omp_set_num_threads(1);
    efanna2e::IndexBipartite index(q_dim, base_num, dist_metric, nullptr);
    index.LoadSearchNeededData(base_data_file.c_str(), "");
    std::cout << "Loading index: " << projection_index_save_file << std::endl;
    index.LoadProjectionGraph(projection_index_save_file.c_str());

    if (index.need_normalize) {
        std::cout << "Normalizing query data" << std::endl;
        for (uint32_t i = 0; i < q_pts; i++) {
            efanna2e::normalize<float>(aligned_query_data + i * q_dim, q_dim);
        }
    }
    index.InitVisitedListPool(1);

    efanna2e::Parameters parameters;

    // efSearch sweep: 100, 200, ..., 2000
    std::vector<uint32_t> L_vec;
    for (uint32_t l = 100; l <= 2000; l += 100) L_vec.push_back(l);

    // Allocate result buffers
    uint32_t *res = new uint32_t[q_pts * k];
    std::vector<std::vector<float>> res_dists(q_pts, std::vector<float>(k, 0.0));

    // Open CSV
    std::ofstream csv(evaluation_save_path);
    csv << "ef_search,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,p99_latency_ms,qps" << std::endl;

    std::cout << "ef_search\trecall\tavg_lat\tp50\tp95\tp99\tqps" << std::endl;

    for (uint32_t L_pq : L_vec) {
        if (k > L_pq) {
            std::cerr << "L_pq must >= k" << std::endl;
            continue;
        }
        parameters.Set<uint32_t>("L_pq", L_pq);

        // Warmup (100 queries)
        for (size_t i = 0; i < std::min((uint32_t)100, q_pts); ++i) {
            size_t qid = i;
            index.SearchRoarGraph(aligned_query_data + i * q_dim, k, qid,
                                  parameters, res + i * k, res_dists[i]);
        }

        // Timed search with per-query latency
        std::vector<double> per_query_latency(q_pts);
        memset(res, 0, sizeof(uint32_t) * q_pts * k);

        auto t_start = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < q_pts; ++i) {
            auto qs = std::chrono::high_resolution_clock::now();
            size_t qid = i;
            index.SearchRoarGraph(aligned_query_data + i * q_dim, k, qid,
                                  parameters, res + i * k, res_dists[i]);
            auto qe = std::chrono::high_resolution_clock::now();
            per_query_latency[i] = std::chrono::duration_cast<std::chrono::microseconds>(qe - qs).count() / 1000.0;
        }
        auto t_end = std::chrono::high_resolution_clock::now();
        double total_sec = std::chrono::duration_cast<std::chrono::microseconds>(t_end - t_start).count() / 1e6;

        float recall = ComputeRecall(q_pts, k, gt_dim, res, gt_ids);
        double qps = q_pts / total_sec;

        std::sort(per_query_latency.begin(), per_query_latency.end());
        double avg_latency = std::accumulate(per_query_latency.begin(), per_query_latency.end(), 0.0) / q_pts;
        double p50 = per_query_latency[(size_t)(0.50 * q_pts)];
        double p95 = per_query_latency[(size_t)(0.95 * q_pts)];
        double p99 = per_query_latency[(size_t)(0.99 * q_pts)];

        std::cout << L_pq << "\t" << recall << "\t" << avg_latency
                  << "\t" << p50 << "\t" << p95 << "\t" << p99
                  << "\t" << qps << std::endl;

        csv << L_pq << "," << std::fixed << std::setprecision(6) << recall
            << "," << std::setprecision(4) << avg_latency
            << "," << p50 << "," << p95 << "," << p99
            << "," << std::setprecision(2) << qps << std::endl;
    }

    csv.close();
    std::cout << "\nResults saved to: " << evaluation_save_path << std::endl;

    delete[] res;
    delete[] aligned_query_data;
    delete[] gt_ids;
    return 0;
}
