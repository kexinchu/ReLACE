/**
 * test_multi_thread: runs the runtime-update service with configurable thread count.
 * Each thread has fixed per-thread rates: search=125 QPS, insert=16 QPS, delete=2 QPS.
 * Total QPS scales linearly with --num_threads.
 *
 * Required: --base_index_path, --train_query_path, --train_gt_path, --additional_vector_path
 * Optional: --metric (ip_float|l2_float), --result_dir, --K 100, --duration_minutes 60,
 *           --result_file, --hardness_model_path, --num_threads (default 8),
 *           --repair_cpu_core
 *
 * Example:
 *   ./test_multi_thread --num_threads 4 --base_index_path /path/to/index \
 *     --train_query_path ... --train_gt_path ... --additional_vector_path ... \
 *     --metric ip_float --result_dir ./out --K 100 --duration_minutes 300 \
 *     --hardness_model_path /path/to/model_gbdt.txt
 */

#include "ourslib/run_runtime_service.h"
#include <iostream>
#include <cstring>

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::cout << "Usage: test_multi_thread --num_threads N --base_index_path PATH "
                      << "--train_query_path PATH --train_gt_path PATH --additional_vector_path PATH [options]\n"
                      << "  --num_threads N             Number of test threads (default 8)\n"
                      << "  --metric ip_float|l2_float  Distance metric\n"
                      << "  --result_dir DIR            Output directory\n"
                      << "  --K 100                     Top-K for search\n"
                      << "  --duration_minutes N        Test duration in minutes\n"
                      << "  --result_file NAME          Output CSV filename\n"
                      << "  --hardness_model_path PATH  LightGBM model for hardness-based repair\n"
                      << "  --repair_cpu_core N         CPU core for repair thread pinning\n"
                      << "\nPer-thread rates (fixed): search=125 QPS, insert=16 QPS, delete=2 QPS\n";
            return 0;
        }
    }
    return RunRuntimeUpdateService(argc, argv);
}
