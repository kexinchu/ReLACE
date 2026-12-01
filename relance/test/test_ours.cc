/**
 * test_ours: runs the unified runtime-update service (same flow as main.cc).
 * Usage: same as the service. All hyperparameters are in main.cc (HyperParams).
 *
 * Required: --base_index_path, --train_query_path, --train_gt_path, --additional_vector_path
 * Optional: --metric (ip_float|l2_float), --result_dir, --K 100, --duration_minutes 60,
 *           --result_file, --hardness_model_path
 *
 * Example:
 *   ./test_ours --base_index_path /path/to/index --train_query_path ... \\
 *     --train_gt_path ... --additional_vector_path ... --metric ip_float \\
 *     --result_dir ./out --K 100 --duration_minutes 2 --hardness_model_path /path/to/model_gbdt.txt
 */

#include "ourslib/run_runtime_service.h"
#include <iostream>
#include <cstring>

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::cout << "Usage: test_ours --base_index_path PATH --train_query_path PATH "
                      << "--train_gt_path PATH --additional_vector_path PATH [options]\n"
                      << "  --metric ip_float|l2_float  --result_dir DIR  --K 100  --duration_minutes N\n"
                      << "  --repair_neighbor_source legacy|fresh|seed (ReLACE repair; default legacy)\n"
                      << "  --result_file NAME  --hardness_model_path PATH (optional, for hardness-based repair)\n";
            return 0;
        }
    }
    return RunRuntimeUpdateService(argc, argv);
}
