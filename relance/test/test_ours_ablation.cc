/**
 * test_ours_ablation: ablation test supporting --run_mode repair_only|cleanup_only|full
 *
 * repair_only  : enable repair (NGFix) only; pending-delete (cleanup) is disabled
 * cleanup_only : enable pending-delete (cleanup) only; repair thread is disabled
 * full         : default, both enabled (same as test_ours)
 *
 * Example (repair only):
 *   ./test_ours_ablation --base_index_path /path/to/index \
 *     --train_query_path ... --train_gt_path ... --additional_vector_path ... \
 *     --metric ip_float --result_dir ./out --K 100 --duration_minutes 300 \
 *     --hardness_model_path /path/to/model_gbdt.txt \
 *     --run_mode repair_only
 *
 * Example (cleanup only):
 *   ./test_ours_ablation ... --run_mode cleanup_only
 */

#include "ourslib/run_runtime_service_ablation.h"
#include <iostream>
#include <cstring>

int main(int argc, char* argv[]) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::cout << "Usage: test_ours_ablation --base_index_path PATH --train_query_path PATH "
                      << "--train_gt_path PATH --additional_vector_path PATH [options]\n"
                      << "  --metric ip_float|l2_float  --result_dir DIR  --K 100  --duration_minutes N\n"
                      << "  --hardness_model_path PATH\n"
                      << "  --run_mode repair_only|cleanup_only|full  (default: full)\n";
            return 0;
        }
    }
    return RunRuntimeUpdateServiceAblation(argc, argv);
}
