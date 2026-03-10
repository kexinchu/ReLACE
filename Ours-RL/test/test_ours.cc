/**
 * test_ours: runs the unified runtime-update service (same flow as main.cc).
 * Supports train (RL Phase 0+1) and test (online service with or without RL bandit).
 *
 * Required: --base_index_path, --train_query_path, --train_gt_path, --additional_vector_path
 * Optional: --metric, --result_dir, --K, --duration_minutes, --result_file, --hardness_model_path,
 *           --mode train|test  --rl_model_path PATH
 *
 * Train (collect D_0, fit predictor, save):
 *   ./test_ours ... --mode train --duration_minutes 30 [--rl_model_path ./out/rl_model.bin]
 * Test with RL (load model, bandit adjusts k,t,m,n):
 *   ./test_ours ... --mode test --rl_model_path ./out/rl_model.bin --duration_minutes 60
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
                      << "  --result_file NAME  --hardness_model_path PATH\n"
                      << "  --mode train|test  --rl_model_path PATH  (RL: train=Phase0+1 save model, test=load model bandit)\n";
            return 0;
        }
    }
    return RunRuntimeUpdateService(argc, argv);
}
