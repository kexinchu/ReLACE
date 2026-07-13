#!/usr/bin/env bash
# Multi-thread scalability test for relance-rfc on LAION-10M
# Tests with 2, 4, 16, 32 threads (each thread: search=125, insert=16, delete=2 QPS)
# Runs sequentially to avoid interference between tests

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
BUILD_DIR="${BASE_DIR}/relance-rfc/build"
BINARY="${BUILD_DIR}/test/test_multi_thread"

# LAION-10M parameters
BASE_INDEX_PATH="${BASE_DIR}/data/LAION10M/partial_build.index"
TRAIN_QUERY_PATH="${BASE_DIR}/data/LAION10M/query.test.8M.fbin"
TRAIN_GT_PATH="${BASE_DIR}/data/LAION10M/test.gt.8M.bin"
ADDITIONAL_VECTOR_PATH="${BASE_DIR}/data/LAION10M/base.additional.10M.fbin"
METRIC="l2_float"
RESULT_DIR="${BASE_DIR}/Results/Runtime-LAION-10M"
K=100
DURATION_MINUTES=300
HARDNESS_MODEL_PATH="${BASE_DIR}/Models/model_path/laion-10M/model_gbdt_2000.txt"

# Build first
echo "=== Building test_multi_thread ==="
cd "${BUILD_DIR}"
cmake .. && make test_multi_thread -j$(nproc)
echo "Build complete."
echo ""

# Thread counts to test
THREAD_COUNTS=(2 4 16 32)

for NUM_THREADS in "${THREAD_COUNTS[@]}"; do
    echo "============================================================"
    echo "=== [LAION-10M] Starting test with ${NUM_THREADS} threads ==="
    echo "=== Total QPS: search=$((125 * NUM_THREADS)), insert=$((16 * NUM_THREADS)), delete=$((2 * NUM_THREADS)) ==="
    echo "=== Start time: $(date) ==="
    echo "============================================================"

    ${BINARY} \
        --num_threads ${NUM_THREADS} \
        --base_index_path ${BASE_INDEX_PATH} \
        --train_query_path ${TRAIN_QUERY_PATH} \
        --train_gt_path ${TRAIN_GT_PATH} \
        --additional_vector_path ${ADDITIONAL_VECTOR_PATH} \
        --metric ${METRIC} \
        --result_dir ${RESULT_DIR} \
        --K ${K} \
        --duration_minutes ${DURATION_MINUTES} \
        --hardness_model_path ${HARDNESS_MODEL_PATH} \
        --result_file "runtime_rfc_${NUM_THREADS}threads.csv"

    echo ""
    echo "=== [LAION-10M] Completed test with ${NUM_THREADS} threads at $(date) ==="
    echo ""

    # Brief pause between tests to let system settle
    echo "Waiting 30 seconds before next test..."
    sleep 30
done

echo "============================================================"
echo "=== [LAION-10M] All multi-thread tests completed at $(date) ==="
echo "=== Results saved in: ${RESULT_DIR} ==="
echo "=== Files: runtime_rfc_{2,4,16,32}threads.csv ==="
echo "============================================================"
