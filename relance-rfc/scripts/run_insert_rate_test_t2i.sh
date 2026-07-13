#!/usr/bin/env bash
# Insert/Delete rate scalability test for relance-rfc on T2I-10M
# Fixed 8 threads, varying per-thread insert/delete rates
# Runs sequentially to avoid interference between tests

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
BUILD_DIR="${BASE_DIR}/relance-rfc/build"
BINARY="${BUILD_DIR}/test/test_multi_thread"

# T2I-10M parameters
BASE_INDEX_PATH="${BASE_DIR}/data/Text2Image10M/partial_rebuild.index"
TRAIN_QUERY_PATH="${BASE_DIR}/data/comparison_10M/query.test.8M.fbin"
TRAIN_GT_PATH="${BASE_DIR}/data/comparison_10M/test.gt.8M.bin"
ADDITIONAL_VECTOR_PATH="${BASE_DIR}/data/Text2Image10M/base.additional.10M.fbin"
METRIC="ip_float"
RESULT_DIR="${BASE_DIR}/Results/Text2Image-10M"
K=100
DURATION_MINUTES=300
HARDNESS_MODEL_PATH="${BASE_DIR}/Models/model_path/t2i-10M-v4/model_gbdt_2000.txt"
NUM_THREADS=8

# Build first
echo "=== Building test_multi_thread ==="
cd "${BUILD_DIR}"
cmake .. && make test_multi_thread -j$(nproc)
echo "Build complete."
echo ""

# Test configurations: search_qps insert_qps delete_qps
declare -a CONFIGS=(
    "125 32 4"
    "125 64 8"
    "125 125 16"
)

for CONFIG in "${CONFIGS[@]}"; do
    read -r SEARCH_QPS INSERT_QPS DELETE_QPS <<< "${CONFIG}"
    TOTAL_INSERT=$((INSERT_QPS * NUM_THREADS))
    TOTAL_DELETE=$((DELETE_QPS * NUM_THREADS))
    RESULT_FILE="runtime_rfc_8t_s${SEARCH_QPS}_i${INSERT_QPS}_d${DELETE_QPS}.csv"

    echo "============================================================"
    echo "=== [T2I-10M] 8 threads, per-thread: search=${SEARCH_QPS}, insert=${INSERT_QPS}, delete=${DELETE_QPS} ==="
    echo "=== Total QPS: search=$((SEARCH_QPS * NUM_THREADS)), insert=${TOTAL_INSERT}, delete=${TOTAL_DELETE} ==="
    echo "=== Start time: $(date) ==="
    echo "============================================================"

    ${BINARY} \
        --num_threads ${NUM_THREADS} \
        --search_qps ${SEARCH_QPS} \
        --insert_qps ${INSERT_QPS} \
        --delete_qps ${DELETE_QPS} \
        --base_index_path ${BASE_INDEX_PATH} \
        --train_query_path ${TRAIN_QUERY_PATH} \
        --train_gt_path ${TRAIN_GT_PATH} \
        --additional_vector_path ${ADDITIONAL_VECTOR_PATH} \
        --metric ${METRIC} \
        --result_dir ${RESULT_DIR} \
        --K ${K} \
        --duration_minutes ${DURATION_MINUTES} \
        --hardness_model_path ${HARDNESS_MODEL_PATH} \
        --result_file "${RESULT_FILE}"

    echo ""
    echo "=== Completed: s${SEARCH_QPS}_i${INSERT_QPS}_d${DELETE_QPS} at $(date) ==="
    echo ""

    # Brief pause between tests
    echo "Waiting 30 seconds before next test..."
    sleep 30
done

echo "============================================================"
echo "=== [T2I-10M] All insert rate tests completed at $(date) ==="
echo "=== Results saved in: ${RESULT_DIR} ==="
echo "============================================================"
