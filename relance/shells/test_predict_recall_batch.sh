#!/bin/bash
# Test predict recall on base index + 10 middle indices (every 30min update+repair)
# Outputs 11 CSV files: one per index

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${PROJECT_DIR}/build"

# Paths
DATA_DIR="/path/to/OOD-ANNS/data/Text2Image10M"
DATA_DIR_NEW="/path/to/OOD-ANNS/data/comparison_10M"
BASE_INDEX="${DATA_DIR}/partial_rebuild.index"
MIDDLE_DIR="${DATA_DIR}/middle_index"
QUERY_PATH="${DATA_DIR_NEW}/query.test.8M.fbin"
GT_PATH="${DATA_DIR_NEW}/test.gt.8M.bin"
MODEL_PATH="/path/to/OOD-ANNS/Models/model_path/t2i-10M-v4/model_gbdt_2000.txt"

# Parameters
K=100
NUM_QUERIES=50
SEED=42
MAX_TREES=2000
METRIC="ip_float"

# Output directory
RESULT_DIR="${PROJECT_DIR}/results/predict_recall"
mkdir -p "${RESULT_DIR}"

# Build
echo "=== Building test_predict_recall ==="
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. -DCMAKE_BUILD_TYPE=Release > /dev/null 2>&1
make -j$(nproc) test_predict_recall
echo "Build done."
echo ""

BINARY="${BUILD_DIR}/test/test_predict_recall"

# Collect all index paths: base + middle indices sorted by time
declare -a INDEX_PATHS
declare -a INDEX_NAMES

INDEX_PATHS+=("${BASE_INDEX}")
INDEX_NAMES+=("base_0min")

for MIN in 30 60 90 120 150 180 210 240 270 300; do
    IDX="${MIDDLE_DIR}/partial_rebuild_${MIN}.index"
    if [ -f "${IDX}" ]; then
        INDEX_PATHS+=("${IDX}")
        INDEX_NAMES+=("update_${MIN}min")
    else
        echo "WARNING: ${IDX} not found, skipping."
    fi
done

echo "=== Found ${#INDEX_PATHS[@]} indices to test ==="
for i in "${!INDEX_PATHS[@]}"; do
    echo "  [${i}] ${INDEX_NAMES[$i]} -> ${INDEX_PATHS[$i]}"
done
echo ""

# Run test for each index
for i in "${!INDEX_PATHS[@]}"; do
    NAME="${INDEX_NAMES[$i]}"
    IDX="${INDEX_PATHS[$i]}"
    OUTPUT="${RESULT_DIR}/${NAME}.csv"

    echo "================================================================"
    echo "[${i}/${#INDEX_PATHS[@]}] Testing: ${NAME}"
    echo "  Index: ${IDX}"
    echo "  Output: ${OUTPUT}"
    echo "================================================================"

    "${BINARY}" \
        --index_path "${IDX}" \
        --query_path "${QUERY_PATH}" \
        --gt_path "${GT_PATH}" \
        --model_path "${MODEL_PATH}" \
        --metric "${METRIC}" \
        --K ${K} \
        --num_queries ${NUM_QUERIES} \
        --output "${OUTPUT}" \
        --seed ${SEED} \
        --max_trees ${MAX_TREES}

    echo ""
done

# Print summary
echo "================================================================"
echo "=== Summary ==="
echo "================================================================"
printf "%-20s %10s %10s\n" "Index" "AvgPredict" "AvgRecall"
printf "%-20s %10s %10s\n" "--------------------" "----------" "----------"

for i in "${!INDEX_NAMES[@]}"; do
    NAME="${INDEX_NAMES[$i]}"
    CSV="${RESULT_DIR}/${NAME}.csv"
    if [ -f "${CSV}" ]; then
        # Compute averages from CSV (skip header)
        AVG=$(awk -F',' 'NR>1 {p+=$3; r+=$4; n++} END {printf "%.6f %.6f", p/n, r/n}' "${CSV}")
        AVG_P=$(echo "${AVG}" | awk '{print $1}')
        AVG_R=$(echo "${AVG}" | awk '{print $2}')
        printf "%-20s %10s %10s\n" "${NAME}" "${AVG_P}" "${AVG_R}"
    fi
done

echo ""
echo "All results saved to: ${RESULT_DIR}/"
