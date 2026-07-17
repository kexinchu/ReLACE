#!/bin/bash
# Test predict recall on base index + up to 10 middle indices (every 30-min update+repair).
# Uses a fixed set of {query_id, ef_search} pairs exported from the hardness_features_2000q.bin
# test split (same 1000 samples as test_models_accuracy.py) so results are directly comparable
# with the model accuracy evaluation.
# Outputs 11 CSV files: one per index.

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "${PROJECT_DIR}/.." && pwd)"
BUILD_DIR="${PROJECT_DIR}/build"

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR="${REPO_ROOT}/data/Text2Image10M"
BASE_INDEX="${DATA_DIR}/partial_rebuild.index"
MIDDLE_DIR="${DATA_DIR}/middle_index"

# Training query file + GT used for hardness data collection (query_ids match the .bin file)
QUERY_PATH="${DATA_DIR}/query.train.10M.fbin"
GT_PATH="${DATA_DIR}/train.gt.bin"

MODEL_PATH="${REPO_ROOT}/Models/model_path/t2i-10M-v4/model_gbdt_2000.txt"
BIN_PATH="${REPO_ROOT}/data/Text2Image10M/hardness_features_2000q.bin"
EXPORT_SCRIPT="${REPO_ROOT}/Models/scripts/export_test_query_list.py"

# ── Parameters ─────────────────────────────────────────────────────────────────
K=100
MAX_TREES=2000
METRIC="ip_float"

# ── Output ─────────────────────────────────────────────────────────────────────
RESULT_DIR="${PROJECT_DIR}/results/predict_recall"
QUERY_LIST="${RESULT_DIR}/test_query_list.csv"
mkdir -p "${RESULT_DIR}"

# ── Step 1: Export {query_id, ef_search} pairs from test split ─────────────────
if [ -f "${QUERY_LIST}" ]; then
    echo "=== Query list already exists, reusing: ${QUERY_LIST} ==="
    echo "  (delete it to regenerate)"
else
    echo "=== Generating query list from hardness_features_2000q.bin test split ==="
    python3 "${EXPORT_SCRIPT}" \
        "${BIN_PATH}" \
        --output "${QUERY_LIST}" \
        --test-ratio 0.2 \
        --seed 42 \
        --n-points 1000
    echo ""
fi

QUERY_COUNT=$(tail -n +2 "${QUERY_LIST}" | wc -l)
echo "Query list: ${QUERY_COUNT} pairs  (${QUERY_LIST})"
echo ""

# ── Step 2: Build binary ───────────────────────────────────────────────────────
echo "=== Building test_predict_recall ==="
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. -DCMAKE_BUILD_TYPE=Release > /dev/null 2>&1
make -j$(nproc) test_predict_recall
echo "Build done."
echo ""

BINARY="${BUILD_DIR}/test/test_predict_recall"

# ── Step 3: Collect index paths ────────────────────────────────────────────────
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

# ── Step 4: Run test for each index ───────────────────────────────────────────
for i in "${!INDEX_PATHS[@]}"; do
    NAME="${INDEX_NAMES[$i]}"
    IDX="${INDEX_PATHS[$i]}"
    OUTPUT="${RESULT_DIR}/${NAME}.csv"

    echo "================================================================"
    echo "[${i}/${#INDEX_PATHS[@]}] Testing: ${NAME}"
    echo "  Index:      ${IDX}"
    echo "  Query list: ${QUERY_LIST} (${QUERY_COUNT} pairs)"
    echo "  Output:     ${OUTPUT}"
    echo "================================================================"

    "${BINARY}" \
        --index_path  "${IDX}" \
        --query_path  "${QUERY_PATH}" \
        --gt_path     "${GT_PATH}" \
        --model_path  "${MODEL_PATH}" \
        --metric      "${METRIC}" \
        --K           ${K} \
        --max_trees   ${MAX_TREES} \
        --query_list  "${QUERY_LIST}" \
        --output      "${OUTPUT}"

    echo ""
done

# ── Step 5: Summary ───────────────────────────────────────────────────────────
echo "================================================================"
echo "=== Summary ==="
echo "================================================================"
printf "%-20s %12s %12s\n" "Index" "AvgPredict" "AvgRecall"
printf "%-20s %12s %12s\n" "--------------------" "------------" "------------"

for i in "${!INDEX_NAMES[@]}"; do
    NAME="${INDEX_NAMES[$i]}"
    CSV="${RESULT_DIR}/${NAME}.csv"
    if [ -f "${CSV}" ]; then
        AVG=$(awk -F',' 'NR>1 {p+=$3; r+=$4; n++} END {printf "%.6f %.6f", p/n, r/n}' "${CSV}")
        AVG_P=$(echo "${AVG}" | awk '{print $1}')
        AVG_R=$(echo "${AVG}" | awk '{print $2}')
        printf "%-20s %12s %12s\n" "${NAME}" "${AVG_P}" "${AVG_R}"
    fi
done

echo ""
echo "All results saved to: ${RESULT_DIR}/"
