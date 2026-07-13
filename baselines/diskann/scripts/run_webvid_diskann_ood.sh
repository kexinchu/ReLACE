#!/usr/bin/env bash
# WebVid-8M DiskANN (RobustVamana) test:
#   Step 1: Build base index with R=32 (half degree budget)
#   Step 2: OOD enhance with R=64 (remaining 32 slots for OOD edges)
#   Step 3: 300-minute runtime test
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
DISKANN_BUILD_TESTS="${DISKANN_BUILD_TESTS:-/path/to/DiskANN/build/tests}"
DATA_DIR="${DATA_DIR:-${ROOT}/data/WebVid8M}"
RESULT_DIR="${RESULT_DIR:-${ROOT}/Results/Runtime-WebVid-8M}"
TRAIN_QUERY_FILE="${TRAIN_QUERY_FILE:-${DATA_DIR}/query.train.500k.fbin}"
DURATION_MINUTES="${DURATION_MINUTES:-300}"
mkdir -p "${RESULT_DIR}"

INDEX_PREFIX="${DATA_DIR}/webvid8M_diskann_r32"
OOD_INDEX_PREFIX="${DATA_DIR}/webvid8M_diskann_r32_ood64"

echo "========================================================"
echo "  WebVid-8M DiskANN: R_build=32 + R_ood=64"
echo "  $(date)"
echo "========================================================"
echo "ROOT=${ROOT}"
echo "DISKANN_BUILD_TESTS=${DISKANN_BUILD_TESTS}"
echo "DATA_DIR=${DATA_DIR}"
echo "RESULT_DIR=${RESULT_DIR}"

# Step 1: Build base index (R=32)
echo ""
echo "[Step 1/3] Building base index with R=32  ($(date))"
"${DISKANN_BUILD_TESTS}/build_memory_index" \
    --data_type float \
    --dist_fn mips \
    --data_path "${DATA_DIR}/base.8M.fbin" \
    --index_path_prefix "${INDEX_PREFIX}" \
    --max_degree 32 \
    --Lbuild 100 \
    --alpha 1.2 \
    --num_threads 32
echo "[Step 1/3] Build DONE  ($(date))"

# Step 2: OOD Enhance (R=64, uses remaining 32 slots)
echo ""
echo "[Step 2/3] OOD enhancement with R=64  ($(date))"
"${DISKANN_BUILD_TESTS}/ood_enhance_index" \
    --data_type float \
    --dist_fn mips \
    --index_path_prefix "${INDEX_PREFIX}" \
    --train_query_file "${TRAIN_QUERY_FILE}" \
    --output_index_prefix "${OOD_INDEX_PREFIX}" \
    --R 64 \
    --L 100 \
    --num_threads 32
echo "[Step 2/3] OOD enhancement DONE  ($(date))"

# Step 3: runtime test
echo ""
echo "[Step 3/3] Runtime test (${DURATION_MINUTES} min)  ($(date))"
"${DISKANN_BUILD_TESTS}/runtime_update_diskann" \
    --diskann_index_path "${OOD_INDEX_PREFIX}" \
    --train_query_path "${DATA_DIR}/query.test.2M.fbin" \
    --train_gt_path "${DATA_DIR}/test.gt.2M.bin" \
    --additional_vector_path "${DATA_DIR}/base.additional.2.7M.fbin" \
    --metric ip_float \
    --result_dir "${RESULT_DIR}" \
    --result_file "runtime_diskann.csv" \
    --K 100 \
    --duration_minutes "${DURATION_MINUTES}"
echo "[Step 3/3] Runtime test DONE  ($(date))"

echo ""
echo "========================================================"
echo "  All done  ($(date))"
echo "  Result: ${RESULT_DIR}/runtime_diskann.csv"
echo "========================================================"
