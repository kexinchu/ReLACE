#!/bin/bash
set -e

# ============================================================================
# Static Search Test: Relance vs NGFix vs DiskANN on LAION-10M
# efSearch: 100, 200, 300, ..., 2000  (20 configs)
# Single-threaded, 10k queries, K=100
# ============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
DISKANN_DIR="${DISKANN_DIR:-/path/to/DiskANN}"
RESULT_DIR="${BASE_DIR}/Results/Runtime-LAION-10M"

# Dataset paths
DATA_DIR="${BASE_DIR}/data/LAION10M"
QUERY_10K="${DATA_DIR}/query.10k.fbin"
GT_10K="${DATA_DIR}/gt.10k.ibin"
BASE_DATA="${DATA_DIR}/base.10M.fbin"
TRAIN_QUERY="${DATA_DIR}/query.train.2M.fbin"
TRAIN_GT="${DATA_DIR}/train.gt.2M.bin"

# Index paths
RELANCE_INDEX="${DATA_DIR}/partial_build.index"
DISKANN_INDEX="${DATA_DIR}/diskann.index"
NGFIX_BOTTOM_INDEX="${DATA_DIR}/laion10M_HNSWBottom_M16_efC500_MEX48.index"
NGFIX_INDEX="${DATA_DIR}/laion10M_HNSW_NGFix_M16_efC500_MEX48.index"

# Executables
RELANCE_BIN="${BASE_DIR}/relance/build/test/test_static_search"
NGFIX_BIN="${BASE_DIR}/NGFix/build/test/test_static_search"
NGFIX_BUILD_BOTTOM="${BASE_DIR}/NGFix/build/test/build_hnsw_bottom"
NGFIX_BUILD_NGFIX="${BASE_DIR}/NGFix/build/test/build_hnsw_ngfix"
DISKANN_SEARCH="${DISKANN_DIR}/build/tests/search_memory_index"

# Parameters
METRIC="ip_float"
K=100
M=16
MEX=48
EFC=500

# Output CSVs
RELANCE_CSV="${RESULT_DIR}/static_search_relance.csv"
NGFIX_CSV="${RESULT_DIR}/static_search_ngfix.csv"
DISKANN_CSV="${RESULT_DIR}/static_search_diskann.csv"

mkdir -p "${RESULT_DIR}"

echo "============================================"
echo "Static Search Test on LAION-10M"
echo "efSearch: 100-2000 (step 100), K=${K}"
echo "Single-threaded, 10k queries"
echo "============================================"

# ─── Step 1: Build NGFix LAION Index (if not exists) ─────────────────────────

if [ ! -f "${NGFIX_BOTTOM_INDEX}" ]; then
    echo ""
    echo ">>> Step 1a: Building NGFix HNSWBottom index for LAION-10M..."
    echo "    This may take several hours for 10M vectors (512 dim)."
    echo "    M=${M}, MEX=${MEX}, efC=${EFC}"
    echo ""
    ${NGFIX_BUILD_BOTTOM} \
        --base_data_path "${BASE_DATA}" \
        --metric "${METRIC}" \
        --result_hnsw_index_path "${NGFIX_BOTTOM_INDEX}" \
        --M ${M} --MEX ${MEX} --efC ${EFC}
    echo "    HNSWBottom index saved to: ${NGFIX_BOTTOM_INDEX}"
else
    echo ">>> Step 1a: NGFix HNSWBottom index already exists, skipping."
fi

if [ ! -f "${NGFIX_INDEX}" ]; then
    echo ""
    echo ">>> Step 1b: Building NGFix index (training with 2M queries)..."
    echo "    This may take several hours."
    echo ""
    ${NGFIX_BUILD_NGFIX} \
        --train_query_path "${TRAIN_QUERY}" \
        --train_gt_path "${TRAIN_GT}" \
        --base_graph_path "${NGFIX_BOTTOM_INDEX}" \
        --metric "${METRIC}" \
        --result_index_path "${NGFIX_INDEX}"
    echo "    NGFix index saved to: ${NGFIX_INDEX}"
else
    echo ">>> Step 1b: NGFix index already exists, skipping."
fi

# ─── Step 2: Run Relance Static Search ───────────────────────────────────────

echo ""
echo ">>> Step 2: Running Relance static search..."
echo "    Index: ${RELANCE_INDEX}"
echo ""
export OMP_NUM_THREADS=1
${RELANCE_BIN} \
    --index_path "${RELANCE_INDEX}" \
    --query_path "${QUERY_10K}" \
    --gt_path "${GT_10K}" \
    --metric "${METRIC}" \
    --K ${K} \
    --output "${RELANCE_CSV}"
echo "    Relance results saved to: ${RELANCE_CSV}"

# ─── Step 3: Run NGFix Static Search ─────────────────────────────────────────

echo ""
echo ">>> Step 3: Running NGFix static search..."
echo "    Index: ${NGFIX_INDEX}"
echo ""
export OMP_NUM_THREADS=1
${NGFIX_BIN} \
    --index_path "${NGFIX_INDEX}" \
    --test_query_path "${QUERY_10K}" \
    --test_gt_path "${GT_10K}" \
    --metric "${METRIC}" \
    --K ${K} \
    --result_path "${NGFIX_CSV}"
echo "    NGFix results saved to: ${NGFIX_CSV}"

# ─── Step 4: Run DiskANN Static Search ───────────────────────────────────────

echo ""
echo ">>> Step 4: Running DiskANN static search..."
echo "    Index: ${DISKANN_INDEX}"
echo ""
# DiskANN uses -L for efSearch equivalent, -T for threads
# Capture stdout and parse into CSV (evaluation_save_path has cumulative recall bug)
DISKANN_RAW="${RESULT_DIR}/diskann_raw_output.txt"
${DISKANN_SEARCH} \
    --data_type float \
    --dist_fn mips \
    --index_path_prefix "${DISKANN_INDEX}" \
    --query_file "${QUERY_10K}" \
    --gt_file "${DATA_DIR}/gt.10k.diskann.ibin" \
    -K ${K} \
    -T 1 \
    --dynamic true \
    --tags true \
    -L 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 \
    --result_path "${RESULT_DIR}/diskann_raw" \
    2>&1 | tee "${DISKANN_RAW}"

# Parse DiskANN stdout into CSV
# With --tags, output format: L  QPS  Mean_Latency(us)  99.9_Latency  Recall@K (no avg_cmps)
echo "efs,recall,latency_ms" > "${DISKANN_CSV}"
grep -E '^\s+[0-9]+' "${DISKANN_RAW}" | awk '{
    efs=$1; qps=$2; latency_us=$3; p999=$4; recall=$5;
    latency_ms = latency_us / 1000.0;
    recall_frac = recall / 100.0;
    printf "%d,%.6f,%.4f\n", efs, recall_frac, latency_ms;
}' >> "${DISKANN_CSV}"

echo "    DiskANN results saved to: ${DISKANN_CSV}"

# ─── Summary ─────────────────────────────────────────────────────────────────

echo ""
echo "============================================"
echo "All static search tests completed!"
echo ""
echo "Results:"
echo "  Relance: ${RELANCE_CSV}"
echo "  NGFix:   ${NGFIX_CSV}"
echo "  DiskANN: ${DISKANN_CSV}"
echo "============================================"
