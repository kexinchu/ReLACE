#!/bin/bash

# Test GT Statistics for Easy and Hard Queries
# This script calculates average radius, LID, and other distribution metrics

set -e

# Configuration
# Try to find base data file
if [ -f "/workspace/RoarGraph/data/t2i-10M/base.10M.fbin" ]; then
    BASE_DATA_PATH="/workspace/RoarGraph/data/t2i-10M/base.10M.fbin"
elif [ -f "/workspace/RoarGraph/data/t2i-10M/base.fbin" ]; then
    BASE_DATA_PATH="/workspace/RoarGraph/data/t2i-10M/base.fbin"
else
    echo "ERROR: Base data file not found"
    exit 1
fi
EASY_QUERY_PATH="/workspace/OOD-ANNS/Ours/data/motivation_test/easy_query.1M.fbin"
EASY_GT_PATH="/workspace/OOD-ANNS/Ours/data/motivation_test/easy_query.1M.gt.bin"
HARD_QUERY_PATH="/workspace/OOD-ANNS/Ours/data/motivation_test/hard_query.1M.fbin"
HARD_GT_PATH="/workspace/OOD-ANNS/Ours/data/motivation_test/hard_query.1M.gt.bin"

METRIC="ip_float"
K=100
NUM_QUERIES=1000000
NUM_THREADS=64

# Output directory
OUTPUT_DIR="/workspace/OOD-ANNS/Ours/data/motivation_test"
OUTPUT_FILE="${OUTPUT_DIR}/gt_statistics.csv"

# Build directory
OURS_BUILD_DIR="/workspace/OOD-ANNS/Ours/build"

echo "=========================================="
echo "GT Statistics Test for Easy/Hard Queries"
echo "=========================================="
echo "Base data: ${BASE_DATA_PATH}"
echo "Easy queries: ${EASY_QUERY_PATH}"
echo "Hard queries: ${HARD_QUERY_PATH}"
echo "Output file: ${OUTPUT_FILE}"
echo ""

# Step 1: Build test program if needed
echo "=== Step 1: Building Test Program ==="
cd ${OURS_BUILD_DIR}
if [ ! -f "motivation_test/test_motivation_gt_statistics" ]; then
    echo "Building test_motivation_gt_statistics..."
    make test_motivation_gt_statistics
fi
echo ""

# Step 2: Run GT statistics test
echo "=== Step 2: Calculating GT Statistics ==="
${OURS_BUILD_DIR}/motivation_test/test_motivation_gt_statistics \
    --base_data_path ${BASE_DATA_PATH} \
    --easy_query_path ${EASY_QUERY_PATH} \
    --easy_gt_path ${EASY_GT_PATH} \
    --hard_query_path ${HARD_QUERY_PATH} \
    --hard_gt_path ${HARD_GT_PATH} \
    --metric ${METRIC} \
    --output_file ${OUTPUT_FILE} \
    --K ${K} \
    --num_queries ${NUM_QUERIES} \
    --num_threads ${NUM_THREADS}

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to calculate GT statistics"
    exit 1
fi

echo ""
echo "=========================================="
echo "GT Statistics Test Completed!"
echo "=========================================="
echo "Results saved to: ${OUTPUT_FILE}"
echo ""
echo "Results:"
cat ${OUTPUT_FILE}
echo ""

