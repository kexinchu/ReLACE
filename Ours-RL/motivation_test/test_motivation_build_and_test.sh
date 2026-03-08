#!/bin/bash

# Motivation Test: Test base index and optimized indexes with easy/hard query data
# This script:
# 1. Tests base.index with 10k test queries at different efSearch values
# 2. Tests easy_query_base.index (optimized with easy queries) with 10k test queries
# 3. Tests hard_query_base.index (optimized with hard queries) with 10k test queries
# 4. Outputs recall, ndc, latency data for all three indexes

set -e  # Exit on error

# Configuration
BASE_INDEX_PATH="/workspace/OOD-ANNS/Ours/data/comparison_10M/base.index"  # Base index to test
TEST_QUERY_PATH="/workspace/RoarGraph/data/t2i-10M/query.10k.fbin"
TEST_GT_PATH="/workspace/RoarGraph/data/t2i-10M/groundtruth-computed.10k.ibin"

METRIC="ip_float"
K=100
NUM_TEST_QUERIES=10000

# Output directory
OUTPUT_DIR="/workspace/OOD-ANNS/Ours/data/motivation_test"
mkdir -p ${OUTPUT_DIR}

# Optimized index paths (already optimized)
EASY_OPTIMIZED_INDEX_PATH="${OUTPUT_DIR}/easy_optimized.index"
HARD_OPTIMIZED_INDEX_PATH="${OUTPUT_DIR}/hard_optimized.index"

# Result paths
BASE_RESULT_PATH="${OUTPUT_DIR}/base_index_test_results.csv"
EASY_RESULT_PATH="${OUTPUT_DIR}/easy_optimized_test_results.csv"
HARD_RESULT_PATH="${OUTPUT_DIR}/hard_optimized_test_results.csv"

# efSearch values from 100 to 5000 with interval 100
EF_SEARCH_VALUES="100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1400,1500,1600,1700,1800,1900,2000,2100,2200,2300,2400,2500,2600,2700,2800,2900,3000"

# Build directory
OURS_BUILD_DIR="/workspace/OOD-ANNS/Ours/build"

echo "=========================================="
echo "Motivation Test: Test Base Index and Optimized Indexes"
echo "=========================================="
echo "Base index: ${BASE_INDEX_PATH}"
echo "Easy optimized index: ${EASY_OPTIMIZED_INDEX_PATH}"
echo "Hard optimized index: ${HARD_OPTIMIZED_INDEX_PATH}"
echo "Test queries: ${TEST_QUERY_PATH}"
echo "Test GT: ${TEST_GT_PATH}"
echo "Output directory: ${OUTPUT_DIR}"
echo "efSearch values: ${EF_SEARCH_VALUES}"
echo ""

# Check if input files exist
if [ ! -f "${BASE_INDEX_PATH}" ]; then
    echo "ERROR: Base index file not found: ${BASE_INDEX_PATH}"
    exit 1
fi

if [ ! -f "${EASY_OPTIMIZED_INDEX_PATH}" ]; then
    echo "ERROR: Easy optimized index file not found: ${EASY_OPTIMIZED_INDEX_PATH}"
    exit 1
fi

if [ ! -f "${HARD_OPTIMIZED_INDEX_PATH}" ]; then
    echo "ERROR: Hard optimized index file not found: ${HARD_OPTIMIZED_INDEX_PATH}"
    exit 1
fi

if [ ! -f "${TEST_QUERY_PATH}" ]; then
    echo "ERROR: Test query file not found: ${TEST_QUERY_PATH}"
    exit 1
fi

if [ ! -f "${TEST_GT_PATH}" ]; then
    echo "ERROR: Test GT file not found: ${TEST_GT_PATH}"
    exit 1
fi

# Step 1: Build test programs if needed
echo "=== Step 1: Building Test Programs ==="
cd ${OURS_BUILD_DIR}
if [ ! -f "motivation_test/test_motivation_test_index" ]; then
    echo "Building test_motivation_test_index..."
    make test_motivation_test_index
fi
echo ""

# Step 2: Test base index with different efSearch values
echo "=== Step 2: Testing Base Index ==="
echo "Testing with different efSearch values..."
${OURS_BUILD_DIR}/motivation_test/test_motivation_test_index \
    --index_path ${BASE_INDEX_PATH} \
    --test_query_path ${TEST_QUERY_PATH} \
    --test_gt_path ${TEST_GT_PATH} \
    --metric ${METRIC} \
    --output_file ${BASE_RESULT_PATH} \
    --K ${K} \
    --num_queries ${NUM_TEST_QUERIES} \
    --ef_search_values ${EF_SEARCH_VALUES}

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to test base index"
    exit 1
fi
echo "Base index test completed"
echo "Results saved to: ${BASE_RESULT_PATH}"
echo ""

# Step 3: Test easy optimized index with different efSearch values
echo "=== Step 3: Testing Easy Optimized Index ==="
echo "Testing with different efSearch values..."
${OURS_BUILD_DIR}/motivation_test/test_motivation_test_index \
    --index_path ${EASY_OPTIMIZED_INDEX_PATH} \
    --test_query_path ${TEST_QUERY_PATH} \
    --test_gt_path ${TEST_GT_PATH} \
    --metric ${METRIC} \
    --output_file ${EASY_RESULT_PATH} \
    --K ${K} \
    --num_queries ${NUM_TEST_QUERIES} \
    --ef_search_values ${EF_SEARCH_VALUES}

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to test easy optimized index"
    exit 1
fi
echo "Easy optimized index test completed"
echo "Results saved to: ${EASY_RESULT_PATH}"
echo ""

# Step 4: Test hard optimized index with different efSearch values
echo "=== Step 4: Testing Hard Optimized Index ==="
echo "Testing with different efSearch values..."
${OURS_BUILD_DIR}/motivation_test/test_motivation_test_index \
    --index_path ${HARD_OPTIMIZED_INDEX_PATH} \
    --test_query_path ${TEST_QUERY_PATH} \
    --test_gt_path ${TEST_GT_PATH} \
    --metric ${METRIC} \
    --output_file ${HARD_RESULT_PATH} \
    --K ${K} \
    --num_queries ${NUM_TEST_QUERIES} \
    --ef_search_values ${EF_SEARCH_VALUES}

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to test hard optimized index"
    exit 1
fi
echo "Hard optimized index test completed"
echo "Results saved to: ${HARD_RESULT_PATH}"
echo ""

# Step 5: Summary
echo "=========================================="
echo "Motivation Test Completed Successfully!"
echo "=========================================="
echo "Base Index: ${BASE_INDEX_PATH}"
echo "Base Index Results: ${BASE_RESULT_PATH}"
echo ""
echo "Easy Optimized Index: ${EASY_OPTIMIZED_INDEX_PATH}"
echo "Easy Optimized Results: ${EASY_RESULT_PATH}"
echo ""
echo "Hard Optimized Index: ${HARD_OPTIMIZED_INDEX_PATH}"
echo "Hard Optimized Results: ${HARD_RESULT_PATH}"
echo ""
echo "All results saved to: ${OUTPUT_DIR}"
echo ""

