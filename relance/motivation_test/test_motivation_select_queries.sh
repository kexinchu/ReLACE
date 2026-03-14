#!/bin/bash

# Motivation Test: Easy vs Hard Query Graph Enhancement
# This script:
# 1. Selects 1M easy (highest recall) and 1M hard (lowest recall) queries
# 2. Builds indices using ngfix method for both query sets
# 3. Tests both indices with test queries at different efSearch values

set -e  # Exit on error

# Configuration
BASE_INDEX_PATH="/workspace/OOD-ANNS/Ours/data/comparison_10M/base.index"
TRAIN_QUERY_PATH="/workspace/RoarGraph/data/t2i-10M/query.train.10M.fbin"
TRAIN_GT_PATH="/workspace/RoarGraph/data/t2i-10M/train.gt.bin"
TEST_QUERY_PATH="/workspace/RoarGraph/data/t2i-10M/query.10k.fbin"
TEST_GT_PATH="/workspace/RoarGraph/data/t2i-10M/groundtruth-computed.10k.ibin"

METRIC="ip_float"
K=100
EF_SEARCH_SELECT=1000  # efSearch used for selecting queries
NUM_SELECT=1000000     # 1M queries
NUM_TEST_QUERIES=10000 # 10k test queries

# Output directory
OUTPUT_DIR="/workspace/OOD-ANNS/Ours/data/motivation_test"
mkdir -p ${OUTPUT_DIR}

# Build directories
OURS_BUILD_DIR="/workspace/OOD-ANNS/Ours/build"
NGFIX_BUILD_DIR="/workspace/OOD-ANNS/NGFix/build"

echo "=========================================="
echo "Motivation Test: Easy vs Hard Query Graph Enhancement"
echo "=========================================="
echo "Base index: ${BASE_INDEX_PATH}"
echo "Train queries: ${TRAIN_QUERY_PATH}"
echo "Train GT: ${TRAIN_GT_PATH}"
echo "Test queries: ${TEST_QUERY_PATH}"
echo "Test GT: ${TEST_GT_PATH}"
echo "Output directory: ${OUTPUT_DIR}"
echo ""

# Step 1: Build test programs if needed
echo "=== Step 1: Building Test Programs ==="
cd ${OURS_BUILD_DIR}
if [ ! -f "motivation_test/test_motivation_select_queries" ]; then
    echo "Building test_motivation_select_queries..."
    make test_motivation_select_queries
fi
if [ ! -f "motivation_test/test_motivation_recall_requirement" ]; then
    echo "Building test_motivation_recall_requirement..."
    make test_motivation_recall_requirement
fi
echo ""

# Step 2: Select easy and hard queries
echo "=== Step 2: Selecting Easy and Hard Queries ==="
EASY_QUERY_PATH="${OUTPUT_DIR}/easy_query.1M.fbin"
EASY_GT_PATH="${OUTPUT_DIR}/easy_query.1M.gt.bin"
HARD_QUERY_PATH="${OUTPUT_DIR}/hard_query.1M.fbin"
HARD_GT_PATH="${OUTPUT_DIR}/hard_query.1M.gt.bin"

if [ ! -f "${EASY_QUERY_PATH}" ] || [ ! -f "${HARD_QUERY_PATH}" ]; then
    echo "Selecting queries based on recall..."
    ${OURS_BUILD_DIR}/motivation_test/test_motivation_select_queries \
        --base_index_path ${BASE_INDEX_PATH} \
        --train_query_path ${TRAIN_QUERY_PATH} \
        --train_gt_path ${TRAIN_GT_PATH} \
        --metric ${METRIC} \
        --output_dir ${OUTPUT_DIR} \
        --K ${K} \
        --ef_search ${EF_SEARCH_SELECT} \
        --num_select ${NUM_SELECT} \
        --num_threads 64
    
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to select queries"
        exit 1
    fi
    echo "Query selection completed"
else
    echo "Query files already exist, skipping selection"
fi
echo ""

# Step 3: Test easy queries with recall requirements
echo "=== Step 3: Testing Easy Queries with Recall Requirements ==="
EASY_OUTPUT_DIR="${OUTPUT_DIR}/easy_query_recall_test"
mkdir -p ${EASY_OUTPUT_DIR}

echo "Testing easy queries on base.index with recall requirements: 0.90, 0.95, 0.99"
${OURS_BUILD_DIR}/motivation_test/test_motivation_recall_requirement \
    --index_path ${BASE_INDEX_PATH} \
    --test_query_path ${EASY_QUERY_PATH} \
    --test_gt_path ${EASY_GT_PATH} \
    --metric ${METRIC} \
    --output_dir ${EASY_OUTPUT_DIR} \
    --K ${K} \
    --num_queries ${NUM_SELECT} \
    --target_recalls 0.90,0.95,0.99 \
    --min_ef 50 \
    --max_ef 2000

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to test easy queries with recall requirements"
    exit 1
fi
echo "Easy query recall requirement test completed"
echo ""

# Step 4: Test hard queries with recall requirements
echo "=== Step 4: Testing Hard Queries with Recall Requirements ==="
HARD_OUTPUT_DIR="${OUTPUT_DIR}/hard_query_recall_test"
mkdir -p ${HARD_OUTPUT_DIR}

echo "Testing hard queries on base.index with recall requirements: 0.90, 0.95, 0.99"
${OURS_BUILD_DIR}/motivation_test/test_motivation_recall_requirement \
    --index_path ${BASE_INDEX_PATH} \
    --test_query_path ${HARD_QUERY_PATH} \
    --test_gt_path ${HARD_GT_PATH} \
    --metric ${METRIC} \
    --output_dir ${HARD_OUTPUT_DIR} \
    --K ${K} \
    --num_queries ${NUM_SELECT} \
    --target_recalls 0.90,0.95,0.99 \
    --min_ef 50 \
    --max_ef 2000

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to test hard queries with recall requirements"
    exit 1
fi
echo "Hard query recall requirement test completed"
echo ""

# Step 5: Summary
echo "=========================================="
echo "Motivation Test Completed Successfully!"
echo "=========================================="
echo "Results for Easy Queries:"
echo "  Output directory: ${EASY_OUTPUT_DIR}"
echo "  - Per-query NDC files: ndc_recall_0_90.csv, ndc_recall_0_95.csv, ndc_recall_0_99.csv"
echo "  - Per-query latency files: latency_recall_0_90.csv, latency_recall_0_95.csv, latency_recall_0_99.csv"
echo "  - Summary file: summary_mean.csv"
echo ""
echo "Results for Hard Queries:"
echo "  Output directory: ${HARD_OUTPUT_DIR}"
echo "  - Per-query NDC files: ndc_recall_0_90.csv, ndc_recall_0_95.csv, ndc_recall_0_99.csv"
echo "  - Per-query latency files: latency_recall_0_90.csv, latency_recall_0_95.csv, latency_recall_0_99.csv"
echo "  - Summary file: summary_mean.csv"
echo ""
