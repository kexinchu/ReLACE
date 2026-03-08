#!/bin/bash

# Motivation Test: Background Repair Impact on Query Performance (Read-Write Interference)
# This script tests the impact of background repair threads on query performance
# Tests different repair probabilities (10%-100%) with corresponding batch sizes (2-20)

set -e  # Exit on error

# Configuration
BASE_INDEX_PATH="/workspace/OOD-ANNS/Ours/data/comparison_10M/base.index"
QUERY_DATA_PATH="/workspace/OOD-ANNS/Ours/data/comparison_10M/query.train.2M.fbin"  # Using first 1M queries

METRIC="ip_float"
K=100
EF_SEARCH=500
EF_SEARCH_GT=1000
NUM_QUERY_THREADS=32  # 32 threads for parallel search processing
NUM_QUERIES=1000000  # 1M queries (first 1M from query.train.2M.fbin)
NUM_THREADS_OMP=64

# Repair probabilities: 0% (control group), 10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%
# Batch size is fixed at 20 for all tests
REPAIR_PROBABILITIES=(0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0)
BATCH_SIZE=20  # Fixed batch size for all tests

# Output directory with timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_DIR="/workspace/OOD-ANNS/Ours/data/motivation_test/background_repair_test/run_${TIMESTAMP}"
mkdir -p ${RUN_DIR}

# Build directory
OURS_BUILD_DIR="/workspace/OOD-ANNS/Ours/build"

echo "=========================================="
echo "Background Repair Impact Test"
echo "=========================================="
echo "Base index: ${BASE_INDEX_PATH}"
echo "Query data: ${QUERY_DATA_PATH}"
echo "Number of queries: ${NUM_QUERIES}"
echo "Number of query threads: ${NUM_QUERY_THREADS}"
echo "Repair probabilities: ${REPAIR_PROBABILITIES[@]}"
echo "Batch size (fixed): ${BATCH_SIZE}"
echo "Output directory: ${RUN_DIR}"
echo ""

# Check if input files exist
if [ ! -f "${BASE_INDEX_PATH}" ]; then
    echo "ERROR: Base index file not found: ${BASE_INDEX_PATH}"
    exit 1
fi

if [ ! -f "${QUERY_DATA_PATH}" ]; then
    echo "ERROR: Query data file not found: ${QUERY_DATA_PATH}"
    exit 1
fi

# Step 1: Build test program if needed
echo "=== Step 1: Building Test Program ==="
cd ${OURS_BUILD_DIR}
if [ ! -f "motivation_test/test_motivation_background_repair" ]; then
    echo "Building test_motivation_background_repair..."
    make test_motivation_background_repair
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to build test_motivation_background_repair"
        exit 1
    fi
fi
echo ""

# Step 2: Run tests for different repair probabilities
echo "=== Step 2: Running Tests for Different Repair Probabilities ===" 

SUMMARY_FILE="${RUN_DIR}/summary_results.csv"
echo "repair_probability,batch_size,overall_time_seconds,actual_qps,avg_recall,avg_latency_ms,p50_latency_ms,p95_latency_ms,p99_latency_ms,avg_ndc,valid_results,total_results,total_repairs" > ${SUMMARY_FILE}

for PROB in "${REPAIR_PROBABILITIES[@]}"; do
    PROB_PERCENT=$(awk "BEGIN {printf \"%.0f\", $PROB * 100}")
    
    echo ""
    echo "----------------------------------------"
    if [ "$PROB" = "0.0" ]; then
        echo "Testing CONTROL GROUP (Repair Probability = 0%)"
    else
        echo "Testing Repair Probability = ${PROB_PERCENT}%, Batch Size = ${BATCH_SIZE}"
    fi
    echo "----------------------------------------"
    
    RESULT_FILE="${RUN_DIR}/prob_${PROB_PERCENT}_batch_${BATCH_SIZE}_results.csv"
    
    echo "Starting test (will measure actual QPS after completion)..."
    
    # Run test
    ${OURS_BUILD_DIR}/motivation_test/test_motivation_background_repair \
        --base_index_path ${BASE_INDEX_PATH} \
        --query_data_path ${QUERY_DATA_PATH} \
        --metric ${METRIC} \
        --output_file ${RESULT_FILE} \
        --K ${K} \
        --ef_search ${EF_SEARCH} \
        --ef_search_gt ${EF_SEARCH_GT} \
        --num_query_threads ${NUM_QUERY_THREADS} \
        --num_repair_threads 1 \
        --repair_probability ${PROB} \
        --batch_size ${BATCH_SIZE} \
        --num_queries ${NUM_QUERIES} \
        --num_threads ${NUM_THREADS_OMP}
    
    if [ $? -ne 0 ]; then
        if [ "$PROB" = "0.0" ]; then
            echo "ERROR: Failed to run CONTROL GROUP test"
        else
            echo "ERROR: Failed to run test for probability=${PROB_PERCENT}%, batch_size=${BATCH_SIZE}"
        fi
        continue
    fi
    
    # Extract summary line from result file (skip comment lines and header)
    SUMMARY_LINE=$(tail -n 1 ${RESULT_FILE})
    if [ ! -z "$SUMMARY_LINE" ]; then
        echo "${SUMMARY_LINE}" >> ${SUMMARY_FILE}
        if [ "$PROB" = "0.0" ]; then
            echo "CONTROL GROUP test completed"
        else
            echo "Test completed for probability=${PROB_PERCENT}%, batch_size=${BATCH_SIZE}"
        fi
        echo "Results saved to: ${RESULT_FILE}"
    else
        echo "WARNING: No summary line found in ${RESULT_FILE}"
    fi
done

echo ""
echo "=========================================="
echo "All Tests Completed!"
echo "=========================================="
echo "Summary results: ${SUMMARY_FILE}"
echo "Individual results in: ${RUN_DIR}/"
echo ""
echo "Summary of results:"
cat ${SUMMARY_FILE}
