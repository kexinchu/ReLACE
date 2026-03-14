#!/bin/bash
# Incremental data collection with validation
# Step 1: Collect small batch (100-1000 queries) and validate
# Step 2: If validation passes, continue with full collection

set -e  # Exit on error

cd /workspace/OOD-ANNS/Ours

DATASET=${1:-"Text2Image10M"}
TEST_QUERIES=${2:-2000}  # Start with 500 queries for validation
FULL_QUERIES=${3:-""}    # Full number of queries (will use dataset default if not provided)

echo "=========================================="
echo "Incremental Data Collection: $DATASET"
echo "=========================================="
echo ""

# Dataset configurations
declare -A CONFIG

case $DATASET in
    "Text2Image10M")
        CONFIG["base"]="/workspace/RoarGraph/data/Text2Image10M/base.10M.fbin"
        # Try to find query.train.10M.fbin in common locations
        if [ -f "/workspace/OOD-ANNS/data/Text2Image10M/query.train.10M.fbin" ]; then
            CONFIG["train_query"]="/workspace/OOD-ANNS/data/Text2Image10M/query.train.10M.fbin"
        elif [ -f "/workspace/RoarGraph/data/Text2Image10M/query.train.10M.fbin" ]; then
            CONFIG["train_query"]="/workspace/RoarGraph/data/Text2Image10M/query.train.10M.fbin"
        elif [ -f "/workspace/vectordbindexing/Text2Image10M/query.train.10M.fbin" ]; then
            CONFIG["train_query"]="/workspace/vectordbindexing/Text2Image10M/query.train.10M.fbin"
        else
            CONFIG["train_query"]="/workspace/RoarGraph/data/Text2Image10M/query.train.10M.fbin"  # Default, will fail if not exists
        fi
        # Try to find train.gt.bin in common locations
        if [ -f "/workspace/OOD-ANNS/data/Text2Image10M/train.gt.bin" ]; then
            CONFIG["train_gt"]="/workspace/OOD-ANNS/data/Text2Image10M/train.gt.bin"
        elif [ -f "/workspace/RoarGraph/data/Text2Image10M/train.gt.bin" ]; then
            CONFIG["train_gt"]="/workspace/RoarGraph/data/Text2Image10M/train.gt.bin"
        elif [ -f "/workspace/OOD-ANNS/NGFix/data/Text2Image10M/train.gt.bin" ]; then
            CONFIG["train_gt"]="/workspace/OOD-ANNS/NGFix/data/Text2Image10M/train.gt.bin"
        else
            CONFIG["train_gt"]="/workspace/RoarGraph/data/Text2Image10M/train.gt.bin"  # Default, will fail if not exists
        fi
        CONFIG["test_query"]="/workspace/RoarGraph/data/Text2Image10M/query.10k.fbin"
        CONFIG["test_gt"]="/workspace/RoarGraph/data/Text2Image10M/groundtruth-computed.10k.ibin"
        CONFIG["metric"]="ip_float"
        CONFIG["index"]="/workspace/OOD-ANNS/data/comparison_10M/base.index"
        if [ -z "$FULL_QUERIES" ]; then
            FULL_QUERIES=200000  # 200K
        fi
        ;;
    *)
        echo "Error: Unsupported dataset: $DATASET"
        echo "Supported: t2i-10M"
        exit 1
        ;;
esac

OUTPUT_DIR="data/${DATASET}"
mkdir -p "$OUTPUT_DIR"

# Check required files
if [ ! -f "${CONFIG["index"]}" ]; then
    echo "❌ Index not found: ${CONFIG["index"]}"
    echo "   Please build the index first or use train_single_dataset.sh"
    exit 1
fi

if [ ! -f "${CONFIG["train_query"]}" ]; then
    echo "❌ Train query file not found: ${CONFIG["train_query"]}"
    exit 1
fi

if [ ! -f "${CONFIG["train_gt"]}" ]; then
    echo "❌ Train GT file not found: ${CONFIG["train_gt"]}"
    exit 1
fi

# Step 1: Collect test batch
echo "Step 1: Collecting test batch ($TEST_QUERIES queries) for validation..."
echo ""

TEST_FEATURE_CACHE="${OUTPUT_DIR}/hardness_features_${TEST_QUERIES}q.bin"
TEST_RESULT_PATH="${OUTPUT_DIR}/hardness_predictor_${TEST_QUERIES}q.json"
TEST_LOG_PATH="${OUTPUT_DIR}/data_collection_${TEST_QUERIES}q.log"

cd build

echo "Running test collection..."
echo "  Queries: $TEST_QUERIES"
echo "  Output: $TEST_FEATURE_CACHE"
echo "  Log: $TEST_LOG_PATH"
echo ""

# Use all available CPUs (remove taskset restriction for maximum parallelism)
./test/test_hardness_predictor_tree \
    --train_query_path "${CONFIG["train_query"]}" \
    --train_gt_path "${CONFIG["train_gt"]}" \
    --test_query_path "${CONFIG["test_query"]}" \
    --test_gt_path "${CONFIG["test_gt"]}" \
    --metric "${CONFIG["metric"]}" \
    --K 100 \
    --num_queries "$TEST_QUERIES" \
    --index_path "${CONFIG["index"]}" \
    --result_path "/workspace/OOD-ANNS/$TEST_RESULT_PATH" \
    --feature_cache_path "/workspace/OOD-ANNS/$TEST_FEATURE_CACHE" \
    --mode collect_multi_ef 2>&1 | tee "/workspace/OOD-ANNS/$TEST_LOG_PATH"

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Test collection failed!"
    exit 1
fi

cd /workspace/OOD-ANNS/Ours

echo ""
echo "Step 1.5: Generating feature metadata..."
echo ""

# Generate feature metadata
python3 scripts/generate_feature_metadata.py "$TEST_FEATURE_CACHE"

echo ""
echo "Step 2: Validating collected test data..."
echo ""

# Validate the test data
python3 scripts/validate_collected_data.py "/workspace/OOD-ANNS/$TEST_FEATURE_CACHE" "/workspace/OOD-ANNS/${TEST_FEATURE_CACHE}.rmax"

VALIDATION_RESULT=$?

if [ $VALIDATION_RESULT -ne 0 ]; then
    echo ""
    echo "❌ Data validation failed!"
    echo "   Please check the validation output above and fix any issues."
    echo "   Test data saved at: $TEST_FEATURE_CACHE"
    exit 1
fi

echo ""
echo "✅ Test data validation passed!"
echo ""

# Ask for confirmation before full collection
echo "Step 3: Proceeding with full collection ($FULL_QUERIES queries)..."
echo "   This will take a significant amount of time."
echo "   Press Ctrl+C within 5 seconds to cancel..."
sleep 5

FULL_FEATURE_CACHE="${OUTPUT_DIR}/hardness_features.bin"
FULL_RESULT_PATH="${OUTPUT_DIR}/hardness_predictor.json"
FULL_LOG_PATH="${OUTPUT_DIR}/data_collection.log"

# Check if full data already exists
if [ -f "$FULL_FEATURE_CACHE" ]; then
    size=$(ls -lh "$FULL_FEATURE_CACHE" | awk '{print $5}')
    echo ""
    echo "⚠️  Full data file already exists: $FULL_FEATURE_CACHE"
    echo "   Size: $size"
    read -p "   Overwrite? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "   Skipping full collection."
        exit 0
    fi
    rm -f "$FULL_FEATURE_CACHE" "${FULL_FEATURE_CACHE}.rmax"
fi

echo ""
echo "Starting full collection..."
echo "  Queries: $FULL_QUERIES"
echo "  Total data points: $((FULL_QUERIES * 20))"
echo "  Output: $FULL_FEATURE_CACHE"
echo "  Log: $FULL_LOG_PATH"
echo "  This may take several hours..."
echo ""

cd build

# Check if binary exists
if [ ! -f "./test/test_hardness_predictor_tree" ]; then
    echo "❌ Binary not found: ./test/test_hardness_predictor_tree"
    echo "   Building..."
    make -j8 test_hardness_predictor_tree
    if [ $? -ne 0 ]; then
        echo "❌ Build failed!"
        exit 1
    fi
fi

# Use all available CPUs for maximum efficiency
./test/test_hardness_predictor_tree \
    --train_query_path "${CONFIG["train_query"]}" \
    --train_gt_path "${CONFIG["train_gt"]}" \
    --test_query_path "${CONFIG["test_query"]}" \
    --test_gt_path "${CONFIG["test_gt"]}" \
    --metric "${CONFIG["metric"]}" \
    --K 100 \
    --num_queries "$FULL_QUERIES" \
    --index_path "${CONFIG["index"]}" \
    --result_path "/workspace/OOD-ANNS/$FULL_RESULT_PATH" \
    --feature_cache_path "/workspace/OOD-ANNS/$FULL_FEATURE_CACHE" \
    --mode collect_multi_ef 2>&1 | tee "/workspace/OOD-ANNS/$FULL_LOG_PATH"

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Full collection failed!"
    exit 1
fi

cd /workspace/OOD-ANNS/Ours

echo ""
echo "Step 3.5: Generating feature metadata for full data..."
echo ""

# Generate feature metadata
python3 scripts/generate_feature_metadata.py "/workspace/OOD-ANNS/$FULL_FEATURE_CACHE"

echo ""
echo "Step 4: Validating full collected data..."
echo ""

# Validate the full data
python3 scripts/validate_collected_data.py "/workspace/OOD-ANNS/$FULL_FEATURE_CACHE" "/workspace/OOD-ANNS/${FULL_FEATURE_CACHE}.rmax"

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Full data validation failed!"
    echo "   Please check the validation output above."
    exit 1
fi

echo ""
echo "=========================================="
echo "✅ Data Collection Complete!"
echo "=========================================="
echo ""
echo "Results:"
echo "  - Test data: $TEST_FEATURE_CACHE"
echo "  - Full data: $FULL_FEATURE_CACHE"
echo "  - Log: $FULL_LOG_PATH"
echo ""

