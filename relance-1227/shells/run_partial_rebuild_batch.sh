#!/bin/bash
# Partial rebuild batch: 10 rounds, each insert 226800, delete 20% ngfix on old nodes, NGFixOptimized, save.
# Usage: run_partial_rebuild_batch.sh [num_rounds]
#  If num_rounds is given (e.g. 1), run that many rounds for testing.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELANCE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$RELANCE_DIR/build"
DATA_ROOT="$(cd "$RELANCE_DIR/../data" && pwd)"

BASE_INDEX="$DATA_ROOT/Text2Image10M/partial_rebuild.index"
ADDITIONAL="$DATA_ROOT/Text2Image10M/base.additional.10M.fbin"
TRAIN_QUERY="$DATA_ROOT/comparison_10M/query.train.2M.fbin"
TRAIN_GT="$DATA_ROOT/comparison_10M/train.gt.2M.bin"
OUTPUT_DIR="$DATA_ROOT/Text2Image10M/middle_index"
NUM_ROUNDS="${1:-10}"

mkdir -p "$OUTPUT_DIR"
cd "$BUILD_DIR"

./test/test_partial_rebuild_batch \
  --base_index_path "$BASE_INDEX" \
  --additional_path "$ADDITIONAL" \
  --train_query_path "$TRAIN_QUERY" \
  --train_gt_path "$TRAIN_GT" \
  --output_dir "$OUTPUT_DIR" \
  --metric ip_float \
  --num_rounds "$NUM_ROUNDS"

echo "Done. Output indices in $OUTPUT_DIR"
