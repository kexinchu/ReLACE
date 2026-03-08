#!/bin/bash
# RL adaptive params: train (Phase 0+1) then test (Phase 2 bandit).
# Requires at least 7 minutes train to get 5+ warmup samples for FitOffline.
set -e
BIN="${BIN:-./test/test_ours}"
BASE_INDEX="${BASE_INDEX:-/workspace/OOD-ANNS/NGFix/data/t2i-10M/t2i_10M_HNSWBottom_M16_efC500_MEX48_8M.index}"
TRAIN_QUERY="${TRAIN_QUERY:-/workspace/OOD-ANNS/data/Text2Image10M/query.10K.fbin}"
TRAIN_GT="${TRAIN_GT:-/workspace/OOD-ANNS/data/Text2Image10M/groundtruth-computed.10k.ibin}"
ADDITIONAL="${ADDITIONAL:-/workspace/OOD-ANNS/NGFix/data/t2i-10M/base.additional.2M.fbin}"
RESULT_DIR="${RESULT_DIR:-./rl_out}"
TRAIN_MIN="${TRAIN_MIN:-10}"
TEST_MIN="${TEST_MIN:-3}"

echo "=== RL Train (Phase 0 + Phase 1) ==="
echo "  result_dir=$RESULT_DIR  train_min=$TRAIN_MIN  (need >=7 for 5+ warmup samples)"
mkdir -p "$RESULT_DIR"
"$BIN" --base_index_path "$BASE_INDEX" \
  --train_query_path "$TRAIN_QUERY" \
  --train_gt_path "$TRAIN_GT" \
  --additional_vector_path "$ADDITIONAL" \
  --metric ip_float \
  --result_dir "$RESULT_DIR" \
  --mode train \
  --duration_minutes "$TRAIN_MIN" \
  --rl_model_path "$RESULT_DIR/rl_model.bin"

echo ""
echo "=== RL Test (Phase 2 bandit) ==="
echo "  duration_minutes=$TEST_MIN  rl_model_path=$RESULT_DIR/rl_model.bin"
"$BIN" --base_index_path "$BASE_INDEX" \
  --train_query_path "$TRAIN_QUERY" \
  --train_gt_path "$TRAIN_GT" \
  --additional_vector_path "$ADDITIONAL" \
  --metric ip_float \
  --result_dir "$RESULT_DIR" \
  --mode test \
  --rl_model_path "$RESULT_DIR/rl_model.bin" \
  --duration_minutes "$TEST_MIN"

echo ""
echo "Done. Results in $RESULT_DIR"
