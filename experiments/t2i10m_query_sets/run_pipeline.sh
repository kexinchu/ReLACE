#!/bin/bash
# Text2Image-10M: same five curves, 10x base / insert / queries / repair sets.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="$REPO_ROOT/experiments/t2i10m_query_sets"
NGFIX="$REPO_ROOT/NGFix"
BIN=$NGFIX/build/test
SRC="$REPO_ROOT/data/Text2Image10M"
DATA=$ROOT/data
INDEX=$ROOT/index
RES=$ROOT/results
Q=$ROOT/queries
LOG=$ROOT/logs/pipeline.log
mkdir -p "$DATA" "$INDEX" "$RES" "$Q" "$ROOT/logs" "$ROOT/figures"
exec > >(tee -a "$LOG") 2>&1

event() { echo "PIPELINE_EVENT {\"step\":\"$1\"}"; }

M=16
EFC=500
MEX=48
THREADS=32
EF_SCREEN=100

cd "$NGFIX"
event data_start
python3 "$ROOT/prepare_data.py"
event data_done

event gt_and_build_start
python3 "$ROOT/compute_gt.py" &
gt_pid=$!
if [[ ! -f $INDEX/base.index ]]; then
  stdbuf -oL "$BIN/build_hnsw_bottom" \
    --base_data_path "$SRC/base.10M.fbin" \
    --metric ip_float \
    --result_hnsw_index_path "$INDEX/base.index" \
    --M $M --MEX $MEX --efC $EFC &
  build_pid=$!
else
  event build_base_skipped
  build_pid=
fi
gt_status=0
build_status=0
wait "$gt_pid" || gt_status=$?
if [[ -n $build_pid ]]; then
  wait "$build_pid" || build_status=$?
fi
if [[ $gt_status -ne 0 || $build_status -ne 0 ]]; then
  echo "gt_status=$gt_status build_status=$build_status"
  exit 1
fi
event gt_and_build_done

if [[ ! -f $INDEX/base_after_insert.index ]]; then
  event insert_start
  stdbuf -oL "$BIN/test_hnsw_ngfix_insertion_percentage" \
    --base_data_path "$DATA/insert_2M.fbin" \
    --raw_index_path "$INDEX/base.index" \
    --metric ip_float \
    --result_index_path "$INDEX/base_after_insert.index" \
    --efC $EFC \
    --insert_st_id 10000000 \
    --insert_count 2000000 \
    --vector_offset 10000000 \
    --noise_scale 0
  event insert_done
else
  event insert_skipped
fi

search_one() {
  local index_path=$1
  local query_path=$2
  local gt_path=$3
  local summary=$4
  local per_query=$5
  local efs=${6:-}
  local expect_rows=${7:-21}
  if [[ -f $summary && -f $per_query ]]; then
    local rows
    rows=$(wc -l < "$summary")
    if [[ $rows -ge $((expect_rows + 1)) ]]; then
      echo "skip existing $summary ($rows lines)"
      return
    fi
    echo "rerun incomplete $summary ($rows lines, want >= $((expect_rows + 1)))"
  fi
  local args=(
    --test_query_path "$query_path"
    --test_gt_path "$gt_path"
    --metric ip_float
    --index_path "$index_path"
    --summary_path "$summary"
    --per_query_path "$per_query"
    --K 10
    --threads $THREADS
  )
  if [[ -n $efs ]]; then
    args+=(--efs "$efs")
  fi
  stdbuf -oL "$BIN/search_hnsw_ngfix_perquery" "${args[@]}"
}

event search_base_start
search_one "$INDEX/base_after_insert.index" \
  "$DATA/test_1M.fbin" "$DATA/test_1M.gt.bin" \
  "$RES/base_after_insert_summary.csv" "$RES/base_after_insert_perquery.csv"
event search_base_done

event screen_train_start
search_one "$INDEX/base_after_insert.index" \
  "$DATA/train_1M.fbin" "$DATA/train_1M.gt.bin" \
  "$RES/train_screen_summary.csv" "$RES/train_screen_perquery.csv" \
  "$EF_SCREEN" 1
event screen_train_done

if [[ ! -f $Q/selection_summary.json ]]; then
  event select_start
  python3 "$ROOT/select_queries.py"
  event select_done
else
  event select_skipped
fi

repair_one() {
  local name=$1
  local out=$INDEX/repair_${name}.index
  if [[ -f $out ]]; then
    echo "skip existing $out"
    return
  fi
  event "repair_${name}_start"
  stdbuf -oL "$BIN/repair_ngfix_queries" \
    --train_query_path "$Q/${name}_10k.fbin" \
    --train_gt_path "$Q/${name}_10k.gt.bin" \
    --base_graph_path "$INDEX/base_after_insert.index" \
    --metric ip_float \
    --result_index_path "$out.tmp" \
    --threads $THREADS
  mv "$out.tmp" "$out"
  event "repair_${name}_done"
}

for name in easy hard closest hard_closest; do
  repair_one "$name"
  event "search_${name}_start"
  search_one "$INDEX/repair_${name}.index" \
    "$DATA/test_1M.fbin" "$DATA/test_1M.gt.bin" \
    "$RES/repair_${name}_summary.csv" "$RES/repair_${name}_perquery.csv"
  event "search_${name}_done"
done

event plot_start
python3 "$ROOT/plot_figure.py"
event plot_done
event pipeline_done
