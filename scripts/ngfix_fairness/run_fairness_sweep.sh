#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
OUT_DIR="${OUT_DIR:-${ROOT}/Results/NGFix-Fairness}"
SUMMARY="${SUMMARY:-${OUT_DIR}/candidate_runs.csv}"
SUMMARY_DIR="${SUMMARY_DIR:-${OUT_DIR}/summaries}"
RUN_MINUTES="${RUN_MINUTES:-300}"
SEED="${SEED:-42}"
K="${K:-10}"
SEARCH_QPS="${SEARCH_QPS:-1000}"
INSERT_QPS="${INSERT_QPS:-111.111111}"
DELETE_QPS="${DELETE_QPS:-13.888889}"
MODE="${MODE:-ngfix}" # relace | ngfix | both
PARALLEL="${PARALLEL:-1}"
DRY_RUN="${DRY_RUN:-0}"
CPU_SETS_STR="${CPU_SETS:-}"
SKIP_BUILD="${SKIP_BUILD:-0}"

mkdir -p "${OUT_DIR}/logs" "${SUMMARY_DIR}"

RELACE_BIN="${RELACE_BIN:-${ROOT}/relance/build/test/test_ours}"
NGFIX_BIN="${NGFIX_BIN:-${ROOT}/NGFix/build/test/test_ngfix_online_rebuild_v2}"

build_binaries() {
  if [[ "${DRY_RUN}" == "1" || "${SKIP_BUILD}" == "1" ]]; then
    return
  fi
  cmake -S "${ROOT}/relance" -B "${ROOT}/relance/build" >/dev/null
  cmake --build "${ROOT}/relance/build" --target test_ours -j"$(nproc)" >/dev/null
  cmake -S "${ROOT}/NGFix" -B "${ROOT}/NGFix/build" >/dev/null
  cmake --build "${ROOT}/NGFix/build" --target test_ngfix_online_rebuild_v2 -j"$(nproc)" >/dev/null
}

run_or_print() {
  printf '%q ' "$@"
  printf '\n'
}

run_cmd() {
  local -a cmd=("$@")
  if [[ -n "${CPU_SET:-}" ]]; then
    cmd=(taskset -c "${CPU_SET}" "${cmd[@]}")
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    run_or_print "${cmd[@]}"
  else
    "${cmd[@]}"
  fi
}

dataset_args() {
  local ds="$1"
  case "$ds" in
    T2I-10M)
      BASE_RELACE="${ROOT}/data/Text2Image10M/partial_rebuild.index"
      BASE_NGFIX="${ROOT}/data/Text2Image10M/partial_rebuild.index"
      QUERY="${ROOT}/data/Text2Image10M/query.train.10M.fbin"
      GT="${ROOT}/data/Text2Image10M/train.gt.bin"
      UPDATED_GT="${ROOT}/data/Text2Image10M/online_rebuild_results_v2/updated_gt_6M.bin"
      ADD="${ROOT}/data/Text2Image10M/base.additional.10M.fbin"
      REPAIR_QUERY="${ROOT}/data/Text2Image10M/query.train.10M.fbin"
      REPAIR_GT="${ROOT}/data/Text2Image10M/train.gt.bin"
      METRIC="ip_float"
      ;;
    LAION-10M)
      BASE_RELACE="${ROOT}/data/LAION10M/partial_build.index"
      BASE_NGFIX="${ROOT}/data/LAION10M/partial_build.index"
      QUERY="${ROOT}/data/LAION10M/query.test.8M.fbin"
      GT="${ROOT}/data/LAION10M/test.gt.8M.bin"
      UPDATED_GT="${ROOT}/data/LAION10M/online_rebuild_results/aknn_gt_laion_12m.bin"
      ADD="${ROOT}/data/LAION10M/base.additional.10M.fbin"
      REPAIR_QUERY="${ROOT}/data/LAION10M/query.test.8M.fbin"
      REPAIR_GT="${ROOT}/data/LAION10M/test.gt.8M.bin"
      METRIC="l2_float"
      ;;
    WebVid-8M)
      BASE_RELACE="${ROOT}/data/WebVid8M/webvid8M_HNSWBottom_M16_efC500_MEX48.index"
      BASE_NGFIX="${ROOT}/data/WebVid8M/webvid8M_HNSW_NGFix.index"
      QUERY="${ROOT}/data/WebVid8M/query.test.2M.fbin"
      GT="${ROOT}/data/WebVid8M/test.gt.2M.bin"
      UPDATED_GT="${ROOT}/data/WebVid8M/online_rebuild_results/aknn_gt_webvid_10m.bin"
      ADD="${ROOT}/data/WebVid8M/base.additional.2.7M.fbin"
      REPAIR_QUERY="${ROOT}/data/WebVid8M/query.train.2.5M.fbin"
      REPAIR_GT="${ROOT}/data/WebVid8M/train.gt.500k.bin"
      METRIC="ip_float"
      ;;
    *)
      echo "Unknown dataset: ${ds}" >&2
      exit 1
      ;;
  esac
}

run_relace() {
  local ds="$1"
  dataset_args "$ds"
  local tag="${ds}_relace_default_s${SEED}"
  local log="${OUT_DIR}/logs/${tag}.out"
  local summary_file="${SUMMARY_DIR}/${tag}.csv"
  echo "[ReLACE] ${tag} cpu=${CPU_SET:-all}"
  local cmd=(
    "${RELACE_BIN}"
    --dataset "${ds}" --config_id "relace_default" --seed "${SEED}"
    --base_index_path "${BASE_RELACE}"
    --train_query_path "${QUERY}"
    --train_gt_path "${GT}"
    --additional_vector_path "${ADD}"
    --metric "${METRIC}"
    --K "${K}"
    --duration_minutes "${RUN_MINUTES}"
    --result_dir "${OUT_DIR}"
    --result_file "${tag}.minute.csv"
    --run_summary_file "${summary_file}"
    --search_qps "${SEARCH_QPS}"
    --insert_qps "${INSERT_QPS}"
    --delete_qps "${DELETE_QPS}"
  )
  run_cmd "${cmd[@]}" > "${log}" 2>&1
}

run_ngfix() {
  local ds="$1" interval="$2" throttle="$3" budget="$4"
  dataset_args "$ds"

  local threads repair_count efc
  case "$throttle" in
    unthrottled) threads="${NGFIX_THREADS_UNTHROTTLED:-48}" ;;
    heavy) threads="${NGFIX_THREADS_HEAVY:-32}" ;;
    medium) threads="${NGFIX_THREADS_MEDIUM:-16}" ;;
    light) threads="${NGFIX_THREADS_LIGHT:-8}" ;;
    *) echo "Unknown throttle: ${throttle}" >&2; exit 1 ;;
  esac
  case "$budget" in
    small) repair_count=500000; efc=800 ;;
    medium) repair_count=1000000; efc=1200 ;;
    large) repair_count=2000000; efc=1500 ;;
    *) echo "Unknown repair budget: ${budget}" >&2; exit 1 ;;
  esac

  local tag="${ds}_ngfix_i${interval}_${throttle}_${budget}_s${SEED}"
  local log="${OUT_DIR}/logs/${tag}.out"
  local summary_file="${SUMMARY_DIR}/${tag}.csv"
  echo "[NGFix] ${tag} cpu=${CPU_SET:-all}"
  local cmd=(
    "${NGFIX_BIN}"
    --dataset "${ds}" --config_id "${tag}" --seed "${SEED}"
    --base_index_path "${BASE_NGFIX}"
    --train_query_path "${QUERY}"
    --updated_gt_path "${UPDATED_GT}"
    --additional_vector_path "${ADD}"
    --repair_query_path "${REPAIR_QUERY}"
    --repair_gt_path "${REPAIR_GT}"
    --metric "${METRIC}"
    --result_dir "${OUT_DIR}"
    --K "${K}"
    --ef_search 1000
    --rebuild_start_min "${interval}"
    --total_test_min "${RUN_MINUTES}"
    --pre_insert_count 0
    --repair_query_count "${repair_count}"
    --repair_efC "${efc}"
    --num_rebuild_threads "${threads}"
    --mode 1
    --run_summary_file "${summary_file}"
    --search_qps "${SEARCH_QPS}"
    --insert_qps "${INSERT_QPS}"
    --delete_qps "${DELETE_QPS}"
    --throttle_level "${throttle}"
    --repair_batch_or_budget "${budget}"
  )
  run_cmd "${cmd[@]}" > "${log}" 2>&1
}

build_binaries

DATASETS=(${DATASETS:-T2I-10M LAION-10M WebVid-8M})
INTERVALS=(${INTERVALS:-5 10 20 40})
THROTTLES=(${THROTTLES:-unthrottled heavy medium light})
BUDGETS=(${BUDGETS:-small medium large})

pids=()
launch_count=0
CPU_SETS_ARR=()
if [[ -n "${CPU_SETS_STR}" ]]; then
  read -r -a CPU_SETS_ARR <<< "${CPU_SETS_STR}"
fi

launch() {
  local cpu_set=""
  if (( ${#CPU_SETS_ARR[@]} > 0 )); then
    cpu_set="${CPU_SETS_ARR[$((launch_count % ${#CPU_SETS_ARR[@]}))]}"
  fi
  launch_count=$((launch_count + 1))

  if [[ "${DRY_RUN}" == "1" ]]; then
    CPU_SET="${cpu_set}" "$@"
    return
  fi

  CPU_SET="${cpu_set}" "$@" &
  pids+=("$!")
  if (( ${#pids[@]} >= PARALLEL )); then
    wait "${pids[0]}"
    pids=("${pids[@]:1}")
  fi
}

for ds in "${DATASETS[@]}"; do
  if [[ "${MODE}" == "relace" || "${MODE}" == "both" ]]; then
    launch run_relace "${ds}"
  fi
  if [[ "${MODE}" == "ngfix" || "${MODE}" == "both" ]]; then
    for interval in "${INTERVALS[@]}"; do
      for throttle in "${THROTTLES[@]}"; do
        for budget in "${BUDGETS[@]}"; do
          launch run_ngfix "${ds}" "${interval}" "${throttle}" "${budget}"
        done
      done
    done
  fi
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

if [[ "${DRY_RUN}" != "1" ]]; then
  shopt -s nullglob
  summary_files=("${SUMMARY_DIR}"/*.csv)
  if (( ${#summary_files[@]} > 0 )); then
    : > "${SUMMARY}"
    first=1
    for f in "${summary_files[@]}"; do
      if (( first )); then
        cat "$f" >> "${SUMMARY}"
        first=0
      else
        tail -n +2 "$f" >> "${SUMMARY}"
      fi
    done
  fi
fi

echo "All fairness runs finished. Candidate summary: ${SUMMARY}"
