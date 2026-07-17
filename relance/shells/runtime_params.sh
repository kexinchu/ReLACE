#!/bin/bash
# Grid search over (k, t, m, n) using test_ours (relance/main.cc).
# Runs 17 configurations, 4 at a time, waits for each batch before starting the next.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

BINARY="${REPO_ROOT}/relance/build/test/test_ours"
RESULT_DIR="${REPO_ROOT}/Results/Text2Image-10M"
LOG_DIR="${RESULT_DIR}/params_logs"
mkdir -p "${RESULT_DIR}" "${LOG_DIR}"

BASE_INDEX="${REPO_ROOT}/data/Text2Image10M/partial_rebuild.index"
TRAIN_QUERY="${REPO_ROOT}/data/comparison_10M/query.test.8M.fbin"
TRAIN_GT="${REPO_ROOT}/data/comparison_10M/test.gt.8M.bin"
ADDITIONAL="${REPO_ROOT}/data/Text2Image10M/base.additional.10M.fbin"
METRIC="ip_float"
K=100
DURATION=300

# (k t m n)
CONFIGS=(
    # "2 100 4000 4"
    # "4 100 4000 4"
    # "8 100 4000 4"
    # "16 100 4000 4"
    # "32 100 4000 4"
    "64 100 4000 4"
    "128 100 4000 4"
    "4 10 4000 4"
    "4 25 4000 4"
    # "4 50 4000 4"
    # "4 200 4000 4"
    # "4 400 4000 4"
    # "4 600 4000 4"
    # "4 100 2000 4"
    # "4 100 8000 4"
    # "4 100 16000 4"
    # "4 100 32000 4"
    "4 100 64000 4"
    "4 100 128000 4"
    # "4 100 4000 2"
    # "4 100 4000 8"
    # "4 100 4000 16"
    # "4 100 4000 32"
    "4 100 4000 64"
    "4 100 4000 128"
)

BATCH_SIZE=4
total=${#CONFIGS[@]}
i=0
batch_num=0

while [ $i -lt $total ]; do
    batch_num=$((batch_num + 1))
    pids=()
    echo "=== Batch ${batch_num} ==="

    for (( b=0; b<BATCH_SIZE && i<total; b++, i++ )); do
        read -r pk pt pm pn <<< "${CONFIGS[$i]}"
        tag="k${pk}_t${pt}_m${pm}_n${pn}"
        result_file="runtime_params_${tag}.csv"
        log_file="${LOG_DIR}/nohup_${tag}.out"

        echo "  [START] ${tag}  ->  ${result_file}"
        nohup "${BINARY}" \
            --base_index_path        "${BASE_INDEX}" \
            --train_query_path       "${TRAIN_QUERY}" \
            --train_gt_path          "${TRAIN_GT}" \
            --additional_vector_path "${ADDITIONAL}" \
            --metric                 "${METRIC}" \
            --K                      "${K}" \
            --duration_minutes       "${DURATION}" \
            --result_dir             "${RESULT_DIR}" \
            --result_file            "${result_file}" \
            --param_k "${pk}" --param_t "${pt}" --param_m "${pm}" --param_n "${pn}" \
            > "${log_file}" 2>&1 &
        pids+=($!)
        echo "  PID $! <- k=${pk} t=${pt} m=${pm} n=${pn}"
    done

    echo "  Waiting for PIDs: ${pids[*]} ..."
    for pid in "${pids[@]}"; do
        wait "$pid" && echo "  PID ${pid} finished OK" \
                    || echo "  PID ${pid} exited with error"
    done
    echo "  Batch ${batch_num} done."
    echo ""
done

echo "All ${total} configurations completed."
