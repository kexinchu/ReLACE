#!/bin/bash
# Grid search over (k, t, m, n) using test_ours (relance/main.cc).
# Runs 17 configurations, 4 at a time, waits for each batch before starting the next.

BINARY="/path/to/OOD-ANNS/relance/build/test/test_ours"
RESULT_DIR="/path/to/OOD-ANNS/Results/Text2Image-10M"
LOG_DIR="${RESULT_DIR}/params_logs"
mkdir -p "${RESULT_DIR}" "${LOG_DIR}"

BASE_INDEX="/path/to/OOD-ANNS/data/Text2Image10M/partial_rebuild.index"
TRAIN_QUERY="/path/to/OOD-ANNS/data/comparison_10M/query.test.8M.fbin"
TRAIN_GT="/path/to/OOD-ANNS/data/comparison_10M/test.gt.8M.bin"
ADDITIONAL="/path/to/OOD-ANNS/data/Text2Image10M/base.additional.10M.fbin"
METRIC="ip_float"
K=100
DURATION=300

# (k t m n)
CONFIGS=(
    "1 400 2000 8"
    "2 400 2000 8"
    "4 400 2000 8"
    "8 400 2000 8"
    "16 100 2000 8"
    "1 100 2000 8"
    "1 200 2000 8"
    "1 600 2000 8"
    "1 800 2000 8"
    "1 400 1000 8"
    "1 400 4000 8"
    "1 400 8000 8"
    "1 400 16000 8"
    "1 400 2000 1"
    "1 400 2000 2"
    "1 400 2000 4"
    "1 100 2000 16"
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
