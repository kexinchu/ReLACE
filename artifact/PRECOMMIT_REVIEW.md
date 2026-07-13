# Pre-Commit Review

This review was prepared before deleting external DiskANN/RoarGraph checkouts
or other unsubmitted local files.

## Must Commit

Core ReLACE/NGFix experiment support:

- `.gitignore`
- `relance/ourslib/main.cc`
- `relance/ourslib/graph/hnsw_ours.h`
- `relance/ourslib/utils/fairness_stats.h`
- `relance/ourslib/main_ablation.cc`
- `relance/ourslib/run_runtime_service_ablation.h`
- `relance/test/CMakeLists.txt`
- `relance/test/test_ours_ablation.cc`
- `NGFix/ngfixlib/graph/hnsw_ngfix.h`
- `NGFix/test/CMakeLists.txt`
- `NGFix/test/tools/data_loader.h`
- `NGFix/test/test_ngfix_online_rebuild_v2.cc`

Retained RFC branch support:

- `relance-rfc/ourslib/main.cc`
- `relance-rfc/ourslib/main_multi_t.cc`
- `relance-rfc/test/CMakeLists.txt`
- `relance-rfc/test/test_multi_thread.cc`
- `relance-rfc/scripts/collect_training_data_multi_ef.py`
- `relance-rfc/scripts/compare_runtime_update_results.py`
- `relance-rfc/scripts/generate_feature_metadata.py`
- `relance-rfc/scripts/predict_lightgbm_hardness.py`
- `relance-rfc/scripts/print_bin_data.py`
- `relance-rfc/scripts/quick_check_data.py`
- `relance-rfc/scripts/run_insert_rate_test_t2i.sh`
- `relance-rfc/scripts/run_multi_thread_test.sh`
- `relance-rfc/scripts/run_multi_thread_test_laion.sh`
- `relance-rfc/scripts/run_multi_thread_test_webvid.sh`
- `relance-rfc/scripts/smooth_recall_data.py`
- `relance-rfc/scripts/validate_collected_data.py`
- `relance-rfc/scripts/visualize_hardness_predictor.py`
- `relance-rfc/motivation_test/`

Revision scripts and curated artifacts:

- `scripts/ngfix_fairness/`
- `scripts/selectivity_ablation/`
- `artifact/`

Third-party baseline reconstruction package:

- `baselines/`

The complete file list for `artifact/`, `baselines/`, and `scripts/` is in:

- `artifact/manifests/precommit_required_files.txt`

## Baseline Reconstruction Status

RoarGraph:

- Patch/copy recipe tested against clean source snapshot at
  `7c9ef95dcb9b1022a2e3b8dfee55409ad73c605e`.
- Added targets were built successfully in the local external checkout with
  submodules present:
  `test_static_search`, `test_runtime_roargraph`.
- README now requires `git clone --recursive` or
  `git submodule update --init --recursive`.

DiskANN:

- Patch/copy recipe tested against clean source snapshot at
  `77a36ae1eebe7fe60eca82466cb9d30e9a1b319b`.
- Added targets built successfully after adding `atomic` to the DiskANN target
  link interface:
  `ood_enhance_index`, `runtime_update_diskann`.

Both baseline directories avoid vendoring full third-party repos, generated
indexes, datasets, or raw logs.

## Verification Performed

- `python3 -m py_compile scripts/ngfix_fairness/*.py scripts/selectivity_ablation/*.py baselines/roargraph/files/download_additional_10M.py`
- `DRY_RUN=1 ... scripts/ngfix_fairness/run_fairness_sweep.sh`
- `scripts/ngfix_fairness/run_targeted_ngfix.py --dataset T2I-10M --stage coarse --run-minutes 10 --dry-run`
- `scripts/selectivity_ablation/run_laion_selectivity.py --config predicted --minutes 10 --dry-run`
- `cmake --build relance/build --target test_ours test_ours_ablation`
- `cmake --build NGFix/build --target test_ngfix_online_rebuild_v2`
- `cmake --build relance-rfc/build --target test_ours test_multi_thread`
- DiskANN clean apply/copy/build in `/tmp/relace_baseline_audit_diskann`
- RoarGraph clean apply/copy check in `/tmp/relace_baseline_audit_roar`
- RoarGraph target build in `/path/to/RoarGraph`

## Do Not Commit

- `data/`
- `Models/model_path/`
- `Results/`
- `__old/`
- `main.pdf`
- `**/build/`
- `**/__pycache__/`
- raw logs, PID files, `nohup*`
- full external `/path/to/RoarGraph`
- full external `/path/to/DiskANN`
- archived legacy variants `relance-rl/` and `relance-1227/`

`artifact/manifests/precommit_forbidden_generated_files.txt` should remain
empty before staging.
