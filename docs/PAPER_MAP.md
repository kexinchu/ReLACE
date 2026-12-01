# Paper-to-artifact map

This inventory covers every figure and table in the current main paper and appendix. The labels are stable identifiers; figure numbers refer to the two PDFs under `paper/`. Manuscript excerpts preserve displayed values only: they are not independent experimental evidence.

Statuses: `descriptive` = design/settings; `processed_data` = plotting inputs available; `per_query_measurements` = per-query analysis available; `candidate_evidence` = related records exist but protocol/cell correspondence needs checking; `missing_run_provenance` = no matching run records located. None of these labels alone means a full experiment has been rerun.

| Item | Label | Status | Evidence |
| --- | --- | --- | --- |
| main figure 1 | [fig:intro-maintenance](../artifact/paper/items/fig_intro-maintenance.tex) | processed_data | [Results/Fig6-Dynamic/Runtime-T2I-10M/runtime_updates_only.csv](../Results/Fig6-Dynamic/Runtime-T2I-10M/runtime_updates_only.csv); [Results/Fig6-Dynamic/Runtime-LAION-10M/runtime_updates_only.csv](../Results/Fig6-Dynamic/Runtime-LAION-10M/runtime_updates_only.csv); [scripts/paper/plot_fig1_intro.py](../scripts/paper/plot_fig1_intro.py) |
| main table 1 | [tab:comparison](../artifact/paper/items/tab_comparison.tex) | descriptive | Manuscript excerpt only |
| main figure 2 | [fig:easy-or-hard-queries](../artifact/paper/items/fig_easy-or-hard-queries.tex) | processed_data | [experiments/t2i10m_query_sets/figures/gain_by_difficulty.csv](../experiments/t2i10m_query_sets/figures/gain_by_difficulty.csv); [experiments/t2i10m_query_sets/results](../experiments/t2i10m_query_sets/results); [experiments/t2i10m_query_sets/plot_gain_by_difficulty.py](../experiments/t2i10m_query_sets/plot_gain_by_difficulty.py) |
| main table 2 | [tab:knn-acquisition](../artifact/paper/items/tab_knn-acquisition.tex) | candidate_evidence | [experiments/t2i10m_query_sets/results/knn_ood_r100](../experiments/t2i10m_query_sets/results/knn_ood_r100); [experiments/t2i10m_query_sets/results/knn_papers](../experiments/t2i10m_query_sets/results/knn_papers); [NGFix/test/bench_knn_ood.cc](../NGFix/test/bench_knn_ood.cc) |
| main table 3 | [tab:rebuild-latency](../artifact/paper/items/tab_rebuild-latency.tex) | candidate_evidence | [experiments/t2i10m_query_sets/results/interfere_hard.csv](../experiments/t2i10m_query_sets/results/interfere_hard.csv); [experiments/t2i10m_query_sets/results/interfere_ood_diskann_hard.csv](../experiments/t2i10m_query_sets/results/interfere_ood_diskann_hard.csv); [NGFix/test/bench_search_repair_interfere.cc](../NGFix/test/bench_search_repair_interfere.cc) |
| main figure 3 | [fig:relace-architecture](../artifact/paper/items/fig_relace-architecture.tex) | descriptive | Manuscript excerpt only |
| main table 4 | [tab:scheduler-rules](../artifact/paper/items/tab_scheduler-rules.tex) | descriptive | Manuscript excerpt only |
| main figure 4 | [fig:grouped-repair](../artifact/paper/items/fig_grouped-repair.tex) | descriptive | Manuscript excerpt only |
| main table 5 | [tab:cross_modal_datasets](../artifact/paper/items/tab_cross_modal_datasets.tex) | descriptive | Manuscript excerpt only |
| main figure 5 | [fig:static-evaluation](../artifact/paper/items/fig_static-evaluation.tex) | processed_data | [Results/Fig7-Static-QPS-Recall](../Results/Fig7-Static-QPS-Recall) |
| main figure 6 | [fig:end2end-evaluation](../artifact/paper/items/fig_end2end-evaluation.tex) | processed_data | [Results/Fig6-Dynamic](../Results/Fig6-Dynamic) |
| main table 6 | [tab:update-baselines](../artifact/paper/items/tab_update-baselines.tex) | missing_run_provenance | Manuscript excerpt only |
| main table 7 | [tab:volume-matched](../artifact/paper/items/tab_volume-matched.tex) | missing_run_provenance | Manuscript excerpt only |
| main table 8 | [tab:cpu-ablation](../artifact/paper/items/tab_cpu-ablation.tex) | missing_run_provenance | Manuscript excerpt only |
| main table 9 | [tab:e2e-grouped](../artifact/paper/items/tab_e2e-grouped.tex) | missing_run_provenance | Manuscript excerpt only |
| main figure 7 | [fig:adaptive-ablation](../artifact/paper/items/fig_adaptive-ablation.tex) | processed_data | [Results/Fig10-Adaptive](../Results/Fig10-Adaptive) |
| main table 10 | [tab:long-run-cleanup](../artifact/paper/items/tab_long-run-cleanup.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix figure A1 | [fig:appendix-end2end-p95](../artifact/paper/items/fig_appendix-end2end-p95.tex) | processed_data | [Results/Fig6-Dynamic](../Results/Fig6-Dynamic) |
| appendix table A1 | [tab:periodic-repair-main](../artifact/paper/items/tab_periodic-repair-main.tex) | candidate_evidence | [artifact/results/ngfix_fairness](../artifact/results/ngfix_fairness); [scripts/ngfix_fairness](../scripts/ngfix_fairness); [scripts/revision_experiments/plot_exp2_pareto_embedded.py](../scripts/revision_experiments/plot_exp2_pareto_embedded.py) |
| appendix figure A2 | [fig:periodic-repair-pareto](../artifact/paper/items/fig_periodic-repair-pareto.tex) | candidate_evidence | [artifact/results/ngfix_fairness](../artifact/results/ngfix_fairness); [scripts/ngfix_fairness](../scripts/ngfix_fairness); [scripts/revision_experiments/plot_exp2_pareto_embedded.py](../scripts/revision_experiments/plot_exp2_pareto_embedded.py) |
| appendix table A2 | [tab:periodic-repair-configs](../artifact/paper/items/tab_periodic-repair-configs.tex) | candidate_evidence | [artifact/results/ngfix_fairness](../artifact/results/ngfix_fairness); [scripts/ngfix_fairness](../scripts/ngfix_fairness); [scripts/revision_experiments/plot_exp2_pareto_embedded.py](../scripts/revision_experiments/plot_exp2_pareto_embedded.py) |
| appendix figure A3 | [fig:appendix-adaptive-ablation](../artifact/paper/items/fig_appendix-adaptive-ablation.tex) | processed_data | [Results/Fig10-Adaptive](../Results/Fig10-Adaptive) |
| appendix table A3 | [tab:appendix-cpu-ablation-settings](../artifact/paper/items/tab_appendix-cpu-ablation-settings.tex) | descriptive | Manuscript excerpt only |
| appendix table A4 | [tab:repair-grouped-vs-node-level](../artifact/paper/items/tab_repair-grouped-vs-node-level.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A5 | [tab:bounded-search-reuse](../artifact/paper/items/tab_bounded-search-reuse.tex) | per_query_measurements | [artifact/measurements/search_reuse](../artifact/measurements/search_reuse); [experiments/search_reuse_ablation/evaluate.py](../experiments/search_reuse_ablation/evaluate.py); [experiments/search_reuse_ablation/run_formal.py](../experiments/search_reuse_ablation/run_formal.py) |
| appendix table A6 | [tab:appendix-search-breakdown](../artifact/paper/items/tab_appendix-search-breakdown.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A7 | [tab:appendix-br-sweep](../artifact/paper/items/tab_appendix-br-sweep.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A8 | [tab:appendix-recall-features](../artifact/paper/items/tab_appendix-recall-features.tex) | descriptive | Manuscript excerpt only |
| appendix table A9 | [tab:appendix-model-correlation](../artifact/paper/items/tab_appendix-model-correlation.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix figure A4 | [fig:appendix-gbdt-overhead](../artifact/paper/items/fig_appendix-gbdt-overhead.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A10 | [tab:calibration-cost](../artifact/paper/items/tab_calibration-cost.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A11 | [tab:score-forms](../artifact/paper/items/tab_score-forms.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A12 | [tab:appendix-selectivity-sweep](../artifact/paper/items/tab_appendix-selectivity-sweep.tex) | candidate_evidence | [artifact/results/selectivity_ablation](../artifact/results/selectivity_ablation); [scripts/selectivity_ablation](../scripts/selectivity_ablation) |
| appendix figure A5 | [fig:recall-model-evaluation](../artifact/paper/items/fig_recall-model-evaluation.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix figure A6 | [fig:repair-worthiness-stability](../artifact/paper/items/fig_repair-worthiness-stability.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A13 | [tab:query-shift](../artifact/paper/items/tab_query-shift.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A14 | [tab:appendix-scheduler-config](../artifact/paper/items/tab_appendix-scheduler-config.tex) | descriptive | Manuscript excerpt only |
| appendix table A15 | [tab:scheduler-sensitivity](../artifact/paper/items/tab_scheduler-sensitivity.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A16 | [tab:rule-matches](../artifact/paper/items/tab_rule-matches.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix table A17 | [tab:deletion-burst](../artifact/paper/items/tab_deletion-burst.tex) | missing_run_provenance | Manuscript excerpt only |
| appendix figure A7 | [fig:scalability-writes](../artifact/paper/items/fig_scalability-writes.tex) | processed_data | [Results/Fig12-Scale-Write](../Results/Fig12-Scale-Write) |
| appendix table A18 | [tab:appendix-runtime-overhead](../artifact/paper/items/tab_appendix-runtime-overhead.tex) | candidate_evidence | [Results/Revision-Experiments/processed/exp1-formal.csv](../Results/Revision-Experiments/processed/exp1-formal.csv); [artifact/measurements/revision/exp1-formal](../artifact/measurements/revision/exp1-formal); [scripts/revision_experiments/run_exp1.py](../scripts/revision_experiments/run_exp1.py) |
| appendix figure A8 | [fig:offered-vs-achieved](../artifact/paper/items/fig_offered-vs-achieved.tex) | processed_data | [Results/Revision-Experiments/processed/offered-load-formal.csv](../Results/Revision-Experiments/processed/offered-load-formal.csv); [Results/Revision-Experiments/processed/exp4-minimal-supplement-formal.csv](../Results/Revision-Experiments/processed/exp4-minimal-supplement-formal.csv); [Results/Revision-Experiments/processed/exp3-formal.csv](../Results/Revision-Experiments/processed/exp3-formal.csv); [scripts/revision_experiments/plot_two_figures_embedded.py](../scripts/revision_experiments/plot_two_figures_embedded.py); [artifact/measurements/revision/offered-load-formal](../artifact/measurements/revision/offered-load-formal) |

## Commands and configuration caveats

### fig:intro-maintenance

Plots existing avg_recall CSV values; original checkpoint-GT provenance is not established by these CSVs.

```bash
python3 scripts/paper/plot_fig1_intro.py --out-dir /tmp/relace-fig1
```

### tab:comparison

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### fig:easy-or-hard-queries

10M base + 2M inserted, 10K repair targets, ef=100. Repair times are embedded constants from historical logs; cohort CSV is processed data. Pipeline requires large external inputs and does not independently establish every plotted constant.

```bash
python3 experiments/t2i10m_query_sets/plot_gain_by_difficulty.py
bash experiments/t2i10m_query_sets/run_pipeline.sh
```

### tab:knn-acquisition

Original per-query measurements are included. Match method/stopping criteria to the table before rerunning; this target-recall stopping experiment differs from bounded beam stopping in Table A5.

### tab:rebuild-latency

Recorded before/during/after measurements located; complete OOD-DiskANN run command and measurement-source revision are not established.

### fig:relace-architecture

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### tab:scheduler-rules

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### fig:grouped-repair

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### tab:cross_modal_datasets

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### fig:static-evaluation

Replots published CSVs with the corresponding notebooks. Historical CSVs do not prove the latest paper workload, seed count, or checkpoint-GT protocol. Runners/configs must be reconciled before claiming experiment reproduction.

```bash
python3 scripts/paper/render_notebooks.py --group Fig7-Static-QPS-Recall
```

### fig:end2end-evaluation

Replots published CSVs with the corresponding notebooks. Historical CSVs do not prove the latest paper workload, seed count, or checkpoint-GT protocol. Runners/configs must be reconciled before claiming experiment reproduction.

```bash
python3 scripts/paper/render_notebooks.py --group Fig6-Dynamic
```

### tab:update-baselines

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:volume-matched

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:cpu-ablation

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:e2e-grouped

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### fig:adaptive-ablation

Replots published CSVs with the corresponding notebooks. Historical CSVs do not prove the latest paper workload, seed count, or checkpoint-GT protocol. Runners/configs must be reconciled before claiming experiment reproduction.

```bash
python3 scripts/paper/render_notebooks.py --group Fig10-Adaptive
```

### tab:long-run-cleanup

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### fig:appendix-end2end-p95

Replots published CSVs with the corresponding notebooks. Historical CSVs do not prove the latest paper workload, seed count, or checkpoint-GT protocol. Runners/configs must be reconciled before claiming experiment reproduction.

```bash
python3 scripts/paper/render_notebooks.py --group Fig6-Dynamic
```

### tab:periodic-repair-main

Historical five-hour sweep data and embedded plotting values exist. Old runner uses 1000/111.111111/13.888889 search/insert/delete rates. Do not substitute the static 30-minute exp2-formal matrix for this five-hour result, or treat legacy rates as the latest 950/45/5 protocol.

```bash
python3 scripts/revision_experiments/plot_exp2_pareto_embedded.py
```

### fig:periodic-repair-pareto

Historical five-hour sweep data and embedded plotting values exist. Old runner uses 1000/111.111111/13.888889 search/insert/delete rates. Do not substitute the static 30-minute exp2-formal matrix for this five-hour result, or treat legacy rates as the latest 950/45/5 protocol.

```bash
python3 scripts/revision_experiments/plot_exp2_pareto_embedded.py
```

### tab:periodic-repair-configs

Historical five-hour sweep data and embedded plotting values exist. Old runner uses 1000/111.111111/13.888889 search/insert/delete rates. Do not substitute the static 30-minute exp2-formal matrix for this five-hour result, or treat legacy rates as the latest 950/45/5 protocol.

```bash
python3 scripts/revision_experiments/plot_exp2_pareto_embedded.py
```

### fig:appendix-adaptive-ablation

Replots published CSVs with the corresponding notebooks. Historical CSVs do not prove the latest paper workload, seed count, or checkpoint-GT protocol. Runners/configs must be reconciled before claiming experiment reproduction.

```bash
python3 scripts/paper/render_notebooks.py --group Fig10-Adaptive
```

### tab:appendix-cpu-ablation-settings

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### tab:repair-grouped-vs-node-level

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:bounded-search-reuse

Three timing repetitions on the same 1000-query cohorts, not three independent seeds. Evaluated per-query recall is supplied; recomputing recall from IDs requires neighbors.csv and matching GT, not included here. Formal runner creates these when original graph/query inputs are restored.

```bash
python3 scripts/paper/check_search_reuse.py
```

### tab:appendix-search-breakdown

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:appendix-br-sweep

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:appendix-recall-features

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### tab:appendix-model-correlation

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### fig:appendix-gbdt-overhead

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:calibration-cost

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:score-forms

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:appendix-selectivity-sweep

Historical LAION selectivity settings/results located; old load differs from the current paper default. No assertion that every current table cell follows from these files.

### fig:recall-model-evaluation

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### fig:repair-worthiness-stability

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:query-shift

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:appendix-scheduler-config

Design, configuration, or dataset description; no empirical result is reconstructed from this excerpt. Dataset identities and runtime parameter correspondence still require the data manifest.

### tab:scheduler-sensitivity

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:rule-matches

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### tab:deletion-burst

Displayed values are preserved in the manuscript excerpt; original run records and exact configuration have not been located.

### fig:scalability-writes

Replots published CSVs with the corresponding notebooks. Historical CSVs do not prove the latest paper workload, seed count, or checkpoint-GT protocol. Runners/configs must be reconciled before claiming experiment reproduction.

```bash
python3 scripts/paper/render_notebooks.py --group Fig12-Scale-Write
```

### tab:appendix-runtime-overhead

Historical instrumented runs are supplied. Runner uses 950 searches + 50 inserts + 0 deletes and its recorded worker count; latest paper describes 24 workers/default workload. Do not equate these without validating configurations and numbers.

```bash
python3 scripts/revision_experiments/analyze_exp1.py --input Results/Revision-Experiments/processed/exp1-formal.csv --out-dir /tmp/relace-exp1
```

### fig:offered-vs-achieved

32-worker offered-load sweep and 16/32/48-worker scaling; 30 minutes, seed 42. The paper-style renderer embeds rounded values; use processed CSV and run records for analysis.

```bash
python3 scripts/revision_experiments/analyze_offered_load_sweep.py --input Results/Revision-Experiments/processed/offered-load-formal.csv --out-dir /tmp/relace-offered
python3 scripts/revision_experiments/plot_two_figures_embedded.py
```

## Outstanding original records

The items marked `missing_run_provenance` require their actual configuration, seed-level results, and measurement records. In particular, the current update-baseline, volume-matched, admission, long-run cleanup, query-shift, deletion-burst, model-correlation/calibration, and scheduler tables cannot be reconstructed from unrelated historical runs. The full machine-readable inventory is in `artifact/paper/inventory.json`.
