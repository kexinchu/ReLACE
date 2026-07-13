# ReLACE Design Status

This note separates the current paper design from legacy branches and
experiment-only instrumentation. It is meant to guide GitHub cleanup and avoid
shipping obsolete designs as if they were part of the SIGMOD revision.

## Current Paper Design

The paper's main ReLACE design is the runtime maintenance loop implemented in
`relance/`:

- foreground search records lightweight per-query traces;
- a repair-worthiness estimator ranks traces for selective maintenance;
- selected candidates enter a bounded repair queue/heap;
- local grouped repair restores connectivity around selected hard queries;
- background cleanup/pending-delete logic bounds stale repair-edge fanout;
- maintenance is measured with full-run end-to-end recall/latency and reported
  with explicit background budget.

The active estimator in the open-source path is the LightGBM-style score-guided
predictor in `relance/ourslib/utils/lightgbm_predictor.*`, loaded through
`--hardness_model_path`. The `oracle`, `random`, `less_selective`, and
`more_selective` modes in `relance/ourslib/main.cc` are ablation modes, not
separate main methods.

The current executable path uses fixed maintenance parameters by default:

- `repair_topk = 100`
- `repair_interval_sec = 4`
- `hardness_heap_size = repair_topk`
- `batch_predict_size = 64`
- `repair_num_threads = 4`
- `epoch_duration_ms = 4000`
- `pending_delete_page_num_init = 4`
- `score_threshold = 0.1` for predicted selection

`AdaptiveParamsThread` in `relance/ourslib/main.cc` is currently a no-op that
prints `params FIXED, no adjustment`; the old heuristic adjustment body is kept
below it as `AdaptiveParamsThread_disabled`.

## Paper Text That Needs Attention

`main.pdf` still describes a dual-loop adaptive scheduler in Section 3.4:
EWMA-smoothed hardness/latency signals, target bands, budget arbitration,
deadband, rate limiting, and a latency guardrail. That description is not the
same as the active `relance/` code path above.

Before submission/open source, choose one of these two directions:

1. Revise the paper to describe the shipped fixed-parameter scheduler and keep
   the controller details as future/legacy material.
2. Re-enable or reimplement the non-RL feedback scheduler in `relance/` and
   rerun the key end-to-end experiments.

Do not use `relance-rl/` to justify the Section 3.4 text; it is a separate RL
prototype, not the current paper method.

## Experiment Support Code

These are part of the revision artifact, but they should be documented as
experiment harnesses rather than core ReLACE mechanisms:

- `relance-rfc/`: retained experimental branch for RFC/model-collection and
  runtime evaluation support. It is not the default ReLACE executable path, so
  document its role clearly if staged.
- `scripts/ngfix_fairness/`: matched-recall and matched-budget NGFix sweep.
- `scripts/selectivity_ablation/`: LAION selective-maintenance ablation.
- `artifact/results/ngfix_fairness/`: curated final NGFix fairness summaries.
- `artifact/results/selectivity_ablation/`: curated final selectivity table.
- `artifact/results/controller_repro/`: appendix-facing fixed-parameter table.
- `baselines/`: wrapper scripts, patches, and notes for third-party baselines.

## Legacy / Do Not Submit As Main Design

- `relance-rl/`: adaptive RL / constrained contextual-bandit branch. It defines
  `AdaptiveRLModule`, `RLConfig`, Conservative-UCB action selection, and
  runtime-adjusted `(k,t,m,n)` parameters. This is obsolete for the current
  paper and has been moved to `__old/20260713_033131/legacy_relace_variants/`.
- `relance-1227/`: old snapshot. It has been moved to
  `__old/20260713_033131/legacy_relace_variants/`.
- `AdaptiveParamsThread_disabled` inside `relance/ourslib/main.cc`: archived
  heuristic scheduler body. It should either be removed before release or moved
  to a documented legacy note.
- build trees, raw logs, old raw `Results/`, and local `nohup` outputs: already
  moved under `__old/` or ignored.

## Baseline Policy

Do not vendor full external repositories for RoarGraph or DiskANN. Keep only:

- reproduction scripts;
- README files explaining expected external checkout locations;
- patches for local modifications;
- small added source files needed to reproduce the paper harness.
