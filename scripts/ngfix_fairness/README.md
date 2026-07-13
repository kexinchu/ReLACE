# NGFix Fairness Experiment

This directory contains the runnable harness for the matched-operating-point
ReLACE vs. NGFix fairness experiment.

## Metrics

The runtime binaries now emit a per-run structured CSV row with:

- full-run mean recall at the requested `--K` (use `--K 10` for recall@10)
- full-run end-to-end query latency percentiles from all query samples
- goodput as completed queries / measured wall-clock time
- maintenance budget as the fallback `sum(worker_busy_wall_time) / wall_time`

The maintenance budget fallback is used consistently for ReLACE and NGFix.
It includes repair, cleanup, rebuild, and patching work that is scoped in the
runtime, but excludes pure foreground search and pure update-ingest timing.

## Sweep Space

NGFix sweep dimensions:

- rebuild interval: `5, 10, 20, 40` minutes
- throttle/background intensity: `unthrottled, heavy, medium, light`
- repair batch/budget: `small, medium, large`

The runner maps throttle to rebuild worker threads and repair budget to the
number of repair queries plus `repair_efC`.

## Smoke Test

```bash
RUN_MINUTES=10 \
DATASETS="T2I-10M" \
INTERVALS="5" \
THROTTLES="light" \
BUDGETS="small" \
MODE=both \
PARALLEL=1 \
scripts/ngfix_fairness/run_fairness_sweep.sh
```

To inspect the exact commands without launching jobs:

```bash
DRY_RUN=1 RUN_MINUTES=300 MODE=both \
scripts/ngfix_fairness/run_fairness_sweep.sh
```

## Full Run

```bash
RUN_MINUTES=300 MODE=both PARALLEL=1 \
scripts/ngfix_fairness/run_fairness_sweep.sh
```

The full sweep is intentionally expensive. Run with higher `PARALLEL` only when
NUMA placement and memory bandwidth have been planned.

## Targeted Plan

For the revision fairness table, prefer the two-stage targeted protocol in
`TARGETED_PLAN.md` over the full 48-config grid:

```bash
scripts/ngfix_fairness/run_targeted_ngfix.py \
  --dataset T2I-10M \
  --stage coarse \
  --run-minutes 60
```

## Aggregation

```bash
scripts/ngfix_fairness/aggregate_fairness.py \
  --input Results/NGFix-Fairness/candidate_runs.csv \
  --out-dir Results/NGFix-Fairness
```

Outputs:

- `matched_recall_summary.csv`
- `matched_budget_summary.csv`
- `selected_operating_points.csv`
- `appendix_ngfix_configs.csv`
- `tab_ngfix_fairness.tex`
- `appendix_ngfix_configs.tex`
- `evaluation_draft.txt`

## Overnight Monitor

```bash
setsid -f bash -c 'exec scripts/ngfix_fairness/monitor_targeted.py \
  --interval-min 30 --max-active 8 \
  > Results/NGFix-Fairness/targeted_monitor.stdout 2>&1'
```

The monitor checks every 30 minutes. It waits for T2I ReLACE plus coarse pilots,
then starts LAION/WebVid ReLACE baselines and coarse pilots. After all three
datasets have baselines and pilots, it writes `targeted_shortlist.md` and starts
the selected full NGFix runs or fallback pilots.
