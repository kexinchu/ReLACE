# ReLACE Controller Reproducibility Note

In the main dynamic experiments, ReLACE does not use a PID controller or an
online RL controller. The `AdaptiveParamsThread` is present only as a fixed
configuration thread and performs no parameter adjustment during the run.
Therefore, PID gains are not applicable: `Kp = Ki = Kd = N/A`.

The maintenance parameters are fixed across datasets:

| Parameter | Meaning | Value |
| --- | --- | --- |
| `param_k` | repair interval | 4 s |
| `param_t` | hardness heap size | 100 queries |
| `repair_topk` | max repaired queries per interval | 100 |
| `ef_repair` | efSearch used for repair | 2000 |
| `repair_num_threads` | parallel repair workers | 4 |
| `batch_predict_size` | predictor batch size | 64 |
| `hardness_queue_max` | scoring queue cap | 10000 |
| `param_m` | pending-delete epoch | 4000 ms |
| `param_n` | pages sampled per cleanup epoch | 4 |
| warm-up | no workload warm-up period | 60 s |
| search threads | foreground search/update worker threads | 8 |

The separate `relance-rl` prototype contains the following controller constants,
but these are not used by the main ReLACE experiments: `L_max = 100 ms`,
`epsilon_L = 10 ms`, `H_max = 1.0`, `epsilon_H = 0.05`, `rho = 1.1`,
`lambda_R = 0.01`, `T0 = 30 epochs`, `update_interval_U = 5 epochs`,
and `beta_ucb = 0.5`.

