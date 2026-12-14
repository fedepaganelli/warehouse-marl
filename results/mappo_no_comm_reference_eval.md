# No-communication shaped reference evaluation

- Checkpoint: `checkpoints/reference/mappo_no_comm_shaped_update_0400.pt` (update 400)
- SHA-256: `e860dcfeb5e46a6d799d320cfbbd44cea2be8742b1294bb173406a3df1eb7ba0`
- Observation: original 60-dimensional local observation
- Reward shaping: scale 0.1, gamma 0.99
- MAPPO: shared Actor, centralized Critic; communication disabled
- Evaluation: 50 episodes per seed; seeds 123, 124, 125, 126, 127
- Episodes truncate at 200 steps; returns include the shaping reward.
- Table entries are mean across the five seed-level metrics ± sample SD across seeds.

## Deterministic policy

| Metric | Mean ± SD across seeds |
|---|---:|
| Episode return | 13.520 ± 0.734 |
| Mission completion | 0.0% ± 0.0 pp |
| Standard deliveries / episode | 0.684 ± 0.050 |
| Heavy deliveries / episode | 0.768 ± 0.054 |
| Blocked moves / episode | 201.844 ± 13.874 |
| Ineffective INTERACT / episode | 315.004 ± 4.741 |
| NOOP / episode | 0.332 ± 0.455 |
| Total unproductive / episode | 517.180 ± 11.603 |
| Episode length | 200.0 ± 0.0 steps |

## Stochastic policy

| Metric | Mean ± SD across seeds |
|---|---:|
| Episode return | 17.031 ± 0.310 |
| Mission completion | 0.0% ± 0.0 pp |
| Standard deliveries / episode | 0.880 ± 0.060 |
| Heavy deliveries / episode | 0.988 ± 0.011 |
| Blocked moves / episode | 92.764 ± 3.002 |
| Ineffective INTERACT / episode | 146.528 ± 4.103 |
| NOOP / episode | 40.856 ± 1.147 |
| Total unproductive / episode | 280.148 ± 2.370 |
| Episode length | 200.0 ± 0.0 steps |

## Per-seed data

Per-seed aggregate metrics for both policy modes are preserved in `mappo_no_comm_reference_eval.csv`. Raw evaluator and trajectory logs were removed during repository cleanup.

The original unshaped checkpoint remains in `checkpoints/mappo_no_comm/mappo_update_0200.pt`.
