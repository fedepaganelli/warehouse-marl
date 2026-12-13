# Centralized heuristic feasibility baseline

## Controller

The deterministic controller reads the complete environment TensorDict and returns one of the existing six actions for each robot. It does not use a neural network, learned communication, or direct state mutation. The Python WarehouseEnv remains the only simulator.

Standard resources are assigned to one free robot. Heavy resources are assigned an owner and a distinct supporter. For a new heavy task, the owner waits on the resource cell until the supporter reaches an adjacent cell; both then interact on the same step. Existing valid reservations retain their owner and supporter where possible. Carriers always prioritize delivery to the station.

Routes use BFS over the obstacle map supplied by the environment. Movement planning reserves destination cells in priority order, treats cells occupied at the beginning of a step as unavailable, and therefore prevents same-cell conflicts and head-on swaps. Idle robots clear active task cells such as the delivery station when needed.

## Evaluation setup

- Seeds: 123, 124, 125, 126, 127
- Episodes per seed: 50 (250 total)
- Warehouse: 15×15, four robots, 200-step horizon
- Environment settings match the reference: reservation timeout 25, 60-dimensional local observation, goal features disabled, shaping scale 0.1 and gamma 0.99.
- Returns are omitted; metrics count task outcomes and action events directly rather than comparing reward trajectories.
- Metrics are reported as the mean of per-seed aggregates ± sample standard deviation across seeds.

## Results

| Metric | Mean ± SD across seeds |
| --- | ---: |
| Mission completion rate (%) | 100.000 ± 0.000 |
| Standard deliveries / episode | 2.000 ± 0.000 |
| Heavy deliveries / episode | 2.000 ± 0.000 |
| Total deliveries / episode | 4.000 ± 0.000 |
| Episode length (steps) | 48.884 ± 0.251 |
| Blocked moves / episode | 0.000 ± 0.000 |
| Ineffective INTERACT / episode | 0.000 ± 0.000 |
| Episodes ending incomplete / seed | 0.000 ± 0.000 |
| Terminated incomplete episodes / seed | 0.000 ± 0.000 |
| Reservation timeouts / episode | 0.000 ± 0.000 |
| Longest blocked-action streak / episode | 0.000 ± 0.000 |
| Longest ineffective INTERACT streak / episode | 0.000 ± 0.000 |
| Episodes with a stuck streak ≥10 / seed | 0.000 ± 0.000 |

### Resource delivery coverage

| Resource | Type | Episodes delivered | Episodes undelivered |
| --- | --- | ---: | ---: |
| R0 | standard | 250/250 | 0/250 |
| R1 | standard | 250/250 | 0/250 |
| R2 | heavy | 250/250 | 0/250 |
| R3 | heavy | 250/250 | 0/250 |

## Limitations and conclusion

This is a centralized feasibility baseline with global state access, unlike the decentralized MAPPO Actor. Its deterministic greedy assignment and priority-based reservations do not solve general multi-agent pathfinding optimally. A reservation can also expire if its participants cannot coordinate before the timeout.

The centralized heuristic completed the full mission in every evaluated episode under this setup. This is empirical evidence that the mission is feasible within the configured horizon.

The CSV contains one aggregate row per seed, including per-resource delivery coverage and stuck-action diagnostics.
