# Warehouse MARL

Warehouse MARL is a cooperative multi-agent reinforcement-learning project. Four robots navigate a 15 × 15 warehouse, collect standard and heavy resources, cooperate on heavy-resource pickups, and deliver resources to a central station. The project aims to demonstrate cooperative behaviour and, in the next development phase, study how inter-agent communication can help the robots coordinate.

## Environment and algorithm

The Python `WarehouseEnv` is authoritative for movement, collisions, reservations, cooperation, rewards, and episode progression. The current policy uses MAPPO with a shared Actor and a centralized Critic (centralized training with decentralized execution, CTDE). At execution time, each robot's Actor receives only its own 60-dimensional local observation. The current reference has no explicit communication. It uses shared team rewards and potential-based navigation reward shaping (scale 0.1, gamma 0.99); goal features are disabled.

The Godot 4 project is a visualization client. It connects to the Python WebSocket server and renders the state supplied by the environment; it does not simulate the warehouse or choose robot actions.

## No-communication reference

The frozen reference checkpoint is [`checkpoints/reference/mappo_no_comm_shaped_update_0400.pt`](checkpoints/reference/mappo_no_comm_shaped_update_0400.pt), at update 400. Its SHA-256 is `e860dcfeb5e46a6d799d320cfbbd44cea2be8742b1294bb173406a3df1eb7ba0`.

It was evaluated over five seeds (123–127), with 50 episodes per seed in deterministic and stochastic modes. Results below are means across the five seed-level metrics; full results are in [`results/mappo_no_comm_reference_eval.md`](results/mappo_no_comm_reference_eval.md) and [`results/mappo_no_comm_reference_eval.csv`](results/mappo_no_comm_reference_eval.csv).

| Metric per episode | Deterministic | Stochastic |
| --- | ---: | ---: |
| Mission completion | 0% | 0% |
| Standard deliveries | 0.684 | 0.880 |
| Heavy deliveries | 0.768 | 0.988 |
| Episode return | 13.520 | 17.031 |

The robots show **partial cooperation and task progress**, including heavy-resource deliveries, but they do **not** complete the full mission: no evaluated episode delivered every resource within the 200-step limit. Partial deliveries must not be interpreted as full mission completion.

## Setup and tests

Use Python 3.11 or newer. From the repository root:

```bash
python -m pip install -e .
python -m pip install pytest
python -m pytest -v
```

## Evaluate the reference

Run either deterministic or stochastic evaluation:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/reference/mappo_no_comm_shaped_update_0400.pt \
  --episodes 50 --seed 123
```

Add `--stochastic` to sample actions from the policy. To reproduce the documented multi-seed evaluation, run each mode for seeds 123, 124, 125, 126, and 127.

## Godot visualization

Start the Python server first:

```bash
python scripts/serve_visualization.py \
  --checkpoint checkpoints/reference/mappo_no_comm_shaped_update_0400.pt \
  --seed 123
```

Then open `godot/` in Godot 4 and run `scenes/main.tscn`. Alternatively, launch it from the repository root with:

```bash
godot --path godot
```

The client connects to `ws://127.0.0.1:8765`. See [`godot/README.md`](godot/README.md) for visualization controls and details.

## Next phase

The next development phase will add inter-agent communication and compare the resulting system against this frozen no-communication reference. Communication is not implemented in the current system.
