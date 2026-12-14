# Warehouse MARL

Warehouse MARL is a cooperative multi-agent learning application. Four homogeneous robots learn with MAPPO to collect and deliver two standard and two heavy resources in a 15×15 warehouse. Python's `WarehouseEnv` is authoritative for movement, collisions, resource interactions, shared reward and the 200-step terminal horizon. Godot 4 visualizes states received over the Python WebSocket bridge; it does not simulate the warehouse.

## MAPPO and observations

A shared Actor chooses actions from each robot's local observation. A centralized Critic uses the 276-dimensional global state during training (CTDE). There is no inter-agent messaging. The six actions remain NOOP, UP, DOWN, LEFT, RIGHT and INTERACT.

Each Actor observation is 304 dimensions:

- 2 normalized absolute coordinates;
- six channel-major 7×7 local maps (294 values): obstacle/boundary, available standard, available heavy, reserved resources, delivery station, and other robots;
- 3 carrying-status one-hot values;
- normalized remaining time;
- 4 one-hot features for the robot's own role: free, owner, supporter or carrier.

The local grid is centered on the robot at `(3,3)`, with row/column flattening within each channel. Out-of-grid cells are encoded as obstacles. Role features report only the observing robot's own operational state; they do not reveal target assignments or other robots' intentions.

Directional actions are masked at boundaries and static shelves. NOOP remains available. INTERACT is masked only when no valid local interaction is possible. During simultaneous movement, destination conflicts use rotating priority; chains can enter cells vacated in the same step, head-on swaps are rejected, and a four-robot cycle is permitted when destinations are unique.

## Resource mechanics and rewards

A standard resource is picked up by one robot standing on its cell. Heavy pickup requires an owner and supporter on two different valid orthogonal cells adjacent to the resource, both interacting in the same timestep. An owner may reserve from an adjacent cell. Leaving the valid staging ring releases the reservation; a supporter who leaves can be replaced. The owner carries the heavy resource after pickup, while the supporter returns to the free role.

The original shared task reward is −0.01 per step, +1/+2 for standard/heavy pickup, +5/+8 for standard/heavy delivery, and +10 for completing the mission. PBRS remains `beta * (gamma * Phi(next) - Phi(current))`; the prepared experiment selects the existing `current` potential with `beta=0.1` and `gamma=0.99`. Training logs and evaluation outputs separately report base-step, event, completion and PBRS reward components without changing their sum.

## Install, tests and training

Install the project and run the test suite from the repository root:

```bash
python -m pip install -e .
python -m pip install pytest
python -m pytest -v
```

The ready-to-run fresh experiment is `configs/mappo_current_coordinated_7x7.yaml` (seed 42, 400 updates). It writes to a new checkpoint directory and has a dedicated log:

```bash
set -o pipefail
mkdir -p logs
.venv/bin/python scripts/train.py \
  --config configs/mappo_current_coordinated_7x7.yaml \
  --seed 42 --total-updates 400 \
  --checkpoint-dir checkpoints/mappo_current_coordinated_seed_42 \
  --save-interval 50 --log-interval 10 \
  2>&1 | tee logs/mappo_current_coordinated_seed_42.log
```

The command starts from fresh initialization; do not pass `--resume-from` or `--warm-start-from`.

Evaluate the update-400 checkpoint on five reproducible evaluation seeds, in both modes:

```bash
for seed in 123 124 125 126 127; do
  .venv/bin/python scripts/evaluate.py \
    --checkpoint checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt \
    --episodes 50 --seed "$seed"
done
for seed in 123 124 125 126 127; do
  .venv/bin/python scripts/evaluate.py \
    --checkpoint checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt \
    --episodes 50 --seed "$seed" --stochastic
done
```

These evaluations report completion, deliveries by type, movement conflicts, ineffective interactions, collaboration events and reward components. Partial deliveries must not be described as full mission completion.

## Godot visualization

Start the Python server with the trained checkpoint:

```bash
.venv/bin/python scripts/serve_visualization.py \
  --checkpoint checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt \
  --seed 123
```

Then open `godot/` in Godot 4 and run `scenes/main.tscn` (or use `godot --path godot`). Godot controls playback by sending step/reset commands and renders Python-provided robot roles, positions, resources, events and rewards. See [`godot/README.md`](godot/README.md).

## Historical references

Earlier MAPPO evaluations and the centralized heuristic feasibility results remain in `results/`. Those measurements predate the coordinated movement resolver, adjacent-cell heavy pickup and role features, so they are historical context rather than directly comparable results for the new environment. The heuristic uses global state and is a centralized feasibility baseline, not a decentralized learned policy. Old MAPPO checkpoint artifacts are deliberately excluded from the coordinated run because they were trained with different observation and environment mechanics.
