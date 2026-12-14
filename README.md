# Warehouse MARL

Warehouse MARL is a cooperative multi-agent reinforcement-learning application. Four robots learn to collect and deliver two standard and two heavy resources in a 15×15 warehouse. Heavy pickup requires an owner at the resource and a distinct adjacent supporter; both must interact together. The project focuses on learning cooperative behavior with MAPPO and Potential-Based Reward Shaping (PBRS), without explicit inter-agent communication.

## Environment and learning architecture

Python's `WarehouseEnv` is the authoritative simulator for movement, collisions, reservations, resource handling, rewards and the 200-step task horizon. Each robot receives its own 60-dimensional local observation. MAPPO uses one shared Actor for decentralized decisions and a centralized Critic during training (CTDE). All robots receive the same team reward.

The original task reward is −0.01 per step, +1 for a standard pickup, +2 for a cooperative heavy pickup, +5/+8 for standard/heavy delivery, and +10 when all resources have been delivered. PBRS adds

```text
F(s, s') = beta * (gamma * Phi(s') - Phi(s))
r' = r + F
```

The environment supports two potentials:

- `current`: the existing global mean-distance potential, retained as a comparison baseline.
- `task_aware`: a resource-state cost for available, reserved, carried and delivered resources, including owner/supporter positions for heavy resources.

The two shaped configurations use `beta=0.1`, `gamma=0.99` and identical MAPPO settings. The 200-step horizon is treated as terminal: terminal potential and GAE bootstrap are zero at either mission completion or the task horizon. Consequently, new runs are not directly comparable in episode return or timeout bootstrapping with historical checkpoints trained under the previous timeout semantics. Historical files and results remain unchanged.

## Install and test

Use Python 3.11 or newer from the repository root:

```bash
python -m pip install -e .
python -m pip install pytest
python -m pytest -v
```

## Train

The default configuration is the unshaped reward baseline:

```bash
python scripts/train.py --config configs/mappo.yaml
```

Train with the existing potential or the task-aware potential in separate checkpoint directories:

```bash
python scripts/train.py --config configs/mappo_shaped_current.yaml
python scripts/train.py --config configs/mappo_shaped_task_aware.yaml
```

Both shaped configurations use fresh weights by default. For reproducible comparisons, set distinct training seeds per run and keep the budget and evaluation protocol matched. Never select a final model solely from a small screening sample.

## Evaluate a MAPPO checkpoint

For example, evaluate the preserved update-400 shaped reference:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/reference/mappo_no_comm_shaped_update_0400.pt \
  --episodes 50 --seed 123
```

Add `--stochastic` to sample from the Actor. The evaluator reads the potential mode and reward settings saved in new checkpoints. The preserved reference predates selectable potential modes and therefore defaults to `current`.

## Historical references

The preserved update-400 MAPPO checkpoint was evaluated on seeds 123–127, with 50 episodes per seed in deterministic and stochastic modes. Mission completion was 0% in both modes, but the agents delivered some standard and heavy resources. This is partial task progress, not full mission completion. The historical report is [`results/mappo_no_comm_reference_eval.md`](results/mappo_no_comm_reference_eval.md); its checkpoint and results were not changed by this refactor.

The centralized heuristic completed 250/250 missions in its evaluation. It has privileged global-state access and is a feasibility reference, not a decentralized learned policy. See [`results/heuristic_baseline_eval.md`](results/heuristic_baseline_eval.md).

## Godot 4 visualization

Godot is a visualization client; Python continues to own simulation and policy decisions. Start the WebSocket server first:

```bash
python scripts/serve_visualization.py \
  --checkpoint checkpoints/reference/mappo_no_comm_shaped_update_0400.pt \
  --seed 123
```

Then open `godot/` in Godot 4 and run `scenes/main.tscn`, or launch it with:

```bash
godot --path godot
```

The Godot client sends only step/reset controls and renders the state returned by Python. See [`godot/README.md`](godot/README.md) for controls and details.
