from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

# Ensure `src/` is importable when running `python scripts/evaluate.py` directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.losses import extract_team_reward
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.checkpoint import load_checkpoint


MOVE_DELTAS: dict[int, tuple[int, int]] = {
    WarehouseEnv.UP: (0, -1),
    WarehouseEnv.DOWN: (0, 1),
    WarehouseEnv.LEFT: (-1, 0),
    WarehouseEnv.RIGHT: (1, 0),
}


def set_eval_seeds(seed: int, env: WarehouseEnv) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env.set_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained baseline MAPPO checkpoint on WarehouseEnv."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the saved .pt checkpoint file.",
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cpu")

    parser.add_argument("--grid-size", type=int, default=15)
    parser.add_argument("--num-agents", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--reservation-timeout", type=int, default=25)
    parser.add_argument("--hidden-dim", type=int, default=128)

    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions stochastically instead of using argmax.",
    )
    return parser.parse_args()


def _get_next_subtd(step_out: TensorDict) -> TensorDict:
    next_td = step_out.get("next", default=None)
    return next_td if isinstance(next_td, TensorDict) else step_out


def _extract_env_snapshot(td: TensorDict) -> dict[str, torch.Tensor | None]:
    keys = (
        "resource_status",
        "resource_carrier",
        "resource_owner",
        "resource_supporter",
        "collab_status",
        "carrying",
    )
    snapshot: dict[str, torch.Tensor | None] = {}
    for key in keys:
        val = td.get(key, default=None)
        snapshot[key] = val.clone() if isinstance(val, torch.Tensor) else None
    return snapshot


def _state_changed_for_resources(
    before: dict[str, torch.Tensor | None],
    after: dict[str, torch.Tensor | None],
) -> bool:
    for key, prev_tensor in before.items():
        curr_tensor = after.get(key)
        if prev_tensor is None or curr_tensor is None:
            continue
        if not torch.equal(prev_tensor, curr_tensor):
            return True
    return False


def _build_next_eval_td(
    env: WarehouseEnv,
    next_td: TensorDict,
    fallback_td: TensorDict,
) -> TensorDict:
    obs_next = next_td.get("observation", default=None)
    if obs_next is None:
        obs_next = fallback_td.get("observation")

    payload: dict[str, torch.Tensor] = {
        "observation": obs_next.detach().clone(),
    }

    extra_keys = (
        "global_state",
        "obstacle_map",
        "resource_positions",
        "resource_types",
        "resource_status",
        "resource_carrier",
        "resource_owner",
        "resource_supporter",
        "collab_status",
        "reservation_age",
        "carrying",
        "delivery_station",
    )
    for key in extra_keys:
        val = next_td.get(key, default=None)
        if val is None:
            val = fallback_td.get(key, default=None)
        if isinstance(val, torch.Tensor):
            payload[key] = val.detach().clone()

    return TensorDict(
        payload,
        batch_size=env.batch_size,
        device=env.device,
    )


def _denormalize_positions(norm_pos: torch.Tensor, grid_size: int) -> list[tuple[int, int]]:
    coords = torch.round((norm_pos + 1.0) * 0.5 * (grid_size - 1)).to(dtype=torch.int64)
    return [(int(row[0].item()), int(row[1].item())) for row in coords]


def _classify_step_actions(
    env: WarehouseEnv,
    prev_td: TensorDict,
    actions: torch.Tensor,
    any_resource_progress: bool,
) -> dict[str, int]:
    """
    Classify movement blocks, robot-robot collisions, and unproductive actions
    (NOOP and wasted INTERACT) for a single environment step.
    """
    grid_size = env.grid_size
    num_agents = env.num_agents
    prev_coords = _denormalize_positions(prev_td.get("observation")[:, :2], grid_size)
    obstacle_map = prev_td.get("obstacle_map", default=env._obstacle_map)

    candidates: list[tuple[int, int] | None] = [None] * num_agents
    out_or_obs_blocked = [False] * num_agents
    actions_list = actions.tolist()

    for i, act in enumerate(actions_list):
        if act in MOVE_DELTAS:
            dx, dy = MOVE_DELTAS[act]
            cx, cy = prev_coords[i][0] + dx, prev_coords[i][1] + dy
            candidates[i] = (cx, cy)
            if not (0 <= cx < grid_size and 0 <= cy < grid_size):
                out_or_obs_blocked[i] = True
            elif bool(obstacle_map[cy, cx].item()):
                out_or_obs_blocked[i] = True

    robot_conflict = [False] * num_agents
    for i in range(num_agents):
        cand_i = candidates[i]
        if cand_i is None or out_or_obs_blocked[i]:
            continue

        for j in range(i + 1, num_agents):
            if candidates[j] == cand_i and not out_or_obs_blocked[j]:
                robot_conflict[i] = True
                robot_conflict[j] = True

        for j in range(num_agents):
            if i != j and prev_coords[j] == cand_i:
                robot_conflict[i] = True

    obstacle_or_wall_blocks = sum(1 for flag in out_or_obs_blocked if flag)
    robot_collisions = sum(1 for flag in robot_conflict if flag)
    total_blocked_moves = sum(
        1 for a, b1, b2 in zip(actions_list, out_or_obs_blocked, robot_conflict) if a in MOVE_DELTAS and (b1 or b2)
    )

    noop_steps = 0
    wasted_interact_steps = 0

    for act in actions_list:
        if act == WarehouseEnv.NOOP and not any_resource_progress:
            noop_steps += 1
        elif act == WarehouseEnv.INTERACT and not any_resource_progress:
            wasted_interact_steps += 1

    unproductive_agent_steps = total_blocked_moves + noop_steps + wasted_interact_steps

    return {
        "blocked_moves": total_blocked_moves,
        "obstacle_or_wall_blocks": obstacle_or_wall_blocks,
        "robot_collisions": robot_collisions,
        "noop_steps": noop_steps,
        "wasted_interact_steps": wasted_interact_steps,
        "unproductive_agent_steps": unproductive_agent_steps,
    }


def evaluate_episode(
    env: WarehouseEnv,
    actor: SharedActor,
    deterministic: bool = True,
) -> dict[str, float]:
    current_td = env.reset()
    ep_return = 0.0
    ep_steps = 0

    totals = {
        "blocked_moves": 0,
        "obstacle_or_wall_blocks": 0,
        "robot_collisions": 0,
        "noop_steps": 0,
        "wasted_interact_steps": 0,
        "unproductive_agent_steps": 0,
    }

    is_terminated = False
    is_truncated = False

    while True:
        before_res = _extract_env_snapshot(current_td)

        # Decentralized execution: only local observations are passed to SharedActor.
        obs_only_td = TensorDict(
            {"observation": current_td.get("observation")},
            batch_size=env.batch_size,
            device=env.device,
        )
        with torch.no_grad():
            policy_td = actor(obs_only_td, deterministic=deterministic)

        actions = policy_td.get("action")
        step_input = current_td.clone()
        step_input.set("action", actions)
        step_out = env.step(step_input)
        next_td = _get_next_subtd(step_out)

        after_res = _extract_env_snapshot(next_td)
        any_resource_progress = _state_changed_for_resources(before_res, after_res)

        step_counts = _classify_step_actions(
            env=env,
            prev_td=current_td,
            actions=actions,
            any_resource_progress=any_resource_progress,
        )
        for k, v in step_counts.items():
            totals[k] += v

        reward_t = next_td.get("reward")
        done_t = next_td.get("done")
        terminated_t = next_td.get("terminated")
        truncated_t = next_td.get("truncated")

        step_team_reward = float(extract_team_reward(reward_t).item())
        ep_return += step_team_reward
        ep_steps += 1

        is_done = bool(done_t.any().item())
        is_terminated = bool(terminated_t.any().item())
        is_truncated = bool(truncated_t.any().item())

        if is_done:
            break

        current_td = _build_next_eval_td(
            env=env,
            next_td=next_td,
            fallback_td=current_td,
        )

    return {
        "return": ep_return,
        "length": float(ep_steps),
        "completed": 1.0 if is_terminated else 0.0,
        "truncated": 1.0 if is_truncated else 0.0,
        **{k: float(v) for k, v in totals.items()},
    }


def summarize_results(episodes: list[dict[str, float]]) -> dict[str, Any]:
    return {
        "num_episodes": len(episodes),
        "mean_return": float(np.mean([e["return"] for e in episodes])),
        "std_return": float(np.std([e["return"] for e in episodes])),
        "completion_rate_pct": float(np.mean([e["completed"] for e in episodes])) * 100.0,
        "truncation_rate_pct": float(np.mean([e["truncated"] for e in episodes])) * 100.0,
        "mean_length": float(np.mean([e["length"] for e in episodes])),
        "mean_blocked_moves": float(np.mean([e["blocked_moves"] for e in episodes])),
        "mean_obstacle_or_wall_blocks": float(
            np.mean([e["obstacle_or_wall_blocks"] for e in episodes])
        ),
        "mean_robot_collisions": float(np.mean([e["robot_collisions"] for e in episodes])),
        "mean_noop_steps": float(np.mean([e["noop_steps"] for e in episodes])),
        "mean_wasted_interact_steps": float(
            np.mean([e["wasted_interact_steps"] for e in episodes])
        ),
        "mean_unproductive_agent_steps": float(
            np.mean([e["unproductive_agent_steps"] for e in episodes])
        ),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    env = WarehouseEnv(
        grid_size=args.grid_size,
        num_agents=args.num_agents,
        max_steps=args.max_steps,
        reservation_timeout=args.reservation_timeout,
        device=device,
    )
    set_eval_seeds(args.seed, env)

    obs_dim = env.observation_spec["observation"].shape[-1]
    num_actions = env.action_spec.n
    actor = SharedActor(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dims=(args.hidden_dim, args.hidden_dim),
    ).to(device)

    ckpt = load_checkpoint(
        path=args.checkpoint,
        actor=actor,
        critic=None,
        mappo=None,
        map_location=device,
    )
    actor.eval()

    deterministic = not args.stochastic
    episode_results = [
        evaluate_episode(env=env, actor=actor, deterministic=deterministic)
        for _ in range(args.episodes)
    ]
    summary = summarize_results(episode_results)

    print(f"Checkpoint: {args.checkpoint} (update={ckpt.get('update', 'N/A')})")
    print(f"Mode: {'deterministic' if deterministic else 'stochastic'} | Episodes: {summary['num_episodes']}")
    print(f"Mean Return:                {summary['mean_return']:8.3f} +/- {summary['std_return']:6.3f}")
    print(f"Completion Rate:            {summary['completion_rate_pct']:6.1f}%")
    print(f"Truncation Rate:            {summary['truncation_rate_pct']:6.1f}%")
    print(f"Mean Episode Length:        {summary['mean_length']:6.2f} steps")
    print(f"Mean Blocked Moves/Ep:      {summary['mean_blocked_moves']:6.2f}")
    print(f"  - Obstacle/Wall Blocks:   {summary['mean_obstacle_or_wall_blocks']:6.2f}")
    print(f"  - Robot Collisions:       {summary['mean_robot_collisions']:6.2f}")
    print(f"Mean Unprod Agent Steps:    {summary['mean_unproductive_agent_steps']:6.2f}")
    print(f"  - NOOP Steps:             {summary['mean_noop_steps']:6.2f}")
    print(f"  - Wasted INTERACT Steps:  {summary['mean_wasted_interact_steps']:6.2f}")


if __name__ == "__main__":
    main()