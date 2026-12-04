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


RESOURCE_SNAPSHOT_KEYS = (
    "resource_status",
    "resource_carrier",
    "resource_owner",
    "resource_supporter",
    "collab_status",
    "reservation_age",
    "carrying",
    "resource_positions",
    "resource_types",
)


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

    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be greater than zero.")

    if args.hidden_dim <= 0:
        parser.error("--hidden-dim must be greater than zero.")

    return args


def _get_next_subtd(step_out: TensorDict) -> TensorDict:
    next_td = step_out.get("next", default=None)
    return next_td if isinstance(next_td, TensorDict) else step_out


def _extract_env_snapshot(
    td: TensorDict,
) -> dict[str, torch.Tensor | None]:
    """
    Extract the environment information required to compare two
    consecutive states during evaluation.
    """
    snapshot: dict[str, torch.Tensor | None] = {}

    for key in RESOURCE_SNAPSHOT_KEYS:
        value = td.get(key, default=None)

        snapshot[key] = (
            value.detach().clone()
            if isinstance(value, torch.Tensor)
            else None
        )

    observation = td.get("observation", default=None)

    snapshot["positions"] = (
        observation[:, :2].detach().clone()
        if isinstance(observation, torch.Tensor)
        else None
    )

    return snapshot


def _build_next_eval_td(
    env: WarehouseEnv,
    next_td: TensorDict,
    fallback_td: TensorDict,
) -> TensorDict:
    """
    Build the TensorDict used for the next decentralized evaluation step.

    The actor only receives local observations. The remaining fields
    are retained for environment bookkeeping and metric computation.
    """
    obs_next = next_td.get("observation", default=None)

    if obs_next is None:
        obs_next = fallback_td.get("observation")

    payload: dict[str, torch.Tensor] = {
        "observation": obs_next.detach().clone(),
    }

    extra_keys = (
        "global_state",
        "obstacle_map",
        *RESOURCE_SNAPSHOT_KEYS,
        "delivery_station",
    )

    for key in extra_keys:
        value = next_td.get(key, default=None)

        if value is None:
            value = fallback_td.get(key, default=None)

        if isinstance(value, torch.Tensor):
            payload[key] = value.detach().clone()

    return TensorDict(
        payload,
        batch_size=env.batch_size,
        device=env.device,
    )


def _denormalize_positions(
    norm_pos: torch.Tensor,
    grid_size: int,
) -> list[tuple[int, int]]:
    coords = torch.round(
        (norm_pos + 1.0) * 0.5 * (grid_size - 1)
    ).to(dtype=torch.int64)

    return [
        (int(row[0].item()), int(row[1].item()))
        for row in coords
    ]


def _get_resource_positions(
    env: WarehouseEnv,
    snapshot: dict[str, torch.Tensor | None],
) -> torch.Tensor:
    positions = snapshot["resource_positions"]

    if positions is not None:
        return positions

    return env._resource_positions


def _get_resource_types(
    env: WarehouseEnv,
    snapshot: dict[str, torch.Tensor | None],
) -> torch.Tensor:
    resource_types = snapshot["resource_types"]

    if resource_types is not None:
        return resource_types

    return env._resource_types


def _get_productive_interactors(
    env: WarehouseEnv,
    before: dict[str, torch.Tensor | None],
    after: dict[str, torch.Tensor | None],
    actions: torch.Tensor,
) -> set[int]:
    """
    Identify agents whose INTERACT action caused a resource-related
    state transition in the current timestep.

    Productive interactions include:
        - Standard and heavy resource pickups.
        - Resource deliveries.
        - Heavy resource reservation creation.
        - Heavy resource supporter assignment or replacement.

    For a heavy pickup, both the owner and the effective supporter
    are considered productive.

    An interaction that does not cause a state transition is counted
    as ineffective, even if the agent was attempting to coordinate.
    """
    productive: set[int] = set()

    required_keys = (
        "resource_status",
        "resource_carrier",
        "resource_owner",
        "resource_supporter",
        "carrying",
        "positions",
    )

    if any(
        before.get(key) is None or after.get(key) is None
        for key in required_keys
    ):
        return productive

    previous_status = before["resource_status"]
    current_status = after["resource_status"]

    previous_carrier = before["resource_carrier"]
    current_carrier = after["resource_carrier"]

    previous_owner = before["resource_owner"]
    current_owner = after["resource_owner"]

    previous_supporter = before["resource_supporter"]
    current_supporter = after["resource_supporter"]

    previous_carrying = before["carrying"]

    previous_positions = _denormalize_positions(
        before["positions"],
        env.grid_size,
    )
    current_positions = _denormalize_positions(
        after["positions"],
        env.grid_size,
    )

    resource_positions = _get_resource_positions(env, after).tolist()
    resource_types = _get_resource_types(env, before)

    actions_list = actions.tolist()

    # Agents that have already performed a delivery cannot be
    # assigned another interaction during the same environment step.
    used_agents: set[int] = set()

    for resource_id in range(env.num_resources):
        old_status = int(previous_status[resource_id].item())
        new_status = int(current_status[resource_id].item())

        resource_type = int(resource_types[resource_id].item())

        rx, ry = resource_positions[resource_id]

        # ---------------------------------------------------------
        # 1. RESOURCE DELIVERY
        # ---------------------------------------------------------
        if (
            old_status == env.CARRIED
            and new_status == env.DELIVERED
        ):
            carrier_id = int(
                previous_carrier[resource_id].item()
            )

            if (
                carrier_id >= 0
                and actions_list[carrier_id] == env.INTERACT
            ):
                productive.add(carrier_id)
                used_agents.add(carrier_id)

        # ---------------------------------------------------------
        # 2. RESOURCE PICKUP
        # ---------------------------------------------------------
        if (
            old_status in (env.AVAILABLE, env.RESERVED)
            and new_status == env.CARRIED
        ):
            carrier_id = int(
                current_carrier[resource_id].item()
            )

            if carrier_id >= 0:
                productive.add(carrier_id)

            if resource_type == env.STANDARD:
                continue

            # -----------------------------------------------------
            # 2A. HEAVY RESOURCE PICKUP
            # -----------------------------------------------------
            owner_id = carrier_id

            if owner_id < 0:
                continue

            # The owner must be on the resource cell and interact.
            if (
                current_positions[owner_id] == (rx, ry)
                and actions_list[owner_id] == env.INTERACT
            ):
                productive.add(owner_id)

            # A supporter must be adjacent, free, and interacting.
            old_supporter = int(
                previous_supporter[resource_id].item()
            )

            old_supporter_is_valid = False

            if old_supporter >= 0:
                sx, sy = current_positions[old_supporter]

                distance = abs(sx - rx) + abs(sy - ry)

                old_supporter_is_valid = (
                    distance == 1
                    and int(previous_carrying[old_supporter].item()) == -1
                    and old_supporter not in used_agents
                )

            if old_status == env.RESERVED and old_supporter_is_valid:
                # The existing supporter remains assigned.
                # It is productive only if it actually interacted.
                if actions_list[old_supporter] == env.INTERACT:
                    productive.add(old_supporter)

            else:
                # The reservation had no valid supporter, or the
                # heavy resource was picked up immediately.
                # The environment selects the lowest eligible ID.
                supporter_candidates = []

                for agent_id in range(env.num_agents):
                    if agent_id == owner_id:
                        continue

                    if agent_id in used_agents:
                        continue

                    if actions_list[agent_id] != env.INTERACT:
                        continue

                    if int(previous_carrying[agent_id].item()) != -1:
                        continue

                    x, y = current_positions[agent_id]
                    distance = abs(x - rx) + abs(y - ry)

                    if distance == 1:
                        supporter_candidates.append(agent_id)

                if supporter_candidates:
                    productive.add(min(supporter_candidates))

        # ---------------------------------------------------------
        # 3. HEAVY RESOURCE RESERVATION CREATED
        # ---------------------------------------------------------
        if (
            resource_type == env.HEAVY
            and old_status == env.AVAILABLE
            and new_status == env.RESERVED
        ):
            owner_id = int(
                current_owner[resource_id].item()
            )

            if (
                owner_id >= 0
                and actions_list[owner_id] == env.INTERACT
            ):
                productive.add(owner_id)

        # ---------------------------------------------------------
        # 4. SUPPORTER ASSIGNMENT OR REPLACEMENT
        # ---------------------------------------------------------
        old_supporter = int(
            previous_supporter[resource_id].item()
        )
        new_supporter = int(
            current_supporter[resource_id].item()
        )

        if (
            resource_type == env.HEAVY
            and new_status == env.RESERVED
            and new_supporter >= 0
            and new_supporter != old_supporter
            and actions_list[new_supporter] == env.INTERACT
        ):
            productive.add(new_supporter)

    return productive


def _count_resource_events(
    env: WarehouseEnv,
    before: dict[str, torch.Tensor | None],
    after: dict[str, torch.Tensor | None],
) -> dict[str, int]:
    """
    Count resource-related events by comparing consecutive states.

    Reservation expiration is distinguished from other reservation
    releases by checking the previous reservation age.
    """
    counters = {
        "standard_pickups": 0,
        "standard_deliveries": 0,
        "heavy_pickups": 0,
        "heavy_deliveries": 0,
        "reservations_created": 0,
        "reservations_expired": 0,
        "supporter_assignments": 0,
        "supporter_replacements": 0,
    }

    required_keys = (
        "resource_status",
        "resource_supporter",
        "reservation_age",
    )

    if any(
        before.get(key) is None or after.get(key) is None
        for key in required_keys
    ):
        return counters

    previous_status = before["resource_status"]
    current_status = after["resource_status"]

    previous_supporter = before["resource_supporter"]
    current_supporter = after["resource_supporter"]

    previous_age = before["reservation_age"]

    resource_types = _get_resource_types(env, before)

    for resource_id in range(env.num_resources):
        old_status = int(previous_status[resource_id].item())
        new_status = int(current_status[resource_id].item())

        resource_type = int(resource_types[resource_id].item())

        # ---------------------------------------------------------
        # PICKUPS
        # ---------------------------------------------------------
        if (
            old_status == env.AVAILABLE
            and new_status == env.CARRIED
        ):
            if resource_type == env.STANDARD:
                counters["standard_pickups"] += 1
            else:
                counters["heavy_pickups"] += 1

        elif (
            old_status == env.RESERVED
            and new_status == env.CARRIED
            and resource_type == env.HEAVY
        ):
            counters["heavy_pickups"] += 1

        # ---------------------------------------------------------
        # DELIVERIES
        # ---------------------------------------------------------
        if (
            old_status == env.CARRIED
            and new_status == env.DELIVERED
        ):
            if resource_type == env.STANDARD:
                counters["standard_deliveries"] += 1
            else:
                counters["heavy_deliveries"] += 1

        # ---------------------------------------------------------
        # RESERVATIONS
        # ---------------------------------------------------------
        if (
            resource_type == env.HEAVY
            and old_status == env.AVAILABLE
            and new_status == env.RESERVED
        ):
            counters["reservations_created"] += 1

        if (
            resource_type == env.HEAVY
            and old_status == env.RESERVED
            and new_status == env.AVAILABLE
        ):
            old_age = int(previous_age[resource_id].item())

            # The environment increments the age before checking
            # whether the timeout has been reached.
            if old_age + 1 >= env.reservation_timeout:
                counters["reservations_expired"] += 1

        # ---------------------------------------------------------
        # SUPPORTER ASSIGNMENT / REPLACEMENT
        # ---------------------------------------------------------
        old_supporter = int(
            previous_supporter[resource_id].item()
        )
        new_supporter = int(
            current_supporter[resource_id].item()
        )

        if (
            resource_type == env.HEAVY
            and new_status == env.RESERVED
            and new_supporter >= 0
            and new_supporter != old_supporter
        ):
            if old_supporter == -1:
                counters["supporter_assignments"] += 1
            else:
                counters["supporter_replacements"] += 1

    return counters


def _classify_step_actions(
    env: WarehouseEnv,
    prev_td: TensorDict,
    actions: torch.Tensor,
    before: dict[str, torch.Tensor | None],
    after: dict[str, torch.Tensor | None],
) -> dict[str, int]:
    """
    Classify blocked movements, robot conflicts, NOOP actions,
    and ineffective INTERACT actions for one timestep.

    All metrics count agent-steps, except resource-event counters.
    """
    grid_size = env.grid_size
    num_agents = env.num_agents

    prev_coords = _denormalize_positions(
        prev_td.get("observation")[:, :2],
        grid_size,
    )

    obstacle_map = prev_td.get(
        "obstacle_map",
        default=env._obstacle_map,
    )

    candidates: list[tuple[int, int] | None] = [None] * num_agents
    out_or_obs_blocked = [False] * num_agents

    actions_list = actions.tolist()

    # -------------------------------------------------------------
    # 1. MOVEMENT CANDIDATES AND STATIC OBSTACLES
    # -------------------------------------------------------------
    for agent_id, action in enumerate(actions_list):
        if action not in MOVE_DELTAS:
            continue

        dx, dy = MOVE_DELTAS[action]

        cx = prev_coords[agent_id][0] + dx
        cy = prev_coords[agent_id][1] + dy

        candidates[agent_id] = (cx, cy)

        if not (
            0 <= cx < grid_size
            and 0 <= cy < grid_size
        ):
            out_or_obs_blocked[agent_id] = True

        elif bool(obstacle_map[cy, cx].item()):
            out_or_obs_blocked[agent_id] = True

    # -------------------------------------------------------------
    # 2. ROBOT-ROBOT CONFLICTS
    # -------------------------------------------------------------
    robot_conflict = [False] * num_agents

    for i in range(num_agents):
        candidate_i = candidates[i]

        if candidate_i is None or out_or_obs_blocked[i]:
            continue

        for j in range(i + 1, num_agents):
            candidate_j = candidates[j]

            if (
                candidate_j is not None
                and candidate_j == candidate_i
            ):
                robot_conflict[i] = True
                robot_conflict[j] = True

        # The environment conservatively blocks movement into
        # any cell occupied in the previous timestep.
        for j in range(num_agents):
            if i != j and prev_coords[j] == candidate_i:
                robot_conflict[i] = True

    # -------------------------------------------------------------
    # 3. MOVEMENT METRICS
    # -------------------------------------------------------------
    obstacle_or_wall_blocks = sum(out_or_obs_blocked)

    robot_collision_agent_steps = sum(robot_conflict)

    blocked_moves = sum(
        1
        for agent_id, action in enumerate(actions_list)
        if (
            action in MOVE_DELTAS
            and (
                out_or_obs_blocked[agent_id]
                or robot_conflict[agent_id]
            )
        )
    )

    # -------------------------------------------------------------
    # 4. UNPRODUCTIVE ACTIONS
    # -------------------------------------------------------------
    productive_agents = _get_productive_interactors(
        env=env,
        before=before,
        after=after,
        actions=actions,
    )

    noop_agent_steps = sum(
        action == env.NOOP
        for action in actions_list
    )

    wasted_interact_agent_steps = sum(
        action == env.INTERACT
        and agent_id not in productive_agents
        for agent_id, action in enumerate(actions_list)
    )

    unproductive_agent_steps = (
        blocked_moves
        + noop_agent_steps
        + wasted_interact_agent_steps
    )

    return {
        "blocked_moves": blocked_moves,
        "obstacle_or_wall_blocks": obstacle_or_wall_blocks,
        "robot_collision_agent_steps": robot_collision_agent_steps,
        "noop_agent_steps": noop_agent_steps,
        "wasted_interact_agent_steps": wasted_interact_agent_steps,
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
        "robot_collision_agent_steps": 0,
        "noop_agent_steps": 0,
        "wasted_interact_agent_steps": 0,
        "unproductive_agent_steps": 0,
        "standard_pickups": 0,
        "standard_deliveries": 0,
        "heavy_pickups": 0,
        "heavy_deliveries": 0,
        "reservations_created": 0,
        "reservations_expired": 0,
        "supporter_assignments": 0,
        "supporter_replacements": 0,
    }

    is_terminated = False
    is_truncated = False

    while True:
        before = _extract_env_snapshot(current_td)

        # Decentralized execution:
        # the actor receives only local observations.
        obs_only_td = TensorDict(
            {
                "observation": current_td.get("observation"),
            },
            batch_size=env.batch_size,
            device=env.device,
        )

        with torch.no_grad():
            policy_td = actor(
                obs_only_td,
                deterministic=deterministic,
            )

        actions = policy_td.get("action")

        step_input = current_td.clone()
        step_input.set("action", actions)

        step_out = env.step(step_input)
        next_td = _get_next_subtd(step_out)

        after = _extract_env_snapshot(next_td)

        # ---------------------------------------------------------
        # ACTION METRICS
        # ---------------------------------------------------------
        step_counts = _classify_step_actions(
            env=env,
            prev_td=current_td,
            actions=actions,
            before=before,
            after=after,
        )

        for key, value in step_counts.items():
            totals[key] += value

        # ---------------------------------------------------------
        # RESOURCE METRICS
        # ---------------------------------------------------------
        resource_events = _count_resource_events(
            env=env,
            before=before,
            after=after,
        )

        for key, value in resource_events.items():
            totals[key] += value

        # ---------------------------------------------------------
        # REWARD AND TERMINATION
        # ---------------------------------------------------------
        reward_t = next_td.get("reward")
        done_t = next_td.get("done")
        terminated_t = next_td.get("terminated")
        truncated_t = next_td.get("truncated")

        step_team_reward = float(
            extract_team_reward(reward_t).item()
        )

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
        **{
            key: float(value)
            for key, value in totals.items()
        },
    }


def summarize_results(
    episodes: list[dict[str, float]],
) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Cannot summarize an empty episode list.")

    metric_keys = (
        "blocked_moves",
        "obstacle_or_wall_blocks",
        "robot_collision_agent_steps",
        "noop_agent_steps",
        "wasted_interact_agent_steps",
        "unproductive_agent_steps",
        "standard_pickups",
        "standard_deliveries",
        "heavy_pickups",
        "heavy_deliveries",
        "reservations_created",
        "reservations_expired",
        "supporter_assignments",
        "supporter_replacements",
    )

    summary: dict[str, Any] = {
        "num_episodes": len(episodes),
        "mean_return": float(
            np.mean([episode["return"] for episode in episodes])
        ),
        "std_return": float(
            np.std([episode["return"] for episode in episodes])
        ),
        "completion_rate_pct": float(
            np.mean([episode["completed"] for episode in episodes])
            * 100.0
        ),
        "truncation_rate_pct": float(
            np.mean([episode["truncated"] for episode in episodes])
            * 100.0
        ),
        "mean_length": float(
            np.mean([episode["length"] for episode in episodes])
        ),
    }

    for key in metric_keys:
        summary[f"mean_{key}"] = float(
            np.mean([episode[key] for episode in episodes])
        )

    return summary


def print_summary(
    checkpoint_path: str,
    checkpoint_update: Any,
    deterministic: bool,
    summary: dict[str, Any],
) -> None:
    print()
    print("=" * 64)
    print("WAREHOUSE MARL - EVALUATION RESULTS")
    print("=" * 64)

    print(
        f"Checkpoint: {checkpoint_path} "
        f"(update={checkpoint_update})"
    )

    mode = "deterministic" if deterministic else "stochastic"

    print(
        f"Mode: {mode} | Episodes: {summary['num_episodes']}"
    )

    print("-" * 64)
    print("PERFORMANCE")
    print("-" * 64)

    print(
        f"Mean Return:                 "
        f"{summary['mean_return']:8.3f} "
        f"+/- {summary['std_return']:6.3f}"
    )
    print(
        f"Completion Rate:             "
        f"{summary['completion_rate_pct']:7.1f}%"
    )
    print(
        f"Truncation Rate:             "
        f"{summary['truncation_rate_pct']:7.1f}%"
    )
    print(
        f"Mean Episode Length:         "
        f"{summary['mean_length']:7.2f} steps"
    )

    print("-" * 64)
    print("RESOURCE EVENTS (mean per episode)")
    print("-" * 64)

    resource_metrics = (
        ("standard_pickups", "Standard Pickups"),
        ("standard_deliveries", "Standard Deliveries"),
        ("heavy_pickups", "Heavy Pickups"),
        ("heavy_deliveries", "Heavy Deliveries"),
        ("reservations_created", "Reservations Created"),
        ("reservations_expired", "Reservations Expired"),
        ("supporter_assignments", "Supporter Assignments"),
        ("supporter_replacements", "Supporter Replacements"),
    )

    for key, label in resource_metrics:
        print(
            f"{label + ':':30s}"
            f"{summary[f'mean_{key}']:7.2f}"
        )

    print("-" * 64)
    print("ACTION EFFICIENCY (mean agent-steps per episode)")
    print("-" * 64)

    action_metrics = (
        ("blocked_moves", "Blocked Moves"),
        ("obstacle_or_wall_blocks", "Obstacle/Wall Blocks"),
        ("robot_collision_agent_steps", "Robot Collision Agent-Steps"),
        ("noop_agent_steps", "NOOP Agent-Steps"),
        ("wasted_interact_agent_steps", "Ineffective INTERACT Agent-Steps"),
        ("unproductive_agent_steps", "Total Unproductive Agent-Steps"),
    )

    for key, label in action_metrics:
        print(
            f"{label + ':':30s}"
            f"{summary[f'mean_{key}']:7.2f}"
        )

    print("=" * 64)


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
        evaluate_episode(
            env=env,
            actor=actor,
            deterministic=deterministic,
        )
        for _ in range(args.episodes)
    ]

    summary = summarize_results(episode_results)

    print_summary(
        checkpoint_path=args.checkpoint,
        checkpoint_update=ckpt.get("update", "N/A"),
        deterministic=deterministic,
        summary=summary,
    )


if __name__ == "__main__":
    main()
