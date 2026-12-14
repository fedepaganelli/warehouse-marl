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

ACTION_NAMES = (
    "NOOP",
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "INTERACT",
)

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
    "event_counts",
    "productive_interactors",
    "movement_blocked",
    "movement_static_blocked",
    "reward_components",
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
        "--progress-reward-scale",
        type=float,
        default=None,
        help="Override the navigation reward-shaping scale.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Override the potential-based shaping discount.",
    )
    parser.add_argument(
        "--progress-potential-mode",
        choices=("current", "task_aware"),
        default=None,
        help="Override the PBRS potential stored in the checkpoint configuration.",
    )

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
        "action_mask",
        "global_state",
        "obstacle_map",
        *RESOURCE_SNAPSHOT_KEYS,
        "delivery_station",
        "event_counts",
        "productive_interactors",
        "movement_blocked",
        "movement_static_blocked",
        "reward_components",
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

    exact = after.get("productive_interactors")
    if isinstance(exact, torch.Tensor):
        return {
            int(agent_id)
            for agent_id, is_productive in enumerate(exact.tolist())
            if bool(is_productive)
        }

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

            # The owner stages on a valid adjacent cell and interacts.
            if (
                abs(current_positions[owner_id][0] - rx)
                + abs(current_positions[owner_id][1] - ry) == 1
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
                # The environment resolves eligible participants using its
                # current rotating priority.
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
                    productive.add(min(supporter_candidates, key=env._priority_key))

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
        "reservations_completed": 0,
        "supporter_involved_successful_pickup": 0,
        "immediate_heavy_pickups": 0,
    }

    exact_counts = after.get("event_counts")
    if isinstance(exact_counts, torch.Tensor):
        event_names = env.EVENT_NAMES
        values = exact_counts.detach().cpu().tolist()
        aliases = {
            "reservations_expired": "reservations_expired",
            "supporter_involved_successful_pickup": "supporter_involved_successful_pickup",
        }
        for name, value in zip(event_names, values, strict=True):
            key = aliases.get(name, name)
            if key in counters:
                counters[key] = int(value)
        return counters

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
) -> dict[str, Any]:
    """Classify movement blocks and unproductive actions per agent."""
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
    static_blocked = [False] * num_agents
    robot_conflict = [False] * num_agents
    actions_list = actions.tolist()

    exact_blocked = after.get("movement_blocked")
    exact_static = after.get("movement_static_blocked")
    if isinstance(exact_blocked, torch.Tensor) and isinstance(exact_static, torch.Tensor):
        blocked_by_agent = [int(x) for x in exact_blocked.tolist()]
        static_blocks_by_agent = [int(x) for x in exact_static.tolist()]
        robot_conflicts_by_agent = [
            max(0, blocked_by_agent[i] - static_blocks_by_agent[i])
            for i in range(num_agents)
        ]
        productive_agents = _get_productive_interactors(env, before, after, actions)
        noop_by_agent = [int(action == env.NOOP) for action in actions_list]
        wasted_interact_by_agent = [
            int(action == env.INTERACT and i not in productive_agents)
            for i, action in enumerate(actions_list)
        ]
        return {
            "blocked_moves": sum(blocked_by_agent),
            "obstacle_or_wall_blocks": sum(static_blocks_by_agent),
            "robot_collision_agent_steps": sum(robot_conflicts_by_agent),
            "noop_agent_steps": sum(noop_by_agent),
            "wasted_interact_agent_steps": sum(wasted_interact_by_agent),
            "unproductive_agent_steps": sum(blocked_by_agent) + sum(noop_by_agent) + sum(wasted_interact_by_agent),
            "blocked_by_agent": blocked_by_agent,
            "static_blocks_by_agent": static_blocks_by_agent,
            "robot_conflicts_by_agent": robot_conflicts_by_agent,
        }

    # Candidate positions and static obstacles/walls.
    for agent_id, action in enumerate(actions_list):
        if action not in MOVE_DELTAS:
            continue

        dx, dy = MOVE_DELTAS[action]
        cx = prev_coords[agent_id][0] + dx
        cy = prev_coords[agent_id][1] + dy
        candidates[agent_id] = (cx, cy)

        if not (0 <= cx < grid_size and 0 <= cy < grid_size):
            static_blocked[agent_id] = True
        elif bool(obstacle_map[cy, cx].item()):
            static_blocked[agent_id] = True

    # Robot-robot conflicts.
    for i in range(num_agents):
        candidate_i = candidates[i]

        if candidate_i is None or static_blocked[i]:
            continue

        for j in range(i + 1, num_agents):
            candidate_j = candidates[j]

            if candidate_j is not None and candidate_j == candidate_i:
                robot_conflict[i] = True
                robot_conflict[j] = True

        # The environment blocks entry into cells occupied
        # at the beginning of the timestep.
        for j in range(num_agents):
            if i != j and prev_coords[j] == candidate_i:
                robot_conflict[i] = True

    blocked_by_agent = [
        int(
            action in MOVE_DELTAS
            and (static_blocked[i] or robot_conflict[i])
        )
        for i, action in enumerate(actions_list)
    ]

    static_blocks_by_agent = [
        int(action in MOVE_DELTAS and static_blocked[i])
        for i, action in enumerate(actions_list)
    ]

    robot_conflicts_by_agent = [
        int(action in MOVE_DELTAS and robot_conflict[i])
        for i, action in enumerate(actions_list)
    ]

    productive_agents = _get_productive_interactors(
        env=env,
        before=before,
        after=after,
        actions=actions,
    )

    noop_by_agent = [
        int(action == env.NOOP)
        for action in actions_list
    ]

    wasted_interact_by_agent = [
        int(
            action == env.INTERACT
            and agent_id not in productive_agents
        )
        for agent_id, action in enumerate(actions_list)
    ]

    return {
        "blocked_moves": sum(blocked_by_agent),
        "obstacle_or_wall_blocks": sum(static_blocks_by_agent),
        "robot_collision_agent_steps": sum(robot_conflicts_by_agent),
        "noop_agent_steps": sum(noop_by_agent),
        "wasted_interact_agent_steps": sum(wasted_interact_by_agent),
        "unproductive_agent_steps": (
            sum(blocked_by_agent)
            + sum(noop_by_agent)
            + sum(wasted_interact_by_agent)
        ),
        "blocked_by_agent": blocked_by_agent,
        "static_blocks_by_agent": static_blocks_by_agent,
        "robot_conflicts_by_agent": robot_conflicts_by_agent,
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
        "reservations_completed": 0,
        "supporter_involved_successful_pickup": 0,
        "immediate_heavy_pickups": 0,
    }

    action_counts = np.zeros(
        (env.num_agents, len(ACTION_NAMES)),
        dtype=np.int64,
    )
    probability_sums = np.zeros_like(action_counts, dtype=np.float64)

    visited_positions = [set() for _ in range(env.num_agents)]
    reward_component_totals = np.zeros(4, dtype=np.float64)

    initial_positions = _denormalize_positions(
        current_td.get("observation")[:, :2],
        env.grid_size,
    )

    for agent_id, position in enumerate(initial_positions):
        visited_positions[agent_id].add(position)

    agent_blocked = [0] * env.num_agents
    agent_static_blocks = [0] * env.num_agents
    agent_robot_conflicts = [0] * env.num_agents

    while True:
        before = _extract_env_snapshot(current_td)

        # Decentralized execution: actors receive only local observations.
        obs_only_td = TensorDict(
            {
                "observation": current_td.get("observation"),
                "action_mask": current_td.get("action_mask"),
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
        logits = policy_td.get("action_logits")
        probabilities = torch.softmax(logits, dim=-1)

        actions_cpu = actions.detach().cpu().tolist()
        probabilities_cpu = probabilities.detach().cpu().numpy()

        for agent_id, action in enumerate(actions_cpu):
            action_counts[agent_id, action] += 1
            probability_sums[agent_id] += probabilities_cpu[agent_id]

        step_input = current_td.clone()
        step_input.set("action", actions)

        step_out = env.step(step_input)
        next_td = _get_next_subtd(step_out)

        after = _extract_env_snapshot(next_td)

        # Action metrics.
        step_counts = _classify_step_actions(
            env=env,
            prev_td=current_td,
            actions=actions,
            before=before,
            after=after,
        )

        for key, value in step_counts.items():
            if isinstance(value, int):
                totals[key] += value

        for agent_id in range(env.num_agents):
            agent_blocked[agent_id] += step_counts["blocked_by_agent"][agent_id]
            agent_static_blocks[agent_id] += (
                step_counts["static_blocks_by_agent"][agent_id]
            )
            agent_robot_conflicts[agent_id] += (
                step_counts["robot_conflicts_by_agent"][agent_id]
            )

        # Resource metrics.
        resource_events = _count_resource_events(
            env=env,
            before=before,
            after=after,
        )

        for key, value in resource_events.items():
            totals[key] += value

        # Track distinct visited cells.
        current_positions = _denormalize_positions(
            next_td.get("observation")[:, :2],
            env.grid_size,
        )

        for agent_id, position in enumerate(current_positions):
            visited_positions[agent_id].add(position)

        # Reward and termination.
        reward_t = next_td.get("reward")
        done_t = next_td.get("done")
        reward_components = next_td.get("reward_components", default=None)
        if isinstance(reward_components, torch.Tensor):
            reward_component_totals += reward_components.detach().cpu().numpy()

        step_team_reward = float(
            extract_team_reward(reward_t).item()
        )

        ep_return += step_team_reward
        ep_steps += 1

        is_done = bool(done_t.any().item())
        if is_done:
            break

        current_td = _build_next_eval_td(
            env=env,
            next_td=next_td,
            fallback_td=current_td,
        )

    result = {
        "return": ep_return,
        "length": float(ep_steps),
        "completed": 1.0 if env._mission_completed else 0.0,
        # Keep timeout diagnostics distinct from the environment's terminal
        # flag: the 200-step horizon is terminal for this finite task.
        "horizon_reached": 1.0 if (not env._mission_completed and ep_steps >= env.max_steps) else 0.0,
        **{
            key: float(value)
            for key, value in totals.items()
        },
        "original_reward": float(reward_component_totals[:3].sum()),
        "base_step_reward": float(reward_component_totals[0]),
        "event_reward": float(reward_component_totals[1]),
        "completion_reward": float(reward_component_totals[2]),
        "pbrs_reward": float(reward_component_totals[3]),
    }

    # Per-agent diagnostics.
    for agent_id in range(env.num_agents):
        result[f"blocked_agent_{agent_id}"] = float(
            agent_blocked[agent_id]
        )
        result[f"static_blocks_agent_{agent_id}"] = float(
            agent_static_blocks[agent_id]
        )
        result[f"robot_conflicts_agent_{agent_id}"] = float(
            agent_robot_conflicts[agent_id]
        )
        result[f"visited_positions_agent_{agent_id}"] = float(
            len(visited_positions[agent_id])
        )

        for action_id, action_name in enumerate(ACTION_NAMES):
            result[
                f"action_rate_agent_{agent_id}_{action_name}"
            ] = (
                float(action_counts[agent_id, action_id] / ep_steps)
                if ep_steps > 0 else 0.0
            )

            result[
                f"policy_prob_agent_{agent_id}_{action_name}"
            ] = (
                float(probability_sums[agent_id, action_id] / ep_steps)
                if ep_steps > 0 else 0.0
            )

    return result



def summarize_results(
    episodes: list[dict[str, float]],
) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Cannot summarize an empty episode list.")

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
        "horizon_end_rate_pct": float(
            np.mean([episode["horizon_reached"] for episode in episodes])
            * 100.0
        ),
        "mean_length": float(
            np.mean([episode["length"] for episode in episodes])
        ),
    }

    base_keys = {
        "return",
        "length",
        "completed",
        "horizon_reached",
    }

    metric_keys = [
        key for key in episodes[0]
        if key not in base_keys
    ]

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
    print("=" * 72)
    print("WAREHOUSE MARL - EVALUATION RESULTS")
    print("=" * 72)

    print(
        f"Checkpoint: {checkpoint_path} "
        f"(update={checkpoint_update})"
    )

    mode = "deterministic" if deterministic else "stochastic"

    print(
        f"Mode: {mode} | Episodes: {summary['num_episodes']}"
    )

    print("-" * 72)
    print("PERFORMANCE")
    print("-" * 72)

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
        f"Incomplete Horizon End Rate: "
        f"{summary['horizon_end_rate_pct']:7.1f}%"
    )
    print(
        f"Mean Episode Length:         "
        f"{summary['mean_length']:7.2f} steps"
    )

    print("-" * 72)
    print("RESOURCE EVENTS (mean per episode)")
    print("-" * 72)

    resource_metrics = (
        ("standard_pickups", "Standard Pickups"),
        ("standard_deliveries", "Standard Deliveries"),
        ("heavy_pickups", "Heavy Pickups"),
        ("heavy_deliveries", "Heavy Deliveries"),
        ("reservations_created", "Reservations Created"),
        ("reservations_expired", "Reservations Expired"),
        ("supporter_assignments", "Supporter Assignments"),
        ("supporter_replacements", "Supporter Replacements"),
        ("reservations_completed", "Reservations Completed"),
        (
            "supporter_involved_successful_pickup",
            "Supporters in Successful Pickups",
        ),
        ("immediate_heavy_pickups", "Immediate Heavy Pickups"),
    )

    for key, label in resource_metrics:
        print(
            f"{label + ':':34s}"
            f"{summary[f'mean_{key}']:8.2f}"
        )

    print(
        "Heavy collaboration (mean per episode): "
        f"reserved-pickups={summary['mean_reservations_completed']:.2f}, "
        f"successful supporters={summary['mean_supporter_involved_successful_pickup']:.2f}, "
        f"immediate pairs={summary['mean_immediate_heavy_pickups']:.2f}"
    )
    print(
        "Reward components (mean per episode): "
        f"base={summary['mean_base_step_reward']:.3f}, "
        f"events={summary['mean_event_reward']:.3f}, "
        f"completion={summary['mean_completion_reward']:.3f}, "
        f"PBRS={summary['mean_pbrs_reward']:.3f}"
    )

    print("-" * 72)
    print("ACTION EFFICIENCY (mean agent-steps per episode)")
    print("-" * 72)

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
            f"{label + ':':34s}"
            f"{summary[f'mean_{key}']:8.2f}"
        )

    print("-" * 72)
    print("PER-AGENT DIAGNOSTICS")
    print("-" * 72)

    for agent_id in range(4):
        print(f"\nAgent {agent_id}")

        print(
            f"  Distinct visited positions: "
            f"{summary[f'mean_visited_positions_agent_{agent_id}']:.2f}"
        )
        print(
            f"  Blocked moves:              "
            f"{summary[f'mean_blocked_agent_{agent_id}']:.2f}"
        )
        print(
            f"  Static obstacle/wall blocks:"
            f" {summary[f'mean_static_blocks_agent_{agent_id}']:.2f}"
        )
        print(
            f"  Robot conflicts:             "
            f"{summary[f'mean_robot_conflicts_agent_{agent_id}']:.2f}"
        )

        print("  Action frequencies:")

        for action_name in ACTION_NAMES:
            rate = summary[
                f"mean_action_rate_agent_{agent_id}_{action_name}"
            ]

            print(f"    {action_name:10s}: {rate * 100:6.2f}%")

        print("  Mean policy probabilities:")

        for action_name in ACTION_NAMES:
            probability = summary[
                f"mean_policy_prob_agent_{agent_id}_{action_name}"
            ]

            print(f"    {action_name:10s}: {probability * 100:6.2f}%")

    print()
    print("=" * 72)


def main() -> None:
    args = parse_args()

    device = torch.device(args.device)

    checkpoint_metadata = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )
    saved_config = checkpoint_metadata.get("config", {})
    if not isinstance(saved_config, dict):
        saved_config = {}

    progress_reward_scale = (
        args.progress_reward_scale
        if args.progress_reward_scale is not None
        else saved_config.get("progress_reward_scale", 0.0)
    )
    progress_potential_mode = (
        args.progress_potential_mode
        if args.progress_potential_mode is not None
        else saved_config.get("progress_potential_mode", "current")
    )
    progress_shaping_gamma = (
        args.gamma
        if args.gamma is not None
        else saved_config.get("gamma", 0.99)
    )

    print(
        "Evaluation configuration | "
        f"Reward shaping: {progress_reward_scale} | "
        f"Shaping gamma: {progress_shaping_gamma} | "
        f"Potential: {progress_potential_mode}"
    )

    env = WarehouseEnv(
        grid_size=args.grid_size,
        num_agents=args.num_agents,
        max_steps=args.max_steps,
        reservation_timeout=args.reservation_timeout,
        progress_reward_scale=progress_reward_scale,
        progress_shaping_gamma=progress_shaping_gamma,
        progress_potential_mode=progress_potential_mode,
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
