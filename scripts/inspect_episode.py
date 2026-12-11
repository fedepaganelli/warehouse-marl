
from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import numpy as np
import torch
from tensordict import TensorDict


# Make src/ importable when running this script directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.checkpoint import load_checkpoint


ACTION_NAMES = (
    "NOOP",
    "UP",
    "DOWN",
    "LEFT",
    "RIGHT",
    "INTERACT",
)

RESOURCE_KEYS = (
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

STATUS_NAMES = {
    WarehouseEnv.AVAILABLE: "AVAILABLE",
    WarehouseEnv.RESERVED: "RESERVED",
    WarehouseEnv.CARRIED: "CARRIED",
    WarehouseEnv.DELIVERED: "DELIVERED",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect one Warehouse MARL episode step by step."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the MAPPO checkpoint.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=123,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--reservation-timeout",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--include-goal-features",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override whether the local observation includes goal features.",
    )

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
        "--stochastic",
        action="store_true",
        help="Sample actions instead of using argmax.",
    )

    parser.add_argument(
        "--grid-every",
        type=int,
        default=0,
        help="Print the grid every N steps. 0 disables periodic printing.",
    )

    args = parser.parse_args()

    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive.")

    if (
        args.reservation_timeout is not None
        and args.reservation_timeout <= 0
    ):
        parser.error("--reservation-timeout must be positive.")

    if args.hidden_dim is not None and args.hidden_dim <= 0:
        parser.error("--hidden-dim must be positive.")

    if args.grid_every < 0:
        parser.error("--grid-every cannot be negative.")

    return args


def set_seeds(seed: int, env: WarehouseEnv) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env.set_seed(seed)


def get_next_tensordict(step_out: TensorDict) -> TensorDict:
    next_td = step_out.get("next", default=None)

    if isinstance(next_td, TensorDict):
        return next_td

    return step_out


def build_current_tensordict(
    env: WarehouseEnv,
    next_td: TensorDict,
    fallback_td: TensorDict,
) -> TensorDict:
    """
    Keep the environment state fields required by the next step.

    The actor will receive only the local observation.
    """
    payload = {}

    keys = (
        "observation",
        "global_state",
        "obstacle_map",
        *RESOURCE_KEYS,
        "delivery_station",
    )

    for key in keys:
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


def get_positions(td: TensorDict) -> list[tuple[int, int]]:
    """
    Recover integer grid coordinates from the first two
    components of each local observation.
    """
    normalized = td.get("observation")[:, :2]

    coordinates = torch.round(
        (normalized + 1.0)
        * 0.5
        * (15 - 1)
    ).to(torch.int64)

    return [
        (int(position[0].item()), int(position[1].item()))
        for position in coordinates
    ]


def snapshot(td: TensorDict) -> dict[str, torch.Tensor]:
    result = {}

    for key in RESOURCE_KEYS:
        value = td.get(key, default=None)

        if isinstance(value, torch.Tensor):
            result[key] = value.detach().clone()

    return result


def describe_carrying(
    resource_id: int,
    resource_types: torch.Tensor,
) -> str:
    if resource_id < 0:
        return "-"

    resource_type = int(resource_types[resource_id].item())
    prefix = "S" if resource_type == WarehouseEnv.STANDARD else "H"

    return f"{prefix}{resource_id}"


def print_grid(
    env: WarehouseEnv,
    td: TensorDict,
    title: str,
) -> None:
    """
    Render the current warehouse state as an ASCII grid.

    Coordinates use x horizontally and y vertically.
    """
    positions = get_positions(td)

    obstacle_map = td.get("obstacle_map")
    resource_positions = td.get("resource_positions")
    resource_types = td.get("resource_types")
    resource_status = td.get("resource_status")
    station = td.get("delivery_station")

    grid = [
        ["." for _ in range(env.grid_size)]
        for _ in range(env.grid_size)
    ]

    # Static obstacles.
    for y in range(env.grid_size):
        for x in range(env.grid_size):
            if bool(obstacle_map[y, x].item()):
                grid[y][x] = "#"

    # Resources.
    for resource_id in range(env.num_resources):
        status = int(resource_status[resource_id].item())

        if status in (
            WarehouseEnv.CARRIED,
            WarehouseEnv.DELIVERED,
        ):
            continue

        x = int(resource_positions[resource_id, 0].item())
        y = int(resource_positions[resource_id, 1].item())

        resource_type = int(resource_types[resource_id].item())

        if status == WarehouseEnv.RESERVED:
            symbol = "r"
        elif resource_type == WarehouseEnv.STANDARD:
            symbol = "s"
        else:
            symbol = "h"

        grid[y][x] = symbol

    # Delivery station.
    sx, sy = station.tolist()
    grid[sy][sx] = "D"

    # Robots are drawn last, so their positions remain visible.
    for agent_id, (x, y) in enumerate(positions):
        grid[y][x] = str(agent_id)

    print()
    print(f"GRID - {title}")
    print("Legend: # obstacle | s standard | h heavy | r reserved")
    print("        D delivery station | 0-3 robots | . free cell")
    print()

    print("   " + " ".join(f"{x:2d}" for x in range(env.grid_size)))

    for y, row in enumerate(grid):
        print(f"{y:2d} " + "  ".join(row))

    print()


def describe_resource_events(
    env: WarehouseEnv,
    before: dict[str, torch.Tensor],
    after: dict[str, torch.Tensor],
) -> list[str]:
    events = []

    old_status = before["resource_status"]
    new_status = after["resource_status"]

    old_carrier = before["resource_carrier"]
    new_carrier = after["resource_carrier"]

    old_owner = before["resource_owner"]
    new_owner = after["resource_owner"]

    old_supporter = before["resource_supporter"]
    new_supporter = after["resource_supporter"]

    resource_types = after["resource_types"]

    for resource_id in range(env.num_resources):
        old = int(old_status[resource_id].item())
        new = int(new_status[resource_id].item())

        resource_type = int(resource_types[resource_id].item())
        type_name = (
            "STANDARD"
            if resource_type == WarehouseEnv.STANDARD
            else "HEAVY"
        )

        if old != new:
            events.append(
                f"Resource {resource_id} ({type_name}): "
                f"{STATUS_NAMES[old]} -> {STATUS_NAMES[new]}"
            )

        old_carrier_id = int(old_carrier[resource_id].item())
        new_carrier_id = int(new_carrier[resource_id].item())

        if old_carrier_id != new_carrier_id and new_carrier_id >= 0:
            events.append(
                f"Resource {resource_id}: "
                f"carrier = Agent {new_carrier_id}"
            )

        old_owner_id = int(old_owner[resource_id].item())
        new_owner_id = int(new_owner[resource_id].item())

        if old_owner_id != new_owner_id and new_owner_id >= 0:
            events.append(
                f"Resource {resource_id}: "
                f"reservation owner = Agent {new_owner_id}"
            )

        old_supporter_id = int(old_supporter[resource_id].item())
        new_supporter_id = int(new_supporter[resource_id].item())

        if old_supporter_id != new_supporter_id:
            if new_supporter_id >= 0:
                events.append(
                    f"Resource {resource_id}: "
                    f"supporter = Agent {new_supporter_id}"
                )
            elif old_supporter_id >= 0:
                events.append(
                    f"Resource {resource_id}: supporter released"
                )

    return events


def print_agent_states(
    positions: list[tuple[int, int]],
    actions: torch.Tensor,
    probabilities: torch.Tensor,
    carrying: torch.Tensor,
    resource_types: torch.Tensor,
) -> None:
    for agent_id in range(len(positions)):
        x, y = positions[agent_id]

        action_id = int(actions[agent_id].item())
        action_name = ACTION_NAMES[action_id]

        probability = float(
            probabilities[agent_id, action_id].item()
        )

        carried_resource = int(carrying[agent_id].item())
        carrying_label = describe_carrying(
            carried_resource,
            resource_types,
        )

        print(
            f"  Agent {agent_id} | "
            f"pos=({x:2d},{y:2d}) | "
            f"action={action_name:8s} | "
            f"P(action)={probability:.3f} | "
            f"carrying={carrying_label}"
        )


def inspect_episode(
    env: WarehouseEnv,
    actor: SharedActor,
    stochastic: bool,
    grid_every: int,
) -> None:
    current_td = env.reset()

    initial_positions = get_positions(current_td)

    print()
    print("=" * 90)
    print("WAREHOUSE MARL - SINGLE EPISODE INSPECTION")
    print("=" * 90)
    print(f"Mode: {'stochastic' if stochastic else 'deterministic'}")
    print(f"Max steps: {env.max_steps}")
    print(f"Initial positions: {initial_positions}")

    print_grid(env, current_td, "INITIAL STATE")

    episode_return = 0.0
    completed = False
    truncated = False

    for step in range(1, env.max_steps + 1):
        before = snapshot(current_td)
        previous_positions = get_positions(current_td)

        # Decentralized execution:
        # the actor receives only local observations.
        actor_input = TensorDict(
            {
                "observation": current_td.get("observation"),
            },
            batch_size=env.batch_size,
            device=env.device,
        )

        with torch.no_grad():
            policy_td = actor(
                actor_input,
                deterministic=not stochastic,
            )

        actions = policy_td.get("action")
        logits = policy_td.get("action_logits")

        probabilities = torch.softmax(logits, dim=-1)

        # Environment receives the selected joint action.
        step_input = current_td.clone()
        step_input.set("action", actions)

        step_out = env.step(step_input)
        next_td = get_next_tensordict(step_out)

        after = snapshot(next_td)

        current_positions = get_positions(next_td)

        reward = next_td.get("reward").reshape(-1)[0]
        reward_value = float(reward.item())
        episode_return += reward_value

        done = bool(next_td.get("done").any().item())
        terminated = bool(
            next_td.get("terminated").any().item()
        )
        truncated_step = bool(
            next_td.get("truncated").any().item()
        )

        events = describe_resource_events(
            env=env,
            before=before,
            after=after,
        )

        carrying = after["carrying"]
        resource_types = after["resource_types"]

        print()
        print("-" * 90)
        print(
            f"STEP {step:03d} | "
            f"reward={reward_value:+.2f} | "
            f"episode_return={episode_return:+.2f}"
        )

        print_agent_states(
            positions=current_positions,
            actions=actions,
            probabilities=probabilities,
            carrying=carrying,
            resource_types=resource_types,
        )

        for agent_id in range(env.num_agents):
            if previous_positions[agent_id] != current_positions[agent_id]:
                print(
                    f"  Movement Agent {agent_id}: "
                    f"{previous_positions[agent_id]} -> "
                    f"{current_positions[agent_id]}"
                )

        if events:
            print("  RESOURCE EVENTS:")
            for event in events:
                print(f"    - {event}")

        if step % grid_every == 0 if grid_every > 0 else False:
            print_grid(env, next_td, f"STEP {step}")

        elif events:
            print_grid(env, next_td, f"STEP {step} - RESOURCE EVENT")

        if done:
            completed = terminated
            truncated = truncated_step

            print()
            print("=" * 90)
            print("EPISODE FINISHED")
            print(f"Termination: {completed}")
            print(f"Truncation:  {truncated}")
            print(f"Steps:       {step}")
            print(f"Return:      {episode_return:.3f}")
            print("=" * 90)

            break

        current_td = build_current_tensordict(
            env=env,
            next_td=next_td,
            fallback_td=current_td,
        )

    # Final resource state.
    final_state = snapshot(next_td)

    print()
    print("FINAL RESOURCE STATUS")

    for resource_id in range(env.num_resources):
        resource_type = int(
            final_state["resource_types"][resource_id].item()
        )

        type_name = (
            "STANDARD"
            if resource_type == WarehouseEnv.STANDARD
            else "HEAVY"
        )

        status = int(
            final_state["resource_status"][resource_id].item()
        )

        carrier = int(
            final_state["resource_carrier"][resource_id].item()
        )

        owner = int(
            final_state["resource_owner"][resource_id].item()
        )

        supporter = int(
            final_state["resource_supporter"][resource_id].item()
        )

        age = int(
            final_state["reservation_age"][resource_id].item()
        )

        print(
            f"  Resource {resource_id} ({type_name}): "
            f"{STATUS_NAMES[status]} | "
            f"carrier={carrier} | owner={owner} | "
            f"supporter={supporter} | reservation_age={age}"
        )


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

    saved_environment_config = saved_config.get("environment", {})
    if not isinstance(saved_environment_config, dict):
        saved_environment_config = {}

    def saved_value(name: str, default):
        return saved_config.get(
            name,
            saved_environment_config.get(name, default),
        )

    include_goal_features = (
        args.include_goal_features
        if args.include_goal_features is not None
        else saved_value("include_goal_features", False)
    )
    progress_reward_scale = (
        args.progress_reward_scale
        if args.progress_reward_scale is not None
        else saved_value("progress_reward_scale", 0.0)
    )
    progress_shaping_gamma = (
        args.gamma
        if args.gamma is not None
        else saved_value("gamma", 0.99)
    )
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else saved_value("max_steps", 200)
    )
    reservation_timeout = (
        args.reservation_timeout
        if args.reservation_timeout is not None
        else saved_value("reservation_timeout", 25)
    )

    saved_network_config = saved_config.get("network", {})
    if not isinstance(saved_network_config, dict):
        saved_network_config = {}
    hidden_dim = (
        args.hidden_dim
        if args.hidden_dim is not None
        else saved_config.get(
            "hidden_dim",
            saved_network_config.get("hidden_dim", 128),
        )
    )

    env = WarehouseEnv(
        grid_size=15,
        num_agents=4,
        max_steps=max_steps,
        reservation_timeout=reservation_timeout,
        include_goal_features=include_goal_features,
        progress_reward_scale=progress_reward_scale,
        progress_shaping_gamma=progress_shaping_gamma,
        device=device,
    )

    set_seeds(args.seed, env)

    obs_dim = env.observation_spec["observation"].shape[-1]
    num_actions = env.action_spec.n

    actor = SharedActor(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dims=(hidden_dim, hidden_dim),
    ).to(device)

    checkpoint = load_checkpoint(
        path=args.checkpoint,
        actor=actor,
        critic=None,
        mappo=None,
        map_location=device,
    )

    actor.eval()

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Checkpoint update: {checkpoint.get('update', 'N/A')}")
    print(f"Seed: {args.seed}")
    print(f"Observation dimension: {obs_dim}")
    print(f"Goal features: {include_goal_features}")
    print(f"Progress reward scale: {progress_reward_scale}")
    print(f"Progress shaping gamma: {progress_shaping_gamma}")
    print(f"Max steps: {max_steps}")
    print(f"Reservation timeout: {reservation_timeout}")

    inspect_episode(
        env=env,
        actor=actor,
        stochastic=args.stochastic,
        grid_every=args.grid_every,
    )


if __name__ == "__main__":
    main()
