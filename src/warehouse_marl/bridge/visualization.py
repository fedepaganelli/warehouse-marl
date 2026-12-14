from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.losses import extract_team_reward
from warehouse_marl.environments.warehouse_env import WarehouseEnv


PROTOCOL_VERSION = 1
ACTION_NAMES = ("NOOP", "UP", "DOWN", "LEFT", "RIGHT", "INTERACT")
RESOURCE_TYPE_NAMES = ("standard", "heavy")
RESOURCE_STATUS_NAMES = ("available", "reserved", "carried", "delivered")
COLLABORATION_STATUS_NAMES = ("none", "waiting_supporter", "supporter_ready")
ROLE_NAMES = ("free", "owner", "supporter", "carrier")


def _next_tensordict(step_output: TensorDict) -> TensorDict:
    next_td = step_output.get("next", default=None)
    return next_td if isinstance(next_td, TensorDict) else step_output


def _scalar(value: torch.Tensor) -> float:
    return float(value.detach().reshape(-1)[0].item())


def _optional_id(value: int) -> int | None:
    identifier = int(value)
    return identifier if identifier >= 0 else None


class WarehouseVisualizationRunner:
    """Runs one authoritative WarehouseEnv episode for a visualization client."""

    def __init__(
        self,
        env: WarehouseEnv,
        actor: SharedActor,
        *,
        seed: int = 123,
        deterministic: bool = True,
    ) -> None:
        self.env = env
        self.actor = actor
        self.actor.eval()
        self.initial_seed = int(seed)
        self.deterministic = bool(deterministic)
        self.episode_id = -1
        self.next_episode_seed = self.initial_seed
        self.current_td: TensorDict
        self.step_count = 0
        self.team_reward = 0.0
        self.episode_return = 0.0
        self.terminated = False
        self.truncated = False
        self.done = False
        self.last_actions: list[int | None] = [None] * self.env.num_agents
        self.reset(seed=self.initial_seed)

    def _seed_everything(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.env.set_seed(seed)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        episode_seed = self.next_episode_seed if seed is None else int(seed)
        self._seed_everything(episode_seed)
        self.next_episode_seed = episode_seed + 1
        self.current_td = self.env.reset()
        self.episode_id += 1
        self.step_count = 0
        self.team_reward = 0.0
        self.episode_return = 0.0
        self.terminated = False
        self.truncated = False
        self.done = False
        self.last_actions = [None] * self.env.num_agents
        return self.state()

    def step(self) -> dict[str, Any]:
        if self.done:
            raise RuntimeError("The episode is complete; reset before stepping again.")

        observation = self.current_td.get("observation")
        actor_input = TensorDict(
            {
                "observation": observation.detach().clone(),
                "action_mask": self.current_td.get("action_mask").detach().clone(),
            },
            batch_size=self.env.batch_size,
            device=self.env.device,
        )
        with torch.no_grad():
            policy_output = self.actor(
                actor_input,
                deterministic=self.deterministic,
            )
        actions = policy_output.get("action").detach().to(
            device=self.env.device,
            dtype=torch.int64,
        )
        action_ids = [int(action.item()) for action in actions]

        transition_input = self.current_td.clone()
        transition_input.set("action", actions)
        next_td = _next_tensordict(self.env.step(transition_input))

        reward = next_td.get("reward")
        self.team_reward = _scalar(extract_team_reward(reward))
        self.episode_return += self.team_reward
        self.step_count += 1
        self.last_actions = action_ids
        self.current_td = next_td
        self.terminated = bool(next_td.get("terminated").any().item())
        self.truncated = bool(next_td.get("truncated").any().item())
        self.done = bool(next_td.get("done").any().item())
        return self.state()

    def state(self) -> dict[str, Any]:
        observation = self.current_td.get("observation")
        coords = torch.round((observation[:, :2] + 1.0) * 0.5 * (self.env.grid_size - 1))
        positions = coords.to(dtype=torch.int64).cpu().tolist()

        robot_carrying = self.current_td.get("carrying").detach().cpu().tolist()
        observations = observation.detach().cpu()
        role_start = self.env.role_feature_start
        robots = [
            {
                "id": agent_id,
                "position": [int(position[0]), int(position[1])],
                "carrying_resource": (
                    int(robot_carrying[agent_id])
                    if int(robot_carrying[agent_id]) >= 0
                    else None
                ),
                "role": ROLE_NAMES[int(torch.argmax(observations[agent_id, role_start:role_start + 4]).item())],
                "last_action": (
                    None
                    if self.last_actions[agent_id] is None
                    else {
                        "id": self.last_actions[agent_id],
                        "name": ACTION_NAMES[self.last_actions[agent_id]],
                    }
                ),
            }
            for agent_id, position in enumerate(positions)
        ]

        obstacle_map = self.current_td.get("obstacle_map").detach().cpu()
        obstacle_yx = torch.nonzero(obstacle_map, as_tuple=False).tolist()
        obstacles = [[int(x), int(y)] for y, x in obstacle_yx]

        resource_positions = self.current_td.get("resource_positions").detach().cpu().tolist()
        resource_types = self.current_td.get("resource_types").detach().cpu().tolist()
        resource_statuses = self.current_td.get("resource_status").detach().cpu().tolist()
        carriers = self.current_td.get("resource_carrier").detach().cpu().tolist()
        owners = self.current_td.get("resource_owner").detach().cpu().tolist()
        supporters = self.current_td.get("resource_supporter").detach().cpu().tolist()
        collaboration = self.current_td.get("collab_status").detach().cpu().tolist()
        reservation_ages = self.current_td.get("reservation_age").detach().cpu().tolist()
        event_counts = {
            name: int(value)
            for name, value in zip(
                self.env.EVENT_NAMES,
                self.current_td.get("event_counts").detach().cpu().tolist(),
                strict=True,
            )
        }
        reward_components = self.current_td.get("reward_components").detach().cpu().tolist()
        resources = [
            {
                "id": resource_id,
                "position": [int(position[0]), int(position[1])],
                "type": RESOURCE_TYPE_NAMES[int(resource_types[resource_id])],
                "status": RESOURCE_STATUS_NAMES[int(resource_statuses[resource_id])],
                "carrier": _optional_id(carriers[resource_id]),
                "owner": _optional_id(owners[resource_id]),
                "supporter": _optional_id(supporters[resource_id]),
                "collaboration_status": COLLABORATION_STATUS_NAMES[
                    int(collaboration[resource_id])
                ],
                "reservation_age": int(reservation_ages[resource_id]),
            }
            for resource_id, position in enumerate(resource_positions)
        ]

        station = self.current_td.get("delivery_station").detach().cpu().tolist()
        return {
            "type": "state",
            "protocol_version": PROTOCOL_VERSION,
            "episode_id": int(self.episode_id),
            "step": int(self.step_count),
            "grid_size": int(self.env.grid_size),
            "obstacles": obstacles,
            "delivery_station": [int(station[0]), int(station[1])],
            "robots": robots,
            "resources": resources,
            "team_reward": float(self.team_reward),
            "reward_components": {
                "base_step": float(reward_components[0]),
                "events": float(reward_components[1]),
                "mission_completion": float(reward_components[2]),
                "pbrs": float(reward_components[3]),
            },
            "event_counts": event_counts,
            "episode_return": float(self.episode_return),
            "mission_completed": bool(self.env._mission_completed),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "done": bool(self.done),
        }
