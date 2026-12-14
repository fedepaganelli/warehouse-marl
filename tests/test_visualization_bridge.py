from __future__ import annotations

import json

import pytest
import torch

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.bridge.visualization import WarehouseVisualizationRunner
from warehouse_marl.environments.warehouse_env import WarehouseEnv


def make_runner(*, max_steps: int = 200) -> WarehouseVisualizationRunner:
    torch.manual_seed(7)
    env = WarehouseEnv(max_steps=max_steps)
    obs_dim = env.observation_spec["observation"].shape[-1]
    actor = SharedActor(obs_dim=obs_dim, hidden_dims=(16, 16))
    return WarehouseVisualizationRunner(env, actor, seed=123, deterministic=True)


def test_reset_state_has_four_robots_and_resources_and_is_json_serializable():
    runner = make_runner()
    state = runner.state()

    assert state["type"] == "state"
    assert state["protocol_version"] == 1
    assert state["step"] == 0
    assert len(state["robots"]) == 4
    assert len(state["resources"]) == 4
    for robot in state["robots"]:
        x, y = robot["position"]
        assert isinstance(x, int) and isinstance(y, int)
        assert 0 <= x < state["grid_size"]
        assert 0 <= y < state["grid_size"]
        assert robot["last_action"] is None
    assert {resource["type"] for resource in state["resources"]} == {
        "standard",
        "heavy",
    }
    assert {resource["status"] for resource in state["resources"]} == {"available"}
    assert {resource["collaboration_status"] for resource in state["resources"]} == {
        "none"
    }
    json.dumps(state)


def test_single_step_advances_once_records_actions_and_team_return():
    runner = make_runner()
    state = runner.step()

    assert state["step"] == 1
    assert len(runner.last_actions) == 4
    assert all(action is not None and 0 <= action < 6 for action in runner.last_actions)
    for robot in state["robots"]:
        action = robot["last_action"]
        assert action is not None
        assert action["id"] in range(6)
        assert action["name"] in {"NOOP", "UP", "DOWN", "LEFT", "RIGHT", "INTERACT"}
    assert state["episode_return"] == pytest.approx(state["team_reward"])


def test_reset_clears_step_actions_and_episode_return_and_uses_next_seed():
    runner = make_runner()
    previous_episode_id = runner.episode_id
    runner.step()
    state = runner.reset()

    assert state["episode_id"] == previous_episode_id + 1
    assert state["step"] == 0
    assert state["team_reward"] == 0.0
    assert state["episode_return"] == 0.0
    assert all(robot["last_action"] is None for robot in state["robots"])


def test_step_after_terminal_horizon_is_rejected():
    runner = make_runner(max_steps=1)
    final_state = runner.step()

    assert final_state["terminated"] is True
    assert final_state["truncated"] is False
    assert final_state["done"] is True
    with pytest.raises(RuntimeError, match="reset before stepping"):
        runner.step()
