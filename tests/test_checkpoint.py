
import random

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.critic import CentralizedCritic
from warehouse_marl.algorithms.mappo import MAPPO
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.checkpoint import (
    capture_rng_state,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint,
)
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train import collect_rollout

def test_episode_statistics_persist_across_rollouts():
    env = WarehouseEnv(max_steps=2)
    env.set_seed(42)

    actor = SharedActor(
        obs_dim=env.local_obs_dim,
        num_actions=6,
        hidden_dims=(32, 32),
    )

    current_td = env.reset()

    episode_return = 0.0
    episode_length = 0

    # First rollout: episode is still running.
    (
        rollout_1,
        current_td,
        finished_1,
        episode_return,
        episode_length,
    ) = collect_rollout(
        env=env,
        actor=actor,
        current_td=current_td,
        rollout_steps=1,
        episode_return=episode_return,
        episode_length=episode_length,
    )

    assert rollout_1.shape[0] == 1
    assert finished_1 == []
    assert episode_length == 1

    # Second rollout: the finite task horizon is terminal, but incomplete.
    (
        rollout_2,
        current_td,
        finished_2,
        episode_return,
        episode_length,
    ) = collect_rollout(
        env=env,
        actor=actor,
        current_td=current_td,
        rollout_steps=1,
        episode_return=episode_return,
        episode_length=episode_length,
    )

    assert rollout_2.shape[0] == 1
    assert len(finished_2) == 1

    assert finished_2[0]["length"] == 2.0
    assert finished_2[0]["completed"] == 0.0

    # Accumulators must be reset only after episode termination.
    assert episode_return == 0.0
    assert episode_length == 0


def _build_components():
    env = WarehouseEnv()
    actor = SharedActor(
        obs_dim=env.local_obs_dim,
        num_actions=6,
        hidden_dims=(32, 32),
    )
    critic = CentralizedCritic(
        state_dim=env.global_state_dim,
        hidden_dims=(32, 32),
    )
    mappo = MAPPO(
        actor=actor,
        critic=critic,
        ppo_epochs=1,
        mini_batch_size=4,
    )
    return env, actor, critic, mappo


def _initialize_optimizer_state(mappo: MAPPO):
    actor_loss = sum(
        parameter.square().mean()
        for parameter in mappo.actor.parameters()
    )
    critic_loss = sum(
        parameter.square().mean()
        for parameter in mappo.critic.parameters()
    )

    mappo.actor_optimizer.zero_grad()
    actor_loss.backward()
    mappo.actor_optimizer.step()

    mappo.critic_optimizer.zero_grad()
    critic_loss.backward()
    mappo.critic_optimizer.step()


def _assert_model_parameters_equal(model_a, model_b):
    for parameter_a, parameter_b in zip(
        model_a.parameters(),
        model_b.parameters(),
    ):
        torch.testing.assert_close(parameter_a, parameter_b)


def _assert_optimizer_states_equal(optimizer_a, optimizer_b):
    state_a = optimizer_a.state_dict()
    state_b = optimizer_b.state_dict()

    assert state_a["param_groups"] == state_b["param_groups"]
    assert state_a["state"].keys() == state_b["state"].keys()

    for parameter_id in state_a["state"]:
        parameter_state_a = state_a["state"][parameter_id]
        parameter_state_b = state_b["state"][parameter_id]

        assert parameter_state_a.keys() == parameter_state_b.keys()

        for key, value_a in parameter_state_a.items():
            value_b = parameter_state_b[key]

            if isinstance(value_a, torch.Tensor):
                torch.testing.assert_close(value_a, value_b)
            else:
                assert value_a == value_b

def test_global_rng_state_is_restored():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)

    rng_state = capture_rng_state()

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(5)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    restore_rng_state(rng_state)

    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    torch.testing.assert_close(torch.rand(5), expected_torch)


def test_checkpoint_restores_models_optimizers_and_training_state(tmp_path):
    env, actor, critic, mappo = _build_components()
    env.set_seed(42)
    current_td = env.reset()

    _initialize_optimizer_state(mappo)

    recent_episodes = [
        {
            "return": 12.5,
            "length": 80.0,
            "completed": 1.0,
        },
        {
            "return": 7.0,
            "length": 100.0,
            "completed": 0.0,
        },
    ]

    episode_return = 3.75
    episode_length = 17

    checkpoint_path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path=checkpoint_path,
        actor=actor,
        critic=critic,
        mappo=mappo,
        update=12,
        seed=42,
        env=env,
        current_td=current_td,
        recent_episodes=recent_episodes,
        episode_return=episode_return,
        episode_length=episode_length,
    )

    env_restored, actor_restored, critic_restored, mappo_restored = (
        _build_components()
    )

    payload = load_checkpoint(
        path=checkpoint_path,
        actor=actor_restored,
        critic=critic_restored,
        mappo=mappo_restored,
    )

    env_restored.load_state_dict(payload["environment_state"])

    restored_td = TensorDict(
        payload["current_tensordict"],
        batch_size=env_restored.batch_size,
        device=env_restored.device,
    )

    assert payload["checkpoint_version"] == 3
    assert payload["update"] == 12
    assert payload["seed"] == 42

    assert payload["episode_return"] == episode_return
    assert payload["episode_length"] == episode_length
    assert payload["recent_episodes"] == recent_episodes

    _assert_model_parameters_equal(actor, actor_restored)
    _assert_model_parameters_equal(critic, critic_restored)

    _assert_optimizer_states_equal(
        mappo.actor_optimizer,
        mappo_restored.actor_optimizer,
    )
    _assert_optimizer_states_equal(
        mappo.critic_optimizer,
        mappo_restored.critic_optimizer,
    )

    for key in ("observation", "global_state"):
        torch.testing.assert_close(
            current_td.get(key),
            restored_td.get(key),
        )

    assert env._step_count == env_restored._step_count
    assert env._mission_completed == env_restored._mission_completed

    for attribute in (
        "_positions",
        "_resource_status",
        "_resource_carrier",
        "_resource_owner",
        "_resource_supporter",
        "_collab_status",
        "_reservation_age",
        "_carrying",
    ):
        torch.testing.assert_close(
            getattr(env, attribute),
            getattr(env_restored, attribute),
        )


def test_checkpoint_rejects_missing_file(tmp_path):
    _, actor, _, _ = _build_components()

    with pytest.raises(FileNotFoundError):
        load_checkpoint(
            path=tmp_path / "missing.pt",
            actor=actor,
        )


def test_checkpoint_rejects_negative_episode_length(tmp_path):
    env, actor, critic, mappo = _build_components()
    current_td = env.reset()

    with pytest.raises(ValueError, match="episode_length"):
        save_checkpoint(
            path=tmp_path / "invalid.pt",
            actor=actor,
            critic=critic,
            mappo=mappo,
            update=1,
            seed=42,
            env=env,
            current_td=current_td,
            episode_length=-1,
        )


def test_environment_rejects_legacy_resume_without_terminal_horizon_semantics():
    env = WarehouseEnv()
    env.reset()
    state = env.state_dict()
    state.pop("horizon_is_terminal")

    with pytest.raises(ValueError, match="horizon_is_terminal"):
        env.load_state_dict(state)
