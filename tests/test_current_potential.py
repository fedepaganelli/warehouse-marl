from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict

from warehouse_marl.environments.warehouse_env import WarehouseEnv


def _step(env: WarehouseEnv, actions: list[int]) -> TensorDict:
    output = env.step(
        TensorDict({"action": torch.tensor(actions, dtype=torch.int64)}, batch_size=[])
    )
    next_td = output.get("next", default=None)
    return next_td if isinstance(next_td, TensorDict) else output


def test_current_potential_is_state_only_and_zero_at_terminal_horizon():
    env = WarehouseEnv(max_steps=1, progress_reward_scale=0.1)
    env.reset()
    before = env._progress_potential().clone()
    torch.testing.assert_close(env._progress_potential(), before)

    next_td = _step(env, [env.NOOP] * env.num_agents)
    assert bool(next_td.get("terminated").item())
    assert not bool(next_td.get("truncated").item())
    expected = -0.01 - env.progress_reward_scale * float(before.item())
    torch.testing.assert_close(
        next_td.get("reward"),
        torch.full((env.num_agents, 1), expected),
    )
    torch.testing.assert_close(
        env._progress_potential(), torch.zeros((), dtype=torch.float32)
    )


def test_discounted_pbrs_return_telescopes_with_zero_terminal_potential():
    gamma = 0.99
    beta = 0.1
    potentials = [-12.0, -8.0, -3.0, 0.0]
    shaping_return = sum(
        gamma**t * beta * (gamma * potentials[t + 1] - potentials[t])
        for t in range(len(potentials) - 1)
    )
    assert shaping_return == pytest.approx(-beta * potentials[0])
