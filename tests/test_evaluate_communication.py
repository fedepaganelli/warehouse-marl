from __future__ import annotations

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor
from warehouse_marl.algorithms.communication_critic import CommunicationCentralizedCritic
from warehouse_marl.algorithms.communication_mappo import CommunicationMAPPO
from warehouse_marl.communication.channel import DiscreteBroadcastChannel
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.communication_checkpoint import save_communication_checkpoint
from scripts.evaluate_communication import (
    aggregate_seed_rows,
    empirical_entropy,
    evaluate_episode,
    load_evaluation_system,
    summarize_seed,
)


def build_checkpoint(path, *, max_steps=200):
    env = WarehouseEnv(
        max_steps=max_steps,
        include_goal_features=False,
        progress_reward_scale=0.1,
    )
    actor = SharedCommunicationActor(hidden_dims=(16, 16))
    critic = CommunicationCentralizedCritic(hidden_dims=(16, 16))
    channel = DiscreteBroadcastChannel()
    trainer = CommunicationMAPPO(actor, critic, ppo_epochs=1, mini_batch_size=2)
    config = {
        "environment": {
            "grid_size": 15,
            "num_agents": 4,
            "max_steps": 200,
            "reservation_timeout": 25,
            "include_goal_features": False,
            "progress_reward_scale": 0.1,
        },
        "communication": {
            "vocab_size": 8,
            "sentinel_id": 8,
            "embedding_dim": 8,
            "message_delay": 1,
        },
        "mappo": {"gamma": 0.99},
    }
    save_communication_checkpoint(
        path,
        actor=actor,
        critic=critic,
        mappo=trainer,
        channel=channel,
        update=0,
        seed=42,
        config=config,
        env=env,
        current_td=env.reset(),
        episode_return=0,
        episode_length=0,
        recent_episodes=[],
    )


def test_evaluator_checkpoint_model_type_guard(tmp_path):
    bad_checkpoint = tmp_path / "not_communication.pt"
    torch.save({"model_type": "mappo_no_comm"}, bad_checkpoint)
    with pytest.raises(ValueError, match="model_type='communication_mappo'"):
        load_evaluation_system(bad_checkpoint)


def test_evaluator_reconstructs_communication_actor_and_protocol(tmp_path):
    checkpoint_path = tmp_path / "communication.pt"
    build_checkpoint(checkpoint_path)
    checkpoint, env, actor, channel = load_evaluation_system(checkpoint_path)
    assert checkpoint["model_type"] == "communication_mappo"
    assert actor.obs_dim == env.local_obs_dim == 60
    assert actor.vocab_size == 8
    assert torch.all(channel.get_mailbox() == 8)


def test_deterministic_and_stochastic_actor_inference():
    torch.manual_seed(201)
    actor = SharedCommunicationActor(hidden_dims=(16, 16))
    observation = torch.randn(4, 60)
    mailbox = torch.full((4, 4), 8, dtype=torch.int64)
    td = TensorDict(
        {"observation": observation, "received_messages": mailbox},
        batch_size=(4,),
    )
    deterministic = actor(td.clone(), deterministic=True)
    action_logits, message_logits = actor.get_logits(observation, mailbox)
    assert torch.equal(deterministic.get("action"), action_logits.argmax(-1))
    assert torch.equal(deterministic.get("message"), message_logits.argmax(-1))
    stochastic = actor(td.clone(), deterministic=False)
    assert stochastic.get("action").shape == (4,)
    assert stochastic.get("message").shape == (4,)
    assert torch.all((stochastic.get("action") >= 0) & (stochastic.get("action") < 6))
    assert torch.all((stochastic.get("message") >= 0) & (stochastic.get("message") < 8))


def test_episode_mailbox_resets_and_messages_arrive_one_step_later():
    torch.manual_seed(202)
    env = WarehouseEnv(max_steps=3, progress_reward_scale=0.1)
    actor = SharedCommunicationActor(hidden_dims=(16, 16))
    channel = DiscreteBroadcastChannel()
    result = evaluate_episode(env, actor, channel, deterministic=False, capture_trace=True)
    trace = result["received_mailbox_trace"]
    sent = result["sent_message_trace"]
    assert torch.all(torch.tensor(trace[0]) == 8)
    expected_next = DiscreteBroadcastChannel().deliver(sent[0])
    torch.testing.assert_close(torch.tensor(trace[1]), expected_next)
    assert result["truncated"] == 1
    assert result["terminated"] == 0

    next_episode = evaluate_episode(env, actor, channel, deterministic=True, capture_trace=True)
    assert torch.all(torch.tensor(next_episode["received_mailbox_trace"][0]) == 8)


class MissionCompletesOnFirstActionEnv(WarehouseEnv):
    def _reset(self, tensordict=None):
        td = super()._reset(tensordict)
        self._resource_status[:3] = self.DELIVERED
        self._resource_status[3] = self.CARRIED
        self._resource_carrier[:3] = -1
        self._resource_owner[:3] = -1
        self._resource_supporter[:3] = -1
        self._resource_carrier[3] = 0
        self._resource_owner[3] = 0
        self._resource_supporter[3] = -1
        self._carrying.fill_(-1)
        self._carrying[0] = 3
        self._positions[0] = self._delivery_station
        observation, global_state = self._get_observations()
        td.set("observation", observation)
        td.set("global_state", global_state)
        for key, value in self._get_state_fields().items():
            td.set(key, value)
        return td


def test_episode_handles_true_termination():
    torch.manual_seed(203)
    env = MissionCompletesOnFirstActionEnv(max_steps=5, progress_reward_scale=0.1)
    actor = SharedCommunicationActor(hidden_dims=(16, 16))
    with torch.no_grad():
        actor.action_head.weight.zero_()
        actor.action_head.bias.fill_(-10)
        actor.action_head.bias[WarehouseEnv.INTERACT] = 10
    result = evaluate_episode(env, actor, DiscreteBroadcastChannel(), deterministic=True)
    assert result["completed"] == 1
    assert result["terminated"] == 1
    assert result["truncated"] == 0
    assert result["episode_length"] == 1


def test_metrics_and_symbol_diagnostics_aggregate_consistently():
    counts_a = np.zeros((4, 8), dtype=np.int64)
    counts_b = np.zeros((4, 8), dtype=np.int64)
    counts_a[:, 0] = 1
    counts_b[:, 1] = 1
    assert empirical_entropy(np.array([2, 2, 0, 0, 0, 0, 0, 0])) == pytest.approx(1.0)
    rows = [
        {"completed": 1, "episode_return": 2.0, "episode_length": 4, "standard_deliveries": 1,
         "heavy_deliveries": 0, "total_deliveries": 1, "blocked_moves": 2,
         "wasted_interact_agent_steps": 3, "ineffective_interactions": 3, "noop_agent_steps": 4,
         "unproductive_agent_steps": 9, "message_entropy_bits": 0.0,
         "distinct_symbols": 1, "symbol_counts": counts_a,
         **{f"message_entropy_agent_{i}": 0.0 for i in range(4)}},
        {"completed": 0, "episode_return": 4.0, "episode_length": 6, "standard_deliveries": 0,
         "heavy_deliveries": 1, "total_deliveries": 1, "blocked_moves": 4,
         "wasted_interact_agent_steps": 1, "ineffective_interactions": 1, "noop_agent_steps": 2,
         "unproductive_agent_steps": 7, "message_entropy_bits": 0.0,
         "distinct_symbols": 1, "symbol_counts": counts_b,
         **{f"message_entropy_agent_{i}": 0.0 for i in range(4)}},
    ]
    seed_row = summarize_seed("stochastic", 123, rows)
    assert seed_row["completion_rate_pct"] == 50
    assert seed_row["total_deliveries"] == 1
    assert seed_row["symbol_0_frequency"] == pytest.approx(0.5)
    assert seed_row["symbol_1_frequency"] == pytest.approx(0.5)
    assert seed_row["distinct_symbols_used"] == 2
    for agent_id in range(4):
        assert seed_row[f"agent_{agent_id}_symbol_0_frequency"] == pytest.approx(0.5)
        assert seed_row[f"agent_{agent_id}_symbol_1_frequency"] == pytest.approx(0.5)
    aggregate = aggregate_seed_rows([seed_row, {**seed_row, "seed": 124, "episode_return": 5.0}])
    assert aggregate["completion_rate_pct"] == (50.0, 0.0)
    assert aggregate["episode_return"][0] == pytest.approx(4.0)
