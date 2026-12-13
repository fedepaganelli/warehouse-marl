from __future__ import annotations

import torch
from tensordict import TensorDict

from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor
from warehouse_marl.algorithms.communication_critic import CommunicationCentralizedCritic
from warehouse_marl.algorithms.communication_mappo import CommunicationMAPPO
from warehouse_marl.algorithms.communication_rollout import collect_communication_rollout
from warehouse_marl.communication.channel import DiscreteBroadcastChannel
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.communication_checkpoint import (
    load_communication_checkpoint,
    save_communication_checkpoint,
)


def build_system(*, max_steps: int = 5, ppo_epochs: int = 1):
    env = WarehouseEnv(
        max_steps=max_steps,
        include_goal_features=False,
        progress_reward_scale=0.1,
    )
    actor = SharedCommunicationActor(hidden_dims=(32, 32))
    critic = CommunicationCentralizedCritic(hidden_dims=(32, 32))
    channel = DiscreteBroadcastChannel()
    trainer = CommunicationMAPPO(
        actor,
        critic,
        ppo_epochs=ppo_epochs,
        mini_batch_size=2,
    )
    return env, actor, critic, channel, trainer


def collect(env, actor, channel, steps: int):
    current = env.reset()
    mailbox = channel.reset()
    return collect_communication_rollout(
        env, actor, channel, current, mailbox, steps
    )


def test_communication_critic_shapes_gradients_and_frozen_sentinel():
    torch.manual_seed(101)
    critic = CommunicationCentralizedCritic(hidden_dims=(32, 32))
    mailbox = torch.full((4, 4), 8, dtype=torch.int64)
    td = TensorDict(
        {"global_state": torch.randn(276), "received_messages": mailbox},
        batch_size=(),
    )
    output = critic(td)
    assert output.get("state_value").shape == (1,)

    batched_mailbox = mailbox.expand(3, 4, 4).clone()
    batched_mailbox[:, 0, 1] = torch.tensor([0, 1, 7])
    batched = critic(TensorDict(
        {"global_state": torch.randn(3, 276), "received_messages": batched_mailbox},
        batch_size=(3,),
    ))
    assert batched.get("state_value").shape == (3, 1)
    loss = batched.get("state_value").square().mean()
    loss.backward()
    grad = critic.message_embedding.weight.grad
    assert grad is not None and grad[:8].norm() > 0
    torch.testing.assert_close(grad[8], torch.zeros_like(grad[8]))
    assert critic.input_dim == 404


def test_rollout_stores_t_and_t_plus_one_mailboxes_and_resets_episodes():
    torch.manual_seed(102)
    env, actor, _, channel, _ = build_system(max_steps=1)
    rollout, _, _, completed, _, _, counts = collect(env, actor, channel, 2)
    assert rollout.get("observation").shape == (2, 4, 60)
    assert rollout.get("received_messages").shape == (2, 4, 4)
    assert rollout.get("next_received_messages").shape == (2, 4, 4)
    assert rollout.get("message").shape == (2, 4)
    assert torch.all(rollout.get("received_messages")[0] == 8)
    torch.testing.assert_close(
        rollout.get("next_received_messages")[0],
        DiscreteBroadcastChannel().deliver(rollout.get("message")[0]),
    )
    # The first transition ends its episode. Its terminal next mailbox remains
    # stored, while the next episode begins with an empty mailbox.
    assert torch.any(rollout.get("next_received_messages")[0] != 8)
    assert torch.all(rollout.get("received_messages")[1] == 8)
    assert len(completed) == 2
    assert counts.sum().item() == 8
    assert torch.all(torch.diagonal(rollout.get("received_messages"), dim1=-2, dim2=-1) == 8)


def test_rollout_preserves_mailbox_across_nonterminal_rollout_boundary():
    torch.manual_seed(103)
    env, actor, _, channel, _ = build_system(max_steps=20)
    rollout_1, current, mailbox, *_ = collect(env, actor, channel, 1)
    assert torch.equal(mailbox, rollout_1.get("next_received_messages")[-1])
    rollout_2, _, _, *_ = collect_communication_rollout(
        env, actor, channel, current, mailbox, 1
    )
    torch.testing.assert_close(
        rollout_2.get("received_messages")[0],
        rollout_1.get("next_received_messages")[-1],
    )


def test_gae_bootstrap_uses_explicit_next_mailbox():
    torch.manual_seed(104)
    env, actor, _, channel, trainer = build_system(max_steps=1)
    rollout, *_ = collect(env, actor, channel, 2)
    computed = trainer.compute_advantages(rollout)
    expected_next = trainer.critic(TensorDict(
        {
            "global_state": rollout.get("next_global_state"),
            "received_messages": rollout.get("next_received_messages"),
        },
        batch_size=(2,),
    )).get("state_value").squeeze(-1)
    torch.testing.assert_close(
        computed.get("old_state_value"),
        trainer.critic(rollout.clone()).get("state_value").squeeze(-1),
    )
    # First transition is truncated, so the existing GAE convention bootstraps
    # from that transition's final next mailbox/state.
    reward = computed.get("reward")
    value = computed.get("old_state_value")
    expected_adv = reward[:, 0, 0] + trainer.gamma * expected_next - value
    torch.testing.assert_close(computed.get("advantage"), expected_adv)


def test_joint_log_probability_update_separate_entropies_and_gradients():
    torch.manual_seed(105)
    env, actor, critic, channel, trainer = build_system(max_steps=10)
    rollout, *_ = collect(env, actor, channel, 4)
    torch.testing.assert_close(
        rollout.get("joint_log_prob"),
        rollout.get("action_log_prob") + rollout.get("message_log_prob"),
    )
    rollout = trainer.compute_advantages(rollout)
    metrics = trainer.update(rollout)
    assert "entropy/action" in metrics and "entropy/message" in metrics
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert actor.action_head.weight.grad is not None
    assert actor.message_head.weight.grad is not None
    assert actor.message_embedding.weight.grad is not None
    assert critic.value_head.weight.grad is not None


def test_communication_checkpoint_round_trip_and_model_type_guard(tmp_path):
    torch.manual_seed(106)
    env, actor, critic, channel, trainer = build_system(max_steps=10)
    current = env.reset()
    channel.deliver([1, 2, 3, 4])
    checkpoint = tmp_path / "communication.pt"
    save_communication_checkpoint(
        checkpoint,
        actor=actor,
        critic=critic,
        mappo=trainer,
        channel=channel,
        update=7,
        seed=42,
        config={"model_type": "communication_mappo"},
        env=env,
        current_td=current,
        episode_return=1.5,
        episode_length=3,
        recent_episodes=[],
    )

    env2, actor2, critic2, channel2, trainer2 = build_system(max_steps=10)
    payload = load_communication_checkpoint(
        checkpoint,
        actor=actor2,
        critic=critic2,
        mappo=trainer2,
        channel=channel2,
        env=env2,
    )
    assert payload["model_type"] == "communication_mappo"
    assert payload["update"] == 7
    assert torch.equal(channel.get_mailbox(), channel2.get_mailbox())
    assert torch.equal(
        payload["current_tensordict"]["observation"], current.get("observation")
    )

    payload["model_type"] = "mappo_no_comm"
    torch.save(payload, checkpoint)
    try:
        load_communication_checkpoint(
            checkpoint,
            actor=actor2,
            critic=critic2,
            mappo=trainer2,
            channel=channel2,
            env=env2,
        )
    except ValueError as exc:
        assert "Expected a 'communication_mappo'" in str(exc)
    else:
        raise AssertionError("Incompatible model checkpoint was accepted.")
