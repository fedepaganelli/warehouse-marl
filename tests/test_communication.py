from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict
from torch.distributions import Categorical

from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor
from warehouse_marl.communication.channel import DiscreteBroadcastChannel


def test_channel_initial_mailbox_reset_and_defensive_copies():
    channel = DiscreteBroadcastChannel()

    initial_mailbox = channel.get_mailbox()
    assert initial_mailbox.shape == (4, 4)
    assert initial_mailbox.dtype == torch.int64
    assert torch.all(initial_mailbox == 8)

    initial_mailbox[0, 1] = 3
    assert torch.all(channel.get_mailbox() == 8)

    delivered = channel.deliver([0, 1, 2, 7])
    assert not torch.all(delivered == 8)
    delivered[0, 1] = 6
    assert channel.get_mailbox()[0, 1].item() == 1

    reset_mailbox = channel.reset()
    assert torch.all(reset_mailbox == 8)
    reset_mailbox[1, 0] = 5
    assert torch.all(channel.get_mailbox() == 8)


def test_channel_delivers_each_sender_to_every_other_receiver():
    channel = DiscreteBroadcastChannel()
    messages = torch.tensor([0, 1, 7, 3], dtype=torch.int64)

    next_mailbox = channel.deliver(messages)

    expected = torch.tensor(
        [
            [8, 1, 7, 3],
            [0, 8, 7, 3],
            [0, 1, 8, 3],
            [0, 1, 7, 8],
        ],
        dtype=torch.int64,
    )
    torch.testing.assert_close(next_mailbox, expected)
    torch.testing.assert_close(channel.get_mailbox(), expected)
    assert torch.all(torch.diagonal(next_mailbox) == 8)


def test_channel_delivery_is_visible_only_in_the_next_mailbox():
    channel = DiscreteBroadcastChannel()
    mailbox_for_t = channel.get_mailbox()
    assert torch.all(mailbox_for_t == 8)

    mailbox_for_t_plus_1 = channel.deliver([4, 3, 2, 1])

    # The mailbox snapshot already given to timestep t is unchanged.
    assert torch.all(mailbox_for_t == 8)
    assert mailbox_for_t_plus_1[0, 1].item() == 3
    assert channel.get_mailbox()[0, 1].item() == 3


@pytest.mark.parametrize(
    "messages",
    [
        [0, 1, 2],
        torch.zeros((4, 1), dtype=torch.int64),
    ],
)
def test_channel_rejects_wrong_message_dimensions(messages):
    channel = DiscreteBroadcastChannel()
    with pytest.raises(ValueError, match="shape|Expected"):
        channel.deliver(messages)


@pytest.mark.parametrize("messages", [[0, 1, 2, 8], [-1, 1, 2, 3]])
def test_channel_rejects_out_of_vocabulary_message_ids(messages):
    channel = DiscreteBroadcastChannel()
    with pytest.raises(ValueError, match="message IDs"):
        channel.deliver(messages)


def test_channel_rejects_non_integer_messages():
    channel = DiscreteBroadcastChannel()
    with pytest.raises(TypeError, match="integer"):
        channel.deliver(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    with pytest.raises(TypeError, match="integer"):
        channel.deliver([0, 1, 2, True])


@pytest.mark.parametrize("batch_size", [None, 3])
def test_communication_actor_output_shapes_and_valid_ids(batch_size):
    torch.manual_seed(17)
    actor = SharedCommunicationActor(hidden_dims=(32, 32))
    if batch_size is None:
        observation = torch.randn(4, 60)
        received_messages = torch.full((4, 4), 8, dtype=torch.int64)
        td_batch_size = (4,)
        leading_shape = ()
    else:
        observation = torch.randn(batch_size, 4, 60)
        received_messages = torch.full(
            (batch_size, 4, 4),
            8,
            dtype=torch.int64,
        )
        td_batch_size = (batch_size, 4)
        leading_shape = (batch_size,)

    output = actor(
        TensorDict(
            {
                "observation": observation,
                "received_messages": received_messages,
            },
            batch_size=td_batch_size,
        )
    )

    expected_agent_shape = (*leading_shape, 4)
    assert output.get("action").shape == expected_agent_shape
    assert output.get("message").shape == expected_agent_shape
    assert output.get("action_logits").shape == (*expected_agent_shape, 6)
    assert output.get("message_logits").shape == (*expected_agent_shape, 8)
    for key in (
        "action_log_prob",
        "message_log_prob",
        "joint_log_prob",
    ):
        assert output.get(key).shape == expected_agent_shape
    assert torch.all((output.get("action") >= 0) & (output.get("action") < 6))
    assert torch.all((output.get("message") >= 0) & (output.get("message") < 8))
    torch.testing.assert_close(
        output.get("joint_log_prob"),
        output.get("action_log_prob") + output.get("message_log_prob"),
    )


def test_communication_actor_deterministic_outputs_are_separate_argmaxes():
    torch.manual_seed(23)
    actor = SharedCommunicationActor(hidden_dims=(32, 32))
    observation = torch.randn(4, 60)
    received_messages = torch.full((4, 4), 8, dtype=torch.int64)
    td = TensorDict(
        {
            "observation": observation,
            "received_messages": received_messages,
        },
        batch_size=(4,),
    )

    output = actor(td, deterministic=True)

    assert torch.equal(
        output.get("action"),
        output.get("action_logits").argmax(dim=-1),
    )
    assert torch.equal(
        output.get("message"),
        output.get("message_logits").argmax(dim=-1),
    )


def test_communication_actor_sample_log_probs_and_evaluate_actions_match():
    torch.manual_seed(29)
    actor = SharedCommunicationActor(hidden_dims=(32, 32))
    observation = torch.randn(3, 4, 60)
    received_messages = torch.full((3, 4, 4), 8, dtype=torch.int64)
    received_messages[:, 0, 1] = torch.tensor([0, 1, 2])
    td = TensorDict(
        {
            "observation": observation,
            "received_messages": received_messages,
        },
        batch_size=(3, 4),
    )

    output = actor(td)
    action_dist = Categorical(logits=output.get("action_logits"))
    message_dist = Categorical(logits=output.get("message_logits"))
    expected_action_log_prob = action_dist.log_prob(output.get("action"))
    expected_message_log_prob = message_dist.log_prob(output.get("message"))

    torch.testing.assert_close(
        output.get("action_log_prob"),
        expected_action_log_prob,
    )
    torch.testing.assert_close(
        output.get("message_log_prob"),
        expected_message_log_prob,
    )
    torch.testing.assert_close(
        output.get("joint_log_prob"),
        expected_action_log_prob + expected_message_log_prob,
    )

    evaluated = actor.evaluate_actions(
        observation,
        received_messages,
        output.get("action"),
        output.get("message"),
    )
    for actual, expected in zip(
        evaluated,
        (
            output.get("action_log_prob"),
            output.get("message_log_prob"),
            output.get("joint_log_prob"),
            action_dist.entropy(),
            message_dist.entropy(),
        ),
    ):
        torch.testing.assert_close(actual, expected)


def test_communication_actor_gradients_reach_heads_and_real_embeddings():
    torch.manual_seed(31)
    actor = SharedCommunicationActor(hidden_dims=(32, 32))
    observation = torch.randn(4, 60)
    received_messages = torch.full((4, 4), 8, dtype=torch.int64)
    received_messages[0, 1] = 2
    received_messages[1, 0] = 5
    td = TensorDict(
        {
            "observation": observation,
            "received_messages": received_messages,
        },
        batch_size=(4,),
    )

    output = actor(td)
    evaluated = actor.evaluate_actions(
        observation,
        received_messages,
        output.get("action"),
        output.get("message"),
    )
    action_log_prob, message_log_prob, _, action_entropy, message_entropy = evaluated
    loss = -(
        action_log_prob
        + message_log_prob
        + 0.01 * action_entropy
        + 0.01 * message_entropy
    ).mean()
    loss.backward()

    assert actor.action_head.weight.grad is not None
    assert actor.action_head.weight.grad.norm().item() > 0.0
    assert actor.message_head.weight.grad is not None
    assert actor.message_head.weight.grad.norm().item() > 0.0
    embedding_grad = actor.message_embedding.weight.grad
    assert embedding_grad is not None
    assert embedding_grad[:8].norm().item() > 0.0
    torch.testing.assert_close(
        embedding_grad[actor.no_message_id],
        torch.zeros_like(embedding_grad[actor.no_message_id]),
    )


def test_communication_actor_rejects_invalid_shapes_and_self_messages():
    actor = SharedCommunicationActor(hidden_dims=(16, 16))
    observation = torch.zeros(4, 60)
    received_messages = torch.full((4, 4), 8, dtype=torch.int64)

    with pytest.raises(ValueError, match="received_messages must have shape"):
        actor.get_logits(observation, torch.full((4, 3), 8, dtype=torch.int64))

    received_messages[0, 0] = 1
    with pytest.raises(ValueError, match="diagonal"):
        actor.get_logits(observation, received_messages)
