from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Categorical


class SharedCommunicationActor(nn.Module):
    """Shared decentralized action and message policy for homogeneous agents.

    Inputs in the TensorDict:
        - ``observation``: ``(*batch_shape, num_agents, obs_dim)``
        - ``received_messages``: ``(*batch_shape, num_agents, num_agents)``

    Mailbox rows are receivers and columns are senders. ``vocab_size`` is
    reserved as the no-message sentinel; real message IDs are ``0`` through
    ``vocab_size - 1``. The actor has independent action and message
    categorical heads conditioned on the same encoded input.
    """

    def __init__(
        self,
        obs_dim: int = 60,
        num_agents: int = 4,
        num_actions: int = 6,
        vocab_size: int = 8,
        message_embedding_dim: int = 8,
        hidden_dims: tuple[int, ...] = (128, 128),
        activation: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        integer_args = {
            "obs_dim": obs_dim,
            "num_agents": num_agents,
            "num_actions": num_actions,
            "vocab_size": vocab_size,
            "message_embedding_dim": message_embedding_dim,
        }
        for name, value in integer_args.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")
        if not hidden_dims or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in hidden_dims
        ):
            raise ValueError("hidden_dims must contain positive integers.")

        self.obs_dim = obs_dim
        self.num_agents = num_agents
        self.num_actions = num_actions
        self.vocab_size = vocab_size
        self.no_message_id = vocab_size
        self.message_embedding_dim = message_embedding_dim
        self.hidden_dims = hidden_dims

        self.message_embedding = nn.Embedding(
            num_embeddings=vocab_size + 1,
            embedding_dim=message_embedding_dim,
            padding_idx=self.no_message_id,
        )

        layers: list[nn.Module] = []
        in_dim = obs_dim + num_agents * message_embedding_dim
        for hidden_dim in hidden_dims:
            linear = nn.Linear(in_dim, hidden_dim)
            gain = (
                nn.init.calculate_gain("tanh")
                if activation is nn.Tanh
                else 1.0
            )
            nn.init.orthogonal_(linear.weight, gain=gain)
            nn.init.zeros_(linear.bias)
            layers.extend((linear, activation()))
            in_dim = hidden_dim
        self.feature_extractor = nn.Sequential(*layers)

        self.action_head = nn.Linear(in_dim, num_actions)
        self.message_head = nn.Linear(in_dim, vocab_size)
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        nn.init.zeros_(self.action_head.bias)
        nn.init.orthogonal_(self.message_head.weight, gain=0.01)
        nn.init.zeros_(self.message_head.bias)

    def _encode(
        self,
        observation: torch.Tensor,
        received_messages: torch.Tensor,
    ) -> torch.Tensor:
        if observation.ndim < 2 or observation.shape[-2:] != (
            self.num_agents,
            self.obs_dim,
        ):
            raise ValueError(
                "observation must have shape "
                f"(*batch_shape, {self.num_agents}, {self.obs_dim}); "
                f"received {tuple(observation.shape)}."
            )

        expected_mailbox_shape = (
            *observation.shape[:-2],
            self.num_agents,
            self.num_agents,
        )
        if tuple(received_messages.shape) != expected_mailbox_shape:
            raise ValueError(
                "received_messages must have shape "
                f"{expected_mailbox_shape}; received "
                f"{tuple(received_messages.shape)}."
            )
        if received_messages.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise TypeError("received_messages must use an integer dtype.")

        messages = received_messages.to(dtype=torch.int64)
        if torch.any(
            (messages < 0) | (messages > self.no_message_id)
        ):
            raise ValueError(
                f"received message IDs must be in [0, {self.no_message_id}]."
            )
        if torch.any(
            torch.diagonal(messages, dim1=-2, dim2=-1)
            != self.no_message_id
        ):
            raise ValueError(
                "The received_messages diagonal must contain the no-message sentinel."
            )

        embedded_messages = self.message_embedding(messages)
        embedded_messages = embedded_messages.reshape(
            *embedded_messages.shape[:-3],
            self.num_agents,
            self.num_agents * self.message_embedding_dim,
        )
        features = torch.cat(
            [observation.to(dtype=torch.float32), embedded_messages],
            dim=-1,
        )
        return self.feature_extractor(features)

    def get_logits(
        self,
        observation: torch.Tensor,
        received_messages: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return action logits ``(..., agents, actions)`` and message logits."""
        features = self._encode(observation, received_messages)
        return self.action_head(features), self.message_head(features)

    def get_distributions(
        self,
        observation: torch.Tensor,
        received_messages: torch.Tensor,
    ) -> tuple[Categorical, Categorical]:
        """Return the conditionally independent action and message policies."""
        action_logits, message_logits = self.get_logits(
            observation,
            received_messages,
        )
        return Categorical(logits=action_logits), Categorical(
            logits=message_logits
        )

    def forward(
        self,
        tensordict: TensorDict,
        deterministic: bool = False,
    ) -> TensorDict:
        observation = tensordict.get("observation")
        received_messages = tensordict.get("received_messages")
        action_dist, message_dist = self.get_distributions(
            observation,
            received_messages,
        )

        if deterministic:
            action = torch.argmax(action_dist.probs, dim=-1)
            message = torch.argmax(message_dist.probs, dim=-1)
        else:
            action = action_dist.sample()
            message = message_dist.sample()

        action = action.to(dtype=torch.int64)
        message = message.to(dtype=torch.int64)
        action_log_prob = action_dist.log_prob(action).to(torch.float32)
        message_log_prob = message_dist.log_prob(message).to(torch.float32)

        tensordict.set("action", action)
        tensordict.set("message", message)
        tensordict.set(
            "action_logits",
            action_dist.logits.to(dtype=torch.float32),
        )
        tensordict.set(
            "message_logits",
            message_dist.logits.to(dtype=torch.float32),
        )
        tensordict.set("action_log_prob", action_log_prob)
        tensordict.set("message_log_prob", message_log_prob)
        tensordict.set(
            "joint_log_prob",
            action_log_prob + message_log_prob,
        )
        return tensordict

    def evaluate_actions(
        self,
        observation: torch.Tensor,
        received_messages: torch.Tensor,
        actions: torch.Tensor,
        messages: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Recompute action/message likelihoods and entropies.

        Returns, in order: action log-probability, message log-probability,
        joint log-probability, action entropy, and message entropy. Each
        tensor has shape ``(*batch_shape, num_agents)``.
        """
        action_dist, message_dist = self.get_distributions(
            observation,
            received_messages,
        )
        expected_shape = action_dist.batch_shape
        if tuple(actions.shape) != tuple(expected_shape):
            raise ValueError(
                f"actions must have shape {tuple(expected_shape)}; "
                f"received {tuple(actions.shape)}."
            )
        if tuple(messages.shape) != tuple(expected_shape):
            raise ValueError(
                f"messages must have shape {tuple(expected_shape)}; "
                f"received {tuple(messages.shape)}."
            )

        actions = actions.to(dtype=torch.int64)
        messages = messages.to(dtype=torch.int64)
        action_log_prob = action_dist.log_prob(actions).to(torch.float32)
        message_log_prob = message_dist.log_prob(messages).to(torch.float32)
        joint_log_prob = action_log_prob + message_log_prob
        action_entropy = action_dist.entropy().to(torch.float32)
        message_entropy = message_dist.entropy().to(torch.float32)
        return (
            action_log_prob,
            message_log_prob,
            joint_log_prob,
            action_entropy,
            message_entropy,
        )
