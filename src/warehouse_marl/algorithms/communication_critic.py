from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict


class CommunicationCentralizedCritic(nn.Module):
    """Centralized state-value critic conditioned on the current mailbox."""

    def __init__(
        self,
        state_dim: int = 276,
        num_agents: int = 4,
        vocab_size: int = 8,
        embedding_dim: int = 8,
        hidden_dims: tuple[int, ...] = (128, 128),
        activation: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        if min(state_dim, num_agents, vocab_size, embedding_dim) <= 0:
            raise ValueError("Critic dimensions and vocabulary must be positive.")
        if not hidden_dims or any(size <= 0 for size in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers.")

        self.state_dim = state_dim
        self.num_agents = num_agents
        self.vocab_size = vocab_size
        self.no_message_id = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dims = hidden_dims
        self.message_embedding = nn.Embedding(
            vocab_size + 1,
            embedding_dim,
            padding_idx=self.no_message_id,
        )

        layers: list[nn.Module] = []
        in_dim = state_dim + num_agents * num_agents * embedding_dim
        for size in hidden_dims:
            linear = nn.Linear(in_dim, size)
            nn.init.orthogonal_(
                linear.weight,
                gain=nn.init.calculate_gain("tanh") if activation is nn.Tanh else 1.0,
            )
            nn.init.zeros_(linear.bias)
            layers.extend((linear, activation()))
            in_dim = size
        self.feature_extractor = nn.Sequential(*layers)
        self.value_head = nn.Linear(in_dim, 1)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    @property
    def input_dim(self) -> int:
        return self.state_dim + self.num_agents**2 * self.embedding_dim

    def forward(self, tensordict: TensorDict) -> TensorDict:
        state = tensordict.get("global_state")
        messages = tensordict.get("received_messages")
        expected = (*state.shape[:-1], self.num_agents, self.num_agents)
        if state.shape[-1] != self.state_dim:
            raise ValueError(
                f"Expected global_state last dim {self.state_dim}, received {state.shape[-1]}"
            )
        if tuple(messages.shape) != expected:
            raise ValueError(
                f"received_messages must have shape {expected}, received {tuple(messages.shape)}"
            )
        if messages.dtype not in {
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
        }:
            raise TypeError("received_messages must use an integer dtype.")
        messages = messages.to(dtype=torch.int64)
        if torch.any((messages < 0) | (messages > self.no_message_id)):
            raise ValueError(f"message IDs must be in [0, {self.no_message_id}].")
        if torch.any(torch.diagonal(messages, dim1=-2, dim2=-1) != self.no_message_id):
            raise ValueError("The mailbox diagonal must contain the no-message sentinel.")

        embedded = self.message_embedding(messages).flatten(start_dim=-3)
        critic_input = torch.cat((state.to(torch.float32), embedded), dim=-1)
        value = self.value_head(self.feature_extractor(critic_input))
        tensordict.set("state_value", value)
        return tensordict
