from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict


class CentralizedCritic(nn.Module):
    """
    Centralized team-value critic V_phi(s_t) used during training (CTDE).

    Reads:
        - "global_state": tensor of shape (*batch_shape, state_dim)

    Writes:
        - "state_value": tensor of shape (*batch_shape, 1), dtype float32
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        activation: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.hidden_dims = hidden_dims

        layers: list[nn.Module] = []
        in_dim = state_dim
        for h_dim in hidden_dims:
            linear = nn.Linear(in_dim, h_dim)
            nn.init.orthogonal_(linear.weight, gain=nn.init.calculate_gain("tanh") if activation is nn.Tanh else 1.0)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(activation())
            in_dim = h_dim

        value_head = nn.Linear(in_dim, 1)
        nn.init.orthogonal_(value_head.weight, gain=1.0)
        nn.init.zeros_(value_head.bias)
        layers.append(value_head)

        self.net = nn.Sequential(*layers)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        global_state = tensordict.get("global_state")
        if global_state.shape[-1] != self.state_dim:
            raise ValueError(
                f"Expected global_state last dim {self.state_dim}, received {global_state.shape[-1]}"
            )
        value = self.net(global_state.to(dtype=torch.float32))
        tensordict.set("state_value", value)
        return tensordict