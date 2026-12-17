from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Categorical


class SharedActor(nn.Module):
    """
    Shared decentralized policy pi_theta(a_t^i | o_t^i) across homogeneous agents.

    Reads:
        - "observation": tensor of shape (*batch_shape, num_agents, obs_dim)
        - optional "action_mask": bool tensor of shape
          (*batch_shape, num_agents, num_actions)

    Writes:
        - "action": tensor of shape (*batch_shape, num_agents), dtype int64
        - "sample_log_prob": tensor of shape (*batch_shape, num_agents), dtype float32
        - "action_logits": tensor of shape (*batch_shape, num_agents, num_actions), dtype float32
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 6,
        hidden_dims: tuple[int, ...] = (256, 256),
        activation: type[nn.Module] = nn.Tanh,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden_dims = hidden_dims

        layers: list[nn.Module] = []
        in_dim = obs_dim
        for h_dim in hidden_dims:
            linear = nn.Linear(in_dim, h_dim)
            nn.init.orthogonal_(linear.weight, gain=nn.init.calculate_gain("tanh") if activation is nn.Tanh else 1.0)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(activation())
            in_dim = h_dim

        policy_head = nn.Linear(in_dim, num_actions)
        nn.init.orthogonal_(policy_head.weight, gain=0.01)
        nn.init.zeros_(policy_head.bias)
        layers.append(policy_head)

        self.net = nn.Sequential(*layers)

    def get_logits(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Compute action logits from local observations.

        Args:
            obs: (*batch_shape, num_agents, obs_dim)

        Returns:
            logits: (*batch_shape, num_agents, num_actions)
        """
        if obs.shape[-1] != self.obs_dim:
            raise ValueError(
                f"Expected observation last dim {self.obs_dim}, received {obs.shape[-1]}"
            )
        return self.net(obs.to(dtype=torch.float32))

    def get_dist(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> Categorical:
        """Return a categorical policy with invalid actions excluded."""
        logits = self.get_logits(obs)
        if action_mask is not None:
            if action_mask.shape != (*logits.shape[:-1], self.num_actions):
                raise ValueError(
                    "Expected action_mask shape "
                    f"{(*logits.shape[:-1], self.num_actions)}, received "
                    f"{tuple(action_mask.shape)}"
                )
            action_mask = action_mask.to(device=logits.device, dtype=torch.bool)
            # NOOP is the safe fallback if a caller supplies an empty mask.
            action_mask = action_mask.clone()
            empty = ~action_mask.any(dim=-1)
            action_mask[..., 0] |= empty
            logits = logits.masked_fill(
                ~action_mask,
                torch.finfo(logits.dtype).min,
            )
        return Categorical(logits=logits)

    def forward(
        self,
        tensordict: TensorDict,
        deterministic: bool = False,
    ) -> TensorDict:
        obs = tensordict.get("observation")
        action_mask = tensordict.get("action_mask", None)
        dist = self.get_dist(obs, action_mask)

        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()

        action = action.to(dtype=torch.int64)
        log_prob = dist.log_prob(action).to(dtype=torch.float32)

        tensordict.set("action", action)
        tensordict.set("sample_log_prob", log_prob)
        tensordict.set("action_logits", dist.logits.to(dtype=torch.float32))
        return tensordict

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log_prob and entropy for given observations and actions during PPO updates.

        Args:
            obs: (*batch_shape, num_agents, obs_dim)
            actions: (*batch_shape, num_agents), dtype int64

        Returns:
            log_prob: (*batch_shape, num_agents)
            entropy: (*batch_shape, num_agents)
        """
        dist = self.get_dist(obs, action_mask)
        actions = actions.to(dtype=torch.int64)
        log_prob = dist.log_prob(actions).to(dtype=torch.float32)
        entropy = dist.entropy().to(dtype=torch.float32)
        return log_prob, entropy
