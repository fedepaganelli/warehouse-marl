from __future__ import annotations

import torch
import torch.nn.functional as F


def extract_team_reward(reward: torch.Tensor) -> torch.Tensor:
    """
    Extract shared team reward per step from a tensor of shape (*batch, num_agents, 1).

    Avoids summing identical per-agent copies across the 4 homogeneous robots.
    """
    if reward.ndim < 2:
        raise ValueError(f"Expected reward with at least 2 dims, received {tuple(reward.shape)}")
    return reward.select(dim=-2, index=0).squeeze(-1).to(dtype=torch.float32)



def compute_gae(
    team_rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    terminated: torch.Tensor | None = None,
    truncated: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute GAE using the actual next-state value for every transition.

    Args:
        team_rewards: shape (T,)
        values: shape (T,), V(s_t)
        next_values: shape (T,), V(s_{t+1}) before any environment reset
        dones: shape (T,), terminated | truncated
        gamma: discount factor
        gae_lambda: GAE lambda
        terminated: shape (T,), true terminal states
        truncated: shape (T,), time-limit truncations

    Returns:
        advantages: shape (T,)
        returns: shape (T,)
    """
    tensors = {
        "values": values,
        "next_values": next_values,
        "dones": dones,
    }
    horizon = team_rewards.shape[0]

    if team_rewards.ndim != 1:
        raise ValueError(
            f"Expected team_rewards with shape (T,), got {tuple(team_rewards.shape)}"
        )

    for name, tensor in tensors.items():
        if tensor.shape != team_rewards.shape:
            raise ValueError(
                f"Expected {name} with shape {tuple(team_rewards.shape)}, "
                f"got {tuple(tensor.shape)}"
            )

    device = team_rewards.device
    rewards = team_rewards.to(dtype=torch.float32)
    values = values.to(device=device, dtype=torch.float32)
    next_values = next_values.to(device=device, dtype=torch.float32)
    done_bool = dones.to(device=device, dtype=torch.bool)

    if terminated is None:
        if truncated is None:
            term_bool = done_bool
        else:
            truncated_bool = truncated.to(device=device, dtype=torch.bool)
            term_bool = done_bool & ~truncated_bool
    else:
        term_bool = terminated.to(device=device, dtype=torch.bool)

    advantages = torch.zeros(horizon, dtype=torch.float32, device=device)
    last_gae = torch.zeros((), dtype=torch.float32, device=device)

    for t in reversed(range(horizon)):
        bootstrap_mask = (~term_bool[t]).to(dtype=torch.float32)
        continuation_mask = (~done_bool[t]).to(dtype=torch.float32)

        delta = (
            rewards[t]
            + gamma * next_values[t] * bootstrap_mask
            - values[t]
        )

        last_gae = (
            delta
            + gamma * gae_lambda * continuation_mask * last_gae
        )
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns



def compute_mappo_losses(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    entropy: torch.Tensor,
    advantages: torch.Tensor,
    predicted_values: torch.Tensor,
    returns: torch.Tensor,
    clip_eps: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    normalize_advantages: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """
    Compute MAPPO actor loss, centralized critic loss, and entropy bonus.
    """
    adv = advantages.to(dtype=torch.float32)
    if normalize_advantages and adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    adv_expanded = adv.unsqueeze(-1).expand_as(new_log_probs)

    log_ratio = torch.clamp(new_log_probs - old_log_probs, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)

    surr1 = ratio * adv_expanded
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_expanded
    actor_loss = -torch.min(surr1, surr2).mean()

    values_squeezed = predicted_values.squeeze(-1).to(dtype=torch.float32)
    critic_loss = F.mse_loss(values_squeezed, returns.to(dtype=torch.float32))

    entropy_mean = entropy.to(dtype=torch.float32).mean()
    total_loss = actor_loss + value_coef * critic_loss - entropy_coef * entropy_mean

    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
        clip_fraction = (
            ((ratio - 1.0).abs() > clip_eps).to(dtype=torch.float32).mean().item()
        )

    metrics = {
        "loss/total": float(total_loss.item()),
        "loss/actor": float(actor_loss.item()),
        "loss/critic": float(critic_loss.item()),
        "loss/entropy": float(entropy_mean.item()),
        "metrics/approx_kl": float(approx_kl),
        "metrics/clip_fraction": float(clip_fraction),
    }
    return total_loss, actor_loss, critic_loss, metrics