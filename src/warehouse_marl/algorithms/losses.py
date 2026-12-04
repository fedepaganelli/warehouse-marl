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
    next_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    terminated: torch.Tensor | None = None,
    truncated: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Generalized Advantage Estimation (GAE) and value targets over a 1D trajectory,
    distinguishing natural termination from time-limit truncation.

    Args:
        team_rewards: shape (T,), float32
        values: shape (T,), float32 (critic estimates V_phi(s_t))
        next_value: scalar tensor (), float32 (critic estimate V_phi(s_T))
        dones: shape (T,), bool (terminated | truncated)
        gamma: discount factor
        gae_lambda: GAE lambda parameter
        terminated: optional shape (T,), bool (true terminal states)
        truncated: optional shape (T,), bool (time-limit cutoffs)

    Returns:
        advantages: shape (T,), float32
        returns: shape (T,), float32 (advantages + values)
    """
    if team_rewards.ndim != 1:
        raise ValueError(f"Expected 1D team_rewards of shape (T,), got {tuple(team_rewards.shape)}")

    horizon = team_rewards.shape[0]
    device = team_rewards.device
    advantages = torch.zeros(horizon, dtype=torch.float32, device=device)

    done_bool = dones.to(dtype=torch.bool, device=device)
    if terminated is None:
        term_bool = done_bool if truncated is None else (done_bool & ~truncated.to(dtype=torch.bool, device=device))
    else:
        term_bool = terminated.to(dtype=torch.bool, device=device)

    last_gae = torch.zeros((), dtype=torch.float32, device=device)
    next_v = next_value.to(dtype=torch.float32, device=device).reshape(())

    for t in reversed(range(horizon)):
        # If episode ended naturally (terminated), future value after step t is 0.
        # If truncated at max_steps, bootstrap from next_v, but do not propagate GAE across episode boundary.
        bootstrap_mask = (~term_bool[t]).to(dtype=torch.float32)
        gae_cont_mask = (~done_bool[t]).to(dtype=torch.float32)

        delta = team_rewards[t] + gamma * next_v * bootstrap_mask - values[t]
        last_gae = delta + gamma * gae_lambda * gae_cont_mask * last_gae
        advantages[t] = last_gae
        next_v = values[t]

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