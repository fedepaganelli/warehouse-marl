from __future__ import annotations

import torch
import torch.nn.functional as F


def extract_team_reward(reward: torch.Tensor) -> torch.Tensor:
    """
    Extract the shared team reward from a tensor shaped
    (*batch, num_agents, 1).

    Only one copy is selected because the environment replicates
    the same team reward for every agent.
    """
    if reward.ndim < 2:
        raise ValueError(
            f"Expected reward with at least 2 dimensions, "
            f"received {tuple(reward.shape)}"
        )

    return reward.select(dim=-2, index=0).squeeze(-1).to(torch.float32)


def compute_gae(
    team_rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    terminated: torch.Tensor | None = None,
    truncated: torch.Tensor | None = None,
    truncated_is_terminal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute Generalized Advantage Estimation using the actual
    next-state value for every transition.

    All input tensors must have shape (T,).

    A true termination disables value bootstrapping. By default an external
    truncation preserves bootstrapping but stops GAE propagation across the
    episode boundary. Set ``truncated_is_terminal=True`` when the time limit
    is the task's actual finite horizon.
    """
    if team_rewards.ndim != 1:
        raise ValueError(
            f"Expected team_rewards with shape (T,), "
            f"got {tuple(team_rewards.shape)}"
        )

    expected_shape = team_rewards.shape

    tensors = {
        "values": values,
        "next_values": next_values,
        "dones": dones,
    }

    if terminated is not None:
        tensors["terminated"] = terminated

    if truncated is not None:
        tensors["truncated"] = truncated

    for name, tensor in tensors.items():
        if tensor.shape != expected_shape:
            raise ValueError(
                f"Expected {name} with shape {tuple(expected_shape)}, "
                f"got {tuple(tensor.shape)}"
            )

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gae_lambda must be in [0, 1]")

    device = team_rewards.device

    rewards = team_rewards.to(dtype=torch.float32)
    values = values.to(device=device, dtype=torch.float32)
    next_values = next_values.to(device=device, dtype=torch.float32)

    done_bool = dones.to(device=device, dtype=torch.bool)

    if terminated is None:
        if truncated is None:
            term_bool = done_bool
        else:
            truncated_bool = truncated.to(
                device=device, dtype=torch.bool
            )
            term_bool = (
                done_bool
                if truncated_is_terminal
                else done_bool & ~truncated_bool
            )
    else:
        term_bool = terminated.to(
            device=device, dtype=torch.bool
        )
        if truncated is not None and truncated_is_terminal:
            term_bool = term_bool | truncated.to(
                device=device, dtype=torch.bool
            )

    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros((), dtype=torch.float32, device=device)

    for t in reversed(range(rewards.shape[0])):
        bootstrap_mask = (~term_bool[t]).to(torch.float32)
        continuation_mask = (~done_bool[t]).to(torch.float32)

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


def normalize_advantages(
    advantages: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Normalize advantages over the complete rollout.

    This function must be called before splitting the rollout
    into PPO mini-batches.
    """
    if advantages.ndim != 1:
        raise ValueError(
            f"Expected advantages with shape (T,), "
            f"got {tuple(advantages.shape)}"
        )

    if advantages.numel() <= 1:
        return advantages

    mean = advantages.mean()
    std = advantages.std(unbiased=False)

    return (advantages - mean) / (std + eps)


def compute_mappo_losses(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    entropy: torch.Tensor,
    advantages: torch.Tensor,
    predicted_values: torch.Tensor,
    returns: torch.Tensor,
    clip_eps: float = 0.2,
    value_coef: float = 0.5,
    entropy_coef: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """
    Compute MAPPO actor loss, centralized critic loss,
    and entropy regularization.

    Expected shapes:
        new_log_probs:   (B, N)
        old_log_probs:   (B, N)
        entropy:         (B, N)
        advantages:     (B,)
        predicted_values:(B, 1) or (B,)
        returns:         (B,)
    """
    if new_log_probs.ndim != 2:
        raise ValueError(
            "new_log_probs must have shape (B, N)"
        )

    if old_log_probs.shape != new_log_probs.shape:
        raise ValueError(
            "old_log_probs and new_log_probs must have identical shapes"
        )

    if entropy.shape != new_log_probs.shape:
        raise ValueError(
            "entropy and new_log_probs must have identical shapes"
        )

    batch_size = new_log_probs.shape[0]

    if advantages.shape != (batch_size,):
        raise ValueError(
            f"Expected advantages shape ({batch_size},), "
            f"got {tuple(advantages.shape)}"
        )

    if returns.shape != (batch_size,):
        raise ValueError(
            f"Expected returns shape ({batch_size},), "
            f"got {tuple(returns.shape)}"
        )

    if predicted_values.shape not in {
        (batch_size,),
        (batch_size, 1),
    }:
        raise ValueError(
            f"Unexpected predicted_values shape: "
            f"{tuple(predicted_values.shape)}"
        )

    if not 0.0 < clip_eps < 1.0:
        raise ValueError("clip_eps must be in (0, 1)")

    if value_coef < 0.0 or entropy_coef < 0.0:
        raise ValueError("Loss coefficients must be non-negative")

    # Actor: shared team advantage applied to each agent
    adv = advantages.to(
        device=new_log_probs.device,
        dtype=torch.float32,
    )

    adv_expanded = adv.unsqueeze(-1).expand_as(new_log_probs)

    old_log_probs = old_log_probs.to(
        device=new_log_probs.device,
        dtype=torch.float32,
    )

    # probability ratio computation
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0))

    surrogate_1 = ratio * adv_expanded

    surrogate_2 = (
        torch.clamp(
            ratio,
            min=1.0 - clip_eps,
            max=1.0 + clip_eps,
        )
        * adv_expanded
    )

    actor_loss = -torch.minimum(
        surrogate_1,
        surrogate_2,
    ).mean()

    # Critic: one centralized value prediction per environment state
    values = predicted_values.reshape(batch_size).to(
        device=new_log_probs.device,
        dtype=torch.float32,
    )

    target_returns = returns.to(
        device=new_log_probs.device,
        dtype=torch.float32,
    )

    critic_loss = F.mse_loss(values, target_returns)

    # Entropy: mean over samples and agents.
    entropy_mean = entropy.to(torch.float32).mean()

    total_loss = (
        actor_loss
        + value_coef * critic_loss
        - entropy_coef * entropy_mean
    )

    with torch.no_grad():
        approx_kl = (
            (ratio - 1.0) - log_ratio
        ).mean().item()

        #how much the clipping resultes useful
        clip_fraction = (
            (torch.abs(ratio - 1.0) > clip_eps)
            .to(torch.float32)
            .mean()
            .item()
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
