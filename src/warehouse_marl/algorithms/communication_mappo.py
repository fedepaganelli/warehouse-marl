from __future__ import annotations

import math

import torch
import torch.nn as nn
from tensordict import TensorDict

from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor
from warehouse_marl.algorithms.communication_critic import CommunicationCentralizedCritic
from warehouse_marl.algorithms.losses import compute_gae, extract_team_reward, normalize_advantages


class CommunicationMAPPO:
    """PPO trainer for the shared action-and-message policy and CTDE critic."""

    def __init__(
        self,
        actor: SharedCommunicationActor,
        critic: CommunicationCentralizedCritic,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        action_entropy_coef: float = 0.01,
        message_entropy_coef: float = 0.01,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        max_grad_norm: float = 0.5,
        normalize_advantages: bool = True,
    ) -> None:
        if actor_lr <= 0 or critic_lr <= 0:
            raise ValueError("Learning rates must be positive.")
        if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0, 1].")
        if not 0 < clip_eps < 1:
            raise ValueError("clip_eps must be in (0, 1).")
        if value_coef < 0 or action_entropy_coef < 0 or message_entropy_coef < 0:
            raise ValueError("Loss coefficients must be non-negative.")
        if ppo_epochs < 1 or mini_batch_size < 1 or max_grad_norm <= 0:
            raise ValueError("PPO epochs, minibatch size, and grad norm must be positive.")

        self.actor = actor
        self.critic = critic
        self.actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.action_entropy_coef = action_entropy_coef
        self.message_entropy_coef = message_entropy_coef
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages

    @torch.no_grad()
    def compute_advantages(self, rollout: TensorDict) -> TensorDict:
        if rollout.ndim != 1 or rollout.shape[0] == 0:
            raise ValueError("Expected a non-empty rollout with shape (T,).")
        rewards = extract_team_reward(rollout.get("reward"))
        dones = rollout.get("done").squeeze(-1).to(torch.bool)
        terminated = rollout.get("terminated").squeeze(-1).to(torch.bool)
        truncated = rollout.get("truncated").squeeze(-1).to(torch.bool)

        values = self.critic(rollout.clone()).get("state_value").squeeze(-1)
        next_td = TensorDict(
            {
                "global_state": rollout.get("next_global_state"),
                "received_messages": rollout.get("next_received_messages"),
            },
            batch_size=rollout.batch_size,
            device=rollout.device,
        )
        next_values = self.critic(next_td).get("state_value").squeeze(-1)
        advantages, returns = compute_gae(
            team_rewards=rewards,
            values=values,
            next_values=next_values,
            dones=dones,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            terminated=terminated,
            truncated=truncated,
        )
        rollout.set("advantage", advantages)
        rollout.set("return", returns)
        rollout.set("old_state_value", values)
        return rollout

    def update(self, rollout: TensorDict) -> dict[str, float]:
        if rollout.ndim != 1 or rollout.shape[0] == 0:
            raise ValueError("Expected a non-empty rollout with shape (T,).")
        horizon = rollout.shape[0]
        advantages = rollout.get("advantage").to(torch.float32)
        if self.normalize_advantages:
            advantages = normalize_advantages(advantages)
            rollout.set("advantage", advantages)

        totals: dict[str, float] = {}
        updates = 0
        for _ in range(self.ppo_epochs):
            permutation = torch.randperm(horizon, device=rollout.device)
            for start in range(0, horizon, self.mini_batch_size):
                batch = rollout[permutation[start : start + self.mini_batch_size]]
                action_log_prob, message_log_prob, joint_log_prob, action_entropy, message_entropy = (
                    self.actor.evaluate_actions(
                        batch.get("observation"),
                        batch.get("received_messages"),
                        batch.get("action"),
                        batch.get("message"),
                    )
                )
                old_joint = batch.get("joint_log_prob").to(torch.float32)
                if not torch.allclose(
                    old_joint,
                    batch.get("action_log_prob") + batch.get("message_log_prob"),
                    atol=1e-5,
                    rtol=1e-5,
                ):
                    raise ValueError("Stored joint log-probability is inconsistent.")

                if action_log_prob.ndim != 2 or joint_log_prob.shape != action_log_prob.shape:
                    raise ValueError("Policy log-probabilities must have shape (B, agents).")
                adv = batch.get("advantage").to(torch.float32).unsqueeze(-1).expand_as(joint_log_prob)
                log_ratio = joint_log_prob - old_joint
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                surrogate = torch.minimum(
                    ratio * adv,
                    torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv,
                )
                policy_loss = -surrogate.mean()

                predicted = self.critic(batch.clone()).get("state_value").reshape(-1)
                returns = batch.get("return").to(torch.float32)
                critic_loss = torch.nn.functional.mse_loss(predicted, returns)
                action_entropy_mean = action_entropy.mean()
                message_entropy_mean = message_entropy.mean()
                total_loss = (
                    policy_loss
                    + self.value_coef * critic_loss
                    - self.action_entropy_coef * action_entropy_mean
                    - self.message_entropy_coef * message_entropy_mean
                )

                self.actor_optimizer.zero_grad(set_to_none=True)
                self.critic_optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                self.critic_optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fraction = ((ratio - 1).abs() > self.clip_eps).float().mean()
                step = {
                    "loss/total": total_loss,
                    "loss/actor": policy_loss,
                    "loss/critic": critic_loss,
                    "entropy/action": action_entropy_mean,
                    "entropy/message": message_entropy_mean,
                    "log_prob/action_mean": action_log_prob.mean(),
                    "log_prob/message_mean": message_log_prob.mean(),
                    "log_prob/joint_mean": joint_log_prob.mean(),
                    "value/mean": predicted.mean(),
                    "metrics/approx_kl": approx_kl,
                    "metrics/clip_fraction": clip_fraction,
                    "grad/actor_norm": actor_norm,
                    "grad/critic_norm": critic_norm,
                }
                for key, value in step.items():
                    scalar = float(value.detach().item())
                    if not math.isfinite(scalar):
                        raise FloatingPointError(f"Non-finite MAPPO metric: {key}={scalar}")
                    totals[key] = totals.get(key, 0.0) + scalar
                updates += 1
        return {key: value / updates for key, value in totals.items()}
