
from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.critic import CentralizedCritic
from warehouse_marl.algorithms.losses import (
    compute_gae,
    compute_mappo_losses,
    extract_team_reward,
    normalize_advantages,
)


class MAPPO:
    """
    Centralized Training, Decentralized Execution (CTDE) MAPPO trainer.

    A shared decentralized actor is used by homogeneous agents,
    while a centralized critic estimates the team value function.
    """

    def __init__(
        self,
        actor: SharedActor,
        critic: CentralizedCritic,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.05,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        max_grad_norm: float = 0.5,
        normalize_advantages: bool = True,
    ) -> None:

        if actor_lr <= 0.0 or critic_lr <= 0.0:
            raise ValueError("Learning rates must be positive")

        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")

        if not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1]")

        if not 0.0 < clip_eps < 1.0:
            raise ValueError("clip_eps must be in (0, 1)")

        if ppo_epochs < 1:
            raise ValueError("ppo_epochs must be >= 1")

        if mini_batch_size < 1:
            raise ValueError("mini_batch_size must be >= 1")

        if max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")

        self.actor = actor
        self.critic = critic

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=actor_lr,
        )

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=critic_lr,
        )

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.max_grad_norm = max_grad_norm
        self.normalize_advantages = normalize_advantages

    @torch.no_grad()
    def compute_advantages(
        self,
        rollout: TensorDict,
    ) -> TensorDict:
        """
        Compute GAE advantages and value targets for a complete rollout.

        The rollout must contain:
            reward
            done
            terminated
            truncated
            global_state
            next_global_state
        """
        if rollout.ndim != 1 or rollout.shape[0] == 0:
            raise ValueError(
                "Expected a non-empty rollout with shape (T,)"
            )

        team_rewards = extract_team_reward(
            rollout.get("reward")
        )

        dones = rollout.get("done").squeeze(-1).to(torch.bool)

        terminated = rollout.get("terminated").squeeze(-1).to(torch.bool)
        truncated = rollout.get("truncated").squeeze(-1).to(torch.bool)

        # Estimate V(s_t) for every state in the rollout
        critic_out = self.critic(rollout.clone())
        values = critic_out.get("state_value").squeeze(-1)

        '''Estimate V(s_{t+1}) using the actual successor state
            stored before a possible environment reset
        '''
        next_td = TensorDict(
            {
                "global_state": rollout.get("next_global_state"),
            },
            batch_size=rollout.batch_size,
            device=rollout.device,
        )

        next_values = (
            self.critic(next_td)
            .get("state_value")
            .squeeze(-1)
        )

        advantages, returns = compute_gae(
            team_rewards=team_rewards,
            values=values,
            next_values=next_values,
            dones=dones,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            terminated=terminated,
            truncated=truncated,
            truncated_is_terminal=True,
        )

        rollout.set("advantage", advantages)
        rollout.set("return", returns)
        rollout.set("old_state_value", values)

        return rollout

    def update(
        self,
        rollout: TensorDict,
    ) -> dict[str, float]:
        """
        Optimize the shared actor and centralized critic using PPO.

        Advantages are normalized once over the complete rollout,
        before the rollout is divided into mini-batches.
        """
        if rollout.ndim != 1 or rollout.shape[0] == 0:
            raise ValueError(
                "Expected a non-empty rollout with shape (T,)"
            )

        horizon = rollout.shape[0]
        device = rollout.device

        advantages = rollout.get("advantage").to(torch.float32)

        if self.normalize_advantages:
            advantages = normalize_advantages(advantages)

        '''Store normalized advantages so every mini-batch and PPO epoch
            uses exactly the same targets (same mean and variance)
        '''
        rollout.set("advantage", advantages)

        accumulated: dict[str, float] = {}
        num_updates = 0

        for _ in range(self.ppo_epochs):
            permutation = torch.randperm(
                horizon,
                device=device,
            )

            for start in range(0, horizon, self.mini_batch_size):
                indices = permutation[
                    start : start + self.mini_batch_size
                ]

                batch = rollout[indices]

                observations = batch.get("observation")
                action_masks = batch.get("action_mask")
                actions = batch.get("action")

                old_log_probs = batch.get(
                    "sample_log_prob"
                ).to(torch.float32)

                batch_advantages = batch.get(
                    "advantage"
                ).to(torch.float32)

                returns = batch.get("return").to(torch.float32)

                # Decentralized actor: each agent receives only
                # its own local observation
                new_log_probs, entropy = self.actor.evaluate_actions(
                    observations,
                    actions,
                    action_masks,
                )

                # Centralized critic: receives the global state
                predicted_values = (
                    self.critic(batch.clone())
                    .get("state_value")
                )

                total_loss, _, _, step_metrics = compute_mappo_losses(
                    new_log_probs=new_log_probs,
                    old_log_probs=old_log_probs,
                    entropy=entropy,
                    advantages=batch_advantages,
                    predicted_values=predicted_values,
                    returns=returns,
                    clip_eps=self.clip_eps,
                    value_coef=self.value_coef,
                    entropy_coef=self.entropy_coef,
                )

                self.actor_optimizer.zero_grad(set_to_none=True)
                self.critic_optimizer.zero_grad(set_to_none=True)

                total_loss.backward()

                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.max_grad_norm,
                )

                critic_grad_norm = nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.max_grad_norm,
                )

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                step_metrics["grad/actor_norm"] = float(
                    actor_grad_norm.item()
                )

                step_metrics["grad/critic_norm"] = float(
                    critic_grad_norm.item()
                )

                for key, value in step_metrics.items():
                    accumulated[key] = (
                        accumulated.get(key, 0.0) + value
                    )

                num_updates += 1

        if num_updates == 0:
            return {}

        return {
            key: value / num_updates
            for key, value in accumulated.items()
        }
