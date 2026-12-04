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
)


class MAPPO:
    """
    Centralized Training, Decentralized Execution (CTDE) MAPPO trainer
    for homogeneous agents sharing a decentralized actor and a centralized critic.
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
        entropy_coef: float = 0.01,
        ppo_epochs: int = 4,
        mini_batch_size: int = 64,
        max_grad_norm: float = 0.5,
        normalize_advantages: bool = True,
    ) -> None:
        self.actor = actor
        self.critic = critic

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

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
    def compute_advantages(self, rollout: TensorDict) -> TensorDict:
        """
        Compute GAE using the actual next global state stored
        for every transition in the rollout.
        """
        team_rewards = extract_team_reward(rollout.get("reward"))
        dones = rollout.get("done").squeeze(-1).to(dtype=torch.bool)

        terminated = (
            rollout.get("terminated").squeeze(-1).to(dtype=torch.bool)
            if "terminated" in rollout.keys()
            else None
        )
        truncated = (
            rollout.get("truncated").squeeze(-1).to(dtype=torch.bool)
            if "truncated" in rollout.keys()
            else None
        )

        # V(s_t)
        critic_out = self.critic(rollout.clone())
        values = critic_out.get("state_value").squeeze(-1)

        # V(s_{t+1}) for every transition, including episode boundaries.
        next_td = TensorDict(
            {"global_state": rollout.get("next_global_state")},
            batch_size=rollout.batch_size,
            device=rollout.device,
        )
        next_values = self.critic(next_td).get("state_value").squeeze(-1)

        advantages, returns = compute_gae(
            team_rewards=team_rewards,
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
        """
        Run PPO epochs over mini-batches sampled from a rollout TensorDict of shape (T,).
        """
        horizon = rollout.shape[0]
        device = rollout.device

        accumulated: dict[str, float] = {}
        num_updates = 0

        for _ in range(self.ppo_epochs):
            perm = torch.randperm(horizon, device=device)

            for start in range(0, horizon, self.mini_batch_size):
                idx = perm[start : start + self.mini_batch_size]
                batch = rollout[idx]

                obs = batch.get("observation")
                actions = batch.get("action")
                old_log_probs = batch.get("sample_log_prob").to(dtype=torch.float32)
                advantages = batch.get("advantage").to(dtype=torch.float32)
                returns = batch.get("return").to(dtype=torch.float32)

                new_log_probs, entropy = self.actor.evaluate_actions(obs, actions)
                critic_pred = self.critic(batch.clone()).get("state_value")

                total_loss, _, _, step_metrics = compute_mappo_losses(
                    new_log_probs=new_log_probs,
                    old_log_probs=old_log_probs,
                    entropy=entropy,
                    advantages=advantages,
                    predicted_values=critic_pred,
                    returns=returns,
                    clip_eps=self.clip_eps,
                    value_coef=self.value_coef,
                    entropy_coef=self.entropy_coef,
                    normalize_advantages=self.normalize_advantages,
                )

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()

                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)

                self.actor_optimizer.step()
                self.critic_optimizer.step()

                for k, v in step_metrics.items():
                    accumulated[k] = accumulated.get(k, 0.0) + v
                num_updates += 1

        if num_updates == 0:
            return {}

        return {k: v / num_updates for k, v in accumulated.items()}