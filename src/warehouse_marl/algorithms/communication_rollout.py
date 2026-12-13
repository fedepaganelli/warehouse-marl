from __future__ import annotations

import torch
from tensordict import TensorDict

from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor
from warehouse_marl.algorithms.losses import extract_team_reward
from warehouse_marl.communication.channel import DiscreteBroadcastChannel


def _next_tensordict(step_out: TensorDict) -> TensorDict:
    next_td = step_out.get("next", default=None)
    return next_td if isinstance(next_td, TensorDict) else step_out


def collect_communication_rollout(
    env,
    actor: SharedCommunicationActor,
    channel: DiscreteBroadcastChannel,
    current_td: TensorDict,
    current_mailbox: torch.Tensor,
    rollout_steps: int,
    episode_return: float = 0.0,
    episode_length: int = 0,
) -> tuple[TensorDict, TensorDict, torch.Tensor, list[dict[str, float]], float, int, torch.Tensor]:
    """Collect transitions with an explicit one-step mailbox delay.

    Each record stores the mailbox consumed at t and the mailbox produced for
    t+1. At episode boundaries, the terminal next mailbox remains in the
    transition while the live channel is reset before the next episode.
    """
    if rollout_steps <= 0:
        raise ValueError("rollout_steps must be positive.")
    if tuple(current_mailbox.shape) != (env.num_agents, env.num_agents):
        raise ValueError("current_mailbox must have shape (num_agents, num_agents).")
    records: list[TensorDict] = []
    completed: list[dict[str, float]] = []
    symbol_counts = torch.zeros(actor.vocab_size, dtype=torch.int64, device=env.device)

    for _ in range(rollout_steps):
        policy_td = TensorDict(
            {
                "observation": current_td.get("observation"),
                "received_messages": current_mailbox,
            },
            batch_size=(env.num_agents,),
            device=env.device,
        )
        with torch.no_grad():
            policy_td = actor(policy_td, deterministic=False)
        actions = policy_td.get("action")
        messages = policy_td.get("message")
        action_log_prob = policy_td.get("action_log_prob")
        message_log_prob = policy_td.get("message_log_prob")
        joint_log_prob = policy_td.get("joint_log_prob")

        step_input = current_td.clone()
        step_input.set("action", actions)
        step_out = env.step(step_input)
        next_td = _next_tensordict(step_out)
        next_mailbox = channel.deliver(messages)

        reward = next_td.get("reward").detach().clone()
        done = next_td.get("done").detach().clone()
        terminated = next_td.get("terminated").detach().clone()
        truncated = next_td.get("truncated").detach().clone()
        record = TensorDict(
            {
                "observation": current_td.get("observation").detach().clone(),
                "global_state": current_td.get("global_state").detach().clone(),
                "received_messages": current_mailbox.detach().clone(),
                "action": actions.detach().clone(),
                "message": messages.detach().clone(),
                "action_log_prob": action_log_prob.detach().clone(),
                "message_log_prob": message_log_prob.detach().clone(),
                "joint_log_prob": joint_log_prob.detach().clone(),
                "sample_log_prob": joint_log_prob.detach().clone(),
                "reward": reward,
                "done": done,
                "terminated": terminated,
                "truncated": truncated,
                "next_global_state": next_td.get("global_state").detach().clone(),
                "next_received_messages": next_mailbox.detach().clone(),
            },
            batch_size=torch.Size([]),
            device=env.device,
        )
        records.append(record)
        symbol_counts += torch.bincount(messages, minlength=actor.vocab_size)
        episode_return += float(extract_team_reward(reward).item())
        episode_length += 1

        if bool(done.any().item()):
            resource_status = next_td.get("resource_status")
            resource_types = next_td.get("resource_types")
            standard_deliveries = int(
                ((resource_status == env.DELIVERED) & (resource_types == env.STANDARD))
                .sum()
                .item()
            )
            heavy_deliveries = int(
                ((resource_status == env.DELIVERED) & (resource_types == env.HEAVY))
                .sum()
                .item()
            )
            completed.append({
                "return": episode_return,
                "length": float(episode_length),
                "completed": 1.0 if bool(terminated.any().item()) else 0.0,
                "standard_deliveries": float(standard_deliveries),
                "heavy_deliveries": float(heavy_deliveries),
                "total_deliveries": float(standard_deliveries + heavy_deliveries),
            })
            episode_return = 0.0
            episode_length = 0
            current_td = env.reset()
            current_mailbox = channel.reset()
        else:
            current_td = TensorDict(
                {
                    "observation": next_td.get("observation").detach().clone(),
                    "global_state": next_td.get("global_state").detach().clone(),
                },
                batch_size=env.batch_size,
                device=env.device,
            )
            current_mailbox = next_mailbox

    return (
        torch.stack(records, dim=0),
        current_td,
        current_mailbox,
        completed,
        episode_return,
        episode_length,
        symbol_counts,
    )
