from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict

from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor
from warehouse_marl.algorithms.communication_critic import CommunicationCentralizedCritic
from warehouse_marl.algorithms.communication_mappo import CommunicationMAPPO
from warehouse_marl.communication.channel import DiscreteBroadcastChannel
from warehouse_marl.utils.checkpoint import capture_rng_state, restore_rng_state


MODEL_TYPE = "communication_mappo"
CHECKPOINT_VERSION = 1


def save_communication_checkpoint(
    path: str | Path,
    *,
    actor: SharedCommunicationActor,
    critic: CommunicationCentralizedCritic,
    mappo: CommunicationMAPPO,
    channel: DiscreteBroadcastChannel,
    update: int,
    seed: int,
    config: dict[str, Any],
    env,
    current_td: TensorDict,
    episode_return: float,
    episode_length: int,
    recent_episodes: list[dict[str, float]],
) -> Path:
    if update < 0 or episode_length < 0:
        raise ValueError("update and episode_length must be non-negative.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": MODEL_TYPE,
        "checkpoint_version": CHECKPOINT_VERSION,
        "update": int(update),
        "seed": int(seed),
        "config": config,
        "model_config": {
            "observation_dim": actor.obs_dim,
            "num_agents": actor.num_agents,
            "num_actions": actor.num_actions,
            "vocab_size": actor.vocab_size,
            "actor_message_embedding_dim": actor.message_embedding_dim,
            "actor_hidden_dims": actor.hidden_dims,
            "critic_state_dim": critic.state_dim,
            "critic_message_embedding_dim": critic.embedding_dim,
            "critic_hidden_dims": critic.hidden_dims,
        },
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "actor_optimizer_state_dict": mappo.actor_optimizer.state_dict(),
        "critic_optimizer_state_dict": mappo.critic_optimizer.state_dict(),
        "environment_state": env.state_dict(),
        "current_tensordict": {
            key: value.detach().clone()
            for key, value in current_td.items()
            if isinstance(value, torch.Tensor)
        },
        "communication_mailbox": channel.get_mailbox(),
        "rng_state": capture_rng_state(),
        "episode_return": float(episode_return),
        "episode_length": int(episode_length),
        "recent_episodes": recent_episodes,
    }
    torch.save(payload, path)
    return path


def load_communication_checkpoint(
    path: str | Path,
    *,
    actor: SharedCommunicationActor,
    critic: CommunicationCentralizedCritic,
    mappo: CommunicationMAPPO,
    channel: DiscreteBroadcastChannel,
    env,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("model_type") != MODEL_TYPE:
        raise ValueError(
            f"Expected a {MODEL_TYPE!r} checkpoint; got {payload.get('model_type')!r}."
        )
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported communication checkpoint version.")
    required = {
        "actor_state_dict", "critic_state_dict", "actor_optimizer_state_dict",
        "critic_optimizer_state_dict", "environment_state", "current_tensordict",
        "communication_mailbox", "rng_state", "episode_return", "episode_length",
        "update", "seed", "config", "model_config", "recent_episodes",
    }
    missing = required.difference(payload)
    if missing:
        raise ValueError("Checkpoint is incomplete: " + ", ".join(sorted(missing)))
    expected_model_config = {
        "observation_dim": actor.obs_dim,
        "num_agents": actor.num_agents,
        "num_actions": actor.num_actions,
        "vocab_size": actor.vocab_size,
        "actor_message_embedding_dim": actor.message_embedding_dim,
        "actor_hidden_dims": actor.hidden_dims,
        "critic_state_dim": critic.state_dim,
        "critic_message_embedding_dim": critic.embedding_dim,
        "critic_hidden_dims": critic.hidden_dims,
    }
    if payload["model_config"] != expected_model_config:
        raise ValueError("Checkpoint model configuration does not match constructed modules.")
    actor.load_state_dict(payload["actor_state_dict"])
    critic.load_state_dict(payload["critic_state_dict"])
    mappo.actor_optimizer.load_state_dict(payload["actor_optimizer_state_dict"])
    mappo.critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
    env.load_state_dict(payload["environment_state"])
    channel_mailbox = payload["communication_mailbox"]
    # Validate range, shape, dtype and diagonal through the channel's public API.
    channel.reset()
    if tuple(channel_mailbox.shape) != (channel.num_agents, channel.num_agents):
        raise ValueError("Saved communication mailbox has an incompatible shape.")
    if channel_mailbox.dtype not in {
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
    }:
        raise ValueError("Saved communication mailbox must use an integer dtype.")
    channel_mailbox = channel_mailbox.to(channel.device, dtype=torch.int64)
    if torch.any((channel_mailbox < 0) | (channel_mailbox > channel.no_message_id)):
        raise ValueError("Saved communication mailbox contains an invalid symbol.")
    if torch.any(torch.diagonal(channel_mailbox) != channel.no_message_id):
        raise ValueError("Saved communication mailbox has invalid self-messages.")
    # Reconstruct the one-symbol-per-sender broadcast through the public API
    # and verify that it exactly matches the serialized receiver/sender matrix.
    senders = [
        int(channel_mailbox[(sender + 1) % channel.num_agents, sender].item())
        for sender in range(channel.num_agents)
    ]
    restored_mailbox = channel.deliver(senders)
    if not torch.equal(restored_mailbox, channel_mailbox):
        raise ValueError("Saved mailbox is not a valid broadcast-channel state.")
    restore_rng_state(payload["rng_state"])
    return payload
