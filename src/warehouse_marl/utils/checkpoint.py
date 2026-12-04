from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.critic import CentralizedCritic
from warehouse_marl.algorithms.mappo import MAPPO


def save_checkpoint(
    path: str | Path,
    actor: SharedActor,
    critic: CentralizedCritic,
    mappo: MAPPO,
    update: int,
    seed: int,
    config: dict[str, Any] | None = None,
) -> Path:
    """
    Save MAPPO training checkpoint to disk.
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "update": int(update),
        "seed": int(seed),
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "actor_optimizer_state_dict": mappo.actor_optimizer.state_dict(),
        "critic_optimizer_state_dict": mappo.critic_optimizer.state_dict(),
        "config": config or {},
    }

    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    actor: SharedActor,
    critic: CentralizedCritic | None = None,
    mappo: MAPPO | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """
    Load MAPPO checkpoint into actor (and optionally critic and optimizers).
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=map_location)

    actor.load_state_dict(payload["actor_state_dict"])

    if critic is not None and "critic_state_dict" in payload:
        critic.load_state_dict(payload["critic_state_dict"])

    if mappo is not None:
        if "actor_optimizer_state_dict" in payload:
            mappo.actor_optimizer.load_state_dict(payload["actor_optimizer_state_dict"])
        if "critic_optimizer_state_dict" in payload:
            mappo.critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])

    return payload