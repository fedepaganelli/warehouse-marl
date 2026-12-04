
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.critic import CentralizedCritic
from warehouse_marl.algorithms.mappo import MAPPO


def capture_rng_state(env=None) -> dict[str, Any]:
    """Capture all relevant random number generator states."""

    numpy_state = np.random.get_state()

    state = {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].copy()),
            "position": numpy_state[2],
            "has_gaussian": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": (
            [s.clone() for s in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }

    if env is not None:
        state["environment"] = env.rng.get_state().clone()

    return state


def restore_rng_state(state: dict[str, Any], env=None) -> None:
    """Restore all captured random number generator states."""

    random.setstate(state["python"])

    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["algorithm"],
            numpy_state["keys"].cpu().numpy(),
            numpy_state["position"],
            numpy_state["has_gaussian"],
            numpy_state["cached_gaussian"],
        )
    )

    torch.set_rng_state(state["torch_cpu"].cpu())

    cuda_states = state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError(
                "CUDA device count differs from the saved checkpoint."
            )
        torch.cuda.set_rng_state_all(
            [s.cpu() for s in cuda_states]
        )

    if env is not None and "environment" in state:
        env.rng.set_state(state["environment"].cpu())


def save_checkpoint(
    path: str | Path,
    actor: SharedActor,
    critic: CentralizedCritic,
    mappo: MAPPO,
    update: int,
    seed: int,
    config: dict[str, Any] | None = None,
    env=None,
    current_td=None,
    recent_episodes: list[dict[str, float]] | None = None,
) -> Path:
    """
    Save a complete MAPPO training checkpoint.

    When env and current_td are supplied, the checkpoint supports
    exact continuation from the saved environment transition.
    """

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "checkpoint_version": 2,
        "update": int(update),
        "seed": int(seed),
        "actor_state_dict": actor.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "actor_optimizer_state_dict": mappo.actor_optimizer.state_dict(),
        "critic_optimizer_state_dict": mappo.critic_optimizer.state_dict(),
        "config": config or {},
        "rng_state": capture_rng_state(env),
    }

    if env is not None:
        payload["environment_state"] = env.state_dict()

    if current_td is not None:
        payload["current_tensordict"] = {
            key: value.detach().clone()
            for key, value in current_td.items()
            if isinstance(value, torch.Tensor)
        }

    if recent_episodes is not None:
        payload["recent_episodes"] = recent_episodes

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
    Load model parameters and, optionally, optimizer states.

    Only load checkpoints from trusted sources.
    """

    checkpoint_path = Path(path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    payload = torch.load(
        checkpoint_path,
        map_location=map_location,
        weights_only=True,
    )

    actor.load_state_dict(payload["actor_state_dict"])

    if critic is not None and "critic_state_dict" in payload:
        critic.load_state_dict(payload["critic_state_dict"])

    if mappo is not None:
        if "actor_optimizer_state_dict" in payload:
            mappo.actor_optimizer.load_state_dict(
                payload["actor_optimizer_state_dict"]
            )

        if "critic_optimizer_state_dict" in payload:
            mappo.critic_optimizer.load_state_dict(
                payload["critic_optimizer_state_dict"]
            )

    return payload
