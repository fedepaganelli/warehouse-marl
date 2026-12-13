from __future__ import annotations

import argparse
import random
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor
from warehouse_marl.algorithms.communication_critic import CommunicationCentralizedCritic
from warehouse_marl.algorithms.communication_mappo import CommunicationMAPPO
from warehouse_marl.algorithms.communication_rollout import collect_communication_rollout
from warehouse_marl.communication.channel import DiscreteBroadcastChannel
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.communication_checkpoint import (
    load_communication_checkpoint,
    save_communication_checkpoint,
)


def _read_config(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to load the training config.") from exc
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a YAML mapping.")
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train communication-enabled MAPPO.")
    parser.add_argument("--config", default="configs/mappo_communication.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total-updates", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--ppo-epochs", type=int, default=None)
    parser.add_argument("--mini-batch-size", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--resume-from", default=None)
    return parser.parse_args()


def _seed_everything(seed: int, env: WarehouseEnv) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env.set_seed(seed)


def _override(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    config = {section: dict(values) for section, values in config.items()}
    exp = config.setdefault("experiment", {})
    mappo = config.setdefault("mappo", {})
    for arg_name, section, key in (
        ("device", exp, "device"),
        ("seed", exp, "seed"),
        ("total_updates", mappo, "total_updates"),
        ("rollout_steps", mappo, "rollout_steps"),
        ("ppo_epochs", mappo, "ppo_epochs"),
        ("mini_batch_size", mappo, "mini_batch_size"),
        ("checkpoint_dir", exp, "checkpoint_dir"),
        ("save_interval", exp, "save_interval"),
        ("log_interval", exp, "log_interval"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            section[key] = value
    return config


def _validate_resume_config(saved: dict[str, Any], current: dict[str, Any]) -> None:
    """Reject algorithm/environment drift while allowing a longer run budget."""
    ignored_keys = {"total_updates", "checkpoint_dir", "save_interval", "log_interval"}

    def compare(old: Any, new: Any, path: str = "config") -> list[str]:
        if isinstance(old, dict) and isinstance(new, dict):
            differences: list[str] = []
            for key in sorted(set(old) | set(new)):
                if key in ignored_keys:
                    continue
                if key not in old or key not in new:
                    differences.append(f"{path}.{key}")
                else:
                    differences.extend(compare(old[key], new[key], f"{path}.{key}"))
            return differences
        return [] if old == new else [path]

    differences = compare(saved, current)
    if differences:
        raise ValueError(
            "Resume configuration differs from the checkpoint in: "
            + ", ".join(differences)
        )


def main() -> None:
    args = parse_args()
    config = _override(_read_config(args.config), args)
    exp = config["experiment"]
    env_cfg = config["environment"]
    net_cfg = config["network"]
    comm_cfg = config["communication"]
    train_cfg = config["mappo"]
    device = torch.device(exp.get("device", "cpu"))
    seed = int(exp.get("seed", 42))
    if comm_cfg.get("sentinel_id") != comm_cfg.get("vocab_size"):
        raise ValueError("sentinel_id must equal vocab_size for this channel/actor design.")
    if comm_cfg.get("message_delay") != 1:
        raise ValueError("This implementation supports exactly one timestep of message delay.")

    env = WarehouseEnv(
        grid_size=int(env_cfg["grid_size"]),
        num_agents=int(env_cfg["num_agents"]),
        max_steps=int(env_cfg["max_steps"]),
        reservation_timeout=int(env_cfg["reservation_timeout"]),
        include_goal_features=bool(env_cfg.get("include_goal_features", False)),
        progress_reward_scale=float(env_cfg.get("progress_reward_scale", 0.0)),
        progress_shaping_gamma=float(train_cfg.get("gamma", 0.99)),
        device=device,
    )
    _seed_everything(seed, env)
    channel = DiscreteBroadcastChannel(
        num_agents=env.num_agents,
        vocab_size=int(comm_cfg["vocab_size"]),
        device=device,
    )
    actor = SharedCommunicationActor(
        obs_dim=int(env.observation_spec["observation"].shape[-1]),
        num_agents=env.num_agents,
        num_actions=int(env.action_spec.n),
        vocab_size=int(comm_cfg["vocab_size"]),
        message_embedding_dim=int(comm_cfg["embedding_dim"]),
        hidden_dims=(int(net_cfg["hidden_dim"]),) * 2,
    ).to(device)
    critic = CommunicationCentralizedCritic(
        state_dim=int(env.observation_spec["global_state"].shape[-1]),
        num_agents=env.num_agents,
        vocab_size=int(comm_cfg["vocab_size"]),
        embedding_dim=int(comm_cfg["embedding_dim"]),
        hidden_dims=(int(net_cfg["hidden_dim"]),) * 2,
    ).to(device)
    mappo = CommunicationMAPPO(
        actor=actor,
        critic=critic,
        actor_lr=float(train_cfg["actor_lr"]),
        critic_lr=float(train_cfg["critic_lr"]),
        gamma=float(train_cfg["gamma"]),
        gae_lambda=float(train_cfg["gae_lambda"]),
        clip_eps=float(train_cfg["clip_eps"]),
        value_coef=float(train_cfg["value_coef"]),
        action_entropy_coef=float(train_cfg["action_entropy_coef"]),
        message_entropy_coef=float(train_cfg["message_entropy_coef"]),
        ppo_epochs=int(train_cfg["ppo_epochs"]),
        mini_batch_size=int(train_cfg["mini_batch_size"]),
        max_grad_norm=float(train_cfg["max_grad_norm"]),
        normalize_advantages=bool(train_cfg["normalize_advantages"]),
    )

    checkpoint_dir = Path(exp["checkpoint_dir"])
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = REPO_ROOT / checkpoint_dir
    start_update = 1
    recent_episodes: list[dict[str, float]] = []
    episode_return, episode_length = 0.0, 0
    if args.resume_from:
        payload = load_communication_checkpoint(
            args.resume_from,
            actor=actor,
            critic=critic,
            mappo=mappo,
            channel=channel,
            env=env,
            map_location=device,
        )
        _validate_resume_config(payload["config"], config)
        current_td = TensorDict(
            payload["current_tensordict"],
            batch_size=env.batch_size,
            device=device,
        )
        start_update = int(payload["update"]) + 1
        recent_episodes = payload["recent_episodes"]
        episode_return = float(payload["episode_return"])
        episode_length = int(payload["episode_length"])
        if episode_length < 0:
            raise ValueError("Invalid episode_length in checkpoint.")
        print(f"Resuming communication MAPPO at update {start_update}.")
    else:
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            raise FileExistsError(
                f"Refusing to overwrite existing run artifacts in {checkpoint_dir}. "
                "Choose a fresh --checkpoint-dir."
            )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        config_snapshot = checkpoint_dir / "training_config.yaml"
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required to preserve the run configuration.") from exc
        with config_snapshot.open("x", encoding="utf-8") as file:
            yaml.safe_dump(config, file, sort_keys=False)
        current_td = env.reset()
        channel.reset()

    total_updates = int(train_cfg["total_updates"])
    rollout_steps = int(train_cfg["rollout_steps"])
    save_interval = int(exp["save_interval"])
    log_interval = int(exp["log_interval"])
    if min(total_updates, rollout_steps, save_interval, log_interval) <= 0:
        raise ValueError("Update, rollout, save, and log intervals must be positive.")

    print(
        f"Communication MAPPO | seed={seed} | device={device} | "
        f"obs={actor.obs_dim} | mailbox={env.num_agents}x{env.num_agents} | "
        f"symbols={actor.vocab_size} | checkpoint_dir={checkpoint_dir}"
    )
    for update in range(start_update, total_updates + 1):
        (
            rollout,
            current_td,
            current_mailbox,
            finished,
            episode_return,
            episode_length,
            symbol_counts,
        ) = collect_communication_rollout(
            env,
            actor,
            channel,
            current_td,
            channel.get_mailbox(),
            rollout_steps,
            episode_return,
            episode_length,
        )
        recent_episodes.extend(finished)
        rollout = mappo.compute_advantages(rollout)
        metrics = mappo.update(rollout)

        if update % save_interval == 0 or update == total_updates:
            checkpoint_path = checkpoint_dir / f"communication_update_{update:04d}.pt"
            if checkpoint_path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing checkpoint: {checkpoint_path}"
                )
            save_communication_checkpoint(
                checkpoint_path,
                actor=actor,
                critic=critic,
                mappo=mappo,
                channel=channel,
                update=update,
                seed=seed,
                config=config,
                env=env,
                current_td=current_td,
                episode_return=episode_return,
                episode_length=episode_length,
                recent_episodes=recent_episodes,
            )
        if update % log_interval == 0 or update == start_update:
            window = recent_episodes[-20:]
            mean_return = float(np.mean([item["return"] for item in window])) if window else float("nan")
            mean_length = float(np.mean([item["length"] for item in window])) if window else float("nan")
            success = 100 * float(np.mean([item["completed"] for item in window])) if window else float("nan")
            standard_deliveries = float(np.mean([item["standard_deliveries"] for item in window])) if window else float("nan")
            heavy_deliveries = float(np.mean([item["heavy_deliveries"] for item in window])) if window else float("nan")
            frequencies = (symbol_counts.float() / symbol_counts.sum().clamp_min(1)).cpu().tolist()
            print(
                f"Update {update}/{total_updates} | EpRet={mean_return:.3f} "
                f"EpLen={mean_length:.1f} Success={success:.1f}% "
                f"StdDel={standard_deliveries:.3f} HeavyDel={heavy_deliveries:.3f} | "
                f"actor={metrics['loss/actor']:.4f} critic={metrics['loss/critic']:.4f} "
                f"KL={metrics['metrics/approx_kl']:.5f} clip={metrics['metrics/clip_fraction']:.3f} "
                f"H_action={metrics['entropy/action']:.4f} "
                f"H_message={metrics['entropy/message']:.4f} "
                f"logp_action={metrics['log_prob/action_mean']:.4f} "
                f"logp_message={metrics['log_prob/message_mean']:.4f} "
                f"V={metrics['value/mean']:.4f} symbols={frequencies}"
            )


if __name__ == "__main__":
    main()
