from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

# Ensure `src/` is importable when running `python scripts/train.py` directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.critic import CentralizedCritic
from warehouse_marl.algorithms.losses import extract_team_reward
from warehouse_marl.algorithms.mappo import MAPPO
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.checkpoint import load_checkpoint, save_checkpoint, restore_rng_state


def load_yaml_config(config_path: str | Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load --config files; install pyyaml or pass CLI flags."
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def set_global_seeds(seed: int, env: WarehouseEnv) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env.set_seed(seed)


def parse_args() -> argparse.Namespace:
    # Pre-parse --config so YAML values can act as defaults over built-in defaults,
    # while explicit CLI flags still override YAML.
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_args, remaining = pre_parser.parse_known_args()

    cfg = load_yaml_config(pre_args.config)
    exp_cfg = cfg.get("experiment", {})
    env_cfg = cfg.get("environment", {})
    net_cfg = cfg.get("network", {})
    mappo_cfg = cfg.get("mappo", {})

    parser = argparse.ArgumentParser(
        parents=[pre_parser],
        description="Train shared-actor MAPPO on WarehouseEnv.",
    )
    parser.add_argument("--seed", type=int, default=exp_cfg.get("seed", 42))
    parser.add_argument("--device", type=str, default=exp_cfg.get("device", "cpu"))
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=exp_cfg.get("checkpoint_dir", "checkpoints/mappo"),
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=exp_cfg.get("save_interval", 50),
    )
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument(
        "--warm-start-from",
        type=str,
        default=None,
        help=(
            "Initialize actor, critic, and optimizer states from a checkpoint, "
            "then start a fresh environment (useful for older checkpoints)."
        ),
    )

    parser.add_argument("--grid-size", type=int, default=env_cfg.get("grid_size", 15))
    parser.add_argument("--num-agents", type=int, default=env_cfg.get("num_agents", 4))
    parser.add_argument("--max-steps", type=int, default=env_cfg.get("max_steps", 200))
    parser.add_argument(
        "--reservation-timeout",
        type=int,
        default=env_cfg.get("reservation_timeout", 25),
    )
    parser.add_argument(
        "--progress-reward-scale",
        type=float,
        default=env_cfg.get("progress_reward_scale", 0.0),
        help="Scale beta for potential-based reward shaping.",
    )
    parser.add_argument(
        "--progress-potential-mode",
        choices=("current", "task_aware"),
        default=env_cfg.get("progress_potential_mode", "current"),
        help="Select the global legacy or task-aware PBRS potential.",
    )
    parser.add_argument("--hidden-dim", type=int, default=net_cfg.get("hidden_dim", 128))
    parser.add_argument(
        "--total-updates",
        type=int,
        default=mappo_cfg.get("total_updates", 200),
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=mappo_cfg.get("rollout_steps", 400),
    )
    parser.add_argument(
        "--ppo-epochs",
        type=int,
        default=mappo_cfg.get("ppo_epochs", 4),
    )
    parser.add_argument(
        "--mini-batch-size",
        type=int,
        default=mappo_cfg.get("mini_batch_size", 64),
    )

    parser.add_argument("--actor-lr", type=float, default=mappo_cfg.get("actor_lr", 3e-4))
    parser.add_argument("--critic-lr", type=float, default=mappo_cfg.get("critic_lr", 3e-4))
    parser.add_argument("--gamma", type=float, default=mappo_cfg.get("gamma", 0.99))
    parser.add_argument("--gae-lambda", type=float, default=mappo_cfg.get("gae_lambda", 0.95))
    parser.add_argument("--clip-eps", type=float, default=mappo_cfg.get("clip_eps", 0.2))
    parser.add_argument("--value-coef", type=float, default=mappo_cfg.get("value_coef", 0.5))
    parser.add_argument(
        "--entropy-coef",
        type=float,
        default=mappo_cfg.get("entropy_coef", 0.01),
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=mappo_cfg.get("max_grad_norm", 0.5),
    )
    parser.add_argument(
        "--normalize-advantages",
        action="store_true",
        default=mappo_cfg.get("normalize_advantages", True),
    )
    parser.add_argument(
        "--no-normalize-advantages",
        action="store_false",
        dest="normalize_advantages",
    )

    parser.add_argument(
        "--log-interval",
        type=int,
        default=exp_cfg.get("log_interval", 10),
    )
    return parser.parse_args(remaining)


def _get_next_subtd(step_out: TensorDict) -> TensorDict:
    next_td = step_out.get("next", default=None)
    return next_td if isinstance(next_td, TensorDict) else step_out



def collect_rollout(
    env: WarehouseEnv,
    actor: SharedActor,
    current_td: TensorDict,
    rollout_steps: int,
    episode_return: float,
    episode_length: int,
) -> tuple[
    TensorDict,
    TensorDict,
    list[dict[str, float]],
    float,
    int,
]:
    """
    Collect transitions while preserving episode statistics across rollouts.

    episode_return and episode_length are persistent training state:
    they are reset only when an episode actually terminates or truncates.
    """
    step_records: list[TensorDict] = []
    completed_episodes: list[dict[str, float]] = []

    for _ in range(rollout_steps):
        with torch.no_grad():
            policy_td = actor(current_td.clone(), deterministic=False)

        step_input = current_td.clone()
        step_input.set("action", policy_td.get("action"))
        step_out = env.step(step_input)
        next_td = _get_next_subtd(step_out)

        next_global_state_t = next_td.get("global_state").detach().clone()
        reward_t = next_td.get("reward").detach().clone()
        done_t = next_td.get("done").detach().clone()
        terminated_t = next_td.get("terminated").detach().clone()
        truncated_t = next_td.get("truncated").detach().clone()

        record = TensorDict(
            {
                "observation": current_td.get("observation").detach().clone(),
                "action_mask": current_td.get("action_mask").detach().clone(),
                "global_state": current_td.get("global_state").detach().clone(),
                "next_global_state": next_global_state_t,
                "action": policy_td.get("action").detach().clone(),
                "sample_log_prob": policy_td.get("sample_log_prob").detach().clone(),
                "reward": reward_t,
                "reward_components": next_td.get("reward_components").detach().clone(),
                "event_counts": next_td.get("event_counts").detach().clone(),
                "done": done_t,
                "terminated": terminated_t,
                "truncated": truncated_t,
            },
            batch_size=torch.Size([]),
            device=env.device,
        )
        step_records.append(record)

        episode_return += float(extract_team_reward(reward_t).item())
        episode_length += 1

        is_done = bool(done_t.any().item())
        is_terminated = bool(terminated_t.any().item())

        if is_done:
            completed_episodes.append(
                {
                    "return": episode_return,
                    "length": float(episode_length),
                    # A horizon terminal ends the task without completing it.
                    "completed": 1.0 if env._mission_completed else 0.0,
                }
            )

            episode_return = 0.0
            episode_length = 0
            current_td = env.reset()

        else:
            next_state_dict: dict[str, torch.Tensor] = {}

            for key in ("observation", "global_state", "action_mask"):
                val = next_td.get(key, default=None)
                if val is None:
                    val = current_td.get(key)

                next_state_dict[key] = val.detach().clone()

            current_td = TensorDict(
                next_state_dict,
                batch_size=env.batch_size,
                device=env.device,
            )

    rollout = torch.stack(step_records, dim=0)

    return (
        rollout,
        current_td,
        completed_episodes,
        episode_return,
        episode_length,
    )



def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    ckpt_dir = Path(args.checkpoint_dir)

    if not ckpt_dir.is_absolute():
        ckpt_dir = REPO_ROOT / ckpt_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    
    env = WarehouseEnv(
        grid_size=args.grid_size,
        num_agents=args.num_agents,
        max_steps=args.max_steps,
        reservation_timeout=args.reservation_timeout,
        progress_reward_scale=args.progress_reward_scale,
        progress_shaping_gamma=args.gamma,
        progress_potential_mode=args.progress_potential_mode,
        device=device,
    )
    set_global_seeds(args.seed, env)

    obs_dim = env.observation_spec["observation"].shape[-1]
    state_dim = env.observation_spec["global_state"].shape[-1]
    num_actions = env.action_spec.n

    hidden_dims = (args.hidden_dim, args.hidden_dim)
    actor = SharedActor(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dims=hidden_dims,
    ).to(device)
    critic = CentralizedCritic(
        state_dim=state_dim,
        hidden_dims=hidden_dims,
    ).to(device)

    mappo = MAPPO(
        actor=actor,
        critic=critic,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        ppo_epochs=args.ppo_epochs,
        mini_batch_size=args.mini_batch_size,
        max_grad_norm=args.max_grad_norm,
        normalize_advantages=args.normalize_advantages,
    )

    
    start_update = 1
    recent_episodes: list[dict[str, float]] = []

    episode_return = 0.0
    episode_length = 0

    if args.resume_from and args.warm_start_from:
        raise ValueError("Use either --resume-from or --warm-start-from, not both.")

    if args.resume_from:
        ckpt = load_checkpoint(
            path=args.resume_from,
            actor=actor,
            critic=critic,
            mappo=mappo,
            map_location=device,
        )

        if ckpt.get("checkpoint_version") != 3:
            raise ValueError(
                "Unsupported checkpoint version. "
                "Exact training continuation requires checkpoint version 3."
            )

        required_fields = (
            "environment_state",
            "current_tensordict",
            "rng_state",
            "episode_return",
            "episode_length",
        )

        missing = [
            key for key in required_fields
            if key not in ckpt
        ]

        if missing:
            raise ValueError(
                "This checkpoint does not contain the state required "
                "for exact training continuation. Missing: "
                + ", ".join(missing)
            )

        env.load_state_dict(ckpt["environment_state"])

        current_td = TensorDict(
            ckpt["current_tensordict"],
            batch_size=env.batch_size,
            device=device,
        )

        recent_episodes = ckpt.get("recent_episodes", [])

        episode_return = float(ckpt["episode_return"])
        episode_length = int(ckpt["episode_length"])

        if episode_length < 0:
            raise ValueError("Invalid episode_length in checkpoint.")

        restore_rng_state(ckpt["rng_state"])
        
        start_update = int(ckpt["update"]) + 1

        print(
            f"Resuming training from update {start_update} "
            f"(checkpoint update={ckpt['update']})."
        )

    elif args.warm_start_from:
        ckpt = load_checkpoint(
            path=args.warm_start_from,
            actor=actor,
            critic=critic,
            mappo=mappo,
            map_location=device,
        )
        start_update = int(ckpt["update"]) + 1
        current_td = env.reset()

        print(
            f"Warm-starting from update {ckpt['update']}; "
            f"starting a fresh environment at update {start_update}."
        )

    else:
        current_td = env.reset()


    for update in range(start_update, args.total_updates + 1):
        (
            rollout,
            current_td,
            finished,
            episode_return,
            episode_length,
        ) = collect_rollout(
            env=env,
            actor=actor,
            current_td=current_td,
            rollout_steps=args.rollout_steps,
            episode_return=episode_return,
            episode_length=episode_length,
        )

        recent_episodes.extend(finished)

        rollout = mappo.compute_advantages(rollout)
        train_metrics = mappo.update(rollout)

        if update % args.save_interval == 0 or update == args.total_updates:
            save_checkpoint(
                path=ckpt_dir / f"mappo_update_{update:04d}.pt",
                actor=actor,
                critic=critic,
                mappo=mappo,
                update=update,
                seed=args.seed,
                config={
                    **vars(args),
                    "observation_dim": obs_dim,
                    "global_state_dim": state_dim,
                    "local_map_size": 7,
                    "action_masking": True,
                    "role_features": ["free", "owner", "supporter", "carrier"],
                    "heavy_pickup_geometry": "two_distinct_adjacent_cells",
                },
                env=env,
                current_td=current_td,
                recent_episodes=recent_episodes,
                episode_return=episode_return,
                episode_length=episode_length,
            )

        if update % args.log_interval == 0 or update == start_update:
            if recent_episodes:
                window = recent_episodes[-20:]
                mean_ret = float(np.mean([e["return"] for e in window]))
                mean_len = float(np.mean([e["length"] for e in window]))
                comp_rate = float(np.mean([e["completed"] for e in window])) * 100.0
            else:
                mean_ret = float("nan")
                mean_len = float("nan")
                comp_rate = float("nan")

            print(
                f"Update {update:4d}/{args.total_updates} | "
                f"EpRet: {mean_ret:7.2f} | "
                f"EpLen: {mean_len:5.1f} | "
                f"Success: {comp_rate:5.1f}% | "
                f"ActorLoss: {train_metrics.get('loss/actor', 0.0):7.4f} | "
                f"CriticLoss: {train_metrics.get('loss/critic', 0.0):7.4f} | "
                f"Entropy: {train_metrics.get('loss/entropy', 0.0):6.4f} | "
                f"r_base/event/done/PBRS: "
                f"{rollout.get('reward_components').mean(dim=0).tolist()} | "
                f"events: {rollout.get('event_counts').sum(dim=0).tolist()}"
            )


if __name__ == "__main__":
    main()
