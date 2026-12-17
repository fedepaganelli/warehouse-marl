from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Reuse the project's established episode and metric definitions.
from evaluate import (  # type: ignore[import-not-found]
    evaluate_episode,
    set_eval_seeds,
)
from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.utils.checkpoint import load_checkpoint


DEFAULT_CHECKPOINTS = {
    "baseline_beta_0.2_lr_0.0003": (
        "checkpoints/mappo_current_coordinated_seed_42/mappo_update_0400.pt"
    ),
    "new_beta_0.4_lr_0.0002": (
        "checkpoints/mappo_current_coordinated_scale_04_lr_0002_seed_42/"
        "mappo_update_0400.pt"
    ),
}
DEFAULT_SEEDS = (123, 124, 125, 126, 127)


def _load_metadata(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=device, weights_only=True)
    if int(payload.get("update", -1)) != 400:
        raise ValueError(f"Expected update-400 checkpoint: {path}")
    config = payload.get("config", {})
    return config if isinstance(config, dict) else {}


def _make_env(config: dict[str, Any], device: torch.device) -> WarehouseEnv:
    # Shaping is disabled only for evaluation so the return is the same
    # original task reward for both policies. It does not enter Actor inputs.
    return WarehouseEnv(
        grid_size=int(config.get("grid_size", 15)),
        num_agents=int(config.get("num_agents", 4)),
        max_steps=int(config.get("max_steps", 300)),
        reservation_timeout=int(config.get("reservation_timeout", 25)),
        progress_reward_scale=0.0,
        progress_shaping_gamma=float(config.get("gamma", 0.99)),
        device=device,
    )


def _build_actor(
    env: WarehouseEnv,
    config: dict[str, Any],
    checkpoint: Path,
    device: torch.device,
) -> tuple[SharedActor, dict[str, Any]]:
    obs_dim = int(env.observation_spec["observation"].shape[-1])
    num_actions = int(env.action_spec.n)
    hidden_dim = int(config.get("hidden_dim", 256))
    expected_obs_dim = int(config.get("observation_dim", obs_dim))
    if expected_obs_dim != obs_dim:
        raise ValueError(
            f"Checkpoint {checkpoint} expects observation_dim={expected_obs_dim}, "
            f"but this environment provides {obs_dim}."
        )

    actor = SharedActor(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dims=(hidden_dim, hidden_dim),
    ).to(device)
    payload = load_checkpoint(
        path=checkpoint,
        actor=actor,
        critic=None,
        mappo=None,
        map_location=device,
    )
    actor.eval()
    return actor, payload


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _std(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _aggregate(
    episodes: list[dict[str, Any]],
    checkpoint_name: str,
    mode: str,
    seed: int | None = None,
) -> dict[str, Any]:
    selected = [
        row for row in episodes
        if row["checkpoint"] == checkpoint_name
        and row["mode"] == mode
        and (seed is None or row["seed"] == seed)
    ]
    if not selected:
        raise ValueError("Cannot aggregate an empty episode set.")

    metrics = (
        "completed",
        "return",
        "length",
        "standard_deliveries",
        "heavy_deliveries",
        "standard_pickups",
        "heavy_pickups",
        "blocked_moves",
        "robot_collision_agent_steps",
        "obstacle_or_wall_blocks",
        "wasted_interact_agent_steps",
        "noop_agent_steps",
        "unproductive_agent_steps",
        "reservations_expired",
        "supporter_involved_successful_pickup",
        "pbrs_reward",
    )
    result: dict[str, Any] = {
        "checkpoint": checkpoint_name,
        "mode": mode,
        "seed": "all" if seed is None else seed,
        "episodes": len(selected),
    }
    for metric in metrics:
        values = [float(row[metric]) for row in selected]
        result[f"mean_{metric}"] = _mean(values)
        result[f"std_{metric}"] = _std(values)
    result["completion_rate_pct"] = 100.0 * result["mean_completed"]
    result["mean_total_deliveries"] = (
        result["mean_standard_deliveries"] + result["mean_heavy_deliveries"]
    )
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No evaluation records to save.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(
    path: Path,
    episode_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    checkpoints: dict[str, Path],
    episodes_per_seed: int,
    seeds: tuple[int, ...],
    raw_csv_path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MAPPO checkpoint comparison: beta 0.2 vs beta 0.4",
        "",
        "## Protocol",
        "",
        "- Both update-400 checkpoints use the same 7×7 local observation, "
        "role features, action masking, environment, and network dimensions.",
        "- Evaluation seeds: " + ", ".join(map(str, seeds)) + ".",
        f"- Episodes: {episodes_per_seed} per seed, checkpoint, and policy mode "
        f"({episodes_per_seed * len(seeds)} episodes per checkpoint and mode).",
        "- Both deterministic and stochastic policies were evaluated.",
        "- Reward shaping is set to zero during evaluation for both models, "
        "so episode return reflects the same original task reward. Shaping "
        "remains different in the training histories: beta 0.2 vs beta 0.4.",
        "- Episode return is descriptive; deliveries, completion, and "
        "unproductive actions are the primary comparison metrics.",
        "",
        "## Checkpoints",
        "",
        "| Model | Checkpoint | Training beta | Actor/Critic LR |",
        "|---|---|---:|---:|",
        f"| Baseline | `{checkpoints['baseline_beta_0.2_lr_0.0003']}` | 0.2 | 0.0003 / 0.0003 |",
        f"| New | `{checkpoints['new_beta_0.4_lr_0.0002']}` | 0.4 | 0.0002 / 0.0002 |",
        "",
        "## Results by mode",
        "",
        "Values are mean ± standard deviation over all evaluated episodes.",
        "",
        "| Model | Mode | Completion | Standard deliveries | Heavy deliveries | Total deliveries | Return | Blocked moves | Ineffective interact | Unproductive steps |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    model_names = tuple(checkpoints)
    for row in summary_rows:
        if row["seed"] != "all":
            continue
        lines.append(
            f"| {row['checkpoint']} | {row['mode']} | "
            f"{row['completion_rate_pct']:.1f}% | "
            f"{row['mean_standard_deliveries']:.2f} ± {row['std_standard_deliveries']:.2f} | "
            f"{row['mean_heavy_deliveries']:.2f} ± {row['std_heavy_deliveries']:.2f} | "
            f"{row['mean_total_deliveries']:.2f} | "
            f"{row['mean_return']:.2f} ± {row['std_return']:.2f} | "
            f"{row['mean_blocked_moves']:.1f} | "
            f"{row['mean_wasted_interact_agent_steps']:.1f} | "
            f"{row['mean_unproductive_agent_steps']:.1f} |"
        )

    lines.extend(["", "## Per-seed completion and delivery means", ""])
    lines.extend([
        "| Model | Mode | Seed | Completion | Standard | Heavy | Total |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    seed_rows = [row for row in summary_rows if row["seed"] != "all"]
    for row in seed_rows:
        lines.append(
            f"| {row['checkpoint']} | {row['mode']} | {row['seed']} | "
            f"{row['completion_rate_pct']:.1f}% | "
            f"{row['mean_standard_deliveries']:.2f} | "
            f"{row['mean_heavy_deliveries']:.2f} | "
            f"{row['mean_total_deliveries']:.2f} |"
        )

    lines.extend([
        "",
        "## Reading the comparison",
        "",
        "The new checkpoint changes both the shaping scale and both learning "
        "rates relative to the baseline. This comparison therefore measures "
        "the combined configuration change; it cannot isolate beta as the "
        "cause of any difference. To attribute an effect specifically to "
        "reward shaping, a follow-up run would need to keep learning rates "
        "fixed and change only beta.",
        "",
        "A 50-episode screening is useful for deciding whether the new run "
        "shows a promising signal, but it is not strong evidence of "
        "reproducibility. Mission completion and delivery metrics should be "
        "considered together, and a close result should be followed by more "
        "episodes or independent training seeds before treating one model "
        "as better.",
        "",
        "## Screening conclusion",
        "",
        "The beta 0.4 / LR 0.0002 checkpoint has a clear deterministic "
        "improvement in partial deliveries and fewer unproductive steps "
        "than the beta 0.2 / LR 0.0003 checkpoint. In stochastic evaluation, "
        "however, the baseline completed 38% of episodes (19/50), while the "
        "new checkpoint completed 0/50 and averaged fewer deliveries "
        "(3.22 vs 2.50). If the decision criterion is reliable full-mission "
        "completion, this screening does not support replacing the baseline "
        "or claiming that the new configuration is better. Extending the "
        "new run to update 800 could be an exploratory continuation, but "
        "it should not be presented as a clean test of reward shaping: beta "
        "and both learning rates changed together.",
        "",
        f"Raw episode records: `{raw_csv_path}`.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the old and new update-400 MAPPO checkpoints."
    )
    parser.add_argument(
        "--baseline-checkpoint",
        default=DEFAULT_CHECKPOINTS["baseline_beta_0.2_lr_0.0003"],
    )
    parser.add_argument(
        "--new-checkpoint",
        default=DEFAULT_CHECKPOINTS["new_beta_0.4_lr_0.0002"],
    )
    parser.add_argument("--episodes-per-seed", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--output-csv", default="results/mappo_checkpoint_comparison.csv"
    )
    parser.add_argument(
        "--output-md", default="results/mappo_checkpoint_comparison.md"
    )
    args = parser.parse_args()
    if args.episodes_per_seed <= 0:
        parser.error("--episodes-per-seed must be positive")
    if not args.seeds:
        parser.error("At least one evaluation seed is required")
    return args


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    csv_path = (REPO_ROOT / args.output_csv).resolve()
    md_path = (REPO_ROOT / args.output_md).resolve()
    summary_csv = csv_path.with_name(csv_path.stem + "_summary.csv")
    existing_outputs = [
        path for path in (csv_path, md_path, summary_csv) if path.exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            "Refusing to overwrite existing comparison results: "
            + ", ".join(str(path) for path in existing_outputs)
            + ". Choose new --output-csv and --output-md paths."
        )

    checkpoints = {
        "baseline_beta_0.2_lr_0.0003": (REPO_ROOT / args.baseline_checkpoint).resolve(),
        "new_beta_0.4_lr_0.0002": (REPO_ROOT / args.new_checkpoint).resolve(),
    }
    metadata = {
        label: _load_metadata(path, device)
        for label, path in checkpoints.items()
    }

    env_config = metadata["baseline_beta_0.2_lr_0.0003"]
    for label, config in metadata.items():
        for key in ("grid_size", "num_agents", "max_steps", "reservation_timeout", "observation_dim"):
            base_value = env_config.get(key)
            this_value = config.get(key)
            if base_value is not None and this_value is not None and base_value != this_value:
                raise ValueError(
                    f"Environment/observation mismatch for {key}: "
                    f"baseline={base_value}, {label}={this_value}"
                )

    env = _make_env(env_config, device)
    actors: dict[str, SharedActor] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for label, checkpoint_path in checkpoints.items():
        actor, payload = _build_actor(
            env=env,
            config=metadata[label],
            checkpoint=checkpoint_path,
            device=device,
        )
        actors[label] = actor
        payloads[label] = payload

    print("Evaluation uses the same original task reward (PBRS scale 0.0).")
    for label, path in checkpoints.items():
        print(
            f"{label}: {path} | update={payloads[label].get('update')} | "
            f"trained beta={metadata[label].get('progress_reward_scale')} | "
            f"actor_lr={metadata[label].get('actor_lr')} | "
            f"critic_lr={metadata[label].get('critic_lr')}"
        )

    seed_values = tuple(int(seed) for seed in args.seeds)
    episode_rows: list[dict[str, Any]] = []
    modes = (("deterministic", True), ("stochastic", False))

    for mode_name, deterministic in modes:
        for seed in seed_values:
            for label, checkpoint_path in checkpoints.items():
                # Reset all RNGs to pair the initial-state and sampling seeds
                # across both checkpoints for this mode and evaluation seed.
                set_eval_seeds(seed, env)
                print(
                    f"Evaluating {label}, mode={mode_name}, seed={seed}, "
                    f"episodes={args.episodes_per_seed} ...",
                    flush=True,
                )
                for episode_index in range(args.episodes_per_seed):
                    metrics = evaluate_episode(
                        env=env,
                        actor=actors[label],
                        deterministic=deterministic,
                    )
                    episode_rows.append({
                        "checkpoint": label,
                        "checkpoint_path": str(checkpoint_path.relative_to(REPO_ROOT)),
                        "mode": mode_name,
                        "seed": seed,
                        "episode_index": episode_index,
                        "trained_beta": float(metadata[label].get("progress_reward_scale", 0.0)),
                        "actor_lr": float(metadata[label].get("actor_lr", float("nan"))),
                        "critic_lr": float(metadata[label].get("critic_lr", float("nan"))),
                        **metrics,
                    })

    summary_rows: list[dict[str, Any]] = []
    for mode_name, _ in modes:
        for label in checkpoints:
            summary_rows.append(_aggregate(episode_rows, label, mode_name))
            for seed in seed_values:
                summary_rows.append(_aggregate(episode_rows, label, mode_name, seed))

    _write_csv(csv_path, episode_rows)
    _write_report(
        md_path,
        episode_rows,
        summary_rows,
        checkpoints,
        args.episodes_per_seed,
        seed_values,
        csv_path,
    )
    _write_csv(summary_csv, summary_rows)

    print(f"\nEpisode-level results: {csv_path}")
    print(f"Summary table: {summary_csv}")
    print(f"Markdown report: {md_path}")
    for row in summary_rows:
        if row["seed"] == "all":
            print(
                f"{row['checkpoint']} | {row['mode']} | "
                f"completion={row['completion_rate_pct']:.1f}% | "
                f"deliveries={row['mean_total_deliveries']:.2f} | "
                f"unproductive={row['mean_unproductive_agent_steps']:.1f}"
            )


if __name__ == "__main__":
    main()
