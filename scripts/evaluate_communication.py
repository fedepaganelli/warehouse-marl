from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (SRC_DIR, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate import (  # noqa: E402
    ACTION_NAMES,
    _build_next_eval_td,
    _classify_step_actions,
    _count_resource_events,
    _extract_env_snapshot,
    _get_next_subtd,
    set_eval_seeds,
)
from warehouse_marl.algorithms.communication_actor import SharedCommunicationActor  # noqa: E402
from warehouse_marl.algorithms.losses import extract_team_reward  # noqa: E402
from warehouse_marl.communication.channel import DiscreteBroadcastChannel  # noqa: E402
from warehouse_marl.environments.warehouse_env import WarehouseEnv  # noqa: E402


DEFAULT_SEEDS = (123, 124, 125, 126, 127)
NUM_SYMBOLS = 8
REFERENCE_METRICS = {
    "deterministic": {
        "episode_return": (13.520, 0.734),
        "completion_rate_pct": (0.0, 0.0),
        "standard_deliveries": (0.684, 0.050),
        "heavy_deliveries": (0.768, 0.054),
        "blocked_moves": (201.844, 13.874),
        "ineffective_interactions": (315.004, 4.741),
        "noop_agent_steps": (0.332, 0.455),
        "unproductive_agent_steps": (517.180, 11.603),
        "episode_length": (200.0, 0.0),
    },
    "stochastic": {
        "episode_return": (17.031, 0.310),
        "completion_rate_pct": (0.0, 0.0),
        "standard_deliveries": (0.880, 0.060),
        "heavy_deliveries": (0.988, 0.011),
        "blocked_moves": (92.764, 3.002),
        "ineffective_interactions": (146.528, 4.103),
        "noop_agent_steps": (40.856, 1.147),
        "unproductive_agent_steps": (280.148, 2.370),
        "episode_length": (200.0, 0.0),
    },
}
METRIC_LABELS = {
    "episode_return": "Episode return",
    "completion_rate_pct": "Mission completion (%)",
    "standard_deliveries": "Standard deliveries / episode",
    "heavy_deliveries": "Heavy deliveries / episode",
    "total_deliveries": "Total deliveries / episode",
    "episode_length": "Episode length (steps)",
    "blocked_moves": "Blocked moves / episode",
    "ineffective_interactions": "Ineffective INTERACT / episode",
    "noop_agent_steps": "NOOP actions / episode",
    "unproductive_agent_steps": "Total unproductive agent steps / episode",
    "noop_actions": "NOOP actions / episode",
    "unproductive_steps": "Total unproductive agent steps / episode",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate communication-enabled MAPPO.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--episodes-per-seed", type=int, default=50)
    parser.add_argument(
        "--mode", choices=("both", "deterministic", "stochastic"), default="both"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--csv", type=Path, default=REPO_ROOT / "results/mappo_communication_eval.csv"
    )
    parser.add_argument(
        "--markdown", type=Path, default=REPO_ROOT / "results/mappo_communication_eval.md"
    )
    args = parser.parse_args()
    if args.episodes_per_seed <= 0 or not args.seeds:
        parser.error("--episodes-per-seed must be positive and at least one seed is required.")
    return args


def load_evaluation_system(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, Any], WarehouseEnv, SharedCommunicationActor, DiscreteBroadcastChannel]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if checkpoint.get("model_type") != "communication_mappo":
        raise ValueError(
            "Expected model_type='communication_mappo'; "
            f"received {checkpoint.get('model_type')!r}."
        )
    if checkpoint.get("checkpoint_version") != 1:
        raise ValueError("Unsupported communication checkpoint version.")
    config = checkpoint.get("config")
    model_config = checkpoint.get("model_config")
    if not isinstance(config, dict) or not isinstance(model_config, dict):
        raise ValueError("Communication checkpoint is missing config/model_config metadata.")
    env_config = config.get("environment", {})
    train_config = config.get("mappo", {})
    communication_config = config.get("communication", {})
    required_env = {
        "grid_size": 15,
        "num_agents": 4,
        "max_steps": 200,
        "reservation_timeout": 25,
        "include_goal_features": False,
        "progress_reward_scale": 0.1,
    }
    mismatches = {
        key: (env_config.get(key), expected)
        for key, expected in required_env.items()
        if env_config.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"Checkpoint environment does not match reference protocol: {mismatches}")
    if communication_config.get("vocab_size") != 8 or communication_config.get("sentinel_id") != 8:
        raise ValueError("Checkpoint must use 8 symbols and sentinel ID 8.")
    if communication_config.get("embedding_dim") != 8 or communication_config.get("message_delay") != 1:
        raise ValueError("Checkpoint communication dimensions/delay are incompatible.")

    env = WarehouseEnv(
        grid_size=15,
        num_agents=4,
        max_steps=200,
        reservation_timeout=25,
        include_goal_features=False,
        progress_reward_scale=0.1,
        progress_shaping_gamma=float(train_config.get("gamma", 0.99)),
        device=device,
    )
    if env.observation_spec["observation"].shape[-1] != model_config.get("observation_dim"):
        raise ValueError("Checkpoint Actor observation dimension does not match WarehouseEnv.")
    if env.observation_spec["global_state"].shape[-1] != model_config.get("critic_state_dim"):
        raise ValueError("Checkpoint Critic state dimension does not match WarehouseEnv.")
    if model_config.get("num_agents") != env.num_agents or model_config.get("num_actions") != env.action_spec.n:
        raise ValueError("Checkpoint agent/action dimensions do not match WarehouseEnv.")
    if model_config.get("vocab_size") != 8 or model_config.get("actor_message_embedding_dim") != 8:
        raise ValueError("Checkpoint Actor communication dimensions are incompatible.")

    actor = SharedCommunicationActor(
        obs_dim=int(model_config["observation_dim"]),
        num_agents=int(model_config["num_agents"]),
        num_actions=int(model_config["num_actions"]),
        vocab_size=int(model_config["vocab_size"]),
        message_embedding_dim=int(model_config["actor_message_embedding_dim"]),
        hidden_dims=tuple(model_config["actor_hidden_dims"]),
    ).to(device)
    actor.load_state_dict(checkpoint["actor_state_dict"])
    actor.eval()
    channel = DiscreteBroadcastChannel(num_agents=4, vocab_size=8, device=device)
    return checkpoint, env, actor, channel


def empirical_entropy(counts: np.ndarray) -> float:
    total = int(counts.sum())
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0].astype(np.float64) / total
    return float(-(probabilities * np.log2(probabilities)).sum())


def evaluate_episode(
    env: WarehouseEnv,
    actor: SharedCommunicationActor,
    channel: DiscreteBroadcastChannel,
    deterministic: bool,
    capture_trace: bool = False,
) -> dict[str, Any]:
    current_td = env.reset()
    mailbox = channel.reset()
    totals = {
        "blocked_moves": 0,
        "wasted_interact_agent_steps": 0,
        "noop_agent_steps": 0,
        "unproductive_agent_steps": 0,
        "standard_deliveries": 0,
        "heavy_deliveries": 0,
    }
    episode_return = 0.0
    episode_steps = 0
    symbol_counts = np.zeros((env.num_agents, NUM_SYMBOLS), dtype=np.int64)
    first_mailboxes: list[list[list[int]]] = []
    sent_messages: list[list[int]] = []
    terminated = False
    truncated = False

    while True:
        if capture_trace:
            first_mailboxes.append(mailbox.detach().cpu().tolist())
        before = _extract_env_snapshot(current_td)
        policy_td = TensorDict(
            {
                "observation": current_td.get("observation"),
                "received_messages": mailbox,
            },
            batch_size=(env.num_agents,),
            device=env.device,
        )
        with torch.no_grad():
            policy_td = actor(policy_td, deterministic=deterministic)
        actions = policy_td.get("action")
        messages = policy_td.get("message")
        for agent_id, message_id in enumerate(messages.detach().cpu().tolist()):
            symbol_counts[agent_id, message_id] += 1
        if capture_trace:
            sent_messages.append(messages.detach().cpu().tolist())

        action_input = current_td.clone()
        action_input.set("action", actions)
        next_td = _get_next_subtd(env.step(action_input))
        next_mailbox = channel.deliver(messages)
        after = _extract_env_snapshot(next_td)

        action_metrics = _classify_step_actions(env, current_td, actions, before, after)
        totals["blocked_moves"] += action_metrics["blocked_moves"]
        totals["wasted_interact_agent_steps"] += action_metrics["wasted_interact_agent_steps"]
        totals["noop_agent_steps"] += action_metrics["noop_agent_steps"]
        totals["unproductive_agent_steps"] += action_metrics["unproductive_agent_steps"]
        events = _count_resource_events(env, before, after)
        totals["standard_deliveries"] += events["standard_deliveries"]
        totals["heavy_deliveries"] += events["heavy_deliveries"]
        episode_return += float(extract_team_reward(next_td.get("reward")).item())
        episode_steps += 1
        terminated = bool(next_td.get("terminated").any().item())
        truncated = bool(next_td.get("truncated").any().item())
        if bool(next_td.get("done").any().item()):
            break
        current_td = _build_next_eval_td(env, next_td, current_td)
        mailbox = next_mailbox

    delivered = totals["standard_deliveries"] + totals["heavy_deliveries"]
    result: dict[str, Any] = {
        "episode_return": episode_return,
        "episode_length": episode_steps,
        "completed": int(bool(env._mission_completed)),
        "terminated": int(terminated),
        "truncated": int(truncated),
        **totals,
        "ineffective_interactions": totals["wasted_interact_agent_steps"],
        "total_deliveries": delivered,
        "symbol_counts": symbol_counts,
        "message_entropy_bits": empirical_entropy(symbol_counts.sum(axis=0)),
        "distinct_symbols": int(np.count_nonzero(symbol_counts.sum(axis=0))),
    }
    for agent_id in range(env.num_agents):
        result[f"message_entropy_agent_{agent_id}"] = empirical_entropy(symbol_counts[agent_id])
    if capture_trace:
        result["received_mailbox_trace"] = first_mailboxes
        result["sent_message_trace"] = sent_messages
    return result


def summarize_seed(mode: str, seed: int, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    if not episodes:
        raise ValueError("Cannot summarize an empty evaluation.")
    row: dict[str, Any] = {
        "mode": mode,
        "seed": seed,
        "episodes": len(episodes),
        "completion_rate_pct": 100 * statistics.mean(item["completed"] for item in episodes),
    }
    numeric_metrics = (
        "episode_return", "episode_length", "standard_deliveries", "heavy_deliveries",
        "total_deliveries", "blocked_moves", "ineffective_interactions",
        "noop_agent_steps", "unproductive_agent_steps", "message_entropy_bits",
        "distinct_symbols",
    )
    for metric in numeric_metrics:
        row[metric] = statistics.mean(float(item[metric]) for item in episodes)
    symbol_counts = np.stack([item["symbol_counts"] for item in episodes]).sum(axis=0)
    for symbol in range(NUM_SYMBOLS):
        row[f"symbol_{symbol}_count"] = int(symbol_counts[:, symbol].sum())
        row[f"symbol_{symbol}_frequency"] = float(
            symbol_counts[:, symbol].sum() / max(symbol_counts.sum(), 1)
        )
        for agent_id in range(4):
            row[f"agent_{agent_id}_symbol_{symbol}_count"] = int(symbol_counts[agent_id, symbol])
            row[f"agent_{agent_id}_symbol_{symbol}_frequency"] = float(
                symbol_counts[agent_id, symbol] / max(symbol_counts[agent_id].sum(), 1)
            )
    row["distinct_symbols_used"] = int(np.count_nonzero(symbol_counts.sum(axis=0)))
    for agent_id in range(4):
        row[f"message_entropy_agent_{agent_id}"] = statistics.mean(
            float(item[f"message_entropy_agent_{agent_id}"]) for item in episodes
        )
    return row


def aggregate_seed_rows(rows: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    metrics = [key for key, value in rows[0].items() if isinstance(value, (int, float)) and key not in {"seed", "episodes"} and not key.endswith("_count")]
    result = {}
    for metric in metrics:
        values = [float(row[metric]) for row in rows]
        result[metric] = (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0)
    return result


def evaluate_modes(
    checkpoint_path: str | Path,
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
    episodes_per_seed: int = 50,
    modes: tuple[str, ...] = ("deterministic", "stochastic"),
    device: str | torch.device = "cpu",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, tuple[float, float]]]]:
    checkpoint, env, actor, channel = load_evaluation_system(checkpoint_path, device)
    all_rows: dict[str, list[dict[str, Any]]] = {}
    aggregates: dict[str, dict[str, tuple[float, float]]] = {}
    for mode in modes:
        deterministic = mode == "deterministic"
        rows = []
        for seed in seeds:
            set_eval_seeds(int(seed), env)
            episodes = [
                evaluate_episode(env, actor, channel, deterministic=deterministic)
                for _ in range(episodes_per_seed)
            ]
            seed_row = summarize_seed(mode, int(seed), episodes)
            rows.append(seed_row)
            print(
                f"Evaluated {mode} seed {seed}: completion="
                f"{seed_row['completion_rate_pct']:.1f}% deliveries="
                f"{seed_row['total_deliveries']:.3f} unproductive="
                f"{seed_row['unproductive_agent_steps']:.3f} message_H="
                f"{seed_row['message_entropy_bits']:.3f} bits",
                flush=True,
            )
        all_rows[mode] = rows
        aggregates[mode] = aggregate_seed_rows(rows)
    return all_rows, aggregates


def write_csv(path: Path, rows_by_mode: dict[str, list[dict[str, Any]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [row for mode_rows in rows_by_mode.values() for row in mode_rows]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    rows_by_mode: dict[str, list[dict[str, Any]]],
    aggregates: dict[str, dict[str, tuple[float, float]]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Communication MAPPO evaluation",
        "",
        f"- Checkpoint: `{checkpoint_path}` (update {checkpoint.get('update')})",
        f"- Model type: `{checkpoint.get('model_type')}`",
        "- Environment: 15×15, four agents, 200-step horizon, reservation timeout 25.",
        "- Observation: 60 local features; goal features disabled; shaping scale 0.1, gamma 0.99.",
        "- Protocol: one broadcast symbol per sender, one-step delay; mailbox reset each episode.",
        f"- Seeds: {', '.join(str(row['seed']) for row in rows_by_mode[next(iter(rows_by_mode))])}; "
        f"{rows_by_mode[next(iter(rows_by_mode))][0]['episodes']} episodes per seed and policy mode.",
        "- Reported uncertainty: mean ± sample standard deviation over five per-seed aggregates.",
        "- Episode returns include shaped rewards and are compared only against the matched shaped reference.",
        "",
        "## Results by mode",
        "",
    ]
    metric_order = (
        "episode_return", "completion_rate_pct", "standard_deliveries", "heavy_deliveries",
        "total_deliveries", "blocked_moves", "ineffective_interactions", "noop_agent_steps",
        "unproductive_agent_steps", "episode_length",
    )
    for mode, rows in rows_by_mode.items():
        lines.extend([f"### {mode.title()}", "", "| Metric | Mean ± SD across seeds |", "|---|---:|"])
        for metric in metric_order:
            mean, sd = aggregates[mode][metric]
            lines.append(f"| {METRIC_LABELS[metric]} | {mean:.3f} ± {sd:.3f} |")
        lines.extend(["", "Per-seed results:", "", "| Seed | Completion % | Return | Std. deliveries | Heavy deliveries | Blocked | Ineffective interact | NOOP | Unproductive | Length |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for row in rows:
            lines.append(
                f"| {row['seed']} | {row['completion_rate_pct']:.1f} | {row['episode_return']:.3f} "
                f"| {row['standard_deliveries']:.3f} | {row['heavy_deliveries']:.3f} "
                f"| {row['blocked_moves']:.3f} | {row['ineffective_interactions']:.3f} "
                f"| {row['noop_agent_steps']:.3f} | {row['unproductive_agent_steps']:.3f} "
                f"| {row['episode_length']:.2f} |"
            )
        lines.append("")
    lines.extend([
        "## Communication diagnostics",
        "",
        "Message IDs are treated as learned categorical tokens; no semantic meaning is assigned.",
        "",
        "| Mode | Seed | Empirical message entropy (bits) | Distinct symbols used | Per-agent empirical entropy (bits) | Symbol frequencies (IDs 0–7) |",
        "|---|---:|---:|---:|---|---|",
    ])
    for mode, rows in rows_by_mode.items():
        for row in rows:
            agents = ", ".join(f"A{i}: {row[f'message_entropy_agent_{i}']:.3f}" for i in range(4))
            frequencies = ", ".join(f"{row[f'symbol_{symbol}_frequency']:.3f}" for symbol in range(8))
            lines.append(f"| {mode} | {row['seed']} | {row['message_entropy_bits']:.3f} | {row['distinct_symbols_used']} | {agents} | {frequencies} |")

    lines.extend([
        "",
        "### Per-agent symbol frequencies",
        "",
        "| Mode | Seed | Agent | Symbol frequencies (IDs 0–7) |",
        "|---|---:|---:|---|",
    ])
    for mode, rows in rows_by_mode.items():
        for row in rows:
            for agent_id in range(4):
                frequencies = ", ".join(
                    f"{row[f'agent_{agent_id}_symbol_{symbol}_frequency']:.3f}"
                    for symbol in range(8)
                )
                lines.append(
                    f"| {mode} | {row['seed']} | {agent_id} | {frequencies} |"
                )

    lines.extend(["", "## Comparison with no-communication reference", ""])
    lines.append("The no-communication update-400 checkpoint used the same five seeds and 50 episodes per seed. Reference mean ± SD across seeds:")
    lines.extend(["", "| Metric | Deterministic reference | Stochastic reference |", "|---|---:|---:|"])
    for metric in metric_order:
        if metric not in REFERENCE_METRICS["deterministic"]:
            continue
        det_mean, det_sd = REFERENCE_METRICS["deterministic"][metric]
        stoch_mean, stoch_sd = REFERENCE_METRICS["stochastic"][metric]
        lines.append(f"| {METRIC_LABELS[metric]} | {det_mean:.3f} ± {det_sd:.3f} | {stoch_mean:.3f} ± {stoch_sd:.3f} |")
    lines.extend([
        "",
        "The centralized heuristic's 250/250 success result is a separate feasibility reference with privileged global-state access; it is not an equivalent decentralized learned policy.",
        "",
        "## Interpretation and limitations",
        "",
        "This evaluation measures one trained seed over five environment seeds. It does not establish training-seed robustness. Deterministic and stochastic policies are separate execution modes; symbol-frequency distributions can differ substantially between them. Mission completion must be judged from the measured completion rates, not returns or message entropy alone.",
        "",
        "The communication protocol supplies previous-step messages to decentralized actors. It does not provide direct access to other agents' private observations. The centralized Critic is used only during training.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    checkpoint, *_ = load_evaluation_system(args.checkpoint, args.device)
    modes = ("deterministic", "stochastic") if args.mode == "both" else (args.mode,)
    rows, aggregates = evaluate_modes(
        args.checkpoint,
        seeds=args.seeds,
        episodes_per_seed=args.episodes_per_seed,
        modes=modes,
        device=args.device,
    )
    write_csv(args.csv, rows)
    write_markdown(args.markdown, args.checkpoint, checkpoint, rows, aggregates)
    for mode in modes:
        aggregate = aggregates[mode]
        print(
            f"{mode}: completion={aggregate['completion_rate_pct'][0]:.1f}% | "
            f"deliveries={aggregate['total_deliveries'][0]:.3f} | "
            f"unproductive={aggregate['unproductive_agent_steps'][0]:.3f} | "
            f"message entropy={aggregate['message_entropy_bits'][0]:.3f} bits"
        )
    print(f"CSV: {args.csv}\nMarkdown: {args.markdown}")


if __name__ == "__main__":
    main()
