from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for import_dir in (SRC_DIR, SCRIPTS_DIR):
    if str(import_dir) not in sys.path:
        sys.path.insert(0, str(import_dir))

from evaluate import (  # noqa: E402
    _build_next_eval_td,
    _classify_step_actions,
    _count_resource_events,
    _extract_env_snapshot,
    _get_next_subtd,
    _get_productive_interactors,
    set_eval_seeds,
)
from warehouse_marl.environments.warehouse_env import WarehouseEnv  # noqa: E402
from warehouse_marl.heuristics.controller import (  # noqa: E402
    CentralizedHeuristicController,
)


DEFAULT_SEEDS = (123, 124, 125, 126, 127)
AGGREGATE_METRICS = (
    "completion_rate_pct",
    "standard_deliveries_per_episode",
    "heavy_deliveries_per_episode",
    "total_deliveries_per_episode",
    "episode_length",
    "blocked_moves_per_episode",
    "ineffective_interactions_per_episode",
    "episodes_ending_incomplete",
    "terminated_incomplete_episodes",
    "reservation_timeouts_per_episode",
    "max_blocked_streak",
    "max_ineffective_interact_streak",
    "episodes_with_stuck_streak",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the centralized rule-based warehouse controller."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Environment seeds (default: 123 124 125 126 127).",
    )
    parser.add_argument(
        "--episodes-per-seed",
        type=int,
        default=50,
        help="Number of episodes for each seed (default: 50).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Episode horizon (default: 200).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=REPO_ROOT / "results" / "heuristic_baseline_eval.csv",
        help="Destination for per-seed aggregate CSV.",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=REPO_ROOT / "results" / "heuristic_baseline_eval.md",
        help="Destination for the evaluation report.",
    )
    args = parser.parse_args()
    if not args.seeds:
        parser.error("At least one seed is required.")
    if args.episodes_per_seed <= 0:
        parser.error("--episodes-per-seed must be greater than zero.")
    if args.max_steps <= 0:
        parser.error("--max-steps must be greater than zero.")
    return args


def evaluate_episode(
    env: WarehouseEnv,
    controller: CentralizedHeuristicController,
    episode_index: int,
) -> dict[str, Any]:
    current_td = env.reset()
    totals = {
        "blocked_moves": 0,
        "ineffective_interactions": 0,
        "reservation_timeouts": 0,
    }
    blocked_streak = [0] * env.num_agents
    ineffective_interact_streak = [0] * env.num_agents
    longest_blocked_streak = 0
    longest_ineffective_streak = 0
    terminated = False
    truncated = False
    steps = 0

    for _ in range(env.max_steps):
        before = _extract_env_snapshot(current_td)
        actions = controller.act(current_td)

        transition = current_td.clone()
        transition.set("action", actions)
        next_td = _get_next_subtd(env.step(transition))
        after = _extract_env_snapshot(next_td)

        action_metrics = _classify_step_actions(
            env=env,
            prev_td=current_td,
            actions=actions,
            before=before,
            after=after,
        )
        totals["blocked_moves"] += action_metrics["blocked_moves"]

        productive_agents = _get_productive_interactors(
            env=env,
            before=before,
            after=after,
            actions=actions,
        )
        for agent_id, action in enumerate(actions.tolist()):
            if action == env.INTERACT and agent_id not in productive_agents:
                totals["ineffective_interactions"] += 1
                ineffective_interact_streak[agent_id] += 1
            else:
                ineffective_interact_streak[agent_id] = 0
            longest_ineffective_streak = max(
                longest_ineffective_streak,
                ineffective_interact_streak[agent_id],
            )

            if action_metrics["blocked_by_agent"][agent_id]:
                blocked_streak[agent_id] += 1
            else:
                blocked_streak[agent_id] = 0
            longest_blocked_streak = max(
                longest_blocked_streak,
                blocked_streak[agent_id],
            )

        resource_events = _count_resource_events(
            env=env,
            before=before,
            after=after,
        )
        totals["reservation_timeouts"] += resource_events[
            "reservations_expired"
        ]

        steps += 1
        terminated = bool(next_td.get("terminated").any().item())
        truncated = bool(next_td.get("truncated").any().item())
        if bool(next_td.get("done").any().item()):
            break
        current_td = _build_next_eval_td(
            env=env,
            next_td=next_td,
            fallback_td=current_td,
        )

    final_status = next_td.get("resource_status").detach().cpu().tolist()
    final_types = next_td.get("resource_types").detach().cpu().tolist()
    delivered_ids = [
        resource_id
        for resource_id, status in enumerate(final_status)
        if int(status) == env.DELIVERED
    ]
    undelivered_ids = [
        resource_id
        for resource_id, status in enumerate(final_status)
        if int(status) != env.DELIVERED
    ]
    standard_deliveries = sum(
        int(final_status[resource_id]) == env.DELIVERED
        and int(final_types[resource_id]) == env.STANDARD
        for resource_id in range(env.num_resources)
    )
    heavy_deliveries = sum(
        int(final_status[resource_id]) == env.DELIVERED
        and int(final_types[resource_id]) == env.HEAVY
        for resource_id in range(env.num_resources)
    )
    mission_completed = bool(env._mission_completed)

    return {
        "episode": episode_index,
        "completed": int(mission_completed),
        "terminated": int(terminated),
        "truncated": int(truncated),
        "length": steps,
        "standard_deliveries": standard_deliveries,
        "heavy_deliveries": heavy_deliveries,
        "total_deliveries": len(delivered_ids),
        "blocked_moves": totals["blocked_moves"],
        "ineffective_interactions": totals["ineffective_interactions"],
        "reservation_timeouts": totals["reservation_timeouts"],
        "max_blocked_streak": longest_blocked_streak,
        "max_ineffective_interact_streak": longest_ineffective_streak,
        "episodes_with_stuck_streak": int(
            longest_blocked_streak >= 10 or longest_ineffective_streak >= 10
        ),
        "terminated_incomplete": int(terminated and not mission_completed),
        "episodes_ending_incomplete": int(not mission_completed),
        "delivered_resource_ids": ";".join(map(str, delivered_ids)),
        "undelivered_resource_ids": ";".join(map(str, undelivered_ids)),
        "resource_delivered": [
            int(int(status) == env.DELIVERED) for status in final_status
        ],
    }


def evaluate_seed(seed: int, episodes: int, max_steps: int) -> list[dict[str, Any]]:
    env = WarehouseEnv(
        grid_size=15,
        num_agents=4,
        max_steps=max_steps,
        reservation_timeout=25,
        include_goal_features=False,
        progress_reward_scale=0.1,
        progress_shaping_gamma=0.99,
        device="cpu",
    )
    set_eval_seeds(seed, env)
    controller = CentralizedHeuristicController(env)
    results = []
    for episode_index in range(1, episodes + 1):
        episode = evaluate_episode(env, controller, episode_index)
        episode["seed"] = seed
        results.append(episode)
    return results


def _mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def _summarize_seed(seed: int, episodes: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(episodes)
    summary: dict[str, Any] = {
        "seed": seed,
        "episodes": count,
        "completed_episodes": sum(row["completed"] for row in episodes),
        "completion_rate_pct": 100.0
        * sum(row["completed"] for row in episodes)
        / count,
        "episodes_ending_incomplete": sum(
            row["episodes_ending_incomplete"] for row in episodes
        ),
        "terminated_incomplete_episodes": sum(
            row["terminated_incomplete"] for row in episodes
        ),
    }
    for source, target in (
        ("standard_deliveries", "standard_deliveries_per_episode"),
        ("heavy_deliveries", "heavy_deliveries_per_episode"),
        ("total_deliveries", "total_deliveries_per_episode"),
        ("length", "episode_length"),
        ("blocked_moves", "blocked_moves_per_episode"),
        ("ineffective_interactions", "ineffective_interactions_per_episode"),
        ("reservation_timeouts", "reservation_timeouts_per_episode"),
        ("max_blocked_streak", "max_blocked_streak"),
        (
            "max_ineffective_interact_streak",
            "max_ineffective_interact_streak",
        ),
        ("episodes_with_stuck_streak", "episodes_with_stuck_streak"),
    ):
        summary[target] = _mean([float(row[source]) for row in episodes])

    for resource_id in range(4):
        delivered = sum(
            row["resource_delivered"][resource_id] for row in episodes
        )
        summary[f"resource_{resource_id}_delivered_episodes"] = delivered
        summary[f"resource_{resource_id}_undelivered_episodes"] = count - delivered
    return summary


def _aggregate_across_seeds(
    seed_summaries: list[dict[str, Any]],
) -> dict[str, tuple[float, float]]:
    aggregate = {}
    for metric in AGGREGATE_METRICS:
        values = [float(summary[metric]) for summary in seed_summaries]
        sd = statistics.stdev(values) if len(values) > 1 else 0.0
        aggregate[metric] = (_mean(values), float(sd))
    return aggregate


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    path: Path,
    *,
    seeds: list[int],
    episodes_per_seed: int,
    max_steps: int,
    seed_summaries: list[dict[str, Any]],
    aggregate: dict[str, tuple[float, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    total_episodes = len(seeds) * episodes_per_seed
    completed_mean, _ = aggregate["completion_rate_pct"]
    if completed_mean >= 100.0:
        conclusion = (
            "The centralized heuristic completed the full mission in every "
            "evaluated episode under this setup. This is empirical evidence "
            "that the mission is feasible within the configured horizon."
        )
    elif completed_mean > 0.0:
        conclusion = (
            "The heuristic completed the full mission in some episodes, so "
            "the mission is empirically feasible within the configured "
            "horizon, though not reliably solved by this controller."
        )
    else:
        conclusion = (
            "This controller did not complete the full mission in the "
            "evaluated episodes. That is not proof that the environment is "
            "impossible: assignment choices, coordination, path conflicts, "
            "and the finite horizon can limit this heuristic."
        )

    labels = {
        "completion_rate_pct": "Mission completion rate (%)",
        "standard_deliveries_per_episode": "Standard deliveries / episode",
        "heavy_deliveries_per_episode": "Heavy deliveries / episode",
        "total_deliveries_per_episode": "Total deliveries / episode",
        "episode_length": "Episode length (steps)",
        "blocked_moves_per_episode": "Blocked moves / episode",
        "ineffective_interactions_per_episode": "Ineffective INTERACT / episode",
        "episodes_ending_incomplete": "Episodes ending incomplete / seed",
        "terminated_incomplete_episodes": "Terminated incomplete episodes / seed",
        "reservation_timeouts_per_episode": "Reservation timeouts / episode",
        "max_blocked_streak": "Longest blocked-action streak / episode",
        "max_ineffective_interact_streak": "Longest ineffective INTERACT streak / episode",
        "episodes_with_stuck_streak": "Episodes with a stuck streak ≥10 / seed",
    }

    lines = [
        "# Centralized heuristic feasibility baseline",
        "",
        "## Controller",
        "",
        "The deterministic controller reads the complete environment TensorDict "
        "and returns one of the existing six actions for each robot. It does "
        "not use a neural network, learned communication, or direct state "
        "mutation. The Python WarehouseEnv remains the only simulator.",
        "",
        "Standard resources are assigned to one free robot. Heavy resources "
        "are assigned an owner and a distinct supporter. For a new heavy task, "
        "the owner waits on the resource cell until the supporter reaches an "
        "adjacent cell; both then interact on the same step. Existing valid "
        "reservations retain their owner and supporter where possible. Carriers "
        "always prioritize delivery to the station.",
        "",
        "Routes use BFS over the obstacle map supplied by the environment. "
        "Movement planning reserves destination cells in priority order, "
        "treats cells occupied at the beginning of a step as unavailable, and "
        "therefore prevents same-cell conflicts and head-on swaps. Idle robots "
        "clear active task cells such as the delivery station when needed.",
        "",
        "## Evaluation setup",
        "",
        f"- Seeds: {', '.join(map(str, seeds))}",
        f"- Episodes per seed: {episodes_per_seed} ({total_episodes} total)",
        f"- Warehouse: 15×15, four robots, {max_steps}-step horizon",
        "- Environment settings match the reference: reservation timeout 25, "
        "60-dimensional local observation, goal features disabled, shaping "
        "scale 0.1 and gamma 0.99.",
        "- Returns are omitted; metrics count task outcomes and action events "
        "directly rather than comparing reward trajectories.",
        "- Metrics are reported as the mean of per-seed aggregates ± sample "
        "standard deviation across seeds.",
        "",
        "## Results",
        "",
        "| Metric | Mean ± SD across seeds |",
        "| --- | ---: |",
    ]
    for metric in AGGREGATE_METRICS:
        mean, sd = aggregate[metric]
        lines.append(f"| {labels[metric]} | {mean:.3f} ± {sd:.3f} |")

    lines.extend(
        [
            "",
            "### Resource delivery coverage",
            "",
            "| Resource | Type | Episodes delivered | Episodes undelivered |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    resource_types = ("standard", "standard", "heavy", "heavy")
    for resource_id, resource_type in enumerate(resource_types):
        delivered = sum(
            int(row[f"resource_{resource_id}_delivered_episodes"])
            for row in seed_summaries
        )
        undelivered = total_episodes - delivered
        lines.append(
            f"| R{resource_id} | {resource_type} | {delivered}/{total_episodes} | "
            f"{undelivered}/{total_episodes} |"
        )

    lines.extend(
        [
            "",
            "## Limitations and conclusion",
            "",
            "This is a centralized feasibility baseline with global state "
            "access, unlike the decentralized MAPPO Actor. Its deterministic "
            "greedy assignment and priority-based reservations do not solve "
            "general multi-agent pathfinding optimally. A reservation can also "
            "expire if its participants cannot coordinate before the timeout.",
            "",
            conclusion,
            "",
            "The CSV contains one aggregate row per seed, including per-resource "
            "delivery coverage and stuck-action diagnostics.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    seed_summaries = []
    total_iterations = len(args.seeds) * args.episodes_per_seed
    completed_iterations = 0

    for seed in args.seeds:
        episodes = evaluate_seed(seed, args.episodes_per_seed, args.max_steps)
        seed_summaries.append(_summarize_seed(seed, episodes))
        completed_iterations += len(episodes)
        summary = seed_summaries[-1]
        print(
            f"Seed {seed}: completion={summary['completion_rate_pct']:.1f}% | "
            f"deliveries={summary['total_deliveries_per_episode']:.2f}/episode | "
            f"blocked={summary['blocked_moves_per_episode']:.1f}/episode | "
            f"ineffective INTERACT="
            f"{summary['ineffective_interactions_per_episode']:.1f}/episode "
            f"({completed_iterations}/{total_iterations} episodes)"
        )

    aggregate = _aggregate_across_seeds(seed_summaries)
    csv_rows = seed_summaries
    write_csv(args.csv, csv_rows)
    write_report(
        args.markdown,
        seeds=args.seeds,
        episodes_per_seed=args.episodes_per_seed,
        max_steps=args.max_steps,
        seed_summaries=seed_summaries,
        aggregate=aggregate,
    )

    print(f"\nCSV: {args.csv}")
    print(f"Report: {args.markdown}")
    print(
        "Mission completion across seeds: "
        f"{aggregate['completion_rate_pct'][0]:.2f}% ± "
        f"{aggregate['completion_rate_pct'][1]:.2f}%"
    )


if __name__ == "__main__":
    main()
