
import csv
from pathlib import Path

import numpy as np
import torch

from warehouse_marl.envs.warehouse import (
    WarehouseConfig,
    WarehouseEnv,
)
from warehouse_marl.algos.dqn.dqn_agent import DQNAgent

from warehouse_marl.agents.bfs_agent import BFSAgent


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
N_TRAIN_EPISODES = 1000
N_EVAL_EPISODES = 200

DEVICE = "cpu"

MODEL_PATH = Path("results/dqn_model.pt")
RESULTS_PATH = Path("results/dqn_evaluation.csv")

EVAL_SEEDS = range(
    SEED + N_TRAIN_EPISODES + 1,
    SEED + N_TRAIN_EPISODES + 1 + N_EVAL_EPISODES,
)


# --------------------------------------------------
# Environment
# --------------------------------------------------

config = WarehouseConfig(
    n_resources=1,
    max_steps=120,
)

env = WarehouseEnv(config)


# --------------------------------------------------
# Load DQN
# --------------------------------------------------

dqn = DQNAgent(
    max_steps=config.max_steps,
    epsilon=0.0,
    epsilon_min=0.0,
    epsilon_decay=1.0,
    seed=SEED,
    device=DEVICE,
)

try:
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
except TypeError:
    # Compatibility with older PyTorch versions
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
    )

dqn.online_network.load_state_dict(
    checkpoint["online_network"]
)

dqn.online_network.eval()
dqn.epsilon = 0.0


# --------------------------------------------------
# BFS
# --------------------------------------------------

bfs = BFSAgent()


# --------------------------------------------------
# Evaluation function
# --------------------------------------------------

def evaluate_episode(agent, seed):

    observation, info = env.reset(seed=seed)

    total_reward = 0.0
    steps = 0

    for _ in range(config.max_steps):

        action = agent.act(observation)

        (
            next_observation,
            reward,
            terminated,
            truncated,
            info,
        ) = env.step(action)

        total_reward += reward
        steps += 1

        observation = next_observation

        if terminated or truncated:
            break

    delivered = int(info["delivered"])
    success = int(delivered >= 1)

    return {
        "reward": total_reward,
        "delivered": delivered,
        "success": success,
        "steps": steps,
    }


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

results = {
    "DQN": [],
    "BFS": [],
}

try:

    for index, seed in enumerate(EVAL_SEEDS, start=1):

        dqn_result = evaluate_episode(dqn, seed)
        bfs_result = evaluate_episode(bfs, seed)

        results["DQN"].append(dqn_result)
        results["BFS"].append(bfs_result)

        if index % 20 == 0:
            print(
                f"Evaluated {index}/{N_EVAL_EPISODES} episodes"
            )

    # ----------------------------------------------
    # Save episode-level results
    # ----------------------------------------------

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with RESULTS_PATH.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "seed",
                "agent",
                "reward",
                "delivered",
                "success",
                "steps",
            ],
        )

        writer.writeheader()

        for i, seed in enumerate(EVAL_SEEDS):

            for agent_name in ("DQN", "BFS"):

                writer.writerow({
                    "seed": seed,
                    "agent": agent_name,
                    **results[agent_name][i],
                })

    # ----------------------------------------------
    # Aggregate metrics
    # ----------------------------------------------

    def print_metrics(name, episodes):

        success = np.array([
            x["success"] for x in episodes
        ])

        rewards = np.array([
            x["reward"] for x in episodes
        ])

        delivered = np.array([
            x["delivered"] for x in episodes
        ])

        steps_success = [
            x["steps"]
            for x in episodes
            if x["success"]
        ]

        print(f"\n{name}")
        print("-" * 40)
        print(f"Success rate:      {success.mean():.2%}")
        print(f"Mean reward:       {rewards.mean():.3f}")
        print(f"Mean delivered:    {delivered.mean():.3f}")
        print(
            "Mean steps (successful):",
            f"{np.mean(steps_success):.2f}"
            if steps_success else "N/A"
        )
        print(f"Successful:        {success.sum()}/{len(success)}")
        print(f"Failed:            {len(success) - success.sum()}")

    print("\n========== EVALUATION RESULTS ==========")

    print_metrics("DQN", results["DQN"])
    print_metrics("BFS", results["BFS"])

    dqn_success = np.array([
        x["success"] for x in results["DQN"]
    ])

    bfs_success = np.array([
        x["success"] for x in results["BFS"]
    ])

    print("\n========== PAIRED COMPARISON ==========")
    print(
        "Both successful:",
        np.sum((dqn_success == 1) & (bfs_success == 1))
    )
    print(
        "DQN succeeds, BFS fails:",
        np.sum((dqn_success == 1) & (bfs_success == 0))
    )
    print(
        "BFS succeeds, DQN fails:",
        np.sum((dqn_success == 0) & (bfs_success == 1))
    )
    print(
        "Both fail:",
        np.sum((dqn_success == 0) & (bfs_success == 0))
    )

    print(f"\nResults saved to: {RESULTS_PATH}")

finally:
    env.close()
