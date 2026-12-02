import pickle
from pathlib import Path

import numpy as np

from warehouse_marl.envs.warehouse import (
    WarehouseEnv,
    WarehouseConfig,
)
from warehouse_marl.agents.q_learning_agent import QLearningAgent
from warehouse_marl.agents.bfs_agent import BFSAgent


SEED = 42
N_EPISODES = 100

config = WarehouseConfig(
    n_resources=1,
    max_steps=120,
)

project_root = Path(__file__).resolve().parents[1]
model_path = project_root / "results" / "q_learning_model.pkl"

with open(model_path, "rb") as file:
    q_table = pickle.load(file)


def evaluate(agent, env):

    results = []

    for episode in range(N_EPISODES):

        observation, info = env.reset(seed=SEED)

        terminated = False
        truncated = False
        total_reward = 0.0

        while not (terminated or truncated):

            action = agent.act(observation)

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward

        results.append({
            "reward": total_reward,
            "delivered": info["delivered"],
            "steps": info["steps"],
            "success": terminated,
        })

    return results


def print_results(name, results):

    rewards = np.array([r["reward"] for r in results])
    steps = np.array([r["steps"] for r in results])
    delivered = np.array([r["delivered"] for r in results])
    success = np.array([r["success"] for r in results])

    print(f"\n========== {name} ==========")
    print(f"Success rate: {success.mean():.2%}")
    print(f"Average reward: {rewards.mean():.2f}")
    print(f"Average steps: {steps.mean():.2f}")
    print(f"Average delivered: {delivered.mean():.2f}")


env = WarehouseEnv(config=config)

q_agent = QLearningAgent(
    epsilon=0.0,
    seed=SEED,
)

q_agent.q_table = q_table

bfs_agent = BFSAgent()

q_results = evaluate(q_agent, env)
bfs_results = evaluate(bfs_agent, env)

print_results("Q-LEARNING SHAPED", q_results)
print_results("BFS", bfs_results)

env.close()
