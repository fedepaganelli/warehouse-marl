
import pickle
from pathlib import Path

from warehouse_marl.envs.warehouse import (
    WarehouseEnv,
    WarehouseConfig,
)
from warehouse_marl.agents.bfs_agent import BFSAgent
from warehouse_marl.agents.q_learning_agent import QLearningAgent


SEED = 42

config = WarehouseConfig(
    n_resources=1,
    max_steps=120,
)

project_root = Path(__file__).resolve().parents[1]
model_path = project_root / "results" / "q_learning_model.pkl"


def run_episode(agent, env, seed):

    observation, info = env.reset(seed=seed)

    terminated = False
    truncated = False
    total_reward = 0.0

    while not (terminated or truncated):

        action = agent.act(observation)

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

    return {
        "reward": total_reward,
        "delivered": info["delivered"],
        "steps": info["steps"],
        "carrying": info["carrying"],
        "success": terminated,
        "truncated": truncated,
    }


env = WarehouseEnv(config=config)

# Inspect the initial layout
observation, info = env.reset(seed=SEED)

resource_yx = observation["grid"][1].nonzero()
resource_pos = (
    int(resource_yx[1][0]),
    int(resource_yx[0][0]),
)

print("Initial layout")
print(f"Robot: {info['robot_pos']}")
print(f"Resource: {resource_pos}")
print(f"Station: {info['station_pos']}")


# Test BFS
print("\n========== BFS ==========")

bfs_result = run_episode(
    BFSAgent(),
    env,
    SEED,
)

print(bfs_result)


# Load trained Q-table
with open(model_path, "rb") as file:
    q_table = pickle.load(file)

q_agent = QLearningAgent(
    epsilon=0.0,
    seed=SEED,
)

q_agent.q_table = q_table

print("\n========== Q-LEARNING ==========")

q_result = run_episode(
    q_agent,
    env,
    SEED,
)

print(q_result)

env.close()
