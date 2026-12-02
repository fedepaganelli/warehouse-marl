import pickle
from pathlib import Path

from warehouse_marl.envs.warehouse import (
    WarehouseEnv,
    WarehouseConfig,
)
from warehouse_marl.agents.q_learning_agent import QLearningAgent


SEED = 42

config = WarehouseConfig(
    n_resources=1,
    max_steps=120,
)

env = WarehouseEnv(config=config)

project_root = Path(__file__).resolve().parents[1]
model_path = project_root / "results" / "q_learning_model.pkl"

with open(model_path, "rb") as file:
    q_table = pickle.load(file)

agent = QLearningAgent(
    epsilon=0.0,
    seed=SEED,
)

agent.q_table = q_table

observation, info = env.reset(seed=SEED)

actions = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
}

terminated = False
truncated = False

print("step | position | carrying | action | reward")

while not (terminated or truncated):

    action = agent.act(observation)

    next_observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    print(
        f"{info['steps']:4d} | "
        f"{str(info['robot_pos']):8s} | "
        f"{str(info['carrying']):8s} | "
        f"{actions[action]:5s} | "
        f"{reward:6.2f}"
    )

    observation = next_observation

print("\nFinal result:")
print(info)

env.close()
