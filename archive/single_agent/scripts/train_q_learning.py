import csv
import pickle
from pathlib import Path

import numpy as np

from warehouse_marl.envs.warehouse import (
    WarehouseEnv,
    WarehouseConfig,
)
from warehouse_marl.agents.q_learning_agent import QLearningAgent

from warehouse_marl.reward_shaping import shaped_reward

'''
    configuration
'''

N_EPISODES = 1000
SEED = 42

config = WarehouseConfig(
    n_resources=1,
    max_steps=120,
)

env = WarehouseEnv(config=config)

agent = QLearningAgent(
    learning_rate=0.1,
    gamma=0.99,
    epsilon=1.0,
    epsilon_min=0.05,
    epsilon_decay=0.995,
    seed=SEED,
)


'''
    training
'''

history = []

for episode in range(N_EPISODES):

    # Same initial resource layout in every episode
    observation, info = env.reset(seed=SEED)

    terminated = False
    truncated = False

    total_reward = 0.0

    epsilon_used = agent.epsilon

    while not (terminated or truncated):

        # Select action
        action = agent.act(observation)

        # Interact with environment
        next_observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        training_reward = shaped_reward(
            reward=reward,
            observation=observation,
            next_observation=next_observation,
            gamma=agent.gamma,
            beta=1.0,
            terminated=terminated,
            truncated=truncated,
        )

        # Update Q-table
        agent.update(
            observation=observation,
            action=action,
            reward=training_reward,
            next_observation=next_observation,
            terminated=terminated,
            truncated=truncated,
        )

        total_reward += reward
        observation = next_observation

    # Store episode metrics
    history.append({
        "episode": episode + 1,
        "reward": total_reward,
        "delivered": info["delivered"],
        "steps": info["steps"],
        "epsilon": epsilon_used,
        "success": int(terminated),
    })

    # Reduce exploration
    agent.decay_epsilon()

    if (episode + 1) % 100 == 0:
        recent = history[-100:]

        avg_reward = np.mean([x["reward"] for x in recent])
        avg_delivered = np.mean([x["delivered"] for x in recent])
        success_rate = np.mean([x["success"] for x in recent])

        print(
            f"Episode {episode + 1:4d} | "
            f"Reward: {avg_reward:7.2f} | "
            f"Delivered: {avg_delivered:.2f} | "
            f"Success: {success_rate:.2%} | "
            f"Epsilon: {agent.epsilon:.3f} | "
            f"Q-table: {len(agent.q_table)} states"
        )


'''
    saving the results
'''

project_root = Path(__file__).resolve().parents[1]
results_dir = project_root / "results"
results_dir.mkdir(exist_ok=True)

csv_path = results_dir / "q_learning_training.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=history[0].keys(),
    )
    writer.writeheader()
    writer.writerows(history)


model_path = results_dir / "q_learning_model.pkl"

with open(model_path, "wb") as file:
    pickle.dump(agent.q_table, file)


env.close()

print("\nTraining completed.")
print(f"Q-table states: {len(agent.q_table)}")
print(f"Metrics saved to: {csv_path}")
print(f"Q-table saved to: {model_path}")
