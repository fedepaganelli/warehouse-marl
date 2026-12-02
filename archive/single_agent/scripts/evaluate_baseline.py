import numpy as np

from warehouse_marl.envs.warehouse import WarehouseEnv
from warehouse_marl.agents.bfs_agent import BFSAgent
from warehouse_marl.agents.random_agent import RandomAgent


def evaluate_agent(agent, n_episodes=100):

    env = WarehouseEnv()
    results = []

    for episode in range(n_episodes):

        observation, info = env.reset(seed=episode)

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
            "delivered": info["delivered"],
            "steps": info["steps"],
            "reward": total_reward,
            "success": terminated,
            "truncated": truncated,
        })

    env.close()

    delivered = np.array([r["delivered"] for r in results])
    steps = np.array([r["steps"] for r in results])
    rewards = np.array([r["reward"] for r in results])

    success_rate = np.mean([r["success"] for r in results])
    truncation_rate = np.mean([r["truncated"] for r in results])

    print(f"Episodes: {n_episodes}")
    print(f"Success rate: {success_rate:.2%}")
    print(f"Truncation rate: {truncation_rate:.2%}")
    print(f"Average delivered: {delivered.mean():.2f}")
    print(f"Average steps: {steps.mean():.2f}")
    print(f"Average reward: {rewards.mean():.2f}")
    print(f"Minimum delivered: {delivered.min()}")
    print(f"Maximum delivered: {delivered.max()}")


if __name__ == "__main__":

    print("========== RANDOM AGENT ==========")
    evaluate_agent(RandomAgent(seed=42), n_episodes=100)

    print("\n========== BFS AGENT ==========")
    evaluate_agent(BFSAgent(), n_episodes=100)