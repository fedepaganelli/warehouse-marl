from warehouse_marl.envs.warehouse import WarehouseEnv
from warehouse_marl.envs.renderer import WarehouseRenderer
from warehouse_marl.agents.bfs_agent import BFSAgent

def main():

    env = WarehouseEnv()
    renderer = WarehouseRenderer()
    agent = BFSAgent()

    observation, info = env.reset(seed=42)

    renderer.render(observation, info)

    terminated = False
    truncated = False

    total_reward = 0.0

    while not (terminated or truncated):

        action = agent.act(observation)

        observation, reward, terminated, truncated, info = env.step(action)

        total_reward += reward

        renderer.render(observation, info)

    print("\nEpisode finished.")
    print(f"Delivered resources: {info['delivered']}")
    print(f"Steps: {info['steps']}")
    print(f"Total reward: {total_reward:.2f}")
    print(f"Terminated: {terminated}")
    print(f"Truncated: {truncated}")

    renderer.close()
    env.close()



if __name__ == "__main__":
    main()
