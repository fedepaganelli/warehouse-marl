from warehouse_marl.envs.warehouse import WarehouseEnv
from warehouse_marl.envs.renderer import WarehouseRenderer


def main():

    env = WarehouseEnv()
    renderer = WarehouseRenderer()

    observation, info = env.reset(seed=42)

    renderer.render(observation, info)

    terminated = False
    truncated = False

    while not (terminated or truncated):

        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = env.step(action)

        renderer.render(observation, info)

    print("\nEpisode finished.")
    print(f"Delivered resources: {info['delivered']}")
    print(f"Steps: {info['steps']}")

    renderer.close()
    env.close()


if __name__ == "__main__":
    main()
