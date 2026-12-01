from warehouse_marl.envs.warehouse import WarehouseEnv

env = WarehouseEnv()

observation, info = env.reset(seed=42)

print("Initial information:")
print(info)

print("\nObservation shapes:")
print("Grid:", observation["grid"].shape)
print("Carrying:", observation["carrying"].shape)

print("\nAction space:")
print(env.action_space)

# Execute 10 random actions
for i in range(10):

    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    print(
        f"Step {i + 1}: "
        f"Action={action}, "
        f"Reward={reward:.2f}, "
        f"Position={info['robot_pos']}"
    )

print("\nFinal information:")
print(info)
