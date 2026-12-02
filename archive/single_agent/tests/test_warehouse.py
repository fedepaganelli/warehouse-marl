from warehouse_marl.envs.warehouse import WarehouseConfig, WarehouseEnv


def test_time_limit():
    config = WarehouseConfig(max_steps=1, n_resources=1)
    env = WarehouseEnv(config)

    observation, info = env.reset(seed=42)

    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    assert observation["steps_remaining"][0] == 0
    assert truncated

    env.close()
