from warehouse_marl.envs.warehouse import (
    WarehouseConfig,
    WarehouseEnv,
)

from warehouse_marl.reward_shaping import (
    potential,
    shaped_reward,
)


def test_shaped_reward_formula():
    config = WarehouseConfig(
        n_resources=1,
        max_steps=120,
    )

    env = WarehouseEnv(config=config)

    try:
        observation, info = env.reset(seed=42)

        phi_initial = potential(observation)

        next_observation, reward, terminated, truncated, info = (
            env.step(3)
        )

        phi_next = potential(next_observation)

        modified_reward = shaped_reward(
            reward=reward,
            observation=observation,
            next_observation=next_observation,
            gamma=0.99,
            beta=1.0,
            terminated=terminated,
            truncated=truncated,
        )

        expected_reward = (
            reward + 0.99 * phi_next - phi_initial
        )

        assert abs(modified_reward - expected_reward) < 1e-8

    finally:
        env.close()
