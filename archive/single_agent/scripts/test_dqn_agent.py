import numpy as np

from warehouse_marl.envs.warehouse import (
    WarehouseConfig,
    WarehouseEnv,
)

from warehouse_marl.algos.dqn.dqn_agent import DQNAgent


config = WarehouseConfig(
    n_resources=1,
    max_steps=120,
)

env = WarehouseEnv(config)

agent = DQNAgent(
    max_steps=config.max_steps,
    batch_size=4,
    learning_starts=4,
    buffer_capacity=100,
    target_update_freq=2,
    seed=42,
)

observation, info = env.reset(seed=42)

# Test preprocessing
state = agent.preprocess(observation)

assert state.shape == (902,)
assert state.dtype == np.float32

# Test action selection
action = agent.act(observation)

assert env.action_space.contains(action)

# Collect transitions and perform learning
for _ in range(10):

    action = agent.act(observation)

    next_observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    agent.remember(
        observation,
        action,
        reward,
        next_observation,
        terminated,
        truncated,
    )

    loss = agent.learn()

    if terminated or truncated:
        observation, info = env.reset()
    else:
        observation = next_observation

assert len(agent.replay_buffer) == 10
assert agent.gradient_steps > 0
assert loss is not None

print("State shape:", state.shape)
print("Replay buffer size:", len(agent.replay_buffer))
print("Gradient steps:", agent.gradient_steps)
print("Last loss:", loss)

print("DQN Agent test passed!")

env.close()
