import torch

from warehouse_marl.algos.dqn.network import QNetwork


network = QNetwork()

# Simulate a batch of 8 observations.
batch = torch.zeros((8, 902), dtype=torch.float32)

q_values = network(batch)

print("Input shape:", batch.shape)
print("Output shape:", q_values.shape)
print("Q-values:\n", q_values)

assert q_values.shape == (8, 4)

print("DQN network test passed!")
