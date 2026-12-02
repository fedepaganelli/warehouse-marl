import numpy as np
import torch

from warehouse_marl.algos.dqn.replay_buffer import ReplayBuffer


buffer = ReplayBuffer(
    capacity=5,
    state_dim=902,
    seed=42,
)

# Insert 7 transitions into a buffer with capacity 5.
for i in range(7):
    state = np.full(902, i, dtype=np.float32)
    next_state = np.full(902, i + 1, dtype=np.float32)

    buffer.add(
        state=state,
        action=i % 4,
        reward=float(i),
        next_state=next_state,
        done=False,
    )

assert len(buffer) == 5

batch = buffer.sample(
    batch_size=3,
    device=torch.device("cpu"),
)

assert batch.states.shape == (3, 902)
assert batch.actions.shape == (3,)
assert batch.rewards.shape == (3,)
assert batch.next_states.shape == (3, 902)
assert batch.dones.shape == (3,)

print("Buffer size:", len(buffer))
print("Sampled states:", batch.states[:, 0])
print("Sampled actions:", batch.actions)

print("Replay Buffer test passed!")
