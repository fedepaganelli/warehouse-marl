from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ReplayBatch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor


class ReplayBuffer:

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        seed: int | None = None,
    ):
        self.capacity = capacity
        self.state_dim = state_dim

        self.states = np.zeros(
            (capacity, state_dim), dtype=np.float32
        )
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros(
            (capacity, state_dim), dtype=np.float32
        )
        self.dones = np.zeros(capacity, dtype=np.float32)

        self.position = 0
        self.size = 0

        self.rng = np.random.default_rng(seed)

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:

        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = float(done)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> ReplayBatch:

        if batch_size > self.size:
            raise ValueError(
                "Not enough experiences in replay buffer."
            )

        indices = self.rng.choice(
            self.size,
            size=batch_size,
            replace=False,
        )

        return ReplayBatch(
            states=torch.as_tensor(
                self.states[indices], device=device
            ),
            actions=torch.as_tensor(
                self.actions[indices], device=device
            ),
            rewards=torch.as_tensor(
                self.rewards[indices], device=device
            ),
            next_states=torch.as_tensor(
                self.next_states[indices], device=device
            ),
            dones=torch.as_tensor(
                self.dones[indices], device=device
            ),
        )

    def __len__(self) -> int:
        return self.size
