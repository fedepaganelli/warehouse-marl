import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from warehouse_marl.algos.dqn.network import QNetwork
from warehouse_marl.algos.dqn.replay_buffer import ReplayBuffer


class DQNAgent:

    def __init__(
        self,
        max_steps: int,
        state_dim: int = 902,
        n_actions: int = 4,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        buffer_capacity: int = 50_000,
        batch_size: int = 64,
        learning_starts: int = 1000,
        target_update_freq: int = 1000,
        seed: int | None = None,
        device: str = "cpu",
    ):

        self.device = torch.device(device)

        self.state_dim = state_dim
        self.n_actions = n_actions
        self.max_steps = max_steps

        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_update_freq = target_update_freq

        self.rng = np.random.default_rng(seed)

        # Online and target networks
        self.online_network = QNetwork(
            input_dim=state_dim,
            n_actions=n_actions,
        ).to(self.device)

        self.target_network = QNetwork(
            input_dim=state_dim,
            n_actions=n_actions,
        ).to(self.device)

        self.target_network.load_state_dict(
            self.online_network.state_dict()
        )

        self.target_network.eval()

        # Optimizer and loss
        self.optimizer = optim.Adam(
            self.online_network.parameters(),
            lr=learning_rate,
        )

        self.loss_fn = nn.SmoothL1Loss()

        # Experience replay
        self.replay_buffer = ReplayBuffer(
            capacity=buffer_capacity,
            state_dim=state_dim,
            seed=seed,
        )

        self.gradient_steps = 0

    def preprocess(self, observation: dict) -> np.ndarray:

        grid = observation["grid"].astype(np.float32).flatten()

        carrying = np.asarray(
            observation["carrying"],
            dtype=np.float32,
        ).flatten()

        steps_remaining = np.asarray(
            observation["steps_remaining"],
            dtype=np.float32,
        ).flatten()

        steps_remaining /= self.max_steps

        state = np.concatenate([
            grid,
            carrying,
            steps_remaining,
        ])

        return state.astype(np.float32)

    def act(self, observation: dict) -> int:

        # Epsilon-greedy exploration
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))

        state = self.preprocess(observation)

        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        self.online_network.eval()

        with torch.no_grad():
            q_values = self.online_network(state_tensor)

        self.online_network.train()

        values = q_values.squeeze(0).cpu().numpy()

        # Random tie-breaking
        best_actions = np.flatnonzero(
            values == np.max(values)
        )

        return int(self.rng.choice(best_actions))

    def remember(
        self,
        observation: dict,
        action: int,
        reward: float,
        next_observation: dict,
        terminated: bool,
        truncated: bool,
    ) -> None:

        state = self.preprocess(observation)
        next_state = self.preprocess(next_observation)

        done = terminated or truncated

        self.replay_buffer.add(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
        )

    def learn(self) -> float | None:

        if len(self.replay_buffer) < max(
            self.batch_size,
            self.learning_starts,
        ):
            return None

        batch = self.replay_buffer.sample(
            batch_size=self.batch_size,
            device=self.device,
        )

        # Q(s, a) predicted by the online network
        current_q_values = self.online_network(
            batch.states
        ).gather(
            1,
            batch.actions.unsqueeze(1),
        ).squeeze(1)

        # Bellman targets computed using the target network
        with torch.no_grad():

             # Online network selects the best next action
            next_actions = self.online_network(
                batch.next_states
            ).argmax(dim=1, keepdim=True)

            # Target network evaluates the selected action
            next_q_values = self.target_network(
                batch.next_states
            ).gather(
                1,
                next_actions,
            ).squeeze(1)

            targets = (
                batch.rewards
                + self.gamma
                * (1.0 - batch.dones)
                * next_q_values
            )

        # Loss
        loss = self.loss_fn(
            current_q_values,
            targets,
        )

        # Gradient descent
        self.optimizer.zero_grad(set_to_none=True)

        loss.backward()

        nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            max_norm=10.0,
        )

        self.optimizer.step()

        self.gradient_steps += 1

        # Periodic target network update
        if self.gradient_steps % self.target_update_freq == 0:

            self.target_network.load_state_dict(
                self.online_network.state_dict()
            )

        return float(loss.item())

    def decay_epsilon(self) -> None:

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )
