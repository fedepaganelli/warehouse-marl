import numpy as np


class QLearningAgent:

    def __init__(
        self,
        learning_rate=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=None,
    ):
        self.alpha = learning_rate
        self.gamma = gamma

        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.rng = np.random.default_rng(seed)

        # Sparse Q-table
        self.q_table = {}

        self.n_actions = 4

    def _encode_state(self, observation):

        grid = observation["grid"]

        carrying = int(observation["carrying"][0])

        steps_remaining = int(
            observation["steps_remaining"][0]
        )

        return (
            grid.tobytes(),
            carrying,
            steps_remaining,
        )

    def _get_q_values(self, state):

        if state not in self.q_table:
            self.q_table[state] = np.zeros(
                self.n_actions,
                dtype=np.float32,
            )

        return self.q_table[state]

    
    def act(self, observation):
    
        state = self._encode_state(observation)
        q_values = self._get_q_values(state)
    
        # Exploration
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
    
        # Exploitation: random tie-breaking
        best_actions = np.flatnonzero(
            q_values == np.max(q_values)
        )
    
        return int(self.rng.choice(best_actions))


    def update(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
        truncated,
    ):

        state = self._encode_state(observation)
        next_state = self._encode_state(next_observation)

        q_values = self._get_q_values(state)

        old_value = q_values[action]

        if terminated or truncated:
            target = reward
        else:
            next_q_values = self._get_q_values(next_state)

            target = (
                reward
                + self.gamma * np.max(next_q_values)
            )

        td_error = target - old_value

        q_values[action] += self.alpha * td_error

    def decay_epsilon(self):

        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )