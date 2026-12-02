import numpy as np


class RandomAgent:

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, observation):
        return int(self.rng.integers(0, 4))