
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces


@dataclass
class WarehouseConfig:
    width: int = 15
    height: int = 15
    max_steps: int = 300
    n_resources: int = 8

    robot_start: tuple[int, int] = (1, 1)
    station_pos: tuple[int, int] = (13, 13)

    step_reward: float = -0.01
    pickup_reward: float = 1.0
    delivery_reward: float = 10.0


class WarehouseEnv(gym.Env):

    metadata = {"render_modes": []}

    # Actions: UP, DOWN, LEFT, RIGHT
    ACTIONS = {
        0: (0, -1),
        1: (0, 1),
        2: (-1, 0),
        3: (1, 0),
    }

    def __init__(self, config: WarehouseConfig | None = None):
        super().__init__()

        self.config = config or WarehouseConfig()

        self.width = self.config.width
        self.height = self.config.height

        self.action_space = spaces.Discrete(4)

        # Observation space
        self.observation_space = spaces.Dict({
            "grid": spaces.Box(
                low=0,
                high=1,
                shape=(4, self.height, self.width),
                dtype=np.uint8,
            ),
            "carrying": spaces.Box(
                low=0,
                high=1,
                shape=(1,),
                dtype=np.float32,
            ),
            "steps_remaining": spaces.Box(
                low=0,
                high=self.config.max_steps,
                shape=(1,),
                dtype=np.int32,
            ),
        })

        self.robot_start = self.config.robot_start
        self.station_pos = self.config.station_pos

        self.obstacles = self._build_obstacles()

        if not self._is_valid_position(self.robot_start):
            raise ValueError("Invalid robot starting position.")

        if not self._is_valid_position(self.station_pos):
            raise ValueError("Invalid station position.")

        self.robot_pos = self.robot_start
        self.resources = set()

        self.carrying = False
        self.delivered = 0
        self.steps = 0
        self._episode_ended = False

        self.reset()

    def _build_obstacles(self):
        """Create fixed shelf blocks."""

        obstacles = set()

        # First shelf block
        for x in range(4, 7):
            for y in range(3, 10):
                obstacles.add((x, y))

        # Second shelf block
        for x in range(9, 12):
            for y in range(5, 12):
                obstacles.add((x, y))

        return obstacles

    def _is_valid_position(self, pos):
        x, y = pos

        inside_grid = (
            0 <= x < self.width
            and 0 <= y < self.height
        )

        return inside_grid and pos not in self.obstacles

    def _get_observation(self):

        '''
        Four binary grid channels:
                0 = obstacles
                1 = resources
                2 = station
                3 = robot
        '''

        grid = np.zeros(
            (4, self.height, self.width),
            dtype=np.uint8,
        )

        for x, y in self.obstacles:
            grid[0, y, x] = 1

        for x, y in self.resources:
            grid[1, y, x] = 1

        sx, sy = self.station_pos   # no cycle bc we only have 1 station
        grid[2, sy, sx] = 1

        rx, ry = self.robot_pos
        grid[3, ry, rx] = 1

        return {
            "grid": grid,
            "carrying": np.array(
                [float(self.carrying)],
                dtype=np.float32,
            ),
            "steps_remaining": np.array(
               [self.config.max_steps - self.steps],
               dtype=np.int32,
            ),
        }

    def _get_info(self):

        return {
            "robot_pos": self.robot_pos,
            "station_pos": self.station_pos,
            "carrying": self.carrying,
            "remaining_resources": len(self.resources),
            "delivered": self.delivered,
            "steps": self.steps,
        }

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        self.robot_pos = self.robot_start
        self.carrying = False
        self.delivered = 0
        self.steps = 0
        self._episode_ended = False

        forbidden = (
            self.obstacles
            | {self.robot_start, self.station_pos}
        )

        available_positions = [ #181 total available positions-> 15*15 - 3*7 - 3*7 - 1 - 1
            (x, y)
            for x in range(self.width)
            for y in range(self.height)
            if (x, y) not in forbidden  # of course i cannot generate a resource inside an obstacle/starting position or station position
        ]

        if self.config.n_resources > len(available_positions):
            raise ValueError("Too many resources for this map.")

        indices = self.np_random.choice(
            len(available_positions),
            size=self.config.n_resources,
            replace=False,
        )

        self.resources = {
            available_positions[int(i)]
            for i in indices
        }

        return self._get_observation(), self._get_info()

    def step(self, action):

        if self._episode_ended:
            raise RuntimeError("Episode ended. Call reset() first.")

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        dx, dy = self.ACTIONS[int(action)]

        x, y = self.robot_pos
        next_pos = (x + dx, y + dy)

        reward = self.config.step_reward

        # Movement
        if self._is_valid_position(next_pos):
            self.robot_pos = next_pos

        # Resource pickup
        if (
            not self.carrying
            and self.robot_pos in self.resources
        ):
            self.resources.remove(self.robot_pos)
            self.carrying = True
            reward += self.config.pickup_reward

        # Resource delivery
        if (
            self.carrying
            and self.robot_pos == self.station_pos
        ):
            self.carrying = False
            self.delivered += 1
            reward += self.config.delivery_reward

        self.steps += 1

        terminated = (
            len(self.resources) == 0
            and not self.carrying
        )

        truncated = self.steps >= self.config.max_steps

        self._episode_ended = terminated or truncated

        return (
            self._get_observation(),
            reward,
            terminated,
            truncated,
            self._get_info(),
        )
