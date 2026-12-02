from collections import deque

import numpy as np


class BFSAgent:
    """
    Deterministic agent using Breadth-First Search
    to navigate the warehouse.
    """

    # Must match the action mapping in WarehouseEnv
    ACTIONS = {
        (0, -1): 0,  # UP
        (0, 1): 1,   # DOWN
        (-1, 0): 2,  # LEFT
        (1, 0): 3,   # RIGHT
    }

    def _find_position(self, channel):
        """
        Extract the (x, y) position represented by a binary grid channel.
        """

        positions = np.argwhere(channel == 1)

        if len(positions) != 1:
            raise ValueError(
                f"Expected exactly one position, found {len(positions)}."
            )

        y, x = positions[0]
        return int(x), int(y)

    def _find_path(self, start, goals, obstacles, width, height):
        """
        Find the shortest path from start to the nearest reachable goal.

        Returns a list of positions, including start and goal.
        Returns None if no goal is reachable.
        """

        goals = set(goals)

        if not goals:
            return None

        queue = deque([start])

        # Each visited position stores the position from which it was reached.
        parent = {start: None}

        # Same movement order used by WarehouseEnv
        directions = [
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0),
        ]

        target = None

        while queue:

            current = queue.popleft()

            if current in goals:
                target = current
                break

            x, y = current

            for dx, dy in directions:

                neighbor = (x + dx, y + dy)
                nx, ny = neighbor

                inside_grid = (
                    0 <= nx < width
                    and 0 <= ny < height
                )

                if not inside_grid:
                    continue

                if neighbor in obstacles:
                    continue

                if neighbor in parent:
                    continue

                parent[neighbor] = current
                queue.append(neighbor)

        if target is None:
            return None

        # Reconstruct the path by following parent pointers backwards.
        path = []
        current = target

        while current is not None:
            path.append(current)
            current = parent[current]

        path.reverse()

        return path

    def act(self, observation):
        """
        Select the next action based on the current observation.
        """

        grid = observation["grid"]

        height, width = grid.shape[1:]

        # Extract the current environment information
        obstacles_yx = np.argwhere(grid[0] == 1)
        obstacles = {
            (int(x), int(y))
            for y, x in obstacles_yx
        }

        robot_pos = self._find_position(grid[3])
        station_pos = self._find_position(grid[2])

        carrying = bool(observation["carrying"][0])

        if carrying:
            # If carrying a resource, go to the delivery station.
            goals = {station_pos}

        else:
            # Otherwise, go to the nearest available resource.
            resources_yx = np.argwhere(grid[1] == 1)

            goals = {
                (int(x), int(y))
                for y, x in resources_yx
            }

        if robot_pos in goals:
            raise RuntimeError(
                "The agent is already at its target. "
                "Check the environment transition logic."
            )

        path = self._find_path(
            start=robot_pos,
            goals=goals,
            obstacles=obstacles,
            width=width,
            height=height,
        )

        if path is None:
            raise RuntimeError("No reachable target found.")

        # The first element is the current position.
        # The second element is the next position.
        next_pos = path[1]

        dx = next_pos[0] - robot_pos[0]
        dy = next_pos[1] - robot_pos[1]

        return self.ACTIONS[(dx, dy)]
