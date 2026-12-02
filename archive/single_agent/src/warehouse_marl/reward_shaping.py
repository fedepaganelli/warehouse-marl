from collections import deque

import numpy as np


def _find_position(channel):
    """Extract the unique position represented by a grid channel."""

    positions = np.argwhere(channel == 1)

    if len(positions) != 1:
        raise ValueError(
            f"Expected exactly one position, found {len(positions)}."
        )

    y, x = positions[0]
    return int(x), int(y)


def _shortest_path_distance(start, goal, obstacles, width, height):
    """Compute shortest path distance using BFS."""

    if start == goal:
        return 0

    queue = deque([(start, 0)])
    visited = {start}

    directions = [
        (0, -1),
        (0, 1),
        (-1, 0),
        (1, 0),
    ]

    while queue:

        current, distance = queue.popleft()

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

            if neighbor in obstacles or neighbor in visited:
                continue

            if neighbor == goal:
                return distance + 1

            visited.add(neighbor)
            queue.append((neighbor, distance + 1))

    return float("inf")


def potential(observation):
    """Compute the potential of a Warehouse observation."""

    grid = observation["grid"]

    height, width = grid.shape[1:]

    robot_pos = _find_position(grid[3])
    station_pos = _find_position(grid[2])

    obstacles_yx = np.argwhere(grid[0] == 1)

    obstacles = {
        (int(x), int(y))
        for y, x in obstacles_yx
    }

    carrying = bool(observation["carrying"][0])

    if carrying:

        distance = _shortest_path_distance(
            robot_pos,
            station_pos,
            obstacles,
            width,
            height,
        )

        return -distance

    resources_yx = np.argwhere(grid[1] == 1)

    if len(resources_yx) == 0:
        return 0.0

    if len(resources_yx) != 1:
        raise ValueError(
            "This potential implementation supports one resource."
        )

    y, x = resources_yx[0]
    resource_pos = (int(x), int(y))

    distance_to_resource = _shortest_path_distance(
        robot_pos,
        resource_pos,
        obstacles,
        width,
        height,
    )

    distance_to_station = _shortest_path_distance(
        resource_pos,
        station_pos,
        obstacles,
        width,
        height,
    )

    return -(distance_to_resource + distance_to_station)


def shaped_reward(
    reward,
    observation,
    next_observation,
    gamma,
    beta=1.0,
    terminated=False,
    truncated=False,
):
    """Apply potential-based reward shaping."""

    current_potential = potential(observation)

    # Terminal states must have zero potential
    if terminated or truncated:
        next_potential = 0.0
    else:
        next_potential = potential(next_observation)

    shaping_bonus = beta * (
        gamma * next_potential - current_potential
    )

    return reward + shaping_bonus
