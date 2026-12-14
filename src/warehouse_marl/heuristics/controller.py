from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TypeAlias

import torch
from tensordict import TensorDict

from warehouse_marl.environments.warehouse_env import WarehouseEnv


Coordinate: TypeAlias = tuple[int, int]
ObstacleGrid: TypeAlias = list[list[bool]]

_MOVE_DELTAS: tuple[tuple[int, int, int], ...] = (
    (WarehouseEnv.UP, 0, -1),
    (WarehouseEnv.DOWN, 0, 1),
    (WarehouseEnv.LEFT, -1, 0),
    (WarehouseEnv.RIGHT, 1, 0),
)


@dataclass(frozen=True)
class AgentTask:
    kind: str
    resource_id: int | None
    role: str
    target: Coordinate
    existing_reservation: bool = False


class CentralizedHeuristicController:
    """Deterministic centralized controller for the existing WarehouseEnv.

    The controller only reads a current environment TensorDict and returns
    one action per robot. It never writes to the environment or its state.
    Heavy resources are approached by an owner and a distinct adjacent helper;
    both interact simultaneously once both positions are ready.
    """

    def __init__(self, env: WarehouseEnv) -> None:
        self.env = env
        self.num_agents = int(env.num_agents)
        self.grid_size = int(env.grid_size)
        self.last_assignments: dict[int, AgentTask] = {}
        self._path_cache: dict[
            tuple[Coordinate, Coordinate], list[Coordinate] | None
        ] = {}

    @staticmethod
    def bfs_path(
        start: Coordinate,
        goal: Coordinate,
        obstacle_map: torch.Tensor | list[list[bool]],
        blocked_cells: set[Coordinate] | None = None,
    ) -> list[Coordinate] | None:
        """Return a shortest path excluding ``start`` and including ``goal``.

        Returns an empty list when start equals goal and ``None`` for an
        out-of-bounds, obstructed, or otherwise unreachable goal.
        ``obstacle_map`` uses the environment's ``[y, x]`` indexing.
        """
        if isinstance(obstacle_map, torch.Tensor):
            grid = obstacle_map.detach().to("cpu").tolist()
        else:
            grid = obstacle_map
        if not grid or not grid[0] or any(len(row) != len(grid[0]) for row in grid):
            raise ValueError("obstacle_map must be a non-empty rectangular grid.")

        height = len(grid)
        width = len(grid[0])
        sx, sy = start
        gx, gy = goal
        if not (0 <= sx < width and 0 <= sy < height):
            return None
        if not (0 <= gx < width and 0 <= gy < height):
            return None
        if start == goal:
            return []

        blocked = blocked_cells or set()
        if bool(grid[gy][gx]) or goal in blocked:
            return None

        queue: deque[Coordinate] = deque([start])
        parents: dict[Coordinate, Coordinate | None] = {start: None}
        while queue:
            x, y = queue.popleft()
            for _, dx, dy in _MOVE_DELTAS:
                neighbor = (x + dx, y + dy)
                nx, ny = neighbor
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                if bool(grid[ny][nx]) or neighbor in blocked or neighbor in parents:
                    continue
                parents[neighbor] = (x, y)
                if neighbor == goal:
                    path: list[Coordinate] = []
                    cursor = goal
                    while cursor != start:
                        path.append(cursor)
                        parent = parents[cursor]
                        assert parent is not None
                        cursor = parent
                    path.reverse()
                    return path
                queue.append(neighbor)
        return None

    def act(self, tensordict: TensorDict) -> torch.Tensor:
        """Choose a legal, collision-aware action for each current robot."""
        observation = tensordict.get("observation")
        if observation.shape != (self.num_agents, self.env.local_obs_dim):
            raise ValueError(
                "observation must have shape "
                f"({self.num_agents}, {self.env.local_obs_dim}); "
                f"received {tuple(observation.shape)}."
            )

        positions = self._decode_positions(observation)
        obstacle_map = tensordict.get("obstacle_map").detach().to("cpu").tolist()
        self._path_cache.clear()
        resource_positions = [
            (int(x), int(y))
            for x, y in tensordict.get("resource_positions").detach().cpu().tolist()
        ]
        resource_types = [
            int(value)
            for value in tensordict.get("resource_types").detach().cpu().tolist()
        ]
        resource_statuses = [
            int(value)
            for value in tensordict.get("resource_status").detach().cpu().tolist()
        ]
        resource_owners = [
            int(value)
            for value in tensordict.get("resource_owner").detach().cpu().tolist()
        ]
        resource_supporters = [
            int(value)
            for value in tensordict.get("resource_supporter").detach().cpu().tolist()
        ]
        carrying = [
            int(value)
            for value in tensordict.get("carrying").detach().cpu().tolist()
        ]
        station_values = tensordict.get("delivery_station").detach().cpu().tolist()
        station = (int(station_values[0]), int(station_values[1]))

        tasks = self._assign_tasks(
            positions=positions,
            obstacle_map=obstacle_map,
            resource_positions=resource_positions,
            resource_types=resource_types,
            resource_statuses=resource_statuses,
            resource_owners=resource_owners,
            resource_supporters=resource_supporters,
            carrying=carrying,
            station=station,
        )
        self._assign_clearance_tasks(tasks, positions, obstacle_map)
        self.last_assignments = {
            agent_id: task
            for agent_id, task in enumerate(tasks)
            if task is not None
        }

        actions = [self.env.NOOP] * self.num_agents
        assigned_heavy_pairs: dict[int, dict[str, int]] = {}
        for agent_id, task in enumerate(tasks):
            if task is None or task.kind != "heavy":
                continue
            pair = assigned_heavy_pairs.setdefault(task.resource_id, {})
            pair[task.role] = agent_id

        # A heavy pickup uses two simultaneous INTERACT actions only after
        # both assigned robots are at their distinct target cells.
        interacting_agents: set[int] = set()
        for resource_id, pair in assigned_heavy_pairs.items():
            owner_id = pair.get("owner")
            supporter_id = pair.get("supporter")
            if owner_id is None or supporter_id is None:
                continue
            owner_task = tasks[owner_id]
            supporter_task = tasks[supporter_id]
            if (
                owner_task is not None
                and supporter_task is not None
                and positions[owner_id] == owner_task.target
                and positions[supporter_id] == supporter_task.target
            ):
                actions[owner_id] = self.env.INTERACT
                actions[supporter_id] = self.env.INTERACT
                interacting_agents.update((owner_id, supporter_id))

        # Deliver standard/heavy cargo, collect standard resources, or wait
        # at a heavy target until both participants can interact together.
        for agent_id, task in enumerate(tasks):
            if task is None or agent_id in interacting_agents:
                continue
            if task.kind == "deliver" and positions[agent_id] == task.target:
                actions[agent_id] = self.env.INTERACT
            elif task.kind == "standard" and positions[agent_id] == task.target:
                actions[agent_id] = self.env.INTERACT

        # Plan movement in priority order. This heuristic conservatively
        # treats occupied start cells as blocked; the environment itself can
        # resolve chains of agents leaving their cells simultaneously.
        moving_agents = [
            agent_id
            for agent_id, task in enumerate(tasks)
            if task is not None
            and agent_id not in interacting_agents
            and actions[agent_id] == self.env.NOOP
            and positions[agent_id] != task.target
        ]
        moving_agents.sort(
            key=lambda agent_id: (
                self._task_priority(tasks[agent_id]),
                self._path_distance(
                    positions[agent_id],
                    tasks[agent_id].target,
                    obstacle_map,
                ),
                agent_id,
            )
        )

        reserved_destinations: set[Coordinate] = set()
        planned_moves: dict[int, tuple[Coordinate, Coordinate]] = {}
        for agent_id in moving_agents:
            start = positions[agent_id]
            blocked = {
                position
                for other_id, position in enumerate(positions)
                if other_id != agent_id
            }
            blocked.update(reserved_destinations)
            path = self.bfs_path(
                start,
                tasks[agent_id].target,
                obstacle_map,
                blocked,
            )
            if not path:
                continue

            next_position = path[0]
            if next_position in reserved_destinations:
                continue
            if any(
                next_position == other_start
                or (next_position == other_end and start == other_start)
                for other_start, other_end in planned_moves.values()
            ):
                continue

            dx = next_position[0] - start[0]
            dy = next_position[1] - start[1]
            action = self._action_for_delta(dx, dy)
            if action is None:
                continue
            actions[agent_id] = action
            reserved_destinations.add(next_position)
            planned_moves[agent_id] = (start, next_position)

        return torch.tensor(
            actions,
            dtype=torch.int64,
            device=self.env.device,
        )

    def _assign_tasks(
        self,
        *,
        positions: list[Coordinate],
        obstacle_map: ObstacleGrid,
        resource_positions: list[Coordinate],
        resource_types: list[int],
        resource_statuses: list[int],
        resource_owners: list[int],
        resource_supporters: list[int],
        carrying: list[int],
        station: Coordinate,
    ) -> list[AgentTask | None]:
        tasks: list[AgentTask | None] = [None] * self.num_agents
        assigned_agents: set[int] = set()
        reserved_heavy_ids: set[int] = set()

        # A carrier always keeps the delivery task until delivery completes.
        for agent_id, resource_id in enumerate(carrying):
            if resource_id >= 0:
                tasks[agent_id] = AgentTask(
                    "deliver", resource_id, "carrier", station
                )
                assigned_agents.add(agent_id)

        # Existing heavy reservations keep their owner. Reuse a still-valid
        # supporter; otherwise choose a free robot and an accessible adjacent
        # cell. If no owner/helper is available, leave the reservation alone
        # and allow the environment's timeout/release logic to handle it.
        for resource_id, status in enumerate(resource_statuses):
            if (
                status != self.env.RESERVED
                or resource_types[resource_id] != self.env.HEAVY
            ):
                continue
            reserved_heavy_ids.add(resource_id)
            owner_id = resource_owners[resource_id]
            if (
                owner_id < 0
                or owner_id >= self.num_agents
                or carrying[owner_id] >= 0
            ):
                continue

            resource_position = resource_positions[resource_id]
            owner_goals = self._adjacent_walkable_cells(resource_position, obstacle_map)
            owner_target = (
                positions[owner_id]
                if positions[owner_id] in owner_goals
                else (self._best_adjacent_goal(
                    positions[owner_id], resource_position, obstacle_map, positions, owner_id
                ) or (positions[owner_id], 0))[0]
            )
            tasks[owner_id] = AgentTask(
                "heavy", resource_id, "owner", owner_target, True
            )
            assigned_agents.add(owner_id)

            supporter_id = resource_supporters[resource_id]
            if not self._supporter_is_valid(
                owner_id,
                supporter_id,
                positions,
                carrying,
                resource_position,
            ) or supporter_id in assigned_agents:
                supporter_id = -1

            if supporter_id == -1:
                candidates = [
                    candidate
                    for candidate in range(self.num_agents)
                    if candidate not in assigned_agents and carrying[candidate] < 0
                ]
                choices = []
                for candidate in candidates:
                    choice = self._best_adjacent_goal(
                        positions[candidate],
                        resource_position,
                        obstacle_map,
                        positions,
                        candidate,
                        exclude_cells={owner_target},
                    )
                    if choice is not None:
                        goal, distance = choice
                        choices.append((distance, candidate, goal))
                if choices:
                    _, supporter_id, supporter_goal = min(choices)
                else:
                    supporter_goal = None
            else:
                supporter_goal = positions[supporter_id]

            if supporter_id >= 0 and supporter_goal is not None:
                tasks[supporter_id] = AgentTask(
                    "heavy",
                    resource_id,
                    "supporter",
                    supporter_goal,
                    True,
                )
                assigned_agents.add(supporter_id)

        # Assign one robot to each available standard resource, choosing the
        # globally cheapest remaining agent/resource pair at every iteration.
        remaining_standards = [
            resource_id
            for resource_id, resource_type in enumerate(resource_types)
            if resource_type == self.env.STANDARD
            and resource_statuses[resource_id]
            in (self.env.AVAILABLE, self.env.RESERVED)
        ]
        while remaining_standards:
            candidates = []
            for resource_id in remaining_standards:
                target = resource_positions[resource_id]
                for agent_id in range(self.num_agents):
                    if agent_id in assigned_agents or carrying[agent_id] >= 0:
                        continue
                    path = self._find_path(
                        positions[agent_id], target, obstacle_map
                    )
                    if path is not None:
                        candidates.append((len(path), resource_id, agent_id))
            if not candidates:
                break
            _, resource_id, agent_id = min(candidates)
            tasks[agent_id] = AgentTask(
                "standard", resource_id, "collector", resource_positions[resource_id]
            )
            assigned_agents.add(agent_id)
            remaining_standards.remove(resource_id)

        # Pair the remaining idle robots for available heavy resources.
        remaining_heavies = [
            resource_id
            for resource_id, resource_type in enumerate(resource_types)
            if resource_type == self.env.HEAVY
            and resource_statuses[resource_id] == self.env.AVAILABLE
            and resource_id not in reserved_heavy_ids
        ]
        for resource_id in remaining_heavies:
            free_agents = [
                agent_id
                for agent_id in range(self.num_agents)
                if agent_id not in assigned_agents and carrying[agent_id] < 0
            ]
            if len(free_agents) < 2:
                break
            pair = self._best_heavy_pair(
                resource_positions[resource_id],
                free_agents,
                positions,
                obstacle_map,
            )
            if pair is None:
                continue
            owner_id, supporter_id, owner_goal, supporter_goal = pair
            tasks[owner_id] = AgentTask(
                "heavy", resource_id, "owner", owner_goal
            )
            tasks[supporter_id] = AgentTask(
                "heavy", resource_id, "supporter", supporter_goal
            )
            assigned_agents.update((owner_id, supporter_id))

        return tasks

    def _best_heavy_pair(
        self,
        resource_position: Coordinate,
        free_agents: list[int],
        positions: list[Coordinate],
        obstacle_map: ObstacleGrid,
    ) -> tuple[int, int, Coordinate, Coordinate] | None:
        choices = []
        adjacent_cells = self._adjacent_walkable_cells(
            resource_position,
            obstacle_map,
        )
        for owner_id in free_agents:
            for supporter_id in free_agents:
                if supporter_id == owner_id:
                    continue
                for owner_goal in adjacent_cells:
                    owner_path = self._find_path(positions[owner_id], owner_goal, obstacle_map)
                    if owner_path is None:
                        continue
                    for supporter_goal in adjacent_cells:
                        if supporter_goal == owner_goal:
                            continue
                        supporter_path = self._find_path(
                            positions[supporter_id], supporter_goal, obstacle_map
                        )
                        if supporter_path is None:
                            continue
                        occupied_penalty = sum(
                            50 for aid, position in enumerate(positions)
                            if aid not in (owner_id, supporter_id)
                            and position in (owner_goal, supporter_goal)
                        )
                        score = len(owner_path) + len(supporter_path) + occupied_penalty
                        choices.append(
                            (score, owner_id, supporter_id, owner_goal, supporter_goal)
                        )
        if not choices:
            return None
        _, owner_id, supporter_id, owner_goal, supporter_goal = min(choices)
        return owner_id, supporter_id, owner_goal, supporter_goal

    def _assign_clearance_tasks(
        self,
        tasks: list[AgentTask | None],
        positions: list[Coordinate],
        obstacle_map: ObstacleGrid,
    ) -> None:
        """Move idle robots off active task cells, especially the station."""
        active_targets = {
            task.target for task in tasks if task is not None
        }
        occupied = set(positions)
        for agent_id, task in enumerate(tasks):
            if task is not None or positions[agent_id] not in active_targets:
                continue

            start = positions[agent_id]
            candidates = [
                (1, goal)
                for goal in self._adjacent_walkable_cells(start, obstacle_map)
                if goal not in active_targets and goal not in occupied
            ]
            if not candidates:
                # This fallback is only needed if every neighboring cell is
                # occupied or is another active task target.
                for y, row in enumerate(obstacle_map):
                    for x, is_obstacle in enumerate(row):
                        goal = (x, y)
                        if (
                            is_obstacle
                            or goal in active_targets
                            or (goal in occupied and goal != start)
                        ):
                            continue
                        path = self.bfs_path(
                            start,
                            goal,
                            obstacle_map,
                            occupied - {start},
                        )
                        if path:
                            candidates.append((len(path), goal))
            if candidates:
                _, goal = min(candidates)
                tasks[agent_id] = AgentTask("yield", None, "clear", goal)

    def _best_adjacent_goal(
        self,
        start: Coordinate,
        resource_position: Coordinate,
        obstacle_map: ObstacleGrid,
        positions: list[Coordinate],
        agent_id: int,
        exclude_cells: set[Coordinate] | None = None,
    ) -> tuple[Coordinate, int] | None:
        choices = []
        excluded = exclude_cells or set()
        for goal in self._adjacent_walkable_cells(resource_position, obstacle_map):
            if goal in excluded:
                continue
            path = self._find_path(start, goal, obstacle_map)
            if path is None:
                continue
            occupied_penalty = 50 if any(
                other_id != agent_id and position == goal
                for other_id, position in enumerate(positions)
            ) else 0
            choices.append((len(path) + occupied_penalty, goal))
        if not choices:
            return None
        distance, goal = min(choices)
        return goal, distance

    @staticmethod
    def _adjacent_walkable_cells(
        resource_position: Coordinate,
        obstacle_map: ObstacleGrid,
    ) -> list[Coordinate]:
        x, y = resource_position
        height = len(obstacle_map)
        width = len(obstacle_map[0])
        cells = []
        for _, dx, dy in _MOVE_DELTAS:
            candidate = (x + dx, y + dy)
            cx, cy = candidate
            if (
                0 <= cx < width
                and 0 <= cy < height
                and not obstacle_map[cy][cx]
            ):
                cells.append(candidate)
        return cells

    @staticmethod
    def _supporter_is_valid(
        owner_id: int,
        supporter_id: int,
        positions: list[Coordinate],
        carrying: list[int],
        resource_position: Coordinate,
    ) -> bool:
        if (
            supporter_id < 0
            or supporter_id >= len(positions)
            or supporter_id == owner_id
            or carrying[supporter_id] >= 0
        ):
            return False
        sx, sy = positions[supporter_id]
        rx, ry = resource_position
        return (
            abs(sx - rx) + abs(sy - ry) == 1
            and positions[supporter_id] != positions[owner_id]
        )

    def _decode_positions(self, observation: torch.Tensor) -> list[Coordinate]:
        coordinates = torch.round(
            (observation[:, :2] + 1.0) * 0.5 * (self.grid_size - 1)
        ).to(dtype=torch.int64)
        return [
            (int(row[0]), int(row[1]))
            for row in coordinates.detach().cpu().tolist()
        ]

    def _path_distance(
        self,
        start: Coordinate,
        goal: Coordinate,
        obstacle_map: ObstacleGrid,
    ) -> int:
        path = self._find_path(start, goal, obstacle_map)
        return len(path) if path is not None else self.grid_size * self.grid_size

    def _find_path(
        self,
        start: Coordinate,
        goal: Coordinate,
        obstacle_map: ObstacleGrid,
    ) -> list[Coordinate] | None:
        key = (start, goal)
        if key not in self._path_cache:
            self._path_cache[key] = self.bfs_path(start, goal, obstacle_map)
        return self._path_cache[key]

    def _task_priority(self, task: AgentTask | None) -> int:
        if task is None:
            return 99
        if task.kind == "yield":
            return 0
        if task.kind == "deliver":
            return 1
        if task.existing_reservation:
            return 2
        if task.kind == "heavy":
            return 3
        return 4

    @staticmethod
    def _action_for_delta(dx: int, dy: int) -> int | None:
        for action, move_dx, move_dy in _MOVE_DELTAS:
            if (dx, dy) == (move_dx, move_dy):
                return action
        return None
