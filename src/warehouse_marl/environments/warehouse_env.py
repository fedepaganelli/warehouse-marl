from collections import deque
import math

import torch

from tensordict import TensorDict
from torchrl.data import Binary, Categorical, Composite, Unbounded
from torchrl.envs import EnvBase


class WarehouseEnv(EnvBase):
    """
    Cooperative multi-agent warehouse environment.

    Agents:
        4 homogeneous robots.

    Actions:
        0: NOOP
        1: UP
        2: DOWN
        3: LEFT
        4: RIGHT
        5: INTERACT

    Resource types:
        0: STANDARD
        1: HEAVY

    Resource states:
        0: AVAILABLE
        1: RESERVED
        2: CARRIED
        3: DELIVERED

    Collaboration states (for HEAVY resources):
        0: NONE
        1: WAITING_SUPPORTER
        2: SUPPORTER_READY
    """

    NOOP = 0
    UP = 1
    DOWN = 2
    LEFT = 3
    RIGHT = 4
    INTERACT = 5

    STANDARD = 0
    HEAVY = 1

    AVAILABLE = 0
    RESERVED = 1
    CARRIED = 2
    DELIVERED = 3

    COLLAB_NONE = 0
    COLLAB_WAITING_SUPPORTER = 1
    COLLAB_SUPPORTER_READY = 2

    def __init__(
        self,
        grid_size: int = 15,
        num_agents: int = 4,
        max_steps: int = 200,
        reservation_timeout: int = 25,
        progress_reward_scale: float = 0.0,
        progress_shaping_gamma: float = 0.99,
        progress_potential_mode: str = "current",
        device: str | torch.device = "cpu",
    ):

        # The current warehouse layout is defined for a fixed 15x15 grid
        # and exactly four homogeneous robots.
        if grid_size != 15:
            raise ValueError(
                f"grid_size must be 15 for the current warehouse layout, "
                f"received {grid_size}."
            )

        if num_agents != 4:
            raise ValueError(
                f"num_agents must be 4 for the current warehouse layout, "
                f"received {num_agents}."
            )

        if not isinstance(max_steps, int) or isinstance(max_steps, bool):
            raise TypeError("max_steps must be an integer.")

        if max_steps <= 0:
            raise ValueError("max_steps must be greater than zero.")

        if (
            not isinstance(reservation_timeout, int)
            or isinstance(reservation_timeout, bool)
        ):
            raise TypeError("reservation_timeout must be an integer.")

        if reservation_timeout <= 0:
            raise ValueError(
                "reservation_timeout must be greater than zero."
            )

        if progress_reward_scale < 0.0:
            raise ValueError("progress_reward_scale must be non-negative.")
        if progress_potential_mode not in {"current", "task_aware"}:
            raise ValueError(
                "progress_potential_mode must be 'current' or 'task_aware'."
            )

        if not 0.0 <= progress_shaping_gamma <= 1.0:
            raise ValueError("progress_shaping_gamma must be in [0, 1].")

        self.grid_size = grid_size
        self.num_agents = num_agents
        self.max_steps = max_steps
        self.reservation_timeout = reservation_timeout
        self.progress_reward_scale = float(progress_reward_scale)
        self.progress_shaping_gamma = float(progress_shaping_gamma)
        self.progress_potential_mode = progress_potential_mode

        device = torch.device(device)

        super().__init__(
            device=device,
            batch_size=torch.Size([]),
        )

        self._step_count = 0
        self._mission_completed = False

        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(0)

        self._positions = torch.zeros(
            (num_agents, 2),
            dtype=torch.int64,
            device=device,
        )

        # Static warehouse layout.
        self._obstacle_map = self._build_obstacle_map()

        # Fixed delivery station: [x, y].
        self._delivery_station = torch.tensor(
            [7, 7],
            dtype=torch.int64,
            device=device,
        )

        # Resource positions: [x, y].
        self._resource_positions = torch.tensor(
            [
                [1, 1],
                [13, 1],
                [1, 13],
                [13, 13],
            ],
            dtype=torch.int64,
            device=device,
        )

        self.num_resources = len(self._resource_positions)

        # 0 = standard, 1 = heavy.
        self._resource_types = torch.tensor(
            [0, 0, 1, 1],
            dtype=torch.int64,
            device=device,
        )

        # Shortest-path distances are only needed by progress shaping.
        self._path_distances = None

        if self.progress_reward_scale > 0.0:
            self._path_distances = self._build_path_distances()

        # Dynamic resource state:
        # 0 = AVAILABLE, 1 = RESERVED, 2 = CARRIED, 3 = DELIVERED.
        self._resource_status = torch.zeros(
            self.num_resources,
            dtype=torch.int64,
            device=device,
        )

        # -1 means no carrier.
        self._resource_carrier = torch.full(
            (self.num_resources,),
            -1,
            dtype=torch.int64,
            device=device,
        )

        # Responsible / lead robot ID (-1 if unreserved).
        self._resource_owner = torch.full(
            (self.num_resources,),
            -1,
            dtype=torch.int64,
            device=device,
        )

        # Support robot ID for HEAVY resources (-1 if none).
        self._resource_supporter = torch.full(
            (self.num_resources,),
            -1,
            dtype=torch.int64,
            device=device,
        )

        # Explicit collaboration state per resource.
        self._collab_status = torch.zeros(
            (self.num_resources,),
            dtype=torch.int64,
            device=device,
        )

        # Steps elapsed since the reservation was created.
        # The timer is not reset by subsequent interactions.
        self._reservation_age = torch.zeros(
            (self.num_resources,),
            dtype=torch.int64,
            device=device,
        )

        # -1 means robot carries nothing.
        self._carrying = torch.full(
            (num_agents,),
            -1,
            dtype=torch.int64,
            device=device,
        )

        # Action mapping: [dx, dy].
        # INTERACT does not move the robot.
        self._action_deltas = torch.tensor(
            [
                [0, 0],
                [0, -1],
                [0, 1],
                [-1, 0],
                [1, 0],
                [0, 0],
            ],
            dtype=torch.int64,
            device=device,
        )

        # Local observation:
        # position (2)
        # 6 local 3x3 maps (6 * 3 * 3 = 54):
        #   0: obstacles
        #   1: available standard resources
        #   2: available heavy resources
        #   3: reserved resources (standard or heavy)
        #   4: delivery station
        #   5: other robots
        # carrying one-hot (3)
        # remaining time (1)
        self.local_obs_dim = 2 + 6 * 9 + 3 + 1

        # Centralized state for the Critic:
        # robot positions: num_agents * 2
        # robot carrying IDs: num_agents
        # resource positions: num_resources * 2
        # resource types: num_resources
        # resource statuses: num_resources
        # resource carriers (normalized): num_resources
        # resource owners (normalized): num_resources
        # resource supporters (normalized): num_resources
        # collab statuses: num_resources
        # reservation ages (normalized): num_resources
        # obstacle map: grid_size * grid_size
        # delivery station: 2
        # remaining/elapsed time: 1
        self.global_state_dim = (
            num_agents * 2
            + num_agents
            + self.num_resources * 2
            + self.num_resources * 7
            + grid_size * grid_size
            + 2
            + 1
        )

        self.observation_spec = Composite(
            observation=Unbounded(
                shape=(num_agents, self.local_obs_dim),
                dtype=torch.float32,
                device=device,
            ),
            global_state=Unbounded(
                shape=(self.global_state_dim,),
                dtype=torch.float32,
                device=device,
            ),
            obstacle_map=Binary(
                shape=(grid_size, grid_size),
                dtype=torch.bool,
                device=device,
            ),
            resource_positions=Unbounded(
                shape=(self.num_resources, 2),
                dtype=torch.int64,
                device=device,
            ),
            resource_types=Categorical(
                n=2,
                shape=(self.num_resources,),
                dtype=torch.int64,
                device=device,
            ),
            resource_status=Categorical(
                n=4,
                shape=(self.num_resources,),
                dtype=torch.int64,
                device=device,
            ),
            resource_carrier=Unbounded(
                shape=(self.num_resources,),
                dtype=torch.int64,
                device=device,
            ),
            resource_owner=Unbounded(
                shape=(self.num_resources,),
                dtype=torch.int64,
                device=device,
            ),
            resource_supporter=Unbounded(
                shape=(self.num_resources,),
                dtype=torch.int64,
                device=device,
            ),
            collab_status=Categorical(
                n=3,
                shape=(self.num_resources,),
                dtype=torch.int64,
                device=device,
            ),
            reservation_age=Unbounded(
                shape=(self.num_resources,),
                dtype=torch.int64,
                device=device,
            ),
            carrying=Unbounded(
                shape=(num_agents,),
                dtype=torch.int64,
                device=device,
            ),
            delivery_station=Unbounded(
                shape=(2,),
                dtype=torch.int64,
                device=device,
            ),
            shape=self.batch_size,
            device=device,
        )

        self.action_spec = Categorical(
            n=6,
            shape=(num_agents,),
            dtype=torch.int64,
            device=device,
        )

        self.reward_spec = Unbounded(
            shape=(num_agents, 1),
            dtype=torch.float32,
            device=device,
        )

        self.done_spec = Composite(
            done=Binary(
                shape=(1,),
                dtype=torch.bool,
                device=device,
            ),
            terminated=Binary(
                shape=(1,),
                dtype=torch.bool,
                device=device,
            ),
            truncated=Binary(
                shape=(1,),
                dtype=torch.bool,
                device=device,
            ),
            shape=self.batch_size,
            device=device,
        )

    # ---------------------------------------------------------
    # MAP GENERATION
    # ---------------------------------------------------------

    def _build_obstacle_map(self):
        obstacle_map = torch.zeros(
            (self.grid_size, self.grid_size),
            dtype=torch.bool,
            device=self.device,
        )

        shelves = [
            (2, 3, 3, 5),
            (10, 11, 3, 5),
            (2, 3, 9, 11),
            (10, 11, 9, 11),
        ]

        for x_min, x_max, y_min, y_max in shelves:
            obstacle_map[
                y_min : y_max + 1,
                x_min : x_max + 1,
            ] = True

        return obstacle_map

    def _build_path_distances(self) -> torch.Tensor:
        """Precompute obstacle-aware shortest paths between free cells."""
        size = self.grid_size
        obstacles = self._obstacle_map.cpu().tolist()
        distances = torch.full(
            (size, size, size, size),
            fill_value=size * size,
            dtype=torch.float32,
        )
        moves = ((0, -1), (0, 1), (-1, 0), (1, 0))

        for start_y in range(size):
            for start_x in range(size):
                if obstacles[start_y][start_x]:
                    continue

                distances[start_y, start_x, start_y, start_x] = 0.0
                queue = deque([(start_x, start_y)])
                while queue:
                    x, y = queue.popleft()
                    distance = distances[start_y, start_x, y, x].item()
                    for dx, dy in moves:
                        nx, ny = x + dx, y + dy
                        if (
                            0 <= nx < size
                            and 0 <= ny < size
                            and not obstacles[ny][nx]
                            and distances[start_y, start_x, ny, nx]
                            == size * size
                        ):
                            distances[start_y, start_x, ny, nx] = distance + 1.0
                            queue.append((nx, ny))

        return distances.to(device=self.device)

    def _navigation_potential(self) -> torch.Tensor:
        """Negative mean remaining path length to a resource and its delivery."""
        active_resources = [
            resource_id
            for resource_id in range(self.num_resources)
            if int(self._resource_status[resource_id].item())
            in (self.AVAILABLE, self.RESERVED)
        ]
        station_x, station_y = self._delivery_station.tolist()
        station_distance = []

        for resource_id in active_resources:
            resource_x, resource_y = self._resource_positions[resource_id].tolist()
            station_distance.append(
                self._path_distances[
                    station_y, station_x, resource_y, resource_x
                ]
            )

        remaining_distances = []
        for agent_id in range(self.num_agents):
            x, y = self._positions[agent_id].tolist()
            carried_id = int(self._carrying[agent_id].item())

            if carried_id >= 0:
                remaining_distances.append(
                    self._path_distances[station_y, station_x, y, x]
                )
                continue

            if not active_resources:
                remaining_distances.append(
                    torch.zeros((), dtype=torch.float32, device=self.device)
                )
            else:
                candidates = []
                for index, resource_id in enumerate(active_resources):
                    resource_x, resource_y = self._resource_positions[resource_id].tolist()
                    approach_distance = self._path_distances[
                        resource_y, resource_x, y, x
                    ]
                    candidates.append(approach_distance + station_distance[index])
                remaining_distances.append(torch.stack(candidates).min())

        # Mean keeps the shaping magnitude stable as the number of agents changes.
        potential = -torch.stack(remaining_distances).mean()
        return potential

    def _task_aware_potential(self) -> torch.Tensor:
        """Return a bounded, resource-state-aware completion-cost potential.

        Each resource contributes exactly once according to its current
        status. Distances use the static obstacle-aware BFS table. The
        potential uses global state for reward calculation only; policies
        continue to receive their existing local observations.
        """
        if self._mission_completed or self._step_count >= self.max_steps:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        unreachable = self.grid_size * self.grid_size
        station = tuple(int(v) for v in self._delivery_station.tolist())
        positions = [tuple(int(v) for v in row) for row in self._positions.tolist()]
        carrying = [int(v) for v in self._carrying.tolist()]

        def distance(start: tuple[int, int], goal: tuple[int, int]) -> float:
            sx, sy = start
            gx, gy = goal
            if not (
                0 <= sx < self.grid_size
                and 0 <= sy < self.grid_size
                and 0 <= gx < self.grid_size
                and 0 <= gy < self.grid_size
            ):
                return float(unreachable)
            value = float(self._path_distances[sy, sx, gy, gx].item())
            if not math.isfinite(value) or value >= unreachable:
                return float(unreachable)
            return value

        resource_positions = [
            tuple(int(v) for v in row)
            for row in self._resource_positions.tolist()
        ]
        statuses = [int(v) for v in self._resource_status.tolist()]
        types = [int(v) for v in self._resource_types.tolist()]
        owners = [int(v) for v in self._resource_owner.tolist()]
        supporters = [int(v) for v in self._resource_supporter.tolist()]

        # A currently valid owner/supporter is occupied by that reservation.
        reserved_owners = {
            owners[r]
            for r, status in enumerate(statuses)
            if status == self.RESERVED and 0 <= owners[r] < self.num_agents
        }
        valid_supporters: dict[int, bool] = {}
        for resource_id, status in enumerate(statuses):
            if status != self.RESERVED:
                continue
            supporter_id = supporters[resource_id]
            if not (0 <= supporter_id < self.num_agents):
                valid_supporters[resource_id] = False
                continue
            rx, ry = resource_positions[resource_id]
            sx, sy = positions[supporter_id]
            valid_supporters[resource_id] = (
                supporter_id != owners[resource_id]
                and carrying[supporter_id] == -1
                and abs(sx - rx) + abs(sy - ry) == 1
            )

        reserved_supporters = {
            supporters[r]
            for r, is_valid in valid_supporters.items()
            if is_valid
        }
        free_agents = [
            agent_id
            for agent_id in range(self.num_agents)
            if carrying[agent_id] == -1
            and agent_id not in reserved_owners
            and agent_id not in reserved_supporters
        ]

        def adjacent_cells(resource_pos: tuple[int, int]) -> list[tuple[int, int]]:
            rx, ry = resource_pos
            cells = []
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                cell = (rx + dx, ry + dy)
                x, y = cell
                if (
                    0 <= x < self.grid_size
                    and 0 <= y < self.grid_size
                    and not bool(self._obstacle_map[y, x].item())
                ):
                    cells.append(cell)
            return cells

        def distance_to_adjacent(
            position: tuple[int, int], cells: list[tuple[int, int]]
        ) -> float:
            if not cells:
                return float(unreachable)
            return min(distance(position, cell) for cell in cells)

        resource_costs: list[float] = []
        max_route_cost = 2.0 * unreachable
        for resource_id, status in enumerate(statuses):
            resource_pos = resource_positions[resource_id]
            resource_type = types[resource_id]

            if status == self.DELIVERED:
                cost = 0.0
            elif status == self.CARRIED:
                carrier_id = int(self._resource_carrier[resource_id].item())
                if (
                    0 <= carrier_id < self.num_agents
                    and carrying[carrier_id] == resource_id
                ):
                    cost = distance(positions[carrier_id], station)
                else:
                    # Inconsistent states remain finite and visibly costly.
                    cost = float(unreachable)
            elif resource_type == self.STANDARD:
                if status != self.AVAILABLE:
                    # Standard resources are not reserved in WarehouseEnv.
                    cost = max_route_cost
                elif free_agents:
                    cost = min(
                        distance(positions[i], resource_pos)
                        + distance(resource_pos, station)
                        for i in free_agents
                    )
                else:
                    cost = max_route_cost
            elif status == self.AVAILABLE:
                cells = adjacent_cells(resource_pos)
                if len(free_agents) >= 2 and cells:
                    station_distance = distance(resource_pos, station)
                    cost = min(
                        max(
                            distance(positions[owner_id], resource_pos),
                            distance_to_adjacent(positions[supporter_id], cells),
                        )
                        + station_distance
                        for owner_id in free_agents
                        for supporter_id in free_agents
                        if owner_id != supporter_id
                    )
                else:
                    cost = max_route_cost
            elif status == self.RESERVED:
                owner_id = owners[resource_id]
                if not 0 <= owner_id < self.num_agents:
                    # The environment releases malformed reservations. Until
                    # then, use the same bounded opportunity estimate as an
                    # available heavy resource.
                    cells = adjacent_cells(resource_pos)
                    if len(free_agents) >= 2 and cells:
                        station_distance = distance(resource_pos, station)
                        cost = min(
                            max(
                                distance(positions[i], resource_pos),
                                distance_to_adjacent(positions[j], cells),
                            )
                            + station_distance
                            for i in free_agents
                            for j in free_agents
                            if i != j
                        )
                    else:
                        cost = max_route_cost
                else:
                    cells = adjacent_cells(resource_pos)
                    owner_distance = distance(positions[owner_id], resource_pos)
                    supporter_id = supporters[resource_id]
                    if valid_supporters.get(resource_id, False):
                        supporter_distance = distance_to_adjacent(
                            positions[supporter_id], cells
                        )
                    else:
                        replacement_candidates = [
                            i for i in free_agents if i != owner_id
                        ]
                        supporter_distance = (
                            min(
                                distance_to_adjacent(positions[i], cells)
                                for i in replacement_candidates
                            )
                            if replacement_candidates
                            else float(unreachable)
                        )
                    cost = (
                        max(owner_distance, supporter_distance)
                        + distance(resource_pos, station)
                    )
            else:
                # Unknown status values cannot introduce NaN or infinity.
                cost = max_route_cost

            resource_costs.append(min(max(float(cost), 0.0), max_route_cost))

        # Keep the normalization fixed for the full episode and all statuses.
        return torch.tensor(
            -sum(resource_costs) / self.num_resources,
            dtype=torch.float32,
            device=self.device,
        )

    def _progress_potential(self) -> torch.Tensor:
        if self._mission_completed or self._step_count >= self.max_steps:
            return torch.zeros((), dtype=torch.float32, device=self.device)
        if self.progress_potential_mode == "task_aware":
            return self._task_aware_potential()
        return self._navigation_potential()

    # ---------------------------------------------------------
    # RESERVATION HELPERS
    # ---------------------------------------------------------

    def _clear_reservation(self, resource_id: int):
        """Clear all reservation-related fields for a resource."""
        self._resource_owner[resource_id] = -1
        self._resource_supporter[resource_id] = -1
        self._collab_status[resource_id] = self.COLLAB_NONE
        self._reservation_age[resource_id] = 0

    def _release_reservation(self, resource_id: int):
        """
        Release a reservation and make the resource available again.

        The owner and supporter assignments are both discarded.
        """
        if self._resource_status[resource_id] == self.RESERVED:
            self._resource_status[resource_id] = self.AVAILABLE

        self._clear_reservation(resource_id)

    def _is_valid_supporter(
        self,
        resource_id: int,
        supporter_id: int,
        positions: list,
        carrying: list,
    ) -> bool:
        """
        Check whether an assigned supporter is still eligible.

        A supporter must:
        - be a different robot from the owner;
        - not carry another resource;
        - remain adjacent to the heavy resource.
        """
        if supporter_id < 0 or supporter_id >= self.num_agents:
            return False

        owner_id = int(self._resource_owner[resource_id].item())

        if supporter_id == owner_id:
            return False

        if carrying[supporter_id] != -1:
            return False

        rx = int(self._resource_positions[resource_id, 0].item())
        ry = int(self._resource_positions[resource_id, 1].item())

        distance = (
            abs(positions[supporter_id][0] - rx)
            + abs(positions[supporter_id][1] - ry)
        )

        return distance == 1

    def _update_reservations_timeout(self):
        """
        Advance reservation timers and release expired reservations.

        The timer starts when a reservation is created and is never
        reset by owner interactions or supporter replacement.
        """
        for resource_id in range(self.num_resources):
            if self._resource_status[resource_id] != self.RESERVED:
                self._reservation_age[resource_id] = 0
                continue

            age = int(self._reservation_age[resource_id].item()) + 1

            if age >= self.reservation_timeout:
                self._release_reservation(resource_id)
            else:
                self._reservation_age[resource_id] = age

    # ---------------------------------------------------------
    # OBSERVATIONS AND GLOBAL STATE
    # ---------------------------------------------------------

    def _normalize_positions(self, positions):
        return 2.0 * positions.float() / (self.grid_size - 1) - 1.0

    def _normalize_agent_ids(self, agent_ids):
        return (agent_ids.float() + 1.0) / self.num_agents

    def _get_observations(self):
        normalized_positions = self._normalize_positions(
            self._positions
        )

        # Local maps:
        # 0: obstacles
        # 1: available standard resources
        # 2: available heavy resources
        # 3: reserved resources
        # 4: delivery station
        # 5: other robots
        local_maps = torch.zeros(
            (self.num_agents, 6, 3, 3),
            dtype=torch.float32,
            device=self.device,
        )

        for i in range(self.num_agents):
            x = int(self._positions[i, 0].item())
            y = int(self._positions[i, 1].item())

            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    nx = x + dx
                    ny = y + dy

                    ly = dy + 1
                    lx = dx + 1

                    # Out-of-bounds cells are treated as obstacles.
                    if not (
                        0 <= nx < self.grid_size
                        and 0 <= ny < self.grid_size
                    ):
                        local_maps[i, 0, ly, lx] = 1.0
                        continue

                    if self._obstacle_map[ny, nx]:
                        local_maps[i, 0, ly, lx] = 1.0

                    # Resources (available or reserved).
                    for r in range(self.num_resources):
                        status = int(self._resource_status[r].item())
                        rx = int(self._resource_positions[r, 0].item())
                        ry = int(self._resource_positions[r, 1].item())

                        if nx == rx and ny == ry:
                            if status == self.AVAILABLE:
                                resource_type = int(
                                    self._resource_types[r].item()
                                )
                                channel = (
                                    1
                                    if resource_type == self.STANDARD
                                    else 2
                                )
                                local_maps[i, channel, ly, lx] = 1.0
                            elif status == self.RESERVED:
                                local_maps[i, 3, ly, lx] = 1.0

                    # Delivery station.
                    if (
                        nx == int(self._delivery_station[0].item())
                        and ny == int(self._delivery_station[1].item())
                    ):
                        local_maps[i, 4, ly, lx] = 1.0

                    # Other robots.
                    for j in range(self.num_agents):
                        if i == j:
                            continue

                        if (
                            nx == int(self._positions[j, 0].item())
                            and ny == int(self._positions[j, 1].item())
                        ):
                            local_maps[i, 5, ly, lx] = 1.0

        # Carrying status:
        # [no package, standard, heavy]
        carrying_one_hot = torch.zeros(
            (self.num_agents, 3),
            dtype=torch.float32,
            device=self.device,
        )

        for i in range(self.num_agents):
            resource_id = int(self._carrying[i].item())

            if resource_id == -1:
                carrying_one_hot[i, 0] = 1.0
            else:
                resource_type = int(
                    self._resource_types[resource_id].item()
                )
                carrying_one_hot[i, 1 + resource_type] = 1.0

        remaining_time = torch.full(
            (self.num_agents, 1),
            1.0 - self._step_count / self.max_steps,
            dtype=torch.float32,
            device=self.device,
        )

        observation_parts = [
            normalized_positions,
            local_maps.flatten(start_dim=1),
            carrying_one_hot,
            remaining_time,
        ]
        observation = torch.cat(observation_parts, dim=-1)

        # Centralized state for the Critic.
        normalized_resources = self._normalize_positions(
            self._resource_positions
        )

        normalized_station = self._normalize_positions(
            self._delivery_station.unsqueeze(0)
        ).flatten()

        normalized_carrier = self._normalize_agent_ids(
            self._resource_carrier
        )
        normalized_owner = self._normalize_agent_ids(
            self._resource_owner
        )
        normalized_supporter = self._normalize_agent_ids(
            self._resource_supporter
        )
        normalized_age = (
            self._reservation_age.float()
            / max(1, self.reservation_timeout)
        )

        global_state = torch.cat(
            [
                normalized_positions.flatten(),
                self._carrying.float(),
                normalized_resources.flatten(),
                self._resource_types.float(),
                self._resource_status.float(),
                normalized_carrier,
                normalized_owner,
                normalized_supporter,
                self._collab_status.float(),
                normalized_age,
                self._obstacle_map.float().flatten(),
                normalized_station,
                torch.tensor(
                    [self._step_count / self.max_steps],
                    dtype=torch.float32,
                    device=self.device,
                ),
            ]
        )

        return observation, global_state

    def _get_state_fields(self):
        return {
            "obstacle_map": self._obstacle_map.clone(),
            "resource_positions": self._resource_positions.clone(),
            "resource_types": self._resource_types.clone(),
            "resource_status": self._resource_status.clone(),
            "resource_carrier": self._resource_carrier.clone(),
            "resource_owner": self._resource_owner.clone(),
            "resource_supporter": self._resource_supporter.clone(),
            "collab_status": self._collab_status.clone(),
            "reservation_age": self._reservation_age.clone(),
            "carrying": self._carrying.clone(),
            "delivery_station": self._delivery_station.clone(),
        }

    # ---------------------------------------------------------
    # RESET
    # ---------------------------------------------------------

    def _reset(self, tensordict=None):
        self._step_count = 0
        self._mission_completed = False

        self._resource_status.zero_()
        self._resource_carrier.fill_(-1)
        self._resource_owner.fill_(-1)
        self._resource_supporter.fill_(-1)
        self._collab_status.zero_()
        self._reservation_age.zero_()
        self._carrying.fill_(-1)

        # Robots cannot spawn on obstacles, resources or station.
        free_map = ~self._obstacle_map

        for position in self._resource_positions:
            x, y = position.tolist()
            free_map[y, x] = False

        sx, sy = self._delivery_station.tolist()
        free_map[sy, sx] = False

        free_cells = torch.nonzero(
            free_map,
            as_tuple=False,
        )

        indices = torch.randperm(
            free_cells.shape[0],
            device=self.device,
            generator=self.rng,
        )[: self.num_agents]

        selected_cells = free_cells[indices]

        # Convert [y, x] into [x, y].
        self._positions = selected_cells[:, [1, 0]]

        observation, global_state = self._get_observations()

        return TensorDict(
            {
                "observation": observation,
                "global_state": global_state,
                **self._get_state_fields(),
                "done": torch.zeros(
                    (1,), dtype=torch.bool, device=self.device
                ),
                "terminated": torch.zeros(
                    (1,), dtype=torch.bool, device=self.device
                ),
                "truncated": torch.zeros(
                    (1,), dtype=torch.bool, device=self.device
                ),
            },
            batch_size=self.batch_size,
            device=self.device,
        )

    # ---------------------------------------------------------
    # MOVEMENT AND COLLISION RESOLUTION
    # ---------------------------------------------------------

    def _resolve_movements(self, actions):
        candidates = (
            self._positions + self._action_deltas[actions]
        )

        blocked = torch.zeros(
            self.num_agents,
            dtype=torch.bool,
            device=self.device,
        )

        outside = (
            (candidates[:, 0] < 0)
            | (candidates[:, 0] >= self.grid_size)
            | (candidates[:, 1] < 0)
            | (candidates[:, 1] >= self.grid_size)
        )

        blocked |= outside

        safe_x = candidates[:, 0].clamp(0, self.grid_size - 1)
        safe_y = candidates[:, 1].clamp(0, self.grid_size - 1)

        hits_obstacle = self._obstacle_map[safe_y, safe_x]
        blocked |= hits_obstacle

        for i in range(self.num_agents):
            for j in range(i + 1, self.num_agents):
                same_destination = torch.equal(
                    candidates[i],
                    candidates[j],
                )

                if same_destination:
                    blocked[i] = True
                    blocked[j] = True

            for j in range(self.num_agents):
                if i == j:
                    continue

                occupied = torch.equal(
                    candidates[i],
                    self._positions[j],
                )

                if occupied:
                    blocked[i] = True

        self._positions[~blocked] = candidates[~blocked]

    # ---------------------------------------------------------
    # RESOURCE INTERACTIONS
    # ---------------------------------------------------------

    def _resolve_interactions(self, actions):
        """
        Resolve deliveries, single-step pickups, and heavy reservations.

        Standard resource:
            A free robot on the resource cell executing INTERACT picks
            it up in a single step.

        Heavy resource:
            A free robot on the resource cell becomes the reservation
            owner by interacting.

            A second free robot adjacent to the resource can become
            the supporter by interacting.

            The owner and supporter must interact simultaneously to
            complete the cooperative pickup.

            The owner remains fixed until pickup or reservation timeout.
            The supporter can be replaced if it becomes unavailable,
            leaves the adjacent cells, or starts carrying a resource.

            The reservation timeout is not renewed by further
            interactions or supporter replacement.
        """
        actions_list = actions.tolist()
        positions = self._positions.tolist()
        carrying = self._carrying.tolist()
        resource_positions = self._resource_positions.tolist()
        station = self._delivery_station.tolist()

        used_agents = set()
        team_reward = 0.0

        # -----------------------------------------------------
        # 1. DELIVERIES
        # -----------------------------------------------------
        for agent_id in range(self.num_agents):
            resource_id = carrying[agent_id]

            if resource_id == -1:
                continue

            if actions_list[agent_id] != self.INTERACT:
                continue

            if positions[agent_id] != station:
                continue

            resource_type = int(
                self._resource_types[resource_id].item()
            )

            self._resource_status[resource_id] = self.DELIVERED
            self._resource_carrier[resource_id] = -1
            self._clear_reservation(resource_id)
            self._carrying[agent_id] = -1

            carrying[agent_id] = -1
            used_agents.add(agent_id)

            if resource_type == self.STANDARD:
                team_reward += 5.0
            else:
                team_reward += 8.0

        # -----------------------------------------------------
        # 2. HEAVY RESOURCE PICKUPS AND RESERVATIONS
        # -----------------------------------------------------
        for resource_id in range(self.num_resources):
            status = int(self._resource_status[resource_id].item())

            if status not in (self.AVAILABLE, self.RESERVED):
                continue

            if (
                int(self._resource_types[resource_id].item())
                != self.HEAVY
            ):
                continue

            rx, ry = resource_positions[resource_id]

            # -------------------------------------------------
            # 2A. RESOURCE CURRENTLY AVAILABLE
            # -------------------------------------------------
            if status == self.AVAILABLE:
                owner_candidates = [
                    agent_id
                    for agent_id in range(self.num_agents)
                    if (
                        positions[agent_id] == [rx, ry]
                        and actions_list[agent_id] == self.INTERACT
                        and carrying[agent_id] == -1
                        and agent_id not in used_agents
                    )
                ]

                if not owner_candidates:
                    continue

                owner_id = min(owner_candidates)

                # Look for a supporter interacting in the same step.
                supporter_candidates = [
                    agent_id
                    for agent_id in range(self.num_agents)
                    if (
                        agent_id != owner_id
                        and actions_list[agent_id] == self.INTERACT
                        and carrying[agent_id] == -1
                        and agent_id not in used_agents
                        and (
                            abs(positions[agent_id][0] - rx)
                            + abs(positions[agent_id][1] - ry)
                        ) == 1
                    )
                ]

                if supporter_candidates:
                    supporter_id = min(supporter_candidates)

                    # Cooperative pickup completed immediately.
                    self._resource_status[resource_id] = self.CARRIED
                    self._resource_carrier[resource_id] = owner_id
                    self._carrying[owner_id] = resource_id

                    carrying[owner_id] = resource_id

                    used_agents.add(owner_id)
                    used_agents.add(supporter_id)

                    self._clear_reservation(resource_id)

                    team_reward += 2.0
                    continue

                # No supporter available: create a reservation.
                self._resource_status[resource_id] = self.RESERVED
                self._resource_owner[resource_id] = owner_id
                self._resource_supporter[resource_id] = -1
                self._collab_status[resource_id] = (
                    self.COLLAB_WAITING_SUPPORTER
                )
                self._reservation_age[resource_id] = 0

                used_agents.add(owner_id)
                continue

            # -------------------------------------------------
            # 2B. RESOURCE ALREADY RESERVED
            # -------------------------------------------------
            owner_id = int(
                self._resource_owner[resource_id].item()
            )

            supporter_id = int(
                self._resource_supporter[resource_id].item()
            )

            # Defensive consistency check.
            if owner_id < 0 or owner_id >= self.num_agents:
                self._release_reservation(resource_id)
                continue

            # Check whether the current supporter is still eligible.
            if not self._is_valid_supporter(
                resource_id=resource_id,
                supporter_id=supporter_id,
                positions=positions,
                carrying=carrying,
            ):
                self._resource_supporter[resource_id] = -1
                supporter_id = -1

            # -------------------------------------------------
            # 2C. ASSIGN OR REPLACE SUPPORTER
            # -------------------------------------------------
            if supporter_id == -1:
                replacement_candidates = [
                    agent_id
                    for agent_id in range(self.num_agents)
                    if (
                        agent_id != owner_id
                        and actions_list[agent_id] == self.INTERACT
                        and carrying[agent_id] == -1
                        and agent_id not in used_agents
                        and (
                            abs(positions[agent_id][0] - rx)
                            + abs(positions[agent_id][1] - ry)
                        ) == 1
                    )
                ]

                if replacement_candidates:
                    supporter_id = min(replacement_candidates)

                    self._resource_supporter[resource_id] = supporter_id

            # Keep collaboration state synchronized with the assignment.
            if supporter_id == -1:
                self._collab_status[resource_id] = (
                    self.COLLAB_WAITING_SUPPORTER
                )
            else:
                self._collab_status[resource_id] = (
                    self.COLLAB_SUPPORTER_READY
                )

            # -------------------------------------------------
            # 2D. COOPERATIVE PICKUP
            # -------------------------------------------------
            owner_ready = (
                positions[owner_id] == [rx, ry]
                and actions_list[owner_id] == self.INTERACT
                and carrying[owner_id] == -1
                and owner_id not in used_agents
            )

            supporter_ready = (
                supporter_id != -1
                and actions_list[supporter_id] == self.INTERACT
                and carrying[supporter_id] == -1
                and supporter_id not in used_agents
                and self._is_valid_supporter(
                    resource_id=resource_id,
                    supporter_id=supporter_id,
                    positions=positions,
                    carrying=carrying,
                )
            )

            if owner_ready and supporter_ready:
                self._resource_status[resource_id] = self.CARRIED
                self._resource_carrier[resource_id] = owner_id
                self._carrying[owner_id] = resource_id

                carrying[owner_id] = resource_id

                used_agents.add(owner_id)
                used_agents.add(supporter_id)

                self._clear_reservation(resource_id)

                team_reward += 2.0
                continue

            # An interaction by the owner does not renew the timer.
            if owner_ready:
                used_agents.add(owner_id)

            # A previously assigned supporter may interact while
            # waiting for the owner, but cannot be used elsewhere
            # during the same timestep.
            if (
                supporter_id != -1
                and actions_list[supporter_id] == self.INTERACT
                and supporter_id not in used_agents
            ):
                used_agents.add(supporter_id)

        # -----------------------------------------------------
        # 3. STANDARD RESOURCE PICKUPS
        # -----------------------------------------------------
        for resource_id in range(self.num_resources):
            status = int(self._resource_status[resource_id].item())

            if status not in (self.AVAILABLE, self.RESERVED):
                continue

            if (
                int(self._resource_types[resource_id].item())
                != self.STANDARD
            ):
                continue

            rx, ry = resource_positions[resource_id]

            candidates = [
                agent_id
                for agent_id in range(self.num_agents)
                if (
                    positions[agent_id] == [rx, ry]
                    and actions_list[agent_id] == self.INTERACT
                    and carrying[agent_id] == -1
                    and agent_id not in used_agents
                )
            ]

            if not candidates:
                continue

            agent_id = min(candidates)

            self._resource_status[resource_id] = self.CARRIED
            self._resource_carrier[resource_id] = agent_id
            self._carrying[agent_id] = resource_id

            carrying[agent_id] = resource_id
            used_agents.add(agent_id)

            self._clear_reservation(resource_id)

            team_reward += 1.0

        return team_reward

    # ---------------------------------------------------------
    # ENVIRONMENT STEP
    # ---------------------------------------------------------

    def _step(self, tensordict: TensorDict):
        actions = tensordict.get("action")

        if actions.shape != (self.num_agents,):
            raise ValueError(
                f"Expected action shape ({self.num_agents},), "
                f"received {tuple(actions.shape)}"
            )

        if torch.any((actions < 0) | (actions >= 6)):
            raise ValueError("Invalid action received.")

        actions = actions.to(
            device=self.device,
            dtype=torch.int64,
        )

        potential_before = None
        if self.progress_reward_scale > 0.0:
            potential_before = self._progress_potential()

        # All movements are resolved from the same timestep.
        self._resolve_movements(actions)

        # Interactions are evaluated after movement resolution.
        interaction_reward = self._resolve_interactions(actions)
        completion_reward = 0.0

        # Advance reservation ages and release expired reservations.
        self._update_reservations_timeout()

        self._step_count += 1
        mission_complete = bool(
            torch.all(
                self._resource_status == self.DELIVERED
            ).item()
        )

        if mission_complete and not self._mission_completed:
            completion_reward = 10.0
            self._mission_completed = True

        # The configured horizon is part of the task definition, rather than
        # an external interruption. Reaching it is therefore a terminal state.
        horizon_reached = self._step_count >= self.max_steps
        terminated = mission_complete or horizon_reached
        truncated = False

        progress_reward = 0.0
        if potential_before is not None:
            # Mission completion and the finite task horizon both have zero
            # terminal potential; nonterminal transitions use the selected
            # state potential.
            potential_after = (
                torch.zeros((), dtype=torch.float32, device=self.device)
                if terminated or truncated
                else self._progress_potential()
            )
            progress_reward = self.progress_reward_scale * (
                self.progress_shaping_gamma * potential_after - potential_before
            )
            progress_reward = float(progress_reward.item())

        # Shared team reward.
        team_reward = (
            -0.01 + interaction_reward + completion_reward + progress_reward
        )

        done = terminated or truncated

        reward = torch.full(
            (self.num_agents, 1),
            team_reward,
            dtype=torch.float32,
            device=self.device,
        )

        observation, global_state = self._get_observations()

        return TensorDict(
            {
                "observation": observation,
                "global_state": global_state,
                **self._get_state_fields(),
                "reward": reward,
                "done": torch.tensor(
                    [done],
                    dtype=torch.bool,
                    device=self.device,
                ),
                "terminated": torch.tensor(
                    [terminated],
                    dtype=torch.bool,
                    device=self.device,
                ),
                "truncated": torch.tensor(
                    [truncated],
                    dtype=torch.bool,
                    device=self.device,
                ),
            },
            batch_size=self.batch_size,
            device=self.device,
        )

    
    def state_dict(self) -> dict:
        """
        Return a complete snapshot of the environment state.

        The snapshot includes dynamic state, configuration and the
        environment-specific random generator state.
        """
        tensor_attributes = (
            "_positions",
            "_obstacle_map",
            "_delivery_station",
            "_resource_positions",
            "_resource_types",
            "_resource_status",
            "_resource_carrier",
            "_resource_owner",
            "_resource_supporter",
            "_collab_status",
            "_reservation_age",
            "_carrying",
        )

        state = {
            "grid_size": self.grid_size,
            "num_agents": self.num_agents,
            "max_steps": self.max_steps,
            "horizon_is_terminal": True,
            "reservation_timeout": self.reservation_timeout,
            "progress_reward_scale": self.progress_reward_scale,
            "progress_shaping_gamma": self.progress_shaping_gamma,
            "progress_potential_mode": self.progress_potential_mode,
            "step_count": self._step_count,
            "mission_completed": self._mission_completed,
            "rng_state": self.rng.get_state().clone(),
        }

        for name in tensor_attributes:
            state[name] = getattr(self, name).detach().clone()

        return state

    def load_state_dict(self, state: dict) -> None:
        """
        Restore a previously saved environment snapshot.

        Raises an error if the snapshot belongs to an incompatible
        environment configuration.
        """
        expected_config = {
            "grid_size": self.grid_size,
            "num_agents": self.num_agents,
            "max_steps": self.max_steps,
            "horizon_is_terminal": True,
            "reservation_timeout": self.reservation_timeout,
            "progress_reward_scale": self.progress_reward_scale,
            "progress_shaping_gamma": self.progress_shaping_gamma,
            "progress_potential_mode": self.progress_potential_mode,
        }

        for key, expected_value in expected_config.items():
            saved_value = state.get(
                key,
                "current" if key == "progress_potential_mode" else None,
            )
            if key == "horizon_is_terminal":
                # Do not silently resume an optimizer/environment snapshot
                # produced under the former bootstrapped time-limit semantics.
                saved_value = state.get(key, False)

            if saved_value != expected_value:
                raise ValueError(
                    f"Incompatible environment checkpoint: "
                    f"{key}={saved_value}, expected {expected_value}."
                )

        tensor_attributes = (
            "_positions",
            "_obstacle_map",
            "_delivery_station",
            "_resource_positions",
            "_resource_types",
            "_resource_status",
            "_resource_carrier",
            "_resource_owner",
            "_resource_supporter",
            "_collab_status",
            "_reservation_age",
            "_carrying",
        )

        for name in tensor_attributes:
            if name not in state:
                raise KeyError(
                    f"Missing environment state field: {name}"
                )

            saved_tensor = state[name].to(
                device=self.device,
                dtype=getattr(self, name).dtype,
            )

            if saved_tensor.shape != getattr(self, name).shape:
                raise ValueError(
                    f"Invalid shape for {name}: "
                    f"{tuple(saved_tensor.shape)}"
                )

            setattr(self, name, saved_tensor.clone())

        self._step_count = int(state["step_count"])
        self._mission_completed = bool(state["mission_completed"])

        self.rng.set_state(state["rng_state"].cpu())

    # ---------------------------------------------------------
    # RANDOM SEED
    # ---------------------------------------------------------

    def _set_seed(self, seed: int | None) -> int:
        if seed is None:
            seed = torch.empty(
                (),
                dtype=torch.int64,
            ).random_().item()

        self.rng.manual_seed(seed)

        return seed
