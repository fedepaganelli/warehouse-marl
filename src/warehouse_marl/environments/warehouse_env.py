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

    ROLE_FREE = 0
    ROLE_OWNER = 1
    ROLE_SUPPORTER = 2
    ROLE_CARRIER = 3

    # Stable order for the per-transition event_counts vector.
    EVENT_NAMES = (
        "standard_pickups",
        "standard_deliveries",
        "heavy_pickups",
        "heavy_deliveries",
        "reservations_created",
        "reservations_completed",
        "supporter_assignments",
        "supporter_involved_successful_pickup",
        "reservations_expired",
        "supporter_replacements",
        "immediate_heavy_pickups",
    )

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
        # Remembers that an invalid supporter was cleared so a later valid
        # assignment can be counted as a replacement in the same episode.
        self._supporter_replacement_pending = torch.zeros(
            (self.num_resources,), dtype=torch.bool, device=device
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
        # 6 local 7x7 maps (6 * 7 * 7 = 294):
        #   0: obstacles
        #   1: available standard resources
        #   2: available heavy resources
        #   3: reserved resources (standard or heavy)
        #   4: delivery station
        #   5: other robots
        # carrying one-hot (3)
        # remaining time (1)
        self.role_feature_start = 2 + 6 * 49 + 3 + 1
        self.local_obs_dim = self.role_feature_start + 4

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
            action_mask=Binary(
                shape=(num_agents, 6),
                dtype=torch.bool,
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
            reward_components=Unbounded(
                shape=(4,), dtype=torch.float32, device=device
            ),
            event_counts=Unbounded(
                shape=(len(self.EVENT_NAMES),), dtype=torch.int64, device=device
            ),
            productive_interactors=Binary(
                shape=(num_agents,), dtype=torch.bool, device=device
            ),
            movement_blocked=Binary(
                shape=(num_agents,), dtype=torch.bool, device=device
            ),
            movement_static_blocked=Binary(
                shape=(num_agents,), dtype=torch.bool, device=device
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
        self._supporter_replacement_pending[resource_id] = False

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

        A supporter must be free, distinct from the owner, and stand in
        a different valid orthogonal neighbor cell of the resource.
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

        return (
            self._is_adjacent_cell(positions[supporter_id], [rx, ry])
            and positions[supporter_id] != positions[owner_id]
        )

    def _is_valid_cell(self, position: list[int] | tuple[int, int]) -> bool:
        x, y = int(position[0]), int(position[1])
        return (
            0 <= x < self.grid_size
            and 0 <= y < self.grid_size
            and not bool(self._obstacle_map[y, x].item())
        )

    def _adjacent_cells(self, resource_id: int) -> list[list[int]]:
        """Return valid orthogonal cells around a resource, in stable order."""
        rx, ry = self._resource_positions[resource_id].tolist()
        candidates = ([rx, ry - 1], [rx, ry + 1], [rx - 1, ry], [rx + 1, ry])
        return [list(cell) for cell in candidates if self._is_valid_cell(cell)]

    def _is_adjacent_cell(self, position, resource_position) -> bool:
        return (
            abs(int(position[0]) - int(resource_position[0]))
            + abs(int(position[1]) - int(resource_position[1]))
            == 1
            and self._is_valid_cell(position)
        )

    def _priority_key(self, agent_id: int) -> int:
        """Step-rotating deterministic priority without a permanent ID bias."""
        return (int(agent_id) - (self._step_count % self.num_agents)) % self.num_agents

    def _agent_roles(self) -> torch.Tensor:
        roles = torch.zeros((self.num_agents, 4), dtype=torch.float32, device=self.device)
        role_ids = [self.ROLE_FREE] * self.num_agents
        for resource_id in range(self.num_resources):
            if int(self._resource_status[resource_id].item()) != self.RESERVED:
                continue
            owner = int(self._resource_owner[resource_id].item())
            supporter = int(self._resource_supporter[resource_id].item())
            if 0 <= owner < self.num_agents:
                if role_ids[owner] != self.ROLE_FREE:
                    raise RuntimeError("An agent cannot own multiple active tasks.")
                role_ids[owner] = self.ROLE_OWNER
            if 0 <= supporter < self.num_agents:
                if role_ids[supporter] != self.ROLE_FREE:
                    raise RuntimeError("An agent cannot support multiple active tasks.")
                role_ids[supporter] = self.ROLE_SUPPORTER
        for agent_id, resource_id in enumerate(self._carrying.tolist()):
            if resource_id >= 0:
                if role_ids[agent_id] != self.ROLE_FREE:
                    raise RuntimeError("A carrier cannot hold a reservation role.")
                role_ids[agent_id] = self.ROLE_CARRIER
        for agent_id, role_id in enumerate(role_ids):
            roles[agent_id, role_id] = 1.0
        return roles

    def _update_reservations_timeout(self) -> int:
        """
        Advance reservation timers and release expired reservations.

        The timer starts when a reservation is created and is never
        reset by owner interactions or supporter replacement.
        """
        expired = 0
        for resource_id in range(self.num_resources):
            if self._resource_status[resource_id] != self.RESERVED:
                self._reservation_age[resource_id] = 0
                continue

            age = int(self._reservation_age[resource_id].item()) + 1

            if age >= self.reservation_timeout:
                self._release_reservation(resource_id)
                expired += 1
            else:
                self._reservation_age[resource_id] = age
        return expired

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
            (self.num_agents, 6, 7, 7),
            dtype=torch.float32,
            device=self.device,
        )

        for i in range(self.num_agents):
            x = int(self._positions[i, 0].item())
            y = int(self._positions[i, 1].item())

            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    nx = x + dx
                    ny = y + dy

                    ly = dy + 3
                    lx = dx + 3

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
            self._agent_roles(),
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

    def _get_action_mask(self) -> torch.Tensor:
        """Return locally computable valid-action masks for all agents.

        Movement validity uses only static geometry. INTERACT validity uses
        the agent's own carrying state and resource/station information within
        one cell. Reserved resources don't expose their type or role in the
        local observation, so an adjacent reserved cell conservatively keeps
        INTERACT available to preserve possible heavy-support/replacement
        behavior.
        """
        masks = torch.ones(
            (self.num_agents, 6), dtype=torch.bool, device=self.device
        )
        deltas = self._action_deltas
        role_features = self._agent_roles()
        for agent_id in range(self.num_agents):
            x = int(self._positions[agent_id, 0].item())
            y = int(self._positions[agent_id, 1].item())
            own_role = int(torch.argmax(role_features[agent_id]).item())

            # NOOP remains available. Only static walls and boundaries are
            # masked; other robots may move simultaneously.
            for action in (self.UP, self.DOWN, self.LEFT, self.RIGHT):
                nx = x + int(deltas[action, 0].item())
                ny = y + int(deltas[action, 1].item())
                masks[agent_id, action] = (
                    0 <= nx < self.grid_size
                    and 0 <= ny < self.grid_size
                    and not bool(self._obstacle_map[ny, nx].item())
                )

            carrying_id = int(self._carrying[agent_id].item())
            if carrying_id >= 0:
                # Delivery is the only interaction available while carrying.
                masks[agent_id, self.INTERACT] = bool(
                    torch.equal(self._positions[agent_id], self._delivery_station)
                )
                continue

            can_interact = False
            for resource_id in range(self.num_resources):
                rx = int(self._resource_positions[resource_id, 0].item())
                ry = int(self._resource_positions[resource_id, 1].item())
                dx = abs(x - rx)
                dy = abs(y - ry)
                manhattan = dx + dy
                if max(dx, dy) > 3:
                    continue

                status = int(self._resource_status[resource_id].item())
                resource_type = int(self._resource_types[resource_id].item())
                if status == self.AVAILABLE:
                    if own_role == self.ROLE_FREE and (
                        (resource_type == self.STANDARD and manhattan == 0) or (
                        resource_type == self.HEAVY and manhattan == 1)
                    ):
                        can_interact = True
                        break
                elif (
                    status == self.RESERVED
                    and resource_type == self.HEAVY
                    and manhattan == 1
                ):
                    owner = int(self._resource_owner[resource_id].item())
                    supporter = int(self._resource_supporter[resource_id].item())
                    is_assigned = agent_id in (owner, supporter)
                    if is_assigned or own_role == self.ROLE_FREE:
                        can_interact = True
                        break

            masks[agent_id, self.INTERACT] = can_interact

        # Defensive invariant: NOOP must always be legal.
        masks[:, self.NOOP] = True
        return masks

    def _get_state_fields(self):
        return {
            "action_mask": self._get_action_mask(),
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
            "reward_components": torch.zeros(4, dtype=torch.float32, device=self.device),
            "event_counts": torch.zeros(len(self.EVENT_NAMES), dtype=torch.int64, device=self.device),
            "productive_interactors": torch.zeros(self.num_agents, dtype=torch.bool, device=self.device),
            "movement_blocked": torch.zeros(self.num_agents, dtype=torch.bool, device=self.device),
            "movement_static_blocked": torch.zeros(self.num_agents, dtype=torch.bool, device=self.device),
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
        self._supporter_replacement_pending.zero_()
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
        """Resolve simultaneous moves through destination and occupancy dependencies.

        Same-target conflicts use a deterministic step-rotating winner. A
        chain can advance when its tail reaches an empty cell. Direct swaps
        and cycles shorter than four are rejected; a four-agent cycle is
        allowed when all destinations are unique (which is guaranteed after
        target conflict resolution).
        """
        starts = [tuple(map(int, row)) for row in self._positions.tolist()]
        action_ids = [int(value) for value in actions.tolist()]
        desired = [
            (starts[i][0] + int(self._action_deltas[action_ids[i], 0].item()),
             starts[i][1] + int(self._action_deltas[action_ids[i], 1].item()))
            for i in range(self.num_agents)
        ]

        valid = [False] * self.num_agents
        static_blocked = [False] * self.num_agents
        for i, destination in enumerate(desired):
            moving = destination != starts[i]
            geometry_valid = self._is_valid_cell(destination)
            static_blocked[i] = moving and not geometry_valid
            valid[i] = moving and geometry_valid

        # Select one contender for each target cell. Other contenders stay put.
        by_destination: dict[tuple[int, int], list[int]] = {}
        for i, destination in enumerate(desired):
            if valid[i]:
                by_destination.setdefault(destination, []).append(i)
        for contenders in by_destination.values():
            if len(contenders) > 1:
                winner = min(contenders, key=self._priority_key)
                for agent_id in contenders:
                    valid[agent_id] = agent_id == winner

        occupant_at = {position: i for i, position in enumerate(starts)}
        status = [0] * self.num_agents  # 0 unknown, 1 visiting, 2 allowed, 3 blocked
        stack: list[int] = []

        def can_move(agent_id: int) -> bool:
            if not valid[agent_id]:
                status[agent_id] = 3
                return False
            if status[agent_id] == 2:
                return True
            if status[agent_id] == 3:
                return False
            if status[agent_id] == 1:
                cycle_start = stack.index(agent_id)
                cycle = stack[cycle_start:]
                # A 2-cycle is a forbidden head-on swap; only a full cycle of
                # four agents is accepted in this four-robot environment.
                accepted = len(cycle) == self.num_agents
                for member in cycle:
                    status[member] = 2 if accepted else 3
                return accepted

            status[agent_id] = 1
            stack.append(agent_id)
            occupant = occupant_at.get(desired[agent_id])
            if occupant is None:
                accepted = True
            else:
                accepted = can_move(occupant)
            stack.pop()
            if status[agent_id] == 1:
                status[agent_id] = 2 if accepted else 3
            return status[agent_id] == 2

        for agent_id in range(self.num_agents):
            can_move(agent_id)

        updated = self._positions.clone()
        for agent_id in range(self.num_agents):
            if status[agent_id] == 2:
                updated[agent_id] = torch.tensor(
                    desired[agent_id], dtype=torch.int64, device=self.device
                )
        final_positions = [tuple(map(int, row)) for row in updated.tolist()]
        if len(set(final_positions)) != self.num_agents:
            raise RuntimeError("Movement resolver produced overlapping robot positions.")
        self._positions = updated
        moved = torch.tensor(
            [status[i] == 2 for i in range(self.num_agents)],
            dtype=torch.bool, device=self.device,
        )
        blocked = torch.tensor(
            [
                action_ids[i] in (self.UP, self.DOWN, self.LEFT, self.RIGHT)
                and not bool(moved[i].item())
                for i in range(self.num_agents)
            ], dtype=torch.bool, device=self.device,
        )
        static = torch.tensor(static_blocked, dtype=torch.bool, device=self.device)
        return blocked, static

    # ---------------------------------------------------------
    # RESOURCE INTERACTIONS
    # ---------------------------------------------------------

    def _resolve_interactions(self, actions):
        """Resolve pickups, deliveries, and reservations after movement."""
        action_ids = [int(x) for x in actions.tolist()]
        positions = self._positions.tolist()
        carrying = self._carrying.tolist()
        station = self._delivery_station.tolist()
        used: set[int] = set()
        reward = 0.0
        events = {name: 0 for name in self.EVENT_NAMES}
        productive = [False] * self.num_agents

        def priority(ids):
            return sorted(ids, key=self._priority_key)

        def free(aid: int) -> bool:
            if carrying[aid] >= 0 or aid in used:
                return False
            for rid in range(self.num_resources):
                if int(self._resource_status[rid].item()) != self.RESERVED:
                    continue
                if int(self._resource_owner[rid].item()) == aid:
                    return False
                if int(self._resource_supporter[rid].item()) == aid:
                    return False
            return True

        def complete_heavy(rid: int, owner: int, supporter: int, immediate: bool):
            nonlocal reward
            self._resource_status[rid] = self.CARRIED
            self._resource_carrier[rid] = owner
            self._carrying[owner] = rid
            carrying[owner] = rid
            used.update((owner, supporter))
            self._clear_reservation(rid)
            events["heavy_pickups"] += 1
            events["reservations_completed"] += int(not immediate)
            events["supporter_assignments"] += int(immediate)
            events["supporter_involved_successful_pickup"] += 1
            events["immediate_heavy_pickups"] += int(immediate)
            productive[owner] = productive[supporter] = True
            reward += 2.0

        # Deliveries resolve first. Released carriers become eligible next step.
        for aid in priority(range(self.num_agents)):
            rid = carrying[aid]
            if rid < 0 or action_ids[aid] != self.INTERACT or positions[aid] != station:
                continue
            kind = int(self._resource_types[rid].item())
            self._resource_status[rid] = self.DELIVERED
            self._resource_carrier[rid] = -1
            self._carrying[aid] = -1
            carrying[aid] = -1
            self._clear_reservation(rid)
            used.add(aid)
            productive[aid] = True
            events["standard_deliveries" if kind == self.STANDARD else "heavy_deliveries"] += 1
            reward += 5.0 if kind == self.STANDARD else 8.0

        for rid in range(self.num_resources):
            if int(self._resource_types[rid].item()) != self.HEAVY:
                continue
            status = int(self._resource_status[rid].item())
            if status not in (self.AVAILABLE, self.RESERVED):
                continue
            adjacent = self._adjacent_cells(rid)

            if status == self.RESERVED:
                owner = int(self._resource_owner[rid].item())
                supporter = int(self._resource_supporter[rid].item())
                replacing_supporter = False
                if owner < 0 or owner >= self.num_agents:
                    self._release_reservation(rid)
                    status = self.AVAILABLE
                elif positions[owner] not in adjacent or carrying[owner] >= 0:
                    self._release_reservation(rid)
                    used.add(owner)
                    status = self.AVAILABLE
                    owner = -1
                elif supporter >= 0 and not self._is_valid_supporter(
                    rid, supporter, positions, carrying
                ):
                    self._resource_supporter[rid] = -1
                    self._collab_status[rid] = self.COLLAB_WAITING_SUPPORTER
                    self._supporter_replacement_pending[rid] = True
                    supporter = -1

                if status == self.RESERVED:
                    if supporter < 0:
                        replacements = priority([
                            aid for aid in range(self.num_agents)
                            if aid != owner and action_ids[aid] == self.INTERACT
                            and positions[aid] in adjacent
                            and positions[aid] != positions[owner] and free(aid)
                        ])
                        if replacements:
                            supporter = replacements[0]
                            self._resource_supporter[rid] = supporter
                            self._collab_status[rid] = self.COLLAB_SUPPORTER_READY
                            events["supporter_assignments"] += 1
                            if bool(self._supporter_replacement_pending[rid].item()):
                                events["supporter_replacements"] += 1
                                self._supporter_replacement_pending[rid] = False
                            productive[supporter] = True

                    if supporter >= 0:
                        self._collab_status[rid] = self.COLLAB_SUPPORTER_READY
                        owner_ready = (
                            positions[owner] in adjacent
                            and action_ids[owner] == self.INTERACT
                            and owner not in used
                        )
                        supporter_ready = (
                            positions[supporter] in adjacent
                            and positions[supporter] != positions[owner]
                            and action_ids[supporter] == self.INTERACT
                            and supporter not in used
                            and carrying[supporter] < 0
                        )
                        if owner_ready and supporter_ready:
                            complete_heavy(rid, owner, supporter, immediate=False)
                            continue
                        if owner_ready:
                            used.add(owner)
                        if action_ids[supporter] == self.INTERACT:
                            used.add(supporter)
                    else:
                        self._collab_status[rid] = self.COLLAB_WAITING_SUPPORTER
                        if action_ids[owner] == self.INTERACT:
                            used.add(owner)
                    continue

            # Available resource, including one released when its owner leaves.
            owners = priority([
                aid for aid in range(self.num_agents)
                if action_ids[aid] == self.INTERACT and positions[aid] in adjacent
                and free(aid)
            ])
            if not owners:
                continue
            owner = owners[0]
            helpers = priority([
                aid for aid in range(self.num_agents)
                if aid != owner and action_ids[aid] == self.INTERACT
                and positions[aid] in adjacent and positions[aid] != positions[owner]
                and free(aid)
            ])
            if helpers:
                complete_heavy(rid, owner, helpers[0], immediate=True)
            else:
                self._resource_status[rid] = self.RESERVED
                self._resource_owner[rid] = owner
                self._resource_supporter[rid] = -1
                self._collab_status[rid] = self.COLLAB_WAITING_SUPPORTER
                self._reservation_age[rid] = 0
                used.add(owner)
                productive[owner] = True
                events["reservations_created"] += 1

        # Standard pickup remains one-agent and requires standing on the crate.
        for rid in range(self.num_resources):
            if (int(self._resource_types[rid].item()) != self.STANDARD
                    or int(self._resource_status[rid].item()) != self.AVAILABLE):
                continue
            target = self._resource_positions[rid].tolist()
            candidates = priority([
                aid for aid in range(self.num_agents)
                if positions[aid] == target and action_ids[aid] == self.INTERACT
                and free(aid)
            ])
            if not candidates:
                continue
            aid = candidates[0]
            self._resource_status[rid] = self.CARRIED
            self._resource_carrier[rid] = aid
            self._carrying[aid] = rid
            carrying[aid] = rid
            used.add(aid)
            productive[aid] = True
            events["standard_pickups"] += 1
            reward += 1.0

        return (
            reward,
            events,
            torch.tensor(productive, dtype=torch.bool, device=self.device),
        )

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
        movement_blocked, movement_static_blocked = self._resolve_movements(actions)

        # Interactions are evaluated after movement resolution.
        interaction_reward, event_counts, productive_interactors = (
            self._resolve_interactions(actions)
        )
        completion_reward = 0.0

        # Advance reservation ages and release expired reservations.
        event_counts["reservations_expired"] = self._update_reservations_timeout()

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
        team_reward = -0.01 + interaction_reward + completion_reward + progress_reward
        event_count_tensor = torch.tensor(
            [event_counts[name] for name in self.EVENT_NAMES],
            dtype=torch.int64,
            device=self.device,
        )
        reward_components = torch.tensor(
            [-0.01, interaction_reward, completion_reward, progress_reward],
            dtype=torch.float32,
            device=self.device,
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
                "reward_components": reward_components,
                "event_counts": event_count_tensor,
                "productive_interactors": productive_interactors,
                "movement_blocked": movement_blocked,
                "movement_static_blocked": movement_static_blocked,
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
            "_supporter_replacement_pending",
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
            "_supporter_replacement_pending",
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
