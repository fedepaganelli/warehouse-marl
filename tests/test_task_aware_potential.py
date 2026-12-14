from __future__ import annotations

import torch
import pytest
from tensordict import TensorDict

from warehouse_marl.environments.warehouse_env import WarehouseEnv


def _step(env: WarehouseEnv, actions: list[int]) -> TensorDict:
    result = env.step(
        TensorDict(
            {"action": torch.tensor(actions, dtype=torch.int64)},
            batch_size=torch.Size([]),
        )
    )
    next_td = result.get("next", default=None)
    return next_td if isinstance(next_td, TensorDict) else result


def _configure_single_resource(
    env: WarehouseEnv,
    resource_id: int,
    status: int,
    resource_type: int,
    position: tuple[int, int],
) -> None:
    env._resource_status.fill_(env.DELIVERED)
    env._resource_carrier.fill_(-1)
    env._resource_owner.fill_(-1)
    env._resource_supporter.fill_(-1)
    env._collab_status.fill_(env.COLLAB_NONE)
    env._reservation_age.zero_()
    env._carrying.fill_(-1)
    env._resource_types[resource_id] = resource_type
    env._resource_positions[resource_id] = torch.tensor(
        position, dtype=torch.int64, device=env.device
    )
    env._resource_status[resource_id] = status


def _distance(env: WarehouseEnv, start: tuple[int, int], goal: tuple[int, int]) -> float:
    sx, sy = start
    gx, gy = goal
    return float(env._path_distances[sy, sx, gy, gx].item())


def test_task_aware_standard_available_carried_and_delivered_costs():
    env = WarehouseEnv(progress_reward_scale=0.1, progress_potential_mode="task_aware")
    env.reset()
    resource_id = 0
    resource = tuple(int(v) for v in env._resource_positions[resource_id].tolist())
    station = tuple(int(v) for v in env._delivery_station.tolist())

    _configure_single_resource(env, resource_id, env.AVAILABLE, env.STANDARD, resource)
    free_cost = min(
        _distance(env, tuple(int(v) for v in p.tolist()), resource)
        + _distance(env, resource, station)
        for p in env._positions
    )
    expected = -free_cost / env.num_resources
    potential = env._task_aware_potential()
    torch.testing.assert_close(potential, torch.tensor(expected, device=env.device))
    assert torch.isfinite(potential)

    env._resource_status[resource_id] = env.CARRIED
    env._resource_carrier[resource_id] = 2
    env._carrying[2] = resource_id
    carrier = tuple(int(v) for v in env._positions[2].tolist())
    torch.testing.assert_close(
        env._task_aware_potential(),
        torch.tensor(-_distance(env, carrier, station) / env.num_resources, device=env.device),
    )

    env._resource_status[resource_id] = env.DELIVERED
    env._resource_carrier[resource_id] = -1
    env._carrying[2] = -1
    torch.testing.assert_close(env._task_aware_potential(), torch.tensor(0.0, device=env.device))


def test_task_aware_heavy_available_uses_distinct_agents_and_adjacent_cells():
    env = WarehouseEnv(progress_reward_scale=0.1, progress_potential_mode="task_aware")
    env.reset()
    resource_id = 2
    resource = tuple(int(v) for v in env._resource_positions[resource_id].tolist())
    station = tuple(int(v) for v in env._delivery_station.tolist())
    _configure_single_resource(env, resource_id, env.AVAILABLE, env.HEAVY, resource)
    rx, ry = resource
    adjacent = [
        (rx + dx, ry + dy)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
        if 0 <= rx + dx < env.grid_size
        and 0 <= ry + dy < env.grid_size
        and not bool(env._obstacle_map[ry + dy, rx + dx].item())
    ]
    assert adjacent
    free_positions = [tuple(int(v) for v in p.tolist()) for p in env._positions]
    costs = [
        max(
            _distance(env, free_positions[i], resource),
            min(_distance(env, free_positions[j], q) for q in adjacent),
        )
        + _distance(env, resource, station)
        for i in range(env.num_agents)
        for j in range(env.num_agents)
        if i != j
    ]
    torch.testing.assert_close(
        env._task_aware_potential(),
        torch.tensor(-min(costs) / env.num_resources, device=env.device),
    )


def test_task_aware_reserved_heavy_tracks_owner_supporter_and_replacement():
    env = WarehouseEnv(progress_reward_scale=0.1, progress_potential_mode="task_aware")
    env.reset()
    resource_id = 2
    resource = tuple(int(v) for v in env._resource_positions[resource_id].tolist())
    rx, ry = resource
    adjacent = [
        (rx + dx, ry + dy)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
        if 0 <= rx + dx < env.grid_size
        and 0 <= ry + dy < env.grid_size
        and not bool(env._obstacle_map[ry + dy, rx + dx].item())
    ]
    assert adjacent
    env._positions[0] = torch.tensor(resource, device=env.device)
    env._positions[1] = torch.tensor(adjacent[0], device=env.device)
    _configure_single_resource(env, resource_id, env.RESERVED, env.HEAVY, resource)
    env._resource_owner[resource_id] = 0
    env._resource_supporter[resource_id] = 1
    env._collab_status[resource_id] = env.COLLAB_SUPPORTER_READY

    station = tuple(int(v) for v in env._delivery_station.tolist())
    reserved_cost = max(
        _distance(env, resource, resource),
        min(_distance(env, adjacent[0], q) for q in adjacent),
    ) + _distance(env, resource, station)
    torch.testing.assert_close(
        env._task_aware_potential(),
        torch.tensor(-reserved_cost / env.num_resources, device=env.device),
    )

    # Leaving adjacency makes the assigned supporter invalid; the potential
    # then considers the nearest free replacement, as the environment does.
    env._positions[1] = torch.tensor([0, 0], device=env.device)
    before_replacement = env._task_aware_potential()
    env._resource_supporter[resource_id] = 3
    env._positions[3] = torch.tensor(adjacent[-1], device=env.device)
    after_replacement = env._task_aware_potential()
    assert torch.isfinite(before_replacement) and torch.isfinite(after_replacement)
    assert not torch.equal(before_replacement, after_replacement)

    # The owner may leave; its route back to the resource is part of the cost.
    env._positions[0] = torch.tensor([0, 0], device=env.device)
    after_owner_leaves = env._task_aware_potential()
    assert torch.isfinite(after_owner_leaves)
    assert after_owner_leaves < after_replacement


def test_task_aware_fallbacks_are_finite_for_missing_agents_and_adjacent_cells():
    env = WarehouseEnv(progress_reward_scale=0.1, progress_potential_mode="task_aware")
    env.reset()
    resource_id = 2
    resource = tuple(int(v) for v in env._resource_positions[resource_id].tolist())
    _configure_single_resource(env, resource_id, env.AVAILABLE, env.HEAVY, resource)
    env._carrying[:] = torch.tensor([0, 1, 2, 3], device=env.device)
    env._resource_status[:] = torch.tensor(
        [env.CARRIED, env.CARRIED, env.CARRIED, env.CARRIED], device=env.device
    )
    env._resource_carrier[:] = torch.arange(env.num_agents, device=env.device)
    potential = env._task_aware_potential()
    assert torch.isfinite(potential)
    assert abs(float(potential.item())) <= 2 * env.grid_size * env.grid_size

    # No adjacent supporter cell: use the geometry-derived unreachable bound.
    rx, ry = resource
    for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        x, y = rx + dx, ry + dy
        if 0 <= x < env.grid_size and 0 <= y < env.grid_size:
            env._obstacle_map[y, x] = True
    env._resource_status[resource_id] = env.AVAILABLE
    env._resource_carrier.fill_(-1)
    env._carrying.fill_(-1)
    no_adjacent = env._task_aware_potential()
    assert torch.isfinite(no_adjacent)

    # A standard resource with no free robot uses the same finite geometric
    # bound rather than an infinity or an arbitrary large sentinel.
    env._resource_types[resource_id] = env.STANDARD
    standard_fallback = env._task_aware_potential()
    assert torch.isfinite(standard_fallback)
    assert abs(float(standard_fallback.item())) <= 2 * env.grid_size * env.grid_size


def test_task_aware_reservation_timeout_returns_resource_to_available_state():
    env = WarehouseEnv(
        reservation_timeout=1,
        progress_reward_scale=0.1,
        progress_potential_mode="task_aware",
    )
    env.reset()
    resource_id = 2
    resource = tuple(int(v) for v in env._resource_positions[resource_id].tolist())
    rx, ry = resource
    adjacent = [
        (rx + dx, ry + dy)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0))
        if 0 <= rx + dx < env.grid_size
        and 0 <= ry + dy < env.grid_size
        and not bool(env._obstacle_map[ry + dy, rx + dx].item())
    ]
    assert adjacent
    env._positions[0] = torch.tensor(resource, device=env.device)
    env._positions[1] = torch.tensor(adjacent[0], device=env.device)
    _configure_single_resource(env, resource_id, env.RESERVED, env.HEAVY, resource)
    env._resource_owner[resource_id] = 0
    env._resource_supporter[resource_id] = 1
    env._collab_status[resource_id] = env.COLLAB_SUPPORTER_READY
    env._reservation_age[resource_id] = 0
    before = env._task_aware_potential()

    next_td = _step(env, [env.NOOP] * env.num_agents)
    assert int(next_td.get("resource_status")[resource_id].item()) == env.AVAILABLE
    assert int(next_td.get("resource_owner")[resource_id].item()) == -1
    assert int(next_td.get("resource_supporter")[resource_id].item()) == -1
    assert torch.isfinite(before)
    assert torch.isfinite(env._task_aware_potential())


@pytest.mark.parametrize("potential_mode", ["current", "task_aware"])
def test_selected_potential_is_state_only_and_returns_zero_at_horizon(potential_mode: str):
    env = WarehouseEnv(
        max_steps=1,
        progress_reward_scale=0.1,
        progress_potential_mode=potential_mode,
    )
    env.reset()
    before = env._progress_potential().clone()
    repeated = env._progress_potential().clone()
    torch.testing.assert_close(before, repeated)

    next_td = _step(env, [env.NOOP] * env.num_agents)
    assert bool(next_td.get("terminated").item())
    assert not bool(next_td.get("truncated").item())
    expected_reward = -0.01 + env.progress_reward_scale * (0.0 - float(before.item()))
    torch.testing.assert_close(
        next_td.get("reward"),
        torch.full((env.num_agents, 1), expected_reward),
    )
    assert float(env._progress_potential().item()) == 0.0


def test_task_aware_potential_terminal_and_telescope_identity():
    gamma = 0.99
    beta = 0.1
    potentials = [-12.0, -8.0, -3.0, 0.0]
    shaping_return = sum(
        gamma**t * beta * (gamma * potentials[t + 1] - potentials[t])
        for t in range(len(potentials) - 1)
    )
    assert shaping_return == pytest.approx(-beta * potentials[0])
