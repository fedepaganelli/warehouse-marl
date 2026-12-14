from __future__ import annotations

import torch
from tensordict import TensorDict

from warehouse_marl.environments.warehouse_env import WarehouseEnv
from warehouse_marl.heuristics.controller import CentralizedHeuristicController


def make_env_state(
    *,
    positions: list[tuple[int, int]],
    statuses: list[int],
    carrying: list[int] | None = None,
    owners: list[int] | None = None,
    supporters: list[int] | None = None,
) -> tuple[WarehouseEnv, TensorDict]:
    env = WarehouseEnv(max_steps=200, progress_reward_scale=0.0)
    env.reset()
    carrying = carrying or [-1] * env.num_agents
    owners = owners or [-1] * env.num_resources
    supporters = supporters or [-1] * env.num_resources

    env._positions = torch.tensor(positions, dtype=torch.int64, device=env.device)
    env._carrying = torch.tensor(carrying, dtype=torch.int64, device=env.device)
    env._resource_status = torch.tensor(statuses, dtype=torch.int64, device=env.device)
    env._resource_owner = torch.tensor(owners, dtype=torch.int64, device=env.device)
    env._resource_supporter = torch.tensor(
        supporters,
        dtype=torch.int64,
        device=env.device,
    )
    env._resource_carrier.fill_(-1)
    for agent_id, resource_id in enumerate(carrying):
        if resource_id >= 0:
            env._resource_carrier[resource_id] = agent_id
    env._collab_status.zero_()
    for resource_id, status in enumerate(statuses):
        if status == env.RESERVED:
            env._collab_status[resource_id] = env.COLLAB_WAITING_SUPPORTER
    env._reservation_age.zero_()

    observation, global_state = env._get_observations()
    state = TensorDict(
        {
            "observation": observation,
            "global_state": global_state,
            **env._get_state_fields(),
        },
        batch_size=env.batch_size,
        device=env.device,
    )
    return env, state


def test_bfs_routes_around_actual_shelves_and_to_delivery_station():
    env = WarehouseEnv()
    controller = CentralizedHeuristicController(env)
    obstacle_map = env._obstacle_map

    around_shelf = controller.bfs_path((1, 4), (4, 4), obstacle_map)
    assert around_shelf is not None
    assert around_shelf[-1] == (4, 4)
    assert len(around_shelf) > 3
    for x, y in around_shelf:
        assert not bool(obstacle_map[y, x])

    to_station = controller.bfs_path((1, 1), (7, 7), obstacle_map)
    assert to_station is not None
    assert to_station[-1] == (7, 7)
    assert all(
        abs(x0 - x1) + abs(y0 - y1) == 1
        for (x0, y0), (x1, y1) in zip([(1, 1), *to_station], to_station)
    )


def test_standard_resources_receive_distinct_single_agent_assignments():
    env, state = make_env_state(
        positions=[(0, 0), (14, 0), (0, 14), (14, 14)],
        statuses=[WarehouseEnv.AVAILABLE,
                  WarehouseEnv.AVAILABLE,
                  WarehouseEnv.DELIVERED,
                  WarehouseEnv.DELIVERED],
    )
    controller = CentralizedHeuristicController(env)

    actions = controller.act(state)

    standard_assignments = {
        agent_id: task.resource_id
        for agent_id, task in controller.last_assignments.items()
        if task.kind == "standard"
    }
    assert len(standard_assignments) == 2
    assert set(standard_assignments.values()) == {0, 1}
    assert actions.shape == (4,)
    assert torch.all((actions >= 0) & (actions < 6))


def test_available_heavy_resource_uses_two_simultaneous_interactions():
    env, state = make_env_state(
        positions=[(0, 13), (1, 12), (7, 5), (9, 7)],
        statuses=[
            WarehouseEnv.DELIVERED,
            WarehouseEnv.DELIVERED,
            WarehouseEnv.AVAILABLE,
            WarehouseEnv.DELIVERED,
        ],
    )
    controller = CentralizedHeuristicController(env)

    actions = controller.act(state)
    pair = {
        task.role: agent_id
        for agent_id, task in controller.last_assignments.items()
        if task.kind == "heavy" and task.resource_id == 2
    }
    assert set(pair) == {"owner", "supporter"}
    assert pair["owner"] != pair["supporter"]
    assert actions[pair["owner"]].item() == env.INTERACT
    assert actions[pair["supporter"]].item() == env.INTERACT

    transition = state.clone()
    transition.set("action", actions)
    next_td = env.step(transition).get("next")
    assert next_td.get("resource_status")[2].item() == env.CARRIED
    carrier = int(next_td.get("resource_carrier")[2].item())
    assert carrier == pair["owner"]
    assert int(next_td.get("carrying")[pair["supporter"]].item()) == -1


def test_existing_heavy_reservation_keeps_owner_and_assigns_adjacent_helper():
    env, state = make_env_state(
        positions=[(0, 13), (1, 12), (7, 5), (9, 7)],
        statuses=[
            WarehouseEnv.DELIVERED,
            WarehouseEnv.DELIVERED,
            WarehouseEnv.RESERVED,
            WarehouseEnv.DELIVERED,
        ],
        owners=[-1, -1, 0, -1],
    )
    controller = CentralizedHeuristicController(env)

    actions = controller.act(state)
    assert controller.last_assignments[0].role == "owner"
    assert controller.last_assignments[0].existing_reservation
    assert controller.last_assignments[1].role == "supporter"
    assert actions[0].item() == env.INTERACT
    assert actions[1].item() == env.INTERACT

    transition = state.clone()
    transition.set("action", actions)
    next_td = env.step(transition).get("next")
    assert next_td.get("resource_status")[2].item() == env.CARRIED
    assert next_td.get("resource_carrier")[2].item() == 0


def test_carried_and_delivered_resources_are_handled_from_current_state():
    env, state = make_env_state(
        positions=[(4, 4), (1, 13), (1, 12), (9, 7)],
        statuses=[
            WarehouseEnv.CARRIED,
            WarehouseEnv.DELIVERED,
            WarehouseEnv.RESERVED,
            WarehouseEnv.DELIVERED,
        ],
        carrying=[0, -1, -1, -1],
        owners=[-1, -1, 1, -1],
        supporters=[-1, -1, 2, -1],
    )
    controller = CentralizedHeuristicController(env)

    actions = controller.act(state)

    assert controller.last_assignments[0].kind == "deliver"
    assert controller.last_assignments[0].resource_id == 0
    assert controller.last_assignments[1].role == "owner"
    assert controller.last_assignments[2].role == "supporter"
    assert all(task.resource_id != 1 for task in controller.last_assignments.values())
    assert torch.all((actions >= 0) & (actions < 6))


def test_controller_does_not_mutate_environment_state():
    env, state = make_env_state(
        positions=[(2, 2), (12, 2), (2, 12), (12, 12)],
        statuses=[
            WarehouseEnv.AVAILABLE,
            WarehouseEnv.AVAILABLE,
            WarehouseEnv.AVAILABLE,
            WarehouseEnv.AVAILABLE,
        ],
    )
    controller = CentralizedHeuristicController(env)
    saved = {
        key: getattr(env, key).clone()
        for key in (
            "_positions",
            "_carrying",
            "_resource_status",
            "_resource_owner",
            "_resource_supporter",
            "_resource_carrier",
        )
    }

    actions = controller.act(state)

    assert actions.shape == (env.num_agents,)
    for key, value in saved.items():
        torch.testing.assert_close(getattr(env, key), value)


def test_agent_is_reassigned_after_successful_delivery():
    env, state = make_env_state(
        positions=[(7, 7), (1, 13), (1, 12), (2, 13)],
        statuses=[
            WarehouseEnv.CARRIED,
            WarehouseEnv.AVAILABLE,
            WarehouseEnv.DELIVERED,
            WarehouseEnv.DELIVERED,
        ],
        carrying=[0, -1, -1, -1],
    )
    controller = CentralizedHeuristicController(env)

    actions = controller.act(state)
    assert actions[0].item() == env.INTERACT
    transition = state.clone()
    transition.set("action", actions)
    next_td = env.step(transition).get("next")
    assert next_td.get("resource_status")[0].item() == env.DELIVERED

    controller.act(next_td)
    assert controller.last_assignments[0].kind == "standard"
    assert controller.last_assignments[0].resource_id == 1


def test_collision_avoidance_and_station_clearance_allow_sequential_deliveries():
    env, state = make_env_state(
        positions=[(6, 7), (8, 7), (5, 5), (9, 9)],
        statuses=[
            WarehouseEnv.CARRIED,
            WarehouseEnv.CARRIED,
            WarehouseEnv.DELIVERED,
            WarehouseEnv.DELIVERED,
        ],
        carrying=[0, 1, -1, -1],
    )
    controller = CentralizedHeuristicController(env)

    actions = controller.act(state)
    candidate_positions = [
        tuple(
            (
                int(env._positions[agent_id, 0].item()),
                int(env._positions[agent_id, 1].item()),
            )
        )
        for agent_id in range(env.num_agents)
    ]
    deltas = {
        env.UP: (0, -1),
        env.DOWN: (0, 1),
        env.LEFT: (-1, 0),
        env.RIGHT: (1, 0),
    }
    for agent_id, action in enumerate(actions.tolist()):
        if action in deltas:
            dx, dy = deltas[action]
            candidate_positions[agent_id] = (
                candidate_positions[agent_id][0] + dx,
                candidate_positions[agent_id][1] + dy,
            )
    moving_destinations = [
        candidate_positions[agent_id]
        for agent_id, action in enumerate(actions.tolist())
        if action in deltas
    ]
    assert len(moving_destinations) == len(set(moving_destinations))
    assert actions[0].item() == env.RIGHT
    assert actions[1].item() == env.NOOP

    transition = state.clone()
    transition.set("action", actions)
    next_td = env.step(transition).get("next")
    assert tuple(env._positions[0].tolist()) == (7, 7)

    # Agent 0 delivers, then clears the occupied station so agent 1 can enter.
    actions = controller.act(next_td)
    assert actions[0].item() == env.INTERACT
    transition = next_td.clone()
    transition.set("action", actions)
    next_td = env.step(transition).get("next")
    actions = controller.act(next_td)
    assert actions[0].item() in (env.UP, env.DOWN, env.LEFT, env.RIGHT)
    assert actions[1].item() == env.NOOP

    transition = next_td.clone()
    transition.set("action", actions)
    next_td = env.step(transition).get("next")
    actions = controller.act(next_td)
    assert actions[1].item() in (env.UP, env.DOWN, env.LEFT, env.RIGHT, env.INTERACT)
