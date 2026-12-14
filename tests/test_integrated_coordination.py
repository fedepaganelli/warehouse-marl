from pathlib import Path
import sys

import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from warehouse_marl.environments.warehouse_env import WarehouseEnv
from evaluate import _count_resource_events, _extract_env_snapshot, _get_productive_interactors


def set_positions(env, positions):
    env._positions = torch.tensor(positions, dtype=torch.int64, device=env.device)


def move(env, actions):
    return env._resolve_movements(torch.tensor(actions, dtype=torch.int64, device=env.device))


def step(env, actions):
    result = env.step(TensorDict({"action": torch.tensor(actions, dtype=torch.int64)}, batch_size=[]))
    return result.get("next", default=result)


def test_chain_of_three_and_four_moves_into_vacated_cells():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[4, 5], [5, 5], [6, 5], [10, 10]])
    move(env, [env.RIGHT, env.RIGHT, env.RIGHT, env.NOOP])
    assert env._positions[:3].tolist() == [[5, 5], [6, 5], [7, 5]]

    set_positions(env, [[3, 5], [4, 5], [5, 5], [6, 5]])
    move(env, [env.RIGHT] * 4)
    assert env._positions.tolist() == [[4, 5], [5, 5], [6, 5], [7, 5]]


def test_same_destination_has_rotating_single_winner():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[4, 5], [6, 5], [10, 10], [11, 10]])
    move(env, [env.RIGHT, env.LEFT, env.NOOP, env.NOOP])
    assert env._positions[:2].tolist() == [[5, 5], [6, 5]]

    env._step_count = 1
    set_positions(env, [[4, 5], [6, 5], [10, 10], [11, 10]])
    move(env, [env.RIGHT, env.LEFT, env.NOOP, env.NOOP])
    assert env._positions[:2].tolist() == [[4, 5], [5, 5]]
    assert len({tuple(p) for p in env._positions.tolist()}) == 4

    set_positions(env, [[4, 5], [6, 5], [5, 4], [10, 10]])
    env._step_count = 2
    move(env, [env.RIGHT, env.LEFT, env.DOWN, env.NOOP])
    assert sum(tuple(p) == (5, 5) for p in env._positions.tolist()) == 1
    assert len({tuple(p) for p in env._positions.tolist()}) == 4


def test_two_agent_swap_is_rejected_and_stationary_agent_blocks_entry():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[4, 5], [5, 5], [9, 9], [10, 10]])
    move(env, [env.RIGHT, env.LEFT, env.NOOP, env.NOOP])
    assert env._positions[:2].tolist() == [[4, 5], [5, 5]]

    set_positions(env, [[4, 5], [5, 5], [9, 9], [10, 10]])
    move(env, [env.RIGHT, env.NOOP, env.NOOP, env.NOOP])
    assert env._positions[0].tolist() == [4, 5]


def test_four_agent_cycle_is_allowed_and_invalid_cycle_is_rejected():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[5, 5], [6, 5], [6, 6], [5, 6]])
    move(env, [env.RIGHT, env.DOWN, env.LEFT, env.UP])
    assert env._positions.tolist() == [[6, 5], [6, 6], [5, 6], [5, 5]]

    # A cycle whose last edge enters a wall is not a valid cycle.
    set_positions(env, [[2, 2], [3, 2], [3, 3], [2, 3]])
    move(env, [env.RIGHT, env.DOWN, env.LEFT, env.UP])
    assert env._positions.tolist() != [[3, 2], [3, 3], [2, 3], [2, 2]]
    assert len({tuple(p) for p in env._positions.tolist()}) == 4


def test_geometry_blocks_out_of_bounds_and_shelves_and_never_overlaps():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[0, 0], [2, 2], [4, 4], [9, 9]])
    blocked, static = move(env, [env.LEFT, env.DOWN, env.RIGHT, env.UP])
    assert blocked[0] and static[0]
    assert blocked[1] and static[1]
    assert len({tuple(p) for p in env._positions.tolist()}) == env.num_agents


def test_heavy_adjacent_cells_exclude_walls_and_boundaries():
    env = WarehouseEnv()
    cells = env._adjacent_cells(2)
    assert cells
    assert [1, 13] not in cells
    assert all(env._is_valid_cell(cell) for cell in cells)
    env._resource_positions[2] = torch.tensor([0, 0], device=env.device)
    assert env._adjacent_cells(2) == [[0, 1], [1, 0]]


def test_heavy_immediate_pickup_uses_distinct_adjacent_cells_and_role_features():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[0, 13], [2, 13], [5, 5], [8, 8]])
    td = step(env, [env.INTERACT, env.INTERACT, env.NOOP, env.NOOP])
    assert int(td.get("resource_status")[2]) == env.CARRIED
    assert int(td.get("resource_carrier")[2]) == 0
    assert td.get("event_counts")[env.EVENT_NAMES.index("heavy_pickups")] == 1
    assert td.get("event_counts")[env.EVENT_NAMES.index("immediate_heavy_pickups")] == 1
    assert td.get("event_counts")[env.EVENT_NAMES.index("supporter_involved_successful_pickup")] == 1
    roles = td.get("observation")[:, env.role_feature_start:]
    assert roles[0].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert roles[1].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert torch.all(roles.sum(dim=-1) == 1)


def test_heavy_pickup_rejects_same_owner_supporter_cell_and_delivers_carrier():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[0, 13], [0, 13], [5, 5], [8, 8]])
    env._resolve_interactions(torch.tensor([env.INTERACT, env.INTERACT, env.NOOP, env.NOOP]))
    assert int(env._resource_status[2]) == env.RESERVED
    assert int(env._resource_carrier[2]) == -1

    env.reset()
    set_positions(env, [[0, 13], [2, 13], [5, 5], [8, 8]])
    step(env, [env.INTERACT, env.INTERACT, env.NOOP, env.NOOP])
    env._positions[0] = env._delivery_station.clone()
    delivered = step(env, [env.INTERACT, env.NOOP, env.NOOP, env.NOOP])
    assert int(delivered.get("resource_status")[2]) == env.DELIVERED
    assert delivered.get("event_counts")[env.EVENT_NAMES.index("heavy_deliveries")] == 1
    roles = delivered.get("observation")[:, env.role_feature_start:]
    assert roles[0].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_evaluator_counts_immediate_collaboration_and_both_productive_agents():
    env = WarehouseEnv()
    before_td = env.reset()
    set_positions(env, [[0, 13], [2, 13], [5, 5], [8, 8]])
    observation, global_state = env._get_observations()
    before_td.set("observation", observation)
    before_td.set("global_state", global_state)
    before = _extract_env_snapshot(before_td)
    actions = torch.tensor([env.INTERACT, env.INTERACT, env.NOOP, env.NOOP])
    transition = before_td.clone()
    transition.set("action", actions)
    result = env.step(transition).get("next")
    after = _extract_env_snapshot(result)
    events = _count_resource_events(env, before, after)
    productive = _get_productive_interactors(env, before, after, actions)
    assert events["heavy_pickups"] == 1
    assert events["supporter_assignments"] == 1
    assert events["supporter_involved_successful_pickup"] == 1
    assert events["immediate_heavy_pickups"] == 1
    assert productive == {0, 1}


def test_heavy_reservation_assignment_simultaneous_pickup_and_role_release():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[0, 13], [2, 13], [1, 12], [8, 8]])
    first = step(env, [env.INTERACT, env.NOOP, env.NOOP, env.NOOP])
    assert int(first.get("resource_status")[2]) == env.RESERVED
    assert int(first.get("resource_owner")[2]) == 0
    roles = first.get("observation")[:, env.role_feature_start:]
    assert roles[0].tolist() == [0.0, 1.0, 0.0, 0.0]

    second = step(env, [env.INTERACT, env.INTERACT, env.NOOP, env.NOOP])
    assert int(second.get("resource_status")[2]) == env.CARRIED
    assert int(second.get("resource_carrier")[2]) == 0
    assert int(second.get("resource_supporter")[2]) == -1
    assert second.get("event_counts")[env.EVENT_NAMES.index("supporter_assignments")] == 1
    assert second.get("event_counts")[env.EVENT_NAMES.index("reservations_completed")] == 1
    roles = second.get("observation")[:, env.role_feature_start:]
    assert roles[0].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert roles[1].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_owner_leaving_staging_ring_releases_reservation():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[0, 13], [4, 12], [6, 12], [9, 9]])
    step(env, [env.INTERACT, env.NOOP, env.NOOP, env.NOOP])
    assert int(env._resource_status[2]) == env.RESERVED
    step(env, [env.DOWN, env.NOOP, env.NOOP, env.NOOP])
    assert int(env._resource_status[2]) == env.AVAILABLE
    assert int(env._resource_owner[2]) == -1


def test_supporter_leaving_ring_is_replaced_and_timeout_expires():
    env = WarehouseEnv(reservation_timeout=8)
    env.reset()
    set_positions(env, [[0, 13], [2, 13], [1, 12], [9, 9]])
    step(env, [env.INTERACT, env.NOOP, env.NOOP, env.NOOP])
    assigned = step(env, [env.NOOP, env.INTERACT, env.NOOP, env.NOOP])
    assert int(assigned.get("resource_supporter")[2]) == 1
    replaced = step(env, [env.NOOP, env.RIGHT, env.INTERACT, env.NOOP])
    assert int(replaced.get("resource_supporter")[2]) == 2
    assert int(replaced.get("event_counts")[env.EVENT_NAMES.index("supporter_replacements")]) == 1

    for _ in range(5):
        last = step(env, [env.NOOP] * env.num_agents)
    assert int(last.get("resource_status")[2]) == env.AVAILABLE
    assert int(last.get("event_counts")[env.EVENT_NAMES.index("reservations_expired")]) == 1


def test_delayed_supporter_replacement_is_counted_when_new_supporter_joins():
    env = WarehouseEnv()
    env.reset()
    set_positions(env, [[0, 13], [2, 13], [1, 12], [9, 9]])
    step(env, [env.INTERACT, env.NOOP, env.NOOP, env.NOOP])
    step(env, [env.NOOP, env.INTERACT, env.NOOP, env.NOOP])
    left = step(env, [env.NOOP, env.RIGHT, env.NOOP, env.NOOP])
    assert int(left.get("resource_supporter")[2]) == -1
    assert int(left.get("event_counts")[env.EVENT_NAMES.index("supporter_replacements")]) == 0
    joined = step(env, [env.NOOP, env.NOOP, env.INTERACT, env.NOOP])
    assert int(joined.get("resource_supporter")[2]) == 2
    assert int(joined.get("event_counts")[env.EVENT_NAMES.index("supporter_assignments")]) == 1
    assert int(joined.get("event_counts")[env.EVENT_NAMES.index("supporter_replacements")]) == 1


def test_state_specs_and_reward_components_keep_critic_and_reward_contract():
    env = WarehouseEnv(progress_reward_scale=0.1)
    initial = env.reset()
    assert initial.get("observation").shape == (4, 304)
    assert initial.get("global_state").shape == (276,)
    assert initial.get("action_mask").shape == (4, 6)
    assert torch.all(initial.get("observation")[:, env.role_feature_start:].sum(-1) == 1)
    td = step(env, [env.NOOP] * 4)
    components = td.get("reward_components")
    torch.testing.assert_close(components.sum(), td.get("reward")[0, 0])
    assert components.shape == (4,)
