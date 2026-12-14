from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch
from tensordict import TensorDict

# Ensure `src/` is importable when running pytest from repository root.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from warehouse_marl.environments.warehouse_env import WarehouseEnv


def _next_td(step_out: TensorDict) -> TensorDict:
    sub = step_out.get("next", default=None)
    return sub if isinstance(sub, TensorDict) else step_out


def _step(env: WarehouseEnv, actions: list[int]) -> TensorDict:
    """Execute one environment step and return the resulting TensorDict."""
    action_tensor = torch.tensor(actions, dtype=torch.int64)

    step_out = env.step(
        TensorDict(
            {"action": action_tensor},
            batch_size=torch.Size([]),
        )
    )
    return _next_td(step_out)


def _place_robots(
    env: WarehouseEnv,
    positions: list[list[int]],
) -> None:
    env._positions = torch.tensor(
        positions,
        dtype=torch.int64,
        device=env.device,
    )


def test_specs_and_dimensions():
    env = WarehouseEnv(
        grid_size=15,
        num_agents=4,
        max_steps=200,
        reservation_timeout=25,
    )

    assert env.action_spec.n == 6
    assert tuple(env.action_spec.shape) == (4,)

    expected_local_obs_dim = 2 + 6 * 49 + 3 + 1 + 4  # 304
    assert env.local_obs_dim == expected_local_obs_dim
    assert tuple(
        env.observation_spec["observation"].shape
    ) == (4, expected_local_obs_dim)
    assert env.observation_spec["observation"].dtype == torch.float32
    assert tuple(env.observation_spec["action_mask"].shape) == (4, 6)
    assert env.observation_spec["action_mask"].dtype == torch.bool

    assert tuple(
        env.observation_spec["global_state"].shape
    ) == (env.global_state_dim,)
    assert env.observation_spec["global_state"].dtype == torch.float32

    assert env.observation_spec["resource_status"].n == 4
    assert env.observation_spec["collab_status"].n == 3


def test_local_observation_uses_centered_7x7_maps_and_marks_outside_as_obstacle():
    env = WarehouseEnv()
    td = env.reset()
    _place_robots(env, [[0, 0], [5, 5], [8, 8], [13, 13]])
    observation, global_state = env._get_observations()

    assert observation.shape == (4, 304)
    assert global_state.shape == (276,)
    maps = observation[:, 2:296].reshape(4, 6, 7, 7)
    # Agent is at the center of its own local map, and is omitted from the
    # other-robots channel.
    assert maps[0, 5, 3, 3] == 0
    # From (0, 0), local cell (row 3, col 2) is world (-1, 0).
    assert maps[0, 0, 3, 2] == 1
    # A real shelf cell is represented at its translated local coordinate.
    _place_robots(env, [[5, 3], [0, 0], [8, 8], [13, 13]])
    observation, _ = env._get_observations()
    maps = observation[:, 2:296].reshape(4, 6, 7, 7)
    assert maps[0, 0, 3, 0] == 1  # world obstacle (2, 3)


def test_action_mask_blocks_boundaries_and_static_obstacles_only():
    env = WarehouseEnv()
    env.reset()
    _place_robots(env, [[0, 0], [2, 2], [5, 5], [8, 8]])
    masks = env._get_action_mask()
    assert masks[0, env.NOOP]
    assert not masks[0, env.UP]
    assert not masks[0, env.LEFT]
    assert masks[0, env.DOWN]
    assert masks[0, env.RIGHT]

    # From (2,2), DOWN enters shelf cell (2,3); RIGHT is occupied by a
    # different robot but remains available because movement is simultaneous.
    _place_robots(env, [[2, 2], [3, 2], [5, 5], [8, 8]])
    masks = env._get_action_mask()
    assert not masks[0, env.DOWN]
    assert masks[0, env.RIGHT]


def test_interact_mask_preserves_standard_and_heavy_cooperation():
    env = WarehouseEnv()
    env.reset()
    _place_robots(env, [[1, 1], [4, 4], [5, 5], [13, 13]])
    env._resource_status.fill_(env.DELIVERED)
    env._resource_positions[0] = torch.tensor([1, 1], device=env.device)
    env._resource_types[0] = env.STANDARD
    env._resource_status[0] = env.AVAILABLE
    env._resource_positions[1] = torch.tensor([4, 5], device=env.device)
    env._resource_types[1] = env.HEAVY
    env._resource_status[1] = env.AVAILABLE
    _place_robots(env, [[1, 1], [4, 5], [4, 4], [13, 13]])
    masks = env._get_action_mask()
    assert masks[0, env.INTERACT]  # Standard pickup at the resource.
    assert not masks[1, env.INTERACT]  # Heavy pickup is from adjacent cells.
    assert masks[2, env.INTERACT]  # Adjacent owner/helper can interact.
    assert not masks[3, env.INTERACT]

    # Reserved-resource sensing omits owner/type, so adjacent agents remain
    # eligible to interact and an assigned supporter is never masked.
    env._resource_status[1] = env.RESERVED
    env._resource_owner[1] = 1
    env._resource_supporter[1] = 2
    _place_robots(env, [[1, 1], [3, 5], [4, 4], [13, 13]])
    masks = env._get_action_mask()
    assert masks[1, env.INTERACT]
    assert masks[2, env.INTERACT]
    assert torch.all(masks[:, env.NOOP])


def test_reward_shaping_is_disabled_by_default():
    env = WarehouseEnv()
    env.reset()

    next_td = _step(env, [WarehouseEnv.NOOP] * 4)

    torch.testing.assert_close(
        next_td.get("reward"),
        torch.full((4, 1), -0.01),
    )


def test_navigation_potential_increases_towards_available_resource():
    env = WarehouseEnv(progress_reward_scale=0.1)
    env.reset()
    _place_robots(env, [[4, 1], [9, 7], [1, 8], [13, 7]])

    potential_before = env._navigation_potential()
    env._positions[0] = torch.tensor([3, 1], device=env.device)
    potential_after = env._navigation_potential()

    # Agent 0 moves one shortest-path step closer to resource 0. The
    # team potential is the negative mean distance over four agents.
    torch.testing.assert_close(
        potential_after - potential_before,
        torch.tensor(0.25, device=env.device),
    )


def test_navigation_potential_increases_towards_station_while_carrying():
    env = WarehouseEnv(progress_reward_scale=0.1)
    env.reset()
    _place_robots(env, [[7, 1], [9, 7], [1, 8], [13, 7]])
    env._resource_status[0] = env.CARRIED
    env._resource_carrier[0] = 0
    env._carrying[0] = 0

    potential_before = env._navigation_potential()
    env._positions[0] = torch.tensor([7, 2], device=env.device)
    potential_after = env._navigation_potential()

    # Agent 0 moves one shortest-path step towards the station at (7, 7).
    torch.testing.assert_close(
        potential_after - potential_before,
        torch.tensor(0.25, device=env.device),
    )


def test_invalid_environment_configuration():
    with pytest.raises(ValueError, match="grid_size must be 15"):
        WarehouseEnv(grid_size=10)

    with pytest.raises(ValueError, match="num_agents must be 4"):
        WarehouseEnv(num_agents=3)

    with pytest.raises(ValueError, match="max_steps must be greater"):
        WarehouseEnv(max_steps=0)

    with pytest.raises(TypeError, match="max_steps must be an integer"):
        WarehouseEnv(max_steps=2.5)

    with pytest.raises(ValueError, match="reservation_timeout must be greater"):
        WarehouseEnv(reservation_timeout=0)

    with pytest.raises(
        TypeError,
        match="reservation_timeout must be an integer",
    ):
        WarehouseEnv(reservation_timeout=2.5)


def test_reset_and_step_tensordict_compatibility():
    env = WarehouseEnv(
        grid_size=15,
        num_agents=4,
        max_steps=200,
        reservation_timeout=25,
    )
    env.set_seed(42)

    td = env.reset()

    assert isinstance(td, TensorDict)
    assert td.get("observation").shape == (4, env.local_obs_dim)
    assert td.get("global_state").shape == (env.global_state_dim,)
    assert not bool(td.get("done").any().item())
    assert not bool(td.get("terminated").any().item())
    assert not bool(td.get("truncated").any().item())

    next_td = _step(env, [WarehouseEnv.NOOP] * 4)

    assert next_td.get("reward").shape == (4, 1)
    assert next_td.get("reward").dtype == torch.float32
    assert next_td.get("done").shape == (1,)
    assert next_td.get("terminated").shape == (1,)
    assert next_td.get("truncated").shape == (1,)


def test_standard_resource_single_step_pickup_and_delivery():
    env = WarehouseEnv()
    env.reset()

    # Standard resource 0 is at [1, 1].
    _place_robots(
        env,
        [
            [1, 1],
            [5, 5],
            [6, 5],
            [8, 5],
        ],
    )

    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[0].item()) == WarehouseEnv.CARRIED
    assert int(td.get("resource_carrier")[0].item()) == 0
    assert int(td.get("carrying")[0].item()) == 0

    # Deliver the resource at [7, 7].
    env._positions[0] = env._delivery_station.clone()

    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[0].item()) == WarehouseEnv.DELIVERED
    assert int(td.get("resource_carrier")[0].item()) == -1
    assert int(td.get("carrying")[0].item()) == -1


@pytest.mark.parametrize("potential_mode", ["current", "task_aware"])
def test_full_mission_completion_bonus_and_terminal_pbrs(potential_mode: str):
    beta = 0.1
    env = WarehouseEnv(
        max_steps=20,
        progress_reward_scale=beta,
        progress_potential_mode=potential_mode,
    )
    env.reset()

    # Construct a final standard delivery; the other mission resources are
    # already delivered.
    env._resource_status.fill_(env.DELIVERED)
    env._resource_carrier.fill_(-1)
    env._resource_owner.fill_(-1)
    env._resource_supporter.fill_(-1)
    env._collab_status.fill_(env.COLLAB_NONE)
    env._reservation_age.zero_()
    env._carrying.fill_(-1)
    resource_id = 0
    env._resource_status[resource_id] = env.CARRIED
    env._resource_carrier[resource_id] = 0
    env._carrying[0] = resource_id
    env._positions[0] = env._delivery_station.clone()
    env._mission_completed = False

    potential_before = float(env._progress_potential().item())
    next_td = _step(env, [env.INTERACT, env.NOOP, env.NOOP, env.NOOP])

    assert env._mission_completed is True
    assert int(next_td.get("resource_status")[resource_id].item()) == env.DELIVERED
    assert bool(next_td.get("terminated").item())
    assert not bool(next_td.get("truncated").item())
    assert bool(next_td.get("done").item())
    assert float(env._progress_potential().item()) == 0.0
    expected_reward = -0.01 + 5.0 + 10.0 - beta * potential_before
    torch.testing.assert_close(
        next_td.get("reward"),
        torch.full((env.num_agents, 1), expected_reward),
    )

    # Even if stepped again directly, the completion bonus is not repeated.
    repeated_td = _step(env, [env.NOOP] * env.num_agents)
    assert bool(repeated_td.get("terminated").item())
    assert float(repeated_td.get("reward")[0, 0].item()) == pytest.approx(-0.01)


def test_heavy_resource_reservation_and_cooperative_pickup():
    env = WarehouseEnv()
    env.reset()

    # Heavy resource 2 is at [1, 13]; robots stage in adjacent cells.
    _place_robots(
        env,
        [
            [0, 13],
            [2, 13],
            [6, 6],
            [8, 8],
        ],
    )

    # Step 1: only robot 0 interacts and becomes the owner.
    td1 = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td1.get("resource_status")[2].item()) == WarehouseEnv.RESERVED
    assert int(td1.get("resource_owner")[2].item()) == 0
    assert int(td1.get("resource_supporter")[2].item()) == -1
    assert int(td1.get("collab_status")[2].item()) == (
        WarehouseEnv.COLLAB_WAITING_SUPPORTER
    )

    # Step 2: owner and adjacent supporter interact simultaneously.
    td2 = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td2.get("resource_status")[2].item()) == WarehouseEnv.CARRIED
    assert int(td2.get("resource_carrier")[2].item()) == 0
    assert int(td2.get("carrying")[0].item()) == 2
    assert int(td2.get("carrying")[1].item()) == -1

    # Reservation fields must be cleared after pickup.
    assert int(td2.get("resource_owner")[2].item()) == -1
    assert int(td2.get("resource_supporter")[2].item()) == -1
    assert int(td2.get("collab_status")[2].item()) == (
        WarehouseEnv.COLLAB_NONE
    )
    assert int(td2.get("reservation_age")[2].item()) == 0


def test_heavy_resource_can_be_picked_up_in_initial_timestep():
    env = WarehouseEnv()
    env.reset()

    _place_robots(
        env,
        [
            [0, 13],
            [2, 13],
            [6, 6],
            [8, 8],
        ],
    )

    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.CARRIED
    assert int(td.get("resource_carrier")[2].item()) == 0
    assert int(td.get("carrying")[0].item()) == 2

    # No intermediate reservation should remain.
    assert int(td.get("resource_owner")[2].item()) == -1
    assert int(td.get("resource_supporter")[2].item()) == -1
    assert int(td.get("collab_status")[2].item()) == (
        WarehouseEnv.COLLAB_NONE
    )


def test_supporter_is_assigned_after_reservation():
    env = WarehouseEnv()
    env.reset()

    _place_robots(
        env,
        [
            [0, 13],
            [2, 13],
            [6, 6],
            [8, 8],
        ],
    )

    # Create reservation.
    _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    # Robot 1 explicitly accepts the supporter role.
    td = _step(
        env,
        [
            WarehouseEnv.NOOP,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.RESERVED
    assert int(td.get("resource_owner")[2].item()) == 0
    assert int(td.get("resource_supporter")[2].item()) == 1
    assert int(td.get("collab_status")[2].item()) == (
        WarehouseEnv.COLLAB_SUPPORTER_READY
    )


def test_valid_supporter_is_not_replaced_arbitrarily():
    env = WarehouseEnv()
    env.reset()

    # Robots 1 and 2 are both adjacent to the heavy resource.
    _place_robots(
        env,
        [
            [0, 13],
            [2, 13],
            [1, 12],
            [8, 8],
        ],
    )

    # Robot 0 creates the reservation.
    _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    # Robot 1 becomes the assigned supporter.
    _step(
        env,
        [
            WarehouseEnv.NOOP,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    # Robot 2 also interacts, but robot 1 remains adjacent and free.
    td = _step(
        env,
        [
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_supporter")[2].item()) == 1
    assert int(td.get("collab_status")[2].item()) == (
        WarehouseEnv.COLLAB_SUPPORTER_READY
    )


def test_supporter_is_replaced_when_leaving_adjacency():
    env = WarehouseEnv()
    env.reset()

    _place_robots(
        env,
        [
            [0, 13],
            [2, 13],
            [1, 12],
            [8, 8],
        ],
    )

    # Robot 0 creates the reservation.
    _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    # Robot 1 becomes the supporter.
    _step(
        env,
        [
            WarehouseEnv.NOOP,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(env._resource_supporter[2].item()) == 1

    # Robot 1 moves away; robot 2 interacts from an adjacent cell.
    td = _step(
        env,
        [
            WarehouseEnv.NOOP,
            WarehouseEnv.RIGHT,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.RESERVED
    assert int(td.get("resource_owner")[2].item()) == 0
    assert int(td.get("resource_supporter")[2].item()) == 2
    assert int(td.get("collab_status")[2].item()) == (
        WarehouseEnv.COLLAB_SUPPORTER_READY
    )


def test_replacement_supporter_can_complete_cooperative_pickup():
    env = WarehouseEnv()
    env.reset()

    _place_robots(
        env,
        [
            [0, 13],
            [2, 13],
            [1, 12],
            [8, 8],
        ],
    )

    # Create reservation and assign robot 1 as supporter.
    _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )
    _step(
        env,
        [
            WarehouseEnv.NOOP,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    # Robot 1 leaves; robot 2 replaces it.
    _step(
        env,
        [
            WarehouseEnv.NOOP,
            WarehouseEnv.RIGHT,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
        ],
    )

    # The owner and replacement supporter interact simultaneously.
    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.CARRIED
    assert int(td.get("resource_carrier")[2].item()) == 0
    assert int(td.get("carrying")[0].item()) == 2

    assert int(td.get("resource_owner")[2].item()) == -1
    assert int(td.get("resource_supporter")[2].item()) == -1
    assert int(td.get("collab_status")[2].item()) == (
        WarehouseEnv.COLLAB_NONE
    )


def test_reservation_timeout_releases_to_available():
    env = WarehouseEnv(reservation_timeout=25)
    env.reset()

    _place_robots(
        env,
        [
            [0, 13],
            [5, 5],
            [6, 6],
            [8, 8],
        ],
    )

    # Create reservation.
    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.RESERVED

    # Advance until the reservation expires.
    for _ in range(24):
        td = _step(env, [WarehouseEnv.NOOP] * 4)

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.AVAILABLE
    assert int(td.get("resource_owner")[2].item()) == -1
    assert int(td.get("resource_supporter")[2].item()) == -1
    assert int(td.get("collab_status")[2].item()) == WarehouseEnv.COLLAB_NONE
    assert int(td.get("reservation_age")[2].item()) == 0


def test_owner_interactions_do_not_reset_reservation_timeout():
    env = WarehouseEnv(reservation_timeout=4)
    env.reset()

    _place_robots(
        env,
        [
            [0, 13],
            [5, 5],
            [6, 6],
            [8, 8],
        ],
    )

    # First interaction creates the reservation (age becomes 1).
    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.RESERVED
    assert int(td.get("reservation_age")[2].item()) == 1

    # Further owner interactions must not reset the timer.
    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )
    assert int(td.get("reservation_age")[2].item()) == 2

    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )
    assert int(td.get("reservation_age")[2].item()) == 3

    # Reservation expires at the original deadline.
    td = _step(
        env,
        [
            WarehouseEnv.INTERACT,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
            WarehouseEnv.NOOP,
        ],
    )

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.AVAILABLE
    assert int(td.get("resource_owner")[2].item()) == -1
    assert int(td.get("resource_supporter")[2].item()) == -1
    assert int(td.get("collab_status")[2].item()) == WarehouseEnv.COLLAB_NONE
    assert int(td.get("reservation_age")[2].item()) == 0


def test_task_horizon_is_terminal_at_max_steps():
    env = WarehouseEnv(max_steps=5)
    env.reset()

    for step_idx in range(5):
        td = _step(env, [WarehouseEnv.NOOP] * 4)

        if step_idx < 4:
            assert not bool(td.get("terminated").item())
            assert not bool(td.get("truncated").item())
            assert not bool(td.get("done").item())

    assert bool(td.get("terminated").item())
    assert not bool(td.get("truncated").item())
    assert bool(td.get("done").item())
