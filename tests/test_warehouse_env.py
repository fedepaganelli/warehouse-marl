from __future__ import annotations

from pathlib import Path
import sys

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


def test_specs_and_dimensions():
    env = WarehouseEnv(grid_size=15, num_agents=4, max_steps=200, reservation_timeout=25)

    assert env.action_spec.n == 6
    assert tuple(env.action_spec.shape) == (4,)

    expected_local_obs_dim = 2 + 6 * 9 + 3 + 1  # 62
    assert env.local_obs_dim == expected_local_obs_dim
    assert tuple(env.observation_spec["observation"].shape) == (4, expected_local_obs_dim)
    assert env.observation_spec["observation"].dtype == torch.float32

    assert tuple(env.observation_spec["global_state"].shape) == (env.global_state_dim,)
    assert env.observation_spec["global_state"].dtype == torch.float32
    assert env.observation_spec["resource_status"].n == 4
    assert env.observation_spec["collab_status"].n == 3


def test_reset_and_step_tensordict_compatibility():
    env = WarehouseEnv(grid_size=15, num_agents=4, max_steps=200, reservation_timeout=25)
    env.set_seed(42)

    td = env.reset()
    assert isinstance(td, TensorDict)
    assert td.get("observation").shape == (4, env.local_obs_dim)
    assert td.get("global_state").shape == (env.global_state_dim,)
    assert not bool(td.get("done").any().item())
    assert not bool(td.get("terminated").any().item())
    assert not bool(td.get("truncated").any().item())

    actions = torch.zeros((4,), dtype=torch.int64)
    step_out = env.step(TensorDict({"action": actions}, batch_size=torch.Size([])))
    next_td = _next_td(step_out)

    assert next_td.get("reward").shape == (4, 1)
    assert next_td.get("reward").dtype == torch.float32
    assert next_td.get("done").shape == (1,)
    assert next_td.get("terminated").shape == (1,)
    assert next_td.get("truncated").shape == (1,)


def test_standard_resource_single_step_pickup_and_delivery():
    env = WarehouseEnv(grid_size=15, num_agents=4, max_steps=200, reservation_timeout=25)
    env.reset()

    # Standard resource 0 is at [1, 1]; delivery station is at [7, 7].
    env._positions = torch.tensor(
        [[1, 1], [5, 5], [6, 5], [8, 5]],
        dtype=torch.int64,
    )

    pickup_actions = torch.tensor(
        [WarehouseEnv.INTERACT, WarehouseEnv.NOOP, WarehouseEnv.NOOP, WarehouseEnv.NOOP],
        dtype=torch.int64,
    )
    td = _next_td(env.step(TensorDict({"action": pickup_actions}, batch_size=torch.Size([]))))

    assert int(td.get("resource_status")[0].item()) == WarehouseEnv.CARRIED
    assert int(td.get("resource_carrier")[0].item()) == 0
    assert int(td.get("carrying")[0].item()) == 0

    # Place robot 0 directly on delivery station [7, 7] and execute INTERACT.
    env._positions[0] = env._delivery_station.clone()
    deliver_actions = torch.tensor(
        [WarehouseEnv.INTERACT, WarehouseEnv.NOOP, WarehouseEnv.NOOP, WarehouseEnv.NOOP],
        dtype=torch.int64,
    )
    td_after_delivery = _next_td(
        env.step(TensorDict({"action": deliver_actions}, batch_size=torch.Size([])))
    )

    assert int(td_after_delivery.get("resource_status")[0].item()) == WarehouseEnv.DELIVERED
    assert int(td_after_delivery.get("resource_carrier")[0].item()) == -1
    assert int(td_after_delivery.get("carrying")[0].item()) == -1


def test_heavy_resource_reservation_and_cooperative_pickup():
    env = WarehouseEnv(grid_size=15, num_agents=4, max_steps=200, reservation_timeout=25)
    env.reset()

    # Heavy resource 2 is at [1, 13].
    # Step 1: only robot 0 on [1, 13] interacts -> becomes RESERVED with owner=0.
    env._positions = torch.tensor(
        [[1, 13], [2, 13], [6, 6], [8, 8]],
        dtype=torch.int64,
    )
    step1_actions = torch.tensor(
        [WarehouseEnv.INTERACT, WarehouseEnv.NOOP, WarehouseEnv.NOOP, WarehouseEnv.NOOP],
        dtype=torch.int64,
    )
    td1 = _next_td(env.step(TensorDict({"action": step1_actions}, batch_size=torch.Size([]))))

    assert int(td1.get("resource_status")[2].item()) == WarehouseEnv.RESERVED
    assert int(td1.get("resource_owner")[2].item()) == 0
    assert int(td1.get("collab_status")[2].item()) == WarehouseEnv.COLLAB_WAITING_SUPPORTER

    # Step 2: robot 0 on [1, 13] and adjacent supporter robot 1 on [2, 13] both INTERACT -> CARRIED.
    step2_actions = torch.tensor(
        [WarehouseEnv.INTERACT, WarehouseEnv.INTERACT, WarehouseEnv.NOOP, WarehouseEnv.NOOP],
        dtype=torch.int64,
    )
    td2 = _next_td(env.step(TensorDict({"action": step2_actions}, batch_size=torch.Size([]))))

    assert int(td2.get("resource_status")[2].item()) == WarehouseEnv.CARRIED
    assert int(td2.get("resource_carrier")[2].item()) == 0
    assert int(td2.get("carrying")[0].item()) == 2
    assert int(td2.get("carrying")[1].item()) == -1
    assert int(td2.get("resource_owner")[2].item()) == -1
    assert int(td2.get("resource_supporter")[2].item()) == -1


def test_reservation_timeout_releases_to_available():
    env = WarehouseEnv(grid_size=15, num_agents=4, max_steps=200, reservation_timeout=25)
    env.reset()

    # Place robot 0 on heavy resource 2 at [1, 13] and reserve it.
    env._positions = torch.tensor(
        [[1, 13], [5, 5], [6, 6], [8, 8]],
        dtype=torch.int64,
    )
    noop_actions = torch.zeros((4,), dtype=torch.int64)
    interact_r0 = torch.tensor(
        [WarehouseEnv.INTERACT, WarehouseEnv.NOOP, WarehouseEnv.NOOP, WarehouseEnv.NOOP],
        dtype=torch.int64,
    )

    td = _next_td(env.step(TensorDict({"action": interact_r0}, batch_size=torch.Size([]))))
    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.RESERVED

    # Advance 24 more steps (total age reaches 25 at the 25th step after reservation).
    for _ in range(24):
        td = _next_td(env.step(TensorDict({"action": noop_actions}, batch_size=torch.Size([]))))

    assert int(td.get("resource_status")[2].item()) == WarehouseEnv.AVAILABLE
    assert int(td.get("resource_owner")[2].item()) == -1
    assert int(td.get("resource_supporter")[2].item()) == -1
    assert int(td.get("collab_status")[2].item()) == WarehouseEnv.COLLAB_NONE


def test_truncation_at_max_steps():
    env = WarehouseEnv(grid_size=15, num_agents=4, max_steps=5, reservation_timeout=25)
    env.reset()
    noop_actions = torch.zeros((4,), dtype=torch.int64)

    for step_idx in range(5):
        td = _next_td(env.step(TensorDict({"action": noop_actions}, batch_size=torch.Size([]))))
        if step_idx < 4:
            assert not bool(td.get("truncated").item())
            assert not bool(td.get("done").item())

    assert bool(td.get("truncated").item())
    assert not bool(td.get("terminated").item())
    assert bool(td.get("done").item())