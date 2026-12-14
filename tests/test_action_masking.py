import math

import torch
from tensordict import TensorDict

from warehouse_marl.algorithms.actor import SharedActor
from warehouse_marl.algorithms.critic import CentralizedCritic
from warehouse_marl.algorithms.mappo import MAPPO
from warehouse_marl.environments.warehouse_env import WarehouseEnv


def test_actor_distribution_respects_masks_for_sampling_and_evaluation():
    actor = SharedActor(obs_dim=304, num_actions=6, hidden_dims=(16, 16))
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()

    observation = torch.zeros(4, 304)
    mask = torch.zeros(4, 6, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 4] = True

    distribution = actor.get_dist(observation, mask)
    torch.testing.assert_close(
        distribution.probs[:, [1, 2, 3, 5]],
        torch.zeros(4, 4),
    )
    torch.testing.assert_close(distribution.probs[:, 0], torch.full((4,), 0.5))
    torch.testing.assert_close(distribution.probs[:, 4], torch.full((4,), 0.5))

    output = actor(
        TensorDict(
            {"observation": observation, "action_mask": mask},
            batch_size=[],
        ),
        deterministic=True,
    )
    assert torch.all(output.get("action") == 0)  # Equal logits: first allowed argmax.
    log_prob, entropy = actor.evaluate_actions(
        observation,
        output.get("action"),
        mask,
    )
    torch.testing.assert_close(log_prob, torch.full((4,), math.log(0.5)))
    torch.testing.assert_close(entropy, torch.full((4,), math.log(2.0)))

    single_action_mask = torch.zeros(4, 6, dtype=torch.bool)
    single_action_mask[:, 4] = True
    for _ in range(20):
        stochastic = actor(
            TensorDict(
                {
                    "observation": observation,
                    "action_mask": single_action_mask,
                },
                batch_size=[],
            ),
            deterministic=False,
        )
        assert torch.all(stochastic.get("action") == 4)


def test_actor_handles_empty_masks_and_batched_masks():
    actor = SharedActor(obs_dim=304, num_actions=6, hidden_dims=(16, 16))
    observations = torch.randn(3, 4, 304)
    masks = torch.zeros(3, 4, 6, dtype=torch.bool)
    distribution = actor.get_dist(observations, masks)
    assert distribution.probs.shape == (3, 4, 6)
    assert torch.isfinite(distribution.entropy()).all()
    assert torch.all(distribution.probs[..., 0] == 1)
    for _ in range(10):
        output = actor(
            TensorDict(
                {"observation": observations, "action_mask": masks},
                batch_size=[3],
            ),
        )
        assert torch.all(output.get("action") == WarehouseEnv.NOOP)


def test_ppo_reuses_action_masks_stored_with_rollout_transitions():
    env = WarehouseEnv(progress_reward_scale=0.1)
    current = env.reset()
    actor = SharedActor(obs_dim=304, hidden_dims=(16, 16))
    critic = CentralizedCritic(state_dim=276, hidden_dims=(16, 16))
    mappo = MAPPO(
        actor,
        critic,
        ppo_epochs=1,
        mini_batch_size=4,
        normalize_advantages=False,
    )

    records = []
    for _ in range(4):
        with torch.no_grad():
            policy_td = actor(current.clone())
        step_input = current.clone()
        step_input.set("action", policy_td.get("action"))
        step_out = env.step(step_input)
        next_td = step_out.get("next", step_out)
        records.append(
            TensorDict(
                {
                    "observation": current.get("observation").clone(),
                    "action_mask": current.get("action_mask").clone(),
                    "global_state": current.get("global_state").clone(),
                    "next_global_state": next_td.get("global_state").clone(),
                    "action": policy_td.get("action").clone(),
                    "sample_log_prob": policy_td.get("sample_log_prob").clone(),
                    "reward": next_td.get("reward").clone(),
                    "done": next_td.get("done").clone(),
                    "terminated": next_td.get("terminated").clone(),
                    "truncated": next_td.get("truncated").clone(),
                },
                batch_size=[],
            )
        )
        current = next_td

    rollout = torch.stack(records)
    expected_masks = rollout.get("action_mask").clone()
    rollout = mappo.compute_advantages(rollout)

    observed_masks = []
    original_evaluate = actor.evaluate_actions

    def capture_evaluate(obs, actions, action_mask=None):
        observed_masks.append(action_mask.detach().clone())
        return original_evaluate(obs, actions, action_mask)

    actor.evaluate_actions = capture_evaluate
    metrics = mappo.update(rollout)
    actor.evaluate_actions = original_evaluate

    assert metrics
    assert observed_masks
    # One PPO epoch over four rollout records: the minibatch permutation may
    # reorder rows, but it must preserve each stored per-transition mask.
    actual = torch.cat(observed_masks, dim=0)
    expected_rows = sorted(tuple(row.tolist()) for row in expected_masks.reshape(-1, 6))
    actual_rows = sorted(tuple(row.tolist()) for row in actual.reshape(-1, 6))
    assert actual_rows == expected_rows
