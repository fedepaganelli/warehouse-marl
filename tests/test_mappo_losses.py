
import pytest
import torch

from warehouse_marl.algorithms.losses import (
    compute_gae,
    compute_mappo_losses,
    normalize_advantages,
)


def test_gae_does_not_bootstrap_after_termination():
    advantages, returns = compute_gae(
        team_rewards=torch.tensor([1.0]),
        values=torch.tensor([0.5]),
        next_values=torch.tensor([10.0]),
        dones=torch.tensor([True]),
        terminated=torch.tensor([True]),
        truncated=torch.tensor([False]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    torch.testing.assert_close(advantages, torch.tensor([0.5]))
    torch.testing.assert_close(returns, torch.tensor([1.0]))


def test_gae_bootstraps_after_truncation():
    advantages, returns = compute_gae(
        team_rewards=torch.tensor([1.0]),
        values=torch.tensor([0.5]),
        next_values=torch.tensor([10.0]),
        dones=torch.tensor([True]),
        terminated=torch.tensor([False]),
        truncated=torch.tensor([True]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    torch.testing.assert_close(advantages, torch.tensor([9.5]))
    torch.testing.assert_close(returns, torch.tensor([10.0]))


def test_gae_does_not_bootstrap_after_intrinsic_horizon_termination():
    advantages, returns = compute_gae(
        team_rewards=torch.tensor([1.0]),
        values=torch.tensor([0.5]),
        next_values=torch.tensor([10.0]),
        dones=torch.tensor([True]),
        terminated=torch.tensor([True]),
        truncated=torch.tensor([False]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    torch.testing.assert_close(advantages, torch.tensor([0.5]))
    torch.testing.assert_close(returns, torch.tensor([1.0]))


def test_gae_does_not_propagate_across_episode_boundary():
    advantages, _ = compute_gae(
        team_rewards=torch.tensor([0.0, 1.0]),
        values=torch.tensor([0.0, 0.0]),
        next_values=torch.tensor([0.0, 0.0]),
        dones=torch.tensor([True, False]),
        terminated=torch.tensor([True, False]),
        truncated=torch.tensor([False, False]),
        gamma=0.9,
        gae_lambda=0.95,
    )

    torch.testing.assert_close(advantages, torch.tensor([0.0, 1.0]))


def test_normalize_advantages_zero_mean_and_unit_std():
    advantages = torch.tensor([1.0, 2.0, 3.0, 4.0])

    normalized = normalize_advantages(advantages)

    assert torch.isclose(
        normalized.mean(),
        torch.tensor(0.0),
        atol=1e-6,
    )

    assert torch.isclose(
        normalized.std(unbiased=False),
        torch.tensor(1.0),
        atol=1e-6,
    )


def test_normalize_advantages_constant_values():
    advantages = torch.tensor([3.0, 3.0, 3.0])

    normalized = normalize_advantages(advantages)

    assert torch.allclose(
        normalized,
        torch.zeros_like(normalized),
    )


def test_normalize_advantages_single_sample():
    advantages = torch.tensor([5.0])

    normalized = normalize_advantages(advantages)

    assert torch.equal(normalized, advantages)


def test_mappo_losses_output_shapes_and_finite_values():
    batch_size = 8
    num_agents = 4

    new_log_probs = torch.randn(
        batch_size,
        num_agents,
        requires_grad=True,
    )

    old_log_probs = torch.randn(
        batch_size,
        num_agents,
    )

    entropy = torch.rand(batch_size, num_agents)
    advantages = torch.randn(batch_size)

    predicted_values = torch.randn(
        batch_size,
        1,
        requires_grad=True,
    )

    returns = torch.randn(batch_size)

    total_loss, actor_loss, critic_loss, metrics = (
        compute_mappo_losses(
            new_log_probs=new_log_probs,
            old_log_probs=old_log_probs,
            entropy=entropy,
            advantages=advantages,
            predicted_values=predicted_values,
            returns=returns,
        )
    )

    assert total_loss.ndim == 0
    assert actor_loss.ndim == 0
    assert critic_loss.ndim == 0

    assert torch.isfinite(total_loss)
    assert torch.isfinite(actor_loss)
    assert torch.isfinite(critic_loss)

    assert "metrics/approx_kl" in metrics
    assert "metrics/clip_fraction" in metrics


def test_mappo_losses_produce_gradients():
    batch_size = 8
    num_agents = 4

    new_log_probs = torch.randn(
        batch_size,
        num_agents,
        requires_grad=True,
    )

    predicted_values = torch.randn(
        batch_size,
        1,
        requires_grad=True,
    )

    loss, _, _, _ = compute_mappo_losses(
        new_log_probs=new_log_probs,
        old_log_probs=torch.zeros(batch_size, num_agents),
        entropy=torch.ones(batch_size, num_agents),
        advantages=torch.randn(batch_size),
        predicted_values=predicted_values,
        returns=torch.randn(batch_size),
    )

    loss.backward()

    assert new_log_probs.grad is not None
    assert predicted_values.grad is not None

    assert torch.isfinite(new_log_probs.grad).all()
    assert torch.isfinite(predicted_values.grad).all()


def test_mappo_losses_reject_incompatible_log_prob_shapes():
    with pytest.raises(ValueError):
        compute_mappo_losses(
            new_log_probs=torch.zeros(8, 4),
            old_log_probs=torch.zeros(8, 3),
            entropy=torch.ones(8, 4),
            advantages=torch.ones(8),
            predicted_values=torch.zeros(8, 1),
            returns=torch.ones(8),
        )


def test_mappo_losses_reject_incompatible_advantage_shape():
    with pytest.raises(ValueError):
        compute_mappo_losses(
            new_log_probs=torch.zeros(8, 4),
            old_log_probs=torch.zeros(8, 4),
            entropy=torch.ones(8, 4),
            advantages=torch.ones(8, 1),
            predicted_values=torch.zeros(8, 1),
            returns=torch.ones(8),
        )


def test_mappo_losses_accepts_flat_critic_values():
    batch_size = 8
    num_agents = 4

    result = compute_mappo_losses(
        new_log_probs=torch.zeros(batch_size, num_agents),
        old_log_probs=torch.zeros(batch_size, num_agents),
        entropy=torch.ones(batch_size, num_agents),
        advantages=torch.ones(batch_size),
        predicted_values=torch.zeros(batch_size),
        returns=torch.ones(batch_size),
    )

    assert torch.isfinite(result[0])
