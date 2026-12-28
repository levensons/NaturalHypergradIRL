import pytest
import torch
from torch import nn

from src.algorithms.ml_irl import MLIRL


class LinearReward(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.tensor([1.0, 2.0]))

    def forward(self, states, actions):
        return torch.cat((states, actions), dim=1) @ self.weights


def trajectory(states, actions):
    return {
        "states": torch.tensor(states, dtype=torch.float32).reshape(-1, 1),
        "actions": torch.tensor(actions, dtype=torch.float32).reshape(-1, 1),
    }


def test_gradient_averages_discounted_features_per_trajectory():
    optimizer = MLIRL(LinearReward(), alpha=0.25, gamma=0.5, lr=1e-4)
    expert = [trajectory([1, 2], [1, 0]), trajectory([4], [3])]
    agent = [trajectory([1, 0, 4], [0, 2, 0])]

    # Discounted features: expert mean = ([2, 1] + [4, 3]) / 2, agent = [2, 1].
    gradient = optimizer.gradient(expert, agent)
    torch.testing.assert_close(gradient, torch.tensor([-4.0, -4.0]))
    assert optimizer.loss_value == pytest.approx(-12.0)
    assert not gradient.requires_grad
    assert optimizer.reward.weights.grad is None


@pytest.mark.parametrize("limit, expected_norm", [(None, 5.0), (0.0, 5.0), (1.0, 1.0), (10.0, 5.0)])
def test_reward_gradient_clipping_preserves_direction(limit, expected_norm):
    optimizer = MLIRL(LinearReward(), alpha=1.0, gamma=0.99, lr=1e-4, max_grad_norm=limit)
    gradient = optimizer.step([trajectory([0], [4])], [trajectory([3], [0])])

    expected = torch.tensor([3.0, -4.0]) * (expected_norm / 5.0)
    torch.testing.assert_close(gradient, expected)
    torch.testing.assert_close(optimizer.reward.weights.grad, expected)
    assert optimizer.raw_grad_norm == pytest.approx(5.0)
    assert optimizer.clipped_grad_norm == pytest.approx(expected_norm)


def test_nonfinite_gradient_does_not_update_reward():
    optimizer = MLIRL(LinearReward(), alpha=0.2, gamma=0.99, lr=1e-4)
    before = optimizer.reward.weights.detach().clone()
    with pytest.raises(FloatingPointError):
        optimizer.step([trajectory([1], [0])], [trajectory([float("nan")], [0])])
    torch.testing.assert_close(optimizer.reward.weights, before)
    assert not optimizer.optimizer.state
