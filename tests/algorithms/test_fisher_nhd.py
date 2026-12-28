import pytest
import torch
import torch.nn as nn

from src.algorithms.fisher_nhd import FisherNHD
from src.envs.cartpole.models import Policy as CartPolePolicy
from src.envs.hopper.models import Policy as HopperPolicy
from src.envs.lqr.models import Policy as LQRPolicy


class DummyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2, bias=False)

    def log_prob(self, states, actions):
        logits = self.linear(states)
        log_probs = torch.log_softmax(logits, dim=-1)
        return log_probs.gather(1, actions.long().reshape(-1, 1)).squeeze(1)


class DummyReward(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, states, actions):
        return self.linear(states).squeeze(-1)


@pytest.fixture
def nhd():
    torch.manual_seed(0)

    return FisherNHD(
        reward=DummyReward(),
        policy=DummyPolicy(),
        gamma=0.9,
        alpha=0.5,
        beta=0.0,
        lr=1e-2,
        fisher_reg=1e-2,
        fisher_batch_size=3,
    )


@pytest.fixture
def trajectories():
    return [
        {
            "states": torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            "actions": torch.tensor([0, 1, 0]),
        },
        {
            "states": torch.tensor([[0.5, 1.0], [1.0, -0.5]]),
            "actions": torch.tensor([1, 0]),
        },
    ]


@pytest.fixture
def gradient(nhd: FisherNHD):
    torch.manual_seed(1)
    return torch.randn(nhd.policy_num_params)


@pytest.fixture
def score_matrix(nhd: FisherNHD, trajectories):
    return nhd._weighted_score_matrix(trajectories, verbose=False)


# FISHER MATRIX


@pytest.mark.parametrize("n_trajs", [1, 2])
def test_fisher_condition_numbers(nhd, trajectories, n_trajs):
    trajs = trajectories[:n_trajs]
    D = nhd._weighted_score_matrix(trajs, verbose=False)
    largest = torch.linalg.eigvalsh(D.double().T @ D.double())[-1].item()
    state = torch.get_rng_state()
    with torch.no_grad():
        streaming = nhd.fisher_condition_numbers_streaming(trajs)
        materialized = nhd.fisher_condition_numbers_materialized(D)
    assert torch.equal(state, torch.get_rng_state())
    for stats in (streaming, materialized):
        assert stats["converged"]
        assert stats["fisher_lambda_max"] == pytest.approx(largest, rel=1e-5)
        # The two softmax logits share a shift symmetry even when N >= d.
        assert stats["fisher_lambda_min"] == 0
        assert stats["fisher_condition_number"] == float("inf")
        assert stats["regularized_fisher_condition_number"] == pytest.approx(1 + largest / nhd.fisher_reg, rel=1e-5)


def test_fisher_condition_numbers_full_rank(nhd):
    D = torch.diag(torch.tensor([1., 2., 2., 3.], dtype=torch.float64))
    assert not nhd.fisher_condition_numbers_materialized(D, max_iters=1)["converged"]
    stats = nhd.fisher_condition_numbers_materialized(D)
    assert stats["converged"]
    assert stats["fisher_condition_number"] == pytest.approx(9.)
    assert stats["regularized_fisher_condition_number"] == pytest.approx(9.01 / 1.01)


def test_fisher_condition_numbers_zero(nhd):
    D = torch.zeros(4, 4)
    assert nhd.fisher_condition_numbers_materialized(D)["regularized_fisher_condition_number"] == 1
    nhd.fisher_reg = 0
    assert nhd.fisher_condition_numbers_materialized(D)["regularized_fisher_condition_number"] == float("inf")


@pytest.mark.parametrize("implementation", ["streaming", "materialized"])
@pytest.mark.parametrize("mode", ["identity", "explicit", "sketch"])
def test_step_condition_numbers_are_optional_and_current(nhd, trajectories, implementation, mode):
    nhd.mode = mode
    nhd.implementation = implementation
    nhd.sketch_size = 2
    nhd.sketch_decomposition = "qr_svd"
    nhd.step(trajectories, trajectories, compute_condition_numbers=True)
    stats = nhd.condition_numbers
    if mode == "identity":
        assert not stats
    else:
        assert stats["fisher_condition_number"] == float("inf")
        assert stats["regularized_fisher_condition_number"] > 1
        assert nhd.condition_time > 0
        assert ("ztz_condition_number" in stats) == (mode == "sketch")
        assert ("regularized_ztz_condition_number" in stats) == (mode == "sketch")
    assert nhd.hypergradient_time >= nhd.fisher_solve_time >= 0
    nhd.step(trajectories, trajectories)
    assert not nhd.condition_numbers
    assert nhd.condition_time == 0


@pytest.mark.parametrize("implementation", ["materialized", "streaming"])
@pytest.mark.parametrize("use_baseline", [False, True])
def test_identity_hypergradient(trajectories, monkeypatch, implementation, use_baseline):
    nhd = FisherNHD(
        reward=DummyReward(), policy=DummyPolicy(), gamma=0.9, alpha=0.5, beta=0.0,
        lr=1e-2, fisher_reg=1000, mode="identity", implementation=implementation,
        use_baseline=use_baseline,
    )

    def unexpected_fisher(*args, **kwargs):
        pytest.fail("Identity must skip Fisher construction and solves")

    for name in dir(FisherNHD):
        if name.startswith("fisher_solve_") or name in {
            "_weighted_score_matrix", "explicit_fisher", "_fisher_vector_product",
        }:
            monkeypatch.setattr(nhd, name, unexpected_fisher)

    g = nhd.d_outer_d_policy(trajectories)
    expected = -nhd.d_inner_d_cross_vec_product(trajectories, g, use_baseline=use_baseline)
    actual = nhd.hypergradient(trajectories, trajectories, implementation)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("implementation", ["materialized", "streaming"])
def test_explicit_baseline(nhd, trajectories, monkeypatch, implementation):
    nhd.use_baseline = True
    increments = {3: [1., 2., 3.], 2: [2., 1.]}
    monkeypatch.setattr(nhd, "_jvp_grad_log_pi_a_s",
                        lambda states, actions, v: torch.tensor(increments[len(states)]))
    # Prefixes [1, 3, 6] and [2, 3, 3] give corrected weights [-1, 0, 3] and [1, 0].
    actual = nhd.hypergradient(trajectories, trajectories, implementation)
    expected = (torch.tensor([-0.5, 1., 0.]) + 3 * nhd.gamma**2 * torch.ones(3)) / 2
    torch.testing.assert_close(actual, expected)

    nhd.use_baseline = False
    # Uncentered prefixes are [1, 3, 6] and [2, 3].
    raw = nhd.hypergradient(trajectories, trajectories, implementation)
    expected_raw = (
        torch.tensor([2., 2., 3.])
        + 3 * nhd.gamma * torch.tensor([1., 0.5, 2.])
        + 6 * nhd.gamma**2 * torch.ones(3)
    ) / 2
    torch.testing.assert_close(raw, expected_raw)


@pytest.mark.parametrize("implementation", ["streaming", "materialized"])
@pytest.mark.parametrize("baseline", [False, True])
def test_sketch_score_prefix_sums(trajectories, implementation, baseline):
    torch.manual_seed(13)
    nhd = FisherNHD(
        DummyReward(), DummyPolicy(), gamma=0.9, alpha=0.5, beta=0.0,
        lr=1e-2, fisher_reg=0.1, mode="sketch", sketch_size=2,
        sketch_decomposition="qr_svd", use_baseline=baseline,
    )
    g = nhd.d_outer_d_policy(trajectories, verbose=False)
    v = nhd.fisher_solve_sketch_streaming(trajectories, g, 2, verbose=False)
    # Independent finite sum, including a shorter episode in the baseline.
    scores = [nhd._grad_log_pi_a_s(t["states"], t["actions"]) @ v for t in trajectories]

    def prefix_sum(i, t):
        return scores[i][:t + 1].sum()

    expected = torch.zeros(nhd.reward_num_params)
    for i, trajectory in enumerate(trajectories):
        for t, state in enumerate(trajectory["states"]):
            weight = prefix_sum(i, t)
            if baseline:
                weight -= prefix_sum(1 - i, t)
            # DummyReward is affine in state, with a scalar bias.
            expected += nhd.gamma ** t * weight * torch.cat([state, torch.ones(1)])

    actual = nhd.hypergradient(trajectories, trajectories, implementation)
    torch.testing.assert_close(actual, expected / len(trajectories), atol=1e-5, rtol=1e-5)


def test_explicit_fisher_is_symmetric(nhd: FisherNHD, trajectories):
    fisher = nhd.explicit_fisher(trajectories, verbose=False)

    assert fisher.shape == (nhd.policy_num_params, nhd.policy_num_params)
    assert torch.allclose(fisher, fisher.T, rtol=1e-6, atol=1e-7)


def test_explicit_fisher_is_positive_semidefinite(nhd: FisherNHD, trajectories):
    fisher = nhd.explicit_fisher(trajectories, verbose=False)
    eigenvalues = torch.linalg.eigvalsh(fisher)

    assert eigenvalues.min().item() >= -1e-6


def test_weighted_score_matrix_matches_explicit_fisher(nhd: FisherNHD, trajectories, score_matrix):
    expected = nhd.explicit_fisher(trajectories, verbose=False)
    result = score_matrix.T @ score_matrix

    assert score_matrix.shape == (5, nhd.policy_num_params)
    assert torch.allclose(result, expected, rtol=1e-5, atol=1e-6)


def test_fisher_vector_product_matches_explicit_fisher(nhd: FisherNHD, trajectories, gradient):
    fisher = nhd.explicit_fisher(trajectories, verbose=False)
    expected = fisher @ gradient + nhd.fisher_reg * gradient

    result = nhd._fisher_vector_product(trajectories, gradient, verbose=False)

    assert torch.allclose(result, expected, rtol=1e-5, atol=1e-6)


# EXPLICIT FISHER


def test_explicit_fisher_streaming_has_small_residual(nhd: FisherNHD, trajectories, gradient):
    fisher = nhd.explicit_fisher(trajectories, verbose=False)
    fisher.diagonal().add_(nhd.fisher_reg)

    result = nhd.fisher_solve_explicit_fisher_streaming(trajectories, gradient, verbose=False)

    residual = fisher @ result - gradient
    relative_residual = torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(gradient)

    assert relative_residual.item() < 1e-5


def test_explicit_fisher_materialized_has_small_residual(nhd: FisherNHD, gradient, score_matrix):
    fisher = score_matrix.T @ score_matrix
    fisher.diagonal().add_(nhd.fisher_reg)

    result = nhd.fisher_solve_explicit_fisher_materialized(score_matrix, gradient)

    residual = fisher @ result - gradient
    relative_residual = torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(gradient)

    assert relative_residual.item() < 1e-5


def test_explicit_fisher_materialized_matches_streaming(nhd: FisherNHD, trajectories, gradient, score_matrix):
    expected = nhd.fisher_solve_explicit_fisher_streaming(trajectories, gradient, verbose=False)
    result = nhd.fisher_solve_explicit_fisher_materialized(score_matrix, gradient)

    assert torch.allclose(result, expected, rtol=1e-5, atol=1e-6)


# CONJUGATE GRADIENTS


def test_cg_streaming_matches_explicit_solve(nhd: FisherNHD, trajectories, gradient):
    fisher = nhd.explicit_fisher(trajectories, verbose=False)
    fisher.diagonal().add_(nhd.fisher_reg)

    expected = torch.linalg.solve(fisher, gradient)
    result = nhd.fisher_solve_cg_streaming(trajectories, gradient, max_iters=100, tol=1e-8, verbose=False)

    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-5)


def test_cg_streaming_has_small_residual(nhd: FisherNHD, trajectories, gradient):
    result = nhd.fisher_solve_cg_streaming(trajectories, gradient, max_iters=100, tol=1e-8, verbose=False)

    residual = nhd._fisher_vector_product(trajectories, result, verbose=False) - gradient
    relative_residual = torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(gradient)

    assert relative_residual.item() < 1e-5


def test_cg_materialized_matches_explicit_solve(nhd: FisherNHD, gradient, score_matrix):
    expected = nhd.fisher_solve_explicit_fisher_materialized(score_matrix, gradient)
    result = nhd.fisher_solve_cg_materialized(score_matrix, gradient, max_iters=100, tol=1e-8, verbose=False)

    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-5)


def test_cg_materialized_has_small_residual(nhd: FisherNHD, gradient, score_matrix):
    result = nhd.fisher_solve_cg_materialized(score_matrix, gradient, max_iters=100, tol=1e-8, verbose=False)

    residual = score_matrix.T @ (score_matrix @ result) + nhd.fisher_reg * result - gradient
    relative_residual = torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(gradient)

    assert relative_residual.item() < 1e-5


def test_cg_materialized_matches_streaming(nhd: FisherNHD, trajectories, gradient, score_matrix):
    expected = nhd.fisher_solve_cg_streaming(trajectories, gradient, max_iters=100, tol=1e-8, verbose=False)
    result = nhd.fisher_solve_cg_materialized(score_matrix, gradient, max_iters=100, tol=1e-8, verbose=False)

    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-5)


# SKETCH


@pytest.mark.parametrize("decomposition", ["svd", "qr_svd"])
@pytest.mark.parametrize("sketch_size", [1, 2])
@pytest.mark.parametrize("batch_size", [1, 3, 8])
def test_sketch_decomposition_wiring_and_equivalence(
    trajectories, sketch_size, batch_size, decomposition, monkeypatch,
):
    from src.algorithms import fisher_nhd

    torch.manual_seed(761)
    optimizer = FisherNHD(
        reward=DummyReward(),
        policy=DummyPolicy(),
        gamma=0.9,
        alpha=0.5,
        beta=0.0,
        lr=1e-2,
        fisher_reg=0.7,
        mode="sketch",
        sketch_size=sketch_size,
        fisher_batch_size=batch_size,
        sketch_decomposition=decomposition,
    )
    assert optimizer.sketch_decomposition == decomposition
    matrix = optimizer._weighted_score_matrix(trajectories, verbose=False)
    gradient = torch.randn(optimizer.policy_num_params)

    # Numerically equivalent outputs alone cannot prove the selected decomposition
    # reached CBSCFD; record its construction in both Fisher implementations.
    selected = []
    original = fisher_nhd.CBSCFD

    def record_decomposition(*args, **kwargs):
        selected.append(kwargs.get("decomposition", "svd"))
        return original(*args, **kwargs)

    monkeypatch.setattr(fisher_nhd, "CBSCFD", record_decomposition)
    streaming = optimizer.fisher_solve_sketch_streaming(
        trajectories, gradient, sketch_size, verbose=False,
    )
    materialized = optimizer.fisher_solve_sketch_materialized(matrix, gradient, sketch_size)
    assert selected == [decomposition, decomposition]
    assert optimizer.sketch_rows_processed == matrix.shape[0]
    assert optimizer.sketch_svd_count == matrix.shape[0] // sketch_size

    baseline = original(optimizer.policy_num_params, sketch_size, optimizer.fisher_reg)
    baseline.extend(matrix)
    expected = baseline.solve(gradient)
    torch.testing.assert_close(streaming, expected, rtol=3e-5, atol=3e-6)
    torch.testing.assert_close(materialized, expected, rtol=3e-5, atol=3e-6)


@pytest.mark.parametrize("sketch_size", [1, 2])
def test_sketch_materialized_matches_streaming(nhd: FisherNHD, trajectories, gradient, score_matrix, sketch_size):
    expected = nhd.fisher_solve_sketch_streaming(trajectories, gradient, sketch_size=sketch_size, verbose=False)
    result = nhd.fisher_solve_sketch_materialized(score_matrix, gradient, sketch_size=sketch_size)

    assert torch.allclose(result, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("sketch_size", [1, 2])
def test_sketch_streaming_returns_finite_solution(nhd: FisherNHD, trajectories, gradient, sketch_size):
    result = nhd.fisher_solve_sketch_streaming(trajectories, gradient, sketch_size=sketch_size, verbose=False)

    assert result.shape == gradient.shape
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("sketch_size", [1, 2])
def test_sketch_materialized_returns_finite_solution(nhd: FisherNHD, gradient, score_matrix, sketch_size):
    result = nhd.fisher_solve_sketch_materialized(score_matrix, gradient, sketch_size=sketch_size)

    assert result.shape == gradient.shape
    assert torch.isfinite(result).all()


@pytest.mark.parametrize("implementation", ["streaming", "materialized"])
@pytest.mark.parametrize("sketch_size", [1, 2])
def test_sketch_profiling(nhd: FisherNHD, trajectories, gradient, score_matrix, implementation, sketch_size):
    if implementation == "streaming":
        nhd.fisher_solve_sketch_streaming(trajectories, gradient, sketch_size=sketch_size, verbose=False)
    else:
        nhd.fisher_solve_sketch_materialized(score_matrix, gradient, sketch_size=sketch_size)

    assert nhd.sketch_rows_processed == score_matrix.shape[0]
    assert nhd.sketch_svd_count >= 0
    assert nhd.sketch_extend_time >= 0
    assert nhd.sketch_svd_time >= 0
    assert nhd.sketch_solve_time >= 0
    assert nhd.sketch_total_time >= 0


# SCORE GRADIENTS


def test_grad_log_pi_shape_and_finiteness(nhd: FisherNHD, trajectories):
    states = trajectories[0]["states"]
    actions = trajectories[0]["actions"]

    grads = nhd._grad_log_pi_a_s(states, actions)

    assert grads.shape == (states.shape[0], nhd.policy_num_params)
    assert torch.isfinite(grads).all()


def individual_scores(policy, states, actions):
    params = list(policy.parameters())
    rows = []
    for i in range(len(states)):
        value = policy.log_prob(states[i:i + 1], actions[i:i + 1]).sum()
        rows.append(torch.cat([g.flatten() for g in torch.autograd.grad(value, params)]))
    return torch.stack(rows)


@pytest.mark.parametrize("batch_size", [1, 7])
@pytest.mark.parametrize("policy_cls", [HopperPolicy, LQRPolicy, CartPolePolicy])
@pytest.mark.parametrize("use_vmap", [True, False])
def test_scores_match_individual_gradients(policy_cls, batch_size, use_vmap):
    torch.manual_seed(42)
    if policy_cls is CartPolePolicy:
        policy = policy_cls(4, 2, hidden_dim=8)
        states = torch.randn(batch_size, 4)
        actions = torch.arange(batch_size) % 2
    else:
        policy = policy_cls(11, 3, -1.0, 1.0, hidden_dim=8)
        states = torch.randn(batch_size, 11)
        actions = torch.randn(batch_size, 3).tanh()
        actions[0] = torch.tensor([-1.0, 0.0, 1.0])

    policy.eval()
    solver = FisherNHD(reward=DummyReward(), policy=policy, gamma=0.99, alpha=0.2, beta=0.0, lr=1e-4, fisher_reg=1e-3)
    scores = solver._grad_log_pi_a_s(states, actions, use_vmap=use_vmap)
    assert scores.shape == (batch_size, solver.policy_num_params)
    assert scores.device == states.device and scores.dtype == states.dtype
    assert not scores.requires_grad and torch.isfinite(scores).all()
    assert all(p.grad is None for p in policy.parameters())
    torch.testing.assert_close(scores, individual_scores(policy, states, actions), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("implementation", ["streaming", "materialized"])
def test_vmap_sketch_hypergradient(nhd, trajectories, monkeypatch, implementation):
    nhd.mode = "sketch"
    nhd.sketch_size = 2
    nhd.sketch_decomposition = "qr_svd"
    nhd.use_baseline = True
    actual = nhd.hypergradient(trajectories[:1], trajectories, implementation)
    monkeypatch.setattr(nhd, "_grad_log_pi_a_s", lambda s, a: individual_scores(nhd.policy, s, a))
    expected = nhd.hypergradient(trajectories[:1], trajectories, implementation)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


# VALIDATION


def test_invalid_sketch_decomposition_raises():
    with pytest.raises(ValueError, match="Unknown CBSCFD decomposition"):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=0.0,
            lr=1e-2,
            fisher_reg=0.7,
            mode="sketch",
            sketch_size=1,
            sketch_decomposition="invalid",
        )


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="Unknown Fisher solve mode"):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=0.0,
            lr=1e-2,
            fisher_reg=1e-2,
            mode="invalid",
        )


def test_invalid_implementation_raises():
    with pytest.raises(ValueError, match="Unknown Fisher implementation"):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=0.0,
            lr=1e-2,
            fisher_reg=1e-2,
            implementation="invalid",
        )


@pytest.mark.parametrize("sketch_size", [None, 0, -1])
def test_sketch_mode_requires_positive_sketch_size(sketch_size):
    with pytest.raises(ValueError, match="sketch_size must be a positive integer"):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=0.0,
            lr=1e-2,
            fisher_reg=1e-2,
            mode="sketch",
            sketch_size=sketch_size,
        )


@pytest.mark.parametrize("cg_max_iters,cg_tol", [(None, 1e-6), (0, 1e-6), (100, None), (100, 0)])
def test_cg_mode_requires_valid_parameters(cg_max_iters, cg_tol):
    with pytest.raises(ValueError):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=0.0,
            lr=1e-2,
            fisher_reg=1e-2,
            mode="cg",
            cg_max_iters=cg_max_iters,
            cg_tol=cg_tol,
        )


@pytest.mark.parametrize("fisher_batch_size", [0, -1])
def test_invalid_fisher_batch_size_raises(fisher_batch_size):
    with pytest.raises(ValueError, match="fisher_batch_size must be positive"):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=0.0,
            lr=1e-2,
            fisher_reg=1e-2,
            fisher_batch_size=fisher_batch_size,
        )


def test_negative_fisher_regularization_raises():
    with pytest.raises(ValueError, match="fisher_reg must be non-negative"):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=0.0,
            lr=1e-2,
            fisher_reg=-1e-2,
        )


@pytest.mark.parametrize("beta", [0.2, 1.0])
def test_beta_scales_fisher_consistently(nhd: FisherNHD, trajectories, gradient, beta):
    D_zero = nhd._weighted_score_matrix(trajectories, verbose=False)
    F_zero = nhd.explicit_fisher(trajectories, verbose=False)

    nhd.beta = beta
    scale = (nhd.alpha + beta) / nhd.alpha

    D = nhd._weighted_score_matrix(trajectories, verbose=False)
    F = nhd.explicit_fisher(trajectories, verbose=False)
    Fv = nhd._fisher_vector_product(trajectories, gradient, verbose=False)

    torch.testing.assert_close(D, scale**0.5 * D_zero)
    torch.testing.assert_close(F, scale * F_zero)
    torch.testing.assert_close(D.T @ D, F)
    torch.testing.assert_close(Fv, F @ gradient + nhd.fisher_reg * gradient)


def test_negative_beta_raises():
    with pytest.raises(ValueError, match="beta must be non-negative"):
        FisherNHD(
            reward=DummyReward(),
            policy=DummyPolicy(),
            gamma=0.9,
            alpha=0.5,
            beta=-0.1,
            lr=1e-2,
            fisher_reg=1e-2,
        )


@pytest.mark.parametrize("mode", ["explicit", "cg"])
def test_non_sketch_mode_accepts_none_decomposition(mode):
    optimizer = FisherNHD(
        reward=DummyReward(),
        policy=DummyPolicy(),
        gamma=0.9,
        alpha=0.5,
        beta=0.0,
        lr=1e-2,
        fisher_reg=1e-2,
        mode=mode,
        cg_max_iters=100 if mode == "cg" else None,
        cg_tol=1e-6 if mode == "cg" else None,
        sketch_decomposition=None,
    )
    assert optimizer.sketch_decomposition is None
