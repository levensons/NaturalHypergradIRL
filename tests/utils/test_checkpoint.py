import pytest
import torch
import torch.nn as nn

from src.utils.checkpoint import IRLCheckpoints, load_checkpoint, save_checkpoint


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)

    policy = nn.Linear(4, 2)
    reward = nn.Linear(4, 1)

    arch = {
        "state_dim": 4,
        "action_dim": 2,
        "policy_hidden": 64,
        "reward_hidden": 64,
    }

    path = tmp_path / "checkpoints" / "test.pt"

    save_checkpoint(
        path=str(path),
        policy=policy,
        reward=reward,
        arch=arch,
        outer_step=42,
        outer_loss=1.23,
    )

    checkpoint = load_checkpoint(str(path))

    assert path.exists()

    assert checkpoint["format_version"] == 1
    assert checkpoint["arch"] == arch
    assert checkpoint["outer_step"] == 42
    assert checkpoint["outer_loss"] == 1.23

    for name, parameter in policy.state_dict().items():
        assert torch.equal(checkpoint["policy_state_dict"][name], parameter)

    for name, parameter in reward.state_dict().items():
        assert torch.equal(checkpoint["reward_state_dict"][name], parameter)


def test_load_legacy_checkpoint_adds_default_arch(tmp_path):
    path = tmp_path / "legacy.pt"

    torch.save(
        {
            "state_dim": 4,
            "action_dim": 2,
        },
        path,
    )

    checkpoint = load_checkpoint(str(path))

    assert checkpoint["arch"] == {
        "state_dim": 4,
        "action_dim": 2,
        "policy_hidden": 64,
        "policy_n_hidden_layers": 2,
        "reward_hidden": 64,
        "reward_gamma": 0.99,
    }


def test_irl_checkpoints_track_independent_minima(tmp_path):
    checkpoints = IRLCheckpoints(tmp_path / "irl.pt")
    policy, reward = nn.Linear(1, 1), nn.Linear(1, 1)
    for step, (loss, nll) in enumerate([(4., 5.), (1., 4.), (3., 2.), (1., 2.)]):
        with torch.no_grad():
            policy.bias.fill_(step)
            reward.bias.fill_(-step)
        checkpoints.update(policy=policy, reward=reward, arch={}, outer_step=step,
                           outer_loss=loss, policy_nll=nll)

    for name, step in {"best_outer_loss": 1, "best_policy_nll": 2, "last": 3, "irl": 1}.items():
        saved = load_checkpoint(tmp_path / f"{name}.pt")
        assert saved["outer_step"] == step
        assert saved["policy_state_dict"]["bias"].item() == step
        assert saved["reward_state_dict"]["bias"].item() == -step


def test_interrupted_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "last.pt"
    model = nn.Linear(1, 1)
    save_checkpoint(path, model, model, {}, outer_step=1)

    def interrupt_save(checkpoint, destination):
        destination.write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", interrupt_save)
    with pytest.raises(KeyboardInterrupt):
        save_checkpoint(path, model, model, {}, outer_step=2)

    assert load_checkpoint(path)["outer_step"] == 1
    assert list(tmp_path.iterdir()) == [path]


def test_named_grid_runs_have_separate_checkpoints(tmp_path):
    model = nn.Linear(1, 1)
    for step, name in enumerate(["64", "128"]):
        checkpoints = IRLCheckpoints(tmp_path / f"{name}.pt")
        checkpoints.update(policy=model, reward=model, arch={}, outer_step=step, outer_loss=1., policy_nll=2.)

    for step, name in enumerate(["64", "128"]):
        assert load_checkpoint(tmp_path / f"{name}.pt")["outer_step"] == step
        for filename in ["last.pt", "best_outer_loss.pt", "best_policy_nll.pt"]:
            assert load_checkpoint(tmp_path / name / filename)["outer_step"] == step
