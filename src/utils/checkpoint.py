from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn


def save_checkpoint(path: str | Path, policy: nn.Module, reward: nn.Module, arch: dict, **extra) -> None:
    checkpoint = {
        "format_version": 1,
        "arch": arch,
        "policy_state_dict": policy.state_dict(),
        "reward_state_dict": reward.state_dict(),
        **extra,
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        temp_path = Path(temp_dir) / path.name
        torch.save(checkpoint, temp_path)
        temp_path.replace(path)


def load_checkpoint(path: str | Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if "arch" not in checkpoint:
        checkpoint["arch"] = {
            "state_dim": int(checkpoint.get("state_dim", 0)),
            "action_dim": int(checkpoint.get("action_dim", 0)),
            "policy_hidden": 64,
            "policy_n_hidden_layers": 2,
            "reward_hidden": 64,
            "reward_gamma": 0.99,
        }

    return checkpoint


class IRLCheckpoints:
    LAST = "last.pt"
    BEST_OUTER_LOSS = "best_outer_loss.pt"
    BEST_POLICY_NLL = "best_policy_nll.pt"

    def __init__(self, checkpoint_path: str | Path):
        path = Path(checkpoint_path)
        filenames = {self.LAST, self.BEST_OUTER_LOSS, self.BEST_POLICY_NLL}

        directory = path.parent
        if path.name != "irl.pt" and path.name not in filenames:
            directory = directory / path.stem

        self.last_path = directory / self.LAST
        self.outer_loss_path = directory / self.BEST_OUTER_LOSS
        self.policy_nll_path = directory / self.BEST_POLICY_NLL

        self.legacy_path = path if path.name not in filenames else None
        self.best_outer_loss = float("inf")
        self.best_policy_nll = float("inf")

    def update(
        self,
        *,
        policy: nn.Module,
        reward: nn.Module,
        arch: dict,
        outer_step: int,
        outer_loss: float,
        policy_nll: float,
    ) -> None:
        best_outer_loss = min(self.best_outer_loss, outer_loss)
        best_policy_nll = min(self.best_policy_nll, policy_nll)

        def save(path: Path) -> None:
            save_checkpoint(
                path, policy, reward, arch,
                outer_step=outer_step,
                outer_loss=outer_loss,
                policy_nll=policy_nll,
                best_l_outer=best_outer_loss,
                best_policy_nll=best_policy_nll,
            )

        save(self.last_path)

        if outer_loss < self.best_outer_loss:
            save(self.outer_loss_path)
            if self.legacy_path is not None:
                save(self.legacy_path)
            self.best_outer_loss = outer_loss

        if policy_nll < self.best_policy_nll:
            save(self.policy_nll_path)
            self.best_policy_nll = policy_nll
