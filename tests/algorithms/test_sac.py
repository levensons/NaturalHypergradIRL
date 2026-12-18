import torch
from torch import nn

from src.algorithms.sac import SAC, ReplayBuffer


def test_relabel_after_wraparound_preserves_transitions():
    buffer = ReplayBuffer(state_dim=1, action_dim=1, capacity=3)
    buffer.extend_from_trajectories([{
        "states": torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
        "actions": torch.tensor([[0.0], [0.5], [-0.5], [1.0]]),
        "next_states": torch.tensor([[2.0], [3.0], [4.0], [5.0]]),
        "rewards": torch.full((4,), -99.0),
        "terminateds": torch.tensor([False, False, False, True]),
    }])

    # The last transition overwrites slot zero. Batch size two leaves a partial batch.
    buffer.recalc_rewards(lambda s, a: s[:, 0] + a[:, 0], batch_size=2)
    torch.testing.assert_close(buffer.reward_buf[:, 0], torch.tensor([5.0, 2.5, 2.5]))
    buffer.recalc_rewards(lambda s, a: s[:, 0] - a[:, 0], batch_size=2)
    torch.testing.assert_close(buffer.reward_buf[:, 0], torch.tensor([3.0, 1.5, 3.5]))
    torch.testing.assert_close(buffer.next_state_buf[:, 0], torch.tensor([5.0, 3.0, 4.0]))
    torch.testing.assert_close(buffer.terminated_buf[:, 0], torch.tensor([1.0, 0.0, 0.0]))
    assert len(buffer) == 3
    assert buffer.ptr == 1


def test_reset_critics_syncs_both_targets_without_changing_actor():
    agent = SAC(policy=nn.Linear(2, 1), state_dim=2, action_dim=1, hidden_dim=4, replay_buffer_capacity=4)
    actor_before = [p.detach().clone() for p in agent.policy.parameters()]
    with torch.no_grad():
        for network in (agent.q1, agent.q2, agent.q1_target, agent.q2_target):
            for param in network.parameters():
                param.fill_(42.0)

    agent.reset_critics()

    for critic, target in ((agent.q1, agent.q1_target), (agent.q2, agent.q2_target)):
        for param, target_param in zip(critic.parameters(), target.parameters(), strict=True):
            assert not torch.all(param == 42.0)
            torch.testing.assert_close(param, target_param)
            assert param.data_ptr() != target_param.data_ptr()

    for before, after in zip(actor_before, agent.policy.parameters(), strict=True):
        torch.testing.assert_close(before, after)
