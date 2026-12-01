from dataclasses import replace

import numpy as np
import pytest
import torch

from recommender import Agent, Config
from recommender.replay import ReplayBuffer


@pytest.fixture(autouse=True)
def deterministic_small_cpu_run():
    torch.manual_seed(42)
    torch.set_num_threads(1)


def config(algorithm):
    return Config(algorithm=algorithm, user_num=3, item_num=30,
                  embedding_dim=8, hidden_dim=16, batch_size=4, warmup_steps=4)


@pytest.mark.parametrize("algorithm", ["ddpg", "td3"])
def test_update_changes_parameters_and_td3_delays_actor(algorithm):
    agent = Agent(config(algorithm), "cpu")
    replay = ReplayBuffer(10)
    for user in [1, 2, 3, 1]:
        state = (user, (0, 1, 2, 3, 7))
        action, _ = agent.act(*state, [8, 9, 10], explore=True)
        replay.add(state, action, 1, (user, (1, 2, 3, 7, 8)), False)
    actor_before = {k: v.clone() for k, v in agent.actor.state_dict().items()}
    critic_before = {k: v.clone() for k, v in agent.critic.state_dict().items()}
    representation_before = agent.state_repr.user_embedding.weight.detach().clone()
    first = agent.update(replay.sample(4))
    assert np.isfinite(first["critic_loss"])
    assert any(not torch.equal(v, critic_before[k]) for k, v in agent.critic.state_dict().items())
    assert not torch.equal(representation_before, agent.state_repr.user_embedding.weight)
    assert all(p.grad is None for p in agent.target_actor.parameters())
    if algorithm == "td3":
        assert not first["actor_updated"]
        assert all(torch.equal(v, actor_before[k]) for k, v in agent.actor.state_dict().items())
    second = agent.update(replay.sample(4))
    assert second["actor_updated"] and np.isfinite(second["actor_loss"])
    assert any(not torch.equal(v, actor_before[k]) for k, v in agent.actor.state_dict().items())
    assert torch.count_nonzero(agent.state_repr.item_embedding.weight[0]) == 0


@pytest.mark.parametrize("algorithm", ["ddpg", "td3"])
def test_checkpoint_roundtrip_and_inference_boundaries(tmp_path, algorithm):
    agent = Agent(config(algorithm), "cpu")
    args = (1, (0, 1, 2, 3, 7), [8, 9, 10])
    expected_action, expected_ids = agent.act(*args, top_k=20)
    assert len(expected_ids) == 3 and set(expected_ids) == {8, 9, 10}
    assert len(agent.act(*args, top_k=1)[1]) == 1
    agent.save(tmp_path / "model.pt")
    restored = Agent.load(tmp_path / "model.pt", "cpu")
    action, ids = restored.act(*args, top_k=20)
    np.testing.assert_array_equal(expected_action, action)
    assert ids == expected_ids
    for name in ("actor", "critic", "state_repr"):
        torch.save(getattr(agent, name).state_dict(), tmp_path / f"{name}.pth")
    converted = Agent(config(algorithm), "cpu")
    converted.import_legacy(*(tmp_path / f"{name}.pth" for name in ("actor", "critic", "state_repr")))
    assert converted.act(*args, top_k=20)[1] == expected_ids
    with pytest.raises(ValueError, match="nonempty"):
        restored.act(1, args[1], [])
    with pytest.raises(ValueError, match="user_id"):
        restored.act(4, args[1], [1])


def test_config_rejects_unreachable_training_threshold():
    with pytest.raises(ValueError, match="buffer_capacity"):
        replace(config("ddpg"), buffer_capacity=2)
