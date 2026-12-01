from pathlib import Path

import numpy as np
import pytest

from recommender.data import Rating, load_ratings, positive_history
from recommender.env import RecommendationEnv
from recommender.replay import ReplayBuffer


EXAMPLE = Path(__file__).resolve().parents[1] / "data/examples/ratings.csv"


def test_chronological_split_and_actual_catalog():
    data = load_ratings(EXAMPLE)
    assert data.rating_count == 30
    assert len(data.train[1]) == 8 and len(data.test[1]) == 2
    assert max(r.timestamp for r in data.train[1]) < min(r.timestamp for r in data.test[1])
    assert data.item_num == 30 and 4 not in data.catalog
    assert positive_history(data.train[1], 5) == (7, 8, 9, 10, 11)
    assert positive_history([Rating(7, 5, 1)], 5) == (0, 0, 0, 0, 7)


def test_dat_support_sparse_users_and_duplicates(tmp_path):
    path = tmp_path / "ratings.dat"
    path.write_text("9::2::4::20\n9::1::5::10\n", encoding="utf-8")
    data = load_ratings(path)
    assert list(data.train) == [9]
    assert data.train[9][0].item_id == 1
    with path.open("a") as stream:
        stream.write("9::1::3::30\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_ratings(path)


def test_simulator_rewards_no_test_leakage_and_terminal_state():
    data = load_ratings(EXAMPLE)
    env = RecommendationEnv(data.train, data.catalog, max_steps=3)
    state = env.reset(1)
    assert state == (1, (0, 0, 0, 0, 0))
    next_state, reward, done = env.step(1)
    assert reward == 1 and next_state[1][-1] == 1 and not done
    with pytest.raises(ValueError, match="already"):
        env.step(1)
    _, reward, _ = env.step(2)
    assert reward == -0.5
    _, reward, done = env.step(12)  # User 1's positive test item must be unobserved.
    assert reward == 0 and done
    assert state[1] == (0, 0, 0, 0, 0)
    with pytest.raises(RuntimeError):
        env.step(3)


def test_replay_owns_inputs_and_ring_evicts_old_transitions():
    replay = ReplayBuffer(2)
    history = [0, 1]
    action = np.array([1.0, 2.0])
    replay.add((1, history), action, 1, (1, history), False)
    history[0] = 99
    action[0] = 99
    batch = replay.sample(1)
    assert batch["states"][0][1] == (0, 1)
    assert batch["actions"][0][0] == 1
    for reward in [2, 3]:
        replay.add((1, [0, 1]), [0, 0], reward, (1, [0, 1]), False)
    assert set(replay.sample(2)["rewards"]) == {2, 3}
