import math
from types import SimpleNamespace

import pytest

from recommender.data import Dataset, Rating
from recommender.evaluation import evaluate, ranking_metrics


def test_ndcg_normalizes_against_all_ground_truth_positives():
    metrics = ranking_metrics([1, 8, 9, 10, 11], {1, 2, 3, 4, 5}, 5)
    expected = 1 / sum(1 / math.log2(i + 2) for i in range(5))
    assert metrics["ndcg"] == pytest.approx(expected)
    assert metrics["recall"] == 0.2
    assert ranking_metrics([1, 2], {1, 2}, 5) == {"ndcg": 1.0, "recall": 1.0}
    assert ranking_metrics([1], set(), 5) == {"ndcg": 0.0, "recall": 0.0}


def test_evaluation_ranks_unobserved_catalog_once_without_test_feedback():
    calls = []

    class RecordingAgent:
        config = SimpleNamespace(history_size=5)

        def act(self, user, history, candidates, top_k):
            calls.append((user, history, set(candidates), top_k))
            return None, [3, 4, 5]

    data = Dataset(
        train={1: [Rating(1, 5, 1), Rating(2, 4, 2)], 2: [Rating(1, 5, 1)]},
        test={1: [Rating(3, 5, 3)], 2: [Rating(4, 2, 3)]},
        catalog=(1, 2, 3, 4, 5), user_num=2, item_num=5,
    )
    result = evaluate(RecordingAgent(), data, (1, 5))
    assert calls == [(1, (0, 0, 0, 1, 2), {3, 4, 5}, 5)]
    assert result["evaluated_users"] == 1
    assert result["skipped_users_without_positives"] == 1
    assert result["metrics"]["ndcg@1"] == 1


@pytest.mark.parametrize("returned", [[1, 3], [3, 3], [3]])
def test_evaluation_rejects_rankers_with_seen_duplicate_or_missing_items(returned):
    ranker = SimpleNamespace(config=SimpleNamespace(history_size=5),
                             act=lambda *args, **kwargs: (None, returned))
    data = Dataset({1: [Rating(1, 5, 1)]}, {1: [Rating(3, 5, 2)]}, (1, 3, 4), 1, 4)
    with pytest.raises(ValueError, match="distinct candidates"):
        evaluate(ranker, data, (2,))


def test_baselines_use_training_feedback_and_random_is_order_independent():
    from recommender.baselines import PopularityRanker, RandomRanker

    train = {1: [Rating(3, 5, 1), Rating(4, 2, 2)], 2: [Rating(3, 4, 1), Rating(5, 5, 2)]}
    popular = PopularityRanker(train)
    assert popular.act(1, (), [3, 4, 5], top_k=3)[1] == [3, 5, 4]
    random = RandomRanker(42)
    first = random.act(1, (), list(range(20)), top_k=5)[1]
    random.act(2, (), list(range(20)), top_k=5)
    assert random.act(1, (), reversed(range(20)), top_k=5)[1] == first
