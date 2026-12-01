"""Static full-catalog Top-K evaluation with no test feedback during ranking."""

import math

from .data import positive_history


def ranking_metrics(recommended, relevant, k):
    if type(k) is not int or k < 1:
        raise ValueError("k must be positive")
    ranked = list(recommended)[:k]
    if len(set(ranked)) != len(ranked):
        raise ValueError("recommendations must be unique")
    relevant = set(relevant)
    if not relevant:
        return {"ndcg": 0.0, "recall": 0.0}
    hits = [int(item in relevant) for item in ranked]
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    idcg = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {"ndcg": dcg / idcg, "recall": sum(hits) / len(relevant)}


def evaluate(agent, dataset, top_ks=(5, 10)):
    top_ks = tuple(sorted(set(top_ks)))
    if not top_ks or any(type(k) is not int or k < 1 for k in top_ks):
        raise ValueError("top_ks must contain positive integers")
    totals = {f"{metric}@{k}": 0.0 for k in top_ks for metric in ("ndcg", "recall")}
    evaluated = skipped = 0
    catalog = set(dataset.catalog)
    for user, test_rows in dataset.test.items():
        relevant = {row.item_id for row in test_rows if row.rating > 3}
        # This macro average excludes users with no positive held-out item.
        if not relevant:
            skipped += 1
            continue
        train_rows = dataset.train[user]
        history = positive_history(train_rows, agent.config.history_size)
        candidates = catalog - {row.item_id for row in train_rows}
        _, recommendations = agent.act(user, history, candidates, top_k=max(top_ks))
        recommendations = list(recommendations)
        if (len(recommendations) != min(max(top_ks), len(candidates))
                or len(set(recommendations)) != len(recommendations)
                or not set(recommendations).issubset(candidates)):
            raise ValueError("ranker must return K distinct candidates (or all when fewer exist)")
        for k in top_ks:
            for metric, value in ranking_metrics(recommendations, relevant, k).items():
                totals[f"{metric}@{k}"] += value
        evaluated += 1
    if not evaluated:
        raise ValueError("no users have a positive held-out item")
    return {
        "protocol": "static-full-catalog-v1",
        "positive_threshold": "rating > 3",
        "candidate_policy": "observed catalog minus user's training interactions",
        "history_policy": "last positive training interactions; no held-out feedback",
        "evaluated_users": evaluated,
        "skipped_users_without_positives": skipped,
        "metrics": {key: value / evaluated for key, value in totals.items()},
    }
