"""Reference rankers that consume training feedback only."""

from collections import Counter
import random
from types import SimpleNamespace
from dataclasses import replace

from .books import ContentRanker


class PopularityRanker:
    def __init__(self, train, history_size=5):
        self.config = SimpleNamespace(history_size=history_size)
        self.counts = Counter(row.item_id for rows in train.values() for row in rows if row.rating > 3)

    def act(self, user_id, history, candidates, *, top_k=1):
        return None, sorted(set(candidates), key=lambda item: (-self.counts[item], item))[:top_k]


class RandomRanker:
    def __init__(self, seed=42, history_size=5):
        self.seed = seed
        self.config = SimpleNamespace(history_size=history_size)

    def act(self, user_id, history, candidates, *, top_k=1):
        rng = random.Random(f"{self.seed}:{user_id}")
        ids = sorted(set(candidates))
        return None, rng.sample(ids, min(top_k, len(ids)))


class BookContentRanker:
    def __init__(self, books, history_size=5):
        self.config = SimpleNamespace(history_size=history_size)
        # Aggregate catalog ratings may include future feedback; never use them
        # as ranking signals in offline hold-out evaluation.
        clean = {item: replace(book, average_rating=0, ratings_count=0) for item, book in books.items()}
        self.content = ContentRanker(clean)

    def act(self, user_id, history, candidates, *, top_k=1):
        return None, self.content.recommend([item for item in history if item], candidates, top_k)
