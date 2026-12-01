"""A historical-rating simulator, not a live user-feedback environment."""

import random


class RecommendationEnv:
    def __init__(self, train, catalog, history_size=5, max_steps=3000, seed=42):
        if not train or any(not ratings for ratings in train.values()):
            raise ValueError("training users must have at least one interaction")
        self.train = train
        self.catalog = frozenset(catalog)
        if not self.catalog or any(row.item_id not in self.catalog for rows in train.values() for row in rows):
            raise ValueError("catalog must contain every training item")
        if history_size < 1 or max_steps < 1:
            raise ValueError("history_size and max_steps must be positive")
        self.history_size = history_size
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.user_id = None
        self.done = True

    def reset(self, user_id=None):
        if user_id is not None and user_id not in self.train:
            raise ValueError("unknown training user")
        self.user_id = self.rng.choice(sorted(self.train)) if user_id is None else user_id
        self.ratings = {row.item_id: row.rating for row in self.train[self.user_id]}
        self.history = (0,) * self.history_size
        self.available = set(self.catalog)
        self.steps = 0
        # Retains the old per-user interaction-count horizon; it is not a hit count.
        self.horizon = min(self.max_steps, len(self.ratings), len(self.catalog))
        self.done = False
        return self.user_id, self.history

    def step(self, item_id):
        if self.done:
            raise RuntimeError("call reset before stepping a new episode")
        if item_id not in self.available:
            raise ValueError("item is unknown or has already been recommended")
        self.available.remove(item_id)
        rating = self.ratings.get(item_id)
        reward = (rating - 3) / 2 if rating is not None else 0.0
        if reward > 0:
            self.history = self.history[1:] + (item_id,)
        self.steps += 1
        self.done = self.steps >= self.horizon or not self.available
        return (self.user_id, self.history), reward, self.done
