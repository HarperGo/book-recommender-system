"""Read MovieLens ratings without redistributing them or loading pickle caches."""

from dataclasses import dataclass
from pathlib import Path
import csv


@dataclass(frozen=True)
class Rating:
    item_id: int
    rating: float
    timestamp: int


@dataclass
class Dataset:
    train: dict[int, list[Rating]]
    test: dict[int, list[Rating]]
    catalog: tuple[int, ...]
    user_num: int
    item_num: int

    @property
    def rating_count(self):
        return sum(len(rows) for split in (self.train, self.test) for rows in split.values())


def load_ratings(path, train_ratio=0.8):
    """Split each user's chronology; preserve raw IDs and reserve ID 0 for padding.

    Supports MovieLens UserID::MovieID::Rating::Timestamp and CSV with columns
    user_id,item_id,rating,timestamp. Each user must have at least two interactions.
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    path = Path(path)
    groups = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(stream)
            required = {"user_id", "item_id", "rating", "timestamp"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"CSV must have columns {sorted(required)}")
            rows = ([row[key] for key in ("user_id", "item_id", "rating", "timestamp")] for row in reader)
        else:
            rows = (line.strip().split("::") for line in stream if line.strip())
        for line_number, row in enumerate(rows, start=2 if path.suffix.lower() == ".csv" else 1):
            try:
                if len(row) != 4:
                    raise ValueError("expected four columns")
                user, item, rating, timestamp = int(row[0]), int(row[1]), float(row[2]), int(row[3])
                if user < 1 or item < 1 or timestamp < 0 or not 1 <= rating <= 5:
                    raise ValueError("IDs must be positive, timestamp nonnegative, rating in [1, 5]")
                if (user, item) in seen:
                    raise ValueError("duplicate user-item pair")
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path.name}: invalid rating at line {line_number}: {error}") from error
            seen.add((user, item))
            groups.setdefault(user, []).append(Rating(item, rating, timestamp))
    if not groups:
        raise ValueError("ratings file is empty")
    train, test = {}, {}
    for user in sorted(groups):
        ratings = sorted(groups[user], key=lambda row: row.timestamp)
        if len(ratings) < 2:
            raise ValueError(f"user {user} needs at least two interactions for a chronological split")
        cut = max(1, min(len(ratings) - 1, int(len(ratings) * train_ratio)))
        train[user], test[user] = ratings[:cut], ratings[cut:]
    catalog = tuple(sorted({row.item_id for rows in groups.values() for row in rows}))
    return Dataset(train, test, catalog, max(groups), max(catalog))


def positive_history(ratings, history_size):
    recent = [row.item_id for row in ratings if row.rating > 3][-history_size:]
    return (0,) * (history_size - len(recent)) + tuple(recent)
