"""One configuration shared by model construction, training and logging."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class Config:
    algorithm: str = "ddpg"
    user_num: int = 6040
    item_num: int = 3952  # Maximum raw ID, not the number of distinct movies.
    embedding_dim: int = 64
    hidden_dim: int = 64
    history_size: int = 5
    actor_lr: float = 1e-5
    critic_lr: float = 1e-5
    state_repr_lr: float = 1e-5
    gamma: float = 0.8
    tau: float = 0.001
    exploration_std: float = 0.01
    min_q: float = -10.0
    max_q: float = 10.0
    buffer_capacity: int = 1_000_000
    batch_size: int = 64
    warmup_steps: int = 1000
    episodes: int = 10000
    max_steps: int = 3000
    save_every: int = 500
    policy_delay: int = 2
    target_noise_std: float = 0.2
    noise_clip: float = 0.5
    seed: int = 42

    def __post_init__(self):
        if self.algorithm not in {"ddpg", "td3"}:
            raise ValueError("algorithm must be ddpg or td3")
        for name in ("user_num", "item_num", "embedding_dim", "hidden_dim",
                     "history_size", "buffer_capacity", "batch_size", "episodes",
                     "max_steps", "save_every", "policy_delay"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("warmup_steps", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.buffer_capacity < max(self.batch_size, self.warmup_steps):
            raise ValueError("buffer_capacity must cover batch_size and warmup_steps")
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("gamma must be in [0, 1] and tau in (0, 1]")
        if not self.min_q < self.max_q:
            raise ValueError("min_q must be less than max_q")
        for name in ("actor_lr", "critic_lr", "state_repr_lr"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        for name in ("exploration_std", "target_noise_std", "noise_clip"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be nonnegative")

    @classmethod
    def load(cls, path: str | Path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def to_dict(self):
        return asdict(self)
