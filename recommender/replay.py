import random

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, seed=42):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.buffer = []
        self.capacity = capacity
        self.position = 0
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, done):
        # Own every mutable input; later environment or caller updates cannot change a transition.
        transition = ((int(state[0]), tuple(state[1])),
                      np.asarray(action, dtype=np.float32).copy(), float(reward),
                      (int(next_state[0]), tuple(next_state[1])), bool(done))
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        if not 1 <= batch_size <= len(self):
            raise ValueError("batch_size must be between 1 and the number of stored transitions")
        columns = zip(*self.rng.sample(self.buffer, batch_size))
        return dict(zip(("states", "actions", "rewards", "next_states", "dones"), columns))

    def __len__(self):
        return len(self.buffer)
