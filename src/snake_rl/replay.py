"""A bounded circular memory of (state, action, reward, next_state, done)."""

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int, shape: tuple[int, ...], seed: int):
        self.capacity = capacity
        self.size = self.cursor = 0
        self.rng = np.random.default_rng(seed)
        # Float16 storage halves RAM; computation always uses float32. A default
        # 20 × 20 buffer uses about 136 MB for its two state arrays.
        self.states = np.empty((capacity, *shape), dtype=np.float16)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.done = np.empty(capacity, dtype=np.bool_)

    def add(self, state, action, reward, next_state, done):
        i = self.cursor
        self.states[i], self.next_states[i] = state, next_state
        self.actions[i], self.rewards[i], self.done[i] = action, reward, done
        self.cursor = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        indices = self.rng.choice(self.size, batch_size, replace=False)
        return (
            torch.from_numpy(self.states[indices].astype(np.float32)),
            torch.from_numpy(self.actions[indices]),
            torch.from_numpy(self.rewards[indices]),
            torch.from_numpy(self.next_states[indices].astype(np.float32)),
            torch.from_numpy(self.done[indices]),
        )
