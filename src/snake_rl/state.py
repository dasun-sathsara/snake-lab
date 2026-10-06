"""Convert the game into seven spatial input channels. Inspect this before qnet.py."""

import numpy as np

from snake_rl.engine import VECTORS, SnakeGame

CHANNELS = ("Walls", "Head", "Body order", "Food", "Heading x", "Heading y", "Hunger")


def observation(game: SnakeGame) -> np.ndarray:
    n = game.size
    state = np.zeros((len(CHANNELS), n + 2, n + 2), dtype=np.float32)
    # A one-cell wall border makes the boundary explicit to a local convolution.
    state[0, 0, :] = state[0, -1, :] = 1
    state[0, :, 0] = state[0, :, -1] = 1
    x, y = game.snake[0]
    state[1, y + 1, x + 1] = 1
    # Occupancy alone loses tail dynamics. The index preserves the ordered body.
    for index, (x, y) in enumerate(game.snake):
        state[2, y + 1, x + 1] = (index + 1) / (n * n)
    if game.food is not None:
        x, y = game.food
        state[3, y + 1, x + 1] = 1
    dx, dy = VECTORS[game.direction]
    state[4, 1:-1, 1:-1] = dx
    state[5, 1:-1, 1:-1] = dy
    state[6, 1:-1, 1:-1] = min(1, game.steps_without_food / game.hunger_limit)
    return state
