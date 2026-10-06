"""Optional potential-based shaping: give feedback without rewarding endless loops."""

from snake_rl.engine import SnakeGame


def potential(game: SnakeGame) -> float:
    if game.done or game.food is None:
        return 0.0
    x, y = game.snake[0]
    fx, fy = game.food
    return -(abs(x - fx) + abs(y - fy)) / (2 * (game.size - 1))


def shaped_reward(base: float, before: float, after: float, gamma: float) -> float:
    # Use the SAME discount as DQN. Terminal potential must be zero. Over a
    # complete discounted episode these terms telescope to a start-state constant.
    return base + gamma * after - before
