"""The entire game, without PyTorch, NumPy, a browser, or a clock.

Coordinates are (x, y), with (0, 0) at the top left. Each call to step moves
exactly one cell. Scheduling those calls is the caller's responsibility.
"""

import random
from dataclasses import dataclass
from enum import IntEnum

Cell = tuple[int, int]


class Direction(IntEnum):
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


VECTORS: tuple[Cell, ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))


class Action(IntEnum):
    STRAIGHT = 0
    LEFT = 1
    RIGHT = 2


@dataclass(frozen=True)
class StepResult:
    reward: float
    done: bool
    ate: bool = False
    reason: str | None = None


class SnakeGame:
    def __init__(self, size: int = 20, seed: int | None = None, *, starvation: bool = True):
        if not 4 <= size <= 40:
            raise ValueError("Board size must be between 4 and 40.")
        self.size = size
        self.rng = random.Random(seed)
        self.starvation = starvation
        self.reset()

    @property
    def hunger_limit(self) -> int:
        return 2 * self.size * self.size

    def reset(self) -> dict:
        x, y = self.size // 2, self.size // 2
        self.snake: list[Cell] = [(x, y), (x - 1, y), (x - 2, y)]
        self.direction = Direction.RIGHT
        self.score = self.steps = self.steps_without_food = 0
        self.done = False
        self.reason: str | None = None
        self.food = self._spawn_food()
        return self.snapshot()

    def _spawn_food(self) -> Cell | None:
        occupied = set(self.snake)
        free = [
            (x, y) for y in range(self.size) for x in range(self.size) if (x, y) not in occupied
        ]
        return self.rng.choice(free) if free else None

    def next_direction(self, action: int) -> Direction:
        turn = {Action.STRAIGHT: 0, Action.LEFT: -1, Action.RIGHT: 1}[Action(action)]
        return Direction((self.direction + turn) % 4)

    def would_collide(self, direction: Direction) -> bool:
        dx, dy = VECTORS[direction]
        x, y = self.snake[0]
        head = (x + dx, y + dy)
        # The tail vacates this tick, except when eating makes the snake grow.
        body = self.snake if head == self.food else self.snake[:-1]
        return not (0 <= head[0] < self.size and 0 <= head[1] < self.size) or head in body

    def step(self, action: int) -> StepResult:
        if self.done:
            raise RuntimeError("Reset a finished game before stepping it again.")
        direction = self.next_direction(action)
        self.direction = direction
        self.steps += 1
        self.steps_without_food += 1
        if self.would_collide(direction):
            self.done, self.reason = True, "collision"
            return StepResult(-10, True, reason=self.reason)
        dx, dy = VECTORS[direction]
        x, y = self.snake[0]
        head = (x + dx, y + dy)
        ate = head == self.food
        self.snake.insert(0, head)
        if ate:
            self.score += 1
            self.steps_without_food = 0
            self.food = self._spawn_food()
            if self.food is None:
                self.done, self.reason = True, "board_filled"
                return StepResult(60, True, ate=True, reason=self.reason)
        else:
            self.snake.pop()
        if self.starvation and self.steps_without_food >= self.hunger_limit:
            self.done, self.reason = True, "starvation"
            return StepResult(-10, True, reason=self.reason)
        # A small time cost discourages wasting moves without collecting food.
        return StepResult(10 if ate else -0.01, False, ate=ate)

    def snapshot(self) -> dict:
        return {
            "size": self.size,
            "snake": self.snake.copy(),
            "direction": int(self.direction),
            "food": self.food,
            "score": self.score,
            "steps": self.steps,
            "steps_without_food": self.steps_without_food,
            "hunger_limit": self.hunger_limit,
            "done": self.done,
            "reason": self.reason,
        }
