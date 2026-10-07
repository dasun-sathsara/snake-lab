"""A server-owned clock and input buffer around the pure game engine."""

import time
from collections import deque
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from snake_rl.engine import Direction, SnakeGame
from snake_rl.state import observation


class GameCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["configure", "start", "pause", "turn", "speed"]
    mode: Literal["manual", "checkpoint"] = "manual"
    size: Literal[10, 20] = 20
    direction: int = Field(default=0, ge=0, le=3)
    speed: int = Field(default=8, ge=3, le=20)
    paused: bool = True
    run_id: str | None = None
    checkpoint: str | None = None


class GameSession:
    def __init__(self):
        self.game = SnakeGame(20)
        self.mode = "manual"
        self.network = None
        self.speed = 8
        self.paused = True
        self.countdown_until = 0.0
        self.turns: deque[Direction] = deque(maxlen=2)
        self.q_values: list[float] | None = None
        self.sequence = 0
        self.generation = 0

    def configure(self, command: GameCommand, network=None, size=None):
        self.mode, self.network = command.mode, network
        self.speed = command.speed
        self.game = SnakeGame(size or command.size)
        self.paused = True
        self.turns.clear()
        self.q_values = None
        self.generation += 1

    def start(self):
        self.game.reset()
        self.turns.clear()
        self.q_values = None
        self.paused = False
        self.countdown_until = time.monotonic() + 3
        self.generation += 1

    def enqueue(self, direction: int):
        if self.mode != "manual" or self.paused or self.game.done or len(self.turns) >= 2:
            return
        requested = Direction(direction)
        previous = self.turns[-1] if self.turns else self.game.direction
        if requested != previous and requested != Direction((previous + 2) % 4):
            self.turns.append(requested)

    @torch.no_grad()
    def tick(self) -> bool:
        if self.paused or self.game.done or time.monotonic() < self.countdown_until:
            return False
        if self.mode == "checkpoint":
            state = torch.from_numpy(observation(self.game)).unsqueeze(0)
            q = self.network(state)[0]
            self.q_values = q.tolist()
            action = int(q.argmax())
        else:
            action = 0
            if self.turns:
                requested = self.turns.popleft()
                delta = (requested - self.game.direction) % 4
                action = {0: 0, 1: 2, 3: 1}.get(delta, 0)
        self.game.step(action)
        self.sequence += 1
        return True

    def frame(self) -> dict:
        remaining = max(0, self.countdown_until - time.monotonic())
        return {
            "type": "game",
            "game": self.game.snapshot(),
            "mode": self.mode,
            "paused": self.paused,
            "countdown": int(remaining) + 1 if remaining > 0 else 0,
            "tick_ms": 1_000 / self.speed,
            "sequence": self.sequence,
            "generation": self.generation,
            "q_values": self.q_values,
        }
