"""The experiment's knobs live here, rather than being scattered through the trainer."""

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_DIR = Path(__file__).resolve().parents[2]
HOME_ROOT = PROJECT_DIR.parent.parent
DATA_DIR = Path(os.environ.get("SNAKE_RL_DATA_DIR", HOME_ROOT / "data/snake-rl"))
RUNTIME_DIR = Path(
    os.environ.get("SNAKE_RL_RUNTIME_DIR", HOME_ROOT / "playground/snake-rl-runtime")
)

FONT_DIR = Path(os.environ.get("SNAKE_RL_FONT_DIR", HOME_ROOT / "data/fonts/snake-rl"))


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    board_size: int = Field(default=20, ge=10, le=20)
    total_steps: int = Field(default=100_000, ge=100, le=5_000_000)
    learning_rate: float = Field(default=0.0001, ge=0.000001, le=0.01)
    gamma: float = Field(default=0.99, ge=0.8, le=0.999)
    batch_size: int = Field(default=128, ge=16, le=1024)
    replay_capacity: int = Field(default=50_000, ge=128, le=500_000)
    warmup_steps: int = Field(default=5_000, ge=32, le=100_000)
    train_every: int = Field(default=4, ge=1, le=16)
    target_sync: int = Field(default=200, ge=10, le=10_000)
    epsilon_start: float = Field(default=1.0, ge=0.05, le=1)
    epsilon_end: float = Field(default=0.05, ge=0, le=0.5)
    epsilon_decay_fraction: float = Field(default=0.2, ge=0.01, le=1)
    checkpoint_every: int = Field(default=10_000, ge=100, le=100_000)
    evaluation_episodes: int = Field(default=10, ge=1, le=100)
    double_dqn: bool = True
    shaping: bool = True
    render: bool = True
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    device: str = "auto"

    @model_validator(mode="after")
    def coherent(self):
        if self.board_size not in (10, 20):
            raise ValueError("Choose a 10 × 10 or 20 × 20 board.")
        if self.batch_size > self.replay_capacity:
            raise ValueError("The replay buffer must hold at least one batch.")
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("Final exploration must not exceed initial exploration.")
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError("Device must be auto, cpu, cuda, or mps.")
        return self

    def epsilon(self, step: int) -> float:
        progress = min(1.0, step / (self.total_steps * self.epsilon_decay_fraction))
        return self.epsilon_start + progress * (self.epsilon_end - self.epsilon_start)
