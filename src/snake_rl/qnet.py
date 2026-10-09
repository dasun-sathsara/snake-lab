"""The CNN predicts three action values, not action probabilities."""

import torch
from torch import nn

from snake_rl.state import CHANNELS


class QNetwork(nn.Module):
    def __init__(self, board_size: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(len(CHANNELS), 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        with torch.no_grad():
            width = self.features(torch.zeros(1, len(CHANNELS), board_size + 2, board_size + 2))
            flattened_size = width.numel()
        # Flatten retains location. Global averaging would make absolute position
        # harder to recover, which matters when navigating corners and walls.
        self.actions = nn.Sequential(
            nn.Flatten(), nn.Linear(flattened_size, 256), nn.ReLU(), nn.Linear(256, 3)
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.actions(self.features(state))
