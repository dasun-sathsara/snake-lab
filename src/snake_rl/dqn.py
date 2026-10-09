"""DQN in one place: exploration, Bellman targets, loss, and target synchronization."""

import random

import numpy as np
import torch
from torch import nn

from snake_rl.config import TrainConfig
from snake_rl.qnet import QNetwork
from snake_rl.replay import ReplayBuffer


def resolve_device(name: str) -> torch.device:
    """Turn the config's device name into the best available torch device."""
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def bellman_targets(rewards, done, next_values, gamma):
    # A terminal transition has no future. Accidentally bootstrapping from a
    # freshly reset game is a common RL bug.
    return rewards + gamma * (~done).float() * next_values


class DQNAgent:
    def __init__(self, config: TrainConfig):
        self.config = config
        self.device = resolve_device(config.device)
        self.rng = random.Random(config.seed)
        self.online = QNetwork(config.board_size).to(self.device)
        self.target = QNetwork(config.board_size).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.updates = 0

    @torch.no_grad()
    def q_values(self, state: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(state).unsqueeze(0).to(self.device)
        return self.online(tensor)[0].cpu().numpy()

    def act(self, state: np.ndarray, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return self.rng.randrange(3)
        return int(self.q_values(state).argmax())

    def learn(self, replay: ReplayBuffer) -> dict[str, float]:
        states, actions, rewards, next_states, done = replay.sample(self.config.batch_size)
        states, actions = states.to(self.device), actions.to(self.device)
        rewards, next_states = rewards.to(self.device), next_states.to(self.device)
        done = done.to(self.device)
        predicted = self.online(states).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            if self.config.double_dqn:
                # Online picks; target evaluates. This reduces max-selection bias.
                next_actions = self.online(next_states).argmax(1, keepdim=True)
                next_values = self.target(next_states).gather(1, next_actions).squeeze(1)
            else:
                next_values = self.target(next_states).max(1).values
            targets = bellman_targets(rewards, done, next_values, self.config.gamma)
        loss = nn.functional.smooth_l1_loss(predicted, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())
        return {
            "loss": float(loss.detach()),
            "mean_q": float(predicted.detach().mean()),
            "td_error": float((targets - predicted.detach()).abs().mean()),
        }
