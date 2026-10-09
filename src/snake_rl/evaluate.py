"""Evaluate without exploration, on fixed seeds separate from the training game."""

import argparse
import json
from pathlib import Path

import torch

from snake_rl.engine import SnakeGame
from snake_rl.state import observation
from snake_rl.storage import load_checkpoint


@torch.no_grad()
def evaluate(network, size: int, episodes: int = 5, seed: int = 10_000, stopped=None) -> dict:
    scores, lengths = [], []
    device = next(network.parameters()).device
    for episode in range(episodes):
        game = SnakeGame(size, seed + episode)
        while not game.done:
            if stopped and stopped():
                return {"scores": scores, "mean_score": None, "mean_length": None}
            state = torch.from_numpy(observation(game)).unsqueeze(0).to(device)
            action = int(network(state).argmax(1))
            game.step(action)
        scores.append(game.score)
        lengths.append(game.steps)
    return {
        "scores": scores,
        "mean_score": sum(scores) / len(scores),
        "mean_length": sum(lengths) / len(lengths),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1_000:
        parser.error("episodes must be between 1 and 1000")
    torch.set_num_threads(1)
    network, payload = load_checkpoint(args.checkpoint)
    print(json.dumps(evaluate(network, payload["config"]["board_size"], args.episodes), indent=2))


if __name__ == "__main__":
    main()
