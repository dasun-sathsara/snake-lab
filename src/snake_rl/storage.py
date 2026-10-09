"""Small atomic files connect the worker and server without a database or broker."""

import json
import os
from pathlib import Path

import torch


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_checkpoint(path: Path, network, config, step: int, evaluation: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "format_version": 1,
            "state_dict": network.state_dict(),
            "config": config.model_dump(),
            "step": step,
            "evaluation": evaluation,
        },
        temporary,
    )
    os.replace(temporary, path)


def load_checkpoint(path: Path):
    from snake_rl.qnet import QNetwork

    payload = torch.load(path, map_location="cpu", weights_only=True)
    network = QNetwork(payload["config"]["board_size"])
    try:
        network.load_state_dict(payload["state_dict"])
    except RuntimeError as error:
        # An architecture change leaves older checkpoints with mismatched shapes.
        raise RuntimeError(
            f"Checkpoint {path.name} was trained with a different network; retrain it."
        ) from error
    network.eval()
    return network, payload
