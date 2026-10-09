"""Read top to bottom: one environment step, one experience, occasional learning.

This runs in its own OS process. The browser can disappear without stopping a
run. Stopping the worker saves the current policy before exiting.
"""

import argparse
import json
import os
import random
import signal
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import numpy as np
import torch

from snake_rl.config import DATA_DIR, TrainConfig
from snake_rl.dqn import DQNAgent, resolve_device
from snake_rl.engine import SnakeGame
from snake_rl.evaluate import evaluate
from snake_rl.replay import ReplayBuffer
from snake_rl.reward import potential, shaped_reward
from snake_rl.state import observation
from snake_rl.storage import read_json, save_checkpoint, write_json


def train(config: TrainConfig, run_dir: Path, stopped: Event, parent_pid: int | None = None):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    write_json(run_dir / "config.json", config.model_dump())
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    if device.type == "cpu":
        # Tiny batches on this CPU network benefit from avoiding thread dispatch costs.
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    else:
        # Deterministic kernels are slow or missing on GPU, and the tiny network
        # leaves no softmax or reduction order to worry about.
        print(f"Training on {device.type}.", flush=True)
    agent = DQNAgent(config)
    game = SnakeGame(config.board_size, config.seed)
    state = observation(game)
    replay = ReplayBuffer(config.replay_capacity, state.shape, config.seed)
    scores, lengths, returns = deque(maxlen=100), deque(maxlen=100), deque(maxlen=100)
    losses, qs, errors = deque(maxlen=100), deque(maxlen=100), deque(maxlen=100)
    checkpoints = []
    start = time.monotonic()
    last_frame = last_control = 0.0
    render = config.render
    episode = step = 0
    base_return = shaped_return = 0.0
    evaluation = {"mean_score": None, "mean_length": None}

    def checkpoint():
        nonlocal evaluation
        evaluation = evaluate(
            agent.online,
            config.board_size,
            config.evaluation_episodes,
            seed=10_000,
            stopped=stopped.is_set,
        )
        name = f"step-{step:09d}.pt"
        save_checkpoint(run_dir / "checkpoints" / name, agent.online, config, step, evaluation)
        row = {"name": name, "step": step, "evaluation": evaluation}
        if checkpoints and checkpoints[-1]["step"] == step:
            checkpoints[-1] = row
        else:
            checkpoints.append(row)
        write_json(run_dir / "checkpoints.json", {"items": checkpoints})

    def metrics(status: str = "running"):
        elapsed = time.monotonic() - start
        row = {
            "run_id": run_dir.name,
            "status": status,
            "step": step,
            "total_steps": config.total_steps,
            "episodes": episode,
            "epsilon": config.epsilon(step),
            "mean_score": float(np.mean(scores)) if scores else 0,
            "best_score": best_score,
            "mean_length": float(np.mean(lengths)) if lengths else 0,
            "mean_return": float(np.mean(returns)) if returns else 0,
            "last_shaped_return": last_shaped_return,
            "loss": float(np.mean(losses)) if losses else None,
            "mean_q": float(np.mean(qs)) if qs else None,
            "td_error": float(np.mean(errors)) if errors else None,
            "evaluation_score": evaluation["mean_score"],
            "elapsed": elapsed,
            "steps_per_second": step / max(elapsed, 0.001),
            "updates": agent.updates,
            "replay_size": replay.size,
            "render": render,
        }
        write_json(run_dir / "status.json", row)
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, allow_nan=False) + "\n")

    best_score = last_shaped_return = 0
    if not (run_dir / "control.json").exists():
        write_json(run_dir / "control.json", {"render": render})
    render = read_json(run_dir / "control.json", {"render": render})["render"]
    metrics("starting")
    checkpoint()  # Keep the untrained policy so improvement can be compared honestly.
    metrics()
    for step in range(1, config.total_steps + 1):
        now = time.monotonic()
        if now - last_control >= 0.25:
            render = read_json(run_dir / "control.json", {"render": render})["render"]
            last_control = now
            if parent_pid is not None and os.getppid() != parent_pid:
                stopped.set()  # Do not leave an orphan learning process after a server crash.
        if stopped.is_set():
            step -= 1
            break
        before = potential(game)
        action = agent.act(state, config.epsilon(step))
        result = game.step(action)
        reward = (
            shaped_reward(result.reward, before, potential(game), config.gamma)
            if config.shaping
            else result.reward
        )
        next_state = observation(game)
        replay.add(state, action, reward, next_state, result.done)
        base_return += result.reward
        shaped_return += reward
        if (
            step >= config.warmup_steps
            and replay.size >= config.batch_size
            and step % config.train_every == 0
        ):
            update = agent.learn(replay)
            losses.append(update["loss"])
            qs.append(update["mean_q"])
            errors.append(update["td_error"])
        if render and now - last_frame >= 0.1:
            write_json(
                run_dir / "frame.json",
                {"game": game.snapshot(), "step": step, "episode": episode, "sampled": True},
            )
            last_frame = now
        if result.done:
            scores.append(game.score)
            lengths.append(game.steps)
            returns.append(base_return)
            best_score = max(best_score, game.score)
            last_shaped_return = shaped_return
            base_return = shaped_return = 0
            episode += 1
            game.reset()
            next_state = observation(game)
        state = next_state
        if step % config.checkpoint_every == 0:
            metrics("evaluating")
            checkpoint()
            metrics()
        elif step % 250 == 0:
            metrics()
    checkpoint()
    metrics("stopped" if stopped.is_set() else "completed")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON file containing TrainConfig fields")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--board-size", type=int, choices=(10, 20), default=20)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    config = (
        TrainConfig.model_validate_json(args.config.read_text())
        if args.config
        else TrainConfig(
            total_steps=args.steps, board_size=args.board_size, render=not args.no_render
        )
    )
    run_dir = args.run_dir or DATA_DIR / datetime.now(UTC).strftime("%Y%m%d-%H%M%S-cli")
    if (run_dir / "metrics.jsonl").exists():
        parser.error("This run directory already has data. Choose a new directory.")
    stopped = Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    signal.signal(signal.SIGINT, lambda *_: stopped.set())
    print(f"Training artifacts: {run_dir}", flush=True)
    train(config, run_dir, stopped, args.parent_pid)


if __name__ == "__main__":
    main()
