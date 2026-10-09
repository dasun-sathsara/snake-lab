# Snake Lab

Play Snake, train a network to play it, and watch how its decisions change. Manual play, training, and playback share the same rules, so you can compare them directly.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js with npm](https://nodejs.org/en/download), then:

```sh
./run.sh
```

Open [localhost:8766](http://localhost:8766). The launcher installs missing dependencies. Training runs on the CPU by default; set `device` to `cuda` or `mps` to use a GPU.

## Try it

- **Play.** In the Environment view, keep Manual, press Start, and steer with arrow keys or WASD. Space pauses, R restarts.
- **Train.** In the Training view, press Start. The default run lasts 100,000 moves. Turn off Live rendering to skip drawing training samples.
- **Watch.** Under Checkpoints, press Load to play a saved network. Compare an early copy with a late one.

A checkpoint saves the network before training starts, every 10,000 steps by default, and at completion or a normal stop.

## A trained checkpoint

[`models/snake-20x20-1m.pt`](models/snake-20x20-1m.pt) trained for 1,000,000 steps on 20 × 20 with [`experiments/20x20-1m.json`](experiments/20x20-1m.json). Over fifty greedy games it averaged 8.5 food, with a best of 29 and a median of 7.5.

```sh
./run.sh evaluate models/snake-20x20-1m.pt --episodes 50
```

[`models/README.md`](models/README.md) shows how to watch it in the app. It plays only on 20 × 20.

## How it works

The board becomes seven input channels: walls, head, body order, food, heading x, heading y, and hunger. A convolutional network reads them and outputs three Q-values, one per action. The largest is the chosen move.

The network starts random and learns with a DQN. It stores moves in replay memory, samples a batch, and fits each move toward `reward + γ · best next value`. A target network, copied every 200 updates, keeps those targets steady. Double DQN separates action choice from valuation.

A game ends on a collision or after 800 moves without food on 20 × 20 (200 on 10 × 10). Filling the board is a win and pays +60.

| Reward | Value |
| --- | ---: |
| Normal move | -0.01 |
| Eat food | +10 |
| Collision or timeout | -10 |
| Fill the board | +60 |

Defaults live in [`config.py`](src/snake_rl/config.py). Change one at a time.

| Setting | Default |
| --- | --- |
| Board | 20 × 20 |
| Steps | 100,000 |
| Learning rate | 0.0001 |
| Discount γ | 0.99 |
| Batch size | 128 |
| Replay capacity | 50,000 |
| Warmup | 5,000 |
| Target sync | 200 |
| Exploration | 1.0 to 0.05 over the first 20% of steps |
| Evaluation games | 10 |
| Device | auto |

## Command line

```sh
./run.sh train --steps 100000 --board-size 20 --no-render
./run.sh train --config snake-experiment.json
./run.sh evaluate models/snake-20x20-1m.pt --episodes 100
./run.sh check
```

Omitted fields use their defaults. The HTTP API reference is at [localhost:8766/docs](http://localhost:8766/docs).

## Train on a Colab GPU

[`scripts/colab_train.py`](scripts/colab_train.py) starts a run inside a Colab VM and reuses its CUDA PyTorch. [`scripts/README.md`](scripts/README.md) has the commands.

## Layout

```text
<project>/              Source, README, launcher, lockfiles
<project>/models/       Trained network and its config
<project>/experiments/  Example JSON configs
<runtime dir>/          Python environment and UI dependencies
<data dir>/             Runs: config, metrics, checkpoints
```

`run.sh` keeps the runtime and data outside the checkout, next to the project by default. `SNAKE_RL_RUNTIME_DIR`, `SNAKE_RL_DATA_DIR`, and `SNAKE_RL_FONT_DIR` select other locations. A run directory holds `config.json`, `status.json`, `metrics.jsonl`, and `checkpoints/*.pt`.

## Code map

| File | Role |
| --- | --- |
| [`engine.py`](src/snake_rl/engine.py) | Game rules: `reset()` and `step()` |
| [`state.py`](src/snake_rl/state.py) | `observation()` builds the seven channels |
| [`qnet.py`](src/snake_rl/qnet.py) | The convolutional network |
| [`dqn.py`](src/snake_rl/dqn.py) | Action choice, targets, updates |
| [`train.py`](src/snake_rl/train.py) | The training loop |
| [`replay.py`](src/snake_rl/replay.py) | Replay memory |
| [`reward.py`](src/snake_rl/reward.py) | Optional distance shaping |
| [`config.py`](src/snake_rl/config.py) | Settings and validation |
| [`evaluate.py`](src/snake_rl/evaluate.py) | Greedy playback |
| [`server.py`](src/snake_rl/server.py), [`service.py`](src/snake_rl/service.py), [`game_session.py`](src/snake_rl/game_session.py) | App plumbing |
| [`web/`](src/snake_rl/web/) | Browser interface |

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Port 8766 busy | `PORT=8800 ./run.sh start` |
| Controls missing | `./run.sh setup`, then reload |
| Loss not moving | Wait for the first 5,000 moves |
| Snake circles | Compare food scores, not just survival |
| Training fails | Read that run's `worker.log` |

No step count guarantees good play. Compare checkpoints and repeat runs with different seeds.
