# Snake Lab

Play Snake, train a neural network to play it, and watch how its decisions change. This project is for learning. You can start using it before you understand the network.

The default board is 20 × 20. A 10 × 10 board is also available.

Begin with [Start the app](#start-the-app) and [Try it](#try-it). Then read [How a move works](#how-a-move-works) onwards. [Where to read the code](#where-to-read-the-code) connects the explanation to Python. Expand the optional sections when you want more detail.

## Start the app

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js with npm](https://nodejs.org/en/download) if they are not already installed. uv installs the Python dependencies. npm installs the interface and chart libraries.

From the project directory, run:

```sh
./run.sh
```

Open [localhost:8766](http://localhost:8766). Leave the terminal running while you use the app. The launcher installs missing dependencies and refreshes UI dependencies when their lockfile changes. `./run.sh start` does the same thing. Use `./run.sh setup` if you want to reinstall dependencies explicitly.

Python 3.13 is selected in `.python-version`; uv can install it during setup. Training runs on the CPU by default, so a GPU is not required. Set `device` to `cuda` or `mps` in a JSON configuration to train on a GPU; `auto` picks the best one available.

Press Ctrl+C in the terminal to stop the server. It asks an active training run to stop and save its current network.

## Try it

### Play manually

In **Environment**, choose **Manual** and press **Start**. Steer with arrow keys or WASD after the countdown. Space pauses; R restarts. On a touch screen, swipe on the board.

The snake begins in the middle, facing right. Steer before it reaches the wall. The game pauses when the browser loses focus.

### Train and watch

1. Open **Training**. Keep 20 × 20, or choose 10 × 10 for a smaller task.
2. Leave the settings at their defaults and press **Start**. The default run lasts 100,000 moves across many games.
3. Watch **Mean score** and **Evaluation**. Both measure food eaten.
4. Turn off **Live rendering** to avoid the work of drawing training samples. Learning and charts continue.
5. Wait for completion, or press **Stop** to save the current network and finish early.
6. Under **Checkpoints**, press **Load** to watch a saved network play. Compare the first copy with a later one.

A **checkpoint** is a saved network at a particular training step. The app saves one before learning starts, every 10,000 steps by default, and again at completion or a normal stop. Look for fewer collisions, more food, and whether the snake gets trapped as it grows.

You can leave **Hyperparameters** closed for now. These are settings you choose before training, such as how quickly the network changes.

Each new training run starts a new network. Loading a checkpoint lets you watch it; it does not resume training. Runs remain available after reloading. Closing the browser does not stop training while the server stays open.

## A trained checkpoint

`models/snake-20x20-1m.pt` trained for 1,000,000 steps on 20 × 20 with [`experiments/20x20-1m.json`](experiments/20x20-1m.json). Over fifty greedy games it averaged 8.5 food, with a best of 29 and a median of 7.5.

```sh
./run.sh evaluate models/snake-20x20-1m.pt --episodes 50
```

[`models/README.md`](models/README.md) shows how to watch it in the app. It plays only on 20 × 20.

## How a move works

The board is a square grid. The snake is a list of occupied cells, ordered from head to tail. Food occupies one free cell.

On each move, the game computes the next head position. A wall or body collision ends the game. Otherwise, that cell becomes the new head. Usually the old tail disappears, keeping the length unchanged. When the snake eats food, the tail stays, adding one cell to its length and one point to its score. New food appears in a randomly chosen free cell.

Entering the old tail cell is allowed if the tail moves away on that turn. Filling the board is a win. The snake starts with three cells, so it needs 397 food to fill 20 × 20, or 97 to fill 10 × 10.

There is also a food timeout: 800 moves without food on 20 × 20, or 200 on 10 × 10. This prevents endless circling. Manual play, training, and network playback share these rules.

Three terms recur in the code:

- A **step** is one attempted move, including a move that causes a collision.
- An **episode** is one game, from the starting position to a collision, timeout, or win.
- The **state** describes the game right now.

`engine.py` implements the rules. `game.step(action)` advances one move without drawing or waiting. During play, the server calls it at your chosen speed. During training, a separate process calls it as fast as it can. Browser animations draw between received positions; they do not decide collisions.

## What the network sees

The input is a numerical description of the whole board. It contains no colors or animations.

Imagine transparent grids stacked over the board. One marks walls, one marks the head, another marks food. Each grid holds one kind of information. These grids are called **channels**.

| Channel    | What it tells the network                             |
| ---------- | ----------------------------------------------------- |
| Walls      | Where the board ends                                  |
| Head       | Where the head is                                     |
| Body order | Which cells form the body, in order from head to tail |
| Food       | Where food is                                         |
| Heading x  | Whether the snake is moving right or left             |
| Heading y  | Whether it is moving down or up                       |
| Hunger     | How much of the allowed time without food has elapsed |

Direction matters because turns depend on where the snake faces. Body order matters because the tail frees cells as it moves. Hunger matters because a snake close to timeout has less time to reach food.

`state.py` creates these grids. Open **Observation channels** below the game to see them.

<details>
<summary>The array shape and values</summary>

A **tensor** is a numerical array. A one-cell wall border makes the 20 × 20 input shape `[7, 22, 22]`: seven channels, each with 22 rows and columns. The 10 × 10 input is `[7, 12, 12]`.

Walls, head, and food use 1 where present and 0 elsewhere. Body values are `(segment_index + 1) / board_area`, with the head at index 0. This preserves order. The inspector brightens those values for display.

Heading uses +1 for right/down, -1 for left/up, and 0 on the other axis. Hunger is moves without food divided by the timeout limit. Heading and hunger repeat across the interior grid.

</details>

## How it chooses a move

A **neural network** is a calculation with many adjustable numbers, called weights. It takes the board description and produces three numbers. Training changes the weights so those outputs become more useful.

This network has **convolutional layers**, making it a convolutional neural network, or **CNN**. Each layer applies a small calculation to neighboring cells and reuses it across the grid. Training can make these calculations respond to useful arrangements of head, body, food, and walls.

That reuse helps patterns learned in one area apply elsewhere. Later layers combine information from larger areas. The final layers combine information from the whole board. A CNN is a reasonable design for grid inputs, but its learning quality still needs measurement.

The three outputs estimate the future reward from each action. These estimates are **Q-values**. For example:

```text
Straight:  2.1
Left:      5.4
Right:    -1.0
```

During playback, the network chooses Left because 5.4 is largest. Left and Right are relative to its heading: if it faces down, turning left points toward the right edge of the board.

Q-values are predictions, not probabilities. Negative values are allowed; the numbers do not need to add up to 1. The network can be wrong. The Q-value panel shows predictions for the state just before the displayed move.

<details>
<summary>The layers in qnet.py</summary>

Four convolutional layers produce 32, 64, 64, then 64 channels using 3 × 3 neighborhoods. The second and third move across the grid in two-cell increments, reducing its size.

Each is followed by **ReLU**, which replaces negative intermediate values with zero. This lets the network represent more complicated relationships than a single weighted sum.

The remaining grids are flattened into a list, preserving positions. A 256-output layer and a final three-output layer combine that information into Q-values. The list length differs by board size, so checkpoints must play on their training size. The app selects it automatically.

</details>

## How it learns from experience

The network begins with random weights. Nobody supplies a list of correct turns. It plays, receives feedback, and adjusts its predictions. This is **reinforcement learning**.

Feedback is called **reward**:

| Outcome                               | Reward |
| ------------------------------------- | -----: |
| Normal move                           |  -0.01 |
| Eat food                              |    +10 |
| Collision or food timeout             |    -10 |
| Eat the final food and fill the board |    +60 |

Score counts food; reward teaches the network. The small cost for moves without food discourages wasting time. It stays small so taking a safe detour remains possible. The default **Reward shaping** option also adds a distance-based signal, so the final training reward for a move can be positive or negative.

Start a new training run to learn from changed rewards. Existing checkpoints retain the weights learned under their original rewards.

The learner estimates immediate reward plus rewards that may follow later. Moving away from food can be useful if it avoids a trap. Learning this requires experience of what happens after the move.

Each training move follows this sequence:

1. Convert the board to the seven input grids.
2. Choose an action, sometimes randomly to try something new.
3. Move and record the reward, resulting board, and whether the game ended.
4. Remember that experience.
5. When an update is due, learn from a random group of remembered experiences.
6. Reset after the game ends.

**Replay memory** holds these experiences. Learning from a mixture of older moves avoids relying only on recent turns. It stores 50,000 moves by default, replacing the oldest when full.

The probability of choosing randomly is **epsilon**, written ε. It gradually falls from 100% to 5%. This **exploration** helps discover actions the network would otherwise never try. Playback and evaluation use 0%, always choosing the highest Q-value.

The network collects 5,000 moves before updates begin. After that, it learns from 128 remembered moves every four game moves. A move and a weight update are different things.

This method is a **Deep Q-Network**, or **DQN**: a neural network learns Q-value predictions from experience. `train.py` runs the loop; `dqn.py` chooses actions and updates weights.

<details>
<summary>What happens during an update</summary>

For each remembered move, the learner constructs a **target**, a revised estimate of what the action was worth:

```text
target = reward + gamma × estimated future reward
```

**Gamma**, or γ, controls how much future reward matters. The default 0.99 slightly discounts reward with each extra move into the future.

With shaping disabled, suppose a move earns +10 and the next state's estimated value is 5. The target is `10 + 0.99 × 5 = 14.95`. If the network predicted 8 for that action, training adjusts the weights to reduce the gap between 8 and 14.95.

A move that ends the game has no future reward, so its target is just the immediate reward.

The target minus the prediction is the **temporal-difference error**, or TD error. **Loss** combines batch errors into a measure of mismatch. This project uses Huber loss, which limits the influence of very large errors compared with squared error.

PyTorch calculates how each weight contributed to the loss. These quantities are **gradients**. The **Adam optimizer** uses them to adjust weights. The learning rate sets the update scale. Gradient clipping limits unusually large gradients.

Two network copies help stabilize learning. The **online network** receives updates. The **target network** estimates future values and receives a copy of the online weights every 200 updates.

With **Double DQN**, the online copy chooses the next action and the target copy estimates its value. Separating these roles helps reduce overestimation from both choosing and evaluating the same largest prediction.

</details>

<details>
<summary>What reward shaping adds</summary>

The movement penalty charges for time. Shaping adds feedback based on horizontal-plus-vertical distance to food, called Manhattan distance. `reward.py` calculates:

```text
potential = -distance_to_food / (2 × (board_size - 1))
shaped_reward = base_reward + gamma × next_potential - current_potential
```

Terminal potential is zero. Using the learner's gamma makes the extra terms cancel over the discounted rewards of a complete episode, leaving a constant determined by its starting state. Under these conditions, the added feedback preserves which policies have better discounted returns.

This does not guarantee faster learning. Distance alone cannot tell whether approaching food will trap the snake. Disable shaping to compare behavior while keeping other settings unchanged.

</details>

## Read the charts

Start with **Evaluation**. Saved networks play without exploration, and the app reports average food over ten fixed games by default. Five games are useful for comparison but cannot establish perfect or reliable play.

**Mean score** averages the last 100 completed training games, or available games early on. These include random exploration, so their scores can differ from evaluation.

**Loss** measures prediction mismatch, not playing ability. Lower loss does not prove better play. **TD error** shows the size of prediction errors. Both average the last 100 updates.

**Exploration** shows random-action probability. **Episode length** shows moves survived. Circling until timeout can increase survival without collecting more food. Look at food scores alongside survival.

The live board shows occasional samples and skips many moves. Load a checkpoint to watch continuous play at your selected speed.

No training step count guarantees perfection. Scores may improve, plateau, or regress. Compare checkpoints and repeat experiments with different seeds before deciding a change helped.

## Settings to understand first

Defaults live in [`config.py`](src/snake_rl/config.py). Change one setting at a time.

| UI setting          | Default | What it changes                                                    |
| ------------------- | ------- | ------------------------------------------------------------------ |
| Board               | 20 × 20 | Game size; 10 × 10 is a smaller task                               |
| Steps               | 100,000 | Total game moves across all episodes                               |
| Learning rate       | 0.0001  | Weight-update scale; larger is not automatically better            |
| Seed                | 42      | Starting random choices for food, weights, exploration, and replay |
| Discount γ          | 0.99    | How much future rewards matter                                     |
| Batch size          | 128     | Remembered moves used per update                                   |
| Replay capacity     | 50,000  | Maximum experiences remembered                                     |
| Checkpoint interval | 10,000  | Moves between saved copies                                         |
| Double DQN          | On      | Separate networks choose and value the next action during learning |
| Reward shaping      | On      | Distance-based feedback                                            |
| Live rendering      | On      | Produce and display sampled boards                                 |

Viewing speed controls playback, not training. Rendering off avoids sampling, file-writing, transmission, and drawing work; the learning rules stay the same.

<details>
<summary>Additional settings available through JSON</summary>

| Field                    | Default | Meaning                                       |
| ------------------------ | ------- | --------------------------------------------- |
| `warmup_steps`           | 5,000   | Gather moves before updates begin             |
| `train_every`            | 4       | Moves between updates                         |
| `target_sync`            | 200     | Updates between copying target weights        |
| `epsilon_start`          | 1.0     | Initial random-action probability             |
| `epsilon_end`            | 0.05    | Final random-action probability               |
| `epsilon_decay_fraction` | 0.2     | Reach final epsilon at 20% of the step budget |
| `evaluation_episodes`    | 10      | Games per checkpoint evaluation               |
| `device`                 | auto    | `auto`, `cpu`, `cuda`, or `mps`               |

`TrainConfig` in `config.py` lists all fields and validates their values. The command-line section below shows how to load a JSON configuration.

</details>

## Where to read the code

Start with the first three files. Follow the game state into its input arrays, then into the network. Leave the interface code until later.

| Read in this order                        | What to look for                                      |
| ----------------------------------------- | ----------------------------------------------------- |
| [`engine.py`](src/snake_rl/engine.py)     | `reset()` creates a game; `step()` advances it        |
| [`state.py`](src/snake_rl/state.py)       | `observation()` builds the seven grids                |
| [`qnet.py`](src/snake_rl/qnet.py)         | Layers that produce three Q-values                    |
| [`train.py`](src/snake_rl/train.py)       | Playing, remembering, learning, resetting, and saving |
| [`dqn.py`](src/snake_rl/dqn.py)           | Action selection, targets, and updates                |
| [`replay.py`](src/snake_rl/replay.py)     | Experience storage and batch sampling                 |
| [`reward.py`](src/snake_rl/reward.py)     | Optional shaping                                      |
| [`config.py`](src/snake_rl/config.py)     | Settings and validation                               |
| [`evaluate.py`](src/snake_rl/evaluate.py) | Playing without exploration                           |

The remaining Python files connect learning to the app. `game_session.py` adds timing and input buffering. `server.py` receives browser commands and sends updates. `service.py` manages the training process. `storage.py` saves and loads data.

Presentation lives in `src/snake_rl/web/`. `renderer.js` draws the game, `charts.js` draws metrics, and `app.js` coordinates controls. `transport.js` handles communication, `components.js` loads the UI library, and `theme.js` handles appearance. HTML and CSS define layout and styling.

## How the app fits together

Two game loops use the same `SnakeGame` rules. The server runs manual play or saved-network playback. A separate training process collects experience and updates a network. Playing manually does not train it.

The browser sends commands and receives positions and metrics. The training process writes progress to files; the server reads them and forwards updates. A separate process lets controls respond while training uses the CPU or GPU.

| Technology            | Its job here                              |
| --------------------- | ----------------------------------------- |
| Python                | Game rules, training, server              |
| NumPy                 | Board and replay arrays                   |
| PyTorch               | Network layers, gradients, weight updates |
| FastAPI and Uvicorn   | Web server and communication endpoints    |
| Pydantic              | Validate commands and settings            |
| JavaScript and canvas | Browser controls and drawing              |
| Web Awesome           | UI controls and expandable sections       |
| Chart.js              | Training charts                           |
| uv and npm            | Install locked dependencies               |

An **HTTP request** asks for something and receives a response, such as starting training. A **WebSocket** stays connected so positions and metrics can arrive as they change. The HTTP API reference is at [localhost:8766/docs](http://localhost:8766/docs).

## Train on a Colab GPU

A GPU finishes long runs sooner. [`scripts/colab_train.py`](scripts/colab_train.py) starts a training run inside a Colab VM and reuses its CUDA build of PyTorch. [`scripts/README.md`](scripts/README.md) has the commands. Copy checkpoints back as they appear, because Colab reclaims a runtime whose kernel sits idle.

## Files and saved runs

`run.sh` keeps the runtime and data outside the checkout, next to the project by default. `SNAKE_RL_RUNTIME_DIR`, `SNAKE_RL_DATA_DIR`, and `SNAKE_RL_FONT_DIR` select other locations.

```text
<project>/                            Source, README, launcher, lockfiles
<project>/models/                     Trained network and its configuration
<project>/experiments/                Example JSON configurations
<runtime dir>/                        Python environment and UI dependencies
<data dir>/                           Networks, settings, metrics, logs
```

Each run has its own data directory. `config.json` stores settings, `status.json` stores progress, and `metrics.jsonl` stores chart history. Networks are in `checkpoints/*.pt`, indexed by `checkpoints.json`. `control.json` and `frame.json` carry rendering settings and samples. App-started runs also have `worker.log` for output and errors.

Checkpoints save weights, settings, step, and evaluation results. They omit replay memory, optimizer state, and random-generator state, so exact training resume is unavailable. Lockfiles record dependency versions for repeatable installation.

<details>
<summary>Fonts and alternate locations</summary>

The interface uses Studio Feixen Sans and Geist Mono. Local fonts live in the font directory as `studio-feixen-sans.woff2` and `geist-mono.ttf`. Supply these files on another machine, or use system fallbacks. Font binaries are outside the repository. Light / Dark appearance is remembered in browser storage.

Set `SNAKE_RL_RUNTIME_DIR` and `SNAKE_RL_DATA_DIR` to choose where the environment and runs live, and use the same values for setup and later commands. `SNAKE_RL_FONT_DIR` selects the font directory.

</details>

## Command-line use

The browser is the easiest place to begin. These commands also work from the project directory:

```sh
# Train without drawing samples.
./run.sh train --steps 100000 --board-size 20 --no-render

# Check Python lint/formatting and JavaScript syntax.
./run.sh check
```

Training prints its output directory. Each run starts a new network. Avoid running a command-line experiment while the app is training if you want to avoid CPU competition.

To evaluate more games, replace `RUN_ID` and the filename with an existing checkpoint:

```sh
./run.sh evaluate "$SNAKE_RL_DATA_DIR/RUN_ID/checkpoints/step-000100000.pt" --episodes 100
```

This prints individual scores and averages without exploration. Food seeds begin at 10,000; more games extend the same fixed sequence.

<details>
<summary>Use a JSON configuration</summary>

Save this as `snake-experiment.json` in the project directory:

```json
{
  "board_size": 20,
  "total_steps": 100000,
  "seed": 7,
  "learning_rate": 0.0001,
  "render": false,
  "device": "auto"
}
```

Run:

```sh
./run.sh train --config snake-experiment.json
```

Omitted fields use their defaults. Change one setting, repeat with several seeds, and compare evaluation at similar training steps.

</details>

## If something looks wrong

| Symptom                        | What to check                                                              |
| ------------------------------ | -------------------------------------------------------------------------- |
| Port 8766 is occupied          | Run `PORT=8800 ./run.sh start` and open localhost:8800                     |
| Charts or controls are missing | Run `./run.sh setup` again and reload                                      |
| No loss yet                    | Wait for the first 5,000 moves                                             |
| Training board jumps           | It shows samples; load a checkpoint for continuous play                    |
| Snake circles without food     | Compare food scores and survival; longer survival alone is not improvement |
| Training fails                 | Read that run's `worker.log` and `status.json`                             |
| Reconnecting                   | Check that the server is running; reconnection resets the interactive game |

For a first code experiment, change a reward in `engine.py`, start a new run, and compare its behavior with the original. Keep score and evaluation visible to see whether it collects more food.
