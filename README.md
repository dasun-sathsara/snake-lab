# Snake Lab

Play Snake, train a neural network to play it, and watch how its decisions change. This project is for learning. You can start using it before you understand the network.

The default board is 20 × 20. A 10 × 10 board is also available.

Begin with [Start the app](#start-the-app) and [Try it](#try-it). Then read [How a move works](#how-a-move-works) onwards. [Where to read the code](#where-to-read-the-code) connects the explanation to Python. Expand the optional sections when you want more detail.

## Start the app

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Node.js with npm](https://nodejs.org/en/download) if they are not already installed. uv installs the Python dependencies. npm installs the interface and chart libraries.

From the project directory, run:

```sh
./run.sh setup
./run.sh start
```

Open [localhost:8766](http://localhost:8766). Leave the terminal running while you use the app. Run `setup` once, and again when dependencies change. Use `start` for later sessions.

Python 3.13 is selected in `.python-version`; uv can install it during setup. Training runs on the CPU. A GPU is not required.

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

Three convolutional layers produce 16, 32, then 32 channels using 3 × 3 neighborhoods. The last two move across the grid in two-cell increments, reducing its size.

Each is followed by **ReLU**, which replaces negative intermediate values with zero. This lets the network represent more complicated relationships than a single weighted sum.

The remaining grids are flattened into a list, preserving positions. A 128-output layer and a final three-output layer combine that information into Q-values. The list length differs by board size, so checkpoints must play on their training size. The app selects it automatically.

</details>

## How it learns from experience

The network begins with random weights. Nobody supplies a list of correct turns. It plays, receives feedback, and adjusts its predictions. This is **reinforcement learning**.

Feedback is called **reward**:

| Outcome                               | Reward |
| ------------------------------------- | -----: |
| Normal move                           |      0 |
| Eat food                              |    +10 |
| Collision or food timeout             |    -10 |
| Eat the final food and fill the board |    +60 |

Score counts food; reward teaches the network. The default **Reward shaping** option also adds a small distance-based signal, explained below.

The learner estimates immediate reward plus rewards that may follow later. Moving away from food can be useful if it avoids a trap. Learning this requires experience of what happens after the move.

Each training move follows this sequence:

1. Convert the board to the seven input grids.
2. Choose an action, sometimes randomly to try something new.
3. Move and record the reward, resulting board, and whether the game ended.
4. Remember that experience.
5. When an update is due, learn from a random group of remembered experiences.
6. Reset after the game ends.

**Replay memory** holds these experiences. Learning from a mixture of older moves avoids relying only on recent turns. It stores 10,000 moves by default, replacing the oldest when full.

The probability of choosing randomly is **epsilon**, written ε. It gradually falls from 100% to 5%. This **exploration** helps discover actions the network would otherwise never try. Playback and evaluation use 0%, always choosing the highest Q-value.

The network collects 1,000 moves before updates begin. After that, it learns from 64 remembered moves every four game moves. A move and a weight update are different things.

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

Two network copies help stabilize learning. The **online network** receives updates. The **target network** estimates future values and receives a copy of the online weights every 500 updates.

With **Double DQN**, the online copy chooses the next action and the target copy estimates its value. Separating these roles helps reduce overestimation from both choosing and evaluating the same largest prediction.

</details>

<details>
<summary>What reward shaping adds</summary>

Food and death provide occasional feedback. Shaping adds feedback based on horizontal-plus-vertical distance to food, called Manhattan distance. `reward.py` calculates:

```text
potential = -distance_to_food / (2 × (board_size - 1))
shaped_reward = base_reward + gamma × next_potential - current_potential
```

Terminal potential is zero. Using the learner's gamma makes the extra terms cancel over the discounted rewards of a complete episode, leaving a constant determined by its starting state. Under these conditions, the added feedback preserves which policies have better discounted returns.

This does not guarantee faster learning. Distance alone cannot tell whether approaching food will trap the snake. Disable shaping to compare behavior while keeping other settings unchanged.

</details>

## Read the charts

Start with **Evaluation**. Saved networks play without exploration, and the app reports average food over five fixed games by default. Five games are useful for comparison but cannot establish perfect or reliable play.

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
| Learning rate       | 0.0003  | Weight-update scale; larger is not automatically better            |
| Seed                | 42      | Starting random choices for food, weights, exploration, and replay |
| Discount γ          | 0.99    | How much future rewards matter                                     |
| Batch size          | 64      | Remembered moves used per update                                   |
| Replay capacity     | 10,000  | Maximum experiences remembered                                     |
| Checkpoint interval | 10,000  | Moves between saved copies                                         |
| Double DQN          | On      | Separate networks choose and value the next action during learning |
| Reward shaping      | On      | Distance-based feedback                                            |
| Live rendering      | On      | Produce and display sampled boards                                 |

Viewing speed controls playback, not training. Rendering off avoids sampling, file-writing, transmission, and drawing work; the learning rules stay the same.

<details>
<summary>Additional settings available through JSON</summary>

| Field                    | Default | Meaning                                       |
| ------------------------ | ------- | --------------------------------------------- |
| `warmup_steps`           | 1,000   | Gather moves before updates begin             |
| `train_every`            | 4       | Moves between updates                         |
| `target_sync`            | 500     | Updates between copying target weights        |
| `epsilon_start`          | 1.0     | Initial random-action probability             |
| `epsilon_end`            | 0.05    | Final random-action probability               |
| `epsilon_decay_fraction` | 0.8     | Reach final epsilon at 80% of the step budget |
| `evaluation_episodes`    | 5       | Games per checkpoint evaluation               |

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

The browser sends commands and receives positions and metrics. The training process writes progress to files; the server reads them and forwards updates. A separate process lets controls respond while training uses the CPU.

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

## Files and saved runs

```text
~/Home/code/snake-rl/                 Source, README, launcher, lockfiles
~/Home/playground/snake-rl-runtime/   Python environment and UI dependencies
~/Home/data/snake-rl/                Networks, settings, metrics, logs
```

Each run has its own data directory. `config.json` stores settings, `status.json` stores progress, and `metrics.jsonl` stores chart history. Networks are in `checkpoints/*.pt`, indexed by `checkpoints.json`. `control.json` and `frame.json` carry rendering settings and samples. App-started runs also have `worker.log` for output and errors.

Checkpoints save weights, settings, step, and evaluation results. They omit replay memory, optimizer state, and random-generator state, so exact training resume is unavailable. Lockfiles record dependency versions for repeatable installation.

<details>
<summary>Fonts and alternate locations</summary>

The interface uses Studio Feixen Sans and Geist Mono. Local fonts live in `~/Home/data/fonts/snake-rl/` as `studio-feixen-sans.woff2` and `geist-mono.ttf`. Supply these files on another machine, or use system fallbacks. Font binaries are outside the repository. Light / Dark appearance is remembered in browser storage.

`run.sh` derives data and runtime locations from the project being under `Home/code/`. For other locations, set `SNAKE_RL_RUNTIME_DIR` and `SNAKE_RL_DATA_DIR`, using the same values for setup and later commands. `SNAKE_RL_FONT_DIR` selects another font directory.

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
./run.sh evaluate /Users/dasun/Home/data/snake-rl/RUN_ID/checkpoints/step-000100000.pt --episodes 100
```

This prints individual scores and averages without exploration. Food seeds begin at 10,000; more games extend the same fixed sequence.

<details>
<summary>Use a JSON configuration</summary>

Save this as `/Users/dasun/Home/playground/snake-experiment.json`:

```json
{
  "board_size": 20,
  "total_steps": 100000,
  "seed": 7,
  "learning_rate": 0.0003,
  "render": false
}
```

Run:

```sh
./run.sh train --config /Users/dasun/Home/playground/snake-experiment.json
```

Omitted fields use their defaults. Change one setting, repeat with several seeds, and compare evaluation at similar training steps.

</details>

## If something looks wrong

| Symptom                        | What to check                                                              |
| ------------------------------ | -------------------------------------------------------------------------- |
| Port 8766 is occupied          | Run `PORT=8800 ./run.sh start` and open localhost:8800                     |
| Charts or controls are missing | Run `./run.sh setup` again and reload                                      |
| No loss yet                    | Wait for the first 1,000 moves                                             |
| Training board jumps           | It shows samples; load a checkpoint for continuous play                    |
| Snake circles without food     | Compare food scores and survival; longer survival alone is not improvement |
| Training fails                 | Read that run's `worker.log` and `status.json`                             |
| Reconnecting                   | Check that the server is running; reconnection resets the interactive game |

For a first code experiment, change a reward in `engine.py`, start a new run, and compare its behavior with the original. Keep score and evaluation visible to see whether it collects more food.
