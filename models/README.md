# Trained checkpoint

`snake-20x20-1m.pt` is the network after 1,000,000 training steps on a 20 × 20 board. It was trained with [`experiments/20x20-1m.json`](../experiments/20x20-1m.json) on a Colab L4 in about seventy minutes. `config.json` holds the exact settings and `checkpoints.json` records the evaluation the app displays.

Score it without the interface, over fifty games with no exploration:

```sh
./run.sh evaluate models/snake-20x20-1m.pt --episodes 50
```

Those fifty games averaged 8.5 food, with a best of 29 and a median of 7.5. Training evaluation over ten games at the final step reported 7.7.

## Watch it play in the app

The app reads runs from `$SNAKE_RL_DATA_DIR`. Copy the three files into a run directory, then reload the page:

```sh
run_dir="$HOME/data/snake-rl/20261010-204000-l4"
mkdir -p "$run_dir/checkpoints"
cp models/snake-20x20-1m.pt "$run_dir/checkpoints/"
cp models/config.json models/checkpoints.json "$run_dir/"
```

In the Environment view, set the Controller panel to Network, choose the run and `snake-20x20-1m.pt`, and press Start. Speed controls playback only.

The checkpoint plays only on a 20 × 20 board. The dense layer after the convolutions depends on the board size, so a 10 × 10 game needs a network trained on 10 × 10.
