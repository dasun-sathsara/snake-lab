# Colab training

`colab_train.py` runs on the Colab VM and starts the trainer as a detached process. It reuses Colab's CUDA build of PyTorch, so nothing large is installed. It reads `SNAKE_CONFIG`, `SNAKE_SOURCE`, and `SNAKE_RUN_DIR`, defaulting to `/content/snake-20x20-1m.json`, `/content/snake-rl-src.tar.gz`, and `/content/snake-rl-run`.

Run these from the repository root:

```sh
colab() { uvx --from google-colab-cli==0.7.4 colab --auth oauth2 "$@"; }

tar -czf /tmp/snake-rl-src.tar.gz -C src snake_rl

colab new -s snake-rl --gpu L4
colab upload -s snake-rl /tmp/snake-rl-src.tar.gz /content/snake-rl-src.tar.gz
colab upload -s snake-rl experiments/20x20-1m.json /content/snake-20x20-1m.json
colab exec -s snake-rl --file scripts/colab_train.py --timeout 900
```

The CLI opens Google's sign-in flow on first use. The script prints the torch version, the GPU name, and the first status line, then returns while training continues.

Copy checkpoints back as they are produced, then release the VM:

```sh
colab download -s snake-rl /content/snake-rl-run/checkpoints/step-001000000.pt \
  "$SNAKE_RL_DATA_DIR/snake-rl-run/checkpoints/step-001000000.pt"
colab stop -s snake-rl
```

Colab reclaims a runtime whose kernel sits idle, so keep it active with a heartbeat or a timed download loop. One million steps on a 20 × 20 board take about seventy minutes on an L4.
