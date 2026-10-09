"""Start a Snake training run inside a Colab GPU runtime.

This is the remote half of the Colab workflow. It runs in the Colab kernel
through `colab exec`, launches the trainer as a detached process, and returns
once training has written its first status file. Copy `snake-rl-src.tar.gz`
and the experiment JSON into `/content` first. The source tarball is built with

    tar -czf /tmp/snake-rl-src.tar.gz -C src snake_rl

so it extracts to a directory that holds the `snake_rl` package.
"""

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

RUNTIME = Path("/content/snake-rl-runtime")
SOURCE = Path(os.environ.get("SNAKE_SOURCE", "/content/snake-rl-src.tar.gz"))
CONFIG = Path(os.environ.get("SNAKE_CONFIG", "/content/snake-20x20-1m.json"))
RUN = Path(os.environ.get("SNAKE_RUN_DIR", "/content/snake-rl-run"))


def main() -> None:
    for path in (SOURCE, CONFIG):
        if not path.is_file():
            raise RuntimeError(f"Upload {path.name} to /content first.")
    RUNTIME.mkdir(exist_ok=True)
    package_root = RUNTIME / "src"
    with tarfile.open(SOURCE) as archive:
        archive.extractall(package_root, filter="data")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("This runtime has no CUDA GPU. Recreate it with --gpu.")
    print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")

    # Colab ships CUDA torch and numpy. pydantic validates the config.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pydantic"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )

    if (RUN / "status.json").is_file():
        print(f"Training already running in {RUN}.")
        return

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(package_root)
    log = (RUNTIME / "train.log").open("w")
    subprocess.Popen(
        [
            sys.executable,
            "-m",
            "snake_rl.train",
            "--config",
            str(CONFIG),
            "--run-dir",
            str(RUN),
        ],
        env=environment,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )

    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if (RUN / "status.json").is_file():
            row = json.loads((RUN / "status.json").read_text())
            print("Training started in", RUN)
            print(
                "step={step} status={status} config={board} steps/s={sps}".format(
                    step=row.get("step"),
                    status=row.get("status"),
                    board=json.loads((RUN / "config.json").read_text())["board_size"],
                    sps=round(row.get("steps_per_second", 0), 1),
                )
            )
            return
        log.flush()
        time.sleep(3)
    raise RuntimeError(f"Training did not start. See {RUNTIME / 'train.log'}.")


if __name__ == "__main__":
    main()
