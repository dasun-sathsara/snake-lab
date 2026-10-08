"""Own exactly one training subprocess; expose its files to HTTP and WebSockets."""

import asyncio
import json
import os
import re
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from snake_rl.config import TrainConfig
from snake_rl.storage import read_json, write_json

RUN_ID = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")


class TrainerService:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.process: asyncio.subprocess.Process | None = None
        self.monitor: asyncio.Task | None = None
        self.lock = asyncio.Lock()
        self.current: Path | None = None
        self.stopping_run: Path | None = None
        runs = self.runs()
        if runs:
            self.current = self.path(runs[0]["id"])

    def path(self, run_id: str) -> Path:
        if not RUN_ID.fullmatch(run_id):
            raise ValueError("Invalid run identifier.")
        path = self.data_dir / run_id
        if not path.is_dir() or path.is_symlink():
            raise FileNotFoundError("Run not found.")
        return path

    def runs(self) -> list[dict]:
        result = []
        for path in sorted(self.data_dir.iterdir(), reverse=True):
            if not path.is_dir() or path.is_symlink() or not RUN_ID.fullmatch(path.name):
                continue
            config = read_json(path / "config.json")
            if config:
                result.append({"id": path.name, "config": config, "status": self.status(path)})
        return result

    def status(self, run_dir: Path | None = None) -> dict:
        run_dir = run_dir or self.current
        if run_dir is None:
            return {"status": "idle", "run_id": None}
        row = read_json(run_dir / "status.json", {"status": "starting"})
        row["run_id"] = run_dir.name
        active = row["status"] in ("running", "starting", "evaluating", "stopping")
        owned = self.current == run_dir and self.process and self.process.returncode is None
        if active and not owned:
            row["status"] = "interrupted"
        return row

    async def start(self, config: TrainConfig) -> dict:
        async with self.lock:
            if self.process and self.process.returncode is None:
                raise RuntimeError("A training run is already active. Stop it first.")
            run_id = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
            run_dir = self.data_dir / run_id
            run_dir.mkdir()
            write_json(run_dir / "config.json", config.model_dump())
            write_json(run_dir / "status.json", {"status": "starting", "step": 0})
            write_json(run_dir / "control.json", {"render": config.render})
            self.current = run_dir
            self.stopping_run = None
            try:
                with (run_dir / "worker.log").open("wb") as log:
                    self.process = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "snake_rl.train",
                        "--config",
                        str(run_dir / "config.json"),
                        "--run-dir",
                        str(run_dir),
                        "--parent-pid",
                        str(os.getpid()),
                        stdout=log,
                        stderr=log,
                    )
            except OSError as error:
                write_json(run_dir / "status.json", {"status": "failed", "error": str(error)})
                raise
            self.monitor = asyncio.create_task(self._monitor(self.process, run_dir))
            return {"run_id": run_id, "status": "starting", "config": config.model_dump()}

    async def _monitor(self, process, run_dir):
        code = await process.wait()
        row = read_json(run_dir / "status.json", {})
        if code == -15 and self.stopping_run == run_dir:
            row.update(
                status="stopped",
                error="Stopped before initialization finished. No new policy was saved.",
            )
            write_json(run_dir / "status.json", row)
            return
        if code != 0 or row.get("status") not in ("stopped", "completed"):
            row.update(status="failed", error=f"Worker exited with code {code}. See worker.log.")
            write_json(run_dir / "status.json", row)

    async def stop(self) -> dict:
        async with self.lock:
            if self.process and self.process.returncode is None:
                self.stopping_run = self.current
                try:
                    self.process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(self.process.wait(), timeout=20)
                except TimeoutError:
                    self.process.kill()
                    await self.process.wait()
                if self.monitor:
                    await self.monitor
            return self.status()

    def set_render(self, enabled: bool):
        if self.current is None or not self.process or self.process.returncode is not None:
            raise RuntimeError("Start a run before changing its rendering setting.")
        write_json(self.current / "control.json", {"render": enabled})

    def history(self, run_id: str) -> list[dict]:
        path = self.path(run_id) / "metrics.jsonl"
        if not path.exists():
            return []
        rows = []
        # The final line may still be being appended. Ignore only incomplete JSON.
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows[-20_000:]

    def checkpoints(self, run_id: str) -> list[dict]:
        return read_json(self.path(run_id) / "checkpoints.json", {"items": []})["items"]

    def checkpoint_path(self, run_id: str, name: str) -> Path:
        if name not in {item["name"] for item in self.checkpoints(run_id)}:
            raise FileNotFoundError("Checkpoint not found.")
        return self.path(run_id) / "checkpoints" / name
