"""HTTP starts experiments; WebSockets carry live game and training observations."""

import asyncio
import contextlib
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from snake_rl.config import DATA_DIR, FONT_DIR, RUNTIME_DIR, TrainConfig
from snake_rl.game_session import GameCommand, GameSession
from snake_rl.service import TrainerService
from snake_rl.storage import load_checkpoint, read_json

WEB_DIR = Path(__file__).parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(1)
    app.state.trainer = TrainerService(DATA_DIR)
    yield
    await app.state.trainer.stop()


app = FastAPI(title="Snake Lab", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
# Serve only the prebundled component assets, never the entire runtime directory.
app.mount(
    "/vendor/webawesome",
    StaticFiles(
        directory=RUNTIME_DIR / "frontend/node_modules/@awesome.me/webawesome/dist-cdn",
        check_dir=False,
    ),
    name="webawesome",
)


def trainer() -> TrainerService:
    return app.state.trainer


def known_run(run_id: str):
    try:
        return trainer().path(run_id)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(404, str(error)) from error


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/vendor/chart.js")
def charts():
    path = RUNTIME_DIR / "frontend/node_modules/chart.js/dist/chart.umd.js"
    if not path.is_file():
        raise HTTPException(503, "Chart.js is missing. Run ./run.sh setup first.")
    return FileResponse(path, media_type="text/javascript")


@app.get("/fonts/{name}")
def font(name: str):
    media_types = {"studio-feixen-sans.woff2": "font/woff2", "geist-mono.ttf": "font/ttf"}
    if name not in media_types or not (FONT_DIR / name).is_file():
        raise HTTPException(404, "Font unavailable")
    return FileResponse(FONT_DIR / name, media_type=media_types[name])


@app.get("/api/health")
def health():
    return {"status": "ok", "device": "cpu", "torch": torch.__version__, "default_board": 20}


@app.get("/api/runs")
def runs():
    return {"items": trainer().runs()}


@app.post("/api/train/start", status_code=201)
async def start(config: TrainConfig):
    try:
        return await trainer().start(config)
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error


@app.post("/api/train/stop")
async def stop():
    return await trainer().stop()


@app.get("/api/train/status")
def status():
    return trainer().status()


class RenderSetting(BaseModel):
    enabled: bool


@app.post("/api/train/render")
def set_render(setting: RenderSetting):
    try:
        trainer().set_render(setting.enabled)
    except RuntimeError as error:
        raise HTTPException(409, str(error)) from error
    return {"enabled": setting.enabled}


@app.get("/api/runs/{run_id}/history")
def history(run_id: str):
    known_run(run_id)
    return {"items": trainer().history(run_id)}


@app.get("/api/runs/{run_id}/checkpoints")
def checkpoints(run_id: str):
    known_run(run_id)
    return {"items": trainer().checkpoints(run_id)}


@app.get("/api/runs/{run_id}/checkpoints/{name}")
def download_checkpoint(run_id: str, name: str):
    known_run(run_id)
    try:
        path = trainer().checkpoint_path(run_id, name)
    except FileNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    return FileResponse(path, filename=name, media_type="application/octet-stream")


@app.websocket("/ws/game")
async def game_socket(socket: WebSocket):
    await socket.accept()
    session = GameSession()
    await socket.send_json(session.frame())
    next_tick = time.monotonic() + 1 / session.speed
    try:
        while True:
            if time.monotonic() >= next_tick:
                await asyncio.to_thread(session.tick)
                await socket.send_json(session.frame())
                next_tick = time.monotonic() + 1 / session.speed
            try:
                message = await asyncio.wait_for(
                    socket.receive_json(), timeout=max(0.001, next_tick - time.monotonic())
                )
                try:
                    command = GameCommand.model_validate(message)
                    if command.type == "configure":
                        network = size = None
                        if command.mode == "checkpoint":
                            if not command.run_id or not command.checkpoint:
                                raise ValueError("Choose a saved checkpoint first.")
                            path = trainer().checkpoint_path(command.run_id, command.checkpoint)
                            network, payload = await asyncio.to_thread(load_checkpoint, path)
                            size = payload["config"]["board_size"]
                        session.configure(command, network, size)
                        next_tick = time.monotonic() + 1 / session.speed
                    elif command.type == "start":
                        session.start()
                    elif command.type == "pause":
                        session.paused = command.paused
                        session.turns.clear()
                    elif command.type == "turn":
                        session.enqueue(command.direction)
                    elif command.type == "speed":
                        session.speed = command.speed
                    await socket.send_json(session.frame())
                except (ValidationError, ValueError, FileNotFoundError) as error:
                    await socket.send_json({"type": "error", "message": str(error)})
            except TimeoutError:
                continue
            except json.JSONDecodeError:
                await socket.send_json({"type": "error", "message": "Send a JSON game command."})
    except WebSocketDisconnect:
        return


@app.websocket("/ws/train")
async def training_socket(socket: WebSocket):
    await socket.accept()
    last_status = last_frame = None

    async def disconnected():
        # Receiving concurrently detects a closed browser even during an idle run.
        while True:
            await socket.receive_text()

    listener = asyncio.create_task(disconnected())
    try:
        while not listener.done():
            service = trainer()
            row = service.status()
            serialized = json.dumps(row)
            if serialized != last_status:
                await socket.send_json({"type": "metrics", "metrics": row})
                last_status = serialized
            if (
                service.current
                and row.get("render")
                and row["status"] in ("running", "evaluating", "completed", "stopped")
            ):
                frame = read_json(service.current / "frame.json")
                identity = (service.current.name, frame["step"]) if frame else None
                if frame and identity != last_frame:
                    await socket.send_json(
                        {"type": "training_frame", "run_id": service.current.name, **frame}
                    )
                    last_frame = identity
            await asyncio.sleep(0.2)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        listener.cancel()
        with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect):
            await listener
