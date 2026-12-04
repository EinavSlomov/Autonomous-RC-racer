"""FastAPI application for Warm Daylight Racing Studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.pipeline import RacingPipeline


WEB_DIR = Path("web")
pipeline = RacingPipeline()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    yield
    pipeline.shutdown()


app = FastAPI(title="Autonomous FPV RC Racer Studio", version="1.0.0", lifespan=lifespan)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class ModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(simulator|video|live)$")
    video_name: str | None = None
    layout: str | None = None


class ParamsRequest(BaseModel):
    max_speed_cap_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    steering_gain: float | None = Field(default=None, ge=0.2, le=2.5)
    layout: str | None = None
    video_name: str | None = None


class EstopRequest(BaseModel):
    active: bool = True


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Autonomous FPV RC Racer</h1><p>Frontend not built yet.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/status")
async def get_status() -> dict:
    return pipeline.get_status()


@app.post("/api/start")
async def start_pipeline() -> dict:
    pipeline.start()
    return pipeline.get_status()


@app.post("/api/pause")
async def pause_pipeline() -> dict:
    pipeline.pause()
    return pipeline.get_status()


@app.post("/api/reset")
async def reset_pipeline() -> dict:
    pipeline.reset()
    return pipeline.get_status()


@app.post("/api/estop")
async def estop_pipeline(req: EstopRequest) -> dict:
    pipeline.emergency_stop(active=req.active)
    return pipeline.get_status()


@app.post("/api/mode")
async def switch_mode(req: ModeRequest) -> dict:
    try:
        pipeline.set_mode(req.mode, video_name=req.video_name, layout=req.layout)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return pipeline.get_status()


@app.post("/api/params")
async def update_params(req: ParamsRequest) -> dict:
    pipeline.update_params(
        max_speed_cap_pct=req.max_speed_cap_pct,
        steering_gain=req.steering_gain,
        layout=req.layout,
        video_name=req.video_name,
    )
    return pipeline.get_status()


async def _mjpeg_generator(fetch_fn) -> AsyncGenerator[bytes, None]:
    while True:
        jpg = fetch_fn()
        if jpg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            )
        await asyncio.sleep(0.033)


@app.get("/api/stream/overlay.mjpg")
async def stream_overlay() -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_generator(pipeline.get_overlay_jpeg),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/stream/minimap.mjpg")
async def stream_minimap() -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_generator(pipeline.get_minimap_jpeg),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/logs/download")
async def download_logs() -> FileResponse:
    zip_path = pipeline.export_logs_zip()
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="No race logs recorded yet.")
    return FileResponse(
        path=str(zip_path),
        media_type="application/zip",
        filename="race_logs.zip",
    )


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(pipeline.get_status())
            await asyncio.sleep(0.08)
    except WebSocketDisconnect:
        pass
