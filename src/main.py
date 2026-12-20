"""FastAPI application for Warm Daylight Racing Studio (Unified Autonomous RC Racer)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator
from fastapi import FastAPI, HTTPException, WebSocket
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


app = FastAPI(title="Autonomous FPV RC Racer Studio", version="2.0.0", lifespan=lifespan)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class ModeRequest(BaseModel):
    mode: str = Field(..., pattern="^(simulator|video|live)$")
    video_name: str | None = None
    layout: str | None = None


class ParamsRequest(BaseModel):
    max_speed_cap_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    steering_gain: float | None = Field(default=None, ge=0.2, le=2.5)
    steering_expo: float | None = Field(default=None, ge=0.0, le=0.95)
    layout: str | None = None
    surface_theme: str | None = None
    real_car_stress: bool | None = None
    show_bev_pip: bool | None = None
    video_name: str | None = None
    steering_trim_pct: float | None = Field(default=None, ge=-20.0, le=20.0)
    left_steer_scale: float | None = Field(default=None, ge=0.5, le=1.5)
    right_steer_scale: float | None = Field(default=None, ge=0.5, le=1.5)
    camera_center_offset_px: float | None = Field(default=None, ge=-45.0, le=45.0)
    speed_scale: float | None = Field(default=None, ge=0.5, le=1.5)
    breakaway_kick_pct: float | None = Field(default=None, ge=0.0, le=50.0)
    live_transport_latency_s: float | None = Field(default=None, ge=0.0, le=0.30)


class DriveModeRequest(BaseModel):
    drive_mode: str = Field(..., pattern="^(autonomous|manual)$")


class ManualInputRequest(BaseModel):
    wheel_norm: float = Field(0.0, ge=-1.0, le=1.0)
    throttle_norm: float = Field(0.0, ge=0.0, le=1.0)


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


@app.post("/api/lap")
async def mark_lap() -> dict:
    pipeline.mark_manual_lap()
    return pipeline.get_status()


@app.post("/api/tuner/reset")
async def reset_tuner() -> dict:
    pipeline.reset_tuner()
    return pipeline.get_status()


@app.post("/api/auto_trim")
async def auto_trim() -> dict:
    trim = pipeline.trigger_auto_trim()
    status = pipeline.get_status()
    status["auto_trim_applied"] = trim
    return status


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
        steering_expo=req.steering_expo,
        layout=req.layout,
        surface_theme=req.surface_theme,
        real_car_stress=req.real_car_stress,
        show_bev_pip=req.show_bev_pip,
        video_name=req.video_name,
        steering_trim_pct=req.steering_trim_pct,
        left_steer_scale=req.left_steer_scale,
        right_steer_scale=req.right_steer_scale,
        camera_center_offset_px=req.camera_center_offset_px,
        speed_scale=req.speed_scale,
        breakaway_kick_pct=req.breakaway_kick_pct,
        live_transport_latency_s=req.live_transport_latency_s,
    )
    return pipeline.get_status()


@app.post("/api/drive-mode")
async def set_drive_mode(req: DriveModeRequest) -> dict:
    pipeline.set_drive_mode(req.drive_mode)
    return pipeline.get_status()


@app.post("/api/manual")
async def set_manual_input(req: ManualInputRequest) -> dict:
    pipeline.set_manual_input(req.wheel_norm, req.throttle_norm)
    return {"ok": True}


async def _mjpeg_overlay_generator() -> AsyncGenerator[bytes, None]:
    loop = asyncio.get_running_loop()
    ev = asyncio.Event()
    pipeline.add_overlay_listener(loop, ev)
    last_seq = -1
    try:
        while True:
            seq, jpg = pipeline.get_overlay_jpeg_if_newer(last_seq)
            if jpg:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            ev.clear()
            try:
                await asyncio.wait_for(ev.wait(), timeout=0.10)
            except asyncio.TimeoutError:
                pass
    finally:
        pipeline.remove_overlay_listener(ev)


async def _mjpeg_generator(fetch_fn) -> AsyncGenerator[bytes, None]:
    while True:
        jpg = fetch_fn()
        if jpg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        await asyncio.sleep(0.033)


@app.get("/api/stream/overlay.mjpg")
async def stream_overlay() -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_overlay_generator(),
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
    return FileResponse(path=str(zip_path), media_type="application/zip", filename="race_logs.zip")


@app.get("/api/summary/report", response_class=HTMLResponse)
async def get_summary_report() -> HTMLResponse:
    if pipeline.recorder.frame_count > 0:
        report_path = pipeline.recorder.write_demo_summary()
        return HTMLResponse(report_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>No run recorded yet</h1><p>Start and pause a run first to generate DEMO_SUMMARY.html.</p>")


@app.websocket("/ws/video")
async def ws_video(websocket: WebSocket) -> None:
    """Event-driven zero-buffer binary JPEG stream over WebSocket (0ms polling delay)."""
    await websocket.accept()
    loop = asyncio.get_running_loop()
    ev = asyncio.Event()
    pipeline.add_overlay_listener(loop, ev)
    last_seq = -1
    try:
        while True:
            seq, jpg = pipeline.get_overlay_jpeg_if_newer(last_seq)
            if jpg:
                last_seq = seq
                await websocket.send_bytes(jpg)
            ev.clear()
            try:
                await asyncio.wait_for(ev.wait(), timeout=0.10)
            except asyncio.TimeoutError:
                pass
    except Exception:  # noqa: BLE001
        pass
    finally:
        pipeline.remove_overlay_listener(ev)


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    """Full-duplex WebSocket: pushes telemetry JSON and receives low-latency manual control inputs."""
    await websocket.accept()

    async def _send_loop() -> None:
        while True:
            await websocket.send_json(pipeline.get_status())
            await asyncio.sleep(0.06)

    async def _recv_loop() -> None:
        while True:
            msg = await websocket.receive_json()
            if isinstance(msg, dict) and msg.get("type") == "manual":
                w = float(msg.get("wheel_norm", 0.0))
                t = float(msg.get("throttle_norm", 0.0))
                pipeline.set_manual_input(w, t)

    send_task = asyncio.create_task(_send_loop())
    recv_task = asyncio.create_task(_recv_loop())
    try:
        done, pending = await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            _ = task.exception() if not task.cancelled() else None
    except Exception:  # noqa: BLE001
        send_task.cancel()
        recv_task.cancel()
