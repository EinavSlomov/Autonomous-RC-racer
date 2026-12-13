"""FastAPI application for Warm Daylight Racing Studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import socket
from typing import AsyncGenerator
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import segno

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
    steering_expo: float | None = Field(default=None, ge=0.0, le=0.95)
    layout: str | None = None
    video_name: str | None = None
    pilot_mode: str | None = None


class DriveModeRequest(BaseModel):
    drive_mode: str = Field(..., pattern="^(autonomous|manual)$")


class ManualInputRequest(BaseModel):
    wheel_norm: float = Field(0.0, ge=-1.0, le=1.0)
    throttle_norm: float = Field(0.0, ge=0.0, le=1.0)


class EstopRequest(BaseModel):
    active: bool = True


def _is_virtual_wsl_ip(ip: str) -> bool:
    """Detect common WSL2 / Hyper-V / Docker virtual bridge gateway IPs (172.16-31.*.1)."""
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        a, b, _, d = (int(p) for p in parts)
    except ValueError:
        return False
    return a == 172 and 16 <= b <= 31 and d == 1


def _get_lan_ip() -> str:
    """Detect the host's primary Wi-Fi/Ethernet LAN IPv4 address (ignoring virtual WSL/Hyper-V)."""
    candidates: list[str] = []

    for target in ("8.8.8.8", "192.168.1.1"):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect((target, 80))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith(("127.", "169.254.")):
                candidates.append(ip)
        except OSError:
            pass
        finally:
            sock.close()

    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith(("127.", "169.254.")):
                candidates.append(ip)
    except OSError:
        pass

    # Filter out virtual WSL/Hyper-V gateways first
    physical = [ip for ip in candidates if not _is_virtual_wsl_ip(ip)]
    pool = physical or candidates
    if not pool:
        return "127.0.0.1"

    # Prefer 192.168.* (Wi-Fi/Android hotspot), then 172.20.10.* (iPhone hotspot), then 10.* (LAN)
    for prefix in ("192.168.", "172.20.10.", "10."):
        for ip in pool:
            if ip.startswith(prefix):
                return ip
    return pool[0]


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Autonomous FPV RC Racer</h1><p>Frontend not built yet.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/status")
async def get_status() -> dict:
    return pipeline.get_status()


@app.get("/api/connect-info")
async def get_connect_info(request: Request) -> dict:
    """Return local LAN URL and inline SVG QR code for 1-scan smartphone connection."""
    lan_ip = _get_lan_ip()
    port = request.url.port or 8000
    url = f"http://{lan_ip}:{port}"
    qr = segno.make(url)
    qr_svg = qr.svg_inline(scale=5, border=3, dark="#1F2937", light="#FFFDF9")
    return {
        "url": url,
        "lan_ip": lan_ip,
        "port": port,
        "qr_svg": qr_svg,
    }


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


@app.post("/api/tuner/reset")
async def reset_tuner() -> dict:
    pipeline.reset_tuner()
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
        steering_expo=req.steering_expo,
        layout=req.layout,
        video_name=req.video_name,
        pilot_mode=req.pilot_mode,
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


@app.get("/api/summary/report", response_class=HTMLResponse)
async def get_summary_report() -> HTMLResponse:
    if pipeline.recorder.frame_count > 0:
        report_path = pipeline.recorder.write_demo_summary()
        return HTMLResponse(report_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>No run recorded yet</h1><p>Start and pause a run first to generate DEMO_SUMMARY.html.</p>")


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            await websocket.send_json(pipeline.get_status())
            await asyncio.sleep(0.08)
    except WebSocketDisconnect:
        pass
