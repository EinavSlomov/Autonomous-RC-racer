"""Standalone FastAPI inference microservice for the trained RL PPO driving policy."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import os
from pathlib import Path
import time
from typing import AsyncGenerator
from fastapi import FastAPI, HTTPException, Request
import numpy as np
from pydantic import BaseModel
from stable_baselines3 import PPO

MODEL_PATH = Path(os.getenv("RL_MODEL_PATH", "models/rl_racer_ppo.zip"))
MODEL_VERSION = "rl-ppo-v1"

_model: PPO | None = None


def _load_model() -> PPO | None:
    global _model
    if _model is None and MODEL_PATH.exists():
        _model = PPO.load(str(MODEL_PATH), device="cpu")
    return _model


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    _load_model()
    yield


app = FastAPI(title="Autonomous RC Racer AI Inference Server", version="1.0.0", lifespan=lifespan)


class PredictRequest(BaseModel):
    """Preprocessed (84, 84, 1) float32 observation encoded as base64 or nested list."""

    obs_b64: str | None = None
    obs_list: list[float] | None = None
    shape: list[int] = [84, 84, 1]


class PredictResponse(BaseModel):
    wheel: float
    speed: float
    inference_ms: float
    model_version: str


@app.get("/health")
async def health() -> dict:
    model = _load_model()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
        "model_version": MODEL_VERSION,
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: Request) -> PredictResponse:
    t0 = time.perf_counter()
    model = _load_model()
    if model is None:
        raise HTTPException(status_code=503, detail=f"Trained RL model not found at {MODEL_PATH}")

    ctype = request.headers.get("content-type", "")
    if "application/octet-stream" in ctype:
        raw = await request.body()
        if len(raw) != 84 * 84:
            raise HTTPException(status_code=400, detail=f"Expected 7056 uint8 bytes, got {len(raw)}")
        obs_chw = (np.frombuffer(raw, dtype=np.uint8).reshape((1, 84, 84)).astype(np.float32)) / 255.0
    else:
        payload = await request.json()
        req = PredictRequest(**payload)
        if req.obs_b64 is not None:
            raw = base64.b64decode(req.obs_b64)
            obs = np.frombuffer(raw, dtype=np.float32).reshape(tuple(req.shape))
        elif req.obs_list is not None:
            obs = np.array(req.obs_list, dtype=np.float32).reshape(tuple(req.shape))
        else:
            raise HTTPException(status_code=400, detail="Provide either obs_b64 or obs_list")
        obs_chw = np.transpose(obs, (2, 0, 1)) if obs.ndim == 3 and obs.shape[-1] == 1 else obs

    action, _ = model.predict(obs_chw, deterministic=True)
    steer_norm = float(np.clip(action[0], -1.0, 1.0))
    speed_norm = float(np.clip(action[1], 0.0, 1.0))
    wheel_pct = float(np.clip(50.0 + steer_norm * 50.0, 0.0, 100.0))
    speed_pct = float(np.clip(38.0 + speed_norm * 54.0, 0.0, 100.0))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PredictResponse(
        wheel=round(wheel_pct, 2),
        speed=round(speed_pct, 2),
        inference_ms=round(elapsed_ms, 2),
        model_version=MODEL_VERSION,
    )
