"""RLPilot: queries external AI inference server (with automatic local PPO fallback)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Any
import httpx
import numpy as np
import yaml

from src.control.hybrid_ctrl import ControlCommand, slew_rate_limit
from src.rl.racer_env import preprocess_fpv_obs


@dataclass
class RLInferenceStats:
    backend: str = "Local Fallback"
    inference_ms: float = 0.0
    model_version: str = "rl-ppo-v1"
    server_url: str = ""


class RLPilot:
    """Autonomous RL-PPO driver using external inference server with local fallback."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config/control.yaml",
        model_path: str | Path = "models/rl_racer_ppo.zip",
    ) -> None:
        if config is None:
            cfg_file = Path(config_path)
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
            else:
                config = {}

        env_url = os.getenv("AI_SERVER_URL", "").strip()
        cfg_url = str(config.get("ai_server_url", "")).strip()
        self.server_url: str = (env_url or cfg_url).rstrip("/")
        self.model_path = Path(config.get("rl_model_path", model_path))
        ctrl = config.get("control", {})
        self.max_speed_cap_pct: float = float(ctrl.get("max_speed_cap_pct", 42.0))
        self.cruise_speed_pct: float = float(ctrl.get("cruise_speed_pct", 36.0))
        self.cornering_steer_threshold: float = float(ctrl.get("cornering_steer_threshold", 0.25))
        self.cornering_min_speed_pct: float = float(ctrl.get("cornering_min_speed_pct", 28.0))

        self._client = httpx.Client(
            timeout=0.10,
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
        self._local_model = None
        self._emergency_stop = False
        self._remote_fail_streak = 0
        self._remote_retry_after = 0.0

        # Smooth output EMA + slew-rate filter (roll-proof steering & speed damping)
        self._steer_ema_alpha: float = 0.48
        self._speed_ema_alpha: float = 0.35
        self._steer_slew_per_sec: float = 4.2
        self._speed_slew_pct_per_sec: float = 35.0
        self._ema_steer: float = 0.0
        self._ema_speed_pct: float = 0.0

        self.last_stats = RLInferenceStats(
            backend="External Server" if self.server_url else "Local Fallback",
            server_url=self.server_url,
        )

    def _ensure_local_model(self):
        if self._local_model is None and self.model_path.exists():
            from stable_baselines3 import PPO

            self._local_model = PPO.load(str(self.model_path), device="cpu")
        return self._local_model

    def set_emergency_stop(self, active: bool) -> None:
        self._emergency_stop = bool(active)
        if self._emergency_stop:
            self._ema_steer = 0.0
            self._ema_speed_pct = 0.0

    def reset(self) -> None:
        self._remote_fail_streak = 0
        self._remote_retry_after = 0.0
        self._ema_steer = 0.0
        self._ema_speed_pct = 0.0

    def close(self) -> None:
        self._client.close()

    def _smooth_output(self, raw_wheel_pct: float, raw_speed_pct: float, dt: float) -> ControlCommand:
        """Apply EMA + slew-rate filtering so RL steering and throttle are silky-smooth."""
        dt_safe = max(1e-3, min(float(dt), 0.2))
        raw_steer = float(np.clip((raw_wheel_pct - 50.0) / 50.0, -1.0, 1.0))
        ema_steer_target = float(
            np.clip(self._steer_ema_alpha * raw_steer + (1.0 - self._steer_ema_alpha) * self._ema_steer, -1.0, 1.0)
        )
        self._ema_steer = slew_rate_limit(self._ema_steer, ema_steer_target, self._steer_slew_per_sec, dt_safe)

        # Poster-board hairpin grip: taper speed down to cornering_min_speed_pct when steering > threshold
        steer_deflect = abs(self._ema_steer)
        if steer_deflect > self.cornering_steer_threshold:
            t = min(1.0, (steer_deflect - self.cornering_steer_threshold) / max(0.05, 1.0 - self.cornering_steer_threshold))
            corner_cap = self.cruise_speed_pct - t * (self.cruise_speed_pct - self.cornering_min_speed_pct)
            raw_speed_pct = min(raw_speed_pct, max(self.cornering_min_speed_pct, corner_cap))

        if self._ema_speed_pct <= 0.0:
            self._ema_speed_pct = raw_speed_pct
        else:
            ema_spd_target = self._speed_ema_alpha * raw_speed_pct + (1.0 - self._speed_ema_alpha) * self._ema_speed_pct
            max_delta = self._speed_slew_pct_per_sec * dt_safe
            delta = float(np.clip(ema_spd_target - self._ema_speed_pct, -max_delta, max_delta))
            self._ema_speed_pct = float(np.clip(self._ema_speed_pct + delta, 0.0, 100.0))

        wheel_pct = float(np.clip(50.0 + self._ema_steer * 50.0, 0.0, 100.0))
        speed_pct = float(np.clip(self._ema_speed_pct, 0.0, 100.0))
        return ControlCommand(
            wheel_pct=wheel_pct,
            speed_pct=speed_pct,
            steering_norm=self._ema_steer,
            throttle_norm=speed_pct / 100.0,
            recovering=False,
            emergency_stopped=False,
        )

    def predict(self, bgr_frame: np.ndarray, dt: float = 1.0 / 30.0) -> ControlCommand:
        """Compute ControlCommand from raw BGR FPV frame using remote AI server or local PPO."""
        if self._emergency_stop:
            return ControlCommand(
                wheel_pct=50.0,
                speed_pct=0.0,
                steering_norm=0.0,
                throttle_norm=0.0,
                recovering=False,
                emergency_stopped=True,
            )

        obs = preprocess_fpv_obs(bgr_frame)

        # 1. Try external AI inference server via compact 84x84 uint8 bytes
        now = time.monotonic()
        if self.server_url and now >= self._remote_retry_after:
            try:
                raw_u8 = np.clip(obs[:, :, 0] * 255.0, 0.0, 255.0).astype(np.uint8).tobytes()
                resp = self._client.post(
                    f"{self.server_url}/predict",
                    content=raw_u8,
                    headers={"Content-Type": "application/octet-stream"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    wheel_pct = float(np.clip(data["wheel"], 0.0, 100.0))
                    cap = max(self.max_speed_cap_pct, 92.0) if self.max_speed_cap_pct >= 84.0 else self.max_speed_cap_pct
                    speed_pct = float(np.clip(data["speed"], 0.0, cap))
                    self._remote_fail_streak = 0
                    self.last_stats = RLInferenceStats(
                        backend="External Server",
                        inference_ms=float(data.get("inference_ms", 0.0)),
                        model_version=str(data.get("model_version", "rl-ppo-v1")),
                        server_url=self.server_url,
                    )
                    return self._smooth_output(wheel_pct, speed_pct, dt)
            except Exception:  # noqa: BLE001
                self._remote_fail_streak += 1
                if self._remote_fail_streak >= 3:
                    # Back off remote retries for 5 seconds so local fallback runs at full speed
                    self._remote_retry_after = now + 5.0

        # 2. Automatic local in-process PPO fallback
        t0 = time.perf_counter()
        model = self._ensure_local_model()
        if model is not None:
            obs_chw = np.transpose(obs, (2, 0, 1))
            action, _ = model.predict(obs_chw, deterministic=True)
            steer_norm = float(np.clip(action[0], -1.0, 1.0))
            speed_norm = float(np.clip(action[1], 0.0, 1.0))
            wheel_pct = float(np.clip(50.0 + steer_norm * 50.0, 0.0, 100.0))
            cap = float(np.clip(self.max_speed_cap_pct, self.cornering_min_speed_pct, 42.0))
            speed_pct = float(np.clip(self.cornering_min_speed_pct + speed_norm * (cap - self.cornering_min_speed_pct), 0.0, cap))
            inf_ms = (time.perf_counter() - t0) * 1000.0
            self.last_stats = RLInferenceStats(
                backend="Local Fallback",
                inference_ms=round(inf_ms, 2),
                model_version="rl-ppo-v1",
                server_url=self.server_url,
            )
            return self._smooth_output(wheel_pct, speed_pct, dt)

        # Safe fallback if model file hasn't been trained yet
        return ControlCommand(
            wheel_pct=50.0,
            speed_pct=0.0,
            steering_norm=0.0,
            throttle_norm=0.0,
            recovering=True,
            emergency_stopped=False,
        )
