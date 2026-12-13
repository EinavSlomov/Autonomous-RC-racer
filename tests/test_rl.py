"""Unit and integration tests for FPVRacerEnv, RLPilot, and AI inference server."""

from __future__ import annotations

import base64
from pathlib import Path
import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.ai_server.server import app as ai_app
from src.control.rl_pilot import RLPilot
from src.rl.racer_env import FPVRacerEnv, preprocess_fpv_obs


def test_fpv_racer_env_spaces_and_reward() -> None:
    """FPVRacerEnv must emit (84, 84, 1) [0..1] vision observations and shaped rewards."""
    env = FPVRacerEnv(layout="official_mat", max_steps=100, domain_randomization=False)
    obs, info = env.reset(seed=42, options={"layout": "official_mat", "random_start": False, "clean_obs": True})
    assert obs.shape == (84, 84, 1)
    assert obs.dtype == np.float32
    assert 0.0 <= float(obs.min()) <= float(obs.max()) <= 1.0
    assert info["layout"] == "official_mat"

    next_obs, reward, terminated, truncated, step_info = env.step(np.array([0.0, 0.5], dtype=np.float32))
    assert next_obs.shape == (84, 84, 1)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert 0.0 <= step_info["wheel_pct"] <= 100.0
    assert 25.0 <= step_info["speed_pct"] <= 85.0


def test_rl_pilot_emergency_stop_and_fallback() -> None:
    """RLPilot must obey E-stop and fall back locally when remote AI server is unreachable."""
    pilot = RLPilot(config={"ai_server_url": "http://127.0.0.1:59999", "control": {"max_speed_cap_pct": 84.0}})
    dummy_frame = np.zeros((478, 848, 3), dtype=np.uint8)

    pilot.set_emergency_stop(True)
    cmd_stop = pilot.predict(dummy_frame)
    assert cmd_stop.emergency_stopped is True
    assert cmd_stop.wheel_pct == 50.0
    assert cmd_stop.speed_pct == 0.0

    pilot.set_emergency_stop(False)
    cmd_run = pilot.predict(dummy_frame)
    assert 0.0 <= cmd_run.wheel_pct <= 100.0
    assert 0.0 <= cmd_run.speed_pct <= 92.0
    pilot.close()


def test_ai_inference_server_predict_endpoint() -> None:
    """External AI inference /predict endpoint must return valid wheel, speed, and latency."""
    model_file = Path("models/rl_racer_ppo.zip")
    if not model_file.exists():
        pytest.skip("Trained RL model models/rl_racer_ppo.zip not generated yet.")

    frame = np.zeros((478, 848, 3), dtype=np.uint8)
    obs = preprocess_fpv_obs(frame)
    obs_b64 = base64.b64encode(obs.astype(np.float32).tobytes()).decode("ascii")

    with TestClient(ai_app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True

        r_pred = client.post("/predict", json={"obs_b64": obs_b64, "shape": [84, 84, 1]})
        assert r_pred.status_code == 200
        data = r_pred.json()
        assert 0.0 <= data["wheel"] <= 100.0
        assert 38.0 <= data["speed"] <= 92.0
        assert data["inference_ms"] >= 0.0
        assert data["model_version"] == "rl-ppo-v1"

        raw_u8 = (obs[:, :, 0] * 255.0).astype(np.uint8).tobytes()
        r_bin = client.post(
            "/predict",
            content=raw_u8,
            headers={"Content-Type": "application/octet-stream"},
        )
        assert r_bin.status_code == 200
        bin_data = r_bin.json()
        assert 0.0 <= bin_data["wheel"] <= 100.0
        assert 38.0 <= bin_data["speed"] <= 92.0


def test_preprocess_fpv_obs_dark_on_light_normalization() -> None:
    """preprocess_fpv_obs must invert dark-on-light poster board frames to dark-road / bright-line."""
    w, h = 848, 478
    roi_top = int(round(h * 0.48))
    pink_frame = np.full((h, w, 3), (194, 182, 232), dtype=np.uint8)
    # Draw dark black dashed centerline in the ROI
    for y0 in range(roi_top + 15, h - 20, 48):
        cv2.line(pink_frame, (w // 2, y0), (w // 2, min(h - 5, y0 + 28)), (20, 20, 24), 14)

    obs = preprocess_fpv_obs(pink_frame)
    assert obs.shape == (84, 84, 1)
    # Background should now be dark (< 0.4) and center stripe should be bright (> 0.6)
    bg_median = float(np.median(obs[:, :25, 0]))
    center_max = float(np.max(obs[:, 36:48, 0]))
    assert bg_median < 0.45
    assert center_max > 0.60
