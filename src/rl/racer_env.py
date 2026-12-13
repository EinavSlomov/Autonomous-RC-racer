"""Gymnasium RL environment with vision-only 84x84 grayscale FPV observations."""

from __future__ import annotations

import math
from typing import Any
import cv2
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.sim.fpv_simulator import FPVSimulator

_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def preprocess_fpv_obs(
    frame: np.ndarray,
    roi_bottom_ratio: float = 0.52,
    alpha: float = 1.0,
    beta: float = 0.0,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Convert BGR FPV frame to normalized (84, 84, 1) float32 grayscale ROI observation."""
    h, _w = frame.shape[:2]
    roi_top = int(round(h * (1.0 - roi_bottom_ratio)))
    roi = frame[roi_top:h, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    enhanced = _CLAHE.apply(gray)

    # Auto polarity normalization: check raw grayscale before CLAHE tile stretching so thin
    # black marker lines on a light pink/cream poster board are reliably detected and inverted.
    p_low = float(np.percentile(gray, 0.5))
    p_med = float(np.median(gray))
    p_high = float(np.percentile(gray, 99.5))
    if p_med >= 125.0 and (p_med - p_low) >= 30.0 and (p_med - p_low) > (p_high - p_med) * 0.85:
        enhanced = 255 - enhanced

    resized = cv2.resize(enhanced, (84, 84), interpolation=cv2.INTER_AREA)
    obs = resized.astype(np.float32) / 255.0

    if alpha != 1.0 or beta != 0.0:
        obs = np.clip(obs * alpha + (beta / 255.0), 0.0, 1.0)
    if noise_std > 0.0 and rng is not None:
        obs = np.clip(obs + rng.normal(0.0, noise_std, size=obs.shape).astype(np.float32), 0.0, 1.0)

    return obs[:, :, np.newaxis]


class FPVRacerEnv(gym.Env):
    """Vision-only Gymnasium environment wrapping FPVSimulator for PPO training."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        layout: str | None = None,
        max_steps: int = 900,
        domain_randomization: bool = True,
    ) -> None:
        super().__init__()
        self.fixed_layout = layout
        self.max_steps = int(max_steps)
        self.domain_randomization = bool(domain_randomization)

        self.sim = FPVSimulator(layout=layout or "official_mat")
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(84, 84, 1),
            dtype=np.float32,
        )
        # action[0] in [-1, 1] -> Wheel 0..100%; action[1] in [0, 1] -> Speed 25..85%
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        self._rng = np.random.default_rng(42)
        self._step_count = 0
        self._prev_progress = 0.0
        self._alpha = 1.0
        self._beta = 0.0
        self._noise_std = 0.0
        self._last_frame: np.ndarray | None = None

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        opts = options or {}
        target_layout = opts.get("layout", self.fixed_layout)
        if target_layout is None:
            layouts = FPVSimulator.available_layouts()
            target_layout = str(layouts[int(self._rng.integers(0, len(layouts)))])

        if target_layout != self.sim.layout:
            self.sim.set_layout(target_layout)
        else:
            self.sim.reset()

        random_start = opts.get("random_start", self.domain_randomization)
        if random_start and len(self.sim._centerline_px) > 10:
            n_pts = len(self.sim._centerline_px)
            idx = int(self._rng.integers(0, n_pts))
            p0 = self.sim._centerline_px[idx]
            p1 = self.sim._centerline_px[(idx + 2) % n_pts]
            self.sim.x_m = float(p0[0] / self.sim.PX_PER_M)
            self.sim.y_m = float(p0[1] / self.sim.PX_PER_M)
            yaw = math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0]))
            self.sim.yaw_rad = (yaw + float(self._rng.uniform(-0.08, 0.08))) % (2.0 * math.pi)
            self.sim._last_idx = idx

        if self.domain_randomization and not opts.get("clean_obs", False):
            theme = opts.get("surface_theme") or ("poster_board" if self._rng.random() < 0.45 else "asphalt")
            self.sim.set_surface_theme(str(theme))
            self._alpha = float(self._rng.uniform(0.80, 1.25))
            self._beta = float(self._rng.uniform(-20.0, 28.0))
            self._noise_std = float(self._rng.uniform(0.0, 0.02))
        else:
            if opts.get("surface_theme"):
                self.sim.set_surface_theme(str(opts["surface_theme"]))
            self._alpha = 1.0
            self._beta = 0.0
            self._noise_std = 0.0

        self._step_count = 0
        self._prev_progress = self.sim.lap_progress
        self._last_frame = self.sim.render_fpv_frame()
        obs = preprocess_fpv_obs(
            self._last_frame,
            alpha=self._alpha,
            beta=self._beta,
            noise_std=self._noise_std,
            rng=self._rng,
        )
        return obs, {"layout": self.sim.layout}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        steer_norm = float(np.clip(action[0], -1.0, 1.0))
        speed_norm = float(np.clip(action[1], 0.0, 1.0))
        wheel_pct = 50.0 + steer_norm * 50.0
        speed_pct = 25.0 + speed_norm * 60.0

        sim_state = self.sim.step(wheel_pct=wheel_pct, speed_pct=speed_pct, dt=1.0 / 30.0)
        self._step_count += 1

        # Forward progress with wrap-around handling
        delta_prog = sim_state.lap_progress - self._prev_progress
        if delta_prog < -0.5:
            delta_prog += 1.0
        elif delta_prog > 0.5:
            delta_prog -= 1.0
        self._prev_progress = sim_state.lap_progress

        # Check wrong-way alignment against nearest track tangent
        n_pts = len(self.sim._centerline_px)
        idx = self.sim._last_idx
        p0 = self.sim._centerline_px[idx]
        p1 = self.sim._centerline_px[(idx + 1) % n_pts]
        tx, ty = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        t_norm = math.hypot(tx, ty) + 1e-6
        dot_fwd = math.cos(self.sim.yaw_rad) * (tx / t_norm) + math.sin(self.sim.yaw_rad) * (ty / t_norm)
        wrong_way = dot_fwd < -0.25

        half_track_m = self.sim.TRACK_HALF_WIDTH_PX / self.sim.PX_PER_M
        norm_offset = min(1.0, sim_state.lateral_distance_m / max(1e-3, half_track_m))

        reward = (
            1.5 * (delta_prog * 100.0)
            + 0.5 * (1.0 - norm_offset)
            + 0.3 * speed_norm
        )

        terminated = False
        if sim_state.off_track or wrong_way:
            reward -= 10.0
            terminated = True

        truncated = self._step_count >= self.max_steps
        self._last_frame = self.sim.render_fpv_frame()
        obs = preprocess_fpv_obs(
            self._last_frame,
            alpha=self._alpha,
            beta=self._beta,
            noise_std=self._noise_std,
            rng=self._rng,
        )
        info = {
            "wheel_pct": wheel_pct,
            "speed_pct": speed_pct,
            "lap_count": sim_state.lap_count,
            "lap_progress": sim_state.lap_progress,
            "off_track": sim_state.off_track,
            "wrong_way": wrong_way,
            "layout": sim_state.layout,
        }
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        return self._last_frame
