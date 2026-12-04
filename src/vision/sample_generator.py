"""Synthetic FPV sample video generator for zero-setup testing.

Generates a realistic 15-second perspective-projected racing mat video
(`synthetic_demo.mp4`) with dark asphalt, dashed white centerline,
red/white curbing, and noisy upper indoor background clutter.
"""

from __future__ import annotations

import math
from pathlib import Path
import cv2
import numpy as np


def _draw_synthetic_fpv_frame(
    frame_idx: int,
    total_frames: int,
    width: int = 848,
    height: int = 478,
) -> np.ndarray:
    """Render a single perspective-projected FPV racing mat frame."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Horizon line at ~44% height (leaving bottom 52% strictly inside the mat/floor)
    horizon_y = int(height * 0.44)

    # 1. Upper indoor background clutter (desks, walls, chairs, bright windows)
    frame[:horizon_y, :] = (175, 165, 155)  # warm indoor wall
    # Simulated desk/chair shapes & bright patches that could fool naive detectors
    cv2.rectangle(frame, (0, int(horizon_y * 0.55)), (width, horizon_y), (110, 95, 80), -1)
    cv2.rectangle(frame, (40, 20), (220, horizon_y - 10), (225, 225, 230), -1)  # bright window/board
    cv2.rectangle(frame, (580, 35), (780, horizon_y - 5), (55, 65, 175), -1)   # red chair/bag clutter
    # Add subtle texture noise in upper region
    rng = np.random.default_rng(seed=frame_idx + 17)
    noise = rng.integers(-8, 9, size=(horizon_y, width, 3), dtype=np.int16)
    upper = np.clip(frame[:horizon_y, :].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    frame[:horizon_y, :] = upper

    # 2. Surrounding studio floor outside the track mat
    frame[horizon_y:, :] = (130, 125, 118)

    # 3. Compute smooth track curvature / lateral offset over time
    t = frame_idx / max(total_frames, 1)
    phase = t * 2.0 * math.pi * 2.0  # two full S-curve cycles over 15s
    curve_far = math.sin(phase) * 0.28 + 0.12 * math.cos(phase * 1.7)
    curve_mid = math.sin(phase - 0.35) * 0.14

    # Sample scanlines from horizon_y to bottom
    num_rows = height - horizon_y
    ys = np.arange(horizon_y, height, dtype=np.float32)
    # Normalized depth d: 0.0 at horizon, 1.0 at bottom of frame
    d = (ys - horizon_y) / max(num_rows - 1, 1)

    # Perspective road half-width expands linearly from horizon to bottom
    half_width_px = width * (0.07 + 0.36 * d)
    # Center x shifts smoothly with depth^1.6 for realistic perspective curve
    center_x = width * 0.5 + width * (
        curve_far * (1.0 - d) ** 1.6 + curve_mid * d * (1.0 - d)
    )

    # Draw asphalt polygon row by row (fast vectorized/polygon approach)
    left_pts = np.stack([center_x - half_width_px, ys], axis=1).astype(np.int32)
    right_pts = np.stack([center_x + half_width_px, ys], axis=1).astype(np.int32)
    poly_pts = np.vstack([left_pts, right_pts[::-1]])
    cv2.fillPoly(frame, [poly_pts], (42, 42, 46))

    # 4. Draw alternating red/white curbs and dashed white centerline
    scroll = frame_idx * 0.14  # forward motion speed
    for i in range(0, num_rows - 1, 2):
        y0 = int(ys[i])
        y1 = min(int(ys[i + 1]) + 2, height)
        di = float(d[i])
        cx = float(center_x[i])
        hw = float(half_width_px[i])

        # World-space longitudinal distance proxy for perspective-correct dashes
        world_z = 1.0 / (0.12 + 0.88 * di) * 6.0 + scroll

        # Red/white alternating curbs on left & right edges
        curb_w = max(2, int(hw * 0.09))
        is_red_curb = int(world_z * 1.6) % 2 == 0
        curb_color = (35, 35, 205) if is_red_curb else (235, 235, 235)

        lx = int(cx - hw)
        rx = int(cx + hw)
        cv2.line(frame, (lx - curb_w, y0), (lx + curb_w, y0), curb_color, max(2, y1 - y0))
        cv2.line(frame, (rx - curb_w, y0), (rx + curb_w, y0), curb_color, max(2, y1 - y0))

        # Dashed white centerline (duty cycle ~55%)
        dash_phase = (world_z * 1.4) % 1.0
        if dash_phase < 0.58:
            dash_hw = max(1, int(hw * 0.032))
            cv2.line(
                frame,
                (int(cx) - dash_hw, y0),
                (int(cx) + dash_hw, y0),
                (242, 242, 242),
                max(2, y1 - y0),
            )

    return frame


def generate_synthetic_video(
    output_path: str | Path = "data/sample_videos/synthetic_demo.mp4",
    duration_sec: float = 15.0,
    fps: float = 30.0,
    width: int = 848,
    height: int = 478,
    force: bool = False,
) -> Path:
    """Generate `synthetic_demo.mp4` and return its Path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not force:
        return out

    total_frames = max(1, int(round(duration_sec * fps)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out}")

    try:
        for idx in range(total_frames):
            frame = _draw_synthetic_fpv_frame(idx, total_frames, width=width, height=height)
            writer.write(frame)
    finally:
        writer.release()

    return out


def ensure_sample_video(sample_dir: str | Path = "data/sample_videos") -> Path:
    """Return an existing sample video, or generate `synthetic_demo.mp4` if none exist."""
    directory = Path(sample_dir)
    directory.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        list(directory.glob("*.mp4")) + list(directory.glob("*.avi"))
    )
    if existing:
        return existing[0]
    return generate_synthetic_video(directory / "synthetic_demo.mp4", force=True)


if __name__ == "__main__":
    generated = generate_synthetic_video(force=True)
    print(f"Generated synthetic demo video: {generated}")
