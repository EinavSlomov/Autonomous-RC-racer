"""Custom 2.5D Kinematic FPV Track Simulator with 3 selectable layouts.

Features:
- Kinematic Bicycle Model parameterized for a 1:24 RC car.
- Pre-rendered 2D racing mat with dark asphalt, dashed white centerline, and
  alternating red/white curbs for fast (>100 FPS) inverse-homography FPV projection.
- 3 selectable track layouts: `standard`, `hairpins`, `chicane`.
- Dual-view telemetry: 848x478 FPV camera feed + top-down mini-map.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal
import cv2
import numpy as np


TrackLayout = Literal["standard", "hairpins", "chicane"]


@dataclass
class SimState:
    """Current vehicle pose and race state in the simulator."""

    x_m: float
    y_m: float
    yaw_rad: float
    speed_mps: float
    lap_count: int
    lap_progress: float  # [0.0, 1.0)
    off_track: bool
    lateral_distance_m: float
    layout: str


class FPVSimulator:
    """2.5D kinematic FPV track simulator with perspective camera and mini-map."""

    MAT_W_PX = 1400
    MAT_H_PX = 1000
    PX_PER_M = 200.0  # 1 px = 5 mm -> 7.0m x 5.0m mat
    TRACK_HALF_WIDTH_PX = 56  # ~0.56 m full track width
    FPV_W = 848
    FPV_H = 478
    MINIMAP_W = 350
    MINIMAP_H = 250

    def __init__(self, layout: TrackLayout = "standard", wheelbase_m: float = 0.11) -> None:
        self.wheelbase_m = wheelbase_m
        self.max_steer_rad = math.radians(28.0)
        self.max_speed_mps = 2.2  # ~1:24 indoor speed at 100%

        self._mat_img: np.ndarray = np.zeros((self.MAT_H_PX, self.MAT_W_PX, 3), dtype=np.uint8)
        self._minimap_base: np.ndarray = np.zeros((self.MINIMAP_H, self.MINIMAP_W, 3), dtype=np.uint8)
        self._centerline_px: np.ndarray = np.zeros((0, 2), dtype=np.float32)

        self.layout: TrackLayout = "standard"
        self.x_m = 0.0
        self.y_m = 0.0
        self.yaw_rad = 0.0
        self.speed_mps = 0.0
        self.steer_rad = 0.0
        self.lap_count = 0
        self._last_idx = 0
        self._passed_halfway = False
        self.off_track = False
        self.lateral_distance_m = 0.0

        self.set_layout(layout)

    @staticmethod
    def available_layouts() -> list[str]:
        return ["standard", "hairpins", "chicane"]

    @property
    def lap_progress(self) -> float:
        """Current normalized progress [0.0, 1.0) along the active track centerline."""
        n = len(self._centerline_px)
        return (self._last_idx / float(n)) if n > 0 else 0.0

    def set_layout(self, layout: str) -> None:
        """Switch track layout (`standard`, `hairpins`, `chicane`) and reset pose."""
        if layout not in ("standard", "hairpins", "chicane"):
            layout = "standard"
        self.layout = layout  # type: ignore[assignment]
        self._centerline_px = self._generate_track_centerline(self.layout)
        self._render_mat()
        self.reset()

    def reset(self) -> None:
        """Reset vehicle to start/finish line facing forward along the track."""
        p0 = self._centerline_px[0]
        p1 = self._centerline_px[3]
        self.x_m = float(p0[0] / self.PX_PER_M)
        self.y_m = float(p0[1] / self.PX_PER_M)
        self.yaw_rad = math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0]))
        self.speed_mps = 0.0
        self.steer_rad = 0.0
        self.lap_count = 0
        self._last_idx = 0
        self._passed_halfway = False
        self.off_track = False
        self.lateral_distance_m = 0.0

    def _generate_track_centerline(self, layout: TrackLayout) -> np.ndarray:
        """Generate a smooth, closed 2D track centerline in pixel coordinates."""
        n_pts = 720
        t = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        cx = self.MAT_W_PX * 0.5
        cy = self.MAT_H_PX * 0.5

        if layout == "standard":
            rx = self.MAT_W_PX * 0.34
            ry = self.MAT_H_PX * 0.31
            xs = cx + rx * np.cos(t) + 75.0 * np.cos(2.0 * t)
            ys = cy + ry * np.sin(t) + 45.0 * np.sin(3.0 * t)
        elif layout == "hairpins":
            rx = self.MAT_W_PX * 0.33
            ry = self.MAT_H_PX * 0.32
            xs = cx + rx * np.cos(t) + 125.0 * np.cos(3.0 * t) - 40.0 * np.sin(2.0 * t)
            ys = cy + ry * np.sin(t) - 95.0 * np.sin(3.0 * t) + 35.0 * np.cos(2.0 * t)
        else:  # chicane
            rx = self.MAT_W_PX * 0.36
            ry = self.MAT_H_PX * 0.27
            xs = cx + rx * np.cos(t) + 55.0 * np.sin(4.0 * t)
            ys = cy + ry * np.sin(t) + 95.0 * np.sin(2.0 * t)

        # Keep safely inside mat margins
        xs = np.clip(xs, 130.0, self.MAT_W_PX - 130.0)
        ys = np.clip(ys, 130.0, self.MAT_H_PX - 130.0)
        return np.stack([xs, ys], axis=1).astype(np.float32)

    def _render_mat(self) -> None:
        """Pre-render the 2D racing mat with asphalt, red/white curbs, and dashed centerline."""
        mat = np.zeros((self.MAT_H_PX, self.MAT_W_PX, 3), dtype=np.uint8)
        mat[:, :] = (142, 135, 126)  # warm studio floor

        pts = self._centerline_px.astype(np.int32)
        n = len(pts)

        # Alternating red/white curbs along track outer border
        curb_thickness = self.TRACK_HALF_WIDTH_PX * 2 + 20
        seg_len = 8
        for i in range(0, n, seg_len):
            j = (i + seg_len) % n
            p_a = tuple(pts[i])
            p_b = tuple(pts[j])
            is_red = (i // seg_len) % 2 == 0
            color = (35, 35, 205) if is_red else (236, 236, 236)
            cv2.line(mat, p_a, p_b, color, curb_thickness, lineType=cv2.LINE_AA)

        # Dark asphalt track surface
        cv2.polylines(
            mat,
            [pts.reshape(-1, 1, 2)],
            isClosed=True,
            color=(42, 42, 46),
            thickness=self.TRACK_HALF_WIDTH_PX * 2,
            lineType=cv2.LINE_AA,
        )

        # Dashed white centerline
        dash_period = 12
        dash_on = 7
        for i in range(0, n, dash_period):
            for k in range(dash_on):
                idx0 = (i + k) % n
                idx1 = (i + k + 1) % n
                cv2.line(
                    mat,
                    tuple(pts[idx0]),
                    tuple(pts[idx1]),
                    (242, 242, 242),
                    6,
                    lineType=cv2.LINE_AA,
                )

        # Start/finish line marker
        p0 = pts[0]
        p1 = pts[2]
        tangent = p1 - p0
        norm = math.hypot(float(tangent[0]), float(tangent[1])) + 1e-6
        nx, ny = -float(tangent[1]) / norm, float(tangent[0]) / norm
        s_a = (int(p0[0] - nx * self.TRACK_HALF_WIDTH_PX), int(p0[1] - ny * self.TRACK_HALF_WIDTH_PX))
        s_b = (int(p0[0] + nx * self.TRACK_HALF_WIDTH_PX), int(p0[1] + ny * self.TRACK_HALF_WIDTH_PX))
        cv2.line(mat, s_a, s_b, (70, 210, 90), 5, lineType=cv2.LINE_AA)

        self._mat_img = mat
        self._minimap_base = cv2.resize(mat, (self.MINIMAP_W, self.MINIMAP_H), interpolation=cv2.INTER_AREA)

    def step(self, wheel_pct: float, speed_pct: float, dt: float = 1.0 / 30.0) -> SimState:
        """Advance Kinematic Bicycle Model by `dt` seconds given Wheel% and Speed%."""
        dt_safe = max(1e-3, min(float(dt), 0.1))

        # Map Wheel [0, 100] -> [-1, 1] -> steer angle (positive = right = +yaw in image coords)
        steer_norm = float(np.clip((wheel_pct - 50.0) / 50.0, -1.0, 1.0))
        target_steer = steer_norm * self.max_steer_rad
        # Realistic servo slew rate
        max_delta_steer = math.radians(240.0) * dt_safe
        self.steer_rad += float(np.clip(target_steer - self.steer_rad, -max_delta_steer, max_delta_steer))

        # Map Speed [0, 100] -> m/s with smooth longitudinal response
        target_speed = float(np.clip(speed_pct / 100.0, 0.0, 1.0)) * self.max_speed_mps
        self.speed_mps += (target_speed - self.speed_mps) * min(1.0, 8.0 * dt_safe)

        # Kinematic bicycle update
        self.x_m += self.speed_mps * math.cos(self.yaw_rad) * dt_safe
        self.y_m += self.speed_mps * math.sin(self.yaw_rad) * dt_safe
        yaw_rate = (self.speed_mps / self.wheelbase_m) * math.tan(self.steer_rad)
        self.yaw_rad = (self.yaw_rad + yaw_rate * dt_safe) % (2.0 * math.pi)

        # Keep vehicle inside mat bounds
        max_x_m = (self.MAT_W_PX - 20) / self.PX_PER_M
        max_y_m = (self.MAT_H_PX - 20) / self.PX_PER_M
        self.x_m = float(np.clip(self.x_m, 0.1, max_x_m))
        self.y_m = float(np.clip(self.y_m, 0.1, max_y_m))

        # Nearest centerline point for lap progress and off-track check
        car_px = np.array([self.x_m * self.PX_PER_M, self.y_m * self.PX_PER_M], dtype=np.float32)
        dists = np.linalg.norm(self._centerline_px - car_px, axis=1)
        nearest_idx = int(np.argmin(dists))
        min_dist_px = float(dists[nearest_idx])

        self.lateral_distance_m = min_dist_px / self.PX_PER_M
        self.off_track = min_dist_px > (self.TRACK_HALF_WIDTH_PX + 12)

        n_pts = len(self._centerline_px)
        progress = nearest_idx / float(n_pts)
        if 0.40 < progress < 0.65:
            self._passed_halfway = True
        if self._passed_halfway and self._last_idx > n_pts * 0.75 and nearest_idx < n_pts * 0.25:
            self.lap_count += 1
            self._passed_halfway = False
        self._last_idx = nearest_idx

        return SimState(
            x_m=self.x_m,
            y_m=self.y_m,
            yaw_rad=self.yaw_rad,
            speed_mps=self.speed_mps,
            lap_count=self.lap_count,
            lap_progress=progress,
            off_track=self.off_track,
            lateral_distance_m=self.lateral_distance_m,
            layout=self.layout,
        )

    def render_fpv_frame(self) -> np.ndarray:
        """Render an 848x478 ground-level FPV camera view from the current vehicle pose."""
        cx = self.x_m * self.PX_PER_M
        cy = self.y_m * self.PX_PER_M
        fx = math.cos(self.yaw_rad)
        fy = math.sin(self.yaw_rad)
        # Right vector in image coordinates (x right, y down)
        rx = -fy
        ry = fx

        # Ground-plane trapezoid in front of the 4 cm high FPV camera
        near_d = 28.0   # ~0.14 m ahead
        far_d = 240.0   # ~1.20 m ahead
        near_hw = 105.0
        far_hw = 215.0

        src_mat = np.float32([
            [cx + far_d * fx - far_hw * rx, cy + far_d * fy - far_hw * ry],     # far-left
            [cx + far_d * fx + far_hw * rx, cy + far_d * fy + far_hw * ry],     # far-right
            [cx + near_d * fx + near_hw * rx, cy + near_d * fy + near_hw * ry], # near-right
            [cx + near_d * fx - near_hw * rx, cy + near_d * fy - near_hw * ry], # near-left
        ])

        horizon_y = int(self.FPV_H * 0.44)
        dst_fpv = np.float32([
            [0.0, float(horizon_y)],
            [float(self.FPV_W), float(horizon_y)],
            [float(self.FPV_W), float(self.FPV_H)],
            [0.0, float(self.FPV_H)],
        ])

        m = cv2.getPerspectiveTransform(src_mat, dst_fpv)
        frame = cv2.warpPerspective(
            self._mat_img,
            m,
            (self.FPV_W, self.FPV_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(142, 135, 126),
        )

        # Render indoor room horizon above horizon_y (tests ROI isolation)
        frame[:horizon_y, :] = (186, 178, 168)
        cv2.rectangle(frame, (0, int(horizon_y * 0.65)), (self.FPV_W, horizon_y), (125, 112, 98), -1)
        cv2.line(frame, (0, horizon_y), (self.FPV_W, horizon_y), (95, 88, 80), 2)

        return frame

    def render_minimap(self) -> np.ndarray:
        """Render the top-down mini-map with the vehicle pose marker."""
        mini = self._minimap_base.copy()
        sx = self.MINIMAP_W / float(self.MAT_W_PX)
        sy = self.MINIMAP_H / float(self.MAT_H_PX)

        px = int(round(self.x_m * self.PX_PER_M * sx))
        py = int(round(self.y_m * self.PX_PER_M * sy))
        hx = int(round(px + 14 * math.cos(self.yaw_rad)))
        hy = int(round(py + 14 * math.sin(self.yaw_rad)))

        cv2.circle(mini, (px, py), 6, (216, 78, 29), -1, lineType=cv2.LINE_AA)  # cobalt-ish BGR
        cv2.arrowedLine(mini, (px, py), (hx, hy), (0, 230, 255), 2, tipLength=0.45, line_type=cv2.LINE_AA)
        cv2.putText(
            mini,
            f"Layout: {self.layout} | Lap {self.lap_count}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            mini,
            f"Layout: {self.layout} | Lap {self.lap_count}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (250, 250, 250),
            1,
            cv2.LINE_AA,
        )
        return mini
