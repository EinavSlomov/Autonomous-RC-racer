"""Custom 2.5D Kinematic FPV Track Simulator with Official Mat & 3 selectable layouts.

Features:
- Kinematic Bicycle Model parameterized for a 1:24 RC car.
- Default `official_mat` layout modeling a long main straight with checkered
  start/finish line, pit-lane apron, yellow markings, and tight inner S-curves,
  alongside `hairpins` and `chicane`.
- Rich top-down mini-map with textured green infield and turning-wheel RC sprite.
- Rich 2.5D perspective FPV camera feed with front-bumper HUD.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Literal
import cv2
import numpy as np


TrackLayout = Literal["official_mat", "hairpins", "chicane"]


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


def _catmull_rom_closed(waypoints: np.ndarray, samples_per_seg: int = 40) -> np.ndarray:
    """Interpolate a smooth closed C1 Catmull-Rom spline through 2D waypoints."""
    n = len(waypoints)
    pts: list[np.ndarray] = []
    for i in range(n):
        p0 = waypoints[(i - 1) % n]
        p1 = waypoints[i]
        p2 = waypoints[(i + 1) % n]
        p3 = waypoints[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            pts.append(pt)
    return np.array(pts, dtype=np.float32)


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

    def __init__(self, layout: str = "official_mat", wheelbase_m: float = 0.11) -> None:
        self.wheelbase_m = wheelbase_m
        self.max_steer_rad = math.radians(28.0)
        self.max_speed_mps = 2.2

        self._mat_img: np.ndarray = np.zeros((self.MAT_H_PX, self.MAT_W_PX, 3), dtype=np.uint8)
        self._minimap_base: np.ndarray = np.zeros((self.MINIMAP_H, self.MINIMAP_W, 3), dtype=np.uint8)
        self._centerline_px: np.ndarray = np.zeros((0, 2), dtype=np.float32)

        self.layout: TrackLayout = "official_mat"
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
        return ["official_mat", "hairpins", "chicane"]

    @property
    def lap_progress(self) -> float:
        """Current normalized progress [0.0, 1.0) along the active track centerline."""
        n = len(self._centerline_px)
        return (self._last_idx / float(n)) if n > 0 else 0.0

    def set_layout(self, layout: str) -> None:
        """Switch track layout (`official_mat`, `hairpins`, `chicane`) and reset pose."""
        if layout == "standard":
            layout = "official_mat"
        if layout not in ("official_mat", "hairpins", "chicane"):
            layout = "official_mat"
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
        if layout == "official_mat":
            # Proportioned to match the assignment's indoor racing mat:
            # long main straight, sweeping Turn 1, gentle back-section S-curves, and hairpin return
            waypoints = np.float32([
                [640, 835],   # Start/Finish on main straight (heading right)
                [990, 835],   # End of main straight
                [1220, 745],  # Turn 1 entry
                [1245, 505],  # Right sweeper
                [1125, 240],  # Top-right corner
                [885, 200],   # Back straight entry
                [740, 325],   # Inner S-curve 1
                [585, 215],   # Inner S-curve 2
                [435, 375],   # Inner switchback
                [245, 250],   # Top-left corner
                [175, 485],   # Left sweeper
                [225, 760],   # Final corner onto main straight
                [420, 835],   # Main straight entry
            ])
            return _catmull_rom_closed(waypoints, samples_per_seg=56)

        n_pts = 720
        t = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        cx = self.MAT_W_PX * 0.5
        cy = self.MAT_H_PX * 0.5

        if layout == "hairpins":
            rx = self.MAT_W_PX * 0.33
            ry = self.MAT_H_PX * 0.32
            xs = cx + rx * np.cos(t) + 125.0 * np.cos(3.0 * t) - 40.0 * np.sin(2.0 * t)
            ys = cy + ry * np.sin(t) - 95.0 * np.sin(3.0 * t) + 35.0 * np.cos(2.0 * t)
        else:  # chicane
            rx = self.MAT_W_PX * 0.36
            ry = self.MAT_H_PX * 0.27
            xs = cx + rx * np.cos(t) + 55.0 * np.sin(4.0 * t)
            ys = cy + ry * np.sin(t) + 95.0 * np.sin(2.0 * t)

        xs = np.clip(xs, 130.0, self.MAT_W_PX - 130.0)
        ys = np.clip(ys, 130.0, self.MAT_H_PX - 130.0)
        return np.stack([xs, ys], axis=1).astype(np.float32)

    def _render_mat(self) -> None:
        """Pre-render the 2D racing mat, or load custom `data/track_map.png` if provided."""
        custom_map = Path("data/track_map.png")
        if self.layout == "official_mat" and custom_map.exists():
            loaded = cv2.imread(str(custom_map))
            if loaded is not None:
                self._mat_img = cv2.resize(loaded, (self.MAT_W_PX, self.MAT_H_PX), interpolation=cv2.INTER_AREA)
                self._minimap_base = cv2.resize(self._mat_img, (self.MINIMAP_W, self.MINIMAP_H), interpolation=cv2.INTER_AREA)
                return

        # 1. Textured sage-green infield turf
        mat = np.zeros((self.MAT_H_PX, self.MAT_W_PX, 3), dtype=np.uint8)
        mat[:, :] = (76, 114, 72)
        for stripe_x in range(0, self.MAT_W_PX, 80):
            cv2.rectangle(mat, (stripe_x, 0), (stripe_x + 40, self.MAT_H_PX), (82, 122, 78), -1)

        rng = np.random.default_rng(42)
        turf_noise = rng.integers(-6, 7, size=(self.MAT_H_PX, self.MAT_W_PX, 1), dtype=np.int16)
        mat = np.clip(mat.astype(np.int16) + turf_noise, 0, 255).astype(np.uint8)

        pts = self._centerline_px.astype(np.int32)
        n = len(pts)

        # 2. Pit-lane apron on official_mat main straight
        if self.layout == "official_mat":
            pit_pts = np.array([[470, 745], [910, 745], [880, 790], [500, 790]], dtype=np.int32)
            cv2.fillPoly(mat, [pit_pts], (56, 56, 60))
            cv2.line(mat, (485, 765), (895, 765), (0, 215, 245), 4, lineType=cv2.LINE_AA)

        # 3. Alternating red/white curbs along track border
        curb_thickness = self.TRACK_HALF_WIDTH_PX * 2 + 22
        seg_len = 9
        for i in range(0, n, seg_len):
            j = (i + seg_len) % n
            is_red = (i // seg_len) % 2 == 0
            color = (35, 35, 205) if is_red else (238, 238, 238)
            cv2.line(mat, tuple(pts[i]), tuple(pts[j]), color, curb_thickness, lineType=cv2.LINE_AA)

        # 4. Dark asphalt track surface
        cv2.polylines(
            mat,
            [pts.reshape(-1, 1, 2)],
            isClosed=True,
            color=(42, 42, 46),
            thickness=self.TRACK_HALF_WIDTH_PX * 2,
            lineType=cv2.LINE_AA,
        )

        # 5. Subtle yellow outer edge accents near main straight for official_mat
        if self.layout == "official_mat":
            cv2.line(mat, (430, 882), (960, 882), (0, 210, 240), 3, lineType=cv2.LINE_AA)

        # 6. Dashed white centerline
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
                    (244, 244, 244),
                    6,
                    lineType=cv2.LINE_AA,
                )

        # 7. Checkered Start/Finish line
        p0 = pts[0]
        p1 = pts[2]
        tangent = p1 - p0
        norm = math.hypot(float(tangent[0]), float(tangent[1])) + 1e-6
        tx, ty = float(tangent[0]) / norm, float(tangent[1]) / norm
        nx, ny = -ty, tx
        num_checks = 8
        step_w = (self.TRACK_HALF_WIDTH_PX * 2.0) / num_checks
        for row_c in range(2):
            off_t = (row_c - 0.5) * 9.0
            for col_c in range(num_checks):
                off_n0 = -self.TRACK_HALF_WIDTH_PX + col_c * step_w
                off_n1 = off_n0 + step_w
                c_a = (int(p0[0] + tx * off_t + nx * off_n0), int(p0[1] + ty * off_t + ny * off_n0))
                c_b = (int(p0[0] + tx * off_t + nx * off_n1), int(p0[1] + ty * off_t + ny * off_n1))
                col = (245, 245, 245) if (row_c + col_c) % 2 == 0 else (25, 25, 28)
                cv2.line(mat, c_a, c_b, col, 8, lineType=cv2.LINE_AA)

        self._mat_img = mat
        self._minimap_base = cv2.resize(mat, (self.MINIMAP_W, self.MINIMAP_H), interpolation=cv2.INTER_AREA)

    def step(self, wheel_pct: float, speed_pct: float, dt: float = 1.0 / 30.0) -> SimState:
        """Advance Kinematic Bicycle Model by `dt` seconds given Wheel% and Speed%."""
        dt_safe = max(1e-3, min(float(dt), 0.1))

        steer_norm = float(np.clip((wheel_pct - 50.0) / 50.0, -1.0, 1.0))
        target_steer = steer_norm * self.max_steer_rad
        max_delta_steer = math.radians(240.0) * dt_safe
        self.steer_rad += float(np.clip(target_steer - self.steer_rad, -max_delta_steer, max_delta_steer))

        target_speed = float(np.clip(speed_pct / 100.0, 0.0, 1.0)) * self.max_speed_mps
        self.speed_mps += (target_speed - self.speed_mps) * min(1.0, 8.0 * dt_safe)

        self.x_m += self.speed_mps * math.cos(self.yaw_rad) * dt_safe
        self.y_m += self.speed_mps * math.sin(self.yaw_rad) * dt_safe
        yaw_rate = (self.speed_mps / self.wheelbase_m) * math.tan(self.steer_rad)
        self.yaw_rad = (self.yaw_rad + yaw_rate * dt_safe) % (2.0 * math.pi)

        max_x_m = (self.MAT_W_PX - 20) / self.PX_PER_M
        max_y_m = (self.MAT_H_PX - 20) / self.PX_PER_M
        self.x_m = float(np.clip(self.x_m, 0.1, max_x_m))
        self.y_m = float(np.clip(self.y_m, 0.1, max_y_m))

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
        """Render an 848x478 2.5D ground-level FPV camera view with subtle front-bumper HUD."""
        cx = self.x_m * self.PX_PER_M
        cy = self.y_m * self.PX_PER_M
        fx = math.cos(self.yaw_rad)
        fy = math.sin(self.yaw_rad)
        rx = -fy
        ry = fx

        near_d = 28.0
        far_d = 250.0
        near_hw = 105.0
        far_hw = 225.0

        src_mat = np.float32([
            [cx + far_d * fx - far_hw * rx, cy + far_d * fy - far_hw * ry],
            [cx + far_d * fx + far_hw * rx, cy + far_d * fy + far_hw * ry],
            [cx + near_d * fx + near_hw * rx, cy + near_d * fy + near_hw * ry],
            [cx + near_d * fx - near_hw * rx, cy + near_d * fy - near_hw * ry],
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
            borderValue=(76, 114, 72),
        )

        # Warm daylight studio horizon above horizon_y (isolated by ROI)
        frame[:horizon_y, :] = (205, 198, 188)
        cv2.rectangle(frame, (0, int(horizon_y * 0.62)), (self.FPV_W, horizon_y), (145, 136, 124), -1)
        cv2.line(frame, (0, horizon_y), (self.FPV_W, horizon_y), (95, 92, 86), 2)

        # Subtle RC car front bumper / hood silhouette at bottom 16 px (safe for lane detection)
        bumper = np.array([
            [int(self.FPV_W * 0.30), self.FPV_H],
            [int(self.FPV_W * 0.36), self.FPV_H - 14],
            [int(self.FPV_W * 0.64), self.FPV_H - 14],
            [int(self.FPV_W * 0.70), self.FPV_H],
        ], dtype=np.int32)
        cv2.fillPoly(frame, [bumper], (32, 34, 40))
        cv2.polylines(frame, [bumper], isClosed=False, color=(216, 78, 29), thickness=2, lineType=cv2.LINE_AA)

        return frame

    def render_minimap(self) -> np.ndarray:
        """Render the top-down mini-map with an RC car sprite featuring turning front wheels."""
        mini = self._minimap_base.copy()
        sx = self.MINIMAP_W / float(self.MAT_W_PX)
        sy = self.MINIMAP_H / float(self.MAT_H_PX)

        cx = self.x_m * self.PX_PER_M * sx
        cy = self.y_m * self.PX_PER_M * sy
        cos_y = math.cos(self.yaw_rad)
        sin_y = math.sin(self.yaw_rad)

        def to_world(lx: float, ly: float) -> tuple[int, int]:
            return (
                int(round(cx + lx * cos_y - ly * sin_y)),
                int(round(cy + lx * sin_y + ly * cos_y)),
            )

        # Draw 4 wheels (front two rotate with self.steer_rad)
        wheel_positions = [(-7.0, -5.5, 0.0), (-7.0, 5.5, 0.0), (6.5, -5.5, self.steer_rad), (6.5, 5.5, self.steer_rad)]
        for wx, wy, w_ang in wheel_positions:
            w_cos = math.cos(self.yaw_rad + w_ang)
            w_sin = math.sin(self.yaw_rad + w_ang)
            wcx = cx + wx * cos_y - wy * sin_y
            wcy = cy + wx * sin_y + wy * cos_y
            p_a = (int(round(wcx - 3.0 * w_cos)), int(round(wcy - 3.0 * w_sin)))
            p_b = (int(round(wcx + 3.0 * w_cos)), int(round(wcy + 3.0 * w_sin)))
            cv2.line(mini, p_a, p_b, (20, 20, 22), 3, lineType=cv2.LINE_AA)

        # Car chassis body (cobalt blue BGR) & windshield
        body_pts = np.array([
            to_world(10.0, -4.2),
            to_world(10.0, 4.2),
            to_world(-10.0, 4.8),
            to_world(-10.0, -4.8),
        ], dtype=np.int32)
        cv2.fillPoly(mini, [body_pts], (216, 78, 29))
        cv2.polylines(mini, [body_pts], isClosed=True, color=(250, 250, 250), thickness=1, lineType=cv2.LINE_AA)

        windshield = np.array([
            to_world(5.0, -3.0),
            to_world(5.0, 3.0),
            to_world(0.0, 3.4),
            to_world(0.0, -3.4),
        ], dtype=np.int32)
        cv2.fillPoly(mini, [windshield], (40, 44, 52))

        label = f"Layout: {self.layout} | Lap {self.lap_count}"
        cv2.putText(mini, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(mini, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (250, 250, 250), 1, cv2.LINE_AA)
        return mini
