"""Custom 2.5D Kinematic FPV Track Simulator with Official Mat & 3 selectable layouts.

Features:
- Kinematic Bicycle Model parameterized for a 1:24 RC car.
- Default `official_mat` layout reconstructing the vertical rectangular racing mat:
  Left Main Straight (Northbound) with checkered Start/Finish -> Top-Right Hook
  & Hairpin -> Upper-Middle Straight (yellow markings) -> Central Tight S-Bend ->
  Lower Parking Apron (`P`) & East Waterway Straight -> Bottom Straight.
- Rich top-down mini-map with infield islands, trees, tire barriers, `P` parking bay,
  east waterway, turning-wheel RC car sprite, and lookahead target indicator.
- Rich 2.5D perspective FPV camera feed with subtle front-bumper HUD.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Literal
import cv2
import numpy as np

logger = logging.getLogger(__name__)


TrackLayout = Literal["official_mat", "hairpins", "chicane", "parallel_lanes"]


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
    curb_violation: bool = False


def _catmull_rom_closed(waypoints: np.ndarray, samples_per_seg: int = 44) -> np.ndarray:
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

    MAT_W_PX = 1050
    MAT_H_PX = 1400
    PX_PER_M = 200.0  # 1 px = 5 mm -> 5.25m x 7.0m vertical rectangular mat
    TRACK_HALF_WIDTH_PX = 54
    FPV_W = 848
    FPV_H = 478
    MINIMAP_W = 285
    MINIMAP_H = 380

    def __init__(
        self,
        layout: str = "official_mat",
        wheelbase_m: float = 0.11,
        surface_theme: str = "asphalt",
        real_car_stress: bool = False,
    ) -> None:
        self.wheelbase_m = wheelbase_m
        # Calibrated for simulator mat hairpins
        self.max_steer_rad = math.radians(48.0)
        self.max_speed_mps = 1.65
        self.surface_theme: str = surface_theme if surface_theme in ("asphalt", "poster_board") else "asphalt"
        self.real_car_stress: bool = bool(real_car_stress)
        self._stress_delay_frames: int = 5  # ~167 ms @ 30fps (S13b measured 168ms!)
        self._stress_trim_bias_pct: float = -8.0
        self._cmd_delay_q: deque[tuple[float, float]] = deque([(50.0, 0.0)] * self._stress_delay_frames, maxlen=self._stress_delay_frames)
        self._frame_counter: int = 0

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
        self.curb_violation = False
        self.curb_violation_count = 0
        self.lateral_distance_m = 0.0
        self.respawn_count = 0
        self.wrong_way_count = 0
        self.penalty_time_s = 0.0
        self._stall_timer_s = 0.0
        self._wrong_way_frames = 0
        self._frame_counter = 0
        self._cmd_delay_q = deque([(50.0, 0.0)] * self._stress_delay_frames, maxlen=self._stress_delay_frames)

        self.set_layout(layout)

    @staticmethod
    def available_layouts() -> list[str]:
        return ["official_mat", "hairpins", "chicane", "parallel_lanes"]

    def set_real_car_stress(self, enabled: bool) -> None:
        """Toggle S13b Real-Car Stress Profile (168ms latency, -8% trim bias, purple LED glow)."""
        self.real_car_stress = bool(enabled)
        self._cmd_delay_q = deque([(50.0, 0.0)] * self._stress_delay_frames, maxlen=self._stress_delay_frames)

    @property
    def lap_progress(self) -> float:
        """Current normalized progress [0.0, 1.0) along the active track centerline."""
        n = len(self._centerline_px)
        return (self._last_idx / float(n)) if n > 0 else 0.0

    def set_surface_theme(self, theme: str) -> None:
        """Switch track visual theme (`asphalt` or `poster_board`) and re-render mat if changed."""
        norm_theme = theme if theme in ("asphalt", "poster_board") else "asphalt"
        if norm_theme != self.surface_theme:
            self.surface_theme = norm_theme
            self._render_mat()

    def set_layout(self, layout: str) -> None:
        """Switch track layout (`official_mat`, `hairpins`, `chicane`) and reset pose."""
        if layout == "standard":
            layout = "official_mat"
        if layout not in ("official_mat", "hairpins", "chicane", "parallel_lanes"):
            layout = "official_mat"
        self.layout = layout  # type: ignore[assignment]
        self._centerline_px = self._generate_track_centerline(self.layout)
        self._render_mat()
        self.reset()

    def reset(self) -> None:
        """Reset vehicle to Start/Finish line facing Northbound along Left Main Straight."""
        p0 = self._centerline_px[0]
        p1 = self._centerline_px[4]
        self.x_m = float(p0[0] / self.PX_PER_M)
        self.y_m = float(p0[1] / self.PX_PER_M)
        self.yaw_rad = math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0]))
        self.speed_mps = 0.0
        self.steer_rad = 0.0
        self.lap_count = 0
        self._last_idx = 0
        self._passed_halfway = False
        self.off_track = False
        self.curb_violation = False
        self.curb_violation_count = 0
        self.lateral_distance_m = 0.0
        self.respawn_count = 0
        self.wrong_way_count = 0
        self.penalty_time_s = 0.0
        self._stall_timer_s = 0.0
        self._wrong_way_frames = 0
        self._frame_counter = 0
        self._cmd_delay_q = deque([(50.0, 0.0)] * self._stress_delay_frames, maxlen=self._stress_delay_frames)

    def _generate_track_centerline(self, layout: TrackLayout) -> np.ndarray:
        """Generate a smooth, closed 2D track centerline in pixel coordinates."""
        if layout == "official_mat":
            # Exact clockwise loop on vertical rectangular mat:
            # 1. Left Main Straight (Northbound through Start/Finish at y~680)
            # 2. Top-Right Hook & 180-deg Hairpin into Upper-Middle Straight
            # 3. Central Tight S-Bend around infield islands
            # 4. Lower Parking Apron (`P`) & East Waterway Straight -> Bottom Straight
            waypoints = np.float32([
                [160, 740],   # Start/Finish on Left Main Straight (heading North / -y)
                [160, 500],   # Northbound upper straight
                [160, 250],   # Approaching top-left corner
                [215, 145],   # Top-left 90-deg right turn
                [460, 145],   # Top straight eastbound
                [765, 145],   # Approaching top-right corner
                [885, 195],   # Top-right 90-deg right turn southbound
                [905, 320],   # Short eastbound-to-southbound hook
                [830, 425],   # Smooth 180-deg hairpin westbound
                [530, 435],   # Upper-middle horizontal straight (yellow stripes)
                [370, 465],   # Curve southbound into central S-bend
                [355, 575],   # Central S-bend entry
                [465, 645],   # Central S-bend eastbound
                [700, 665],   # Central S-bend east apex
                [730, 775],   # Central S-bend southbound return
                [580, 825],   # Westbound around infield island
                [405, 860],   # Curve southbound past island
                [395, 975],   # Turn eastbound above parking zone
                [530, 1020],  # Straight above lower infield
                [765, 1035],  # Around gray diagonal `P` Parking Zone
                [865, 1135],  # East Waterway straight (southbound)
                [855, 1265],  # Bottom-right 90-deg right turn
                [650, 1295],  # Bottom straight westbound
                [300, 1295],  # Bottom straight approach
                [175, 1235],  # Bottom-left 90-deg right turn northbound
                [160, 1030],  # Rejoining Left Main Straight
            ])
            return _catmull_rom_closed(waypoints, samples_per_seg=36)

        if layout == "parallel_lanes":
            # Tight multi-lane switchback where adjacent parallel lanes appear side-by-side in FPV!
            waypoints = np.float32([
                [170, 1180],
                [170, 700],
                [170, 220],
                [295, 140],
                [420, 220],
                [420, 700],
                [420, 1120],
                [545, 1210],
                [670, 1120],
                [670, 680],
                [670, 230],
                [795, 145],
                [900, 240],
                [900, 750],
                [885, 1230],
                [530, 1295],
                [240, 1280],
            ])
            return _catmull_rom_closed(waypoints, samples_per_seg=34)

        n_pts = 720
        t = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        cx = self.MAT_W_PX * 0.5
        cy = self.MAT_H_PX * 0.5

        if layout == "hairpins":
            rx = self.MAT_W_PX * 0.29
            ry = self.MAT_H_PX * 0.31
            xs = cx + rx * np.cos(t) + 70.0 * np.cos(3.0 * t) - 25.0 * np.sin(2.0 * t)
            ys = cy + ry * np.sin(t) - 85.0 * np.sin(3.0 * t) + 30.0 * np.cos(2.0 * t)
        else:  # chicane
            rx = self.MAT_W_PX * 0.35
            ry = self.MAT_H_PX * 0.34
            xs = cx + rx * np.cos(t) + 60.0 * np.sin(4.0 * t)
            ys = cy + ry * np.sin(t) + 115.0 * np.sin(2.0 * t)

        xs = np.clip(xs, 125.0, self.MAT_W_PX - 125.0)
        ys = np.clip(ys, 125.0, self.MAT_H_PX - 125.0)
        return np.stack([xs, ys], axis=1).astype(np.float32)

    def _draw_mat_details(self, mat: np.ndarray) -> None:
        """Add official mat infield features: waterway, parking bay, yellow stripes, trees, barriers."""
        # Far-right blue water channel (East Waterway) with muted bank border
        cv2.rectangle(mat, (self.MAT_W_PX - 70, 0), (self.MAT_W_PX, self.MAT_H_PX), (175, 125, 55), -1)
        cv2.line(mat, (self.MAT_W_PX - 70, 0), (self.MAT_W_PX - 70, self.MAT_H_PX), (115, 125, 105), 3)
        for wy in range(40, self.MAT_H_PX, 70):
            cv2.line(mat, (self.MAT_W_PX - 60, wy), (self.MAT_W_PX - 24, wy + 24), (215, 165, 95), 2, cv2.LINE_AA)

        # Diagonal gray Parking Zone (`P`) on lower-right infield
        park_pts = np.array([[565, 1095], [755, 1095], [735, 1220], [545, 1220]], dtype=np.int32)
        cv2.fillPoly(mat, [park_pts], (128, 128, 134))
        cv2.polylines(mat, [park_pts], isClosed=True, color=(238, 238, 238), thickness=4, lineType=cv2.LINE_AA)
        for slot_x in (610, 665):
            cv2.line(mat, (slot_x, 1105), (slot_x - 12, 1212), (235, 235, 235), 3, lineType=cv2.LINE_AA)
        cv2.putText(mat, "P", (692, 1175), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 245, 245), 4, cv2.LINE_AA)

        # Decorative green & orange infield trees + tire barriers on infield islands
        trees = [
            (315, 285, 26, (52, 132, 62)),
            (545, 285, 22, (42, 115, 210)),  # orange-amber autumn tree (BGR)
            (635, 290, 24, (52, 132, 62)),
            (535, 535, 24, (52, 132, 62)),
            (565, 730, 22, (42, 115, 210)),
            (295, 1135, 26, (52, 132, 62)),
            (385, 1165, 20, (42, 115, 210)),
        ]
        for tx, ty, tr, tcol in trees:
            cv2.circle(mat, (tx + 4, ty + 4), tr, (52, 78, 48), -1, lineType=cv2.LINE_AA)
            cv2.circle(mat, (tx, ty), tr, tcol, -1, lineType=cv2.LINE_AA)
            cv2.circle(mat, (tx - 5, ty - 5), tr // 3, (95, 165, 95), -1, lineType=cv2.LINE_AA)

        # Tire barriers along hairpins / islands
        for bx, by in ((755, 310), (775, 330), (630, 540), (655, 540), (265, 900), (265, 930)):
            cv2.circle(mat, (bx, by), 11, (32, 32, 35), -1, lineType=cv2.LINE_AA)
            cv2.circle(mat, (bx, by), 5, (215, 215, 215), 2, lineType=cv2.LINE_AA)

    def _render_mat(self) -> None:
        """Pre-render the 2D racing mat, or load custom `data/track_map.png` if provided."""
        custom_map = Path("data/track_map.png")
        if self.layout == "official_mat" and custom_map.exists():
            loaded = cv2.imread(str(custom_map))
            if loaded is not None:
                self._mat_img = cv2.resize(loaded, (self.MAT_W_PX, self.MAT_H_PX), interpolation=cv2.INTER_AREA)
                self._minimap_base = cv2.resize(self._mat_img, (self.MINIMAP_W, self.MINIMAP_H), interpolation=cv2.INTER_AREA)
                return

        # 1. Surface theme: light pink poster board ("poster_board") vs sage-green + dark asphalt ("asphalt")
        mat = np.zeros((self.MAT_H_PX, self.MAT_W_PX, 3), dtype=np.uint8)
        rng = np.random.default_rng(42)
        pts = self._centerline_px.astype(np.int32)
        n = len(pts)

        if self.surface_theme == "poster_board":
            # Light pink poster board ("פלקט") with subtle paper grain + black marker lines
            mat[:, :] = (194, 182, 232)
            paper_noise = rng.integers(-5, 6, size=(self.MAT_H_PX, self.MAT_W_PX, 1), dtype=np.int16)
            mat = np.clip(mat.astype(np.int16) + paper_noise, 0, 255).astype(np.uint8)

            # Black marker outer track borders + pink interior roadbed
            cv2.polylines(
                mat,
                [pts.reshape(-1, 1, 2)],
                isClosed=True,
                color=(34, 34, 38),
                thickness=self.TRACK_HALF_WIDTH_PX * 2 + 12,
                lineType=cv2.LINE_AA,
            )
            cv2.polylines(
                mat,
                [pts.reshape(-1, 1, 2)],
                isClosed=True,
                color=(194, 182, 232),
                thickness=self.TRACK_HALF_WIDTH_PX * 2 - 4,
                lineType=cv2.LINE_AA,
            )

            # Dashed black marker centerline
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
                        (20, 20, 24),
                        6,
                        lineType=cv2.LINE_AA,
                    )
        else:
            # Sleek indoor motorsport test circuit: textured dark-slate concrete apron + grid
            mat[:, :] = (58, 62, 68)
            for gx in range(0, self.MAT_W_PX, 70):
                cv2.line(mat, (gx, 0), (gx, self.MAT_H_PX), (64, 68, 75), 1)
            for gy in range(0, self.MAT_H_PX, 70):
                cv2.line(mat, (0, gy), (self.MAT_W_PX, gy), (64, 68, 75), 1)

            floor_noise = rng.integers(-5, 6, size=(self.MAT_H_PX, self.MAT_W_PX, 1), dtype=np.int16)
            mat = np.clip(mat.astype(np.int16) + floor_noise, 0, 255).astype(np.uint8)

            # 2. Muted motorsport rumble curbs along track border
            curb_thickness = self.TRACK_HALF_WIDTH_PX * 2 + 20
            seg_len = 9
            for i in range(0, n, seg_len):
                j = (i + seg_len) % n
                is_red = (i // seg_len) % 2 == 0
                color = (42, 42, 165) if is_red else (224, 226, 230)
                cv2.line(mat, tuple(pts[i]), tuple(pts[j]), color, curb_thickness, lineType=cv2.LINE_AA)

            # 3. Realistic textured charcoal asphalt track surface
            cv2.polylines(
                mat,
                [pts.reshape(-1, 1, 2)],
                isClosed=True,
                color=(36, 38, 42),
                thickness=self.TRACK_HALF_WIDTH_PX * 2,
                lineType=cv2.LINE_AA,
            )

            # 4. Dashed white centerline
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

        # 6. Checkered Start/Finish line at pts[0]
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

        if self.real_car_stress:
            eff_wheel, eff_speed = self._cmd_delay_q[0]
            self._cmd_delay_q.append((float(wheel_pct), float(speed_pct)))
            # Mechanical trim bias + motor stiction below 18%
            wheel_pct = float(np.clip(eff_wheel + self._stress_trim_bias_pct, 0.0, 100.0))
            speed_pct = 0.0 if eff_speed < 18.0 else eff_speed

        steer_norm = float(np.clip((wheel_pct - 50.0) / 50.0, -1.0, 1.0))
        target_steer = steer_norm * self.max_steer_rad
        # Smooth steering servo lag + rate limit matched to physical 1:64 RC car
        self.steer_rad += (target_steer - self.steer_rad) * min(1.0, 10.0 * dt_safe)

        target_speed = float(np.clip(speed_pct / 100.0, 0.0, 1.0)) * self.max_speed_mps
        self.speed_mps += (target_speed - self.speed_mps) * min(1.0, 8.0 * dt_safe)

        self.x_m += self.speed_mps * math.cos(self.yaw_rad) * dt_safe
        self.y_m += self.speed_mps * math.sin(self.yaw_rad) * dt_safe
        yaw_rate = (self.speed_mps / self.wheelbase_m) * math.tan(self.steer_rad)
        self.yaw_rad = (self.yaw_rad + yaw_rate * dt_safe) % (2.0 * math.pi)

        max_x_m = (self.MAT_W_PX - 20) / self.PX_PER_M
        max_y_m = (self.MAT_H_PX - 20) / self.PX_PER_M
        out_of_bounds = (
            self.x_m < 0.08
            or self.x_m > max_x_m
            or self.y_m < 0.08
            or self.y_m > max_y_m
        )
        self.x_m = float(np.clip(self.x_m, 0.1, max_x_m))
        self.y_m = float(np.clip(self.y_m, 0.1, max_y_m))

        car_px = np.array([self.x_m * self.PX_PER_M, self.y_m * self.PX_PER_M], dtype=np.float32)
        dists = np.linalg.norm(self._centerline_px - car_px, axis=1)
        nearest_idx = int(np.argmin(dists))
        min_dist_px = float(dists[nearest_idx])

        self.lateral_distance_m = min_dist_px / self.PX_PER_M
        self.curb_violation = min_dist_px > (self.TRACK_HALF_WIDTH_PX - 8)
        if self.curb_violation:
            self.curb_violation_count += 1
        self.off_track = min_dist_px > (self.TRACK_HALF_WIDTH_PX + 12)

        # Wrong-way guard: dot product between car forward vector and track tangent
        n_pts = len(self._centerline_px)
        p_cur = self._centerline_px[nearest_idx]
        p_fwd_t = self._centerline_px[(nearest_idx + 1) % n_pts]
        tx = float(p_fwd_t[0] - p_cur[0])
        ty = float(p_fwd_t[1] - p_cur[1])
        t_norm = math.hypot(tx, ty) + 1e-6
        dot_fwd = math.cos(self.yaw_rad) * (tx / t_norm) + math.sin(self.yaw_rad) * (ty / t_norm)
        if dot_fwd < -0.25:
            self._wrong_way_frames += 1
        else:
            self._wrong_way_frames = 0
        wrong_way_triggered = self._wrong_way_frames > 15

        # Anti-spinout / loop-stall guard (> 2.5s off-track or stuck in max-steer loop)
        if self.off_track or (abs(steer_norm) >= 0.92 and nearest_idx == self._last_idx):
            self._stall_timer_s += dt_safe
        else:
            self._stall_timer_s = max(0.0, self._stall_timer_s - dt_safe * 0.5)

        if out_of_bounds or self._stall_timer_s >= 2.5 or wrong_way_triggered:
            wp_i = nearest_idx % n_pts
            p_i = self._centerline_px[wp_i]
            p_next = self._centerline_px[(wp_i + 1) % n_pts]
            self.x_m = float(p_i[0] / self.PX_PER_M)
            self.y_m = float(p_i[1] / self.PX_PER_M)
            self.yaw_rad = math.atan2(float(p_next[1] - p_i[1]), float(p_next[0] - p_i[0]))
            self.steer_rad = 0.0
            self.speed_mps = min(self.speed_mps, 0.8)
            self._stall_timer_s = 0.0
            self._wrong_way_frames = 0
            self.off_track = False
            self.lateral_distance_m = 0.0
            nearest_idx = wp_i
            self.respawn_count += 1
            if wrong_way_triggered:
                self.wrong_way_count += 1
            self.penalty_time_s += 2.0
            logger.warning(
                "Sim forward-aligned respawn #%d on %s (out_of_bounds=%s, wrong_way=%s) -> +2.0s penalty",
                self.respawn_count,
                self.layout,
                out_of_bounds,
                wrong_way_triggered,
            )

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
            curb_violation=self.curb_violation,
        )

    def render_fpv_frame(self) -> np.ndarray:
        """Render an 848x478 2.5D ground-level FPV camera view with subtle front-bumper HUD."""
        cx = self.x_m * self.PX_PER_M
        cy = self.y_m * self.PX_PER_M
        fx = math.cos(self.yaw_rad)
        fy = math.sin(self.yaw_rad)
        rx = -fy
        ry = fx

        near_d = 26.0
        far_d = 180.0
        near_hw = 100.0
        far_hw = 190.0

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
        border_col = (194, 182, 232) if self.surface_theme == "poster_board" else (58, 62, 68)
        frame = cv2.warpPerspective(
            self._mat_img,
            m,
            (self.FPV_W, self.FPV_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_col,
        )

        # Realistic lab/studio room horizon with vertical wall gradient & subtle baseboard
        sky_grad = np.linspace(214, 178, horizon_y, dtype=np.uint8)[:, None, None]
        frame[:horizon_y, :] = np.broadcast_to(
            np.concatenate([sky_grad, sky_grad - 4, sky_grad - 10], axis=2),
            (horizon_y, self.FPV_W, 3),
        )
        base_top = int(horizon_y * 0.80)
        frame[base_top:horizon_y, :] = (118, 114, 108)
        cv2.line(frame, (0, horizon_y), (self.FPV_W, horizon_y), (72, 70, 68), 2)

        # Subtle wide-angle optical vignette + realistic RC front splitter silhouette
        y_idx = np.linspace(-1.0, 1.0, self.FPV_H, dtype=np.float32)[:, None]
        x_idx = np.linspace(-1.0, 1.0, self.FPV_W, dtype=np.float32)[None, :]
        vig = 1.0 - 0.14 * (x_idx * x_idx + 0.55 * y_idx * y_idx)
        frame = np.clip(frame.astype(np.float32) * vig[:, :, None], 0, 255).astype(np.uint8)

        bumper = np.array([
            [int(self.FPV_W * 0.32), self.FPV_H],
            [int(self.FPV_W * 0.37), self.FPV_H - 10],
            [int(self.FPV_W * 0.63), self.FPV_H - 10],
            [int(self.FPV_W * 0.68), self.FPV_H],
        ], dtype=np.int32)
        cv2.fillPoly(frame, [bumper], (24, 26, 32))
        cv2.polylines(frame, [bumper], isClosed=False, color=(64, 72, 86), thickness=1, lineType=cv2.LINE_AA)

        # S13b Real-Car Stress visual artifacts: bottom-10% purple LED glow
        if self.real_car_stress:
            self._frame_counter += 1
            led_h = int(self.FPV_H * 0.11)
            grad = np.linspace(0.0, 1.0, led_h, dtype=np.float32)[:, None, None]
            purple_tint = np.array([[[42.0, 10.0, 36.0]]], dtype=np.float32) * grad
            bot = frame[self.FPV_H - led_h :, :, :].astype(np.float32) + purple_tint
            frame[self.FPV_H - led_h :, :, :] = np.clip(bot, 0, 255).astype(np.uint8)

        return frame

    def render_minimap(self) -> np.ndarray:
        """Render the top-down mini-map with RC car sprite, turning wheels, and lookahead dot."""
        # Clean dark telemetry backdrop with subtle track outline for modern F1-style mini-map
        mini = cv2.addWeighted(self._minimap_base, 0.42, np.full_like(self._minimap_base, (26, 20, 14)), 0.58, 0.0)
        sx = self.MINIMAP_W / float(self.MAT_W_PX)
        sy = self.MINIMAP_H / float(self.MAT_H_PX)

        n_pts = len(self._centerline_px)
        if n_pts > 0:
            track_pts = np.stack(
                [self._centerline_px[:, 0] * sx, self._centerline_px[:, 1] * sy], axis=1
            ).astype(np.int32)
            cv2.polylines(mini, [track_pts], isClosed=True, color=(82, 92, 110), thickness=7, lineType=cv2.LINE_AA)
            cv2.polylines(mini, [track_pts], isClosed=True, color=(190, 205, 225), thickness=1, lineType=cv2.LINE_AA)
            # Lookahead target indicator ~18 waypoints ahead along centerline
            la_pt = self._centerline_px[(self._last_idx + 18) % n_pts]
            lx = int(round(la_pt[0] * sx))
            ly = int(round(la_pt[1] * sy))
            cv2.circle(mini, (lx, ly), 5, (0, 220, 255), 2, lineType=cv2.LINE_AA)

        cx = self.x_m * self.PX_PER_M * sx
        cy = self.y_m * self.PX_PER_M * sy
        cos_y = math.cos(self.yaw_rad)
        sin_y = math.sin(self.yaw_rad)

        def to_world(lx: float, ly: float) -> tuple[int, int]:
            return (
                int(round(cx + lx * cos_y - ly * sin_y)),
                int(round(cy + lx * sin_y + ly * cos_y)),
            )

        # 4 wheels (front two rotate with self.steer_rad)
        wheel_positions = [(-7.0, -5.5, 0.0), (-7.0, 5.5, 0.0), (6.5, -5.5, self.steer_rad), (6.5, 5.5, self.steer_rad)]
        for wx, wy, w_ang in wheel_positions:
            w_cos = math.cos(self.yaw_rad + w_ang)
            w_sin = math.sin(self.yaw_rad + w_ang)
            wcx = cx + wx * cos_y - wy * sin_y
            wcy = cy + wx * sin_y + wy * cos_y
            p_a = (int(round(wcx - 3.0 * w_cos)), int(round(wcy - 3.0 * w_sin)))
            p_b = (int(round(wcx + 3.0 * w_cos)), int(round(wcy + 3.0 * w_sin)))
            cv2.line(mini, p_a, p_b, (20, 20, 22), 3, lineType=cv2.LINE_AA)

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

        label = f"{self.layout} | Lap {self.lap_count}"
        cv2.putText(mini, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(mini, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (250, 250, 250), 1, cv2.LINE_AA)
        return mini
