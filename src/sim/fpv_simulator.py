"""True 1:64 Metric Digital Twin FPV Track Simulator (S13b Calibrated Optics & Physics).

Exact 1:1 physical alignment with the real 1:64 Tech FPV Car:
- Vehicle: wheelbase=0.044 m, car_width=0.030 m, max_steer=19.0 deg (R_min=0.128 m), max_speed=0.85 m/s.
- Camera: height=0.032 m, x_from_rear=0.036 m, pitch=+2.4 deg, horizon=0.534*H,
  calibrated pinhole + barrel distortion (k1=-0.18, HFOV ~95 deg pinhole / ~113 deg real).
- Physics: asymmetric acceleration vs coasting deceleration, steering servo lag + rate limit,
  high-speed tire understeer, motor stiction, and configurable Domain Randomization
  (variable transport latency + jitter, mechanical trim bias, battery scale, purple LED glow,
  overhead specular glare, cast shadows, and tiled room floor around poster boards).
- Layouts: `official_mat`, `pink_poster_real`, `white_poster_real`, `parallel_lanes`
  (plus backward-compatible `hairpins` and `chicane`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
from typing import Literal
import cv2
import numpy as np

from src.core.config import CameraSpec, VehicleSpec

logger = logging.getLogger(__name__)

TrackLayout = Literal[
    "official_mat",
    "pink_poster_real",
    "white_poster_real",
    "parallel_lanes",
    "hairpins",
    "chicane",
]


@dataclass
class SimDomainParams:
    """Domain Randomization & Real-Car Stress parameters for Sim-to-Real testing & CMA-ES."""

    latency_s: float = 0.0
    latency_jitter_s: float = 0.0
    trim_bias_pct: float = 0.0
    steer_asym_scale: float = 1.0
    stiction_min_pct: float = 0.0
    battery_speed_scale: float = 1.0
    accel_mps2: float = 2.4
    coast_decel_mps2: float = 0.85
    understeer_factor: float = 0.08
    purple_led_strength: float = 0.0
    glare_strength: float = 0.0
    shadow_strength: float = 0.0
    brightness_scale: float = 1.0
    color_temp_shift: float = 0.0
    clutter_enabled: bool = True
    noise_sigma: float = 0.0

    @classmethod
    def real_car_stress(cls) -> SimDomainParams:
        """Verified S13b real-car classroom stress profile (168ms lag, -8% trim, shadows, glare, dim room, clutter)."""
        return cls(
            latency_s=0.168,
            latency_jitter_s=0.014,
            trim_bias_pct=-8.0,
            steer_asym_scale=1.0,
            stiction_min_pct=18.0,
            battery_speed_scale=1.0,
            accel_mps2=2.2,
            coast_decel_mps2=0.85,
            understeer_factor=0.10,
            purple_led_strength=1.0,
            glare_strength=0.45,
            shadow_strength=0.42,
            brightness_scale=0.86,
            color_temp_shift=-6.0,
            clutter_enabled=True,
            noise_sigma=2.5,
        )


@dataclass
class SimState:
    """Current vehicle pose and race state in the 1:64 Digital Twin."""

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


def _smooth_closed_curve(pts: np.ndarray, passes: int = 16, min_radius_px: float = 124.0) -> np.ndarray:
    """Smooth spline cusps until every bend honors physical 1:64 minimum turn radius (>= 11.5 cm)."""
    cur = pts.astype(np.float64).copy()
    for _ in range(passes):
        cur = 0.25 * np.roll(cur, -1, axis=0) + 0.50 * cur + 0.25 * np.roll(cur, 1, axis=0)
    # Local curvature-clamping relaxation: only relax vertices tighter than min_radius_px
    max_k = 1.0 / max(20.0, float(min_radius_px))
    span = 6  # ~18mm chord span for clean curvature estimate
    for _ in range(2200):
        p_prev = np.roll(cur, span, axis=0)
        p_next = np.roll(cur, -span, axis=0)
        v1 = cur - p_prev
        v2 = p_next - cur
        v3 = p_next - p_prev
        a = np.linalg.norm(v1, axis=1)
        b = np.linalg.norm(v2, axis=1)
        c = np.linalg.norm(v3, axis=1)
        area2 = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
        k = (2.0 * area2) / np.maximum(a * b * c, 1e-6)
        too_tight = k > max_k
        if not np.any(too_tight):
            break
        # Dilate mask slightly for smooth C1 transition
        relax = (
            too_tight
            | np.roll(too_tight, 1) | np.roll(too_tight, -1)
            | np.roll(too_tight, 2) | np.roll(too_tight, -2)
            | np.roll(too_tight, 3) | np.roll(too_tight, -3)
        )
        nbr = 0.5 * (np.roll(cur, 1, axis=0) + np.roll(cur, -1, axis=0))
        cur[relax] = 0.65 * cur[relax] + 0.35 * nbr[relax]
    return cur.astype(np.float32)


def _resample_uniform(pts: np.ndarray, step_px: float = 3.0) -> np.ndarray:
    """Resample closed 2D polyline to uniform arc-length spacing for crisp dashes & curbs."""
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    segs = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(s[-1])
    n_out = max(120, int(round(total / max(0.5, step_px))))
    s_uni = np.linspace(0.0, total, n_out, endpoint=False, dtype=np.float32)
    xs = np.interp(s_uni, s, closed[:, 0])
    ys = np.interp(s_uni, s, closed[:, 1])
    return np.stack([xs, ys], axis=1).astype(np.float32)


class FPVSimulator:
    """Exact 1:64 Metric Digital Twin with calibrated pinhole+barrel FPV camera & mini-map."""

    MAT_W_PX = 1280
    MAT_H_PX = 1640
    PX_PER_M = 1000.0  # 1 px = 1.0 mm -> 1.28 m x 1.64 m metric world!
    TRACK_HALF_WIDTH_PX = 60  # 12.0 cm track width (real S13b range: 9-15 cm!)
    FPV_W = 640
    FPV_H = 360
    MINIMAP_W = 285
    MINIMAP_H = 365

    # Class-level cache for precomputed pinhole+barrel ground-plane ray tables
    _RAY_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]] = {}

    def __init__(
        self,
        layout: str = "official_mat",
        wheelbase_m: float | None = None,
        surface_theme: str = "asphalt",
        real_car_stress: bool = False,
        domain: SimDomainParams | None = None,
        seed: int = 42,
    ) -> None:
        self.vehicle = VehicleSpec()
        self.camera = CameraSpec()
        self.wheelbase_m: float = float(wheelbase_m) if wheelbase_m is not None else self.vehicle.wheelbase_m
        self.car_width_m: float = self.vehicle.car_width_m
        self.max_steer_rad: float = self.vehicle.max_steer_rad
        self.max_speed_mps: float = self.vehicle.max_speed_mps

        self.surface_theme: str = surface_theme if surface_theme in ("asphalt", "poster_board") else "asphalt"
        self.real_car_stress: bool = bool(real_car_stress)
        self.domain: SimDomainParams = domain if domain is not None else (
            SimDomainParams.real_car_stress() if self.real_car_stress else SimDomainParams()
        )
        self._rng = np.random.default_rng(seed)

        # Command delay buffer storing (timestamp_s, wheel_pct, speed_pct)
        self._sim_time_s: float = 0.0
        self._cmd_q: deque[tuple[float, float, float]] = deque(maxlen=64)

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

        self.set_layout(layout)

    @staticmethod
    def available_layouts() -> list[str]:
        return [
            "official_mat",
            "pink_poster_real",
            "white_poster_real",
            "parallel_lanes",
            "hairpins",
            "chicane",
        ]

    @property
    def track_width_m(self) -> float:
        return (self.TRACK_HALF_WIDTH_PX * 2.0) / self.PX_PER_M

    @property
    def lap_progress(self) -> float:
        n = len(self._centerline_px)
        return (self._last_idx / float(n)) if n > 0 else 0.0

    def set_real_car_stress(self, enabled: bool) -> None:
        self.real_car_stress = bool(enabled)
        self.domain = SimDomainParams.real_car_stress() if self.real_car_stress else SimDomainParams()
        self._cmd_q.clear()
        self._render_mat()

    def set_domain_params(self, domain: SimDomainParams) -> None:
        self.domain = domain
        self.real_car_stress = domain.latency_s > 0.01 or domain.purple_led_strength > 0.0
        self._cmd_q.clear()
        self._render_mat()

    def set_surface_theme(self, theme: str) -> None:
        norm = theme if theme in ("asphalt", "poster_board") else "asphalt"
        if norm != self.surface_theme:
            self.surface_theme = norm
            self._render_mat()

    def set_layout(self, layout: str) -> None:
        if layout == "standard":
            layout = "official_mat"
        if layout not in self.available_layouts():
            layout = "official_mat"
        self.layout = layout  # type: ignore[assignment]
        if layout in ("pink_poster_real", "white_poster_real"):
            self.surface_theme = "poster_board"
        self._centerline_px = self._generate_track_centerline(self.layout)
        self._render_mat()
        self.reset()

    def reset(self, start_idx: int = 0) -> None:
        n = len(self._centerline_px)
        idx = int(start_idx) % max(1, n)
        p0 = self._centerline_px[idx]
        p1 = self._centerline_px[(idx + 4) % n]
        self.x_m = float(p0[0] / self.PX_PER_M)
        self.y_m = float(p0[1] / self.PX_PER_M)
        self.yaw_rad = math.atan2(float(p1[1] - p0[1]), float(p1[0] - p0[0]))
        self.speed_mps = 0.0
        self.steer_rad = 0.0
        self.lap_count = 0
        self._last_idx = idx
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
        self._sim_time_s = 0.0
        self._cmd_q.clear()

    def _generate_track_centerline(self, layout: TrackLayout) -> np.ndarray:
        """Generate smooth 1:64 metric closed track centerlines (1 px = 1 mm, R >= 11.5 cm, sep >= 15 cm)."""
        if layout == "pink_poster_real":
            # Exact replica of user's pink poster board (WhatsApp Image 2026-12-14):
            # Left northbound straight -> Top-left 90 -> Top eastbound -> Top-right 180 hairpin
            # -> Middle S-chicane southbound -> Bottom-right 180 hairpin -> Bottom westbound!
            wps = np.float32([
                [235, 1180],
                [235, 760],
                [235, 370],
                [360, 235],
                [640, 235],
                [905, 235],
                [1045, 365],
                [910, 505],
                [665, 515],
                [535, 645],
                [535, 865],
                [665, 995],
                [910, 1010],
                [1045, 1145],
                [910, 1290],
                [565, 1345],
                [350, 1320],
            ])
            raw = _resample_uniform(_catmull_rom_closed(wps, samples_per_seg=36), step_px=3.0)
            return _resample_uniform(_smooth_closed_curve(raw, passes=24), step_px=3.0)

        if layout == "white_poster_real":
            # Replica of white poster board (Dec 17 23:18 / 4.mp4-8.mp4):
            # Clean non-overlapping E-circuit with physically driveable R >= 12 cm bends & >= 18 cm lane separation!
            wps = np.float32([
                [235, 1180],
                [235, 720],
                [235, 360],
                [365, 225],
                [650, 225],
                [915, 230],
                [1050, 365],
                [915, 505],
                [665, 515],
                [530, 650],
                [665, 785],
                [915, 795],
                [1050, 935],
                [915, 1075],
                [680, 1090],
                [540, 1215],
                [460, 1345],
                [335, 1340],
            ])
            raw = _resample_uniform(_catmull_rom_closed(wps, samples_per_seg=34), step_px=3.0)
            return _resample_uniform(_smooth_closed_curve(raw, passes=24), step_px=3.0)

        if layout == "official_mat":
            # 1:64 metric scaling of the official racing mat with feasible R >= 12 cm & non-overlapping lanes
            wps = np.float32([
                [220, 1060],
                [220, 680],
                [220, 355],
                [355, 215],
                [640, 215],
                [925, 220],
                [1065, 355],
                [1045, 495],
                [895, 575],
                [625, 585],
                [485, 720],
                [625, 855],
                [895, 865],
                [1045, 1005],
                [915, 1145],
                [670, 1175],
                [540, 1320],
                [355, 1390],
                [225, 1270],
            ])
            raw = _resample_uniform(_catmull_rom_closed(wps, samples_per_seg=36), step_px=3.0)
            return _resample_uniform(_smooth_closed_curve(raw, passes=24), step_px=3.0)

        if layout == "parallel_lanes":
            # Tight switchback where adjacent parallel lanes appear side-by-side in FPV (>= 18 cm separation!)
            wps = np.float32([
                [205, 1280],
                [205, 800],
                [205, 360],
                [355, 215],
                [505, 360],
                [505, 780],
                [505, 1070],
                [650, 1215],
                [795, 1070],
                [795, 760],
                [795, 360],
                [940, 215],
                [1080, 360],
                [1080, 860],
                [1070, 1320],
                [920, 1455],
                [560, 1465],
                [330, 1440],
            ])
            raw = _resample_uniform(_catmull_rom_closed(wps, samples_per_seg=34), step_px=3.0)
            return _resample_uniform(_smooth_closed_curve(raw, passes=24), step_px=3.0)

        # Smooth parametric `hairpins` & `chicane` strictly honoring R_min >= 12.5 cm!
        n_pts = 720
        t = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        cx = self.MAT_W_PX * 0.5
        cy = self.MAT_H_PX * 0.5
        if layout == "hairpins":
            rx = self.MAT_W_PX * 0.34
            ry = self.MAT_H_PX * 0.37
            xs = cx + rx * np.cos(t) + 46.0 * np.cos(3.0 * t)
            ys = cy + ry * np.sin(t) - 52.0 * np.sin(3.0 * t)
        else:  # chicane
            rx = self.MAT_W_PX * 0.35
            ry = self.MAT_H_PX * 0.36
            xs = cx + rx * np.cos(t) + 46.0 * np.sin(4.0 * t)
            ys = cy + ry * np.sin(t) + 64.0 * np.sin(2.0 * t)
        xs = np.clip(xs, 175.0, self.MAT_W_PX - 175.0)
        ys = np.clip(ys, 175.0, self.MAT_H_PX - 175.0)
        raw = _resample_uniform(np.stack([xs, ys], axis=1).astype(np.float32), step_px=3.0)
        return _resample_uniform(_smooth_closed_curve(raw, passes=16), step_px=3.0)

    def _draw_room_tiled_floor(self, mat: np.ndarray, rng: np.random.Generator) -> None:
        """Render realistic gray classroom tile floor + off-board clutter (chair legs, shoes, cables, boxes)."""
        mat[:, :] = (138, 140, 136)
        for gx in range(0, self.MAT_W_PX, 260):
            cv2.line(mat, (gx, 0), (gx, self.MAT_H_PX), (104, 106, 102), 4)
        for gy in range(0, self.MAT_H_PX, 260):
            cv2.line(mat, (0, gy), (self.MAT_W_PX, gy), (104, 106, 102), 4)
        noise = rng.integers(-5, 6, size=(self.MAT_H_PX, self.MAT_W_PX, 1), dtype=np.int16)
        mat[:] = np.clip(mat.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        if self.domain.clutter_enabled:
            # World-anchored off-board floor obstacles strictly outside poster board [105..1175, 105..1535]:
            # Dark sneakers / chair legs / cardboard box edges / power cable on tiled floor!
            cv2.rectangle(mat, (8, 220), (88, 390), (48, 52, 58), -1)     # dark backpack/box on left floor
            cv2.ellipse(mat, (52, 860), (36, 72), 12, 0, 360, (42, 44, 48), -1)  # sneaker/shoe left side
            cv2.ellipse(mat, (58, 1030), (34, 68), -8, 0, 360, (46, 48, 52), -1) # second shoe left side
            cv2.rectangle(mat, (1192, 420), (1272, 660), (82, 112, 148), -1)  # cardboard box right floor
            cv2.circle(mat, (1228, 1050), 22, (36, 38, 42), -1)           # chair wheel right floor
            cv2.circle(mat, (1235, 1160), 20, (36, 38, 42), -1)           # chair leg right floor
            cv2.rectangle(mat, (360, 14), (620, 88), (58, 62, 66), -1)    # dark floor obstacle top edge
            cv2.rectangle(mat, (760, 1552), (1040, 1628), (64, 68, 72), -1)  # bottom edge floor clutter
            # Dark coiled power cable along top-right & bottom-left tiled floor
            cable_pts = np.array([[980, 48], [1080, 34], [1165, 62], [1230, 140]], dtype=np.int32)
            cv2.polylines(mat, [cable_pts], False, (28, 28, 30), 8, lineType=cv2.LINE_AA)

    def _apply_world_cast_shadows(self, mat: np.ndarray) -> None:
        """Apply realistic world-anchored diagonal classroom shadows with soft penumbra across the board/track."""
        s_str = float(np.clip(self.domain.shadow_strength, 0.0, 0.85))
        if s_str <= 0.02:
            return
        sh_mask = np.zeros((self.MAT_H_PX, self.MAT_W_PX), dtype=np.float32)
        # Diagonal person/chair shadow cutting across upper-right corner & middle S-curve
        poly1 = np.array([[720, 90], [1190, 90], [1040, 620], [560, 480]], dtype=np.int32)
        cv2.fillPoly(sh_mask, [poly1], 1.0)
        # Second softer shadow band across lower-left straight/turn transition
        poly2 = np.array([[90, 880], [540, 1020], [420, 1440], [90, 1320]], dtype=np.int32)
        cv2.fillPoly(sh_mask, [poly2], 0.85)
        # Soft penumbra blur at 1/4 resolution (~2ms once on layout load!)
        sh_small = cv2.resize(sh_mask, (self.MAT_W_PX // 4, self.MAT_H_PX // 4), interpolation=cv2.INTER_AREA)
        sh_small = cv2.GaussianBlur(sh_small, (31, 31), 11.0)
        sh_full = cv2.resize(sh_small, (self.MAT_W_PX, self.MAT_H_PX), interpolation=cv2.INTER_LINEAR)
        # Darken shadowed regions by up to 42% (realistic indoor shadow — never destroys black marker contrast!)
        dark_factor = 1.0 - (0.48 * s_str) * sh_full[:, :, None]
        mat[:] = np.clip(mat.astype(np.float32) * dark_factor, 0.0, 255.0).astype(np.uint8)

    def _draw_mat_details(self, mat: np.ndarray) -> None:
        """Render official racing mat infield features (waterway, parking bay, trees, barriers)."""
        cv2.rectangle(mat, (self.MAT_W_PX - 82, 0), (self.MAT_W_PX, self.MAT_H_PX), (175, 125, 55), -1)
        cv2.line(mat, (self.MAT_W_PX - 82, 0), (self.MAT_W_PX - 82, self.MAT_H_PX), (115, 125, 105), 3)
        for wy in range(45, self.MAT_H_PX, 85):
            cv2.line(mat, (self.MAT_W_PX - 70, wy), (self.MAT_W_PX - 26, wy + 28), (215, 165, 95), 2, cv2.LINE_AA)

        # Infield decorative trees
        trees = [
            (375, 385, 24, (52, 132, 62)),
            (725, 385, 22, (42, 115, 210)),
            (360, 960, 24, (52, 132, 62)),
            (745, 980, 20, (42, 115, 210)),
        ]
        for tx, ty, tr, tcol in trees:
            cv2.circle(mat, (tx + 3, ty + 3), tr, (44, 62, 42), -1, lineType=cv2.LINE_AA)
            cv2.circle(mat, (tx, ty), tr, tcol, -1, lineType=cv2.LINE_AA)

    def _render_mat(self) -> None:
        """Pre-render the 1:64 metric racing surface (poster board on tiled floor or asphalt mat)."""
        mat = np.zeros((self.MAT_H_PX, self.MAT_W_PX, 3), dtype=np.uint8)
        rng = np.random.default_rng(42)
        pts = self._centerline_px.astype(np.int32)
        n = len(pts)

        if self.surface_theme == "poster_board":
            # Realistic gray tiled floor around the physical poster board!
            self._draw_room_tiled_floor(mat, rng)
            bx0, by0 = 105, 105
            bx1, by1 = self.MAT_W_PX - 105, self.MAT_H_PX - 105
            board_col = (234, 234, 232) if self.layout == "white_poster_real" else (194, 182, 232)
            # Subtle drop shadow under poster board edge
            cv2.rectangle(mat, (bx0 + 6, by0 + 6), (bx1 + 6, by1 + 6), (92, 94, 92), -1)
            cv2.rectangle(mat, (bx0, by0), (bx1, by1), board_col, -1)
            paper_noise = rng.integers(-4, 5, size=(by1 - by0, bx1 - bx0, 1), dtype=np.int16)
            mat[by0:by1, bx0:bx1] = np.clip(mat[by0:by1, bx0:bx1].astype(np.int16) + paper_noise, 0, 255).astype(np.uint8)

            # Black marker outer curbs (7mm thick = 7px) + clean interior roadbed
            cv2.polylines(
                mat, [pts.reshape(-1, 1, 2)], isClosed=True,
                color=(24, 24, 28), thickness=self.TRACK_HALF_WIDTH_PX * 2 + 14, lineType=cv2.LINE_AA,
            )
            cv2.polylines(
                mat, [pts.reshape(-1, 1, 2)], isClosed=True,
                color=board_col, thickness=self.TRACK_HALF_WIDTH_PX * 2, lineType=cv2.LINE_AA,
            )

            # Dashed black marker centerline (30mm dash / 24mm gap -> 10 pts on, 8 pts off @ 3mm/pt)
            dash_period = 18
            dash_on = 10
            for i in range(0, n, dash_period):
                for k in range(dash_on):
                    idx0 = (i + k) % n
                    idx1 = (i + k + 1) % n
                    cv2.line(mat, tuple(pts[idx0]), tuple(pts[idx1]), (20, 20, 24), 6, lineType=cv2.LINE_AA)

            # Realistic blue arrow sign on pink_poster_real infield (matching WhatsApp photo!)
            if self.layout == "pink_poster_real":
                cv2.rectangle(mat, (830, 740), (920, 820), (155, 65, 55), -1)
                cv2.rectangle(mat, (830, 740), (920, 820), (240, 240, 245), 3)
                cv2.arrowedLine(mat, (900, 780), (848, 780), (245, 245, 245), 5, tipLength=0.35)
        else:
            # Indoor dark-slate motorsport mat with red/white rumble curbs & checkered Start/Finish
            mat[:, :] = (56, 60, 66)
            for gx in range(0, self.MAT_W_PX, 80):
                cv2.line(mat, (gx, 0), (gx, self.MAT_H_PX), (62, 66, 72), 1)
            for gy in range(0, self.MAT_H_PX, 80):
                cv2.line(mat, (0, gy), (self.MAT_W_PX, gy), (62, 66, 72), 1)
            floor_noise = rng.integers(-4, 5, size=(self.MAT_H_PX, self.MAT_W_PX, 1), dtype=np.int16)
            mat = np.clip(mat.astype(np.int16) + floor_noise, 0, 255).astype(np.uint8)

            if self.layout == "official_mat":
                self._draw_mat_details(mat)

            curb_thickness = self.TRACK_HALF_WIDTH_PX * 2 + 24
            seg_len = 11
            for i in range(0, n, seg_len):
                j = (i + seg_len) % n
                is_red = (i // seg_len) % 2 == 0
                color = (38, 38, 182) if is_red else (228, 230, 234)
                cv2.line(mat, tuple(pts[i]), tuple(pts[j]), color, curb_thickness, lineType=cv2.LINE_AA)

            cv2.polylines(
                mat, [pts.reshape(-1, 1, 2)], isClosed=True,
                color=(36, 38, 42), thickness=self.TRACK_HALF_WIDTH_PX * 2, lineType=cv2.LINE_AA,
            )

            dash_period = 18
            dash_on = 10
            for i in range(0, n, dash_period):
                for k in range(dash_on):
                    idx0 = (i + k) % n
                    idx1 = (i + k + 1) % n
                    cv2.line(mat, tuple(pts[idx0]), tuple(pts[idx1]), (244, 244, 244), 6, lineType=cv2.LINE_AA)

            # Checkered Start/Finish line at pts[0]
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

        # Apply world-anchored diagonal cast shadows across board & floor (moves naturally as car drives!)
        self._apply_world_cast_shadows(mat)
        self._mat_img = mat
        self._minimap_base = cv2.resize(mat, (self.MINIMAP_W, self.MINIMAP_H), interpolation=cv2.INTER_AREA)

    def _get_fpv_ray_table(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
        """Precompute calibrated S13b pinhole+barrel ground-plane ray coords (ray_x_px, ray_z_px)."""
        key = (self.FPV_W, self.FPV_H)
        if key in self._RAY_CACHE:
            return self._RAY_CACHE[key]

        w, h = self.FPV_W, self.FPV_H
        scale_w = w / float(self.camera.ref_width)
        f = self.camera.focal_px_ref * scale_w
        cx = w * 0.5
        pitch_rad = math.radians(self.camera.pitch_deg)
        cy = h * self.camera.horizon_ratio - f * math.tan(pitch_rad)
        horizon_y = int(round(h * self.camera.horizon_ratio))

        ground_h = h - horizon_y
        u_grid, v_grid = np.meshgrid(
            np.arange(w, dtype=np.float32),
            np.arange(horizon_y, h, dtype=np.float32),
        )
        xd = (u_grid - cx) / f
        yd = (v_grid - cy) / f

        # Invert barrel distortion (xd, yd) -> undistorted (xn, yn) via 3 Newton iterations
        k1 = self.camera.barrel_k1
        xn = xd.copy()
        yn = yd.copy()
        for _ in range(3):
            r2 = xn * xn + yn * yn
            denom = np.clip(1.0 + k1 * r2, 0.45, 1.5)
            xn = xd / denom
            yn = yd / denom

        # Ray direction in camera frame: d_cam = (xn, yn, 1.0)
        # Rotate by +pitch_rad around X-axis into world ground frame (Y_world down, Z_world forward)
        cp = math.cos(pitch_rad)
        sp = math.sin(pitch_rad)
        dx_w = xn
        dy_w = yn * cp - 1.0 * sp
        dz_w = yn * sp + 1.0 * cp

        # Intersect ground plane Y_world = +camera.height_m
        valid = dy_w > 0.018
        t_hit = np.where(valid, self.camera.height_m / np.maximum(dy_w, 0.018), 0.0)
        ray_x_px = (dx_w * t_hit * self.PX_PER_M).astype(np.float32)
        ray_z_px = (dz_w * t_hit * self.PX_PER_M).astype(np.float32)

        # Pre-rendered 360-degree classroom horizon panorama (walls, chairs, desk legs, boxes, ceiling lights)
        # Pans naturally with car yaw_rad so FPV mirrors a real cluttered classroom!
        pano_w = w * 4
        pano = np.zeros((horizon_y, pano_w, 3), dtype=np.uint8)
        grad = np.linspace(192, 148, horizon_y, dtype=np.uint8)[:, None, None]
        pano[:] = np.broadcast_to(np.concatenate([grad, grad - 3, grad - 8], axis=2), (horizon_y, pano_w, 3))
        # Ceiling light strips near top
        for lx in range(120, pano_w, 420):
            cv2.rectangle(pano, (lx, 6), (lx + 140, 20), (242, 244, 246), -1)
        # Classroom wall baseboard & distant floor band
        base_top = int(horizon_y * 0.72)
        pano[base_top:horizon_y, :] = (106, 108, 104)
        cv2.line(pano, (0, base_top), (pano_w - 1, base_top), (76, 78, 74), 2)
        # Classroom objects along the 360° horizon: cardboard boxes, desk legs, chair silhouettes, whiteboard
        # Cardboard box stacks (matching real classroom videos 4.mp4-8.mp4!)
        for bx in (180, 1240, 2080):
            cv2.rectangle(pano, (bx, int(horizon_y * 0.25)), (bx + 95, horizon_y - 4), (105, 134, 162), -1)
            cv2.rectangle(pano, (bx, int(horizon_y * 0.25)), (bx + 95, horizon_y - 4), (72, 92, 114), 2)
        # Classroom tables & chair leg rows
        for tx in (420, 920, 1560, 2240):
            table_y = int(horizon_y * 0.48)
            cv2.rectangle(pano, (tx, table_y), (tx + 240, table_y + 12), (168, 170, 172), -1)
            for leg_x in range(tx + 12, tx + 235, 36):
                cv2.line(pano, (leg_x, table_y + 12), (leg_x, horizon_y - 2), (56, 58, 62), 4)
        # Standing student shoes/legs silhouette at two positions around the room
        for sx in (760, 1880):
            cv2.rectangle(pano, (sx, int(horizon_y * 0.10)), (sx + 26, horizon_y - 12), (58, 52, 48), -1)
            cv2.rectangle(pano, (sx + 38, int(horizon_y * 0.10)), (sx + 64, horizon_y - 12), (58, 52, 48), -1)
            cv2.ellipse(pano, (sx + 13, horizon_y - 8), (18, 9), 0, 0, 360, (34, 34, 38), -1)
            cv2.ellipse(pano, (sx + 51, horizon_y - 8), (18, 9), 0, 0, 360, (34, 34, 38), -1)
        cv2.line(pano, (0, horizon_y - 1), (pano_w - 1, horizon_y - 1), (68, 66, 64), 2)

        entry = (ray_x_px, ray_z_px, valid, horizon_y, pano)
        self._RAY_CACHE[key] = entry
        return entry

    def step(self, wheel_pct: float, speed_pct: float, dt: float = 1.0 / 25.0) -> SimState:
        """Advance 1:64 Kinematic Bicycle Model with realistic latency, stiction, coasting, and understeer."""
        dt_safe = max(1e-3, min(float(dt), 0.1))
        self._sim_time_s += dt_safe

        # Queue command and sample delayed actuation (supports continuous variable latency + jitter!)
        self._cmd_q.append((self._sim_time_s, float(wheel_pct), float(speed_pct)))
        eff_delay = self.domain.latency_s
        if self.domain.latency_jitter_s > 0.0:
            eff_delay = max(0.0, eff_delay + float(self._rng.uniform(-self.domain.latency_jitter_s, self.domain.latency_jitter_s)))

        if eff_delay > 1e-4:
            target_t = self._sim_time_s - eff_delay
            eff_wheel, eff_speed = 50.0, 0.0
            for ts_i, w_i, s_i in self._cmd_q:
                if ts_i <= target_t:
                    eff_wheel, eff_speed = w_i, s_i
                else:
                    break
        else:
            eff_wheel, eff_speed = float(wheel_pct), float(speed_pct)

        # Mechanical trim bias, asymmetric steering, and motor stiction
        eff_wheel = float(np.clip(eff_wheel + self.domain.trim_bias_pct, 0.0, 100.0))
        if self.domain.stiction_min_pct > 0.0 and eff_speed < self.domain.stiction_min_pct:
            eff_speed = 0.0

        steer_norm = float(np.clip((eff_wheel - 50.0) / 50.0, -1.0, 1.0))
        if steer_norm > 0.0:
            steer_norm = float(np.clip(steer_norm * self.domain.steer_asym_scale, -1.0, 1.0))
        target_steer = steer_norm * self.max_steer_rad

        # Steering servo first-order lag + rate limit (~160 deg/s physical 1:64 servo)
        max_servo_step = math.radians(170.0) * dt_safe
        steer_diff = float(np.clip(target_steer - self.steer_rad, -max_servo_step, max_servo_step))
        self.steer_rad += steer_diff * min(1.0, 14.0 * dt_safe)

        # Asymmetric motor acceleration vs coasting deceleration (forward-only RC car, no reverse brake!)
        if self.domain.stiction_min_pct > 0.0 and eff_speed > 0.5:
            eff_frac = max(0.08, (eff_speed - 12.0) / 88.0)
        else:
            eff_frac = float(np.clip(eff_speed / 100.0, 0.0, 1.0))
        target_speed = eff_frac * self.max_speed_mps * self.domain.battery_speed_scale

        if target_speed >= self.speed_mps:
            self.speed_mps = min(target_speed, self.speed_mps + self.domain.accel_mps2 * dt_safe)
        else:
            self.speed_mps = max(target_speed, self.speed_mps - self.domain.coast_decel_mps2 * dt_safe)

        # Mild high-speed tire understeer
        understeer_denom = 1.0 + self.domain.understeer_factor * (self.speed_mps ** 2)
        eff_tan_steer = math.tan(self.steer_rad) / understeer_denom

        # RK2 midpoint kinematic integration
        yaw_rate = (self.speed_mps / self.wheelbase_m) * eff_tan_steer
        yaw_mid = self.yaw_rad + 0.5 * yaw_rate * dt_safe
        self.x_m += self.speed_mps * math.cos(yaw_mid) * dt_safe
        self.y_m += self.speed_mps * math.sin(yaw_mid) * dt_safe
        self.yaw_rad = (self.yaw_rad + yaw_rate * dt_safe) % (2.0 * math.pi)

        max_x_m = (self.MAT_W_PX - 25) / self.PX_PER_M
        max_y_m = (self.MAT_H_PX - 25) / self.PX_PER_M
        out_of_bounds = (
            self.x_m < 0.025 or self.x_m > max_x_m or self.y_m < 0.025 or self.y_m > max_y_m
        )
        self.x_m = float(np.clip(self.x_m, 0.03, max_x_m))
        self.y_m = float(np.clip(self.y_m, 0.03, max_y_m))

        car_px = np.array([self.x_m * self.PX_PER_M, self.y_m * self.PX_PER_M], dtype=np.float32)
        n_pts = len(self._centerline_px)
        # Local continuity search around _last_idx prevents false cross-lane jumps on parallel switchbacks!
        win = 90
        local_idxs = (np.arange(self._last_idx - win, self._last_idx + win + 1) % n_pts)
        local_dists = np.linalg.norm(self._centerline_px[local_idxs] - car_px, axis=1)
        best_local = int(np.argmin(local_dists))
        if float(local_dists[best_local]) <= 140.0:
            nearest_idx = int(local_idxs[best_local])
            min_dist_px = float(local_dists[best_local])
        else:
            dists = np.linalg.norm(self._centerline_px - car_px, axis=1)
            nearest_idx = int(np.argmin(dists))
            min_dist_px = float(dists[nearest_idx])

        self.lateral_distance_m = min_dist_px / self.PX_PER_M
        # Exact body-edge curb violation check: car center + half car width (15mm) > track half width (60mm)
        half_car_px = 0.5 * self.car_width_m * self.PX_PER_M
        self.curb_violation = min_dist_px > (self.TRACK_HALF_WIDTH_PX - half_car_px)
        if self.curb_violation:
            self.curb_violation_count += 1
        self.off_track = min_dist_px > (self.TRACK_HALF_WIDTH_PX + 10.0)

        # Wrong-way guard
        n_pts = len(self._centerline_px)
        p_cur = self._centerline_px[nearest_idx]
        p_fwd_t = self._centerline_px[(nearest_idx + 1) % n_pts]
        tx = float(p_fwd_t[0] - p_cur[0])
        ty = float(p_fwd_t[1] - p_cur[1])
        t_norm = math.hypot(tx, ty) + 1e-6
        dot_fwd = math.cos(self.yaw_rad) * (tx / t_norm) + math.sin(self.yaw_rad) * (ty / t_norm)
        self._wrong_way_frames = (self._wrong_way_frames + 1) if dot_fwd < -0.25 else 0
        wrong_way_triggered = self._wrong_way_frames > 15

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
            self.speed_mps = min(self.speed_mps, 0.25)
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
                "Sim respawn #%d on %s (oob=%s, ww=%s)",
                self.respawn_count, self.layout, out_of_bounds, wrong_way_triggered,
            )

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
        """Render exact S13b pinhole+barrel FPV frame via fast single-pass cv2.remap (~0.6 ms)."""
        ray_x_px, ray_z_px, valid, horizon_y, sky = self._get_fpv_ray_table()

        fx = math.cos(self.yaw_rad)
        fy = math.sin(self.yaw_rad)
        rx = -fy
        ry = fx

        # Camera sits 3.6 cm forward of rear axle (verified S13b!)
        cam_x_px = (self.x_m + self.camera.x_from_rear_m * fx) * self.PX_PER_M
        cam_y_px = (self.y_m + self.camera.x_from_rear_m * fy) * self.PX_PER_M

        map_x = (cam_x_px + ray_z_px * fx + ray_x_px * rx).astype(np.float32)
        map_y = (cam_y_px + ray_z_px * fy + ray_x_px * ry).astype(np.float32)
        map_x[~valid] = -1.0
        map_y[~valid] = -1.0

        border_col = (144, 146, 142) if self.surface_theme == "poster_board" else (56, 60, 66)
        ground = cv2.remap(
            self._mat_img,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_col,
        )

        frame = np.empty((self.FPV_H, self.FPV_W, 3), dtype=np.uint8)
        # Slice 360-degree classroom panorama according to current car heading (0.04ms!)
        pano_w = sky.shape[1]
        x_pan = int(((self.yaw_rad % (2.0 * math.pi)) / (2.0 * math.pi)) * pano_w)
        if x_pan + self.FPV_W <= pano_w:
            frame[:horizon_y, :] = sky[:, x_pan : x_pan + self.FPV_W]
        else:
            first_n = pano_w - x_pan
            frame[:horizon_y, :first_n] = sky[:, x_pan:]
            frame[:horizon_y, first_n:] = sky[:, : self.FPV_W - first_n]
        frame[horizon_y:, :] = ground

        # Ambient exposure & room white-balance variation (bright daylight vs dim fluorescent classroom!)
        b_scale = float(np.clip(self.domain.brightness_scale, 0.55, 1.25))
        c_shift = float(np.clip(self.domain.color_temp_shift, -18.0, 18.0))
        if abs(b_scale - 1.0) > 0.01 or abs(c_shift) > 0.5:
            f32 = frame.astype(np.float32) * b_scale
            if abs(c_shift) > 0.5:
                f32[:, :, 0] += c_shift        # B channel
                f32[:, :, 2] -= c_shift * 0.8  # R channel
            frame = np.clip(f32, 0.0, 255.0).astype(np.uint8)

        # Domain Randomization visual artifacts (smooth radial glare, soft shadow, purple LED, noise)
        if self.domain.glare_strength > 0.01:
            # Smooth elliptical overhead light reflection (matches WhatsApp poster glare without sharp box edges!)
            gh = int(self.FPV_H * 0.28)
            gw = int(self.FPV_W * 0.40)
            cx_g = int(self.FPV_W * (0.50 + 0.16 * math.sin(self.yaw_rad * 2.0)))
            cy_g = horizon_y + int((self.FPV_H - horizon_y) * 0.26)
            gx0 = max(0, cx_g - gw // 2)
            gy0 = max(horizon_y, cy_g - gh // 2)
            gx1 = min(self.FPV_W, gx0 + gw)
            gy1 = min(self.FPV_H, gy0 + gh)
            if gx1 > gx0 and gy1 > gy0:
                yy = np.linspace(-1.0, 1.0, gy1 - gy0, dtype=np.float32)[:, None]
                xx = np.linspace(-1.0, 1.0, gx1 - gx0, dtype=np.float32)[None, :]
                radial = np.exp(-3.2 * (xx * xx + yy * yy))[:, :, None]
                glare_add = radial * (76.0 * self.domain.glare_strength)
                patch = frame[gy0:gy1, gx0:gx1].astype(np.float32) + glare_add
                frame[gy0:gy1, gx0:gx1] = np.clip(patch, 0.0, 255.0).astype(np.uint8)

        # World-anchored diagonal cast shadows are already baked physically into _mat_img
        # via _apply_world_cast_shadows() (no artificial static screen-space darkening!).

        if self.domain.purple_led_strength > 0.01:
            led_h = int(self.FPV_H * 0.11)
            grad = np.linspace(0.0, self.domain.purple_led_strength, led_h, dtype=np.float32)[:, None, None]
            purple = np.array([[[44.0, 10.0, 38.0]]], dtype=np.float32) * grad
            bot = frame[self.FPV_H - led_h :, :, :].astype(np.float32) + purple
            frame[self.FPV_H - led_h :, :, :] = np.clip(bot, 0, 255).astype(np.uint8)

        if self.domain.noise_sigma > 0.1:
            noise = self._rng.normal(0.0, self.domain.noise_sigma, size=frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return frame

    def render_minimap(self) -> np.ndarray:
        """Render top-down mini-map with 1:64 RC car sprite, turning wheels, and lookahead target."""
        mini = cv2.addWeighted(self._minimap_base, 0.52, np.full_like(self._minimap_base, (22, 20, 16)), 0.48, 0.0)
        sx = self.MINIMAP_W / float(self.MAT_W_PX)
        sy = self.MINIMAP_H / float(self.MAT_H_PX)

        n_pts = len(self._centerline_px)
        if n_pts > 0:
            track_pts = np.stack([self._centerline_px[:, 0] * sx, self._centerline_px[:, 1] * sy], axis=1).astype(np.int32)
            cv2.polylines(mini, [track_pts], isClosed=True, color=(82, 92, 110), thickness=6, lineType=cv2.LINE_AA)
            cv2.polylines(mini, [track_pts], isClosed=True, color=(190, 205, 225), thickness=1, lineType=cv2.LINE_AA)
            la_pt = self._centerline_px[(self._last_idx + 24) % n_pts]
            cv2.circle(mini, (int(round(la_pt[0] * sx)), int(round(la_pt[1] * sy))), 5, (0, 220, 255), 2, lineType=cv2.LINE_AA)

        cx = self.x_m * self.PX_PER_M * sx
        cy = self.y_m * self.PX_PER_M * sy
        cos_y = math.cos(self.yaw_rad)
        sin_y = math.sin(self.yaw_rad)

        def to_world(lx: float, ly: float) -> tuple[int, int]:
            return int(round(cx + lx * cos_y - ly * sin_y)), int(round(cy + lx * sin_y + ly * cos_y))

        for wx, wy, w_ang in ((-6.0, -4.5, 0.0), (-6.0, 4.5, 0.0), (5.5, -4.5, self.steer_rad), (5.5, 4.5, self.steer_rad)):
            wc, ws = math.cos(self.yaw_rad + w_ang), math.sin(self.yaw_rad + w_ang)
            wcx, wcy = cx + wx * cos_y - wy * sin_y, cy + wx * sin_y + wy * cos_y
            cv2.line(mini, (int(wcx - 3 * wc), int(wcy - 3 * ws)), (int(wcx + 3 * wc), int(wcy + 3 * ws)), (20, 20, 22), 2, cv2.LINE_AA)

        body_pts = np.array([to_world(9.0, -3.8), to_world(9.0, 3.8), to_world(-9.0, 4.2), to_world(-9.0, -4.2)], dtype=np.int32)
        cv2.fillPoly(mini, [body_pts], (216, 78, 29))
        cv2.polylines(mini, [body_pts], isClosed=True, color=(250, 250, 250), thickness=1, lineType=cv2.LINE_AA)

        label = f"1:64 {self.layout} | Lap {self.lap_count}"
        cv2.putText(mini, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(mini, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (250, 250, 250), 1, cv2.LINE_AA)
        return mini
