"""Unified Metric BEV Corridor Vision Facade (`LaneTracker`).

Composes:
1. `BEVCalibrator` (single-pass barrel undistortion + S13b pinhole IPM LUT),
2. `CorridorExtractor` (fast histogram polarity, roadbed lock, glare-tolerant curbs,
   C++ floodFill topological ego-corridor, C++ Euclidean distance transform),
3. `ArcLengthPathExtractor` (2D arc-length medial-axis + dash fusion polyline),
4. `overlay` (decoupled HUD & BEV PiP renderer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any
import cv2
import numpy as np

from src.core.config import SystemConfig, load_system_config
from src.vision.calibration_bev import BEVCalibrator
from src.vision.corridor_extractor import CorridorExtractor, canonicalize_gray_polarity
from src.vision.overlay import build_bev_debug_img, draw_lane_overlay
from src.vision.path_extractor import ArcLengthPathExtractor

__all__ = ["LaneResult", "LaneTracker", "canonicalize_gray_polarity"]


@dataclass
class LaneResult:
    """Output of a single-frame metric perception pass."""

    detected: bool
    confidence: float
    lateral_error: float  # [-1.0, 1.0], positive = lane center is right of vehicle
    heading_error: float  # radians, positive = lane angles right
    curvature: float      # >= 0.0, normalized curvature
    centerline_points: list[tuple[int, int]] = field(default_factory=list)
    roi_top_y: int = 0
    used_curb_fallback: bool = False
    process_time_ms: float = 0.0
    polarity: str = "light_on_dark"
    near_lateral_error: float = 0.0
    signed_curvature: float = 0.0
    left_border_points: list[tuple[int, int]] = field(default_factory=list)
    right_border_points: list[tuple[int, int]] = field(default_factory=list)
    left_curb_clearance: float = 1.0
    right_curb_clearance: float = 1.0

    # Metric physical fields for SE(2) Predictor + Regulated Pure Pursuit + Rollout Safety
    front_lateral_error_m: float = 0.0
    front_heading_error_rad: float = 0.0
    physical_curvature_inv_m: float = 0.0
    far_curvature_inv_m: float = 0.0
    far_heading_error_rad: float = 0.0
    px_per_m: float = 500.0
    bev_z_min_m: float = 0.055
    track_width_bev_px: float = 55.0
    left_curb_dist_m: float = 0.055
    right_curb_dist_m: float = 0.055
    curbs_detected_count: int = 0
    curbs_virtual: bool = True
    roadbed_ratio: float = 1.0
    roadbed_cx_norm: float = 0.0
    on_track_score: float = 1.0
    checkered_finish_detected: bool = False
    corner_wall_dir: float = 0.0
    path_metric_m: np.ndarray | None = None    # (N, 2) [(x_right_m, z_forward_m)]
    dist_map_m: np.ndarray | None = None       # (H, W) float32 metric distance to nearest curb
    poly_coeffs_bev: tuple[float, float, float] | None = None  # optional compat field
    bev_debug_img: np.ndarray | None = None


class LaneTracker:
    """Real-time metric BEV ego-corridor lane tracker (< 4.5 ms CPU)."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config/control.yaml",
        system_config: SystemConfig | None = None,
    ) -> None:
        sys_cfg = system_config or load_system_config(control_path=config_path)
        vis = sys_cfg.vision
        veh = sys_cfg.vehicle
        cam = sys_cfg.camera
        cal = sys_cfg.calibration

        if isinstance(config, dict):
            if "roi_bottom_ratio" in config:
                vis.roi_bottom_ratio = float(config["roi_bottom_ratio"])
            if "polarity_mode" in config:
                vis.polarity_mode = str(config["polarity_mode"]).lower()
            if "min_contrast_delta" in config:
                vis.min_contrast_delta = float(config["min_contrast_delta"])
            if "centerline_ema_alpha" in config:
                vis.centerline_ema_alpha = float(config["centerline_ema_alpha"])

        # Eliminate OpenCV multi-thread wake-up overhead on small 220x180 BEV frames (~40% faster!)
        if cv2.getNumThreads() > 2:
            cv2.setNumThreads(1)

        self.cfg = vis
        self.camera = cam
        self.roi_bottom_ratio: float = vis.roi_bottom_ratio
        self.BEV_W: int = vis.bev_width
        self.BEV_H: int = vis.bev_height
        self.wheelbase_m: float = veh.wheelbase_m
        self.max_steer_rad: float = veh.max_steer_rad
        self.track_width_m: float = veh.track_width_m
        self.camera_center_offset_px: float = cal.camera_center_offset_px

        self.calibrator = BEVCalibrator(
            camera=cam,
            bev_width=vis.bev_width,
            bev_height=vis.bev_height,
            px_per_m=vis.bev_px_per_m,
            z_min_m=vis.bev_z_min_m,
            roi_bottom_ratio=vis.roi_bottom_ratio,
            camera_center_offset_px=cal.camera_center_offset_px,
        )
        self.corridor = CorridorExtractor(vis, px_per_m=vis.bev_px_per_m, track_width_m=veh.track_width_m)
        self.path_extractor = ArcLengthPathExtractor(
            bev_w=vis.bev_width,
            bev_h=vis.bev_height,
            px_per_m=vis.bev_px_per_m,
            z_min_m=vis.bev_z_min_m,
            wheelbase_m=veh.wheelbase_m,
            max_steer_rad=veh.max_steer_rad,
            track_width_m=veh.track_width_m,
            ema_alpha=vis.centerline_ema_alpha,
            max_lateral_jump_m=vis.max_lateral_jump_m,
            min_lane_pixels=vis.min_lane_pixels,
            on_track_min_score=vis.on_track_min_score,
        )

        self._total_frames: int = 0
        self._detected_frames: int = 0

    def reset(self) -> None:
        self.corridor.reset()
        self.path_extractor.reset()
        self._total_frames = 0
        self._detected_frames = 0

    def set_vehicle_profile(self, wheelbase_m: float, max_steer_rad: float, track_width_m: float) -> None:
        self.wheelbase_m = float(wheelbase_m)
        self.max_steer_rad = float(max_steer_rad)
        self.track_width_m = float(track_width_m)
        self.corridor.track_width_m = float(track_width_m)
        self.path_extractor.wheelbase_m = float(wheelbase_m)
        self.path_extractor.max_steer_rad = float(max_steer_rad)
        self.path_extractor.track_width_m = float(track_width_m)

    def update_calibration(self, camera_center_offset_px: float | None = None) -> None:
        if camera_center_offset_px is not None:
            val = float(np.clip(camera_center_offset_px, -45.0, 45.0))
            self.camera_center_offset_px = val
            self.calibrator.set_center_offset(val)

    def process_frame(
        self,
        frame: np.ndarray,
        last_steer_norm: float = 0.0,
        last_speed_mps: float = 0.0,
        dt: float = 1.0 / 25.0,
        render_bev_pip: bool = False,
    ) -> LaneResult:
        """Process one BGR frame into metric 2D path, distance-transform map, and overlay points."""
        t0 = cv2.getTickCount()
        h, w = frame.shape[:2]

        # 1. Single-pass undistort + calibrated pinhole IPM warp (~0.25 ms)
        bev_bgr, valid_mask, roi_top_y = self.calibrator.warp_roi_to_bev(frame)

        # Predict bumper anchor x for topological floodFill stability
        pred_bumper_x: float | None = None
        if self.path_extractor._prev_path_m is not None and len(self.path_extractor._prev_path_m) >= 2:
            pred_bumper_x = self.BEV_W * 0.5 + float(self.path_extractor._prev_path_m[0, 0]) * self.calibrator.px_per_m

        # 2. Surface-agnostic curb/dash extraction + C++ floodFill corridor + C++ distanceTransform
        obs = self.corridor.extract(
            bev_bgr,
            valid_mask,
            pred_bumper_x=pred_bumper_x,
            last_steer_norm=last_steer_norm,
        )

        # 3. 2D arc-length ridge walk + ego-motion continuity
        path = self.path_extractor.extract(obs, last_steer_norm=last_steer_norm, last_speed_mps=last_speed_mps, dt=dt)

        self._total_frames += 1
        if path.detected:
            self._detected_frames += 1

        # 4. Project 2D corridor path & curbs back onto distorted raw FPV image
        centerline_pts = self.calibrator.bev_pts_to_image(path.path_bev_px, w, h) if path.detected else []
        left_border_pts = self.calibrator.bev_pts_to_image(obs.left_curb_pts, w, h)
        right_border_pts = self.calibrator.bev_pts_to_image(obs.right_curb_pts, w, h)

        bev_debug = (
            build_bev_debug_img(
                obs.ego_corridor,
                obs.dist_map_px,
                obs.curb_wall_mask,
                obs.dash_mask,
                obs.left_curb_pts,
                obs.right_curb_pts,
                path.path_bev_px if path.detected else np.zeros((0, 2), dtype=np.float32),
                path_color=self.cfg.overlay_path_color,
            )
            if render_bev_pip
            else None
        )

        half_tw = max(0.025, 0.5 * self.track_width_m)
        l_clear = float(np.clip(obs.left_curb_dist_m / half_tw, 0.0, 1.0))
        r_clear = float(np.clip(obs.right_curb_dist_m / half_tw, 0.0, 1.0))
        dist_map_m = (obs.dist_map_px * (1.0 / self.calibrator.px_per_m)).astype(np.float32)

        elapsed_ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
        return LaneResult(
            detected=path.detected,
            confidence=path.confidence,
            lateral_error=path.mid_lateral_error_norm,
            heading_error=path.heading_error_rad,
            curvature=path.curvature_norm,
            centerline_points=centerline_pts,
            roi_top_y=roi_top_y,
            used_curb_fallback=path.used_curb_fallback,
            process_time_ms=elapsed_ms,
            polarity=obs.polarity,
            near_lateral_error=path.near_lateral_error_norm,
            signed_curvature=path.signed_curvature_norm,
            left_border_points=left_border_pts,
            right_border_points=right_border_pts,
            left_curb_clearance=l_clear,
            right_curb_clearance=r_clear,
            front_lateral_error_m=path.front_lateral_error_m,
            front_heading_error_rad=path.front_heading_error_rad,
            physical_curvature_inv_m=path.physical_curvature_inv_m,
            far_curvature_inv_m=path.far_curvature_inv_m,
            far_heading_error_rad=path.far_heading_error_rad,
            px_per_m=self.calibrator.px_per_m,
            bev_z_min_m=self.calibrator.z_min_m,
            track_width_bev_px=self.corridor._track_width_bev,
            left_curb_dist_m=obs.left_curb_dist_m,
            right_curb_dist_m=obs.right_curb_dist_m,
            curbs_detected_count=obs.curbs_detected_count,
            curbs_virtual=obs.curbs_virtual,
            roadbed_ratio=obs.roadbed_ratio,
            roadbed_cx_norm=obs.roadbed_cx_norm,
            on_track_score=obs.on_track_score,
            checkered_finish_detected=obs.checkered_finish_detected,
            corner_wall_dir=obs.corner_wall_dir,
            path_metric_m=path.path_metric_m if path.detected else None,
            dist_map_m=dist_map_m,
            bev_debug_img=bev_debug,
        )

    def draw_overlay(
        self,
        frame: np.ndarray,
        result: LaneResult,
        wheel_pct: float = 50.0,
        speed_pct: float = 0.0,
        recovering: bool = False,
        cbf_active: bool = False,
        pilot_label: str = "",
        show_bev_pip: bool = False,
    ) -> np.ndarray:
        """Render HUD overlay & optional BEV PiP without mutating input frame."""
        lock_pct = (100.0 * self._detected_frames / self._total_frames) if self._total_frames > 0 else 0.0
        return draw_lane_overlay(
            frame=frame,
            result=result,
            wheel_pct=wheel_pct,
            speed_pct=speed_pct,
            recovering=recovering,
            cbf_active=cbf_active,
            pilot_label=pilot_label,
            show_bev_pip=show_bev_pip,
            lane_lock_pct=lock_pct,
            roi_bottom_ratio=self.roi_bottom_ratio,
            path_color=self.cfg.overlay_path_color,
            text_color=self.cfg.overlay_text_color,
        )
