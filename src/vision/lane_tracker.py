"""Real-time FPV lane perception, topological ego-corridor, EKF tracking, and overlay rendering.

Key capabilities:
- S13b-calibrated ROI (bottom 50% matching 0.534*H horizon) with purple-LED bottom-10% immunity.
- Color/polarity-agnostic roadbed & curb extraction (poster board dark-on-light & asphalt light-on-dark).
- Bumper-anchored topological ego-corridor propagation: treats detected curbs as impassable walls
  so parallel/future track segments visible in the same frame are topologically unreachable.
- Ego-motion Kalman prediction + 3-height innovation gating + row-binned median polynomial fit.
- Symmetric curb-to-centerline fallback (works on BOTH black-border poster board & red/white asphalt).
- Auto-scaled BEV px_per_m from tracked corridor width + optional BEV Corridor PiP debug render.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import yaml


def canonicalize_gray_polarity(
    raw_gray: np.ndarray,
    enhanced_gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_contrast_delta: float = 28.0,
    polarity_mode: str = "auto",
) -> tuple[np.ndarray, str]:
    """Normalize dark-on-light tracks (e.g. black lines on light/colored poster board) to dark-road/bright-line."""
    vals = raw_gray[valid_mask] if valid_mask is not None else raw_gray.ravel()
    if vals.size < 45:
        return enhanced_gray, "light_on_dark"

    p_low_1 = float(np.percentile(vals, 1.0))
    p_low_5 = float(np.percentile(vals, 5.0))
    p_road = float(np.percentile(vals, 75.0))
    p_high_95 = float(np.percentile(vals, 95.0))
    p_high_99 = float(np.percentile(vals, 99.0))
    dark_tail = p_road - p_low_5
    bright_tail = p_high_95 - p_road

    mode = polarity_mode.lower()
    if mode == "dark_on_light":
        is_dark_on_light = True
    elif mode == "light_on_dark":
        is_dark_on_light = False
    else:
        is_dark_on_light = (
            p_road >= 112.0
            and (
                (dark_tail >= min_contrast_delta and dark_tail > bright_tail * 1.05)
                or (p_road >= 165.0 and (p_road - p_low_1) >= min_contrast_delta and (p_high_99 - p_road) < 15.0)
            )
        )

    if is_dark_on_light:
        if valid_mask is not None:
            canon = np.zeros_like(enhanced_gray)
            canon[valid_mask] = np.clip(256 - enhanced_gray[valid_mask].astype(np.int16), 1, 255).astype(np.uint8)
            return canon, "dark_on_light"
        return (255 - enhanced_gray).astype(np.uint8), "dark_on_light"
    return enhanced_gray, "light_on_dark"


@dataclass
class LaneResult:
    """Output of a single-frame lane perception pass."""

    detected: bool
    confidence: float
    lateral_error: float  # [-1.0, 1.0], positive = lane center is right of vehicle
    heading_error: float  # radians, positive = lane angles right
    curvature: float      # >= 0.0, higher = sharper turn (normalized BEV/physical)
    centerline_points: list[tuple[int, int]] = field(default_factory=list)
    roi_top_y: int = 0
    used_curb_fallback: bool = False
    process_time_ms: float = 0.0
    polarity: str = "light_on_dark"
    near_lateral_error: float = 0.0
    signed_curvature: float = 0.0
    left_border_points: list[tuple[int, int]] = field(default_factory=list)
    right_border_points: list[tuple[int, int]] = field(default_factory=list)
    left_curb_clearance: float = 1.0   # 0.0 = touching left curb, 1.0 = clear
    right_curb_clearance: float = 1.0  # 0.0 = touching right curb, 1.0 = clear
    # Physical & corridor fields for Stanley + Smith Predictor + Closed-Form CBF + Recovery
    front_lateral_error_m: float = 0.0
    front_heading_error_rad: float = 0.0
    physical_curvature_inv_m: float = 0.0  # signed curvature in 1/m
    poly_coeffs_bev: tuple[float, float, float] | None = None
    px_per_m: float = 1600.0
    track_width_bev_px: float = 175.0
    left_curb_dist_m: float = 0.055
    right_curb_dist_m: float = 0.055
    curbs_detected_count: int = 0
    curbs_virtual: bool = True
    roadbed_ratio: float = 1.0
    roadbed_cx_norm: float = 0.0
    checkered_finish_detected: bool = False
    corner_wall_dir: float = 0.0  # -1.0 = horizontal wall ahead opens LEFT, +1.0 = opens RIGHT
    far_curvature_inv_m: float = 0.0
    far_heading_error_rad: float = 0.0
    bev_debug_img: np.ndarray | None = None


class LaneTracker:
    """BEV topological ego-corridor lane tracker with EKF smoothing and overlay renderer."""

    BEV_W = 320
    BEV_H = 240

    def __init__(self, config: dict[str, Any] | None = None, config_path: str | Path = "config/control.yaml") -> None:
        full_cfg: dict[str, Any] = {}
        if config is None:
            cfg_file = Path(config_path)
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as f:
                    full_cfg = yaml.safe_load(f) or {}
                config = full_cfg.get("vision", {})
            else:
                config = {}

        veh_cfg = full_cfg.get("vehicle", {}) or {}
        cal_cfg = full_cfg.get("hardware_calibration", {}) or {}

        self.roi_bottom_ratio: float = float(config.get("roi_bottom_ratio", 0.50))
        self.trapezoid_top_width_ratio: float = float(config.get("trapezoid_top_width_ratio", 0.62))
        self.trapezoid_bottom_width_ratio: float = float(config.get("trapezoid_bottom_width_ratio", 0.94))
        self.clahe_clip_limit: float = float(config.get("clahe_clip_limit", 2.5))
        self.clahe_tile_grid_size: int = int(config.get("clahe_tile_grid_size", 8))
        self.polarity_mode: str = str(config.get("polarity_mode", "auto")).lower()
        self.white_min_threshold: float = float(config.get("white_min_threshold", 165.0))
        self.min_contrast_delta: float = float(config.get("min_contrast_delta", 28.0))
        self.max_lateral_jump_px: float = float(config.get("max_lateral_jump_px", 75.0))
        self.purple_led_bottom_ratio: float = float(config.get("purple_led_bottom_ratio", 0.10))

        # Physical geometry (S13b verified defaults)
        self.wheelbase_m: float = float(veh_cfg.get("wheelbase_m", 0.044))
        self.max_steer_rad: float = math.radians(float(veh_cfg.get("max_steer_deg", 19.0)))
        self.track_width_m: float = float(veh_cfg.get("track_width_m", 0.110))
        self.camera_center_offset_px: float = float(cal_cfg.get("camera_center_offset_px", 0.0))

        self.white_hsv_low = np.array(config.get("white_hsv_low", [0, 0, 175]), dtype=np.uint8)
        self.white_hsv_high = np.array(config.get("white_hsv_high", [180, 65, 255]), dtype=np.uint8)
        self.red_hsv_low_1 = np.array(config.get("red_hsv_low_1", [0, 90, 80]), dtype=np.uint8)
        self.red_hsv_high_1 = np.array(config.get("red_hsv_high_1", [12, 255, 255]), dtype=np.uint8)
        self.red_hsv_low_2 = np.array(config.get("red_hsv_low_2", [168, 90, 80]), dtype=np.uint8)
        self.red_hsv_high_2 = np.array(config.get("red_hsv_high_2", [180, 255, 255]), dtype=np.uint8)
        self.ema_alpha: float = float(config.get("centerline_ema_alpha", 0.45))
        self.min_lane_pixels: int = int(config.get("min_lane_pixels", 40))

        path_col = config.get("overlay_path_color", [0, 230, 255])
        text_col = config.get("overlay_text_color", [60, 220, 60])
        self.overlay_path_color: tuple[int, int, int] = (int(path_col[0]), int(path_col[1]), int(path_col[2]))
        self.overlay_text_color: tuple[int, int, int] = (int(text_col[0]), int(text_col[1]), int(text_col[2]))

        # Cached homography & ROI masks
        self._homography_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, int]] = {}
        self._trapezoid_mask_cache: dict[tuple[int, int, str], np.ndarray] = {}

        # Pre-allocated morphology kernels (zero per-frame allocation)
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._vert_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 25))
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        self._road_open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self._road_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 11))
        self._road_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        self._red_curb_bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        self._curb_gap_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._curb_excl_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 11))
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(self.clahe_tile_grid_size, self.clahe_tile_grid_size),
        )

        # Temporal EKF / corridor tracking state
        self._ema_poly: np.ndarray | None = None
        self._track_width_bev: float = self.BEV_W * 0.56  # ~179 px default
        self._px_per_m: float = self._track_width_bev / max(0.05, self.track_width_m)
        self._last_curvature: float = 0.0
        self._last_menger_kappa: float = 0.0
        self._ema_menger_kappa: float = 0.0
        self._last_heading_error: float = 0.0
        self._active_top_ratio: float = self.trapezoid_top_width_ratio
        self._active_bot_ratio: float = self.trapezoid_bottom_width_ratio
        self._last_raw_mask: np.ndarray | None = None
        self._last_left_border_bev: list[tuple[float, float]] = []
        self._last_right_border_bev: list[tuple[float, float]] = []
        self._last_left_curb_clearance: float = 1.0
        self._last_right_curb_clearance: float = 1.0
        self._ema_left_curb_m: float | None = None
        self._ema_right_curb_m: float | None = None
        self._polarity_lock: str | None = None
        self._polarity_switch_streak: int = 0
        self._ref_roadbed_lab: tuple[float, float, float] | None = None
        self._low_rb_streak: int = 0
        self._jump_reject_streak: int = 0
        self._outlier_streak: int = 0
        self._missed_frames: int = 0
        self._total_frames: int = 0
        self._detected_frames: int = 0

    def reset(self) -> None:
        """Reset temporal EKF/corridor state and cumulative lane lock stats."""
        self._ema_poly = None
        self._track_width_bev = self.BEV_W * 0.56
        self._px_per_m = self._track_width_bev / max(0.05, self.track_width_m)
        self._jump_reject_streak = 0
        self._outlier_streak = 0
        self._missed_frames = 0
        self._total_frames = 0
        self._detected_frames = 0
        self._last_curvature = 0.0
        self._last_menger_kappa = 0.0
        self._ema_menger_kappa = 0.0
        self._last_heading_error = 0.0
        self._active_top_ratio = self.trapezoid_top_width_ratio
        self._active_bot_ratio = self.trapezoid_bottom_width_ratio
        self._last_left_border_bev = []
        self._last_right_border_bev = []
        self._last_left_curb_clearance = 1.0
        self._last_right_curb_clearance = 1.0
        self._ema_left_curb_m = None
        self._ema_right_curb_m = None
        self._polarity_lock = None
        self._polarity_switch_streak = 0
        self._ref_roadbed_lab = None
        self._low_rb_streak = 0

    def update_calibration(self, camera_center_offset_px: float | None = None) -> None:
        """Update runtime camera optical center offset (separated from mechanical steering trim)."""
        if camera_center_offset_px is not None:
            self.camera_center_offset_px = float(np.clip(camera_center_offset_px, -45.0, 45.0))

    def _get_trapezoid_mask(self, width: int, roi_h: int, wide_hairpin: bool = False) -> np.ndarray:
        """Return cached perspective-matched trapezoidal binary mask (wide enough to never blind curbs)."""
        mode = "wide" if wide_hairpin else "narrow"
        key = (width, roi_h, mode)
        if wide_hairpin:
            top_r = max(self.trapezoid_top_width_ratio, 0.94)
            bot_r = max(self.trapezoid_bottom_width_ratio, 0.98)
        else:
            top_r = self.trapezoid_top_width_ratio
            bot_r = self.trapezoid_bottom_width_ratio
        self._active_top_ratio = top_r
        self._active_bot_ratio = bot_r

        if key in self._trapezoid_mask_cache:
            return self._trapezoid_mask_cache[key]

        top_half = 0.5 * float(np.clip(top_r, 0.30, 0.98))
        bot_half = 0.5 * float(np.clip(bot_r, 0.55, 1.0))
        pts = np.array([
            [int(round(width * (0.5 - top_half))), 0],
            [int(round(width * (0.5 + top_half))), 0],
            [int(round(width * (0.5 + bot_half))), roi_h - 1],
            [int(round(width * (0.5 - bot_half))), roi_h - 1],
        ], dtype=np.int32)
        mask = np.zeros((roi_h, width), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        self._trapezoid_mask_cache[key] = mask
        return mask

    def _get_bev_matrices(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray, int]:
        """Compute (or return cached) perspective transform matrices for ROI -> BEV."""
        key = (width, height)
        if key in self._homography_cache:
            return self._homography_cache[key]

        roi_top_y = int(round(height * (1.0 - self.roi_bottom_ratio)))
        roi_h = max(1, height - roi_top_y)

        src = np.float32([
            [width * 0.22, roi_h * 0.04],
            [width * 0.78, roi_h * 0.04],
            [width * 0.98, roi_h * 0.96],
            [width * 0.02, roi_h * 0.96],
        ])
        dst = np.float32([
            [self.BEV_W * 0.16, 0.0],
            [self.BEV_W * 0.84, 0.0],
            [self.BEV_W * 0.84, float(self.BEV_H)],
            [self.BEV_W * 0.16, float(self.BEV_H)],
        ])

        m_fwd = cv2.getPerspectiveTransform(src, dst)
        m_inv = cv2.getPerspectiveTransform(dst, src)
        self._homography_cache[key] = (m_fwd, m_inv, roi_top_y)
        return m_fwd, m_inv, roi_top_y

    def _canonicalize_bev_polarity(self, bev_raw_gray: np.ndarray, bev_clahe: np.ndarray) -> tuple[np.ndarray, str]:
        """Canonicalize polarity from near-bumper bottom 55% with strong hysteresis (prevents board-edge flips)."""
        valid_mask = bev_raw_gray > 0
        # Evaluate polarity ONLY on lower 55% of BEV (near-bumper roadbed, never upper dark room floor!)
        near_mask = valid_mask.copy()
        near_mask[: int(self.BEV_H * 0.45), :] = False
        eval_mask = near_mask if int(np.count_nonzero(near_mask)) >= 80 else valid_mask

        _, raw_pol = canonicalize_gray_polarity(
            raw_gray=bev_raw_gray,
            enhanced_gray=bev_clahe,
            valid_mask=eval_mask,
            min_contrast_delta=self.min_contrast_delta,
            polarity_mode=self.polarity_mode,
        )
        if self.polarity_mode != "auto":
            return canonicalize_gray_polarity(
                raw_gray=bev_raw_gray,
                enhanced_gray=bev_clahe,
                valid_mask=valid_mask,
                min_contrast_delta=self.min_contrast_delta,
                polarity_mode=self.polarity_mode,
            )

        if self._polarity_lock is None:
            self._polarity_lock = raw_pol
            self._polarity_switch_streak = 0
        elif raw_pol != self._polarity_lock:
            self._polarity_switch_streak += 1
            if self._polarity_switch_streak >= 15:
                self._polarity_lock = raw_pol
                self._polarity_switch_streak = 0
        else:
            self._polarity_switch_streak = 0

        return canonicalize_gray_polarity(
            raw_gray=bev_raw_gray,
            enhanced_gray=bev_clahe,
            valid_mask=valid_mask,
            min_contrast_delta=self.min_contrast_delta,
            polarity_mode=self._polarity_lock,
        )

    def _extract_roadbed_surface_mask(self, roi_bgr: np.ndarray) -> tuple[np.ndarray | None, float, float]:
        """Universal Bright-OR-Colored roadbed segmentation (handles pink/colored AND white poster boards!).

        Excludes bottom-10% purple-LED zone from seed sampling and masks out dark room floor / chair legs.
        Returns (surface_mask_or_None, roadbed_ratio, roadbed_cx_norm).
        """
        rh, rw = roi_bgr.shape[:2]
        if rh < 20 or rw < 20:
            return None, 1.0, 0.0
        # Run smooth roadbed segmentation at half resolution (4x faster, identical accuracy)
        small_w = max(40, rw // 2)
        small_h = max(24, rh // 2)
        roi_small = cv2.resize(roi_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(roi_small, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Exclude bottom 10% (S13b purple LED glow zone) from roadbed seed sampling
        led_cut = max(int(small_h * 0.72), int(small_h * (1.0 - self.purple_led_bottom_ratio * 1.4)))
        seed_top = int(small_h * 0.45)
        seed = lab[seed_top:led_cut, int(small_w * 0.25) : int(small_w * 0.75)]
        if seed.size < 40:
            return None, 1.0, 0.0

        l_vals = seed[:, :, 0].ravel()
        ab_vals = seed[:, :, 1:3].reshape(-1, 2)
        med_l = float(np.percentile(l_vals, 70.0))
        med_ab = np.median(ab_vals, axis=0)
        chroma_strength = float(np.hypot(med_ab[0] - 128.0, med_ab[1] - 128.0))

        # Use locked reference track surface color if established (so driving off onto a bright beige floor
        # NEVER fools the tracker into thinking the floor is a white poster board!).
        if self._ref_roadbed_lab is not None:
            ref_l, ref_a, ref_b = self._ref_roadbed_lab
            ref_ab = np.array([ref_a, ref_b], dtype=np.float32)
            ref_chroma = float(np.hypot(ref_a - 128.0, ref_b - 128.0))
            dist_ab = np.linalg.norm(lab[:, :, 1:3] - ref_ab, axis=2)
            if ref_chroma >= 10.0:
                mask = (dist_ab <= 22.0).astype(np.uint8) * 255
            else:
                l_chan = lab[:, :, 0]
                l_floor = max(85.0, min(ref_l - 68.0, med_l - 38.0))
                mask = ((l_chan >= l_floor) & (dist_ab <= 18.0)).astype(np.uint8) * 255
        elif chroma_strength >= 10.0:
            # Colored poster board (pink, blue, yellow, green)
            dist_ab = np.linalg.norm(lab[:, :, 1:3] - med_ab, axis=2)
            mask = (dist_ab <= 17.5).astype(np.uint8) * 255
        elif med_l >= 130.0:
            # Neutral bright/white poster board -> segment bright uniform surface vs floor/chairs!
            l_chan = lab[:, :, 0]
            dist_ab = np.linalg.norm(lab[:, :, 1:3] - med_ab, axis=2)
            l_floor = max(95.0, med_l - 38.0)
            mask = ((l_chan >= l_floor) & (dist_ab <= 12.0)).astype(np.uint8) * 255
        else:
            return None, 1.0, 0.0

        # Store candidate roadbed LAB for latching once real track curbs/dashes are confirmed
        self._cand_roadbed_lab = (med_l, float(med_ab[0]), float(med_ab[1]))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._road_open_kernel)

        # Keep dominant roadbed component connected to the lower half
        num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_cc > 1:
            bottom_band = cc_labels[int(small_h * 0.50) :, :]
            valid_cc = {int(v) for v in np.unique(bottom_band) if v > 0}
            if valid_cc:
                best_cc = max(valid_cc, key=lambda idx: int(cc_stats[idx, cv2.CC_STAT_AREA]))
                mask = (cc_labels == best_cc).astype(np.uint8) * 255

        ys_r, xs_r = np.where(mask > 0)
        roadbed_ratio = float(len(xs_r)) / float(max(1, small_h * small_w))
        if roadbed_ratio < 0.04 and self._ref_roadbed_lab is not None:
            self._low_rb_streak += 1
            if self._low_rb_streak >= 30:
                self._ref_roadbed_lab = None
                self._low_rb_streak = 0
        else:
            self._low_rb_streak = 0
        roadbed_cx_norm = (
            float(np.clip((float(np.mean(xs_r)) - small_w * 0.5) / max(1.0, small_w * 0.5), -1.0, 1.0))
            if len(xs_r) >= 15
            else 0.0
        )

        # Erode inward so poster-board-to-floor outer boundary never triggers top-hat as a fake line
        mask_full = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
        eroded = cv2.erode(mask_full, self._road_erode_kernel, iterations=1)
        if float(np.mean(eroded > 0)) < 0.08:
            return None, roadbed_ratio, roadbed_cx_norm
        return eroded, roadbed_ratio, roadbed_cx_norm

    def _extract_white_mask_gray(
        self,
        bev_gray: np.ndarray,
        is_dark_on_light: bool = False,
        bev_surface_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract lane markings from canonicalized BEV grayscale."""
        valid_mask = bev_gray > 0
        if bev_surface_mask is not None:
            valid_mask = valid_mask & (bev_surface_mask > 0)
        valid_vals = bev_gray[valid_mask]
        if valid_vals.size < self.min_lane_pixels:
            self._last_raw_mask = np.zeros_like(bev_gray)
            return np.zeros_like(bev_gray)

        p_med = float(np.median(valid_vals))
        p_high = float(np.percentile(valid_vals, 98.5))
        if (p_high - p_med) < self.min_contrast_delta and not is_dark_on_light:
            self._last_raw_mask = np.zeros_like(bev_gray)
            return np.zeros_like(bev_gray)

        if is_dark_on_light:
            # Elliptical top-hat isolates thin marker lines at all angles (0..180 deg)
            # and rejects low-frequency shadows & purple LED bottom glow
            tophat = cv2.morphologyEx(bev_gray, cv2.MORPH_TOPHAT, self._tophat_kernel)
            tophat[~valid_mask] = 0
            th_vals = tophat[valid_mask]
            if th_vals.size < self.min_lane_pixels or float(np.percentile(th_vals, 99.0)) < 22.0:
                self._last_raw_mask = np.zeros_like(bev_gray)
                return np.zeros_like(bev_gray)
            otsu_t, _ = cv2.threshold(th_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = max(24.0, min(140.0, float(otsu_t) * 0.88))
            _, white_mask = cv2.threshold(tophat, thresh, 255, cv2.THRESH_BINARY)
            # 2x2 opening removes 1px noise/bridges (keeps pink+LED stress at 0/0)
            # while preserving 2px-wide thin marker curbs (19:09 real track)!
            raw_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
            self._last_raw_mask = raw_mask
            return cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, self._vert_close_kernel)
        else:
            otsu_t, _ = cv2.threshold(valid_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = max(self.white_min_threshold, min(238.0, 0.65 * float(otsu_t) + 0.35 * p_high))
            _, white_mask = cv2.threshold(bev_gray, thresh, 255, cv2.THRESH_BINARY)
            raw_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._morph_kernel)
            self._last_raw_mask = raw_mask
            return cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, self._vert_close_kernel)

    def _extract_red_mask_bgr(self, bev_bgr: np.ndarray) -> np.ndarray:
        """Extract red curb mask in BEV space."""
        hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
        red_1 = cv2.inRange(hsv, self.red_hsv_low_1, self.red_hsv_high_1)
        red_2 = cv2.inRange(hsv, self.red_hsv_low_2, self.red_hsv_high_2)
        red_mask = cv2.bitwise_or(red_1, red_2)
        return cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, self._morph_kernel)

    def _predict_poly_ego_motion(
        self,
        poly: np.ndarray,
        last_steer_norm: float,
        last_speed_mps: float,
        dt: float,
    ) -> np.ndarray:
        """Propagate previous BEV centerline polynomial forward using bicycle-model ego motion."""
        if last_speed_mps <= 0.02 or dt <= 1e-4:
            return poly.copy()
        dt_c = min(float(dt), 0.12)
        steer_rad = float(np.clip(last_steer_norm, -1.0, 1.0)) * self.max_steer_rad
        ds_m = last_speed_mps * dt_c
        dyaw = (last_speed_mps / max(0.01, self.wheelbase_m)) * math.tan(steer_rad) * dt_c
        ds_px = ds_m * self._px_per_m

        # Transform sampled points from t-1 car frame into t car frame (origin at bottom-center)
        ys = np.linspace(15.0, self.BEV_H - 10.0, 14, dtype=np.float64)
        a, b, c = float(poly[0]), float(poly[1]), float(poly[2])
        xs = a * (ys ** 2) + b * ys + c

        cx0 = self.BEV_W * 0.5 + self.camera_center_offset_px
        # Forward coordinate z = BEV_H - y, lateral coordinate u = x - cx0
        z = self.BEV_H - ys
        u = xs - cx0
        # Ego moved forward by ds_px and rotated right by dyaw
        z_rel = z - ds_px
        cos_d = math.cos(dyaw)
        sin_d = math.sin(dyaw)
        z_new = cos_d * z_rel + sin_d * u
        u_new = -sin_d * z_rel + cos_d * u

        ys_new = self.BEV_H - z_new
        xs_new = cx0 + u_new
        valid = (ys_new >= 0.0) & (ys_new <= self.BEV_H) & (xs_new >= -40.0) & (xs_new <= self.BEV_W + 40.0)
        if int(np.count_nonzero(valid)) < 4:
            return poly.copy()
        deg = 2 if int(np.count_nonzero(valid)) >= 6 else 1
        fit = np.polyfit(ys_new[valid], xs_new[valid], deg)
        if deg == 1:
            return np.array([0.0, float(fit[0]), float(fit[1])], dtype=np.float64)
        return np.array([float(np.clip(fit[0], -0.0018, 0.0018)), float(np.clip(fit[1], -1.6, 1.6)), float(fit[2])], dtype=np.float64)

    def _build_curb_wall_mask(
        self,
        raw_mask: np.ndarray,
        red_curb_zone: np.ndarray | None,
        is_dark_on_light: bool,
        pred_poly: np.ndarray | None,
    ) -> np.ndarray:
        """Build a full-width binary curb wall mask (red/white asphalt curbs or solid dark borders)."""
        wall = np.zeros((self.BEV_H, self.BEV_W), dtype=np.uint8)
        if red_curb_zone is not None:
            wall = cv2.bitwise_or(wall, red_curb_zone)
            # Absorb any white curb block that touches/overlaps the red curb zone into curb_wall_mask!
            if raw_mask is not None and int(np.count_nonzero(raw_mask)) > 0:
                w_num, w_labels, _, _ = cv2.connectedComponentsWithStats(raw_mask, connectivity=8)
                if w_num > 1:
                    touching = np.unique(w_labels[red_curb_zone > 0])
                    if touching.size > 0:
                        lut = np.zeros(w_num, dtype=np.uint8)
                        for lbl in touching:
                            if lbl > 0:
                                lut[lbl] = 255
                        wall = cv2.bitwise_or(wall, lut[w_labels])
            return wall

        if not is_dark_on_light or raw_mask is None:
            return wall

        # On dark-on-light poster boards, heal tiny 1-3px marker gaps in curbs before classifying
        curb_src = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, self._curb_gap_kernel)
        num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(curb_src, connectivity=8)
        if num_cc <= 1:
            return wall

        # Geometric Curb vs Dash Classification (100% immune to thick near-field dashes!):
        # A solid curb is a LONG continuous curve (diagonal >= 66 px, height >= 58 px, or width >= 74 px).
        # NEVER use `area > 210` (thick near-field dashes have high area but short length ~25-40px!).
        # NEVER exempt a long continuous border just because it drifted near the center!
        solid_cands: list[tuple[int, float]] = []
        dash_count = 0
        cx_center = self.BEV_W * 0.5 + self.camera_center_offset_px
        for lbl in range(1, num_cc):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 24:
                continue
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            diag = math.hypot(float(bw), float(bh))
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            ref_x = (
                float(pred_poly[0] * cy * cy + pred_poly[1] * cy + pred_poly[2])
                if pred_poly is not None
                else cx_center
            )
            dist_from_center = abs(cx - ref_x)
            is_long_border = diag >= 66.0 or bh >= 58 or bw >= 74
            if is_long_border:
                solid_cands.append((lbl, dist_from_center))
            else:
                dash_count += 1

        # If ONLY 1 solid line and 0 dashes exist near the center, it's a solid centerline (unit test / single line)
        if len(solid_cands) == 1 and dash_count == 0 and solid_cands[0][1] < self.BEV_W * 0.34:
            return wall

        wall_lut = np.zeros(num_cc, dtype=np.uint8)
        for lbl, _dist_c in solid_cands:
            wall_lut[lbl] = 255
        wall = wall_lut[labels]
        return wall

    def _propagate_ego_corridor(
        self,
        curb_wall_mask: np.ndarray,
        pred_poly: np.ndarray | None,
        dash_mask: np.ndarray | None = None,
        wall_inflate_px: int = 0,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]], float]:
        """Bottom-up bumper-anchored topological ego-corridor propagation.

        Features:
        - Dash-aware bumper seeding when car rides on/across a curb (prevents flooding empty infield!).
        - Monotonic jump rejection on curb polylines (eliminates jagged inward spikes).
        - Dead-end horizontal corner-wall detector (`corner_wall_dir`: -1=opens left, +1=opens right).
        """
        corridor_mask = np.zeros((self.BEV_H, self.BEV_W), dtype=np.uint8)
        left_pts: list[tuple[float, float]] = []
        right_pts: list[tuple[float, float]] = []
        corner_wall_dir = 0.0

        has_walls = int(np.count_nonzero(curb_wall_mask)) >= 20
        if not has_walls:
            corridor_mask[:, :] = 255
            return corridor_mask, left_pts, right_pts, corner_wall_dir

        cx_default = self.BEV_W * 0.5 + self.camera_center_offset_px
        seed_x = int(np.clip(round(cx_default), 8, self.BEV_W - 9))

        # Dash-aware bumper check: if a curb wall is within ±28px of bumper center (car riding curb!),
        # verify which side of the wall actually holds the lane dashes so we never flood the empty infield!
        if dash_mask is not None:
            bot_band = curb_wall_mask[int(self.BEV_H * 0.72) :, max(0, seed_x - 28) : min(self.BEV_W, seed_x + 29)]
            if int(np.count_nonzero(bot_band)) >= 12:
                left_dash = int(np.count_nonzero(dash_mask[int(self.BEV_H * 0.35) :, : max(1, seed_x - 10)]))
                right_dash = int(np.count_nonzero(dash_mask[int(self.BEV_H * 0.35) :, min(self.BEV_W - 1, seed_x + 10) :]))
                if right_dash > max(45, left_dash * 2):
                    seed_x = min(self.BEV_W - 12, seed_x + 38)
                elif left_dash > max(45, right_dash * 2):
                    seed_x = max(12, seed_x - 38)

        prev_l = 0
        prev_r = self.BEV_W - 1
        step = 2
        row_counter = 0
        top_reached_y = self.BEV_H - 1
        last_lx_rec: float | None = None
        last_rx_rec: float | None = None

        for y in range(self.BEV_H - 1, -1, -step):
            row = curb_wall_mask[y]
            if row[seed_x] > 0:
                open_xs = np.where(row[prev_l : prev_r + 1] == 0)[0]
                blocked_by_wall = open_xs.size == 0
                next_seed = seed_x
                if not blocked_by_wall:
                    left_open = np.where(row[:seed_x] == 0)[0]
                    right_open = np.where(row[seed_x + 1 :] == 0)[0]
                    w_l = int(left_open[-1]) + 1 if left_open.size > 0 else 0
                    w_r = int(seed_x + 1 + right_open[0]) - 1 if right_open.size > 0 else (self.BEV_W - 1)
                    wall_span = w_r - w_l + 1
                    candidates = open_xs + prev_l
                    next_seed = int(candidates[int(np.argmin(np.abs(candidates - seed_x)))])
                    if wall_span >= 45 and abs(next_seed - seed_x) > 55:
                        blocked_by_wall = True

                if blocked_by_wall:
                    # Horizontal outer wall dead-ending the corridor: infer direction from corridor-anchored dashes & which curb opened first
                    if y > int(self.BEV_H * 0.16):
                        y_w0 = max(0, y - 35)
                        y_d1 = min(self.BEV_H, y + 75)
                        d_l, d_r = 0, 0
                        if dash_mask is not None:
                            corridor_expanded = cv2.dilate(corridor_mask, self._road_close_kernel, iterations=1)
                            in_dash = cv2.bitwise_and(dash_mask, corridor_expanded)
                            d_l = int(np.count_nonzero(in_dash[y_w0:y_d1, : max(1, seed_x)]))
                            d_r = int(np.count_nonzero(in_dash[y_w0:y_d1, min(self.BEV_W - 1, seed_x) :]))
                        min_y_l = min((py for _, py in left_pts), default=float(self.BEV_H))
                        min_y_r = min((py for _, py in right_pts), default=float(self.BEV_H))
                        curb_open_bias = (min_y_r - min_y_l) / float(self.BEV_H)
                        score_dir = curb_open_bias * 2.2 + 0.004 * (d_r - d_l)
                        if abs(score_dir) > 0.25:
                            corner_wall_dir = 1.0 if score_dir > 0.0 else -1.0
                    break
                seed_x = next_seed

            left_walls = np.where(row[:seed_x] > 0)[0]
            right_walls = np.where(row[seed_x + 1 :] > 0)[0]

            hit_l = left_walls.size > 0
            hit_r = right_walls.size > 0
            lx = int(left_walls[-1]) if hit_l else 0
            rx = int(seed_x + 1 + right_walls[0]) if hit_r else (self.BEV_W - 1)

            if (rx - lx) < 26 and y < int(self.BEV_H * 0.65):
                break

            top_reached_y = y
            y0 = max(0, y - step + 1)
            corridor_mask[y0 : y + 1, lx : rx + 1] = 255

            if row_counter % 8 == 0:
                if hit_l and lx > 3:
                    lx_adj = float(max(0, lx - wall_inflate_px))
                    if last_lx_rec is None or abs(lx_adj - last_lx_rec) <= 32.0:
                        left_pts.append((lx_adj, float(y)))
                        last_lx_rec = lx_adj
                if hit_r and rx < self.BEV_W - 4:
                    rx_adj = float(min(self.BEV_W - 1, rx + wall_inflate_px))
                    if last_rx_rec is None or abs(rx_adj - last_rx_rec) <= 32.0:
                        right_pts.append((rx_adj, float(y)))
                        last_rx_rec = rx_adj
            row_counter += 1

            mid_cur = 0.5 * (lx + rx)
            if pred_poly is not None:
                px_pred = float(pred_poly[0] * y * y + pred_poly[1] * y + pred_poly[2])
                if lx + 4 <= px_pred <= rx - 4:
                    mid_cur = 0.65 * mid_cur + 0.35 * px_pred
            seed_x = int(np.clip(round(mid_cur), lx, rx))
            prev_l, prev_r = lx, rx

        left_pts.reverse()
        right_pts.reverse()
        return corridor_mask, left_pts, right_pts, corner_wall_dir

    @staticmethod
    def _segment_crosses_wall(wall_mask: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> bool:
        """Pixel-exact line-of-sight barrier check (never misses thin curbs!)."""
        dist = float(math.hypot(x1 - x0, y1 - y0))
        steps = max(4, int(math.ceil(dist)))
        h, w = wall_mask.shape[:2]
        ts = np.linspace(0.08, 0.92, steps)
        xs = np.clip(np.round(x0 + ts * (x1 - x0)).astype(np.int32), 0, w - 1)
        ys = np.clip(np.round(y0 + ts * (y1 - y0)).astype(np.int32), 0, h - 1)
        return bool(np.any(wall_mask[ys, xs] > 0))

    def _select_ego_centerline_mask(
        self,
        cand_mask: np.ndarray,
        curb_wall_mask: np.ndarray,
        pred_poly: np.ndarray | None,
    ) -> np.ndarray:
        """Select bumper-anchored ego centerline dashes strictly inside ego corridor."""
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
        if num_labels <= 1:
            return np.zeros_like(cand_mask)

        cx_default = self.BEV_W * 0.5 + self.camera_center_offset_px
        has_prev = pred_poly is not None and self._jump_reject_streak < 6
        candidates: list[tuple[int, float]] = []

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 24:
                continue
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            # Reject round doodles/blobs and wide horizontal start/finish checkered bars
            min_side = min(bw, bh)
            max_side = max(bw, bh)
            if min_side > 22 and (max_side / max(1.0, float(min_side))) < 1.75:
                continue
            if bw > 105 and bw > 3.2 * max(1, bh) and cy > self.BEV_H * 0.55:
                continue
            ref_x = (
                float(pred_poly[0] * cy * cy + pred_poly[1] * cy + pred_poly[2])
                if has_prev and pred_poly is not None
                else cx_default
            )
            pred_dist = abs(cx - ref_x)
            center_dist = abs(cx - cx_default)

            # Strong temporal continuity gate when locked; bumper proximity always prioritized!
            if has_prev and pred_dist > self.max_lateral_jump_px and center_dist > self.BEV_W * 0.28:
                continue

            bottom_penalty = 0.35 * max(0.0, self.BEV_H * 0.90 - cy)
            if has_prev and abs(ref_x - cx_default) > self.BEV_W * 0.34:
                # Edge-lock escape: if prediction drifted to screen edge, let centered corridor dashes recover lock
                score = 0.35 * pred_dist + 0.65 * center_dist + bottom_penalty
            elif has_prev:
                # Continuity dominates over static screen center (fixes adjacent-lane jumping!)
                score = 0.72 * pred_dist + 0.28 * center_dist + bottom_penalty
            else:
                score = center_dist + bottom_penalty
            candidates.append((lbl, score))

        if not candidates:
            if has_prev:
                self._jump_reject_streak += 1
                if self._jump_reject_streak >= 6:
                    self._ema_poly = None
            return np.zeros_like(cand_mask)

        best_lbl, _ = min(candidates, key=lambda item: item[1])
        valid_labels = [best_lbl]
        all_lbls = [lbl for lbl, _ in candidates]
        has_wall = int(np.count_nonzero(curb_wall_mask)) >= 20

        if len(all_lbls) > 1:
            visited = {best_lbl}
            # Chain forward (upward / into 90-deg turns) with pixel-exact curb barrier
            cur_x, cur_y = float(centroids[best_lbl][0]), float(centroids[best_lbl][1])
            dir_x, dir_y = 0.0, -1.0
            has_dir = False
            for _ in range(10):
                best_next = None
                best_cost = 1e9
                for cand in all_lbls:
                    if cand in visited:
                        continue
                    nx, ny = float(centroids[cand][0]), float(centroids[cand][1])
                    vx, vy = nx - cur_x, ny - cur_y
                    step_dist = float(math.hypot(vx, vy))
                    if step_dist < 6.0 or step_dist > 95.0 or vy > 10.0:
                        continue
                    if has_wall and self._segment_crosses_wall(curb_wall_mask, cur_x, cur_y, nx, ny):
                        continue
                    ux, uy = vx / step_dist, vy / step_dist
                    if has_dir:
                        align = ux * dir_x + uy * dir_y
                        if align < 0.28:
                            continue
                        angle_pen = (1.0 - align) * 45.0
                    else:
                        angle_pen = abs(ux) * 18.0
                    cost = step_dist + angle_pen
                    if cost < best_cost:
                        best_cost = cost
                        best_next = cand
                if best_next is None:
                    break
                nx, ny = float(centroids[best_next][0]), float(centroids[best_next][1])
                vx, vy = nx - cur_x, ny - cur_y
                norm = max(1e-6, float(math.hypot(vx, vy)))
                dir_x, dir_y = vx / norm, vy / norm
                has_dir = True
                cur_x, cur_y = nx, ny
                visited.add(best_next)
                valid_labels.append(best_next)

            # Chain downward (toward bumper) ALSO with pixel-exact curb barrier!
            cur_x, cur_y = float(centroids[best_lbl][0]), float(centroids[best_lbl][1])
            for _ in range(5):
                best_next = None
                best_cost = 1e9
                for cand in all_lbls:
                    if cand in visited:
                        continue
                    nx, ny = float(centroids[cand][0]), float(centroids[cand][1])
                    dy = ny - cur_y
                    dx = abs(nx - cur_x)
                    if dy < 4.0 or dy > 95.0 or dx > 52.0:
                        continue
                    if has_wall and self._segment_crosses_wall(curb_wall_mask, cur_x, cur_y, nx, ny):
                        continue
                    cost = dx + 0.45 * dy
                    if cost < best_cost:
                        best_cost = cost
                        best_next = cand
                if best_next is None:
                    break
                cur_x, cur_y = float(centroids[best_next][0]), float(centroids[best_next][1])
                visited.add(best_next)
                valid_labels.append(best_next)

        self._jump_reject_streak = 0
        keep_lut = np.zeros(num_labels, dtype=np.uint8)
        for lbl in valid_labels:
            keep_lut[lbl] = 255
        return keep_lut[labels]

    def _fit_row_binned_poly(self, pts_y: np.ndarray, pts_x: np.ndarray) -> tuple[np.ndarray, float]:
        """Fit a regularized polynomial on row-binned medians (immune to thick near-field bias & noise)."""
        bin_ys: list[float] = []
        bin_xs: list[float] = []
        bin_h = 15
        for y0 in range(0, self.BEV_H, bin_h):
            m = (pts_y >= y0) & (pts_y < y0 + bin_h)
            if int(np.count_nonzero(m)) >= 3:
                bin_ys.append(float(np.median(pts_y[m])))
                bin_xs.append(float(np.median(pts_x[m])))

        if len(bin_ys) < 2:
            # Fallback to direct fit if very short vertical span
            x_med = float(np.median(pts_x))
            return np.array([0.0, 0.0, x_med], dtype=np.float64), 0.0

        by = np.array(bin_ys, dtype=np.float64)
        bx = np.array(bin_xs, dtype=np.float64)

        # Compute 2D Menger curvature from near/mid/far bins
        menger_k = 0.0
        if len(by) >= 3 and (float(by[-1] - by[0]) >= 24.0):
            p1 = (float(bx[-1]), float(by[-1]))
            mid_i = len(by) // 2
            p2 = (float(bx[mid_i]), float(by[mid_i]))
            p3 = (float(bx[0]), float(by[0]))
            d12 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            d23 = math.hypot(p3[0] - p2[0], p3[1] - p2[1])
            d13 = math.hypot(p3[0] - p1[0], p3[1] - p1[1])
            denom = d12 * d23 * d13
            if denom > 1e-3:
                cross = (p2[0] - p1[0]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[0] - p2[0])
                menger_k = float(np.clip((-2.0 * cross / denom) * self.BEV_H, -2.5, 2.5))

        y_span = float(by[-1] - by[0])
        if len(by) >= 4 and y_span >= self.BEV_H * 0.24:
            # Lightly regularized quadratic fit so 90-deg turns preserve true curvature without flattening!
            yn = (by - self.BEV_H * 0.5) / (self.BEV_H * 0.5)
            X = np.stack([yn ** 2, yn, np.ones_like(yn)], axis=1)
            reg = np.diag([0.008, 0.002, 0.0])
            w = np.linalg.solve(X.T @ X + reg, X.T @ bx)
            s = self.BEV_H * 0.5
            a_px = float(w[0]) / (s * s)
            b_px = float(w[1]) / s - 2.0 * float(w[0]) / s
            c_px = float(w[0]) - float(w[1]) + float(w[2])
            coeffs = np.array(
                [float(np.clip(a_px, -0.0032, 0.0032)), float(np.clip(b_px, -1.8, 1.8)), c_px],
                dtype=np.float64,
            )
        else:
            fit = np.polyfit(by, bx, 1)
            coeffs = np.array([0.0, float(np.clip(fit[0], -1.8, 1.8)), float(fit[1])], dtype=np.float64)

        return coeffs, menger_k

    def _fit_from_curbs(
        self,
        left_pts: list[tuple[float, float]],
        right_pts: list[tuple[float, float]],
    ) -> tuple[np.ndarray | None, float]:
        """Symmetric curb-to-centerline fallback (works on BOTH dark-on-light poster board & red/white asphalt)."""
        has_l = len(left_pts) >= 2
        has_r = len(right_pts) >= 2
        if not has_l and not has_r:
            return None, 0.0

        est_y: list[float] = []
        est_x: list[float] = []
        half_w = 0.5 * self._track_width_bev

        if has_l and has_r:
            l_arr = np.array(left_pts, dtype=np.float64)
            r_arr = np.array(right_pts, dtype=np.float64)
            y_min = max(float(l_arr[:, 1].min()), float(r_arr[:, 1].min()))
            y_max = min(float(l_arr[:, 1].max()), float(r_arr[:, 1].max()))
            if y_max - y_min >= 20.0:
                ys_sample = np.linspace(y_min, y_max, 8)
                lx_interp = np.interp(ys_sample, l_arr[:, 1], l_arr[:, 0])
                rx_interp = np.interp(ys_sample, r_arr[:, 1], r_arr[:, 0])
                for yv, lxv, rxv in zip(ys_sample, lx_interp, rx_interp):
                    est_y.append(float(yv))
                    est_x.append(0.5 * (float(lxv) + float(rxv)))
            else:
                for lx, ly in left_pts:
                    est_y.append(ly)
                    est_x.append(lx + half_w)
                for rx, ry in right_pts:
                    est_y.append(ry)
                    est_x.append(rx - half_w)
        elif has_l:
            for lx, ly in left_pts:
                est_y.append(ly)
                est_x.append(lx + half_w)
        else:
            for rx, ry in right_pts:
                est_y.append(ry)
                est_x.append(rx - half_w)

        if len(est_y) < 2:
            return None, 0.0

        coeffs, menger_k = self._fit_row_binned_poly(np.array(est_y), np.array(est_x))
        self._last_menger_kappa = menger_k
        conf = min(0.78, 0.32 + 0.05 * len(est_y))
        return coeffs, conf

    @staticmethod
    def _detect_checkered_finish(bev_gray: np.ndarray) -> bool:
        """Detect true 2D alternating checkerboard start/finish bar (rejects 1D curbs/dashes)."""
        band = bev_gray[int(bev_gray.shape[0] * 0.65) : int(bev_gray.shape[0] * 0.88), int(bev_gray.shape[1] * 0.25) : int(bev_gray.shape[1] * 0.75)]
        if band.shape[0] < 8 or band.size < 200:
            return False
        mid_row = band.shape[0] // 2
        top_prof = np.mean(band[:mid_row, :], axis=0)
        bot_prof = np.mean(band[mid_row:, :], axis=0)
        if float(np.max(top_prof) - np.min(top_prof)) < 75.0 or float(np.max(bot_prof) - np.min(bot_prof)) < 75.0:
            return False
        top_trans = int(np.count_nonzero((top_prof > 0.5 * (float(np.max(top_prof)) + float(np.min(top_prof))))[1:] != (top_prof > 0.5 * (float(np.max(top_prof)) + float(np.min(top_prof))))[:-1]))
        bot_trans = int(np.count_nonzero((bot_prof > 0.5 * (float(np.max(bot_prof)) + float(np.min(bot_prof))))[1:] != (bot_prof > 0.5 * (float(np.max(bot_prof)) + float(np.min(bot_prof))))[:-1]))
        if top_trans < 6 or bot_trans < 6:
            return False
        if float(np.std(top_prof)) < 1e-3 or float(np.std(bot_prof)) < 1e-3:
            return False
        corr = float(np.corrcoef(top_prof, bot_prof)[0, 1])
        return corr < -0.25

    def _build_bev_debug_img(
        self,
        ego_corridor: np.ndarray,
        curb_wall_mask: np.ndarray,
        left_pts: list[tuple[float, float]],
        right_pts: list[tuple[float, float]],
        poly: np.ndarray | None,
    ) -> np.ndarray:
        """Render a compact 160x120 BEV Corridor PiP image for live HUD diagnostics."""
        vis = np.full((self.BEV_H, self.BEV_W, 3), (26, 28, 34), dtype=np.uint8)
        vis[ego_corridor > 0] = (48, 66, 54)      # muted sage drivable corridor
        vis[curb_wall_mask > 0] = (55, 85, 225)   # red-orange curb barriers

        for pts_list, col in ((left_pts, (40, 140, 255)), (right_pts, (40, 140, 255))):
            if len(pts_list) >= 2:
                arr = np.array(pts_list, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [arr], False, col, 3, cv2.LINE_AA)

        if poly is not None:
            ys = np.linspace(12.0, self.BEV_H - 8.0, 18)
            xs = np.clip(poly[0] * ys * ys + poly[1] * ys + poly[2], 0, self.BEV_W - 1)
            pts = np.stack([xs, ys], axis=1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], False, self.overlay_path_color, 3, cv2.LINE_AA)

        # Car front-center marker
        cx = int(np.clip(round(self.BEV_W * 0.5 + self.camera_center_offset_px), 4, self.BEV_W - 5))
        cv2.circle(vis, (cx, self.BEV_H - 10), 6, (255, 220, 80), -1, cv2.LINE_AA)
        return cv2.resize(vis, (160, 120), interpolation=cv2.INTER_AREA)

    def process_frame(
        self,
        frame: np.ndarray,
        last_steer_norm: float = 0.0,
        last_speed_mps: float = 0.0,
        dt: float = 1.0 / 30.0,
        render_bev_pip: bool = False,
    ) -> LaneResult:
        """Process one BGR frame and return lane perception, physical corridor metrics, and overlay points."""
        t0 = cv2.getTickCount()
        height, width = frame.shape[:2]
        roi_top_y = int(round(height * (1.0 - self.roi_bottom_ratio)))
        roi_raw = frame[roi_top_y:height, :]
        roi_h_raw = roi_raw.shape[0]

        if width > 480 and roi_h_raw >= 48:
            # Cap downscaled width at 320px to match BEV_W=320 and keep vision latency <= 11ms
            proc_w = min(width // 2, 320)
            proc_h = max(96, int(round(height * (proc_w / float(width)))))
            m_fwd, m_inv, proc_top_y = self._get_bev_matrices(proc_w, proc_h)
            proc_roi_h = proc_h - proc_top_y
            roi = cv2.resize(roi_raw, (proc_w, proc_roi_h), interpolation=cv2.INTER_AREA)
            scale_x = width / float(proc_w)
            scale_y = roi_h_raw / float(proc_roi_h)
        else:
            proc_w = width
            m_fwd, m_inv, _ = self._get_bev_matrices(width, height)
            roi = roi_raw
            scale_x = 1.0
            scale_y = 1.0

        roi_h = roi.shape[0]
        roi_gray_raw = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_clahe = np.maximum(self._clahe.apply(roi_gray_raw), 1)
        wide_hairpin = self._last_curvature > 0.30 or abs(self._last_heading_error) > 0.26
        trap_mask = self._get_trapezoid_mask(proc_w, roi_h, wide_hairpin=wide_hairpin)

        roi_raw_masked = cv2.bitwise_and(np.maximum(roi_gray_raw, 1), trap_mask)
        roi_clahe_masked = cv2.bitwise_and(roi_clahe, trap_mask)

        bev_raw_gray = cv2.warpPerspective(roi_raw_masked, m_fwd, (self.BEV_W, self.BEV_H))
        bev_clahe = cv2.warpPerspective(roi_clahe_masked, m_fwd, (self.BEV_W, self.BEV_H))
        bev_canon, polarity = self._canonicalize_bev_polarity(bev_raw_gray, bev_clahe)

        # Single-pass BGR warp for red curbs (asphalt) or roadbed segmentation (poster board)
        bev_surface_mask: np.ndarray | None = None
        red_curb_zone: np.ndarray | None = None
        roadbed_ratio = 1.0
        roadbed_cx_norm = 0.0
        if polarity == "dark_on_light":
            surface_roi_mask, roadbed_ratio, roadbed_cx_norm = self._extract_roadbed_surface_mask(roi)
            if surface_roi_mask is not None:
                bev_surface_mask = cv2.warpPerspective(surface_roi_mask, m_fwd, (self.BEV_W, self.BEV_H))
        else:
            bev_bgr = cv2.warpPerspective(roi, m_fwd, (self.BEV_W, self.BEV_H))
            red_mask = self._extract_red_mask_bgr(bev_bgr)
            if int(np.count_nonzero(red_mask)) >= 20:
                red_curb_zone = cv2.dilate(red_mask, self._red_curb_bridge_kernel, iterations=1)

        white_mask = self._extract_white_mask_gray(
            bev_canon,
            is_dark_on_light=(polarity == "dark_on_light"),
            bev_surface_mask=bev_surface_mask,
        )
        raw_mask = self._last_raw_mask if self._last_raw_mask is not None else white_mask

        # 1. Ego-motion EKF predict of previous centerline
        pred_poly = (
            self._predict_poly_ego_motion(self._ema_poly, last_steer_norm, last_speed_mps, dt)
            if self._ema_poly is not None
            else None
        )

        # 2. Full-width curb wall extraction + Topological Bumper-Anchored Ego-Corridor
        curb_wall_mask = self._build_curb_wall_mask(
            raw_mask=raw_mask,
            red_curb_zone=red_curb_zone,
            is_dark_on_light=(polarity == "dark_on_light"),
            pred_poly=pred_poly,
        )
        # Subtract curb barriers + halo from raw_mask BEFORE vertical closing so curb halos never become dashes
        if int(np.count_nonzero(curb_wall_mask)) > 0:
            curb_excl_mask = cv2.dilate(curb_wall_mask, self._curb_excl_kernel, iterations=1)
        else:
            curb_excl_mask = curb_wall_mask
        raw_dash_mask = cv2.bitwise_and(raw_mask, cv2.bitwise_not(curb_excl_mask))
        dash_only_mask = cv2.morphologyEx(raw_dash_mask, cv2.MORPH_CLOSE, self._vert_close_kernel)
        ego_corridor, left_pts, right_pts, corner_wall_dir = self._propagate_ego_corridor(
            curb_wall_mask,
            pred_poly,
            dash_mask=dash_only_mask,
            wall_inflate_px=10 if red_curb_zone is not None else 0,
        )
        self._last_left_border_bev = left_pts
        self._last_right_border_bev = right_pts

        # Update auto-scaled track width (px) when BOTH real curbs are clearly visible
        curbs_detected_count = int(len(left_pts) >= 2) + int(len(right_pts) >= 2)
        if (
            polarity == "dark_on_light"
            and curbs_detected_count >= 1
            and roadbed_ratio >= 0.35
            and getattr(self, "_cand_roadbed_lab", None) is not None
        ):
            cl, ca, cb = self._cand_roadbed_lab
            if self._ref_roadbed_lab is None:
                self._ref_roadbed_lab = (cl, ca, cb)
            else:
                rl, ra, rb = self._ref_roadbed_lab
                self._ref_roadbed_lab = (0.92 * rl + 0.08 * cl, 0.92 * ra + 0.08 * ca, 0.92 * rb + 0.08 * cb)
        if curbs_detected_count == 2:
            l_arr = np.array(left_pts, dtype=np.float64)
            r_arr = np.array(right_pts, dtype=np.float64)
            near_l = l_arr[l_arr[:, 1] >= self.BEV_H * 0.40, 0]
            near_r = r_arr[r_arr[:, 1] >= self.BEV_H * 0.40, 0]
            if near_l.size > 0 and near_r.size > 0:
                meas_w = float(np.median(near_r) - np.median(near_l))
                min_w_ratio = 0.34 if red_curb_zone is not None else 0.46
                if self.BEV_W * min_w_ratio <= meas_w <= self.BEV_W * 0.84:
                    self._track_width_bev = 0.15 * meas_w + 0.85 * self._track_width_bev
                    self._px_per_m = self._track_width_bev / max(0.05, self.track_width_m)

        # 3. Extract ego-corridor centerline candidates (curb walls, halos & outside-corridor lanes excluded!)
        cand_mask = cv2.bitwise_and(dash_only_mask, ego_corridor)
        if int(np.count_nonzero(curb_excl_mask)) > 0:
            cand_mask[curb_excl_mask > 0] = 0

        ego_center_mask = self._select_ego_centerline_mask(cand_mask, curb_wall_mask, pred_poly)
        ys_w, xs_w = np.where(ego_center_mask > 0)

        used_curb = False
        raw_poly: np.ndarray | None = None
        confidence = 0.0
        self._last_menger_kappa = 0.0

        if len(xs_w) >= self.min_lane_pixels:
            raw_poly, self._last_menger_kappa = self._fit_row_binned_poly(
                ys_w.astype(np.float64), xs_w.astype(np.float64)
            )
            confidence = max(0.40, min(1.0, len(xs_w) / 850.0))
        else:
            # Symmetric curb-to-centerline fallback (works on BOTH dark-on-light & asphalt!)
            raw_poly, confidence = self._fit_from_curbs(left_pts, right_pts)
            if raw_poly is not None:
                used_curb = True

        # 4. 3-Height Innovation Gate + Kalman-style Update (prevents single-frame `a` explosions!)
        detected = raw_poly is not None
        self._total_frames += 1
        if detected and raw_poly is not None:
            self._detected_frames += 1
            self._missed_frames = 0
            a = float(np.clip(raw_poly[0], -0.0032, 0.0032))
            b = float(np.clip(raw_poly[1], -1.8, 1.8))
            c = float(raw_poly[2])
            clamped = np.array([a, b, c], dtype=np.float64)

            if pred_poly is None:
                self._ema_poly = clamped
                self._outlier_streak = 0
            else:
                pa, pb, pc = float(pred_poly[0]), float(pred_poly[1]), float(pred_poly[2])
                check_ys = (self.BEV_H * 0.80, self.BEV_H * 0.50, self.BEV_H * 0.25)
                max_dx = max(abs((a * y * y + b * y + c) - (pa * y * y + pb * y + pc)) for y in check_ys)
                if max_dx > self.max_lateral_jump_px and self._outlier_streak < 3:
                    self._outlier_streak += 1
                    # Keep ego-motion prediction instead of accepting glitch teleport
                    self._ema_poly = pred_poly
                    confidence *= 0.65
                else:
                    self._outlier_streak = 0
                    # Adaptive gain: trust high-confidence detections more, smooth low-confidence ones
                    gain = float(np.clip(self.ema_alpha * (0.65 + 0.55 * confidence), 0.25, 0.72))
                    self._ema_poly = gain * clamped + (1.0 - gain) * pred_poly
        else:
            self._missed_frames += 1
            if pred_poly is not None and self._missed_frames <= 3:
                # Predictive coasting through dash gaps (keeps smooth ego-predicted centerline)
                self._ema_poly = pred_poly
                detected = True
                confidence = max(0.22, 0.45 - 0.10 * self._missed_frames)
                self._detected_frames += 1
            elif self._missed_frames >= 4:
                self._ema_poly = None

        # 5. Compute Near-Field Curb Distances with Median + Temporal Smoothing (zero jagged spikes!)
        cx_car = self.BEV_W * 0.5 + self.camera_center_offset_px
        near_y_cut = self.BEV_H * 0.45
        near_l = [px for px, py in left_pts if py >= near_y_cut and px < cx_car - 4.0]
        near_r = [px for px, py in right_pts if py >= near_y_cut and px > cx_car + 4.0]
        half_w_px = 0.5 * self._track_width_bev
        curbs_virtual = False

        if near_l and near_r:
            lx_near = float(np.median(near_l))
            rx_near = float(np.median(near_r))
        elif near_l:
            lx_near = float(np.median(near_l))
            rx_near = lx_near + self._track_width_bev
        elif near_r:
            rx_near = float(np.median(near_r))
            lx_near = rx_near - self._track_width_bev
        elif self._ema_poly is not None:
            curbs_virtual = True
            y_n = self.BEV_H * 0.78
            xc_n = float(self._ema_poly[0] * y_n * y_n + self._ema_poly[1] * y_n + self._ema_poly[2])
            lx_near = xc_n - half_w_px
            rx_near = xc_n + half_w_px
        else:
            curbs_virtual = True
            lx_near = cx_car - half_w_px
            rx_near = cx_car + half_w_px

        raw_left_m = float((cx_car - lx_near) / max(100.0, self._px_per_m))
        raw_right_m = float((rx_near - cx_car) / max(100.0, self._px_per_m))
        # Smooth curb distances across frames so single-frame noise never triggers false CBF
        if self._ema_left_curb_m is None or self._ema_right_curb_m is None:
            self._ema_left_curb_m = raw_left_m
            self._ema_right_curb_m = raw_right_m
        else:
            self._ema_left_curb_m = 0.45 * raw_left_m + 0.55 * self._ema_left_curb_m
            self._ema_right_curb_m = 0.45 * raw_right_m + 0.55 * self._ema_right_curb_m
        left_curb_dist_m = float(self._ema_left_curb_m)
        right_curb_dist_m = float(self._ema_right_curb_m)
        self._last_left_curb_clearance = float(np.clip(left_curb_dist_m / max(0.02, 0.5 * self.track_width_m), 0.0, 1.0))
        self._last_right_curb_clearance = float(np.clip(right_curb_dist_m / max(0.02, 0.5 * self.track_width_m), 0.0, 1.0))

        bev_debug = (
            self._build_bev_debug_img(ego_corridor, curb_wall_mask, left_pts, right_pts, self._ema_poly)
            if render_bev_pip
            else None
        )

        if self._ema_poly is None:
            elapsed_ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
            return LaneResult(
                detected=False,
                confidence=0.0,
                lateral_error=0.0,
                heading_error=0.0,
                curvature=0.0,
                centerline_points=[],
                roi_top_y=roi_top_y,
                used_curb_fallback=used_curb,
                process_time_ms=elapsed_ms,
                polarity=polarity,
                left_curb_clearance=self._last_left_curb_clearance,
                right_curb_clearance=self._last_right_curb_clearance,
                px_per_m=self._px_per_m,
                track_width_bev_px=self._track_width_bev,
                left_curb_dist_m=left_curb_dist_m,
                right_curb_dist_m=right_curb_dist_m,
                curbs_detected_count=curbs_detected_count,
                curbs_virtual=curbs_virtual,
                roadbed_ratio=roadbed_ratio,
                roadbed_cx_norm=roadbed_cx_norm,
                bev_debug_img=bev_debug,
            )

        poly = self._ema_poly
        a, b, c = float(poly[0]), float(poly[1]), float(poly[2])

        # Front-axle (Stanley) + balanced lookahead metrics
        y_front = self.BEV_H * 0.84
        y_mid = self.BEV_H * 0.54
        y_far = self.BEV_H * 0.28
        x_front = a * (y_front ** 2) + b * y_front + c
        x_mid = a * (y_mid ** 2) + b * y_mid + c
        x_far = a * (y_far ** 2) + b * y_far + c

        front_lateral_error_m = float((x_front - cx_car) / max(100.0, self._px_per_m))
        dx_dy_front = 2.0 * a * y_front + b
        front_heading_error_rad = float(math.atan(-dx_dy_front))

        x_eval = 0.45 * x_far + 0.55 * x_mid
        near_lateral_error = float(np.clip((x_front - cx_car) / max(20.0, self.BEV_W * 0.5), -1.0, 1.0))
        lateral_error = float(np.clip((x_eval - cx_car) / max(20.0, self.BEV_W * 0.5), -1.0, 1.0))

        dx_dy_mid = 2.0 * a * y_mid + b
        heading_error = float(math.atan(-dx_dy_mid))

        # Signed geometric curvature (EMA-smoothed Menger + polynomial, immune to dash jitter)
        poly_curv_signed_px = (2.0 * a) / ((1.0 + dx_dy_mid ** 2) ** 1.5)
        poly_curv_norm = abs(poly_curv_signed_px) * self.BEV_H
        self._ema_menger_kappa = 0.25 * self._last_menger_kappa + 0.75 * self._ema_menger_kappa
        menger_capped = min(abs(self._ema_menger_kappa), poly_curv_norm * 1.6 + 0.14)
        angle_curv_floor = max(0.0, (abs(heading_error) - 0.20) * 1.15)
        curvature = float(min(2.5, max(poly_curv_norm, menger_capped, angle_curv_floor)))
        if poly_curv_norm >= 0.05:
            signed_curvature = float(math.copysign(curvature, poly_curv_signed_px if abs(poly_curv_signed_px) > 1e-6 else heading_error))
        elif abs(self._ema_menger_kappa) >= 0.12:
            signed_curvature = float(np.clip(self._ema_menger_kappa, -2.5, 2.5))
        else:
            signed_curvature = float(math.copysign(curvature, heading_error)) if curvature > 0.02 else 0.0

        # Physical curvature in 1/m (positive = right turn, matching heading_error sign)
        phys_curv_inv_m = float(np.clip(signed_curvature * (self._px_per_m / float(self.BEV_H)) * 0.85, -12.0, 12.0))

        # Far-horizon curvature & heading at upper BEV (early predictive speed planning)
        y_far_spd = self.BEV_H * 0.22
        dx_dy_far = 2.0 * a * y_far_spd + b
        far_heading_error_rad = float(math.atan(-dx_dy_far))
        far_curv_px = abs(2.0 * a) / ((1.0 + dx_dy_far ** 2) ** 1.5)
        far_angle_curv = max(0.0, (abs(far_heading_error_rad) - 0.18) * 1.15)
        far_curv_norm = min(2.5, max(far_curv_px * self.BEV_H, far_angle_curv, curvature))
        far_curvature_inv_m = float(np.clip(far_curv_norm * (self._px_per_m / float(self.BEV_H)) * 0.85, 0.0, 12.0))

        self._last_curvature = curvature
        self._last_heading_error = heading_error

        # Project centerline strictly within valid detected vertical range (never extrapolate into room floor!)
        y_top_draw = float(np.min(ys_w)) if len(ys_w) >= 10 else self.BEV_H * 0.16
        y_top_draw = float(np.clip(y_top_draw, self.BEV_H * 0.10, self.BEV_H * 0.65))
        sample_ys = np.linspace(y_top_draw, self.BEV_H * 0.96, 18)
        sample_xs = np.clip(a * (sample_ys ** 2) + b * sample_ys + c, 0.0, float(self.BEV_W - 1))
        bev_pts = np.stack([sample_xs, sample_ys], axis=1).reshape(-1, 1, 2).astype(np.float32)
        roi_pts = cv2.perspectiveTransform(bev_pts, m_inv).reshape(-1, 2)
        if scale_x != 1.0 or scale_y != 1.0:
            roi_pts[:, 0] *= scale_x
            roi_pts[:, 1] *= scale_y

        centerline_points = [
            (int(np.clip(round(px), 0, width - 1)), int(np.clip(round(py + roi_top_y), roi_top_y, height - 1)))
            for px, py in roi_pts
        ]

        def _project_bev_pts(pts_list: list[tuple[float, float]]) -> list[tuple[int, int]]:
            if len(pts_list) < 2:
                return []
            arr = np.array(pts_list, dtype=np.float32).reshape(-1, 1, 2)
            proj = cv2.perspectiveTransform(arr, m_inv).reshape(-1, 2)
            if scale_x != 1.0 or scale_y != 1.0:
                proj[:, 0] *= scale_x
                proj[:, 1] *= scale_y
            return [
                (int(np.clip(round(px), 0, width - 1)), int(np.clip(round(py + roi_top_y), roi_top_y, height - 1)))
                for px, py in proj
            ]

        left_border_points = _project_bev_pts(left_pts)
        right_border_points = _project_bev_pts(right_pts)
        checkered = False if polarity == "dark_on_light" else self._detect_checkered_finish(bev_raw_gray)

        elapsed_ms = (cv2.getTickCount() - t0) / cv2.getTickFrequency() * 1000.0
        return LaneResult(
            detected=detected,
            confidence=float(confidence if detected else 0.0),
            lateral_error=lateral_error,
            heading_error=heading_error,
            curvature=curvature,
            centerline_points=centerline_points,
            roi_top_y=roi_top_y,
            used_curb_fallback=used_curb,
            process_time_ms=elapsed_ms,
            polarity=polarity,
            near_lateral_error=near_lateral_error,
            signed_curvature=signed_curvature,
            left_border_points=left_border_points,
            right_border_points=right_border_points,
            left_curb_clearance=self._last_left_curb_clearance,
            right_curb_clearance=self._last_right_curb_clearance,
            front_lateral_error_m=front_lateral_error_m,
            front_heading_error_rad=front_heading_error_rad,
            physical_curvature_inv_m=phys_curv_inv_m,
            poly_coeffs_bev=(a, b, c),
            px_per_m=self._px_per_m,
            track_width_bev_px=self._track_width_bev,
            left_curb_dist_m=left_curb_dist_m,
            right_curb_dist_m=right_curb_dist_m,
            curbs_detected_count=curbs_detected_count,
            curbs_virtual=curbs_virtual,
            roadbed_ratio=roadbed_ratio,
            roadbed_cx_norm=roadbed_cx_norm,
            checkered_finish_detected=checkered,
            corner_wall_dir=corner_wall_dir,
            far_curvature_inv_m=far_curvature_inv_m,
            far_heading_error_rad=far_heading_error_rad,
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
        """Render trapezoidal ROI, detected curbs, yellow centerline, optional BEV PiP, and HUD."""
        out = frame.copy()
        height, width = out.shape[:2]

        roi_top_y = result.roi_top_y if result.roi_top_y > 0 else int(round(height * (1.0 - self.roi_bottom_ratio)))
        top_half = 0.5 * float(np.clip(self._active_top_ratio, 0.2, 0.98))
        bot_half = 0.5 * float(np.clip(self._active_bot_ratio, 0.4, 1.0))
        trap_pts = np.array([
            [int(round(width * (0.5 - top_half))), roi_top_y],
            [int(round(width * (0.5 + top_half))), roi_top_y],
            [int(round(width * (0.5 + bot_half))), height - 1],
            [int(round(width * (0.5 - bot_half))), height - 1],
        ], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [trap_pts], isClosed=True, color=(200, 185, 50), thickness=1, lineType=cv2.LINE_AA)

        for border_pts in (result.left_border_points, result.right_border_points):
            if len(border_pts) >= 2:
                b_arr = np.array(border_pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [b_arr], isClosed=False, color=(40, 110, 255), thickness=2, lineType=cv2.LINE_AA)

        if len(result.centerline_points) >= 2:
            pts = np.array(result.centerline_points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [pts], isClosed=False, color=self.overlay_path_color, thickness=4, lineType=cv2.LINE_AA)
            mid_idx = len(result.centerline_points) // 2
            cv2.circle(out, result.centerline_points[mid_idx], 6, self.overlay_path_color, -1, lineType=cv2.LINE_AA)

        # Optional BEV Corridor Picture-in-Picture in top-right corner
        if show_bev_pip and result.bev_debug_img is not None:
            pip = result.bev_debug_img
            ph, pw = pip.shape[:2]
            if width > pw + 24 and height > ph + 24:
                x0 = width - pw - 14
                y0 = 14
                out[y0 : y0 + ph, x0 : x0 + pw] = pip
                cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (220, 220, 220), 1)
                cv2.putText(out, "BEV CORRIDOR", (x0 + 6, y0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1, cv2.LINE_AA)

        if wheel_pct >= 52.0:
            wheel_dir = "RIGHT"
        elif wheel_pct <= 48.0:
            wheel_dir = "LEFT"
        else:
            wheel_dir = "STRAIGHT"

        lane_lock_pct = (100.0 * self._detected_frames / self._total_frames) if self._total_frames > 0 else 0.0
        is_recovery = recovering or not result.detected
        if is_recovery:
            status_text = "STATUS: RECOVERY"
            status_color = (0, 175, 255)
        elif cbf_active:
            status_text = "STATUS: CBF CURB SHIELD"
            status_color = (40, 155, 255)
        else:
            status_text = "STATUS: TRACKING OK"
            status_color = self.overlay_text_color

        hud_lines = [
            (f"Wheel: {wheel_pct:5.1f}% ({wheel_dir})", self.overlay_text_color),
            (f"Speed: {speed_pct:5.1f}%", self.overlay_text_color),
            (status_text, status_color),
            (f"Lane Lock: {lane_lock_pct:5.1f}% | Vision: {result.process_time_ms:4.1f} ms", (235, 235, 235)),
        ]
        if pilot_label:
            hud_lines.append((f"PILOT: {pilot_label}", (0, 230, 255)))

        font = cv2.FONT_HERSHEY_SIMPLEX
        for idx, (text, color) in enumerate(hud_lines):
            org = (16, 28 + idx * 26)
            cv2.putText(out, text, (org[0] + 1, org[1] + 1), font, 0.62, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.putText(out, text, org, font, 0.62, color, 2, cv2.LINE_AA)

        return out
