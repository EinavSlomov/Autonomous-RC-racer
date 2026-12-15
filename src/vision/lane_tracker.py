"""Real-time FPV lane perception, BEV tracking, and overlay rendering.

Implements:
- Bottom-52% ROI cropping (FR-VIS-01) to isolate track from background clutter.
- Dual-feature lane extraction: adaptive white dashed centerline + red/white
  curb boundary fallback under Bird's-Eye View (BEV) homography (FR-VIS-02).
- Degree-2 polynomial centerline fitting with EMA temporal smoothing.
- Smooth yellow centerline trajectory (BGR: (0, 230, 255)) and green telemetry
  overlay rendering (FR-VIS-03).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import yaml


def canonicalize_gray_polarity(
    raw_gray: np.ndarray,
    enhanced_gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_contrast_delta: float = 30.0,
    polarity_mode: str = "auto",
) -> tuple[np.ndarray, str]:
    """Normalize dark-on-light tracks (e.g. black lines on pink poster board) to dark-road / bright-line."""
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
        # Either strong dark tail relative to road surface (p75) OR bright uniform poster board with thin dark lines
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
    curvature: float      # >= 0.0, higher = sharper turn
    centerline_points: list[tuple[int, int]] = field(default_factory=list)
    roi_top_y: int = 0
    used_curb_fallback: bool = False
    process_time_ms: float = 0.0
    polarity: str = "light_on_dark"


class LaneTracker:
    """BEV-based lane perception and overlay renderer for 1:24 FPV RC racing."""

    BEV_W = 320
    BEV_H = 240

    def __init__(self, config: dict[str, Any] | None = None, config_path: str | Path = "config/control.yaml") -> None:
        if config is None:
            cfg_file = Path(config_path)
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as f:
                    full_cfg = yaml.safe_load(f) or {}
                config = full_cfg.get("vision", {})
            else:
                config = {}

        self.roi_bottom_ratio: float = float(config.get("roi_bottom_ratio", 0.42))
        self.trapezoid_top_width_ratio: float = float(config.get("trapezoid_top_width_ratio", 0.40))
        self.trapezoid_bottom_width_ratio: float = float(config.get("trapezoid_bottom_width_ratio", 0.58))
        self.clahe_clip_limit: float = float(config.get("clahe_clip_limit", 2.5))
        self.clahe_tile_grid_size: int = int(config.get("clahe_tile_grid_size", 8))
        self.polarity_mode: str = str(config.get("polarity_mode", "auto")).lower()
        self.white_min_threshold: float = float(config.get("white_min_threshold", 165.0))
        self.min_contrast_delta: float = float(config.get("min_contrast_delta", 30.0))
        self.max_lateral_jump_px: float = float(config.get("max_lateral_jump_px", 110.0))

        self.white_hsv_low = np.array(config.get("white_hsv_low", [0, 0, 175]), dtype=np.uint8)
        self.white_hsv_high = np.array(config.get("white_hsv_high", [180, 65, 255]), dtype=np.uint8)
        self.red_hsv_low_1 = np.array(config.get("red_hsv_low_1", [0, 90, 80]), dtype=np.uint8)
        self.red_hsv_high_1 = np.array(config.get("red_hsv_high_1", [12, 255, 255]), dtype=np.uint8)
        self.red_hsv_low_2 = np.array(config.get("red_hsv_low_2", [168, 90, 80]), dtype=np.uint8)
        self.red_hsv_high_2 = np.array(config.get("red_hsv_high_2", [180, 255, 255]), dtype=np.uint8)
        self.ema_alpha: float = float(config.get("centerline_ema_alpha", 0.80))
        self.min_lane_pixels: int = int(config.get("min_lane_pixels", 45))

        path_col = config.get("overlay_path_color", [0, 230, 255])
        text_col = config.get("overlay_text_color", [60, 220, 60])
        self.overlay_path_color: tuple[int, int, int] = (int(path_col[0]), int(path_col[1]), int(path_col[2]))
        self.overlay_text_color: tuple[int, int, int] = (int(text_col[0]), int(text_col[1]), int(text_col[2]))

        # Cached homography matrices and trapezoidal ROI masks keyed by (width, height) / (width, roi_h, mode)
        self._homography_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, int]] = {}
        self._trapezoid_mask_cache: dict[tuple[int, int, str], np.ndarray] = {}
        self._ema_poly: np.ndarray | None = None
        self._last_curvature: float = 0.0
        self._last_heading_error: float = 0.0
        self._active_top_ratio: float = self.trapezoid_top_width_ratio
        self._active_bot_ratio: float = self.trapezoid_bottom_width_ratio
        self._last_raw_mask: np.ndarray | None = None
        self._jump_reject_streak: int = 0
        self._outlier_streak: int = 0
        self._missed_frames: int = 0
        self._total_frames: int = 0
        self._detected_frames: int = 0
        self._seen_colored_roadbed: bool = False
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._vert_close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 27))
        # Isotropic 19x19 elliptical top-hat isolates thin marker lines at ALL angles (0..180 deg)
        # while still rejecting large dark shadows/furniture (fixes horizontal curve erasure!)
        self._tophat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        self._poster_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 15))
        self._road_open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(self.clahe_tile_grid_size, self.clahe_tile_grid_size),
        )

    def reset(self) -> None:
        """Reset temporal EMA smoothing state and cumulative lane lock stats."""
        self._ema_poly = None
        self._jump_reject_streak = 0
        self._outlier_streak = 0
        self._missed_frames = 0
        self._total_frames = 0
        self._detected_frames = 0
        self._last_curvature = 0.0
        self._last_heading_error = 0.0
        self._active_top_ratio = self.trapezoid_top_width_ratio
        self._active_bot_ratio = self.trapezoid_bottom_width_ratio
        self._seen_colored_roadbed = False

    def _get_trapezoid_mask(self, width: int, roi_h: int, wide_hairpin: bool = False) -> np.ndarray:
        """Return cached perspective-matched trapezoidal binary mask (widened in tight hairpins)."""
        mode = "wide" if wide_hairpin else "narrow"
        key = (width, roi_h, mode)
        if wide_hairpin:
            top_r = max(self.trapezoid_top_width_ratio, 0.56)
            bot_r = max(self.trapezoid_bottom_width_ratio, 0.72)
        else:
            top_r = self.trapezoid_top_width_ratio
            bot_r = self.trapezoid_bottom_width_ratio
        self._active_top_ratio = top_r
        self._active_bot_ratio = bot_r

        if key in self._trapezoid_mask_cache:
            return self._trapezoid_mask_cache[key]

        top_half = 0.5 * float(np.clip(top_r, 0.2, 0.98))
        bot_half = 0.5 * float(np.clip(bot_r, 0.4, 1.0))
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

        # Source trapezoid inside the cropped ROI (coordinates relative to ROI top-left)
        src = np.float32([
            [width * 0.24, roi_h * 0.04],   # top-left
            [width * 0.76, roi_h * 0.04],   # top-right
            [width * 0.98, roi_h * 0.96],   # bottom-right
            [width * 0.02, roi_h * 0.96],   # bottom-left
        ])
        dst = np.float32([
            [self.BEV_W * 0.18, 0.0],
            [self.BEV_W * 0.82, 0.0],
            [self.BEV_W * 0.82, float(self.BEV_H)],
            [self.BEV_W * 0.18, float(self.BEV_H)],
        ])

        m_fwd = cv2.getPerspectiveTransform(src, dst)
        m_inv = cv2.getPerspectiveTransform(dst, src)
        self._homography_cache[key] = (m_fwd, m_inv, roi_top_y)
        return m_fwd, m_inv, roi_top_y

    def _canonicalize_bev_polarity(self, bev_gray: np.ndarray) -> tuple[np.ndarray, str]:
        """Convert dark-on-light tracks (e.g. black lines on pink poster board) to canonical dark-road/bright-line."""
        valid_mask = bev_gray > 0
        return canonicalize_gray_polarity(
            raw_gray=bev_gray,
            enhanced_gray=bev_gray,
            valid_mask=valid_mask,
            min_contrast_delta=self.min_contrast_delta,
            polarity_mode=self.polarity_mode,
        )

    def _extract_roadbed_surface_mask(self, roi_bgr: np.ndarray) -> np.ndarray | None:
        """Any-color roadbed segmentation in CIELAB chroma space (handles pink, white, blue, green, etc. & shadows)."""
        rh, rw = roi_bgr.shape[:2]
        if rh < 20 or rw < 20:
            return None
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        # Sample dominant surface chroma from bottom-center directly ahead of the front bumper
        seed = lab[int(rh * 0.58) : int(rh * 0.94), int(rw * 0.30) : int(rw * 0.70)]
        ab_vals = seed[:, :, 1:3].reshape(-1, 2)
        med_ab = np.median(ab_vals, axis=0)
        # Only activate surface masking when the roadbed has a distinct color from neutral gray (e.g. pink/blue/green mat)
        chroma_strength = float(np.hypot(med_ab[0] - 128.0, med_ab[1] - 128.0))
        if chroma_strength < 10.0:
            if self._seen_colored_roadbed:
                # Car left the colored poster board onto neutral gray floor: block floor tile grout locks
                return np.zeros((rh, rw), dtype=np.uint8)
            return None
        self._seen_colored_roadbed = True
        dist_ab = np.linalg.norm(lab[:, :, 1:3] - med_ab, axis=2)
        mask = (dist_ab <= 15.0).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._road_open_kernel)
        # Close narrow marker lines inside the poster board without dilating outward into room furniture
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
        if float(np.mean(mask > 0)) < 0.15:
            return None
        return mask

    def _extract_white_mask_gray(
        self,
        bev_gray: np.ndarray,
        is_dark_on_light: bool = False,
        bev_surface_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract lane markings from canonicalized BEV grayscale (white-on-dark or tophat black-on-light)."""
        valid_mask = bev_gray > 0
        if bev_surface_mask is not None:
            valid_mask = valid_mask & (bev_surface_mask > 0)
        valid_vals = bev_gray[valid_mask]
        if valid_vals.size < self.min_lane_pixels:
            return np.zeros_like(bev_gray)

        # Reject uniform/featureless frames (e.g. blank asphalt) before Otsu splits noise
        p_med = float(np.median(valid_vals))
        p_high = float(np.percentile(valid_vals, 98.5))
        if (p_high - p_med) < self.min_contrast_delta and not is_dark_on_light:
            return np.zeros_like(bev_gray)

        if is_dark_on_light:
            # Top-hat isolates thin marker lines on poster board while rejecting large dark room shadows/cabinets
            tophat = cv2.morphologyEx(bev_gray, cv2.MORPH_TOPHAT, self._tophat_kernel)
            tophat[~valid_mask] = 0
            th_vals = tophat[valid_mask]
            if th_vals.size < self.min_lane_pixels or float(np.percentile(th_vals, 99.0)) < 22.0:
                return np.zeros_like(bev_gray)
            otsu_t, _ = cv2.threshold(th_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = max(24.0, min(140.0, float(otsu_t) * 0.90))
            _, white_mask = cv2.threshold(tophat, thresh, 255, cv2.THRESH_BINARY)
        else:
            otsu_t, _ = cv2.threshold(valid_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = max(self.white_min_threshold, min(238.0, 0.65 * float(otsu_t) + 0.35 * p_high))
            _, white_mask = cv2.threshold(bev_gray, thresh, 255, cv2.THRESH_BINARY)

        raw_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._morph_kernel)
        self._last_raw_mask = raw_mask
        # Vertical dash bridging in BEV to connect consecutive center dashes into one spine
        white_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, self._vert_close_kernel)
        return white_mask

    def _extract_red_mask_bgr(self, bev_bgr: np.ndarray) -> np.ndarray:
        """Extract red curb mask in BEV space (used only as fallback when white line is absent)."""
        hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
        red_1 = cv2.inRange(hsv, self.red_hsv_low_1, self.red_hsv_high_1)
        red_2 = cv2.inRange(hsv, self.red_hsv_low_2, self.red_hsv_high_2)
        red_mask = cv2.bitwise_or(red_1, red_2)
        return cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, self._morph_kernel)

    def _filter_contours_by_continuity(
        self,
        corridor: np.ndarray,
        bev_gray: np.ndarray | None = None,
    ) -> np.ndarray:
        """Keep candidate white components on dark asphalt consistent with previous centerline."""
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(corridor, connectivity=8)
        if num_labels <= 1:
            return corridor

        min_dash_area = 28
        min_solid_area = 40
        dashed_asphalt: list[tuple[int, float]] = []
        dashed_fallback: list[tuple[int, float]] = []
        solid_asphalt: list[tuple[int, float]] = []
        solid_fallback: list[tuple[int, float]] = []
        has_prev = self._ema_poly is not None and self._jump_reject_streak < 6
        if has_prev:
            assert self._ema_poly is not None
            a, b, c = float(self._ema_poly[0]), float(self._ema_poly[1]), float(self._ema_poly[2])

        solid_raw_mask: np.ndarray | None = None
        if self._last_raw_mask is not None:
            r_num, r_labels, r_stats, _ = cv2.connectedComponentsWithStats(self._last_raw_mask, connectivity=8)
            if r_num > 1:
                solid_lut = np.zeros(r_num, dtype=bool)
                for rl in range(1, r_num):
                    r_area = int(r_stats[rl, cv2.CC_STAT_AREA])
                    r_h = int(r_stats[rl, cv2.CC_STAT_HEIGHT])
                    if r_area > 220 or r_h > 52:
                        solid_lut[rl] = True
                solid_raw_mask = solid_lut[r_labels]

        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_dash_area:
                continue
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            ref_x = (a * (cy ** 2) + b * cy + c) if has_prev else (self.BEV_W * 0.5)
            dist = abs(cx - ref_x)

            comp_ys, comp_xs = np.where(labels == lbl)
            is_solid = False
            if solid_raw_mask is not None and len(comp_ys) > 0:
                if float(np.mean(solid_raw_mask[comp_ys, comp_xs])) >= 0.35:
                    is_solid = True

            if is_solid and area < min_solid_area:
                continue

            center_dist = abs(cx - self.BEV_W * 0.5)
            # Allow centered dashed candidates to break free from a stale/solid lock, but reject far edge distractors
            if has_prev and dist > self.max_lateral_jump_px and (is_solid or center_dist > self.BEV_W * 0.25):
                continue
            # Score primarily by proximity to BEV horizontal center so dashed center beats outer borders
            score = 0.70 * center_dist + 0.30 * dist
            if center_dist > self.BEV_W * 0.24:
                score += 40.0
            if has_prev and dist > self.max_lateral_jump_px:
                score += 65.0

            # Prefer components flanked by road surface on BOTH sides (rejects outer borders & side cabinets)
            is_asphalt_flanked = True
            if bev_gray is not None and len(comp_ys) > 0:
                mid_pos = len(comp_ys) // 2
                iy = int(comp_ys[mid_pos])
                ix = int(comp_xs[mid_pos])
                lx = int(max(0, ix - 14))
                rx = int(min(self.BEV_W - 1, ix + 14))
                line_peak = int(np.percentile(bev_gray[comp_ys, comp_xs], 90))
                flank_cap = max(95, line_peak - 22)
                if max(int(bev_gray[iy, lx]), int(bev_gray[iy, rx])) > flank_cap:
                    is_asphalt_flanked = False

            if is_solid:
                (solid_asphalt if is_asphalt_flanked else solid_fallback).append((lbl, score))
            else:
                (dashed_asphalt if is_asphalt_flanked else dashed_fallback).append((lbl, score))

        dashed_pool = dashed_asphalt or dashed_fallback
        solid_pool = solid_asphalt or solid_fallback
        if dashed_pool and solid_pool:
            best_d_score = min(item[1] for item in dashed_pool)
            best_s_score = min(item[1] for item in solid_pool)
            # Prefer dashed centerline unless solid line is dead-centered and dashed is a far edge fragment
            pool = solid_pool if (best_s_score < 20.0 and best_d_score > 40.0) else dashed_pool
        else:
            pool = dashed_pool if dashed_pool else solid_pool
        if not pool:
            if has_prev:
                self._jump_reject_streak += 1
                if self._jump_reject_streak >= 6:
                    # Allow clean re-acquisition if the track genuinely shifted sharply
                    self._ema_poly = None
            return np.zeros_like(corridor)

        best_lbl, _ = min(pool, key=lambda item: item[1])
        valid_labels = [best_lbl]

        # Multi-dash curve chaining: connect all consecutive dashes of OUR centerline into the turn
        if dashed_pool and len(dashed_pool) > 1:
            all_dash_lbls = [lbl for lbl, _ in dashed_asphalt] + [lbl for lbl, _ in dashed_fallback]
            visited = {best_lbl}
            # Walk upward (toward horizon) from anchor dash
            cur_x, cur_y = float(centroids[best_lbl][0]), float(centroids[best_lbl][1])
            prev_dx_dy = 0.0
            has_dir = False
            for _ in range(8):
                best_next = None
                best_cost = 1e9
                for cand in all_dash_lbls:
                    if cand in visited:
                        continue
                    nx, ny = float(centroids[cand][0]), float(centroids[cand][1])
                    dy = cur_y - ny
                    if dy < 4.0 or dy > 95.0:
                        continue
                    pred_x = cur_x + (prev_dx_dy * dy if has_dir else 0.0)
                    dx = abs(nx - pred_x)
                    if dx > 52.0:
                        continue
                    cost = dx + 0.45 * dy
                    if cost < best_cost:
                        best_cost = cost
                        best_next = cand
                if best_next is None:
                    break
                nx, ny = float(centroids[best_next][0]), float(centroids[best_next][1])
                dy = max(6.0, cur_y - ny)
                prev_dx_dy = float(np.clip((nx - cur_x) / dy, -1.6, 1.6))
                has_dir = True
                cur_x, cur_y = nx, ny
                visited.add(best_next)
                valid_labels.append(best_next)

            # Walk downward (toward front bumper) from anchor dash
            cur_x, cur_y = float(centroids[best_lbl][0]), float(centroids[best_lbl][1])
            for _ in range(4):
                best_next = None
                best_cost = 1e9
                for cand in all_dash_lbls:
                    if cand in visited:
                        continue
                    nx, ny = float(centroids[cand][0]), float(centroids[cand][1])
                    dy = ny - cur_y
                    if dy < 4.0 or dy > 95.0:
                        continue
                    dx = abs(nx - cur_x)
                    if dx > 52.0:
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

    def _fit_centerline_bev(
        self,
        white_mask: np.ndarray,
        roi_bgr: np.ndarray | None = None,
        m_fwd: np.ndarray | None = None,
        bev_gray: np.ndarray | None = None,
    ) -> tuple[np.ndarray | None, float, bool]:
        """Fit a degree-2 polynomial x = a*y^2 + b*y + c in BEV coordinates."""
        # Focus white centerline search on central corridor to reject side white curbs
        corridor = white_mask.copy()
        margin = int(self.BEV_W * 0.08)
        corridor[:, :margin] = 0
        corridor[:, self.BEV_W - margin :] = 0

        corridor = self._filter_contours_by_continuity(corridor, bev_gray=bev_gray)
        ys_w, xs_w = np.where(corridor > 0)
        used_curb_fallback = False

        if len(xs_w) >= self.min_lane_pixels:
            pts_y = ys_w.astype(np.float32)
            pts_x = xs_w.astype(np.float32)
            pixel_score = min(1.0, len(xs_w) / 900.0)
            y_span = float(np.max(pts_y) - np.min(pts_y))
            std_y = float(np.std(pts_y))
            std_x = float(np.std(pts_x))
            if std_x > 1.2 * max(1.0, std_y):
                # Sharp nearly-horizontal curve: fit stable linear direction from nearest to furthest pixels
                top_mask = pts_y <= np.percentile(pts_y, 35)
                bot_mask = pts_y >= np.percentile(pts_y, 65)
                x_top = float(np.mean(pts_x[top_mask]))
                y_top = float(np.mean(pts_y[top_mask]))
                x_bot = float(np.mean(pts_x[bot_mask]))
                y_bot = float(np.mean(pts_y[bot_mask]))
                dy = max(8.0, y_bot - y_top)
                slope = float(np.clip((x_bot - x_top) / dy, -1.6, 1.6))
                intercept = x_bot - slope * y_bot
                coeffs = np.array([0.0, slope, intercept], dtype=np.float64)
            else:
                deg = 2 if (y_span >= self.BEV_H * 0.55 and len(xs_w) >= 120 and std_y >= 0.75 * std_x) else 1
                coeffs = np.polyfit(pts_y, pts_x, deg)
                if deg == 1:
                    coeffs = np.array([0.0, coeffs[0], coeffs[1]], dtype=np.float64)
            return coeffs, max(0.35, pixel_score), used_curb_fallback

        # Fallback: estimate centerline from red/white curb boundaries
        used_curb_fallback = True
        if roi_bgr is None or m_fwd is None:
            return None, 0.0, used_curb_fallback
        bev_bgr = cv2.warpPerspective(roi_bgr, m_fwd, (self.BEV_W, self.BEV_H))
        red_mask = self._extract_red_mask_bgr(bev_bgr)
        mid_x = self.BEV_W // 2
        ys_l, xs_l = np.where(red_mask[:, :mid_x] > 0)
        ys_r, xs_r = np.where(red_mask[:, mid_x:] > 0)
        xs_r = xs_r + mid_x

        has_left = len(xs_l) >= max(20, self.min_lane_pixels // 2)
        has_right = len(xs_r) >= max(20, self.min_lane_pixels // 2)

        if not has_left and not has_right:
            return None, 0.0, used_curb_fallback

        # Sample row-wise curb estimates
        est_y: list[float] = []
        est_x: list[float] = []
        half_track_bev = self.BEV_W * 0.34
        for row in range(0, self.BEV_H, 8):
            row_end = min(self.BEV_H, row + 8)
            lx_band = xs_l[(ys_l >= row) & (ys_l < row_end)] if has_left else np.array([])
            rx_band = xs_r[(ys_r >= row) & (ys_r < row_end)] if has_right else np.array([])
            if len(lx_band) > 0 and len(rx_band) > 0:
                est_y.append(row + 4.0)
                est_x.append(0.5 * (float(np.median(lx_band)) + float(np.median(rx_band))))
            elif len(lx_band) > 0:
                est_y.append(row + 4.0)
                est_x.append(float(np.median(lx_band)) + half_track_bev)
            elif len(rx_band) > 0:
                est_y.append(row + 4.0)
                est_x.append(float(np.median(rx_band)) - half_track_bev)

        if len(est_y) < 3:
            return None, 0.0, used_curb_fallback

        deg = 2 if len(est_y) >= 6 else 1
        coeffs = np.polyfit(np.array(est_y), np.array(est_x), deg)
        if deg == 1:
            coeffs = np.array([0.0, coeffs[0], coeffs[1]], dtype=np.float64)
        conf = min(0.75, 0.25 + 0.03 * len(est_y))
        return coeffs, conf, used_curb_fallback

    def process_frame(self, frame: np.ndarray) -> LaneResult:
        """Process one BGR frame and return lane tracking metrics and trajectory points."""
        t0 = cv2.getTickCount()
        height, width = frame.shape[:2]
        roi_top_y = int(round(height * (1.0 - self.roi_bottom_ratio)))
        roi_raw = frame[roi_top_y:height, :]
        roi_h_raw = roi_raw.shape[0]

        # 2x downscale wide ROIs before CIELAB/CLAHE/BEV for ~3x faster vision latency
        if width > 480 and roi_h_raw >= 48:
            proc_w = width // 2
            proc_h = height // 2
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

        # FR-VIS-01: Strictly crop bottom ROI, then Grayscale + CLAHE + Trapezoidal Mask
        roi_h = roi.shape[0]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Keep valid ROI pixels >= 1 so pitch-black lines on light poster board are not masked as 0
        roi_clahe = np.maximum(self._clahe.apply(roi_gray), 1)
        wide_hairpin = (
            self._last_curvature > 0.45
            or abs(self._last_heading_error) > 0.35
        )
        trap_mask = self._get_trapezoid_mask(proc_w, roi_h, wide_hairpin=wide_hairpin)
        roi_masked = cv2.bitwise_and(roi_clahe, trap_mask)

        bev_gray = cv2.warpPerspective(roi_masked, m_fwd, (self.BEV_W, self.BEV_H))
        bev_canon, polarity = self._canonicalize_bev_polarity(bev_gray)
        bev_surface_mask = None
        if polarity == "dark_on_light":
            surface_roi_mask = self._extract_roadbed_surface_mask(roi)
            if surface_roi_mask is not None:
                bev_surface_mask = cv2.warpPerspective(surface_roi_mask, m_fwd, (self.BEV_W, self.BEV_H))
        white_mask = self._extract_white_mask_gray(
            bev_canon,
            is_dark_on_light=(polarity == "dark_on_light"),
            bev_surface_mask=bev_surface_mask,
        )
        raw_poly, confidence, used_curb = self._fit_centerline_bev(
            white_mask, roi_bgr=roi, m_fwd=m_fwd, bev_gray=bev_canon
        )

        detected = raw_poly is not None
        self._total_frames += 1
        if detected:
            self._detected_frames += 1
        if detected and raw_poly is not None:
            self._missed_frames = 0
            # Clamp polynomial coefficients to physically realistic curvature (prevents wild extrapolation)
            a, b, c = float(raw_poly[0]), float(raw_poly[1]), float(raw_poly[2])
            a = float(np.clip(a, -0.0018, 0.0018))
            b = float(np.clip(b, -1.6, 1.6))
            clamped = np.array([a, b, c], dtype=np.float64)

            if self._ema_poly is None:
                self._ema_poly = clamped
                self._outlier_streak = 0
            else:
                # Temporal outlier sanity gate: reject 1-2 frame glitches that teleport the yellow line
                ym = self.BEV_H * 0.45
                x_new = a * (ym ** 2) + b * ym + c
                pa, pb, pc = float(self._ema_poly[0]), float(self._ema_poly[1]), float(self._ema_poly[2])
                x_old = pa * (ym ** 2) + pb * ym + pc
                if (abs(x_new - x_old) > 55.0 or abs(b - pb) > 0.75) and self._outlier_streak < 3:
                    self._outlier_streak += 1
                else:
                    self._outlier_streak = 0
                    self._ema_poly = (
                        self.ema_alpha * clamped + (1.0 - self.ema_alpha) * self._ema_poly
                    )
        else:
            self._missed_frames += 1
            if self._missed_frames >= 3:
                self._ema_poly = None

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
            )

        poly = self._ema_poly
        assert poly is not None
        a, b, c = float(poly[0]), float(poly[1]), float(poly[2])

        # Latency-compensated lookahead: 70% far (18% BEV) + 30% mid (45% BEV) cancels ~170ms camera lag
        y_far = self.BEV_H * 0.18
        y_mid = self.BEV_H * 0.45
        x_far = a * (y_far ** 2) + b * y_far + c
        x_mid = a * (y_mid ** 2) + b * y_mid + c
        x_eval = 0.70 * x_far + 0.30 * x_mid
        lateral_error = float(np.clip((x_eval - self.BEV_W * 0.5) / (self.BEV_W * 0.5), -1.0, 1.0))

        # Heading error at far lookahead: dx/dy (negative because y increases downward in image)
        dx_dy = 2.0 * a * y_far + b
        heading_error = float(np.arctan(-dx_dy))

        # Geometric curvature in normalized BEV units
        curvature = float(abs(2.0 * a) / ((1.0 + dx_dy ** 2) ** 1.5) * self.BEV_H)
        self._last_curvature = curvature
        self._last_heading_error = heading_error

        # Project smooth centerline back to original FPV frame coordinates
        sample_ys = np.linspace(self.BEV_H * 0.08, self.BEV_H * 0.96, 20)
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
        )

    @staticmethod
    def _draw_dashed_line(
        img: np.ndarray,
        pt1: tuple[int, int],
        pt2: tuple[int, int],
        color: tuple[int, int, int],
        thickness: int = 1,
        dash_len: int = 12,
        gap_len: int = 8,
    ) -> None:
        """Draw a subtle dashed line segment between two points."""
        dx = pt2[0] - pt1[0]
        dy = pt2[1] - pt1[1]
        dist = float(np.hypot(dx, dy))
        if dist < 1.0:
            return
        ux, uy = dx / dist, dy / dist
        step = dash_len + gap_len
        pos = 0.0
        while pos < dist:
            end_pos = min(dist, pos + dash_len)
            p_a = (int(round(pt1[0] + ux * pos)), int(round(pt1[1] + uy * pos)))
            p_b = (int(round(pt1[0] + ux * end_pos)), int(round(pt1[1] + uy * end_pos)))
            cv2.line(img, p_a, p_b, color, thickness, lineType=cv2.LINE_AA)
            pos += step

    def draw_overlay(
        self,
        frame: np.ndarray,
        result: LaneResult,
        wheel_pct: float = 50.0,
        speed_pct: float = 0.0,
        recovering: bool = False,
        pilot_label: str = "",
        inference_ms: float | None = None,
    ) -> np.ndarray:
        """Render trapezoidal ROI polygon, yellow centerline, and live demo HUD onto a copy of frame."""
        out = frame.copy()
        height, width = out.shape[:2]

        # True 4-point Trapezoid ROI polygon matching the active perception mask
        roi_top_y = result.roi_top_y if result.roi_top_y > 0 else int(round(height * (1.0 - self.roi_bottom_ratio)))
        top_half = 0.5 * float(np.clip(self._active_top_ratio, 0.2, 0.98))
        bot_half = 0.5 * float(np.clip(self._active_bot_ratio, 0.4, 1.0))
        trap_pts = np.array([
            [int(round(width * (0.5 - top_half))), roi_top_y],
            [int(round(width * (0.5 + top_half))), roi_top_y],
            [int(round(width * (0.5 + bot_half))), height - 1],
            [int(round(width * (0.5 - bot_half))), height - 1],
        ], dtype=np.int32).reshape(-1, 1, 2)
        roi_guide_color = (200, 185, 50)  # muted cyan-amber BGR
        cv2.polylines(out, [trap_pts], isClosed=True, color=roi_guide_color, thickness=1, lineType=cv2.LINE_AA)

        # Draw smooth yellow centerline trajectory (BGR: (0, 230, 255))
        if len(result.centerline_points) >= 2:
            pts = np.array(result.centerline_points, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(
                out,
                [pts],
                isClosed=False,
                color=self.overlay_path_color,
                thickness=4,
                lineType=cv2.LINE_AA,
            )
            # Lookahead target marker
            mid_idx = len(result.centerline_points) // 2
            cv2.circle(
                out,
                result.centerline_points[mid_idx],
                6,
                self.overlay_path_color,
                -1,
                lineType=cv2.LINE_AA,
            )

        # Crisp Demo HUD with dark shadow for indoor lighting legibility
        if wheel_pct >= 52.0:
            wheel_dir = "RIGHT"
        elif wheel_pct <= 48.0:
            wheel_dir = "LEFT"
        else:
            wheel_dir = "STRAIGHT"

        lane_lock_pct = (100.0 * self._detected_frames / self._total_frames) if self._total_frames > 0 else 0.0
        is_recovery = recovering or not result.detected
        status_text = "STATUS: RECOVERY" if is_recovery else "STATUS: TRACKING OK"
        status_color = (0, 175, 255) if is_recovery else self.overlay_text_color

        hud_lines = [
            (f"Wheel: {wheel_pct:5.1f}% ({wheel_dir})", self.overlay_text_color),
            (f"Speed: {speed_pct:5.1f}%", self.overlay_text_color),
            (status_text, status_color),
            (f"Lane Lock: {lane_lock_pct:5.1f}% | Vision: {result.process_time_ms:4.1f} ms", (235, 235, 235)),
        ]
        if pilot_label:
            inf_txt = f" | Inference: {inference_ms:4.1f} ms" if inference_ms is not None else ""
            hud_lines.append((f"PILOT: {pilot_label}{inf_txt}", (0, 230, 255)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.62
        thickness = 2

        for idx, (text, color) in enumerate(hud_lines):
            org = (16, 28 + idx * 26)
            cv2.putText(out, text, (org[0] + 1, org[1] + 1), font, scale, (15, 15, 15), thickness + 2, cv2.LINE_AA)
            cv2.putText(out, text, org, font, scale, color, thickness, cv2.LINE_AA)

        return out
