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

        self.roi_bottom_ratio: float = float(config.get("roi_bottom_ratio", 0.52))
        self.white_hsv_low = np.array(config.get("white_hsv_low", [0, 0, 175]), dtype=np.uint8)
        self.white_hsv_high = np.array(config.get("white_hsv_high", [180, 65, 255]), dtype=np.uint8)
        self.red_hsv_low_1 = np.array(config.get("red_hsv_low_1", [0, 90, 80]), dtype=np.uint8)
        self.red_hsv_high_1 = np.array(config.get("red_hsv_high_1", [12, 255, 255]), dtype=np.uint8)
        self.red_hsv_low_2 = np.array(config.get("red_hsv_low_2", [168, 90, 80]), dtype=np.uint8)
        self.red_hsv_high_2 = np.array(config.get("red_hsv_high_2", [180, 255, 255]), dtype=np.uint8)
        self.ema_alpha: float = float(config.get("centerline_ema_alpha", 0.35))
        self.min_lane_pixels: int = int(config.get("min_lane_pixels", 45))

        path_col = config.get("overlay_path_color", [0, 230, 255])
        text_col = config.get("overlay_text_color", [60, 220, 60])
        self.overlay_path_color: tuple[int, int, int] = (int(path_col[0]), int(path_col[1]), int(path_col[2]))
        self.overlay_text_color: tuple[int, int, int] = (int(text_col[0]), int(text_col[1]), int(text_col[2]))

        # Cached homography matrices keyed by (width, height)
        self._homography_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, int]] = {}
        self._ema_poly: np.ndarray | None = None
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def reset(self) -> None:
        """Reset temporal EMA smoothing state."""
        self._ema_poly = None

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

    def _extract_masks(self, bev_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract white centerline mask and red curb mask in BEV space."""
        hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2GRAY)

        # Adaptive white detection: HSV white + local bright contrast
        white_hsv = cv2.inRange(hsv, self.white_hsv_low, self.white_hsv_high)
        adaptive_bright = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            25,
            -18,
        )
        # Keep bright pixels that are also reasonably desaturated (avoid bright red/yellow)
        low_sat = hsv[:, :, 1] < 95
        white_mask = cv2.bitwise_or(white_hsv, cv2.bitwise_and(adaptive_bright, adaptive_bright, mask=low_sat.astype(np.uint8) * 255))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, self._morph_kernel)

        # Red curb detection (two HSV ranges for hue wrap-around)
        red_1 = cv2.inRange(hsv, self.red_hsv_low_1, self.red_hsv_high_1)
        red_2 = cv2.inRange(hsv, self.red_hsv_low_2, self.red_hsv_high_2)
        red_mask = cv2.bitwise_or(red_1, red_2)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, self._morph_kernel)

        return white_mask, red_mask

    def _fit_centerline_bev(
        self,
        white_mask: np.ndarray,
        red_mask: np.ndarray,
    ) -> tuple[np.ndarray | None, float, bool]:
        """Fit a degree-2 polynomial x = a*y^2 + b*y + c in BEV coordinates."""
        # Focus white centerline search on central corridor to reject side white curbs
        corridor = white_mask.copy()
        margin = int(self.BEV_W * 0.14)
        corridor[:, :margin] = 0
        corridor[:, self.BEV_W - margin :] = 0

        ys_w, xs_w = np.where(corridor > 0)
        used_curb_fallback = False

        if len(xs_w) >= self.min_lane_pixels:
            pts_y = ys_w.astype(np.float32)
            pts_x = xs_w.astype(np.float32)
            pixel_score = min(1.0, len(xs_w) / 900.0)
            y_span = float(np.max(pts_y) - np.min(pts_y))
            deg = 2 if y_span >= self.BEV_H * 0.25 else 1
            coeffs = np.polyfit(pts_y, pts_x, deg)
            if deg == 1:
                coeffs = np.array([0.0, coeffs[0], coeffs[1]], dtype=np.float64)
            return coeffs, max(0.35, pixel_score), used_curb_fallback

        # Fallback: estimate centerline from red/white curb boundaries
        used_curb_fallback = True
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
        m_fwd, m_inv, roi_top_y = self._get_bev_matrices(width, height)

        # FR-VIS-01: Strictly crop bottom 52% ROI
        roi = frame[roi_top_y:height, :]
        bev = cv2.warpPerspective(roi, m_fwd, (self.BEV_W, self.BEV_H))

        white_mask, red_mask = self._extract_masks(bev)
        raw_poly, confidence, used_curb = self._fit_centerline_bev(white_mask, red_mask)

        detected = raw_poly is not None
        if detected and raw_poly is not None:
            # Clamp polynomial coefficients to prevent wild extrapolation
            a, b, c = float(raw_poly[0]), float(raw_poly[1]), float(raw_poly[2])
            a = float(np.clip(a, -0.008, 0.008))
            b = float(np.clip(b, -1.8, 1.8))
            clamped = np.array([a, b, c], dtype=np.float64)

            if self._ema_poly is None:
                self._ema_poly = clamped
            else:
                self._ema_poly = (
                    self.ema_alpha * clamped + (1.0 - self.ema_alpha) * self._ema_poly
                )
        elif self._ema_poly is None:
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
            )

        poly = self._ema_poly
        assert poly is not None
        a, b, c = float(poly[0]), float(poly[1]), float(poly[2])

        # Evaluate at lookahead row (45% down BEV)
        y_eval = self.BEV_H * 0.45
        x_eval = a * (y_eval ** 2) + b * y_eval + c
        lateral_error = float(np.clip((x_eval - self.BEV_W * 0.5) / (self.BEV_W * 0.5), -1.0, 1.0))

        # Heading error: dx/dy (negative because y increases downward in image)
        dx_dy = 2.0 * a * y_eval + b
        heading_error = float(np.arctan(-dx_dy))

        # Geometric curvature in normalized BEV units
        curvature = float(abs(2.0 * a) / ((1.0 + dx_dy ** 2) ** 1.5) * self.BEV_H)

        # Project smooth centerline back to original FPV frame coordinates
        sample_ys = np.linspace(self.BEV_H * 0.08, self.BEV_H * 0.96, 20)
        sample_xs = np.clip(a * (sample_ys ** 2) + b * sample_ys + c, 0.0, float(self.BEV_W - 1))
        bev_pts = np.stack([sample_xs, sample_ys], axis=1).reshape(-1, 1, 2).astype(np.float32)
        roi_pts = cv2.perspectiveTransform(bev_pts, m_inv).reshape(-1, 2)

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
        )

    def draw_overlay(
        self,
        frame: np.ndarray,
        result: LaneResult,
        wheel_pct: float = 50.0,
        speed_pct: float = 0.0,
    ) -> np.ndarray:
        """Render yellow centerline trajectory and green Wheel/Speed telemetry onto a copy of frame."""
        out = frame.copy()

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

        # Crisp green telemetry text with dark shadow for indoor lighting legibility
        wheel_text = f"Wheel: {wheel_pct:5.1f}%"
        speed_text = f"Speed: {speed_pct:5.1f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.75
        thickness = 2

        for idx, text in enumerate((wheel_text, speed_text)):
            org = (18, 34 + idx * 32)
            cv2.putText(out, text, (org[0] + 1, org[1] + 1), font, scale, (15, 15, 15), thickness + 2, cv2.LINE_AA)
            cv2.putText(out, text, org, font, scale, self.overlay_text_color, thickness, cv2.LINE_AA)

        return out
