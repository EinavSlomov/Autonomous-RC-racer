"""Single-Pass Lens Undistortion + Calibrated Pinhole Inverse Perspective Mapping (BEV).

Precomputes OpenCV fixed-point (CV_16SC2) remap LUTs from the verified S13b
1:64 Tech FPV Car camera model so barrel undistortion and metric ground-plane
BEV projection run in a single ~0.2 ms cv2.remap() pass.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

from src.core.config import CameraSpec


class BEVCalibrator:
    """Calibrated metric BEV projector with cached CV_16SC2 remap LUTs."""

    def __init__(
        self,
        camera: CameraSpec | None = None,
        bev_width: int = 220,
        bev_height: int = 180,
        px_per_m: float = 500.0,
        z_min_m: float = 0.055,
        roi_bottom_ratio: float = 0.50,
        camera_center_offset_px: float = 0.0,
    ) -> None:
        self.camera = camera or CameraSpec()
        self.bev_w = int(bev_width)
        self.bev_h = int(bev_height)
        self.px_per_m = float(px_per_m)
        self.z_min_m = float(z_min_m)
        self.roi_bottom_ratio = float(roi_bottom_ratio)
        self.camera_center_offset_px = float(camera_center_offset_px)

        # Cache: (img_w, img_h, offset_rounded) -> (map1, map2, valid_mask, roi_top_y)
        self._lut_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}

    def set_center_offset(self, offset_px: float) -> None:
        self.camera_center_offset_px = float(np.clip(offset_px, -45.0, 45.0))

    @property
    def z_max_m(self) -> float:
        return self.z_min_m + (self.bev_h - 1) / self.px_per_m

    def bev_px_to_metric(self, x_px: float, y_px: float) -> tuple[float, float]:
        """Convert BEV pixel (x_px, y_px) to car-frame metric (x_right_m, z_forward_m)."""
        x_m = (float(x_px) - self.bev_w * 0.5) / self.px_per_m
        z_m = self.z_min_m + (self.bev_h - 1.0 - float(y_px)) / self.px_per_m
        return x_m, z_m

    def metric_to_bev_px(self, x_m: float, z_m: float) -> tuple[float, float]:
        """Convert car-frame metric (x_right_m, z_forward_m) to BEV pixel (x_px, y_px)."""
        x_px = self.bev_w * 0.5 + float(x_m) * self.px_per_m
        y_px = (self.bev_h - 1.0) - (float(z_m) - self.z_min_m) * self.px_per_m
        return x_px, y_px

    def _intrinsics_for_size(self, img_w: int, img_h: int) -> tuple[float, float, float, int]:
        scale_w = img_w / float(max(1, self.camera.ref_width))
        f = self.camera.focal_px_ref * scale_w
        cx = img_w * 0.5 + self.camera_center_offset_px * scale_w
        pitch_rad = math.radians(self.camera.pitch_deg)
        # Horizon at v_h = img_h * horizon_ratio corresponds to Z -> inf => Yc/Zc = tan(pitch)
        cy = img_h * self.camera.horizon_ratio - f * math.tan(pitch_rad)
        roi_top_y = int(round(img_h * (1.0 - self.roi_bottom_ratio)))
        return f, cx, cy, roi_top_y

    def _project_ground_to_image(
        self,
        x_m: np.ndarray,
        z_m: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ground-plane metric coordinates (x_right_m, z_forward_m) to raw image pixels."""
        f, cx, cy, roi_top_y = self._intrinsics_for_size(img_w, img_h)
        h = self.camera.height_m
        pitch_rad = math.radians(self.camera.pitch_deg)
        cp = math.cos(pitch_rad)
        sp = math.sin(pitch_rad)

        # Ground plane in camera coords (camera pitched upward by +pitch_rad)
        xc = x_m
        yc = h * cp + z_m * sp
        zc = np.maximum(1e-4, -h * sp + z_m * cp)

        xn = xc / zc
        yn = yc / zc

        # Apply forward barrel distortion matching S13b wide-angle lens (95 deg pinhole -> ~113 deg real)
        r2 = xn * xn + yn * yn
        k1 = self.camera.barrel_k1
        dist = np.clip(1.0 + k1 * r2, 0.55, 1.35)
        xd = xn * dist
        yd = yn * dist

        u_img = f * xd + cx
        v_img = f * yd + cy
        valid = (
            (u_img >= 1.0)
            & (u_img <= img_w - 2.0)
            & (v_img >= float(roi_top_y + 1))
            & (v_img <= img_h - 2.0)
        )
        return u_img, v_img, valid

    def get_lut(self, img_w: int, img_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Return cached (map1_int16, map2_uint16, bev_valid_mask_u8, roi_top_y) for ROI-sliced remap."""
        off_key = int(round(self.camera_center_offset_px * 2.0))
        key = (int(img_w), int(img_h), off_key)
        if key in self._lut_cache:
            return self._lut_cache[key]

        _, _, _, roi_top_y = self._intrinsics_for_size(img_w, img_h)
        xs_px = np.arange(self.bev_w, dtype=np.float32)
        ys_px = np.arange(self.bev_h, dtype=np.float32)
        gx, gy = np.meshgrid(xs_px, ys_px)

        x_m = (gx - self.bev_w * 0.5) / self.px_per_m
        z_m = self.z_min_m + (self.bev_h - 1.0 - gy) / self.px_per_m

        u_img, v_img, valid = self._project_ground_to_image(x_m, z_m, img_w, img_h)
        v_roi = (v_img - float(roi_top_y)).astype(np.float32)
        u_roi = u_img.astype(np.float32)
        u_roi[~valid] = -1.0
        v_roi[~valid] = -1.0

        map1, map2 = cv2.convertMaps(u_roi, v_roi, cv2.CV_16SC2)
        valid_u8 = (valid.astype(np.uint8)) * 255
        self._lut_cache[key] = (map1, map2, valid_u8, roi_top_y)
        return map1, map2, valid_u8, roi_top_y

    def warp_roi_to_bev(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """Warp bottom ROI of BGR/Gray frame directly into metric undistorted BEV in one pass."""
        h, w = frame.shape[:2]
        map1, map2, valid_mask, roi_top_y = self.get_lut(w, h)
        roi = frame[roi_top_y:h, :]
        bev = cv2.remap(
            roi,
            map1,
            map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return bev, valid_mask, roi_top_y

    def bev_pts_to_image(
        self,
        bev_pts: np.ndarray | list[tuple[float, float]],
        img_w: int,
        img_h: int,
    ) -> list[tuple[int, int]]:
        """Project BEV pixel points [(x_px, y_px), ...] onto raw FPV image pixel coordinates."""
        if len(bev_pts) == 0:
            return []
        arr = np.asarray(bev_pts, dtype=np.float32).reshape(-1, 2)
        x_m = (arr[:, 0] - self.bev_w * 0.5) / self.px_per_m
        z_m = self.z_min_m + (self.bev_h - 1.0 - arr[:, 1]) / self.px_per_m
        u_img, v_img, valid = self._project_ground_to_image(x_m, z_m, img_w, img_h)
        _, _, _, roi_top_y = self._intrinsics_for_size(img_w, img_h)
        out: list[tuple[int, int]] = []
        for u, v, ok in zip(u_img, v_img, valid):
            if ok:
                out.append(
                    (
                        int(np.clip(round(float(u)), 0, img_w - 1)),
                        int(np.clip(round(float(v)), roi_top_y, img_h - 1)),
                    )
                )
        return out

    def metric_pts_to_image(
        self,
        metric_pts: np.ndarray,
        img_w: int,
        img_h: int,
    ) -> list[tuple[int, int]]:
        """Project car-frame metric points [(x_right_m, z_forward_m), ...] onto raw FPV image."""
        if metric_pts.size == 0:
            return []
        arr = np.asarray(metric_pts, dtype=np.float32).reshape(-1, 2)
        u_img, v_img, valid = self._project_ground_to_image(arr[:, 0], arr[:, 1], img_w, img_h)
        _, _, _, roi_top_y = self._intrinsics_for_size(img_w, img_h)
        out: list[tuple[int, int]] = []
        for u, v, ok in zip(u_img, v_img, valid):
            if ok:
                out.append(
                    (
                        int(np.clip(round(float(u)), 0, img_w - 1)),
                        int(np.clip(round(float(v)), roi_top_y, img_h - 1)),
                    )
                )
        return out
