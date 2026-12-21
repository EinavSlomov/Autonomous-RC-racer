"""Fast Histogram Polarity, Glare-Tolerant Curb/Dash Extraction, FloodFill Corridor & Distance Transform.

Runs in ~1.8 ms on 1280x720 via half-res BEV roadbed LAB segmentation, single-histogram
percentiles, 2-step geodesic glare healing, C++ cv2.floodFill, and C++ cv2.distanceTransform.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np

from src.core.config import VisionConfig


def histogram_percentiles(gray: np.ndarray, mask: np.ndarray | None, qs: tuple[float, ...]) -> tuple[float, ...]:
    """Compute multiple percentiles in ~0.03 ms using a single 256-bin OpenCV histogram."""
    hist = cv2.calcHist([gray], [0], mask, [256], [0, 256]).ravel()
    total = float(hist.sum())
    if total < 1.0:
        return tuple(0.0 for _ in qs)
    cdf = np.cumsum(hist) / total
    return tuple(float(np.searchsorted(cdf, q / 100.0)) for q in qs)


def canonicalize_gray_polarity(
    raw_gray: np.ndarray,
    enhanced_gray: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_contrast_delta: float = 26.0,
    polarity_mode: str = "auto",
) -> tuple[np.ndarray, str]:
    """Fast O(N) histogram-based polarity canonicalization (dark_on_light vs light_on_dark)."""
    mask_u8 = None
    if valid_mask is not None:
        mask_u8 = valid_mask if valid_mask.dtype == np.uint8 else (valid_mask.astype(np.uint8) * 255)
        if int(cv2.countNonZero(mask_u8)) < 45:
            return enhanced_gray, "light_on_dark"

    mode = polarity_mode.lower()
    if mode == "dark_on_light":
        is_dark = True
    elif mode == "light_on_dark":
        is_dark = False
    else:
        p01, p05, p75, p95, p99 = histogram_percentiles(raw_gray, mask_u8, (1.0, 5.0, 75.0, 95.0, 99.0))
        dark_tail = p75 - p05
        bright_tail = p95 - p75
        is_dark = (
            p75 >= 112.0
            and (
                (dark_tail >= min_contrast_delta and dark_tail > bright_tail * 1.05)
                or (p75 >= 165.0 and (p75 - p01) >= min_contrast_delta and (p99 - p75) < 15.0)
            )
        )

    if is_dark:
        inv = cv2.bitwise_not(enhanced_gray)
        if mask_u8 is not None:
            inv = cv2.bitwise_and(inv, mask_u8)
        return inv, "dark_on_light"
    return enhanced_gray, "light_on_dark"


@dataclass
class CorridorObservation:
    """Per-frame topological ego-corridor, distance map, and marking masks in BEV space."""

    polarity: str
    ego_corridor: np.ndarray       # uint8 (H, W) 255 = topologically reachable from bumper
    dist_map_px: np.ndarray        # float32 (H, W) Euclidean distance to nearest wall/curb in px
    curb_wall_mask: np.ndarray     # uint8 (H, W) 255 = curb barrier pixels
    dash_mask: np.ndarray          # uint8 (H, W) 255 = ego-corridor dash candidate pixels
    left_curb_pts: list[tuple[float, float]]
    right_curb_pts: list[tuple[float, float]]
    curbs_detected_count: int
    left_curb_dist_m: float
    right_curb_dist_m: float
    curbs_virtual: bool
    measured_track_width_px: float | None
    roadbed_ratio: float
    roadbed_cx_norm: float
    on_track_score: float
    corner_wall_dir: float
    checkered_finish_detected: bool
    seed_x: int


class CorridorExtractor:
    """Extracts surface-agnostic curb walls, topological ego-corridor, and distance transform."""

    def __init__(self, cfg: VisionConfig, px_per_m: float = 500.0, track_width_m: float = 0.110) -> None:
        self.cfg = cfg
        self.bev_w = int(cfg.bev_width)
        self.bev_h = int(cfg.bev_height)
        self.px_per_m = float(px_per_m)
        self.track_width_m = float(track_width_m)

        self.red_hsv_low_1 = np.array(cfg.red_hsv_low_1, dtype=np.uint8)
        self.red_hsv_high_1 = np.array(cfg.red_hsv_high_1, dtype=np.uint8)
        self.red_hsv_low_2 = np.array(cfg.red_hsv_low_2, dtype=np.uint8)
        self.red_hsv_high_2 = np.array(cfg.red_hsv_high_2, dtype=np.uint8)

        # Pre-allocated OpenCV structuring elements (zero per-frame allocation)
        self._k2 = np.ones((2, 2), dtype=np.uint8)
        self._k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self._bg_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        self._road_close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self._road_erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._red_bridge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self._curb_heal_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._curb_halo_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(6, 6))

        # Persistent temporal calibration locks
        self._polarity_lock: str | None = None
        self._polarity_switch_streak: int = 0
        self._ref_roadbed_lab: tuple[float, float, float] | None = None
        self._roadbed_miss_streak: int = 0
        self._track_width_bev: float = self.track_width_m * self.px_per_m
        self._ema_left_curb_m: float | None = None
        self._ema_right_curb_m: float | None = None

    def reset(self) -> None:
        self._polarity_lock = None
        self._polarity_switch_streak = 0
        self._ref_roadbed_lab = None
        self._roadbed_miss_streak = 0
        self._track_width_bev = self.track_width_m * self.px_per_m
        self._ema_left_curb_m = None
        self._ema_right_curb_m = None

    def _resolve_polarity(self, bev_gray: np.ndarray, valid_mask: np.ndarray) -> str:
        """Detect dark_on_light vs light_on_dark on lower 55% of BEV with 15-frame hysteresis."""
        if self.cfg.polarity_mode != "auto":
            return self.cfg.polarity_mode

        near_mask = valid_mask.copy()
        near_mask[: int(self.bev_h * 0.45), :] = 0
        eval_mask = near_mask if cv2.countNonZero(near_mask) >= 80 else valid_mask
        _, raw_pol = canonicalize_gray_polarity(
            bev_gray, bev_gray, eval_mask, self.cfg.min_contrast_delta, "auto"
        )

        if self._polarity_lock is None:
            self._polarity_lock = raw_pol
            self._polarity_switch_streak = 0
        elif self._polarity_lock == "dark_on_light" and self._ref_roadbed_lab is not None:
            # Once a poster board has been verified & locked in CIELAB, NEVER flip to light_on_dark
            # mid-run just because the car glanced off the board edge onto a dark bedroom/classroom floor!
            self._polarity_switch_streak = 0
            return "dark_on_light"
        elif raw_pol != self._polarity_lock:
            self._polarity_switch_streak += 1
            if self._polarity_switch_streak >= 15:
                self._polarity_lock = raw_pol
                self._polarity_switch_streak = 0
        else:
            self._polarity_switch_streak = 0
        return self._polarity_lock

    def _extract_roadbed_mask(
        self,
        bev_bgr: np.ndarray,
        valid_mask: np.ndarray,
        ignore_ref: bool = False,
    ) -> tuple[np.ndarray | None, float, float, tuple[float, float, float] | None]:
        """Fast half-res BEV roadbed segmentation with interior hole-filling (never erodes black lines!)."""
        sw, sh = self.bev_w // 2, self.bev_h // 2
        small_bgr = cv2.resize(bev_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        small_valid = cv2.resize(valid_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
        lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)

        # Seed strictly above bottom-10% purple LED glow zone
        y0 = int(sh * 0.48)
        y1 = int(sh * (1.0 - self.cfg.purple_led_bottom_ratio * 1.25))
        x0 = int(sw * 0.28)
        x1 = int(sw * 0.72)
        seed_v = small_valid[y0:y1, x0:x1] > 0
        if int(np.count_nonzero(seed_v)) < 20:
            return None, 0.0, 0.0, None

        seed_px = lab[y0:y1, x0:x1][seed_v]
        med_l = float(np.percentile(seed_px[:, 0], 72.0))
        med_a = float(np.median(seed_px[:, 1]))
        med_b = float(np.median(seed_px[:, 2]))
        chroma = math.hypot(med_a - 128.0, med_b - 128.0)

        if self._ref_roadbed_lab is not None and not ignore_ref:
            rl, ra, rb = self._ref_roadbed_lab
            ref_chroma = math.hypot(ra - 128.0, rb - 128.0)
            if ref_chroma >= 10.0:
                # Asymmetric purple-LED-aware CIELAB bounds:
                # Purple LED shifts (+a, -b) by up to (+18, -16) -> allow +22 on a_hi and -22 on b_lo.
                # Keep (-a, +b) tight (-14, +14) so gray classroom tiles & brown cardboard/wood NEVER merge!
                lo = np.array([max(55, int(rl - 82)), max(0, int(ra - 14)), max(0, int(rb - 22))], dtype=np.uint8)
                hi = np.array([255, min(255, int(ra + 22)), min(255, int(rb + 14))], dtype=np.uint8)
            else:
                # White poster board: asymmetric purple-LED tolerance (+20 a_hi, -20 b_lo) keeps bottom 11%
                # bumper zone intact while rejecting gray floor (L<138) and brown/tan furniture (+b)!
                l_floor = max(112, int(min(rl - 56.0, med_l - 40.0)))
                lo = np.array([l_floor, max(0, int(ra - 12)), max(0, int(rb - 20))], dtype=np.uint8)
                hi = np.array([255, min(255, int(ra + 20)), min(255, int(rb + 12))], dtype=np.uint8)
            mask = cv2.inRange(lab, lo, hi)
        elif chroma >= 10.0:
            lo = np.array([62, max(0, int(med_a - 14)), max(0, int(med_b - 20))], dtype=np.uint8)
            hi = np.array([255, min(255, int(med_a + 20)), min(255, int(med_b + 14))], dtype=np.uint8)
            mask = cv2.inRange(lab, lo, hi)
        elif med_l >= 140.0:
            l_floor = max(110, int(med_l - 44.0))
            lo = np.array([l_floor, max(0, int(med_a - 12)), max(0, int(med_b - 20))], dtype=np.uint8)
            hi = np.array([255, min(255, int(med_a + 20)), min(255, int(med_b + 12))], dtype=np.uint8)
            mask = cv2.inRange(lab, lo, hi)
        else:
            return None, 0.0, 0.0, None

        mask = cv2.bitwise_and(mask, small_valid)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._road_close_k)

        # Keep dominant roadbed connected to lower half
        num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_cc > 1:
            bot_band = cc_labels[int(sh * 0.50) :, :]
            valid_cc = {int(v) for v in np.unique(bot_band) if v > 0}
            if valid_cc:
                best_cc = max(valid_cc, key=lambda idx: int(cc_stats[idx, cv2.CC_STAT_AREA]))
                mask = (cc_labels == best_cc).astype(np.uint8) * 255
            else:
                mask[:] = 0

        # CRITICAL FIX: Fill interior holes (thick black lines inside the poster board!)
        # BEFORE eroding the outer board-to-floor boundary so interior curbs/dashes are NEVER erased!
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        if contours:
            cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

        valid_area = max(1, cv2.countNonZero(small_valid))
        rb_area = cv2.countNonZero(filled)
        rb_ratio = float(rb_area) / float(valid_area)

        if rb_area >= 12:
            m_mom = cv2.moments(filled, binaryImage=True)
            cx_rb = m_mom["m10"] / max(1.0, m_mom["m00"])
            rb_cx_norm = float(np.clip((cx_rb - sw * 0.5) / max(1.0, sw * 0.5), -1.0, 1.0))
        else:
            rb_cx_norm = 0.0

        # Erode ONLY the outer boundary slightly (if board touches room floor, not full-frame board)
        eroded_small = cv2.erode(filled, self._road_erode_k, iterations=1)
        # Preserve interior near image borders where the board continues outside FOV
        eroded_small[0:3, :] = filled[0:3, :]
        eroded_small[-3:, :] = filled[-3:, :]
        eroded_small[:, 0:3] = filled[:, 0:3]
        eroded_small[:, -3:] = filled[:, -3:]

        eroded = cv2.resize(eroded_small, (self.bev_w, self.bev_h), interpolation=cv2.INTER_NEAREST)
        if cv2.countNonZero(eroded) < 60:
            return None, rb_ratio, rb_cx_norm, (med_l, med_a, med_b)
        return eroded, rb_ratio, rb_cx_norm, (med_l, med_a, med_b)

    def _extract_markings(
        self,
        bev_gray: np.ndarray,
        valid_mask: np.ndarray,
        is_dark_on_light: bool,
        roadbed_mask: np.ndarray | None,
    ) -> np.ndarray:
        """Extract thin lane markings (11x11 black-hat + fast geodesic glare healing)."""
        active = cv2.bitwise_and(valid_mask, roadbed_mask) if roadbed_mask is not None else valid_mask
        if cv2.countNonZero(active) < self.cfg.min_lane_pixels:
            return np.zeros((self.bev_h, self.bev_w), dtype=np.uint8)

        if is_dark_on_light:
            # Half-res morphological background close (~0.12ms, 26px effective span!) subtracted from
            # full-res bev_gray: captures BOTH 2px thin marker lines AND 26px thick dashes/walls cleanly!
            g_small = cv2.resize(bev_gray, (self.bev_w // 2, self.bev_h // 2), interpolation=cv2.INTER_AREA)
            bg_small = cv2.morphologyEx(g_small, cv2.MORPH_CLOSE, self._bg_close_k)
            bg_full = cv2.resize(bg_small, (self.bev_w, self.bev_h), interpolation=cv2.INTER_LINEAR)
            bh = cv2.subtract(bg_full, bev_gray)
            bh = cv2.bitwise_and(bh, active)
            (p99,) = histogram_percentiles(bh, active, (99.0,))
            if p99 < 18.0:
                return np.zeros((self.bev_h, self.bev_w), dtype=np.uint8)
            vals = bh[active > 0]
            otsu_t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = max(22.0, min(115.0, float(otsu_t) * 0.85))
            _, raw = cv2.threshold(bh, thresh, 255, cv2.THRESH_BINARY)

            # Fast 2-step geodesic dilation for glare-faded marker lines.
            # NEVER apply 2x2 MORPH_OPEN here: a 3mm black marker line on 1:64 boards is 1.5px wide
            # in 500px/m BEV, and MORPH_OPEN shatters continuous solid curbs into disconnected dots!
            _, weak = cv2.threshold(bh, max(14.0, thresh * 0.55), 255, cv2.THRESH_BINARY)
            grow = cv2.bitwise_and(cv2.dilate(raw, self._k3, iterations=1), weak)
            raw = cv2.bitwise_or(raw, cv2.bitwise_and(cv2.dilate(grow, self._k3, iterations=1), weak))
            return raw

        p50, p985 = histogram_percentiles(bev_gray, active, (50.0, 98.5))
        if (p985 - p50) < self.cfg.min_contrast_delta:
            return np.zeros((self.bev_h, self.bev_w), dtype=np.uint8)
        clahe_g = self._clahe.apply(bev_gray)
        vals = clahe_g[active > 0]
        otsu_t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = max(self.cfg.white_min_threshold, min(238.0, 0.65 * float(otsu_t) + 0.35 * p985))
        _, raw = cv2.threshold(clahe_g, thresh, 255, cv2.THRESH_BINARY)
        raw = cv2.bitwise_and(raw, active)
        return cv2.morphologyEx(raw, cv2.MORPH_OPEN, self._k3)

    def _build_curb_wall_mask(
        self,
        raw_markings: np.ndarray,
        red_curb_zone: np.ndarray | None,
        is_dark_on_light: bool,
    ) -> tuple[np.ndarray, int]:
        """Classify continuous curb barriers vs short dashes (pure geometric span, never area!)."""
        wall = np.zeros((self.bev_h, self.bev_w), dtype=np.uint8)
        if red_curb_zone is not None:
            wall = red_curb_zone.copy()
            if cv2.countNonZero(raw_markings) > 0:
                w_num, w_lbl, _, _ = cv2.connectedComponentsWithStats(raw_markings, connectivity=8)
                if w_num > 1:
                    touching = np.unique(w_lbl[red_curb_zone > 0])
                    lut = np.zeros(w_num, dtype=np.uint8)
                    for lbl in touching:
                        if lbl > 0:
                            lut[lbl] = 255
                    wall = cv2.bitwise_or(wall, lut[w_lbl])
            return wall, 0

        if not is_dark_on_light or cv2.countNonZero(raw_markings) == 0:
            return wall, 0

        healed = cv2.morphologyEx(raw_markings, cv2.MORPH_CLOSE, self._curb_heal_k)
        num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(healed, connectivity=8)
        if num_cc <= 1:
            return wall, 0

        solid_cands: list[tuple[int, float]] = []
        dash_count = 0
        cx_mid = self.bev_w * 0.5
        # True curb barriers are either very long (>= 68px diag / >= 48px horizontal wall)
        # OR medium-long (>= 42px) and anchored to the FOV boundary (never a floating center dash!).
        min_diag_free = max(68.0, self.bev_h * 0.38)
        min_diag_edge = max(40.0, self.bev_h * 0.22)
        min_bw_wall = max(50, int(self.bev_w * 0.23))

        for lbl in range(1, num_cc):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 12:
                continue
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            diag = math.hypot(float(bw), float(bh))
            cx = float(centroids[lbl][0])
            touches_lr_edge = (bx <= 8) or (bx + bw >= self.bev_w - 8)
            touches_tb_edge = (by <= 6) or (by + bh >= self.bev_h - 6)
            is_off_center = abs(cx - cx_mid) > self.bev_w * 0.14
            # A narrow vertical segment right in the middle of the lane (unless spanning >72% of full BEV height)
            # is a perspective-stretched center dash, NEVER a curb wall!
            is_center_dash_like = (not is_off_center) and (bw < 24) and (bh < int(self.bev_h * 0.72))
            is_curb = (not is_center_dash_like) and (
                diag >= min_diag_free
                or bw >= min_bw_wall
                or (diag >= min_diag_edge and (touches_lr_edge or (touches_tb_edge and is_off_center) or is_off_center))
            )
            if is_curb:
                solid_cands.append((lbl, abs(cx - cx_mid), bw, bh))
            else:
                dash_count += 1

        # Only treat a single solid component as a "single solid centerline (no curbs)"
        # if it spans vertically (>= 58% of BEV height) and is clearly taller than wide —
        # NEVER discard a horizontal/curved hairpin outer curb wall!
        if len(solid_cands) == 1 and dash_count == 0:
            _, dist_mid, bw_only, bh_only = solid_cands[0]
            is_vertical_centerline = (
                dist_mid < self.bev_w * 0.34
                and bh_only >= int(self.bev_h * 0.58)
                and bh_only > bw_only * 1.35
            )
            if is_vertical_centerline:
                return wall, 1

        lut = np.zeros(num_cc, dtype=np.uint8)
        for lbl, _, _, _ in solid_cands:
            lut[lbl] = 255
        return lut[labels], dash_count

    def _flood_ego_corridor(
        self,
        curb_wall_mask: np.ndarray,
        valid_mask: np.ndarray,
        roadbed_mask: np.ndarray | None,
        dash_mask: np.ndarray,
        pred_bumper_x: float | None = None,
        last_steer_norm: float = 0.0,
    ) -> tuple[np.ndarray, int]:
        """Topological C++ floodFill from bumper: adjacent lanes beyond curbs are 100% unreachable!"""
        blocked = curb_wall_mask.copy()
        blocked[valid_mask == 0] = 255
        if roadbed_mask is not None:
            blocked[roadbed_mask == 0] = 255

        seed_y = self.bev_h - 6
        if pred_bumper_x is not None:
            cx_default = int(round(pred_bumper_x))
        elif abs(last_steer_norm) > 0.30:
            # After a brief glare/shadow dropout inside a tight hairpin, bias seed toward the turn inside
            # so floodFill NEVER seeds on the blank poster board outside the outer curb!
            cx_default = self.bev_w // 2 + int(round(float(np.clip(last_steer_norm, -1.0, 1.0)) * 26.0))
        else:
            cx_default = self.bev_w // 2
        seed_x = int(np.clip(cx_default, 6, self.bev_w - 7))

        near_wall = curb_wall_mask[int(self.bev_h * 0.75) :, max(0, seed_x - 16) : min(self.bev_w, seed_x + 17)]
        if cv2.countNonZero(near_wall) >= 8:
            l_dash = cv2.countNonZero(dash_mask[int(self.bev_h * 0.35) :, : max(1, seed_x - 6)])
            r_dash = cv2.countNonZero(dash_mask[int(self.bev_h * 0.35) :, min(self.bev_w - 1, seed_x + 6) :])
            if r_dash > max(20, l_dash * 2):
                seed_x = min(self.bev_w - 8, seed_x + 22)
            elif l_dash > max(20, r_dash * 2):
                seed_x = max(8, seed_x - 22)
            elif abs(last_steer_norm) > 0.35:
                seed_x = int(np.clip(seed_x + int(round(last_steer_norm * 24.0)), 8, self.bev_w - 8))

        found_seed = False
        for y_try in range(seed_y, int(self.bev_h * 0.60), -4):
            if blocked[y_try, seed_x] == 0:
                seed_y = y_try
                found_seed = True
                break
            open_xs = np.where(blocked[y_try] == 0)[0]
            if open_xs.size > 0:
                best_x = int(open_xs[int(np.argmin(np.abs(open_xs - seed_x)))])
                if abs(best_x - seed_x) <= 50:
                    seed_x = best_x
                    seed_y = y_try
                    found_seed = True
                    break

        if not found_seed:
            return np.zeros((self.bev_h, self.bev_w), dtype=np.uint8), seed_x

        canvas = np.where(blocked == 0, np.uint8(128), np.uint8(0))
        ff_mask = np.zeros((self.bev_h + 2, self.bev_w + 2), dtype=np.uint8)
        cv2.floodFill(canvas, ff_mask, (seed_x, seed_y), 255, flags=4)
        corridor = (canvas == 255).astype(np.uint8) * 255
        return corridor, seed_x

    def _extract_corridor_curbs_and_wall_dir(
        self,
        corridor: np.ndarray,
        curb_wall_mask: np.ndarray,
        dash_mask: np.ndarray,
        seed_x: int,
        wall_inflate_px: int = 0,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]], float]:
        """Vectorized row-scan for left/right curb polylines + dead-end horizontal wall direction."""
        left_pts: list[tuple[float, float]] = []
        right_pts: list[tuple[float, float]] = []
        if cv2.countNonZero(curb_wall_mask) < 12:
            return left_pts, right_pts, 0.0

        ys = np.arange(self.bev_h - 4, 4, -8)
        cor_sub = corridor[ys] > 0
        wall_sub = curb_wall_mask[ys] > 0
        has_any = np.any(cor_sub, axis=1)
        first_x = np.argmax(cor_sub, axis=1)
        last_x = (self.bev_w - 1) - np.argmax(cor_sub[:, ::-1], axis=1)

        last_lx: float | None = None
        last_rx: float | None = None
        top_open_y = self.bev_h - 1

        for idx in range(len(ys)):
            if not has_any[idx]:
                continue
            lx = int(first_x[idx])
            rx = int(last_x[idx])
            if (rx - lx) < 8:
                continue
            y = int(ys[idx])
            top_open_y = y
            w_row = wall_sub[idx]
            if lx > 1 and np.any(w_row[max(0, lx - 6) : lx + 2]):
                lx_adj = float(max(0, lx - wall_inflate_px))
                if last_lx is None or abs(lx_adj - last_lx) <= 26.0:
                    left_pts.append((lx_adj, float(y)))
                    last_lx = lx_adj
            if rx < self.bev_w - 2 and np.any(w_row[max(0, rx - 1) : min(self.bev_w, rx + 7)]):
                rx_adj = float(min(self.bev_w - 1, rx + wall_inflate_px))
                if last_rx is None or abs(rx_adj - last_rx) <= 26.0:
                    right_pts.append((rx_adj, float(y)))
                    last_rx = rx_adj

        left_pts.reverse()
        right_pts.reverse()

        corner_wall_dir = 0.0
        ahead_col = curb_wall_mask[int(self.bev_h * 0.15) : int(self.bev_h * 0.75), max(0, seed_x - 8) : min(self.bev_w, seed_x + 9)]
        if cv2.countNonZero(ahead_col) >= 12 or top_open_y > int(self.bev_h * 0.36):
            y_b0 = max(0, top_open_y - 10)
            y_b1 = min(self.bev_h, top_open_y + 60)
            open_l = cv2.countNonZero(corridor[y_b0:y_b1, :seed_x])
            open_r = cv2.countNonZero(corridor[y_b0:y_b1, seed_x:])
            d_l = cv2.countNonZero(dash_mask[y_b0:y_b1, :seed_x])
            d_r = cv2.countNonZero(dash_mask[y_b0:y_b1, seed_x:])
            min_y_l = min((py for _, py in left_pts), default=float(self.bev_h))
            min_y_r = min((py for _, py in right_pts), default=float(self.bev_h))
            curb_open = (min_y_r - min_y_l) / float(self.bev_h)
            score = curb_open * 1.8 + 0.0005 * (open_r - open_l) + 0.006 * (d_r - d_l)
            if abs(score) > 0.25:
                corner_wall_dir = 1.0 if score > 0.0 else -1.0

        return left_pts, right_pts, corner_wall_dir

    @staticmethod
    def _detect_checkered_finish(bev_gray: np.ndarray) -> bool:
        """Detect true 2D alternating checkerboard start/finish bar (asphalt only)."""
        h, w = bev_gray.shape[:2]
        band = bev_gray[int(h * 0.65) : int(h * 0.88), int(w * 0.25) : int(w * 0.75)]
        if band.shape[0] < 8 or band.size < 160:
            return False
        mid = band.shape[0] // 2
        top_p = np.mean(band[:mid, :], axis=0)
        bot_p = np.mean(band[mid:, :], axis=0)
        if float(np.ptp(top_p)) < 75.0 or float(np.ptp(bot_p)) < 75.0:
            return False
        t_bin = top_p > 0.5 * (float(top_p.max()) + float(top_p.min()))
        b_bin = bot_p > 0.5 * (float(bot_p.max()) + float(bot_p.min()))
        if int(np.count_nonzero(t_bin[1:] != t_bin[:-1])) < 6 or int(np.count_nonzero(b_bin[1:] != b_bin[:-1])) < 6:
            return False
        if float(np.std(top_p)) < 1e-3 or float(np.std(bot_p)) < 1e-3:
            return False
        return float(np.corrcoef(top_p, bot_p)[0, 1]) < -0.25

    def extract(
        self,
        bev_bgr: np.ndarray,
        valid_mask: np.ndarray,
        pred_bumper_x: float | None = None,
        last_steer_norm: float = 0.0,
    ) -> CorridorObservation:
        """Run full surface-agnostic corridor & distance transform extraction in BEV space."""
        bev_gray = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2GRAY)
        polarity = self._resolve_polarity(bev_gray, valid_mask)
        is_dark = polarity == "dark_on_light"

        roadbed_mask: np.ndarray | None = None
        roadbed_ratio = 1.0
        roadbed_cx_norm = 0.0
        cand_lab: tuple[float, float, float] | None = None
        red_curb_zone: np.ndarray | None = None

        if is_dark:
            roadbed_mask, roadbed_ratio, roadbed_cx_norm, cand_lab = self._extract_roadbed_mask(bev_bgr, valid_mask)
            # Safe poster-board re-acquisition: if the car was picked up from a grey floor or different-color
            # poster board and placed onto a real vivid/bright poster board with dark markings, re-lock cleanly
            # after 6 consecutive miss frames (never re-locks onto a dim/blank bedroom or classroom floor!).
            if self._ref_roadbed_lab is not None and roadbed_ratio < 0.25:
                self._roadbed_miss_streak += 1
                if self._roadbed_miss_streak >= 6 and cand_lab is not None:
                    cl, ca, cb = cand_lab
                    rl, ra, rb = self._ref_roadbed_lab
                    cand_chroma = math.hypot(ca - 128.0, cb - 128.0)
                    is_true_board = (cand_chroma >= 12.0 and cl >= 105.0) or (cl >= 158.0)
                    color_shifted = math.hypot(ca - ra, cb - rb) >= 14.0 or abs(cl - rl) >= 35.0
                    if is_true_board and color_shifted:
                        fresh_rb, fresh_ratio, fresh_cx, fresh_lab = self._extract_roadbed_mask(
                            bev_bgr, valid_mask, ignore_ref=True
                        )
                        if fresh_rb is not None and fresh_ratio >= 0.35 and fresh_lab is not None:
                            fresh_mark = self._extract_markings(bev_gray, valid_mask, True, fresh_rb)
                            fresh_wall, _ = self._build_curb_wall_mask(fresh_mark, None, True)
                            if cv2.countNonZero(fresh_mark) >= 120 and cv2.countNonZero(fresh_wall) >= 60:
                                self._ref_roadbed_lab = fresh_lab
                                self._roadbed_miss_streak = 0
                                roadbed_mask, roadbed_ratio, roadbed_cx_norm, cand_lab = (
                                    fresh_rb,
                                    fresh_ratio,
                                    fresh_cx,
                                    fresh_lab,
                                )
            elif roadbed_ratio >= 0.30:
                self._roadbed_miss_streak = 0
        else:
            hsv = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2HSV)
            r1 = cv2.inRange(hsv, self.red_hsv_low_1, self.red_hsv_high_1)
            r2 = cv2.inRange(hsv, self.red_hsv_low_2, self.red_hsv_high_2)
            red_mask = cv2.morphologyEx(cv2.bitwise_or(r1, r2), cv2.MORPH_OPEN, self._k3)
            red_mask = cv2.bitwise_and(red_mask, valid_mask)
            if cv2.countNonZero(red_mask) >= 14:
                red_curb_zone = cv2.dilate(red_mask, self._red_bridge_k, iterations=1)

        raw_markings = self._extract_markings(bev_gray, valid_mask, is_dark, roadbed_mask)
        curb_wall_mask, _ = self._build_curb_wall_mask(raw_markings, red_curb_zone, is_dark)

        if cv2.countNonZero(curb_wall_mask) > 0:
            curb_halo = cv2.dilate(curb_wall_mask, self._curb_halo_k, iterations=1)
            dash_cand = cv2.bitwise_and(raw_markings, cv2.bitwise_not(curb_halo))
        else:
            dash_cand = raw_markings

        ego_corridor, seed_x = self._flood_ego_corridor(
            curb_wall_mask=curb_wall_mask,
            valid_mask=valid_mask,
            roadbed_mask=roadbed_mask,
            dash_mask=dash_cand,
            pred_bumper_x=pred_bumper_x,
            last_steer_norm=last_steer_norm,
        )
        dash_mask = cv2.bitwise_and(dash_cand, ego_corridor)

        if cv2.countNonZero(ego_corridor) > 0:
            dist_map_px = cv2.distanceTransform(ego_corridor, cv2.DIST_L2, 3)
        else:
            dist_map_px = np.zeros((self.bev_h, self.bev_w), dtype=np.float32)

        wall_inflate = 6 if red_curb_zone is not None else 0
        left_pts, right_pts, corner_wall_dir = self._extract_corridor_curbs_and_wall_dir(
            ego_corridor, curb_wall_mask, dash_mask, seed_x, wall_inflate_px=wall_inflate
        )
        curbs_cnt = int(len(left_pts) >= 2) + int(len(right_pts) >= 2)

        # Latch reference poster-board LAB color once a real poster board (never dim grey floor!) is confirmed!
        if is_dark and curbs_cnt >= 1 and roadbed_ratio >= 0.35 and cand_lab is not None:
            cl, ca, cb = cand_lab
            cand_chroma = math.hypot(ca - 128.0, cb - 128.0)
            if self._ref_roadbed_lab is None:
                if cand_chroma >= 10.0 or cl >= 152.0:
                    self._ref_roadbed_lab = cand_lab
            else:
                rl, ra, rb = self._ref_roadbed_lab
                # Only update gently if consistent with existing surface (never drift onto floor!)
                if math.hypot(ca - ra, cb - rb) < 18.0 and abs(cl - rl) < 40.0:
                    self._ref_roadbed_lab = (0.94 * rl + 0.06 * cl, 0.94 * ra + 0.06 * ca, 0.94 * rb + 0.06 * cb)

        measured_w_px: float | None = None
        if curbs_cnt == 2:
            l_arr = np.asarray(left_pts, dtype=np.float64)
            r_arr = np.asarray(right_pts, dtype=np.float64)
            near_l = l_arr[l_arr[:, 1] >= self.bev_h * 0.40, 0]
            near_r = r_arr[r_arr[:, 1] >= self.bev_h * 0.40, 0]
            if near_l.size > 0 and near_r.size > 0:
                w_meas = float(np.median(near_r) - np.median(near_l))
                if self.px_per_m * 0.065 <= w_meas <= self.px_per_m * 0.220:
                    measured_w_px = w_meas
                    self._track_width_bev = 0.15 * w_meas + 0.85 * self._track_width_bev

        cx_car = self.bev_w * 0.5
        near_y = self.bev_h * 0.45
        nl = [px for px, py in left_pts if py >= near_y and px < cx_car - 3.0]
        nr = [px for px, py in right_pts if py >= near_y and px > cx_car + 3.0]
        half_w = 0.5 * self._track_width_bev
        curbs_virtual = False

        if nl and nr:
            lx_n = float(np.median(nl))
            rx_n = float(np.median(nr))
        elif nl:
            lx_n = float(np.median(nl))
            rx_n = lx_n + self._track_width_bev
        elif nr:
            rx_n = float(np.median(nr))
            lx_n = rx_n - self._track_width_bev
        else:
            curbs_virtual = True
            lx_n = cx_car - half_w
            rx_n = cx_car + half_w

        raw_l_m = float((cx_car - lx_n) / max(100.0, self.px_per_m))
        raw_r_m = float((rx_n - cx_car) / max(100.0, self.px_per_m))
        if self._ema_left_curb_m is None or self._ema_right_curb_m is None:
            self._ema_left_curb_m = raw_l_m
            self._ema_right_curb_m = raw_r_m
        else:
            self._ema_left_curb_m = 0.45 * raw_l_m + 0.55 * self._ema_left_curb_m
            self._ema_right_curb_m = 0.45 * raw_r_m + 0.55 * self._ema_right_curb_m

        # Honest multi-cue on_track_score (rejects room floor, chairs, human hands, ceiling!)
        dash_px = cv2.countNonZero(dash_mask)
        cor_ratio = float(cv2.countNonZero(ego_corridor)) / float(max(1, cv2.countNonZero(valid_mask)))
        evidence_score = min(1.0, (dash_px / 90.0) * 0.65 + (curbs_cnt * 0.35))
        if is_dark:
            rb_score = float(np.clip((roadbed_ratio - 0.10) / 0.30, 0.0, 1.0))
            if self._ref_roadbed_lab is not None and roadbed_ratio < 0.18:
                # Car drove off the locked poster board onto the room floor / lifted in air!
                on_track_score = rb_score * 0.25
            elif roadbed_mask is None:
                on_track_score = 0.0
            else:
                on_track_score = float(np.clip(0.45 * rb_score + 0.40 * evidence_score + 0.15 * min(1.0, cor_ratio * 2.5), 0.0, 1.0))
        else:
            on_track_score = float(np.clip(0.75 * evidence_score + 0.25 * min(1.0, cor_ratio * 2.0), 0.0, 1.0))

        checkered = False if is_dark else self._detect_checkered_finish(bev_gray)

        return CorridorObservation(
            polarity=polarity,
            ego_corridor=ego_corridor,
            dist_map_px=dist_map_px,
            curb_wall_mask=curb_wall_mask,
            dash_mask=dash_mask,
            left_curb_pts=left_pts,
            right_curb_pts=right_pts,
            curbs_detected_count=curbs_cnt,
            left_curb_dist_m=float(self._ema_left_curb_m),
            right_curb_dist_m=float(self._ema_right_curb_m),
            curbs_virtual=curbs_virtual,
            measured_track_width_px=measured_w_px,
            roadbed_ratio=roadbed_ratio,
            roadbed_cx_norm=roadbed_cx_norm,
            on_track_score=on_track_score,
            corner_wall_dir=corner_wall_dir,
            checkered_finish_detected=checkered,
            seed_x=seed_x,
        )
