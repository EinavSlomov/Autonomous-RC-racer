"""2D Arc-Length Medial-Axis + Dash-Fusion Path Extractor in Metric Car Coordinates.

Optimized to run in ~0.8 ms CPU:
- Caps distance-transform weight at half track width so wide corridors never pull
  the walker off verified centerline dashes.
- Caps dash-chaining candidates to top-16 (zero O(N^2) latency spikes on noisy frames).
- Strictly corridor-constrained 2D arc-length polyline `[(x_right_m, z_forward_m)]`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np

from src.vision.corridor_extractor import CorridorObservation


@dataclass
class PathExtraction:
    """Extracted 2D metric path and geometric derivatives."""

    detected: bool
    confidence: float
    used_curb_fallback: bool
    path_bev_px: np.ndarray        # (N, 2) float32 in BEV pixels [(x, y)]
    path_metric_m: np.ndarray      # (N, 2) float32 in car frame [(x_right_m, z_forward_m)]
    front_lateral_error_m: float
    front_heading_error_rad: float
    mid_lateral_error_norm: float
    near_lateral_error_norm: float
    heading_error_rad: float
    curvature_norm: float
    signed_curvature_norm: float
    physical_curvature_inv_m: float
    far_curvature_inv_m: float
    far_heading_error_rad: float


class ArcLengthPathExtractor:
    """Walks the 2D medial-axis + dash ridge inside ego_corridor with ego-motion continuity."""

    def __init__(
        self,
        bev_w: int = 220,
        bev_h: int = 180,
        px_per_m: float = 500.0,
        z_min_m: float = 0.055,
        wheelbase_m: float = 0.044,
        max_steer_rad: float = math.radians(19.0),
        track_width_m: float = 0.110,
        ema_alpha: float = 0.45,
        max_lateral_jump_m: float = 0.055,
        min_lane_pixels: int = 24,
        on_track_min_score: float = 0.28,
    ) -> None:
        self.bev_w = int(bev_w)
        self.bev_h = int(bev_h)
        self.px_per_m = float(px_per_m)
        self.z_min_m = float(z_min_m)
        self.wheelbase_m = float(wheelbase_m)
        self.max_steer_rad = float(max_steer_rad)
        self.track_width_m = float(track_width_m)
        self.ema_alpha = float(ema_alpha)
        self.max_lateral_jump_m = float(max_lateral_jump_m)
        self.min_lane_pixels = int(min_lane_pixels)
        self.on_track_min_score = float(on_track_min_score)

        # Precomputed steering fan offsets (11 rays, -62 deg to +62 deg) with strong forward continuity
        self._fan_angles_py = tuple(float(a) for a in np.deg2rad(np.linspace(-62.0, 62.0, 11)))
        self._fan_pen_py = tuple(float(1.0 - 0.38 * (abs(a) / math.radians(62.0))) for a in self._fan_angles_py)
        self._wall_ts = np.linspace(0.10, 0.90, 8, dtype=np.float32)

        self._prev_path_m: np.ndarray | None = None
        self._missed_frames: int = 0
        self._outlier_streak: int = 0
        self._ema_kappa_inv_m: float = 0.0

    def reset(self) -> None:
        self._prev_path_m = None
        self._missed_frames = 0
        self._outlier_streak = 0
        self._ema_kappa_inv_m = 0.0

    def _bev_to_metric(self, pts_px: np.ndarray) -> np.ndarray:
        x_m = (pts_px[:, 0] - self.bev_w * 0.5) / self.px_per_m
        z_m = self.z_min_m + (self.bev_h - 1.0 - pts_px[:, 1]) / self.px_per_m
        return np.stack([x_m, z_m], axis=1).astype(np.float32)

    def _metric_to_bev(self, pts_m: np.ndarray) -> np.ndarray:
        x_px = self.bev_w * 0.5 + pts_m[:, 0] * self.px_per_m
        y_px = (self.bev_h - 1.0) - (pts_m[:, 1] - self.z_min_m) * self.px_per_m
        return np.stack([x_px, y_px], axis=1).astype(np.float32)

    def _predict_prev_path_ego(
        self,
        last_steer_norm: float,
        last_speed_mps: float,
        dt: float,
    ) -> np.ndarray | None:
        """Transform previous metric 2D polyline forward by bicycle-model ego motion."""
        if self._prev_path_m is None or len(self._prev_path_m) < 3:
            return None
        if last_speed_mps <= 0.02 or dt <= 1e-4:
            return self._prev_path_m.copy()
        dt_c = min(float(dt), 0.12)
        steer_rad = float(np.clip(last_steer_norm, -1.0, 1.0)) * self.max_steer_rad
        ds = last_speed_mps * dt_c
        dyaw = (last_speed_mps / max(0.015, self.wheelbase_m)) * math.tan(steer_rad) * dt_c
        cd = math.cos(dyaw)
        sd = math.sin(dyaw)

        x_old = self._prev_path_m[:, 0]
        z_old = self._prev_path_m[:, 1] - ds
        x_new = cd * x_old - sd * z_old
        z_new = sd * x_old + cd * z_old
        keep = z_new >= (self.z_min_m - 0.01)
        if int(np.count_nonzero(keep)) < 3:
            return self._prev_path_m.copy()
        return np.stack([x_new[keep], z_new[keep]], axis=1).astype(np.float32)

    @staticmethod
    def _resample_arc_length(pts: np.ndarray, n_samples: int = 20) -> np.ndarray:
        if len(pts) < 2:
            return pts.copy()
        diffs = np.diff(pts, axis=0)
        seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
        s = np.concatenate([[0.0], np.cumsum(seg_len)])
        total = float(s[-1])
        if total < 1e-5:
            return np.repeat(pts[:1], n_samples, axis=0)
        s_uni = np.linspace(0.0, total, n_samples, dtype=np.float32)
        xs = np.interp(s_uni, s, pts[:, 0])
        ys = np.interp(s_uni, s, pts[:, 1])
        return np.stack([xs, ys], axis=1).astype(np.float32)

    def _select_ego_dash_mask(
        self,
        obs: CorridorObservation,
        pred_bev: np.ndarray | None,
    ) -> np.ndarray:
        """Select bumper-anchored ego centerline dashes strictly inside ego_corridor."""
        if cv2.countNonZero(obs.dash_mask) < self.min_lane_pixels:
            return np.zeros_like(obs.dash_mask)

        num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(obs.dash_mask, connectivity=8)
        if num_cc <= 1:
            return np.zeros_like(obs.dash_mask)

        cx_default = self.bev_w * 0.5
        has_prev = pred_bev is not None and len(pred_bev) >= 3 and self._outlier_streak < 5
        max_jump_px = self.max_lateral_jump_m * self.px_per_m

        cands: list[tuple[int, float]] = []
        for lbl in range(1, num_cc):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 10:
                continue
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
            min_s, max_s = min(bw, bh), max(bw, bh)
            if min_s > 16 and (max_s / max(1.0, float(min_s))) < 1.65:
                continue
            if bw > 78 and bw > 3.2 * max(1, bh) and cy > self.bev_h * 0.55:
                continue

            if has_prev and pred_bev is not None:
                d_pred = float(np.min(np.hypot(pred_bev[:, 0] - cx, pred_bev[:, 1] - cy)))
                center_dist = abs(cx - cx_default)
                if d_pred > max_jump_px * 1.45 and center_dist > self.bev_w * 0.28:
                    continue
                score = 0.72 * d_pred + 0.28 * center_dist + 0.30 * max(0.0, self.bev_h * 0.90 - cy)
            else:
                score = abs(cx - cx_default) + 0.30 * max(0.0, self.bev_h * 0.90 - cy)
            cands.append((lbl, score))

        if not cands:
            return np.zeros_like(obs.dash_mask)

        cands.sort(key=lambda item: item[1])
        # Cap candidate pool to top 16 -> eliminates O(N^2) latency spikes on noisy frames!
        cands = cands[:16]
        best_lbl = cands[0][0]
        all_lbls = [lbl for lbl, _ in cands]
        valid_lbls = [best_lbl]
        has_wall = cv2.countNonZero(obs.curb_wall_mask) >= 12
        wall_m = obs.curb_wall_mask
        ts = self._wall_ts

        def _crosses_wall(x0: float, y0: float, x1: float, y1: float) -> bool:
            if not has_wall:
                return False
            xs = np.clip(np.round(x0 + ts * (x1 - x0)).astype(np.int32), 0, self.bev_w - 1)
            ys = np.clip(np.round(y0 + ts * (y1 - y0)).astype(np.int32), 0, self.bev_h - 1)
            return bool(np.any(wall_m[ys, xs] > 0))

        visited = {best_lbl}
        for direction in ("up", "down"):
            cur_x, cur_y = float(centroids[best_lbl][0]), float(centroids[best_lbl][1])
            dir_x, dir_y = (0.0, -1.0) if direction == "up" else (0.0, 1.0)
            has_dir = False
            max_hops = 10 if direction == "up" else 4
            for _ in range(max_hops):
                best_n = None
                best_c = 1e9
                for cand in all_lbls:
                    if cand in visited:
                        continue
                    nx, ny = float(centroids[cand][0]), float(centroids[cand][1])
                    vx, vy = nx - cur_x, ny - cur_y
                    step_d = math.hypot(vx, vy)
                    if direction == "up":
                        if step_d < 4.0 or step_d > 72.0 or vy > 12.0:
                            continue
                    else:
                        if vy < 3.0 or step_d > 70.0 or abs(vx) > 40.0:
                            continue
                    if _crosses_wall(cur_x, cur_y, nx, ny):
                        continue
                    ux, uy = vx / step_d, vy / step_d
                    if has_dir:
                        align = ux * dir_x + uy * dir_y
                        if align < 0.25:
                            continue
                        ang_pen = (1.0 - align) * 38.0
                    else:
                        ang_pen = abs(ux) * 14.0
                    cost = step_d + ang_pen
                    if cost < best_c:
                        best_c = cost
                        best_n = cand
                if best_n is None:
                    break
                nx, ny = float(centroids[best_n][0]), float(centroids[best_n][1])
                vx, vy = nx - cur_x, ny - cur_y
                norm = max(1e-6, math.hypot(vx, vy))
                dir_x, dir_y = vx / norm, vy / norm
                has_dir = True
                cur_x, cur_y = nx, ny
                visited.add(best_n)
                valid_lbls.append(best_n)

        lut = np.zeros(num_cc, dtype=np.uint8)
        for lbl in valid_lbls:
            lut[lbl] = 255
        return lut[labels]

    def _walk_corridor_ridge(
        self,
        obs: CorridorObservation,
        ego_dash_mask: np.ndarray,
        has_dashes: bool,
    ) -> np.ndarray | None:
        """Walk 2D arc-length path strictly inside ego_corridor along capped dist_map + dash ridge."""
        cor = obs.ego_corridor
        dist_m = obs.dist_map_px
        has_walls = obs.curbs_detected_count >= 1
        half_track_px = 0.5 * self.track_width_m * self.px_per_m
        # Cap distance preference at half track width so wide corridors NEVER pull path off dashes!
        dist_cap = np.minimum(dist_m, half_track_px)

        if has_dashes:
            # Half-res separable blur (~0.08ms) with wider reach to bridge long dash gaps smoothly
            sw, sh = self.bev_w // 2, self.bev_h // 2
            dash_s = cv2.resize(ego_dash_mask, (sw, sh), interpolation=cv2.INTER_AREA)
            dash_b = cv2.GaussianBlur(dash_s, (15, 15), 4.5)
            dash_attr = cv2.resize(dash_b, (self.bev_w, self.bev_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            d_max = float(dash_attr.max())
            if d_max > 1e-3:
                dash_attr *= (48.0 / d_max)
            if has_walls:
                # Dashes dominate centerline; capped dist_map keeps away from walls + tiny medial tie-breaker in gaps
                score_map = np.where(cor > 0, dist_cap * 0.40 + dist_m * 0.04 + dash_attr * 1.85, 0.0).astype(np.float32)
            else:
                score_map = np.where(cor > 0, dash_attr, 0.0).astype(np.float32)
        else:
            if not has_walls or float(dist_m.max()) < 4.0:
                return None
            score_map = np.where(cor > 0, dist_m, 0.0).astype(np.float32)

        if has_dashes:
            ys_d, xs_d = np.where(ego_dash_mask > 0)
            y_bot = float(np.percentile(ys_d, 90.0))
            near_m = ys_d >= (y_bot - 14.0)
            x0 = float(np.median(xs_d[near_m]))
            y0 = min(float(self.bev_h - 4), y_bot)
            heading = -math.pi * 0.5
            mid_m = (ys_d < y_bot - 18.0) & (ys_d >= y_bot - 65.0)
            if int(np.count_nonzero(mid_m)) >= 8:
                xm = float(np.median(xs_d[mid_m]))
                ym = float(np.median(ys_d[mid_m]))
                ang = math.atan2(ym - y0, xm - x0)
                if -math.pi * 0.85 < ang < -math.pi * 0.15:
                    heading = ang
        else:
            best_val = 0.0
            x0, y0 = float(obs.seed_x), float(self.bev_h - 10)
            for ry in range(self.bev_h - 6, int(self.bev_h * 0.62), -4):
                row_s = score_map[ry]
                mv = float(row_s.max())
                if mv > best_val:
                    best_val = mv
                    x0 = float(np.argmax(row_s))
                    y0 = float(ry)
                    if mv >= 8.0:
                        break
            heading = -math.pi * 0.5

        # Pure-Python scalar walk (zero per-step NumPy ufunc dispatch overhead -> ~0.25ms total!)
        pts: list[tuple[float, float]] = [(x0, y0)]
        cur_x, cur_y = x0, y0
        step_px = 7.5
        step2_px = 15.0
        max_steps = 28
        min_clear = 2.0 if has_walls else 0.0
        bw_m1 = self.bev_w - 1
        bh_m1 = self.bev_h - 1
        fan_angles = self._fan_angles_py
        fan_pen = self._fan_pen_py
        cos_fn = math.cos
        sin_fn = math.sin

        for _ in range(max_steps):
            # Stop cleanly upon reaching top/side FOV border so the path NEVER hooks 90-deg sideways along y=0!
            ch_cos = cos_fn(heading)
            ch_sin = sin_fn(heading)
            if cur_y <= 9.0 and ch_sin < -0.25:
                break
            if (cur_x <= 7.0 and ch_cos < -0.35) or (cur_x >= bw_m1 - 7.0 and ch_cos > 0.35):
                break
            if cur_y <= 15.0 and (cur_y + step_px * ch_sin) < 2.0:
                break

            best_s = 0.4
            best_nx = 0.0
            best_ny = 0.0
            best_ang = heading
            found = False
            for da, pen in zip(fan_angles, fan_pen):
                ang = heading + da
                # Prevent orbiting back around a single dash (stay within +-105 deg of forward -pi/2)
                if ang > 0.25 or ang < -math.pi - 0.25:
                    continue
                ca = cos_fn(ang)
                sa = sin_fn(ang)
                ix1 = int(cur_x + step_px * ca + 0.5)
                iy1 = int(cur_y + step_px * sa + 0.5)
                if ix1 < 1 or ix1 >= bw_m1 or iy1 < 1 or iy1 >= bh_m1:
                    continue
                if cor[iy1, ix1] == 0 or dist_m[iy1, ix1] < min_clear:
                    continue
                s_val = float(score_map[iy1, ix1])
                ix2 = int(cur_x + step2_px * ca + 0.5)
                iy2 = int(cur_y + step2_px * sa + 0.5)
                if 1 <= ix2 < bw_m1 and 1 <= iy2 < bh_m1 and cor[iy2, ix2] > 0:
                    s_val += 0.75 * float(score_map[iy2, ix2])
                s_val *= pen
                if s_val > best_s:
                    best_s = s_val
                    best_nx = cur_x + step_px * ca
                    best_ny = cur_y + step_px * sa
                    best_ang = ang
                    found = True
            if not found:
                break
            pts.append((best_nx, best_ny))
            # Gently blend heading so single-step dash edges never jerk heading sideways
            heading = 0.70 * best_ang + 0.30 * heading
            cur_x, cur_y = best_nx, best_ny

        if len(pts) < 4:
            return None

        arr = np.asarray(pts, dtype=np.float32)
        for _ in range(2):
            sm = arr.copy()
            sm[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
            sx = np.clip(np.rint(sm[:, 0]).astype(np.int32), 0, bw_m1)
            sy = np.clip(np.rint(sm[:, 1]).astype(np.int32), 0, bh_m1)
            keep = cor[sy, sx] > 0
            arr[1:-1] = np.where(keep[1:-1, None], sm[1:-1], arr[1:-1])

        return self._resample_arc_length(arr, n_samples=20)

    def _compute_geometry(self, path_m: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, float, float]:
        diffs = np.diff(path_m, axis=0)
        segs = np.hypot(diffs[:, 0], diffs[:, 1])
        s = np.concatenate([[0.0], np.cumsum(segs)])
        total_s = float(s[-1])

        def _interp_pt(s_target: float) -> tuple[float, float]:
            st = float(np.clip(s_target, 0.0, total_s))
            return float(np.interp(st, s, path_m[:, 0])), float(np.interp(st, s, path_m[:, 1]))

        def _tangent_rad(s_target: float) -> float:
            ds = min(0.025, max(0.008, total_s * 0.15))
            p0 = _interp_pt(s_target - ds * 0.5)
            p1 = _interp_pt(s_target + ds * 0.5)
            return float(math.atan2(p1[0] - p0[0], max(1e-4, p1[1] - p0[1])))

        p_near = _interp_pt(min(0.03, total_s * 0.15))
        p_mid = _interp_pt(min(0.11, total_s * 0.50))
        p_far = _interp_pt(min(0.22, total_s * 0.85))

        front_lat_m = p_near[0]
        front_head = _tangent_rad(min(0.04, total_s * 0.20))
        mid_head = _tangent_rad(min(0.11, total_s * 0.50))
        far_head = _tangent_rad(min(0.22, total_s * 0.85))

        half_w = max(0.035, 0.5 * self.track_width_m)
        near_lat_norm = float(np.clip(front_lat_m / half_w, -1.0, 1.0))
        mid_lat_norm = float(np.clip((0.55 * p_mid[0] + 0.45 * p_far[0]) / (half_w * 1.45), -1.0, 1.0))

        def _menger_signed(pa: tuple[float, float], pb: tuple[float, float], pc: tuple[float, float]) -> float:
            d12 = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            d23 = math.hypot(pc[0] - pb[0], pc[1] - pb[1])
            d13 = math.hypot(pc[0] - pa[0], pc[1] - pa[1])
            denom = d12 * d23 * d13
            if denom < 1e-6:
                return 0.0
            cross = (pb[1] - pa[1]) * (pc[0] - pb[0]) - (pb[0] - pa[0]) * (pc[1] - pb[1])
            return float(np.clip(2.0 * cross / denom, -14.0, 14.0))

        k_near_mid = _menger_signed(p_near, p_mid, p_far)
        p_q1 = _interp_pt(total_s * 0.35)
        p_q2 = _interp_pt(total_s * 0.68)
        p_q3 = _interp_pt(total_s * 0.98)
        k_far_seg = _menger_signed(p_q1, p_q2, p_q3)

        k_head_change = float(np.clip((far_head - front_head) / max(0.06, total_s * 0.70), -14.0, 14.0))
        raw_kappa = 0.55 * k_near_mid + 0.45 * k_head_change
        self._ema_kappa_inv_m = 0.45 * raw_kappa + 0.55 * self._ema_kappa_inv_m
        phys_kappa = float(np.clip(self._ema_kappa_inv_m, -12.0, 12.0))

        far_kappa = float(np.clip(max(abs(phys_kappa), abs(k_far_seg), abs(far_head) * 4.5), 0.0, 12.0))
        curv_norm = float(min(2.5, abs(phys_kappa) / 5.0))
        signed_curv_norm = float(math.copysign(curv_norm, phys_kappa)) if curv_norm > 0.02 else 0.0

        return (
            front_lat_m,
            front_head,
            mid_lat_norm,
            near_lat_norm,
            mid_head,
            curv_norm,
            signed_curv_norm,
            phys_kappa,
            far_kappa,
            far_head,
        )

    def extract(
        self,
        obs: CorridorObservation,
        last_steer_norm: float = 0.0,
        last_speed_mps: float = 0.0,
        dt: float = 1.0 / 25.0,
    ) -> PathExtraction:
        """Extract temporally smoothed 2D metric path from CorridorObservation."""
        pred_m = self._predict_prev_path_ego(last_steer_norm, last_speed_mps, dt)
        pred_bev = self._metric_to_bev(pred_m) if pred_m is not None else None

        if obs.on_track_score < self.on_track_min_score:
            self._missed_frames += 1
            if pred_m is not None and self._missed_frames <= 2 and obs.on_track_score >= 0.15:
                return self._pack_result(pred_m, True, 0.25, False)
            self._prev_path_m = None
            return self._empty_result()

        ego_dash_mask = self._select_ego_dash_mask(obs, pred_bev)
        dash_px = cv2.countNonZero(ego_dash_mask)
        has_dashes = dash_px >= self.min_lane_pixels
        used_curb_fallback = False

        raw_bev = self._walk_corridor_ridge(obs, ego_dash_mask, has_dashes=has_dashes)
        if not has_dashes and raw_bev is not None:
            used_curb_fallback = True
        elif has_dashes and raw_bev is None and obs.curbs_detected_count >= 1:
            raw_bev = self._walk_corridor_ridge(obs, ego_dash_mask, has_dashes=False)
            used_curb_fallback = raw_bev is not None

        if raw_bev is not None:
            raw_m = self._bev_to_metric(raw_bev)
            seg_d = np.diff(raw_m, axis=0)
            arc_len_m = float(np.sum(np.hypot(seg_d[:, 0], seg_d[:, 1])))
            if arc_len_m < 0.055:
                raw_bev = None

        if raw_bev is not None:
            if used_curb_fallback:
                conf = float(np.clip(0.36 + 0.18 * obs.curbs_detected_count, 0.35, 0.78))
            else:
                conf = float(np.clip(0.45 + (dash_px / 320.0) * 0.55, 0.45, 1.0))
            conf *= float(np.clip(obs.on_track_score / 0.55, 0.45, 1.0))

            if pred_m is not None and len(pred_m) == len(raw_m):
                d_near = abs(float(raw_m[2, 0] - pred_m[2, 0]))
                d_mid = abs(float(raw_m[len(raw_m) // 2, 0] - pred_m[len(pred_m) // 2, 0]))
                if max(d_near, d_mid) > self.max_lateral_jump_m and self._outlier_streak < 2:
                    self._outlier_streak += 1
                    fused_m = pred_m
                    conf *= 0.60
                else:
                    self._outlier_streak = 0
                    gain = float(np.clip(self.ema_alpha * (0.65 + 0.55 * conf), 0.25, 0.72))
                    fused_m = gain * raw_m + (1.0 - gain) * pred_m
            else:
                self._outlier_streak = 0
                fused_m = raw_m

            self._missed_frames = 0
            self._prev_path_m = fused_m
            return self._pack_result(fused_m, True, conf, used_curb_fallback)

        self._missed_frames += 1
        if pred_m is not None and self._missed_frames <= 3:
            self._prev_path_m = pred_m
            return self._pack_result(pred_m, True, max(0.24, 0.44 - 0.09 * self._missed_frames), False)

        self._prev_path_m = None
        return self._empty_result()

    def _pack_result(
        self,
        path_m: np.ndarray,
        detected: bool,
        confidence: float,
        used_curb_fallback: bool,
    ) -> PathExtraction:
        (
            front_lat_m,
            front_head,
            mid_lat_norm,
            near_lat_norm,
            mid_head,
            curv_norm,
            signed_curv_norm,
            phys_kappa,
            far_kappa,
            far_head,
        ) = self._compute_geometry(path_m)
        path_bev = self._metric_to_bev(path_m)
        return PathExtraction(
            detected=detected,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            used_curb_fallback=used_curb_fallback,
            path_bev_px=path_bev,
            path_metric_m=path_m,
            front_lateral_error_m=front_lat_m,
            front_heading_error_rad=front_head,
            mid_lateral_error_norm=mid_lat_norm,
            near_lateral_error_norm=near_lat_norm,
            heading_error_rad=mid_head,
            curvature_norm=curv_norm,
            signed_curvature_norm=signed_curv_norm,
            physical_curvature_inv_m=phys_kappa,
            far_curvature_inv_m=far_kappa,
            far_heading_error_rad=far_head,
        )

    @staticmethod
    def _empty_result() -> PathExtraction:
        empty = np.zeros((0, 2), dtype=np.float32)
        return PathExtraction(
            detected=False,
            confidence=0.0,
            used_curb_fallback=False,
            path_bev_px=empty,
            path_metric_m=empty,
            front_lateral_error_m=0.0,
            front_heading_error_rad=0.0,
            mid_lateral_error_norm=0.0,
            near_lateral_error_norm=0.0,
            heading_error_rad=0.0,
            curvature_norm=0.0,
            signed_curvature_norm=0.0,
            physical_curvature_inv_m=0.0,
            far_curvature_inv_m=0.0,
            far_heading_error_rad=0.0,
        )
