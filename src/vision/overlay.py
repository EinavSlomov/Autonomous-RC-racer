"""Visual HUD & BEV Corridor Distance-Map PiP renderer (strictly decoupled from control hot path)."""

from __future__ import annotations

from typing import TYPE_CHECKING
import cv2
import numpy as np

if TYPE_CHECKING:
    from src.vision.lane_tracker import LaneResult


def build_bev_debug_img(
    ego_corridor: np.ndarray,
    dist_map_px: np.ndarray,
    curb_wall_mask: np.ndarray,
    dash_mask: np.ndarray,
    left_pts: list[tuple[float, float]],
    right_pts: list[tuple[float, float]],
    path_bev_px: np.ndarray,
    path_color: tuple[int, int, int] = (0, 230, 255),
) -> np.ndarray:
    """Render a compact 160x132 BEV Distance-Corridor PiP for live diagnostics."""
    h, w = ego_corridor.shape[:2]
    vis = np.full((h, w, 3), (24, 26, 32), dtype=np.uint8)

    # Shade drivable ego corridor by distance-transform clearance (brighter sage = safer center)
    if float(dist_map_px.max()) > 1e-3:
        norm_d = np.clip(dist_map_px / max(10.0, float(dist_map_px.max())), 0.0, 1.0)
        cor = ego_corridor > 0
        vis[cor, 0] = (34 + norm_d[cor] * 30).astype(np.uint8)
        vis[cor, 1] = (54 + norm_d[cor] * 68).astype(np.uint8)
        vis[cor, 2] = (38 + norm_d[cor] * 26).astype(np.uint8)

    vis[dash_mask > 0] = (230, 230, 235)
    vis[curb_wall_mask > 0] = (50, 82, 230)

    for pts_list in (left_pts, right_pts):
        if len(pts_list) >= 2:
            arr = np.asarray(pts_list, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [arr], False, (35, 145, 255), 2, cv2.LINE_AA)

    if len(path_bev_px) >= 2:
        pts = np.round(path_bev_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], False, path_color, 3, cv2.LINE_AA)

    cv2.circle(vis, (w // 2, h - 7), 5, (255, 220, 80), -1, cv2.LINE_AA)
    return cv2.resize(vis, (160, 132), interpolation=cv2.INTER_AREA)


def draw_lane_overlay(
    frame: np.ndarray,
    result: LaneResult,
    wheel_pct: float = 50.0,
    speed_pct: float = 0.0,
    recovering: bool = False,
    cbf_active: bool = False,
    pilot_label: str = "",
    show_bev_pip: bool = False,
    lane_lock_pct: float = 0.0,
    roi_bottom_ratio: float = 0.50,
    path_color: tuple[int, int, int] = (0, 230, 255),
    text_color: tuple[int, int, int] = (60, 220, 60),
) -> np.ndarray:
    """Render ROI guide, detected curbs, 2D yellow centerline, optional BEV PiP, and HUD."""
    out = frame.copy()
    height, width = out.shape[:2]
    roi_top_y = result.roi_top_y if result.roi_top_y > 0 else int(round(height * (1.0 - roi_bottom_ratio)))

    # Subtle horizon / ROI top line
    cv2.line(out, (0, roi_top_y), (width - 1, roi_top_y), (200, 185, 50), 1, cv2.LINE_AA)

    # Detected left/right curb borders
    for border_pts in (result.left_border_points, result.right_border_points):
        if len(border_pts) >= 2:
            b_arr = np.asarray(border_pts, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [b_arr], False, (40, 110, 255), 2, cv2.LINE_AA)

    # 2D corridor-constrained yellow centerline
    if len(result.centerline_points) >= 2:
        pts = np.asarray(result.centerline_points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], False, path_color, 4, cv2.LINE_AA)
        mid_idx = len(result.centerline_points) // 2
        cv2.circle(out, result.centerline_points[mid_idx], 6, path_color, -1, cv2.LINE_AA)

    # Optional BEV Corridor Picture-in-Picture
    if show_bev_pip and result.bev_debug_img is not None:
        pip = result.bev_debug_img
        ph, pw = pip.shape[:2]
        if width > pw + 24 and height > ph + 24:
            x0 = width - pw - 14
            y0 = 14
            out[y0 : y0 + ph, x0 : x0 + pw] = pip
            cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + pw, y0 + ph), (220, 220, 220), 1)
            cv2.putText(out, "BEV DIST-CORRIDOR", (x0 + 5, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 235, 235), 1, cv2.LINE_AA)

    wheel_dir = "RIGHT" if wheel_pct >= 52.0 else ("LEFT" if wheel_pct <= 48.0 else "STRAIGHT")
    is_recovery = recovering or not result.detected
    if is_recovery:
        status_text = "STATUS: RECOVERY"
        status_color = (0, 175, 255)
    elif cbf_active:
        status_text = "STATUS: ROLLOUT SHIELD"
        status_color = (40, 155, 255)
    else:
        status_text = "STATUS: TRACKING OK"
        status_color = text_color

    hud_lines = [
        (f"Wheel: {wheel_pct:5.1f}% ({wheel_dir})", text_color),
        (f"Speed: {speed_pct:5.1f}%", text_color),
        (status_text, status_color),
        (f"Lane Lock: {lane_lock_pct:5.1f}% | Vision: {result.process_time_ms:4.1f} ms | Track: {result.on_track_score:.2f}", (235, 235, 235)),
    ]
    if pilot_label:
        hud_lines.append((f"PILOT: {pilot_label}", path_color))

    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, (text, color) in enumerate(hud_lines):
        org = (16, 28 + idx * 26)
        cv2.putText(out, text, (org[0] + 1, org[1] + 1), font, 0.60, (15, 15, 15), 4, cv2.LINE_AA)
        cv2.putText(out, text, org, font, 0.60, color, 2, cv2.LINE_AA)

    return out
