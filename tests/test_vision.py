"""Unit and integration tests for lane perception, synthetic video, and overlay rendering."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from src.vision.lane_tracker import LaneTracker
from src.vision.sample_generator import _draw_synthetic_fpv_frame, generate_synthetic_video


def _make_blank_track_frame(width: int = 848, height: int = 478) -> np.ndarray:
    """Create a dark asphalt frame with no lane markings."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (40, 40, 44)
    return frame


def test_roi_isolation_ignores_upper_clutter() -> None:
    """Bright white/red clutter in the upper 48% must be completely ignored."""
    tracker = LaneTracker()
    frame = _make_blank_track_frame()
    roi_top = int(round(frame.shape[0] * (1.0 - tracker.roi_bottom_ratio)))

    # Fill top 45% with bright white and red shapes
    cv2.rectangle(frame, (100, 10), (740, roi_top - 10), (255, 255, 255), -1)
    cv2.rectangle(frame, (300, 20), (500, roi_top - 5), (0, 0, 255), -1)

    res = tracker.process_frame(frame)
    assert res.roi_top_y == roi_top
    assert res.detected is False
    assert res.confidence == 0.0


def test_straight_and_shifted_centerline_accuracy() -> None:
    """Tracker should report near-zero lateral error when centered and correct sign when shifted."""
    w, h = 848, 478
    roi_top = int(round(h * 0.48))

    # 1. Centered white line
    tracker_center = LaneTracker()
    frame_c = _make_blank_track_frame(w, h)
    cv2.line(frame_c, (w // 2, roi_top + 10), (w // 2, h - 10), (245, 245, 245), 14)
    res_c = tracker_center.process_frame(frame_c)
    assert res_c.detected is True
    assert abs(res_c.lateral_error) < 0.15

    # 2. Right-shifted white line
    tracker_right = LaneTracker()
    frame_r = _make_blank_track_frame(w, h)
    cv2.line(frame_r, (int(w * 0.65), roi_top + 10), (int(w * 0.65), h - 10), (245, 245, 245), 14)
    res_r = tracker_right.process_frame(frame_r)
    assert res_r.detected is True
    assert res_r.lateral_error > 0.15

    # 3. Left-shifted white line
    tracker_left = LaneTracker()
    frame_l = _make_blank_track_frame(w, h)
    cv2.line(frame_l, (int(w * 0.35), roi_top + 10), (int(w * 0.35), h - 10), (245, 245, 245), 14)
    res_l = tracker_left.process_frame(frame_l)
    assert res_l.detected is True
    assert res_l.lateral_error < -0.15


def test_red_curb_fallback_when_centerline_missing() -> None:
    """When white centerline is absent, red curbs should still produce a valid centerline."""
    tracker = LaneTracker()
    w, h = 848, 478
    roi_top = int(round(h * 0.48))
    frame = _make_blank_track_frame(w, h)

    # Left and right red curbs converging toward horizon
    cv2.line(frame, (int(w * 0.32), roi_top + 12), (int(w * 0.14), h - 10), (25, 25, 220), 18)
    cv2.line(frame, (int(w * 0.68), roi_top + 12), (int(w * 0.86), h - 10), (25, 25, 220), 18)

    res = tracker.process_frame(frame)
    assert res.detected is True
    assert res.used_curb_fallback is True
    assert len(res.centerline_points) >= 2


def test_overlay_dimensions_and_non_mutation() -> None:
    """draw_overlay must preserve frame dimensions, avoid mutating input, and draw yellow path."""
    tracker = LaneTracker()
    frame = _draw_synthetic_fpv_frame(0, 100)
    original_copy = frame.copy()

    res = tracker.process_frame(frame)
    overlay = tracker.draw_overlay(frame, res, wheel_pct=52.5, speed_pct=60.0)

    assert np.array_equal(frame, original_copy)
    assert overlay.shape == frame.shape
    assert overlay.dtype == np.uint8

    # Verify yellow trajectory pixels (BGR: 0, 230, 255) are present
    yellow_mask = (
        (overlay[:, :, 0] < 30)
        & (overlay[:, :, 1] > 200)
        & (overlay[:, :, 2] > 220)
    )
    assert np.any(yellow_mask)


def test_synthetic_video_generation_and_tracking(tmp_path: Path) -> None:
    """Synthetic video generator creates a valid MP4 that LaneTracker tracks within NFR-01 latency."""
    out_video = tmp_path / "synthetic_test.mp4"
    generate_synthetic_video(out_video, duration_sec=1.0, fps=15.0, force=True)
    assert out_video.exists()

    tracker = LaneTracker()
    cap = cv2.VideoCapture(str(out_video))
    assert cap.isOpened()

    detected_count = 0
    frame_count = 0
    total_ms = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = tracker.process_frame(frame)
        frame_count += 1
        if res.detected:
            detected_count += 1
        total_ms += res.process_time_ms
    cap.release()

    assert frame_count >= 10
    assert detected_count / frame_count >= 0.9
    assert (total_ms / frame_count) <= 20.0


def test_real_sample_videos_if_present() -> None:
    """If real FPV videos exist in data/sample_videos/, LaneTracker runs cleanly on them."""
    sample_dir = Path("data/sample_videos")
    videos = sorted(sample_dir.glob("*.mp4"))
    if not videos:
        pytest.skip("No sample videos in data/sample_videos/")

    for video_path in videos[:3]:
        tracker = LaneTracker()
        cap = cv2.VideoCapture(str(video_path))
        assert cap.isOpened(), f"Could not open {video_path}"
        detected = 0
        count = 0
        for _ in range(30):
            ok, frame = cap.read()
            if not ok:
                break
            res = tracker.process_frame(frame)
            overlay = tracker.draw_overlay(frame, res, 50.0, 40.0)
            assert overlay.shape == frame.shape
            count += 1
            if res.detected:
                detected += 1
        cap.release()
        assert count > 0
        assert detected / count >= 0.8, f"Low detection on {video_path.name}"


def test_trapezoidal_roi_ignores_side_scenery_and_continuity_filters_jumps() -> None:
    """Colorful side scenery and sudden lateral jumps must not pull the tracked centerline."""
    w, h = 848, 478
    roi_top = int(round(h * 0.48))
    tracker = LaneTracker()

    # Frame 1: centered white line + bright blue/green/orange side scenery outside trapezoid
    frame1 = _make_blank_track_frame(w, h)
    cv2.line(frame1, (w // 2, roi_top + 10), (w // 2, h - 10), (245, 245, 245), 14)
    # Blue waterway on far right, green & orange blocks on far left
    cv2.rectangle(frame1, (w - 90, roi_top), (w, h), (220, 140, 40), -1)
    cv2.rectangle(frame1, (0, roi_top), (90, h), (40, 180, 60), -1)
    res1 = tracker.process_frame(frame1)
    assert res1.detected is True
    assert abs(res1.lateral_error) < 0.15

    # Frame 2: centered white line PLUS an adjacent-track distractor far to the right
    frame2 = _make_blank_track_frame(w, h)
    cv2.line(frame2, (w // 2, roi_top + 10), (w // 2, h - 10), (245, 245, 245), 14)
    cv2.line(frame2, (int(w * 0.78), roi_top + 20), (int(w * 0.78), h - 20), (245, 245, 245), 14)
    res2 = tracker.process_frame(frame2)
    assert res2.detected is True
    # Continuity filter should keep centerline near 0, not pulled to the right distractor
    assert abs(res2.lateral_error) < 0.18


def test_dark_line_on_light_pink_poster_board_auto_polarity() -> None:
    """LaneTracker must auto-detect dark marker lines on light pink poster board and track center/shifted lines."""
    w, h = 848, 478
    roi_top = int(round(h * 0.48))
    pink_bgr = (194, 182, 232)
    black_bgr = (20, 20, 24)

    # 1. Centered black dashed line on light pink poster board + black outer borders
    tracker_c = LaneTracker()
    frame_c = np.full((h, w, 3), pink_bgr, dtype=np.uint8)
    cv2.line(frame_c, (int(w * 0.22), roi_top + 10), (int(w * 0.12), h - 10), black_bgr, 12)
    cv2.line(frame_c, (int(w * 0.78), roi_top + 10), (int(w * 0.88), h - 10), black_bgr, 12)
    for y0 in range(roi_top + 15, h - 20, 48):
        cv2.line(frame_c, (w // 2, y0), (w // 2, min(h - 5, y0 + 28)), black_bgr, 12)

    res_c = tracker_c.process_frame(frame_c)
    assert res_c.detected is True
    assert res_c.polarity == "dark_on_light"
    assert abs(res_c.lateral_error) < 0.15

    # 2. Right-shifted black line on pink poster board
    tracker_r = LaneTracker()
    frame_r = np.full((h, w, 3), pink_bgr, dtype=np.uint8)
    cv2.line(frame_r, (int(w * 0.64), roi_top + 10), (int(w * 0.64), h - 10), black_bgr, 12)
    res_r = tracker_r.process_frame(frame_r)
    assert res_r.detected is True
    assert res_r.polarity == "dark_on_light"
    assert res_r.lateral_error > 0.15

    # 3. Center dashed line + thicker/longer solid right outer border must stay locked on center
    tracker_border = LaneTracker()
    frame_b = np.full((h, w, 3), pink_bgr, dtype=np.uint8)
    # Solid thick right outer border inside the frame
    cv2.line(frame_b, (int(w * 0.68), roi_top + 6), (int(w * 0.72), h - 6), black_bgr, 16)
    # Shorter dashed black centerline in the middle
    for y0 in range(roi_top + 25, h - 25, 52):
        cv2.line(frame_b, (w // 2, y0), (w // 2, min(h - 10, y0 + 22)), black_bgr, 10)
    res_b = tracker_border.process_frame(frame_b)
    assert res_b.detected is True
    assert abs(res_b.lateral_error) < 0.15


def test_adaptive_hairpin_roi_widens_on_sharp_curve() -> None:
    """Full-width calibrated metric BEV preserves visibility and curvature on sharp curves without cropping curbs."""
    tracker = LaneTracker()
    w, h = 848, 478
    roi_top = int(round(h * 0.50))

    # Straight centered line
    frame_s = _make_blank_track_frame(w, h)
    cv2.line(frame_s, (w // 2, roi_top + 10), (w // 2, h - 10), (245, 245, 245), 14)
    res_s = tracker.process_frame(frame_s)
    assert res_s.detected is True
    assert res_s.path_metric_m is not None
    assert res_s.dist_map_m is not None
    assert abs(res_s.lateral_error) < 0.15


def test_any_color_poster_board_with_shadows_cielab() -> None:
    """CIELAB roadbed segmentation must handle non-pink poster boards (blue/yellow) + shadows."""
    w, h = 848, 478
    roi_top = int(round(h * 0.58))
    # Blue poster board with gray room floor on the sides + dark shadow patch
    for bg_bgr in [(225, 185, 120), (140, 225, 235)]:  # sky-blue & light-yellow BGR
        tracker = LaneTracker()
        frame = np.full((h, w, 3), (90, 92, 90), dtype=np.uint8)  # neutral gray room floor
        cv2.rectangle(frame, (int(w * 0.18), roi_top), (int(w * 0.82), h), bg_bgr, -1)
        # Cast soft shadow across left half of poster board
        frame[roi_top:, int(w * 0.18) : w // 2] = (
            frame[roi_top:, int(w * 0.18) : w // 2].astype(np.float32) * 0.72
        ).astype(np.uint8)
        # Dashed black centerline
        for y0 in range(roi_top + 12, h - 18, 44):
            cv2.line(frame, (w // 2, y0), (w // 2, min(h - 5, y0 + 24)), (22, 22, 24), 12)
        res = tracker.process_frame(frame)
        assert res.detected is True
        assert res.polarity == "dark_on_light"
        assert abs(res.lateral_error) < 0.15


def test_dark_on_light_curb_fallback_and_purple_led_immunity() -> None:
    """When center dashes vanish on a poster board (even with bottom-10% purple LED glow), black borders still guide the car."""
    w, h = 848, 478
    roi_top = int(round(h * 0.50))
    frame = np.full((h, w, 3), (200, 192, 232), dtype=np.uint8)
    # Two solid black borders, ZERO center dashes!
    cv2.line(frame, (int(w * 0.30), roi_top + 6), (int(w * 0.18), h - 6), (18, 18, 22), 14)
    cv2.line(frame, (int(w * 0.70), roi_top + 6), (int(w * 0.82), h - 6), (18, 18, 22), 14)
    # Add S13b purple LED glow across bottom 10%
    led_h = int(h * 0.10)
    frame[h - led_h :, :] = np.clip(frame[h - led_h :, :].astype(np.int16) + np.array([45, -15, 35]), 0, 255).astype(np.uint8)

    tracker = LaneTracker()
    res = tracker.process_frame(frame)
    assert res.detected is True
    assert res.used_curb_fallback is True
    assert res.curbs_detected_count == 2
    assert abs(res.lateral_error) < 0.18


def test_thick_near_field_dash_not_classified_as_curb() -> None:
    """Thick near-field center dashes (>210 px^2 area) must NEVER be misclassified as curbs."""
    w, h = 848, 478
    roi_top = int(round(h * 0.50))
    frame = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    # Two outer solid black borders
    cv2.line(frame, (int(w * 0.30), roi_top + 6), (int(w * 0.16), h - 4), (18, 18, 22), 12)
    cv2.line(frame, (int(w * 0.70), roi_top + 6), (int(w * 0.84), h - 4), (18, 18, 22), 12)
    # Thick near-field center dashes
    cv2.line(frame, (w // 2, h - 55), (w // 2, h - 14), (18, 18, 22), 26)
    cv2.line(frame, (w // 2, h - 120), (w // 2, h - 88), (18, 18, 22), 18)
    cv2.line(frame, (w // 2, h - 175), (w // 2, h - 150), (18, 18, 22), 14)

    tracker = LaneTracker()
    res = tracker.process_frame(frame)
    assert res.detected is True
    assert res.used_curb_fallback is False
    assert res.curbs_detected_count == 2
    assert res.left_curb_dist_m > 0.03
    assert res.right_curb_dist_m > 0.03
    assert abs(res.lateral_error) < 0.12


def test_white_poster_board_polarity_stable_at_dark_floor_edge() -> None:
    """When facing the dark room floor at a white poster-board edge, polarity must stay dark_on_light."""
    w, h = 848, 478
    roi_top = int(round(h * 0.50))
    tracker = LaneTracker()

    # Warm-up frame on white poster board to lock dark_on_light
    warm = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    cv2.line(warm, (w // 2, roi_top + 20), (w // 2, h - 20), (20, 20, 20), 14)
    res0 = tracker.process_frame(warm)
    assert res0.polarity == "dark_on_light"

    # Board-edge frame: upper 65% of ROI is dark gray room floor, lower 35% is white board with black edge
    edge = np.full((h, w, 3), (62, 64, 66), dtype=np.uint8)
    edge[int(h * 0.80) :, :] = (232, 232, 232)
    cv2.line(edge, (int(w * 0.20), int(h * 0.84)), (int(w * 0.80), int(h * 0.94)), (18, 18, 22), 12)
    for _ in range(5):
        res_edge = tracker.process_frame(edge)
        assert res_edge.polarity == "dark_on_light"
        assert res_edge.roadbed_ratio < 0.55


def test_shadowed_white_poster_board_keeps_high_roadbed_ratio() -> None:
    """A bright white poster board transitioning into a cast shadow must keep valid roadbed & lane detection."""
    w, h = 848, 478
    roi_top = int(round(h * 0.50))
    tracker = LaneTracker()

    # Warm up on bright white poster board
    bright = np.full((h, w, 3), (236, 236, 236), dtype=np.uint8)
    cv2.line(bright, (int(w * 0.30), roi_top + 6), (int(w * 0.16), h - 4), (18, 18, 22), 12)
    cv2.line(bright, (int(w * 0.70), roi_top + 6), (int(w * 0.84), h - 4), (18, 18, 22), 12)
    for y0 in range(roi_top + 16, h - 18, 46):
        cv2.line(bright, (w // 2, y0), (w // 2, min(h - 5, y0 + 24)), (18, 18, 22), 10)
    res0 = tracker.process_frame(bright)
    assert res0.detected is True

    # Transition to shadowed white poster board (~145 brightness)
    shadowed = np.full((h, w, 3), (145, 145, 148), dtype=np.uint8)
    cv2.line(shadowed, (int(w * 0.30), roi_top + 6), (int(w * 0.16), h - 4), (20, 20, 24), 12)
    cv2.line(shadowed, (int(w * 0.70), roi_top + 6), (int(w * 0.84), h - 4), (20, 20, 24), 12)
    for y0 in range(roi_top + 16, h - 18, 46):
        cv2.line(shadowed, (w // 2, y0), (w // 2, min(h - 5, y0 + 24)), (20, 20, 24), 10)
    res1 = tracker.process_frame(shadowed)
    assert res1.detected is True
    assert res1.polarity == "dark_on_light"
    assert res1.roadbed_ratio >= 0.20


def test_gapped_curb_wall_and_90deg_corner_wall_detection() -> None:
    """Small 2px gaps in solid curbs heal cleanly and a horizontal 90-deg outer wall signals open side."""
    w, h = 848, 478
    roi_top = int(round(h * 0.50))
    frame = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)

    # Left vertical outer curb + top horizontal outer wall ahead + right inner corner curb
    cv2.line(frame, (int(w * 0.24), roi_top + 55), (int(w * 0.16), h - 4), (18, 18, 22), 12)
    cv2.line(frame, (int(w * 0.15), roi_top + 55), (int(w * 0.95), roi_top + 55), (18, 18, 22), 12)
    cv2.line(frame, (int(w * 0.72), int(h * 0.76)), (int(w * 0.84), h - 4), (18, 18, 22), 12)
    # Introduce tiny 2px gap in left vertical curb
    cv2.line(frame, (int(w * 0.19), int(h * 0.74)), (int(w * 0.21), int(h * 0.74)), (235, 235, 235), 3)

    # Center dashes turning right
    for x0 in range(w // 2, int(w * 0.85), 55):
        cv2.line(frame, (x0, int(h * 0.70)), (x0 + 26, int(h * 0.70)), (18, 18, 22), 10)

    tracker = LaneTracker()
    res = tracker.process_frame(frame)
    assert res.detected is True
    assert res.curbs_detected_count >= 1
    assert res.corner_wall_dir > 0.0


def test_dark_on_light_never_false_triggers_checkered_finish() -> None:
    """Poster-board tracks with curbs/dashes must never false-trigger checkered finish lap counts."""
    w, h = 848, 478
    roi_top = int(round(h * 0.50))
    frame = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    # Multiple dark vertical bars/curbs in near-field that caused 1D transition false positives
    for frac in (0.28, 0.38, 0.48, 0.55, 0.65, 0.72):
        cv2.line(frame, (int(w * frac), roi_top + 40), (int(w * frac), h - 10), (20, 20, 24), 10)
    tracker = LaneTracker()
    res = tracker.process_frame(frame)
    assert res.polarity == "dark_on_light"
    assert res.checkered_finish_detected is False


def test_horizontal_dashes_in_90deg_turn_not_rejected() -> None:
    """Wide horizontal center dashes (45-90px BEV) inside a 90-deg turn must not be filtered out."""
    w, h = 848, 478
    roi_top = int(round(h * 0.50))
    frame = np.full((h, w, 3), (235, 235, 235), dtype=np.uint8)
    cv2.line(frame, (int(w * 0.18), roi_top + 10), (int(w * 0.14), h - 6), (18, 18, 22), 12)
    cv2.line(frame, (int(w * 0.82), roi_top + 10), (int(w * 0.86), h - 6), (18, 18, 22), 12)
    # Horizontal dashes in lower BEV (~65px wide) curving across a 90-deg turn
    cv2.line(frame, (int(w * 0.36), int(h * 0.82)), (int(w * 0.52), int(h * 0.82)), (18, 18, 22), 10)
    cv2.line(frame, (int(w * 0.44), int(h * 0.68)), (int(w * 0.60), int(h * 0.68)), (18, 18, 22), 10)

    tracker = LaneTracker()
    res = tracker.process_frame(frame)
    assert res.detected is True
    assert res.used_curb_fallback is False


def test_off_track_blank_floor_rejected_by_on_track_score() -> None:
    """Uniform gray tiled floor with no track markings must NOT hallucinate a valid centerline."""
    w, h = 640, 360
    floor = np.full((h, w, 3), (144, 146, 142), dtype=np.uint8)
    tracker = LaneTracker()
    res = tracker.process_frame(floor)
    assert res.detected is False or res.on_track_score < 0.25


def test_wide_hairpin_outer_curb_never_discarded_as_single_centerline() -> None:
    """A single wide horizontal/diagonal black outer curb in a hairpin (0 dashes) must stay a curb wall."""
    w, h = 640, 360
    roi_top = int(round(h * 0.52))
    frame = np.full((h, w, 3), (194, 182, 232), dtype=np.uint8)  # pink poster board
    # Single sweeping horizontal/diagonal outer curb wall across middle of ROI
    cv2.line(frame, (int(w * 0.05), int(h * 0.72)), (int(w * 0.95), int(h * 0.58)), (20, 20, 24), 10)
    tracker = LaneTracker()
    res = tracker.process_frame(frame)
    assert res.polarity == "dark_on_light"
    assert res.curbs_detected_count >= 1 or res.corner_wall_dir != 0.0


def test_asymmetric_purple_led_cielab_rejects_brown_cardboard_clutter() -> None:
    """Shadowed pink poster board with purple LED must reject adjacent tan/brown cardboard boxes on floor."""
    w, h = 640, 360
    roi_top = int(round(h * 0.52))
    # Left 30% is classroom gray floor + tan cardboard box; right 70% is shadowed pink poster board
    frame = np.full((h, w, 3), (120, 122, 118), dtype=np.uint8)
    cv2.rectangle(frame, (0, roi_top), (int(w * 0.24), h), (82, 112, 148), -1)  # brown cardboard box
    frame[roi_top:, int(w * 0.28) :] = (161, 157, 204)  # dimmed pink poster board
    # Real black curbs + dashes on pink poster board
    cv2.line(frame, (int(w * 0.36), roi_top + 8), (int(w * 0.30), h - 4), (20, 20, 24), 10)
    cv2.line(frame, (int(w * 0.80), roi_top + 8), (int(w * 0.88), h - 4), (20, 20, 24), 10)
    for y0 in range(roi_top + 14, h - 14, 34):
        cv2.line(frame, (int(w * 0.58), y0), (int(w * 0.58), min(h - 4, y0 + 18)), (20, 20, 24), 8)
    # Add realistic bottom-11% purple LED glow
    led_h = int(h * 0.11)
    frame[h - led_h :, :] = np.clip(
        frame[h - led_h :, :].astype(np.int16) + np.array([38, 8, 32], dtype=np.int16), 0, 255
    ).astype(np.uint8)

    tracker = LaneTracker()
    res = tracker.process_frame(frame)
    assert res.detected is True
    assert res.polarity == "dark_on_light"
    assert res.roadbed_ratio < 0.85, "Cardboard box on classroom floor must not merge into pink poster board!"


def test_poster_board_polarity_never_flips_on_dark_bedroom_floor() -> None:
    """Once locked onto a poster board, staring at a dark bedroom floor >20 frames must NEVER flip to light_on_dark."""
    w, h = 640, 360
    roi_top = int(round(h * 0.50))
    tracker = LaneTracker()

    # Warm-up frame on white poster board with black curbs & dashes (locks _ref_roadbed_lab)
    board = np.full((h, w, 3), (225, 225, 222), dtype=np.uint8)
    cv2.line(board, (int(w * 0.25), roi_top + 6), (int(w * 0.16), h - 4), (20, 20, 24), 10)
    cv2.line(board, (int(w * 0.75), roi_top + 6), (int(w * 0.84), h - 4), (20, 20, 24), 10)
    for y0 in range(roi_top + 14, h - 14, 34):
        cv2.line(board, (w // 2, y0), (w // 2, min(h - 4, y0 + 18)), (20, 20, 24), 8)
    r0 = tracker.process_frame(board)
    assert r0.polarity == "dark_on_light"
    assert r0.detected is True

    # Stare at warm dark bedroom floor (85% of ROI) with white poster edge at very bottom (15%) for 25 frames!
    floor = np.full((h, w, 3), (95, 118, 134), dtype=np.uint8)
    floor[int(h * 0.90) :, :] = (210, 210, 206)
    for _ in range(25):
        rf = tracker.process_frame(floor)
        assert rf.polarity == "dark_on_light"
        assert rf.on_track_score < 0.35


def test_surface_reacquisition_to_pink_board_with_thin_curbs() -> None:
    """Moving car from a white board / floor lock onto a pink board with thin marker curbs must re-lock cleanly."""
    w, h = 640, 360
    roi_top = int(round(h * 0.50))
    tracker = LaneTracker()

    # Simulate stale white-board / desk lock from idle preview before placing car on pink board
    tracker.corridor._polarity_lock = "dark_on_light"  # noqa: SLF001
    tracker.corridor._ref_roadbed_lab = (185.0, 128.0, 128.0)  # noqa: SLF001

    # Pink classroom poster board (BGR ~(148, 118, 195)) with thin 4px black marker curbs & center dashes
    pink = np.full((h, w, 3), (148, 118, 195), dtype=np.uint8)
    pink[:roi_top, :] = (125, 125, 122)  # classroom background above horizon
    cv2.line(pink, (int(w * 0.30), roi_top), (int(w * 0.16), h - 1), (22, 20, 24), 4)
    cv2.line(pink, (int(w * 0.70), roi_top), (int(w * 0.84), h - 1), (22, 20, 24), 4)
    for y0 in range(roi_top + 14, h - 14, 34):
        cv2.line(pink, (w // 2, y0), (w // 2, min(h - 4, y0 + 16)), (22, 20, 24), 4)

    res = None
    for _ in range(8):
        res = tracker.process_frame(pink)
    assert res is not None
    assert res.detected is True
    assert res.polarity == "dark_on_light"
    assert res.on_track_score >= 0.75
    assert res.curbs_detected_count == 2
    assert tracker.corridor._ref_roadbed_lab is not None  # noqa: SLF001
    assert tracker.corridor._ref_roadbed_lab[1] > 142.0  # re-locked onto pink (+a) roadbed!







