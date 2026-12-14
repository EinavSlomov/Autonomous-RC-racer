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
    """ROI trapezoid stays narrow on straights and widens automatically on sharp curves."""
    tracker = LaneTracker()
    w, h = 848, 478
    roi_top = int(round(h * 0.48))

    # Straight line -> narrow ROI
    frame_s = _make_blank_track_frame(w, h)
    cv2.line(frame_s, (w // 2, roi_top + 10), (w // 2, h - 10), (245, 245, 245), 14)
    tracker.process_frame(frame_s)
    assert tracker._active_top_ratio == pytest.approx(tracker.trapezoid_top_width_ratio, abs=0.02)

    # Sharp heading/curve -> next frame widens ROI for hairpin visibility
    tracker._last_curvature = 0.50
    tracker.process_frame(frame_s)
    assert tracker._active_top_ratio >= 0.56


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
