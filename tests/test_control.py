"""Unit tests for HybridController bounds, lost-line recovery, and OnlineTuner."""

from __future__ import annotations

import pytest

from src.control.hybrid_ctrl import HybridController, apply_steering_expo
from src.control.online_tuner import OnlineTuner
from src.vision.lane_tracker import LaneResult


def _lane(
    detected: bool = True,
    confidence: float = 0.9,
    lateral_error: float = 0.0,
    heading_error: float = 0.0,
    curvature: float = 0.0,
) -> LaneResult:
    return LaneResult(
        detected=detected,
        confidence=confidence,
        lateral_error=lateral_error,
        heading_error=heading_error,
        curvature=curvature,
    )


def test_neutral_steering_is_50_percent() -> None:
    """Zero lateral/heading error must yield dead-center 50% Wheel."""
    ctrl = HybridController()
    cmd = ctrl.compute(_lane(lateral_error=0.0, heading_error=0.0))
    assert cmd.wheel_pct == pytest.approx(50.0, abs=1e-3)
    assert 0.0 <= cmd.speed_pct <= ctrl.max_speed_cap_pct


def test_steering_direction_and_clamping() -> None:
    """Positive lateral error steers right (>50%), negative steers left (<50%), clamped to [0, 100]."""
    ctrl = HybridController()
    right_cmd = ctrl.compute(_lane(lateral_error=0.8, heading_error=0.3))
    assert 50.0 < right_cmd.wheel_pct <= 100.0

    ctrl.reset()
    left_cmd = ctrl.compute(_lane(lateral_error=-0.8, heading_error=-0.3))
    assert 0.0 <= left_cmd.wheel_pct < 50.0

    # Extreme gain must still clamp strictly to [0, 100]
    ctrl.update_params(steering_gain=2.5)
    for _ in range(15):
        extreme = ctrl.compute(_lane(lateral_error=10.0, heading_error=5.0))
    assert 0.0 <= extreme.wheel_pct <= 100.0
    assert 0.0 <= extreme.speed_pct <= 100.0


def test_curvature_based_speed_scheduling() -> None:
    """Sharp turns must produce lower target speed than straightaways."""
    ctrl_straight = HybridController()
    for _ in range(20):
        straight_cmd = ctrl_straight.compute(_lane(lateral_error=0.0, curvature=0.0))

    ctrl_turn = HybridController()
    for _ in range(20):
        turn_cmd = ctrl_turn.compute(_lane(lateral_error=0.6, curvature=0.85))

    assert straight_cmd.speed_pct > turn_cmd.speed_pct
    assert turn_cmd.speed_pct >= ctrl_turn.min_speed_pct - 1e-3


def test_lost_line_recovery_holds_last_turn_at_crawl_speed() -> None:
    """After N lost frames, controller enters recovery, holds turn direction, and crawls."""
    ctrl = HybridController()
    # Establish a clear right-turn memory
    for _ in range(6):
        ctrl.compute(_lane(lateral_error=0.7, heading_error=0.25))

    # Lose lane for threshold frames
    cmd = None
    for _ in range(ctrl.lost_line_frames_threshold):
        cmd = ctrl.compute(_lane(detected=False, confidence=0.0))

    assert cmd is not None
    assert cmd.recovering is True
    assert cmd.wheel_pct > 52.0  # held right turn
    assert cmd.speed_pct == pytest.approx(ctrl.lost_line_crawl_speed_pct, abs=1e-3)

    # Re-acquiring the lane exits recovery
    recovered = ctrl.compute(_lane(detected=True, confidence=0.95, lateral_error=0.0))
    assert recovered.recovering is False


def test_emergency_stop_overrides_all_commands() -> None:
    """Emergency stop must immediately force Wheel=50% and Speed=0%."""
    ctrl = HybridController()
    ctrl.compute(_lane(lateral_error=0.5))
    ctrl.set_emergency_stop(True)
    cmd = ctrl.compute(_lane(lateral_error=0.9))
    assert cmd.emergency_stopped is True
    assert cmd.wheel_pct == 50.0
    assert cmd.speed_pct == 0.0


def test_online_tuner_safety_bounds_and_ucb_selection() -> None:
    """OnlineTuner arms must stay within safety bounds and prefer high-reward arms."""
    tuner = OnlineTuner(
        config={
            "enabled": True,
            "ucb_exploration": 0.4,
            "speed_multipliers": [0.4, 0.9, 1.0, 1.5],  # out-of-bounds values must be clamped
            "lookahead_offsets_m": [-0.5, 0.0, 0.5],     # out-of-bounds values must be clamped
            "min_speed_multiplier_bound": 0.75,
            "max_speed_multiplier_bound": 1.15,
        }
    )

    for arm in tuner.arms:
        assert 0.75 <= arm.speed_multiplier <= 1.15
        assert -0.10 <= arm.lookahead_offset_m <= 0.15

    # Simulate lap outcomes: arm 1 gets high reward, others get low reward
    for i in range(len(tuner.arms)):
        idx, _ = tuner.select_arm()
        if idx == 1:
            tuner.record_lap_outcome(idx, mean_abs_lateral_error=0.05, off_track_ratio=0.0, mean_speed_pct=70.0)
        else:
            tuner.record_lap_outcome(idx, mean_abs_lateral_error=0.75, off_track_ratio=0.4, mean_speed_pct=40.0)

    best = tuner.best_arm()
    assert best == tuner.arms[1]


def test_steering_expo_deadzone_and_full_lock() -> None:
    """Expo curve must zero out deadband, soften small inputs, and preserve full lock."""
    assert apply_steering_expo(0.02, expo=0.55, deadzone=0.03) == 0.0
    assert apply_steering_expo(-0.02, expo=0.55, deadzone=0.03) == 0.0

    gentle = apply_steering_expo(0.25, expo=0.60, deadzone=0.03)
    assert 0.0 < gentle < 0.25

    assert apply_steering_expo(1.0, expo=0.60, deadzone=0.03) == pytest.approx(1.0)
    assert apply_steering_expo(-1.0, expo=0.60, deadzone=0.03) == pytest.approx(-1.0)


def test_apex_racing_line_and_straight_deadband() -> None:
    """High curvature biases toward corner apex; straightaways suppress sub-2% jitter."""
    ctrl = HybridController()
    # Tiny jitter on a straightaway should snap to 50.0% Wheel
    for _ in range(5):
        straight_cmd = ctrl.compute(_lane(lateral_error=0.015, heading_error=0.005, curvature=0.0))
    assert straight_cmd.wheel_pct == pytest.approx(50.0, abs=1e-3)

    # Medium corner with apex bias should steer further inward than apex_bias_ratio=0
    ctrl_apex = HybridController()
    ctrl_apex.update_params(apex_bias_ratio=0.08)
    ctrl_no_apex = HybridController()
    ctrl_no_apex.update_params(apex_bias_ratio=0.0)

    for _ in range(8):
        cmd_apex = ctrl_apex.compute(_lane(lateral_error=0.0, heading_error=0.35, curvature=0.35))
        cmd_no_apex = ctrl_no_apex.compute(_lane(lateral_error=0.0, heading_error=0.35, curvature=0.35))
    assert cmd_apex.wheel_pct > cmd_no_apex.wheel_pct

    # Tight 180-deg hairpin (curvature > 0.45) disables apex inward bias for safety
    ctrl_apex.reset()
    ctrl_no_apex.reset()
    for _ in range(8):
        hp_apex = ctrl_apex.compute(_lane(lateral_error=0.0, heading_error=0.35, curvature=0.75))
        hp_no_apex = ctrl_no_apex.compute(_lane(lateral_error=0.0, heading_error=0.35, curvature=0.75))
    assert hp_apex.wheel_pct == pytest.approx(hp_no_apex.wheel_pct, abs=1e-4)


def test_asymmetric_corner_speed_exit_boost() -> None:
    """Curvature decreasing (past apex) should accelerate faster than curvature increasing (entry)."""
    ctrl_entry = HybridController()
    ctrl_entry.compute(_lane(curvature=0.2))
    entry_cmd = ctrl_entry.compute(_lane(curvature=0.6))

    ctrl_exit = HybridController()
    ctrl_exit.compute(_lane(curvature=0.6))
    exit_cmd = ctrl_exit.compute(_lane(curvature=0.2))

    assert exit_cmd.speed_pct > entry_cmd.speed_pct


def test_anti_loop_stall_guard_and_intra_lap_tuner_persistence(tmp_path) -> None:
    """Recovery >2.5s triggers loop_stall_detected; OnlineTuner adapts intra-lap and persists JSON."""
    ctrl = HybridController()
    for _ in range(6):
        ctrl.compute(_lane(lateral_error=0.8, heading_error=0.3), dt=1.0 / 30.0)
    # Run lost-line recovery for 3.0 seconds
    for _ in range(95):
        cmd = ctrl.compute(_lane(detected=False, confidence=0.0), dt=1.0 / 30.0)
    assert cmd.recovering is True
    assert ctrl.loop_stall_detected is True

    persist_file = tmp_path / "learned_params.json"
    tuner = OnlineTuner(learned_params_path=persist_file)
    res = tuner.record_segment_outcome(
        mean_abs_lateral_error=0.10,
        steering_oscillation=0.05,
        off_track_ratio=0.0,
        mean_speed_pct=65.0,
    )
    assert tuner.intra_lap_updates == 1
    assert tuner.min_speed_bound <= res["speed_multiplier"] <= tuner.max_speed_bound
    assert 0.0 <= res["apex_bias_ratio"] <= 0.20

    tuner.record_lap_outcome(0, mean_abs_lateral_error=0.12, off_track_ratio=0.0, mean_speed_pct=65.0)
    assert persist_file.exists()

    reloaded = OnlineTuner(learned_params_path=persist_file)
    assert reloaded.total_pulls == 1
    reloaded.reset_learned_params()
    assert not persist_file.exists()


def test_cbf_curb_shield_and_monotonic_safe_learner() -> None:
    """CBF must push away from an imminent curb even during a turn; OnlineTuner must back off speed on curb hits."""
    ctrl = HybridController()
    # Car very close to left curb (0.015 m) while turning left -> CBF must push steering RIGHT
    near_left_curb = LaneResult(
        detected=True,
        confidence=0.95,
        lateral_error=-0.10,
        heading_error=-0.30,
        curvature=0.35,
        front_lateral_error_m=-0.005,
        front_heading_error_rad=-0.30,
        poly_coeffs_bev=(0.0, 0.3, 155.0),
        px_per_m=1600.0,
        left_curb_dist_m=0.015,
        right_curb_dist_m=0.095,
        left_curb_clearance=0.25,
        right_curb_clearance=1.0,
        curbs_detected_count=2,
        curbs_virtual=False,
    )
    cmd = ctrl.compute(near_left_curb, dt=1.0 / 30.0)
    assert cmd.cbf_active is True
    assert cmd.wheel_pct >= 50.0  # pushed right away from left curb!

    # SafeOpt monotonic safety: curb violations must NEVER increase max_speed_cap_pct
    tuner = OnlineTuner(config={"enabled": True})
    res = tuner.optimize_from_run(
        mean_abs_lateral_error=0.10,
        steering_oscillation=0.05,
        lane_lock_ratio=1.0,
        recovery_ratio=0.0,
        mean_speed_pct=30.0,
        current_steering_gain=1.05,
        current_max_speed_cap_pct=34.0,
        current_latency_s=0.168,
        curb_violations=3,
        mode="live",
    )
    assert res["max_speed_cap_pct"] < 34.0


def test_stage3_recovery_does_not_deadlock_on_valid_lane() -> None:
    """Stage 3 stall stops integrating heading and recovers cleanly when a valid centered lane appears."""
    ctrl = HybridController()
    for _ in range(6):
        ctrl.compute(_lane(lateral_error=0.8, heading_error=0.3), dt=1.0 / 30.0)
    # Trigger Stage 3 stall
    for _ in range(95):
        cmd = ctrl.compute(_lane(detected=False, confidence=0.0), dt=1.0 / 30.0)
    assert ctrl.loop_stall_detected is True
    assert cmd.speed_pct == 0.0
    stalled_heading = ctrl._recovery_cum_heading_rad

    # Stay lost 30 extra frames while stopped: heading must NOT wind up further
    for _ in range(30):
        cmd = ctrl.compute(_lane(detected=False, confidence=0.0), dt=1.0 / 30.0)
    assert cmd.speed_pct == 0.0
    assert ctrl._recovery_cum_heading_rad == pytest.approx(stalled_heading, abs=1e-6)

    # Present a clean centered lane for 4 frames -> must exit Stage 3 and drive again
    for _ in range(4):
        rec_cmd = ctrl.compute(_lane(detected=True, confidence=0.92, lateral_error=0.05, heading_error=0.05), dt=1.0 / 30.0)
    assert rec_cmd.recovering is False
    assert ctrl.loop_stall_detected is False
    assert rec_cmd.speed_pct > 0.0


def test_online_tuner_curb_hits_do_not_ratchet_lookahead() -> None:
    """Curb violations must reduce speed without ratcheting lookahead_offset_m to corner-cutting extremes."""
    tuner = OnlineTuner(config={"enabled": True})
    for _ in range(15):
        tuner.record_segment_outcome(
            mean_abs_lateral_error=0.25,
            steering_oscillation=0.05,
            off_track_ratio=0.0,
            mean_speed_pct=24.0,
            curb_violations=3,
        )
    assert tuner.live_lookahead_offset_m <= 0.04
    assert tuner.live_speed_multiplier < 1.0


