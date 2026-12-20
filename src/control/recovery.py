"""Clean 4-Stage Closed-Loop Off-Track Recovery State Machine.

Stages:
- Stage 0: Transient predictive coasting through brief 1-3 frame gaps.
- Stage 1: Visual-guided closed-loop re-entry (curb clearance -> roadbed centroid -> exit-side arc).
- Stage 2: Heading-verified smooth re-entry with 0.35s speed ramp (prevents cross-track overshoot).
- Stage 3: Anti-U-turn (|yaw_rel| >= 85 deg) & stall timeout (2.5s) failsafe hard-stop.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from src.vision.lane_tracker import LaneResult


@dataclass
class RecoveryOutput:
    """Output of a single recovery step."""

    active: bool
    stage: int
    steer_norm: float
    speed_pct: float
    loop_stall_detected: bool


class RecoveryStateMachine:
    """Closed-loop 4-stage recovery with dead-reckoning anti-U-turn guard."""

    def __init__(
        self,
        wheelbase_m: float = 0.044,
        max_steer_rad: float = math.radians(19.0),
        lost_line_frames_threshold: int = 4,
        crawl_speed_pct: float = 21.0,
        max_heading_deg: float = 85.0,
        stall_timeout_s: float = 2.5,
    ) -> None:
        self.wheelbase_m = max(0.015, float(wheelbase_m))
        self.max_steer_rad = float(max_steer_rad)
        self.lost_line_frames_threshold = int(lost_line_frames_threshold)
        self.crawl_speed_pct = float(crawl_speed_pct)
        self.max_heading_rad = math.radians(float(max_heading_deg))
        self.stall_timeout_s = float(stall_timeout_s)

        self.active: bool = False
        self.loop_stall_detected: bool = False
        self.lost_frames: int = 0
        self.exit_side: float = 0.0
        self.steer_locked: float = 0.0
        self.cum_heading_rad: float = 0.0
        self.elapsed_s: float = 0.0
        self.reacq_streak: int = 0
        self.reentry_ramp_s: float = 0.0

    def reset(self) -> None:
        self.active = False
        self.loop_stall_detected = False
        self.lost_frames = 0
        self.exit_side = 0.0
        self.steer_locked = 0.0
        self.cum_heading_rad = 0.0
        self.elapsed_s = 0.0
        self.reacq_streak = 0
        self.reentry_ramp_s = 0.0

    def set_vehicle_profile(self, wheelbase_m: float, max_steer_rad: float) -> None:
        self.wheelbase_m = max(0.015, float(wheelbase_m))
        self.max_steer_rad = float(max_steer_rad)

    def can_reacquire(self, lane: LaneResult, last_valid_heading_rad: float) -> bool:
        """Gate lane re-acquisition to prevent wrong-way loops and Stage 3 deadlocks."""
        if not self.active:
            return True
        if self.loop_stall_detected:
            if lane.confidence >= 0.40 and abs(lane.heading_error) < 0.75:
                self.reacq_streak += 1
                return self.reacq_streak >= 3
            self.reacq_streak = 0
            return False

        self.reacq_streak = 0
        projected_heading = abs(self.cum_heading_rad + lane.heading_error)
        heading_jump = abs(lane.heading_error - last_valid_heading_rad)
        return not (projected_heading > 1.35 or heading_jump > 1.75)

    def on_lane_valid(self, dt: float) -> int:
        """Clear active recovery and run Stage 2 smooth re-entry ramp when lane is valid."""
        if self.active:
            self.reentry_ramp_s = 0.35
        self.lost_frames = 0
        self.active = False
        self.cum_heading_rad = 0.0
        self.elapsed_s = 0.0
        self.reacq_streak = 0
        self.loop_stall_detected = False

        if self.reentry_ramp_s > 0.0:
            self.reentry_ramp_s = max(0.0, self.reentry_ramp_s - dt)
            return 2
        return 0

    def step_lost(
        self,
        lane: LaneResult,
        dt: float,
        current_steer: float,
        current_speed_pct: float,
        min_speed_pct: float,
        max_speed_cap_pct: float,
        last_valid_steer: float,
        last_valid_lat_error: float,
        speed_pct_to_mps_fn,
    ) -> RecoveryOutput:
        """Advance recovery state machine when lane is lost or rejected."""
        self.lost_frames += 1
        if self.lost_frames < self.lost_line_frames_threshold:
            # Stage 0: Brief predictive coasting through transient gap
            steer = current_steer * (0.98 if abs(current_steer) > 0.25 else 0.92)
            spd = float(np.clip(current_speed_pct * 0.90, min_speed_pct, max_speed_cap_pct))
            return RecoveryOutput(active=False, stage=0, steer_norm=steer, speed_pct=spd, loop_stall_detected=False)

        # Enter Stage 1 (snapshot exit side once)
        if not self.active:
            self.active = True
            if lane.left_curb_clearance < 0.65 and lane.left_curb_clearance < lane.right_curb_clearance:
                self.exit_side = -1.0
            elif lane.right_curb_clearance < 0.65 and lane.right_curb_clearance < lane.left_curb_clearance:
                self.exit_side = 1.0
            elif abs(last_valid_lat_error) > 0.08:
                self.exit_side = -1.0 if last_valid_lat_error > 0.0 else 1.0
            elif abs(last_valid_steer) > 0.05:
                self.exit_side = -1.0 if last_valid_steer > 0.0 else 1.0
            else:
                self.exit_side = 0.0

            if self.exit_side != 0.0:
                self.steer_locked = -self.exit_side * 0.80
            elif abs(last_valid_steer) > 0.05:
                self.steer_locked = math.copysign(max(0.55, abs(last_valid_steer)), last_valid_steer)
            else:
                self.steer_locked = 0.0

            self.cum_heading_rad = 0.0
            self.elapsed_s = 0.0
            self.reacq_streak = 0

        # Closed-loop re-entry steering updated EVERY frame
        if lane.left_curb_clearance < 0.55 and lane.left_curb_clearance < lane.right_curb_clearance:
            target_steer = 0.85
        elif lane.right_curb_clearance < 0.55 and lane.right_curb_clearance < lane.left_curb_clearance:
            target_steer = -0.85
        elif lane.roadbed_ratio > 0.05 and abs(lane.roadbed_cx_norm) > 0.06:
            target_steer = float(np.clip(lane.roadbed_cx_norm * 1.45, -0.85, 0.85))
        else:
            target_steer = self.steer_locked

        self.elapsed_s += dt
        stalled = (
            self.loop_stall_detected
            or self.elapsed_s >= self.stall_timeout_s
            or abs(self.cum_heading_rad) >= self.max_heading_rad
        )
        if stalled:
            self.loop_stall_detected = True
            return RecoveryOutput(
                active=True,
                stage=3,
                steer_norm=target_steer * 0.25,
                speed_pct=0.0,
                loop_stall_detected=True,
            )

        crawl = min(self.crawl_speed_pct, max_speed_cap_pct)
        est_v = float(speed_pct_to_mps_fn(crawl))
        est_delta = target_steer * self.max_steer_rad
        self.cum_heading_rad += (est_v / max(0.015, self.wheelbase_m)) * math.tan(est_delta) * dt
        return RecoveryOutput(
            active=True,
            stage=1,
            steer_norm=target_steer,
            speed_pct=crawl,
            loop_stall_detected=False,
        )
