"""Hybrid Pure Pursuit + PID controller with curvature speed scheduling and lost-line recovery.

Maps internal normalized steering [-1.0, 1.0] to [0%, 100%] (50% = straight,
<50% = left, >50% = right) and throttle [0.0, 1.0] to [0%, 100%].
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any
import numpy as np
import yaml

from src.vision.lane_tracker import LaneResult


@dataclass
class ControlCommand:
    """Actuator command in external percentage units plus diagnostic state."""

    wheel_pct: float      # [0.0, 100.0], 50.0 = straight
    speed_pct: float      # [0.0, 100.0], 0.0 = stopped
    steering_norm: float  # [-1.0, 1.0]
    throttle_norm: float  # [0.0, 1.0]
    recovering: bool = False
    emergency_stopped: bool = False


def apply_steering_expo(raw_norm: float, expo: float = 0.55, deadzone: float = 0.03) -> float:
    """Apply center deadband and progressive cubic expo curve: (1 - alpha) * x + alpha * x^3."""
    val = float(np.clip(raw_norm, -1.0, 1.0))
    dz = float(np.clip(deadzone, 0.0, 0.25))
    alpha = float(np.clip(expo, 0.0, 0.95))

    mag = abs(val)
    if mag <= dz:
        return 0.0

    # Rescale [dz, 1.0] -> [0.0, 1.0] smoothly
    x = (mag - dz) / max(1e-6, 1.0 - dz)
    out_mag = (1.0 - alpha) * x + alpha * (x ** 3)
    return float(np.clip(math.copysign(out_mag, val), -1.0, 1.0))


def slew_rate_limit(current: float, target: float, max_rate_per_sec: float, dt: float) -> float:
    """Limit step change per tick so steering never jerks abruptly."""
    max_delta = max(1e-4, float(max_rate_per_sec) * max(1e-3, float(dt)))
    delta = float(np.clip(target - current, -max_delta, max_delta))
    return float(np.clip(current + delta, -1.0, 1.0))


class HybridController:
    """Pure Pursuit + PID controller with EMA smoothing and lost-line recovery."""

    def __init__(self, config: dict[str, Any] | None = None, config_path: str | Path = "config/control.yaml") -> None:
        if config is None:
            cfg_file = Path(config_path)
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
            else:
                config = {}

        pp = config.get("pure_pursuit", {})
        pid = config.get("pid", {})
        ctrl = config.get("control", {})

        self.wheelbase_m: float = float(pp.get("wheelbase_m", 0.11))
        self.lookahead_min_m: float = float(pp.get("lookahead_min_m", 0.22))
        self.lookahead_max_m: float = float(pp.get("lookahead_max_m", 0.55))
        self.lookahead_speed_gain: float = float(pp.get("lookahead_speed_gain", 0.25))

        self.kp: float = float(pid.get("kp", 1.15))
        self.ki: float = float(pid.get("ki", 0.02))
        self.kd: float = float(pid.get("kd", 0.18))
        self.integral_limit: float = float(pid.get("integral_limit", 0.35))

        self.steering_ema_alpha: float = float(ctrl.get("steering_ema_alpha", 0.48))
        self.speed_ema_alpha: float = float(ctrl.get("speed_ema_alpha", 0.35))
        self.max_speed_cap_pct: float = float(ctrl.get("max_speed_cap_pct", 42.0))
        self.cruise_speed_pct: float = float(ctrl.get("cruise_speed_pct", 36.0))
        self.min_speed_pct: float = float(ctrl.get("min_speed_pct", 28.0))
        self.steering_gain: float = float(ctrl.get("steering_gain", 0.80))
        self.steering_expo: float = float(ctrl.get("steering_expo", 0.65))
        self.steering_deadzone: float = float(ctrl.get("steering_deadzone", 0.03))
        self.steering_slew_rate_per_sec: float = float(ctrl.get("steering_slew_rate_per_sec", 4.2))
        self.curvature_speed_gain: float = float(ctrl.get("curvature_speed_gain", 1.6))
        self.cornering_steer_threshold: float = float(ctrl.get("cornering_steer_threshold", 0.25))
        self.cornering_min_speed_pct: float = float(ctrl.get("cornering_min_speed_pct", 28.0))

        # Championship racing-line & asymmetric corner speed profile (hairpin-safe)
        self.apex_bias_ratio: float = float(np.clip(ctrl.get("apex_bias_ratio", 0.08), 0.0, 0.08))
        self.apex_curvature_threshold: float = float(ctrl.get("apex_curvature_threshold", 0.18))
        self.apex_hairpin_curvature_cutoff: float = float(ctrl.get("apex_hairpin_curvature_cutoff", 0.45))
        self.entry_decel_gain: float = float(ctrl.get("entry_decel_gain", 0.55))
        self.exit_accel_boost: float = float(ctrl.get("exit_accel_boost", 0.20))
        self.exit_steer_deflection_max: float = float(ctrl.get("exit_steer_deflection_max", 0.35))
        self.straight_deadband_curvature: float = float(ctrl.get("straight_deadband_curvature", 0.10))
        self.straight_deadband_steer: float = float(ctrl.get("straight_deadband_steer", 0.04))

        self.lost_line_frames_threshold: int = int(ctrl.get("lost_line_frames_threshold", 5))
        self.lost_line_crawl_speed_pct: float = float(ctrl.get("lost_line_crawl_speed_pct", 15.0))
        self.min_confidence_threshold: float = float(ctrl.get("min_confidence_threshold", 0.20))
        self.recovery_max_heading_rad: float = math.radians(float(ctrl.get("recovery_max_heading_deg", 100.0)))
        self.loop_stall_timeout_s: float = float(ctrl.get("loop_stall_timeout_s", 2.5))

        # Online tuner adjustments (bounded)
        self.speed_multiplier: float = 1.0
        self.lookahead_offset_m: float = 0.0

        # Internal state
        self._integral: float = 0.0
        self._prev_error: float = 0.0
        self._ema_deriv: float = 0.0
        self._prev_curvature: float = 0.0
        self._ema_steer: float = 0.0
        self._ema_speed_pct: float = 0.0
        self._last_valid_steer: float = 0.0
        self._last_valid_heading_error: float = 0.0
        self._lost_frames: int = 0
        self._recovery_active: bool = False
        self._recovery_steer_locked: float = 0.0
        self._recovery_cum_heading_rad: float = 0.0
        self._recovery_elapsed_s: float = 0.0
        self.loop_stall_detected: bool = False
        self._emergency_stop: bool = False

    def reset(self) -> None:
        """Reset PID, EMA, and lost-line recovery memory."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._ema_deriv = 0.0
        self._prev_curvature = 0.0
        self._ema_steer = 0.0
        self._ema_speed_pct = 0.0
        self._last_valid_steer = 0.0
        self._last_valid_heading_error = 0.0
        self._lost_frames = 0
        self._recovery_active = False
        self._recovery_steer_locked = 0.0
        self._recovery_cum_heading_rad = 0.0
        self._recovery_elapsed_s = 0.0
        self.loop_stall_detected = False

    def set_emergency_stop(self, active: bool) -> None:
        """Engage or release the software emergency stop."""
        self._emergency_stop = bool(active)
        if self._emergency_stop:
            self._ema_speed_pct = 0.0

    def update_params(
        self,
        max_speed_cap_pct: float | None = None,
        steering_gain: float | None = None,
        steering_expo: float | None = None,
        speed_multiplier: float | None = None,
        lookahead_offset_m: float | None = None,
        apex_bias_ratio: float | None = None,
    ) -> None:
        """Update tunable parameters safely at runtime."""
        if max_speed_cap_pct is not None:
            self.max_speed_cap_pct = float(np.clip(max_speed_cap_pct, 0.0, 100.0))
        if steering_gain is not None:
            self.steering_gain = float(np.clip(steering_gain, 0.2, 2.5))
        if steering_expo is not None:
            self.steering_expo = float(np.clip(steering_expo, 0.0, 0.95))
        if speed_multiplier is not None:
            self.speed_multiplier = float(np.clip(speed_multiplier, 0.5, 1.3))
        if lookahead_offset_m is not None:
            self.lookahead_offset_m = float(np.clip(lookahead_offset_m, -0.15, 0.20))
        if apex_bias_ratio is not None:
            self.apex_bias_ratio = float(np.clip(apex_bias_ratio, 0.0, 0.08))

    @staticmethod
    def steer_norm_to_pct(steer_norm: float) -> float:
        """Map [-1.0, 1.0] steering to [0%, 100%] where 50% is dead center."""
        clamped = float(np.clip(steer_norm, -1.0, 1.0))
        return float(np.clip(50.0 + clamped * 50.0, 0.0, 100.0))

    def compute(self, lane: LaneResult, dt: float = 1.0 / 30.0) -> ControlCommand:
        """Compute steering (Wheel %) and throttle (Speed %) from LaneResult."""
        if self._emergency_stop:
            return ControlCommand(
                wheel_pct=50.0,
                speed_pct=0.0,
                steering_norm=0.0,
                throttle_norm=0.0,
                recovering=False,
                emergency_stopped=True,
            )

        dt_safe = max(1e-3, min(float(dt), 0.2))
        lane_valid = lane.detected and lane.confidence >= self.min_confidence_threshold

        # Wrong-way / >100 deg U-turn prevention during active lost-line recovery
        if self._recovery_active and lane_valid:
            heading_jump = abs(lane.heading_error - self._last_valid_heading_error)
            projected_turn = abs(self._recovery_cum_heading_rad + lane.heading_error)
            opposite_sign = (lane.heading_error * self._recovery_steer_locked) < -0.25
            if (projected_turn > self.recovery_max_heading_rad and opposite_sign) or (
                heading_jump > self.recovery_max_heading_rad
            ):
                lane_valid = False

        if lane_valid:
            if self._recovery_active or self._lost_frames > 0:
                # Clear integral/derivative windup upon re-acquiring the centerline
                self._integral = 0.0
                self._prev_error = lane.lateral_error + 0.35 * lane.heading_error
            self._lost_frames = 0
            self._recovery_active = False
            self._recovery_cum_heading_rad = 0.0
            self._recovery_elapsed_s = 0.0
            self.loop_stall_detected = False

            # 1. Pure Pursuit geometric steering component with Dynamic Apex Racing-Line Offset
            speed_frac = self._ema_speed_pct / 100.0
            lookahead = float(
                np.clip(
                    self.lookahead_min_m + self.lookahead_speed_gain * speed_frac + self.lookahead_offset_m,
                    self.lookahead_min_m * 0.75,
                    self.lookahead_max_m,
                )
            )
            effective_lat_error = lane.lateral_error
            if (
                self.apex_curvature_threshold < lane.curvature <= self.apex_hairpin_curvature_cutoff
                and self.apex_bias_ratio > 0.0
            ):
                apex_strength = min(
                    1.0,
                    (lane.curvature - self.apex_curvature_threshold)
                    / max(0.1, self.apex_hairpin_curvature_cutoff - self.apex_curvature_threshold),
                )
                turn_dir = math.tanh(lane.heading_error * 4.0)
                apex_offset = apex_strength * self.apex_bias_ratio * turn_dir
                effective_lat_error = float(np.clip(lane.lateral_error + apex_offset, -0.90, 0.90))

            # Lateral target offset in meters (track half-width ~ 0.22 m on 1:24 mat)
            target_y_m = effective_lat_error * 0.22
            alpha = math.atan2(target_y_m, lookahead)
            pp_steer = math.atan2(2.0 * self.wheelbase_m * math.sin(alpha), lookahead)

            # 2. PID refinement on lateral + heading error (strong heading lookahead for sharp 90/180 deg turns)
            combined_error = lane.lateral_error + 0.65 * lane.heading_error
            self._integral = float(
                np.clip(self._integral + combined_error * dt_safe, -self.integral_limit, self.integral_limit)
            )
            raw_deriv = (combined_error - self._prev_error) / dt_safe
            self._prev_error = combined_error
            self._ema_deriv = 0.35 * raw_deriv + 0.65 * self._ema_deriv
            d_term = float(np.clip(self.kd * self._ema_deriv, -0.25, 0.25))

            pid_steer = (
                self.kp * combined_error
                + self.ki * self._integral
                + d_term
            )

            base_steer = 0.55 * pp_steer + 0.65 * pid_steer
            # Progressive dual-regime steering: gentle on true straightaways so Turn Sharpness never causes early drift,
            # strong authority + curvature feedforward as soon as error or curvature indicates a turn
            if abs(base_steer) < 0.12 and lane.curvature < 0.12:
                raw_steer = base_steer * 0.75
            else:
                raw_steer = base_steer * self.steering_gain
                if lane.curvature > 0.18:
                    raw_steer += math.copysign(min(0.45, lane.curvature * 0.45), lane.heading_error)
            # Apply gentle deadband + mild expo in Autonomous AI so tight hairpins retain full authority
            ai_expo = min(0.20, self.steering_expo * 0.35)
            expo_steer = apply_steering_expo(raw_steer, expo=ai_expo, deadzone=self.steering_deadzone)

            # EMA + slew-rate smoothing for progressive, non-jerky steering
            ema_target = float(
                np.clip(
                    self.steering_ema_alpha * expo_steer + (1.0 - self.steering_ema_alpha) * self._ema_steer,
                    -1.0,
                    1.0,
                )
            )
            self._ema_steer = slew_rate_limit(
                self._ema_steer, ema_target, self.steering_slew_rate_per_sec, dt_safe
            )

            # Straightline micro-deadband: suppress sub-2% steering jitter on straights
            if (
                lane.curvature < self.straight_deadband_curvature
                and abs(self._ema_steer) < self.straight_deadband_steer
            ):
                self._ema_steer = 0.0

            if abs(self._ema_steer) > 0.04:
                self._last_valid_steer = self._ema_steer
            self._last_valid_heading_error = lane.heading_error

            # 3. Asymmetric Corner Speed Profile ("Slow In, Fast Out" / Mid-Corner Exit Boost)
            delta_kappa = lane.curvature - self._prev_curvature
            self._prev_curvature = lane.curvature

            effective_cap = float(np.clip(self.max_speed_cap_pct * self.speed_multiplier, self.min_speed_pct, 100.0))
            lat_rate = abs(self._ema_deriv)
            base_severity = (
                lane.curvature * self.curvature_speed_gain
                + 0.85 * abs(lane.lateral_error)
                + 0.45 * abs(self._ema_steer)
                + 0.12 * min(1.0, lat_rate)
            )
            if delta_kappa > 0.008:
                # Corner entry: curvature increasing -> decelerate proactively
                turn_severity = min(1.0, base_severity + self.entry_decel_gain * min(1.0, delta_kappa * 10.0))
                eff_speed_alpha = self.speed_ema_alpha
            elif delta_kappa < -0.004 and abs(self._ema_steer) < self.exit_steer_deflection_max:
                # Past apex and steering unwinding (<35% deflection): mid-corner exit boost
                exit_scale = max(0.35, 1.0 - self.exit_accel_boost * min(1.0, abs(delta_kappa) * 15.0))
                turn_severity = min(1.0, base_severity * exit_scale)
                eff_speed_alpha = min(0.75, self.speed_ema_alpha * 1.45)
            else:
                turn_severity = min(1.0, base_severity)
                eff_speed_alpha = self.speed_ema_alpha

            target_speed_pct = effective_cap - turn_severity * max(0.0, effective_cap - self.min_speed_pct)
            target_speed_pct = float(np.clip(target_speed_pct, self.min_speed_pct, effective_cap))

            # Poster-board hairpin grip: taper speed down to cornering_min_speed_pct when steering > threshold
            steer_deflect = abs(self._ema_steer)
            if steer_deflect > self.cornering_steer_threshold:
                t = min(1.0, (steer_deflect - self.cornering_steer_threshold) / max(0.05, 1.0 - self.cornering_steer_threshold))
                corner_cap = max(self.min_speed_pct, self.cruise_speed_pct - t * (self.cruise_speed_pct - self.cornering_min_speed_pct))
                target_speed_pct = min(target_speed_pct, corner_cap)

            # Decelerate decisively when entering a turn
            if target_speed_pct < self._ema_speed_pct:
                eff_speed_alpha = max(eff_speed_alpha, 0.70)

            if self._ema_speed_pct <= 0.0:
                self._ema_speed_pct = target_speed_pct
            else:
                self._ema_speed_pct = float(
                    np.clip(
                        eff_speed_alpha * target_speed_pct + (1.0 - eff_speed_alpha) * self._ema_speed_pct,
                        0.0,
                        100.0,
                    )
                )
            recovering = False
        else:
            # Lost-line tracking / Heading-locked recovery
            self._lost_frames += 1
            if self._lost_frames >= self.lost_line_frames_threshold:
                recovering = True
                if not self._recovery_active:
                    self._recovery_active = True
                    self._recovery_steer_locked = self._last_valid_steer if abs(self._last_valid_steer) > 0.05 else 0.0
                    self._recovery_cum_heading_rad = 0.0
                    self._recovery_elapsed_s = 0.0

                self._recovery_elapsed_s += dt_safe
                crawl = min(self.lost_line_crawl_speed_pct, self.max_speed_cap_pct)
                est_speed_mps = (crawl / 100.0) * 2.6
                est_steer_rad = self._recovery_steer_locked * math.radians(36.0)
                self._recovery_cum_heading_rad += (est_speed_mps / max(1e-3, self.wheelbase_m)) * math.tan(est_steer_rad) * dt_safe

                # Circle-loop breaker / off-track safety stop after > 1.5s lost line
                if (
                    self._recovery_elapsed_s >= self.loop_stall_timeout_s
                    or abs(self._recovery_cum_heading_rad) >= self.recovery_max_heading_rad
                ):
                    self.loop_stall_detected = True
                    hold_steer = self._recovery_steer_locked * 0.25
                    crawl = 0.0
                else:
                    hold_steer = self._recovery_steer_locked

                self._ema_steer = float(np.clip(hold_steer, -1.0, 1.0))
                self._ema_speed_pct = float(np.clip(crawl, 0.0, 100.0))
            else:
                # Brief coasting through a dash gap with gentle steering damping
                recovering = False
                self._ema_steer *= 0.90
                self._ema_speed_pct = float(
                    np.clip(self._ema_speed_pct * 0.92, self.min_speed_pct, self.max_speed_cap_pct)
                )

        wheel_pct = self.steer_norm_to_pct(self._ema_steer)
        speed_pct = float(np.clip(self._ema_speed_pct, 0.0, 100.0))

        return ControlCommand(
            wheel_pct=wheel_pct,
            speed_pct=speed_pct,
            steering_norm=self._ema_steer,
            throttle_norm=speed_pct / 100.0,
            recovering=recovering,
            emergency_stopped=False,
        )
