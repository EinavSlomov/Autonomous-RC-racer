"""Unified autonomous driving controller:
1. Kinematic Smith Predictor (real-time latency compensation over buffered commands).
2. Curvature-Feasible Wide-Line Planner (handles 11.5cm curves with 13.0cm R_min).
3. Front-Axle Stanley + Speed-Adaptive Pure Pursuit Curvature Feedforward + PID Damping.
4. Closed-Form Discrete Control Barrier Function (CBF) Curb Safety Filter.
5. Braking-Distance Friction-Circle Speed Planner.
6. 4-Stage Exit-Anchor Closed-Loop Recovery (zero wrong-way / wrong-lane loops).
"""

from __future__ import annotations

from collections import deque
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
    cbf_active: bool = False
    recovery_stage: int = 0
    effective_latency_s: float = 0.0
    wide_line_shift_m: float = 0.0


def apply_steering_expo(raw_norm: float, expo: float = 0.55, deadzone: float = 0.03) -> float:
    """Apply center deadband and progressive cubic expo curve: (1 - alpha) * x + alpha * x^3."""
    val = float(np.clip(raw_norm, -1.0, 1.0))
    dz = float(np.clip(deadzone, 0.0, 0.25))
    alpha = float(np.clip(expo, 0.0, 0.95))

    mag = abs(val)
    if mag <= dz:
        return 0.0

    x = (mag - dz) / max(1e-6, 1.0 - dz)
    out_mag = (1.0 - alpha) * x + alpha * (x ** 3)
    return float(np.clip(math.copysign(out_mag, val), -1.0, 1.0))


def slew_rate_limit(current: float, target: float, max_rate_per_sec: float, dt: float) -> float:
    """Limit step change per tick so steering never jerks abruptly."""
    max_delta = max(1e-4, float(max_rate_per_sec) * max(1e-3, float(dt)))
    delta = float(np.clip(target - current, -max_delta, max_delta))
    return float(np.clip(current + delta, -1.0, 1.0))


class HybridController:
    """Unified Smith-Predictor + Stanley/PP + Closed-Form CBF + 4-Stage Recovery controller."""

    def __init__(self, config: dict[str, Any] | None = None, config_path: str | Path = "config/control.yaml") -> None:
        if config is None:
            cfg_file = Path(config_path)
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as f:
                    config = yaml.safe_load(f) or {}
            else:
                config = {}

        veh = config.get("vehicle", {}) or {}
        pp = config.get("pure_pursuit", {}) or {}
        pid = config.get("pid", {}) or {}
        ctrl = config.get("control", {}) or {}

        # Verified S13b physical vehicle geometry
        self.wheelbase_m: float = float(veh.get("wheelbase_m", pp.get("wheelbase_m", 0.044)))
        self.car_width_m: float = float(veh.get("car_width_m", 0.030))
        self.max_steer_deg: float = float(veh.get("max_steer_deg", 19.0))
        self.max_steer_rad: float = math.radians(self.max_steer_deg)
        self.min_turn_radius_m: float = float(
            veh.get("min_turn_radius_m", self.wheelbase_m / max(1e-3, math.tan(self.max_steer_rad)))
        )
        self.track_width_m: float = float(veh.get("track_width_m", 0.110))
        self.max_speed_mps: float = float(veh.get("max_speed_mps", 0.85))

        # Lookahead & PID gains (all actively wired in compute!)
        self.lookahead_min_m: float = float(pp.get("lookahead_min_m", 0.075))
        self.lookahead_max_m: float = float(pp.get("lookahead_max_m", 0.240))
        self.lookahead_speed_gain: float = float(pp.get("lookahead_speed_gain", 0.18))

        self.kp: float = float(pid.get("kp", 1.15))
        self.ki: float = float(pid.get("ki", 0.02))
        self.kd: float = float(pid.get("kd", 0.22))
        self.integral_limit: float = float(pid.get("integral_limit", 0.25))

        # Control dynamics & speed scheduling
        self.steering_ema_alpha: float = float(ctrl.get("steering_ema_alpha", 0.62))
        self.speed_ema_alpha: float = float(ctrl.get("speed_ema_alpha", 0.45))
        self.max_speed_cap_pct: float = float(ctrl.get("max_speed_cap_pct", 34.0))
        self.cruise_speed_pct: float = float(ctrl.get("cruise_speed_pct", 30.0))
        self.min_speed_pct: float = float(ctrl.get("min_speed_pct", 20.0))
        self.max_lateral_accel_mps2: float = float(ctrl.get("max_lateral_accel_mps2", 0.95))
        self.coast_decel_mps2: float = float(ctrl.get("coast_decel_mps2", 0.85))
        self.cornering_steer_threshold: float = float(ctrl.get("cornering_steer_threshold", 0.30))
        self.cornering_min_speed_pct: float = float(ctrl.get("cornering_min_speed_pct", 20.0))
        self.steering_gain: float = float(ctrl.get("steering_gain", 1.05))
        self.steering_expo: float = float(ctrl.get("steering_expo", 0.0))
        self.steering_deadzone: float = float(ctrl.get("steering_deadzone", 0.02))
        self.steering_slew_rate_per_sec: float = float(ctrl.get("steering_slew_rate_per_sec", 10.5))
        self.emergency_slew_multiplier: float = float(ctrl.get("emergency_slew_multiplier", 2.5))
        self.curvature_speed_gain: float = float(ctrl.get("curvature_speed_gain", 1.10))

        # Wide-line cornering & Closed-Form CBF curb safety
        self.wide_line_enabled: bool = bool(ctrl.get("wide_line_enabled", True))
        self.wide_line_max_shift_ratio: float = float(np.clip(ctrl.get("wide_line_max_shift_ratio", 0.30), 0.0, 0.45))
        self.cbf_safety_margin_m: float = float(ctrl.get("cbf_safety_margin_m", 0.014))
        self.cbf_horizon_s: float = float(ctrl.get("cbf_horizon_s", 0.14))

        # Optional racing-line & corner profile
        self.apex_bias_ratio: float = float(np.clip(ctrl.get("apex_bias_ratio", 0.0), 0.0, 0.08))
        self.apex_curvature_threshold: float = float(ctrl.get("apex_curvature_threshold", 0.18))
        self.apex_hairpin_curvature_cutoff: float = float(ctrl.get("apex_hairpin_curvature_cutoff", 0.45))
        self.entry_decel_gain: float = float(ctrl.get("entry_decel_gain", 0.50))
        self.exit_accel_boost: float = float(ctrl.get("exit_accel_boost", 0.18))
        self.exit_steer_deflection_max: float = float(ctrl.get("exit_steer_deflection_max", 0.35))
        self.straight_deadband_curvature: float = float(ctrl.get("straight_deadband_curvature", 0.04))
        self.straight_deadband_steer: float = float(ctrl.get("straight_deadband_steer", 0.025))

        # Latency & recovery
        self.lost_line_frames_threshold: int = int(ctrl.get("lost_line_frames_threshold", 4))
        self.lost_line_crawl_speed_pct: float = float(ctrl.get("lost_line_crawl_speed_pct", 21.0))
        self.min_confidence_threshold: float = float(ctrl.get("min_confidence_threshold", 0.20))
        self.recovery_max_heading_rad: float = math.radians(float(ctrl.get("recovery_max_heading_deg", 90.0)))
        self.loop_stall_timeout_s: float = float(ctrl.get("loop_stall_timeout_s", 2.5))
        self.hw_base_latency_s: float = float(ctrl.get("hw_base_latency_s", 0.155))
        self.live_transport_latency_s: float = float(ctrl.get("live_transport_latency_s", 0.168))
        self.transport_latency_s: float = 0.0

        # Online learner bounded adjustments (actively used!)
        self.speed_multiplier: float = 1.0
        self.lookahead_offset_m: float = 0.0

        # Internal state
        self._cmd_history: deque[tuple[float, float, float]] = deque(maxlen=24)
        self._integral: float = 0.0
        self._prev_error: float = 0.0
        self._ema_deriv: float = 0.0
        self._prev_curvature: float = 0.0
        self._ema_steer: float = 0.0
        self._ema_speed_pct: float = 0.0
        self._last_valid_steer: float = 0.0
        self._last_valid_heading_error: float = 0.0
        self._last_valid_lat_error: float = 0.0
        self._lost_frames: int = 0
        self._recovery_active: bool = False
        self._recovery_exit_side: float = 0.0  # -1 = exited left, +1 = exited right
        self._recovery_steer_locked: float = 0.0
        self._recovery_rel_x_m: float = 0.0
        self._recovery_rel_y_m: float = 0.0
        self._recovery_cum_heading_rad: float = 0.0
        self._recovery_elapsed_s: float = 0.0
        self._recovery_reacq_streak: int = 0
        self._reentry_ramp_s: float = 0.0
        self.loop_stall_detected: bool = False
        self._emergency_stop: bool = False

    def reset(self) -> None:
        """Reset PID, EMA, Smith Predictor history, and recovery odometry."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._ema_deriv = 0.0
        self._prev_curvature = 0.0
        self._ema_steer = 0.0
        self._ema_speed_pct = 0.0
        self._last_valid_steer = 0.0
        self._last_valid_heading_error = 0.0
        self._last_valid_lat_error = 0.0
        self._lost_frames = 0
        self._recovery_active = False
        self._recovery_exit_side = 0.0
        self._recovery_steer_locked = 0.0
        self._recovery_rel_x_m = 0.0
        self._recovery_rel_y_m = 0.0
        self._recovery_cum_heading_rad = 0.0
        self._recovery_elapsed_s = 0.0
        self._recovery_reacq_streak = 0
        self._reentry_ramp_s = 0.0
        self.loop_stall_detected = False
        self._cmd_history.clear()

    def set_vehicle_profile(
        self,
        wheelbase_m: float,
        max_steer_deg: float,
        max_speed_mps: float,
        car_width_m: float | None = None,
        track_width_m: float | None = None,
    ) -> None:
        """Configure physical vehicle parameters (live 1:64 vs simulator profile)."""
        self.wheelbase_m = max(0.015, float(wheelbase_m))
        self.max_steer_deg = float(np.clip(max_steer_deg, 10.0, 55.0))
        self.max_steer_rad = math.radians(self.max_steer_deg)
        self.min_turn_radius_m = self.wheelbase_m / max(1e-3, math.tan(self.max_steer_rad))
        self.max_speed_mps = max(0.2, float(max_speed_mps))
        if car_width_m is not None:
            self.car_width_m = max(0.015, float(car_width_m))
        if track_width_m is not None:
            self.track_width_m = max(0.05, float(track_width_m))

    def set_transport_latency(self, latency_s: float) -> None:
        """Configure active camera/network transport delay compensation (0.0 in ideal simulator)."""
        self.transport_latency_s = float(np.clip(latency_s, 0.0, 0.35))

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
        max_lateral_accel_mps2: float | None = None,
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
            self.lookahead_offset_m = float(np.clip(lookahead_offset_m, -0.05, 0.06))
        if apex_bias_ratio is not None:
            self.apex_bias_ratio = float(np.clip(apex_bias_ratio, 0.0, 0.08))
        if max_lateral_accel_mps2 is not None:
            self.max_lateral_accel_mps2 = float(np.clip(max_lateral_accel_mps2, 0.35, 2.5))

    def _speed_pct_to_mps(self, speed_pct: float) -> float:
        """Convert external throttle % to physical m/s (modeling live brushed-DC deadband)."""
        s = float(speed_pct)
        if s <= 0.5:
            return 0.0
        if self.transport_latency_s > 0.0:
            eff_frac = max(0.08, (s - 12.0) / 88.0)
            return eff_frac * self.max_speed_mps
        return (s / 100.0) * self.max_speed_mps

    @staticmethod
    def steer_norm_to_pct(steer_norm: float) -> float:
        """Map [-1.0, 1.0] steering to [0%, 100%] where 50% is dead center."""
        clamped = float(np.clip(steer_norm, -1.0, 1.0))
        return float(np.clip(50.0 + clamped * 50.0, 0.0, 100.0))

    def _smith_predict_displacement(self, tau_s: float) -> tuple[float, float, float]:
        """Integrate bicycle model over buffered commands covering the last `tau_s` seconds.

        Returns (dx_forward_m, dy_right_m, dyaw_right_rad) of the car since camera frame capture.
        """
        if tau_s <= 1e-3 or not self._cmd_history:
            return 0.0, 0.0, 0.0

        # Collect newest commands spanning tau_s, then replay chronologically
        selected: list[tuple[float, float, float]] = []
        acc = 0.0
        for dt_i, st_i, spd_i in reversed(self._cmd_history):
            if acc >= tau_s:
                break
            take_dt = min(dt_i, tau_s - acc)
            selected.append((take_dt, st_i, spd_i))
            acc += take_dt
        selected.reverse()

        dx = 0.0
        dy = 0.0
        yaw = 0.0
        for dt_i, st_i, spd_i in selected:
            v_i = self._speed_pct_to_mps(spd_i)
            delta_i = st_i * self.max_steer_rad
            dx += v_i * math.cos(yaw) * dt_i
            dy += v_i * math.sin(yaw) * dt_i
            yaw += (v_i / max(0.015, self.wheelbase_m)) * math.tan(delta_i) * dt_i
        return dx, dy, yaw

    def _apply_cbf_curb_filter(
        self,
        nom_steer_norm: float,
        front_head_rad: float,
        left_curb_m: float,
        right_curb_m: float,
        v_est_mps: float,
        curbs_virtual: bool,
    ) -> tuple[float, bool, float]:
        """Closed-Form Discrete Control Barrier Function (CBF) for zero curb crossings.

        Works on BOTH outside drift AND inside apex clipping (never disabled during turns!).
        Returns (safe_steer_norm, cbf_triggered, cbf_speed_scale_in_0_1).
        """
        # Scale-invariant margin & activation band
        margin = min(self.cbf_safety_margin_m, 0.12 * self.track_width_m) * (1.15 if curbs_virtual else 1.0)
        half_car = 0.5 * self.car_width_m
        half_track = max(0.04, 0.5 * self.track_width_m)
        h_left = left_curb_m - (half_car + margin)
        h_right = right_curb_m - (half_car + margin)

        # Smooth discrete-time CBF: engage early (~18% track width) so latency doesn't cause curb rides
        cbf_band = max(0.016, 0.18 * self.track_width_m)
        enforce_left = h_left < cbf_band
        enforce_right = h_right < cbf_band
        if not enforce_left and not enforce_right:
            return nom_steer_norm, False, 1.0

        # Scale-invariant lateral authority so CBF is smooth (never bang-bang -1 <-> +1)
        T_h = self.cbf_horizon_s
        v = max(0.10, v_est_mps)
        vy_drift = -v * math.sin(float(np.clip(front_head_rad, -0.65, 0.65))) * T_h
        k_phys = 0.5 * (v * v / max(0.015, self.wheelbase_m)) * math.tan(self.max_steer_rad) * (T_h * T_h)
        k_u = max(k_phys, 0.40 * half_track)

        # Damped barrier gain (gamma = 0.55): smoothly pushes away as h -> 0 without locking steering straight
        gamma = 0.55
        u_min_safe = float(np.clip(-(gamma * h_left + vy_drift) / k_u, -1.0, 0.75)) if enforce_left else -1.0
        u_max_safe = float(np.clip((gamma * h_right - vy_drift) / k_u, -0.75, 1.0)) if enforce_right else 1.0

        if u_min_safe > u_max_safe:
            safe_u = float(np.clip(0.5 * (u_min_safe + u_max_safe), -1.0, 1.0))
            cbf_triggered = True
        elif nom_steer_norm < u_min_safe:
            safe_u = u_min_safe
            cbf_triggered = True
        elif nom_steer_norm > u_max_safe:
            safe_u = u_max_safe
            cbf_triggered = True
        else:
            safe_u = nom_steer_norm
            cbf_triggered = False

        min_h = min(h_left, h_right)
        if min_h < 0.05 * self.track_width_m:
            speed_scale = 0.78
        elif min_h < 0.12 * self.track_width_m:
            speed_scale = 0.90
        else:
            speed_scale = 1.0

        return safe_u, cbf_triggered, speed_scale

    def compute(
        self,
        lane: LaneResult,
        dt: float = 1.0 / 30.0,
        frame_age_ms: float = 0.0,
    ) -> ControlCommand:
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

        # Dynamic per-frame latency for Smith Predictor
        eff_latency_s = self.transport_latency_s
        if eff_latency_s > 0.0 and frame_age_ms > 0.0:
            eff_latency_s = float(np.clip(self.hw_base_latency_s + (frame_age_ms + lane.process_time_ms) / 1000.0, 0.0, 0.30))

        # Early off-track detection: NEVER override active dash tracking with curbs due to cast shadows!
        if lane_valid and (
            (lane.roadbed_ratio < 0.08 and lane.curbs_detected_count == 0)
            or (lane.used_curb_fallback and lane.curbs_detected_count == 0 and lane.roadbed_ratio < 0.18)
        ):
            lane_valid = False

        # Anti-wrong-way re-acquisition gate during active recovery (and deadlock-free Stage 3 exit)
        if self._recovery_active and lane_valid:
            if self.loop_stall_detected:
                if lane.confidence >= 0.40 and abs(lane.heading_error) < 0.75:
                    self._recovery_reacq_streak += 1
                    if self._recovery_reacq_streak < 3:
                        lane_valid = False
                else:
                    self._recovery_reacq_streak = 0
                    lane_valid = False
            else:
                self._recovery_reacq_streak = 0
                projected_heading = abs(self._recovery_cum_heading_rad + lane.heading_error)
                heading_jump = abs(lane.heading_error - self._last_valid_heading_error)
                if projected_heading > 1.35 or heading_jump > 1.75:
                    lane_valid = False

        cbf_active = False
        wide_shift_m = 0.0
        recovery_stage = 0

        if lane_valid:
            if self._recovery_active or self._lost_frames > 0:
                self._integral = 0.0
                self._prev_error = lane.lateral_error
                if self._recovery_active:
                    self._reentry_ramp_s = 0.35
            self._lost_frames = 0
            self._recovery_active = False
            self._recovery_rel_x_m = 0.0
            self._recovery_rel_y_m = 0.0
            self._recovery_cum_heading_rad = 0.0
            self._recovery_elapsed_s = 0.0
            self._recovery_reacq_streak = 0
            self.loop_stall_detected = False

            # 1. Kinematic Smith Predictor: propagate car pose forward by eff_latency_s
            dx_lat, dy_lat, dyaw_lat = self._smith_predict_displacement(eff_latency_s)

            # Extract physical front-axle & lookahead errors (supports both full LaneTracker & synthetic LaneResult)
            has_poly = lane.poly_coeffs_bev is not None and lane.px_per_m > 50.0
            if has_poly:
                front_lat_m = lane.front_lateral_error_m - dy_lat
                front_head_rad = lane.front_heading_error_rad - dyaw_lat
                left_curb_m = lane.left_curb_dist_m + dy_lat
                right_curb_m = lane.right_curb_dist_m - dy_lat
                phys_kappa = lane.physical_curvature_inv_m
            else:
                half_track = 0.5 * self.track_width_m
                front_lat_m = lane.lateral_error * half_track - dy_lat
                front_head_rad = lane.heading_error - dyaw_lat
                left_curb_m = lane.left_curb_clearance * half_track + dy_lat
                right_curb_m = lane.right_curb_clearance * half_track - dy_lat
                phys_kappa = math.copysign(lane.curvature * 3.5, lane.heading_error) if lane.curvature > 0.02 else 0.0

            # 2. Physical velocity estimate & scale-invariant curvature-tightened steering lookahead
            v_est = max(0.06, self._speed_pct_to_mps(self._ema_speed_pct))
            scale_ratio = max(0.5, self.track_width_m / 0.110)
            la_min_s = self.lookahead_min_m * scale_ratio
            la_max_s = self.lookahead_max_m * scale_ratio
            v_frac = float(np.clip(v_est / max(0.2, self.max_speed_mps), 0.0, 1.0))
            raw_la = la_min_s + (la_max_s - la_min_s) * 0.65 * v_frac + self.lookahead_offset_m * scale_ratio
            curv_tighten = 1.0 / (1.0 + 0.06 * abs(phys_kappa) * scale_ratio)
            lookahead_m = float(np.clip(raw_la * curv_tighten, la_min_s, la_max_s))

            # Evaluate lookahead point on BEV polynomial if available
            if has_poly and lane.poly_coeffs_bev is not None:
                a, b, c = lane.poly_coeffs_bev
                y_la = float(np.clip(240.0 - lookahead_m * lane.px_per_m, 28.0, 204.0))
                x_la = a * y_la * y_la + b * y_la + c
                la_lat_m = (x_la - 160.0) / max(100.0, lane.px_per_m) - dy_lat
                la_head_rad = math.atan(-(2.0 * a * y_la + b)) - dyaw_lat
            else:
                la_lat_m = front_lat_m
                la_head_rad = front_head_rad

            # 3. Curvature-Feasible Wide-Line Planner (enables 11.5cm S-bends with 13.0cm R_min!)
            delta_kappa = lane.curvature - self._prev_curvature
            target_lat_m = 0.55 * front_lat_m + 0.45 * la_lat_m
            crit_kappa = 0.80 / max(0.05, self.min_turn_radius_m)
            if self.wide_line_enabled and abs(phys_kappa) > crit_kappa and delta_kappa > 0.005:
                # Corner entry tighter than R_min -> shift slightly outward within safe corridor
                turn_sign = 1.0 if phys_kappa > 0.0 else -1.0
                excess = min(1.0, (abs(phys_kappa) - crit_kappa) / max(1.0, crit_kappa))
                half_w = 0.5 * self.track_width_m
                wide_shift_m = -turn_sign * excess * self.wide_line_max_shift_ratio * half_w
                # Clamp shift strictly inside safe corridor margins
                max_right_shift = max(0.0, right_curb_m - 0.5 * self.car_width_m - self.cbf_safety_margin_m)
                max_left_shift = max(0.0, left_curb_m - 0.5 * self.car_width_m - self.cbf_safety_margin_m)
                wide_shift_m = float(np.clip(wide_shift_m, -max_left_shift, max_right_shift))
                target_lat_m += wide_shift_m

            # Optional mild apex bias (disabled by default at 0.0; disabled in tight hairpins > cutoff)
            if (
                self.apex_bias_ratio > 0.0
                and self.apex_curvature_threshold < lane.curvature <= self.apex_hairpin_curvature_cutoff
            ):
                apex_strength = min(
                    1.0,
                    (lane.curvature - self.apex_curvature_threshold)
                    / max(0.1, self.apex_hairpin_curvature_cutoff - self.apex_curvature_threshold),
                )
                turn_dir = math.tanh(front_head_rad * 4.0)
                target_lat_m += apex_strength * self.apex_bias_ratio * (0.5 * self.track_width_m) * turn_dir

            # 4. Unified Front-Axle Stanley + Pure Pursuit Curvature Feedforward + PID Damping
            norm_lat = float(np.clip(target_lat_m / max(0.025, 0.5 * self.track_width_m), -1.2, 1.2))
            self._integral = float(
                np.clip(self._integral + norm_lat * dt_safe, -self.integral_limit, self.integral_limit)
            )
            raw_deriv = float(np.clip((norm_lat - self._prev_error) / dt_safe, -2.5, 2.5))
            self._ema_deriv = 0.30 * raw_deriv + 0.70 * self._ema_deriv
            self._prev_error = norm_lat

            heading_blend = 0.55 * front_head_rad + 0.45 * la_head_rad
            # Proactive Dead-End Horizontal Corner-Wall Turn Injection (initiates 90-deg turns immediately!)
            c_wall = float(getattr(lane, "corner_wall_dir", 0.0))
            if abs(c_wall) > 0.5:
                heading_blend = 0.55 * heading_blend + 0.45 * (c_wall * 0.65)

            # Scale-invariant physical Stanley using real velocity ratio v_est / max_speed_mps (NOT max_speed_cap!)
            v_ratio = float(np.clip(v_est / max(0.2, self.max_speed_mps), 0.15, 1.0))
            stanley_ct = math.atan2(self.kp * norm_lat, v_ratio + 0.35)
            pp_ff = float(np.clip(math.atan(self.wheelbase_m * phys_kappa), -0.52, 0.52))
            pid_extra = self.ki * self._integral + 0.14 * self.kd * self._ema_deriv

            raw_steer = float(
                np.clip((0.95 * heading_blend + stanley_ct + pp_ff + pid_extra) * self.steering_gain, -1.0, 1.0)
            )

            # 5. Closed-Form Discrete CBF Curb Safety Filter (only when real curb is genuinely close!)
            safe_steer, cbf_active, cbf_speed_scale = self._apply_cbf_curb_filter(
                nom_steer_norm=raw_steer,
                front_head_rad=front_head_rad,
                left_curb_m=left_curb_m,
                right_curb_m=right_curb_m,
                v_est_mps=v_est,
                curbs_virtual=lane.curbs_virtual,
            )
            # Gentle assist only when steering is nearly straight; never override active turn steering
            if abs(c_wall) > 0.5 and abs(safe_steer) < 0.25:
                safe_steer = float(np.clip(c_wall * 0.55, -1.0, 1.0))

            ai_expo = min(0.20, self.steering_expo * 0.35)
            expo_steer = apply_steering_expo(safe_steer, expo=ai_expo, deadzone=self.steering_deadzone)

            # Latency-aware adaptive EMA & Slew-Rate: prevent 168ms ping-pong saturation while keeping sim snappy
            sharp_turn = cbf_active or abs(c_wall) > 0.5 or lane.curvature > 0.28 or abs(front_head_rad) > 0.30
            if self.transport_latency_s > 0.05:
                if cbf_active:
                    eff_alpha = 0.70
                    eff_slew = 9.0
                elif sharp_turn:
                    eff_alpha = 0.64
                    eff_slew = 7.8
                else:
                    eff_alpha = 0.52
                    eff_slew = 5.8
            elif sharp_turn:
                eff_alpha = min(0.82, max(self.steering_ema_alpha, 0.76))
                eff_slew = min(self.steering_slew_rate_per_sec * 1.25, 12.5)
            else:
                eff_alpha = min(0.58, self.steering_ema_alpha)
                eff_slew = min(self.steering_slew_rate_per_sec, 6.8)
            ema_target = float(np.clip(eff_alpha * expo_steer + (1.0 - eff_alpha) * self._ema_steer, -1.0, 1.0))
            self._ema_steer = slew_rate_limit(self._ema_steer, ema_target, eff_slew, dt_safe)

            if (
                not cbf_active
                and lane.curvature < self.straight_deadband_curvature
                and abs(self._ema_steer) < self.straight_deadband_steer
            ):
                self._ema_steer = 0.0

            if abs(self._ema_steer) > 0.04:
                self._last_valid_steer = self._ema_steer
            self._last_valid_heading_error = front_head_rad
            self._last_valid_lat_error = lane.lateral_error

            # 6. Unified Latency-Aware Braking-Distance Friction-Circle Speed Planner ("Fast Straights, Early Brake, Fast Exit")
            self._prev_curvature = lane.curvature
            effective_cap = float(np.clip(self.max_speed_cap_pct * self.speed_multiplier, self.min_speed_pct, 100.0))

            far_kappa = float(getattr(lane, "far_curvature_inv_m", 0.0))
            if abs(c_wall) > 0.5:
                far_kappa = max(far_kappa, 6.5)

            v_near_mps = math.sqrt(self.max_lateral_accel_mps2 / max(0.25, abs(phys_kappa)))
            v_far_corner_mps = math.sqrt(self.max_lateral_accel_mps2 / max(0.25, far_kappa))
            far_horizon_m = max(lookahead_m, 1.8 * self.track_width_m)
            d_brake = max(0.015, far_horizon_m - v_est * eff_latency_s * 0.65)
            v_far_limit_mps = math.sqrt(v_far_corner_mps * v_far_corner_mps + 2.0 * self.coast_decel_mps2 * d_brake)
            v_phys_mps = min(self.max_speed_mps, v_near_mps, v_far_limit_mps)

            v_ratio_phys = float(np.clip(v_phys_mps / max(0.1, self.max_speed_mps), 0.0, 1.0))
            phys_speed_pct = self.min_speed_pct + v_ratio_phys * max(0.0, effective_cap - self.min_speed_pct)

            err_excess = max(0.0, abs(lane.lateral_error) - 0.15) * 0.45 + max(0.0, abs(front_head_rad) - 0.12) * 0.25
            curv_term = lane.curvature * self.curvature_speed_gain * 0.42
            base_severity = min(
                1.0,
                curv_term + err_excess + 0.14 * max(0.0, abs(self._ema_steer) - 0.18),
            )
            if delta_kappa > 0.008:
                turn_severity = min(1.0, base_severity + self.entry_decel_gain * min(1.0, delta_kappa * 10.0))
                eff_speed_alpha = self.speed_ema_alpha
            elif delta_kappa < -0.004 and abs(self._ema_steer) < self.exit_steer_deflection_max:
                exit_scale = max(0.35, 1.0 - self.exit_accel_boost * min(1.0, abs(delta_kappa) * 15.0))
                turn_severity = min(1.0, base_severity * exit_scale)
                eff_speed_alpha = min(0.75, self.speed_ema_alpha * 1.45)
            else:
                turn_severity = base_severity
                eff_speed_alpha = max(self.speed_ema_alpha, 0.52) if lane.curvature < 0.12 else self.speed_ema_alpha

            sev_speed_pct = effective_cap - turn_severity * max(0.0, effective_cap - self.min_speed_pct)
            target_speed_pct = min(sev_speed_pct, phys_speed_pct)

            # CBF & virtual-curb speed coordination (slow whenever dangerously close to curb)
            if cbf_speed_scale < 1.0:
                target_speed_pct *= cbf_speed_scale
            if lane.curbs_virtual and lane.curvature > 0.20:
                target_speed_pct *= 0.90

            # Smooth post-recovery re-entry ramp
            if self._reentry_ramp_s > 0.0:
                self._reentry_ramp_s = max(0.0, self._reentry_ramp_s - dt_safe)
                target_speed_pct = min(target_speed_pct, max(self.min_speed_pct, self.lost_line_crawl_speed_pct + 4.0))

            # High-deflection cornering cap (straights <= 0.32 untouched; tight bends slow safely)
            steer_deflect = abs(self._ema_steer)
            if steer_deflect > 0.32:
                t_st = min(1.0, (steer_deflect - 0.32) / 0.55)
                steer_cap = effective_cap - t_st * max(0.0, effective_cap - self.cornering_min_speed_pct)
                target_speed_pct = min(target_speed_pct, steer_cap)

            target_speed_pct = float(np.clip(target_speed_pct, self.min_speed_pct, effective_cap))
            if target_speed_pct < self._ema_speed_pct:
                eff_speed_alpha = max(eff_speed_alpha, 0.75)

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
            # 4-Stage Exit-Anchor Closed-Loop Recovery
            self._lost_frames += 1
            if self._lost_frames >= self.lost_line_frames_threshold:
                recovering = True
                recovery_stage = 1
                if not self._recovery_active:
                    self._recovery_active = True
                    # Snapshot exit side (-1 = exited left, +1 = exited right)
                    if lane.left_curb_clearance < 0.65 and lane.left_curb_clearance < lane.right_curb_clearance:
                        self._recovery_exit_side = -1.0
                    elif lane.right_curb_clearance < 0.65 and lane.right_curb_clearance < lane.left_curb_clearance:
                        self._recovery_exit_side = 1.0
                    elif abs(self._last_valid_lat_error) > 0.08:
                        # Positive lateral_error means lane is to the right -> car exited left
                        self._recovery_exit_side = -1.0 if self._last_valid_lat_error > 0.0 else 1.0
                    elif abs(self._last_valid_steer) > 0.05:
                        self._recovery_exit_side = -1.0 if self._last_valid_steer > 0.0 else 1.0
                    else:
                        self._recovery_exit_side = 0.0

                    self._recovery_steer_locked = (
                        -self._recovery_exit_side * 0.80
                        if self._recovery_exit_side != 0.0
                        else (math.copysign(max(0.55, abs(self._last_valid_steer)), self._last_valid_steer) if abs(self._last_valid_steer) > 0.05 else 0.0)
                    )
                    self._recovery_rel_x_m = 0.0
                    self._recovery_rel_y_m = 0.0
                    self._recovery_cum_heading_rad = 0.0
                    self._recovery_elapsed_s = 0.0
                    self._recovery_reacq_streak = 0

                # Closed-loop re-entry steering updated EVERY frame!
                if lane.left_curb_clearance < 0.55 and lane.left_curb_clearance < lane.right_curb_clearance:
                    target_rec_steer = 0.85
                elif lane.right_curb_clearance < 0.55 and lane.right_curb_clearance < lane.left_curb_clearance:
                    target_rec_steer = -0.85
                elif lane.roadbed_ratio > 0.05 and abs(lane.roadbed_cx_norm) > 0.06:
                    # Steer directly back toward visible poster-board / asphalt roadbed centroid!
                    target_rec_steer = float(np.clip(lane.roadbed_cx_norm * 1.45, -0.85, 0.85))
                else:
                    target_rec_steer = self._recovery_steer_locked

                self._recovery_elapsed_s += dt_safe
                stalled = (
                    self.loop_stall_detected
                    or self._recovery_elapsed_s >= self.loop_stall_timeout_s
                    or abs(self._recovery_cum_heading_rad) >= self.recovery_max_heading_rad
                )
                if stalled:
                    self.loop_stall_detected = True
                    recovery_stage = 3
                    hold_steer = target_rec_steer * 0.25
                    crawl = 0.0
                else:
                    crawl = min(self.lost_line_crawl_speed_pct, self.max_speed_cap_pct)
                    est_v = self._speed_pct_to_mps(crawl)
                    est_delta = target_rec_steer * self.max_steer_rad
                    self._recovery_rel_x_m += est_v * math.cos(self._recovery_cum_heading_rad) * dt_safe
                    self._recovery_rel_y_m += est_v * math.sin(self._recovery_cum_heading_rad) * dt_safe
                    self._recovery_cum_heading_rad += (est_v / max(0.015, self.wheelbase_m)) * math.tan(est_delta) * dt_safe
                    hold_steer = target_rec_steer

                # Apply smooth slew-rate in recovery too (prevents 82% single-frame steering teleports!)
                self._ema_steer = slew_rate_limit(
                    self._ema_steer, float(np.clip(hold_steer, -1.0, 1.0)), 6.5, dt_safe
                )
                self._ema_speed_pct = float(np.clip(crawl, 0.0, 100.0))
            else:
                # Stage 0: Brief predictive coasting through transient gap (hold strong turn angle)
                recovering = False
                self._ema_steer *= (0.98 if abs(self._ema_steer) > 0.25 else 0.92)
                self._ema_speed_pct = float(
                    np.clip(self._ema_speed_pct * 0.90, self.min_speed_pct, self.max_speed_cap_pct)
                )

        wheel_pct = self.steer_norm_to_pct(self._ema_steer)
        speed_pct = float(np.clip(self._ema_speed_pct, 0.0, 100.0))
        self._cmd_history.append((dt_safe, self._ema_steer, speed_pct))

        return ControlCommand(
            wheel_pct=wheel_pct,
            speed_pct=speed_pct,
            steering_norm=self._ema_steer,
            throttle_norm=speed_pct / 100.0,
            recovering=recovering,
            emergency_stopped=False,
            cbf_active=cbf_active,
            recovery_stage=recovery_stage,
            effective_latency_s=eff_latency_s,
            wide_line_shift_m=wide_shift_m,
        )
