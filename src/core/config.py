"""Single Source of Truth configuration schema for autonomous-rc-racer.

All vehicle geometry, camera intrinsics (S13b verified), vision, control,
calibration, network, and online tuning parameters flow from these validated
dataclasses so no module ever holds contradictory or dead settings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Any
import yaml


@dataclass
class NetworkConfig:
    """Physical Tech FPV Car network & stream endpoints."""

    car_ip: str = "172.16.11.1"
    control_port: int = 23458
    rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1"
    heartbeat_hz: float = 25.0
    car_throttle_max_delta: int = 95
    stale_frame_ms: float = 150.0


@dataclass
class VehicleSpec:
    """Verified S13b physical geometry for the 1:64 Tech FPV Car."""

    scale: str = "1:64"
    wheelbase_m: float = 0.044
    car_width_m: float = 0.030
    track_width_front_m: float = 0.026
    track_width_rear_m: float = 0.028
    max_steer_deg: float = 19.0
    track_width_m: float = 0.110
    max_speed_mps: float = 0.85

    @property
    def max_steer_rad(self) -> float:
        return math.radians(self.max_steer_deg)

    @property
    def min_turn_radius_m(self) -> float:
        return self.wheelbase_m / max(1e-3, math.tan(self.max_steer_rad))


@dataclass
class CameraSpec:
    """Verified S13b FPV camera intrinsics & mounting geometry."""

    ref_width: int = 1280
    ref_height: int = 720
    fps: float = 25.0
    height_m: float = 0.032
    x_from_rear_m: float = 0.036
    pitch_deg: float = 2.4
    horizon_ratio: float = 0.534
    focal_px_ref: float = 581.0
    barrel_k1: float = -0.18
    roi_top_ratio: float = 0.50
    purple_led_bottom_ratio: float = 0.10


@dataclass
class HardwareCalibration:
    """Runtime-adjustable physical car & camera calibration."""

    steering_trim_pct: float = -2.0
    left_steer_scale: float = 1.0
    right_steer_scale: float = 1.0
    inverse_servo_deadband_pct: float = 1.5
    speed_scale: float = 1.0
    min_move_speed_pct: float = 20.0
    breakaway_kick_pct: float = 32.0
    breakaway_kick_ms: float = 85.0
    camera_center_offset_px: float = 0.0
    auto_trim_enabled: bool = True


@dataclass
class VisionConfig:
    """Metric BEV corridor & 2D arc-length perception configuration."""

    roi_bottom_ratio: float = 0.50
    bev_width: int = 220
    bev_height: int = 180
    bev_px_per_m: float = 500.0
    bev_z_min_m: float = 0.055
    polarity_mode: str = "auto"
    min_contrast_delta: float = 26.0
    white_min_threshold: float = 165.0
    max_lateral_jump_m: float = 0.055
    purple_led_bottom_ratio: float = 0.10
    min_lane_pixels: int = 24
    centerline_ema_alpha: float = 0.45
    on_track_min_score: float = 0.28
    red_hsv_low_1: tuple[int, int, int] = (0, 85, 75)
    red_hsv_high_1: tuple[int, int, int] = (12, 255, 255)
    red_hsv_low_2: tuple[int, int, int] = (168, 85, 75)
    red_hsv_high_2: tuple[int, int, int] = (180, 255, 255)
    overlay_path_color: tuple[int, int, int] = (0, 230, 255)
    overlay_text_color: tuple[int, int, int] = (60, 220, 60)


@dataclass
class ControlConfig:
    """SE(2) predictive Regulated Pure Pursuit + Stanley + Rollout Safety parameters."""

    # Pure Pursuit & Stanley gains
    lookahead_min_m: float = 0.075
    lookahead_max_m: float = 0.180
    lookahead_speed_gain: float = 0.14
    stanley_kp: float = 1.25
    heading_weight: float = 0.72
    pp_weight: float = 0.55
    kd: float = 0.12
    ki: float = 0.02
    integral_limit: float = 0.20

    # Steering shaping
    steering_gain: float = 1.05
    steering_expo: float = 0.0
    steering_deadzone: float = 0.02
    steering_ema_alpha: float = 0.65
    steering_slew_rate_per_sec: float = 10.5
    straight_deadband_curvature: float = 0.04
    straight_deadband_steer: float = 0.025

    # Speed planning (Friction circle + braking distance)
    max_speed_cap_pct: float = 42.0
    min_speed_pct: float = 21.0
    cornering_min_speed_pct: float = 21.0
    speed_ema_alpha: float = 0.48
    max_lateral_accel_mps2: float = 1.05
    coast_decel_mps2: float = 0.85
    curvature_speed_gain: float = 1.05
    entry_decel_gain: float = 0.45
    exit_accel_boost: float = 0.18
    exit_steer_deflection_max: float = 0.35

    # Wide-line & Rollout Safety Filter (CBF on Distance Transform D(x,y))
    wide_line_enabled: bool = True
    wide_line_max_shift_ratio: float = 0.32
    rollout_safety_enabled: bool = True
    cbf_safety_margin_m: float = 0.012
    cbf_horizon_s: float = 0.28
    rollout_num_candidates: int = 11
    apex_bias_ratio: float = 0.0
    apex_curvature_threshold: float = 0.18
    apex_hairpin_curvature_cutoff: float = 0.45

    # Latency compensation & 4-stage recovery
    hw_base_latency_s: float = 0.155
    live_transport_latency_s: float = 0.168
    lost_line_frames_threshold: int = 4
    lost_line_crawl_speed_pct: float = 21.0
    min_confidence_threshold: float = 0.22
    recovery_max_heading_deg: float = 85.0
    loop_stall_timeout_s: float = 2.5


@dataclass
class TunerConfig:
    """Safe cross-run / cross-lap optimizer configuration."""

    enabled: bool = True
    learned_params_path: str = "config/learned_params.json"
    min_speed_multiplier_bound: float = 0.82
    max_speed_multiplier_bound: float = 1.18


@dataclass
class SystemConfig:
    """Complete validated configuration root."""

    network: NetworkConfig = field(default_factory=NetworkConfig)
    vehicle: VehicleSpec = field(default_factory=VehicleSpec)
    camera: CameraSpec = field(default_factory=CameraSpec)
    calibration: HardwareCalibration = field(default_factory=HardwareCalibration)
    vision: VisionConfig = field(default_factory=VisionConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    tuner: TunerConfig = field(default_factory=TunerConfig)


def _tuple3(val: Any, default: tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return (int(val[0]), int(val[1]), int(val[2]))
    return default


def load_system_config(
    control_path: str | Path = "config/control.yaml",
    hardware_path: str | Path = "config/hardware.yaml",
) -> SystemConfig:
    """Load unified SystemConfig from YAML files with safe defaults."""
    cfg = SystemConfig()
    raw_ctrl: dict[str, Any] = {}
    raw_hw: dict[str, Any] = {}

    p_ctrl = Path(control_path)
    if p_ctrl.exists():
        raw_ctrl = yaml.safe_load(p_ctrl.read_text(encoding="utf-8")) or {}
    p_hw = Path(hardware_path)
    if p_hw.exists():
        raw_hw = yaml.safe_load(p_hw.read_text(encoding="utf-8")) or {}

    # Network (control.yaml overrides hardware.yaml)
    hw_net = raw_hw.get("tech_fpv_car", {}) or {}
    cfg.network = NetworkConfig(
        car_ip=str(raw_ctrl.get("car_ip", hw_net.get("ip", cfg.network.car_ip))),
        control_port=int(raw_ctrl.get("control_port", hw_net.get("udp_port", cfg.network.control_port))),
        rtsp_url=str(raw_ctrl.get("rtsp_url", hw_net.get("rtsp_url", cfg.network.rtsp_url))),
        heartbeat_hz=float(hw_net.get("heartbeat_hz", cfg.network.heartbeat_hz)),
        car_throttle_max_delta=int(raw_ctrl.get("car_throttle_max_delta", cfg.network.car_throttle_max_delta)),
        stale_frame_ms=float(raw_ctrl.get("stale_frame_ms", hw_net.get("stale_frame_ms", cfg.network.stale_frame_ms))),
    )

    # Vehicle
    veh = {**(raw_hw.get("vehicle", {}) or {}), **(raw_ctrl.get("vehicle", {}) or {})}
    cfg.vehicle = VehicleSpec(
        scale=str(veh.get("scale", cfg.vehicle.scale)),
        wheelbase_m=float(veh.get("wheelbase_m", cfg.vehicle.wheelbase_m)),
        car_width_m=float(veh.get("car_width_m", cfg.vehicle.car_width_m)),
        track_width_front_m=float(veh.get("track_width_front_m", cfg.vehicle.track_width_front_m)),
        track_width_rear_m=float(veh.get("track_width_rear_m", cfg.vehicle.track_width_rear_m)),
        max_steer_deg=float(veh.get("max_steer_deg", cfg.vehicle.max_steer_deg)),
        track_width_m=float(veh.get("track_width_m", cfg.vehicle.track_width_m)),
        max_speed_mps=float(veh.get("max_speed_mps", cfg.vehicle.max_speed_mps)),
    )

    # Camera
    cam = {**(raw_hw.get("camera", {}) or {}), **(raw_ctrl.get("camera", {}) or {})}
    cfg.camera = CameraSpec(
        ref_width=int(cam.get("ref_width", cfg.camera.ref_width)),
        ref_height=int(cam.get("ref_height", cfg.camera.ref_height)),
        fps=float(cam.get("fps", cfg.camera.fps)),
        height_m=float(cam.get("height_m", veh.get("camera_height_m", cfg.camera.height_m))),
        x_from_rear_m=float(cam.get("x_from_rear_m", veh.get("camera_x_from_rear_m", cfg.camera.x_from_rear_m))),
        pitch_deg=float(cam.get("pitch_deg", cfg.camera.pitch_deg)),
        horizon_ratio=float(cam.get("horizon_ratio", cfg.camera.horizon_ratio)),
        focal_px_ref=float(cam.get("focal_px_ref", cfg.camera.focal_px_ref)),
        barrel_k1=float(cam.get("barrel_k1", cfg.camera.barrel_k1)),
        roi_top_ratio=float(cam.get("roi_top_ratio", cfg.camera.roi_top_ratio)),
        purple_led_bottom_ratio=float(cam.get("purple_led_bottom_ratio", cfg.camera.purple_led_bottom_ratio)),
    )

    # Hardware calibration
    cal = raw_ctrl.get("hardware_calibration", {}) or {}
    cfg.calibration = HardwareCalibration(
        steering_trim_pct=float(cal.get("steering_trim_pct", cfg.calibration.steering_trim_pct)),
        left_steer_scale=float(cal.get("left_steer_scale", cfg.calibration.left_steer_scale)),
        right_steer_scale=float(cal.get("right_steer_scale", cfg.calibration.right_steer_scale)),
        inverse_servo_deadband_pct=float(cal.get("inverse_servo_deadband_pct", cfg.calibration.inverse_servo_deadband_pct)),
        speed_scale=float(cal.get("speed_scale", cfg.calibration.speed_scale)),
        min_move_speed_pct=float(cal.get("min_move_speed_pct", cfg.calibration.min_move_speed_pct)),
        breakaway_kick_pct=float(cal.get("breakaway_kick_pct", cfg.calibration.breakaway_kick_pct)),
        breakaway_kick_ms=float(cal.get("breakaway_kick_ms", cfg.calibration.breakaway_kick_ms)),
        camera_center_offset_px=float(cal.get("camera_center_offset_px", cfg.calibration.camera_center_offset_px)),
        auto_trim_enabled=bool(cal.get("auto_trim_enabled", cfg.calibration.auto_trim_enabled)),
    )

    # Vision
    vis = raw_ctrl.get("vision", {}) or {}
    cfg.vision = VisionConfig(
        roi_bottom_ratio=float(vis.get("roi_bottom_ratio", cfg.vision.roi_bottom_ratio)),
        bev_width=int(vis.get("bev_width", cfg.vision.bev_width)),
        bev_height=int(vis.get("bev_height", cfg.vision.bev_height)),
        bev_px_per_m=float(vis.get("bev_px_per_m", cfg.vision.bev_px_per_m)),
        bev_z_min_m=float(vis.get("bev_z_min_m", cfg.vision.bev_z_min_m)),
        polarity_mode=str(vis.get("polarity_mode", cfg.vision.polarity_mode)).lower(),
        min_contrast_delta=float(vis.get("min_contrast_delta", cfg.vision.min_contrast_delta)),
        white_min_threshold=float(vis.get("white_min_threshold", cfg.vision.white_min_threshold)),
        max_lateral_jump_m=float(vis.get("max_lateral_jump_m", cfg.vision.max_lateral_jump_m)),
        purple_led_bottom_ratio=float(vis.get("purple_led_bottom_ratio", cfg.vision.purple_led_bottom_ratio)),
        min_lane_pixels=int(vis.get("min_lane_pixels", cfg.vision.min_lane_pixels)),
        centerline_ema_alpha=float(vis.get("centerline_ema_alpha", cfg.vision.centerline_ema_alpha)),
        on_track_min_score=float(vis.get("on_track_min_score", cfg.vision.on_track_min_score)),
        red_hsv_low_1=_tuple3(vis.get("red_hsv_low_1"), cfg.vision.red_hsv_low_1),
        red_hsv_high_1=_tuple3(vis.get("red_hsv_high_1"), cfg.vision.red_hsv_high_1),
        red_hsv_low_2=_tuple3(vis.get("red_hsv_low_2"), cfg.vision.red_hsv_low_2),
        red_hsv_high_2=_tuple3(vis.get("red_hsv_high_2"), cfg.vision.red_hsv_high_2),
        overlay_path_color=_tuple3(vis.get("overlay_path_color"), cfg.vision.overlay_path_color),
        overlay_text_color=_tuple3(vis.get("overlay_text_color"), cfg.vision.overlay_text_color),
    )

    # Control (supports both flat `control:` and legacy `pure_pursuit:` / `pid:` sub-blocks)
    ctrl = raw_ctrl.get("control", {}) or {}
    pp = raw_ctrl.get("pure_pursuit", {}) or {}
    pid = raw_ctrl.get("pid", {}) or {}
    cfg.control = ControlConfig(
        lookahead_min_m=float(ctrl.get("lookahead_min_m", pp.get("lookahead_min_m", cfg.control.lookahead_min_m))),
        lookahead_max_m=float(ctrl.get("lookahead_max_m", pp.get("lookahead_max_m", cfg.control.lookahead_max_m))),
        lookahead_speed_gain=float(ctrl.get("lookahead_speed_gain", pp.get("lookahead_speed_gain", cfg.control.lookahead_speed_gain))),
        stanley_kp=float(ctrl.get("stanley_kp", pid.get("kp", cfg.control.stanley_kp))),
        heading_weight=float(ctrl.get("heading_weight", cfg.control.heading_weight)),
        pp_weight=float(ctrl.get("pp_weight", cfg.control.pp_weight)),
        kd=float(ctrl.get("kd", pid.get("kd", cfg.control.kd))),
        ki=float(ctrl.get("ki", pid.get("ki", cfg.control.ki))),
        integral_limit=float(ctrl.get("integral_limit", pid.get("integral_limit", cfg.control.integral_limit))),
        steering_gain=float(ctrl.get("steering_gain", cfg.control.steering_gain)),
        steering_expo=float(ctrl.get("steering_expo", cfg.control.steering_expo)),
        steering_deadzone=float(ctrl.get("steering_deadzone", cfg.control.steering_deadzone)),
        steering_ema_alpha=float(ctrl.get("steering_ema_alpha", cfg.control.steering_ema_alpha)),
        steering_slew_rate_per_sec=float(ctrl.get("steering_slew_rate_per_sec", cfg.control.steering_slew_rate_per_sec)),
        straight_deadband_curvature=float(ctrl.get("straight_deadband_curvature", cfg.control.straight_deadband_curvature)),
        straight_deadband_steer=float(ctrl.get("straight_deadband_steer", cfg.control.straight_deadband_steer)),
        max_speed_cap_pct=float(ctrl.get("max_speed_cap_pct", cfg.control.max_speed_cap_pct)),
        min_speed_pct=float(ctrl.get("min_speed_pct", cfg.control.min_speed_pct)),
        cornering_min_speed_pct=float(ctrl.get("cornering_min_speed_pct", cfg.control.cornering_min_speed_pct)),
        speed_ema_alpha=float(ctrl.get("speed_ema_alpha", cfg.control.speed_ema_alpha)),
        max_lateral_accel_mps2=float(ctrl.get("max_lateral_accel_mps2", cfg.control.max_lateral_accel_mps2)),
        coast_decel_mps2=float(ctrl.get("coast_decel_mps2", cfg.control.coast_decel_mps2)),
        curvature_speed_gain=float(ctrl.get("curvature_speed_gain", cfg.control.curvature_speed_gain)),
        entry_decel_gain=float(ctrl.get("entry_decel_gain", cfg.control.entry_decel_gain)),
        exit_accel_boost=float(ctrl.get("exit_accel_boost", cfg.control.exit_accel_boost)),
        exit_steer_deflection_max=float(ctrl.get("exit_steer_deflection_max", cfg.control.exit_steer_deflection_max)),
        wide_line_enabled=bool(ctrl.get("wide_line_enabled", cfg.control.wide_line_enabled)),
        wide_line_max_shift_ratio=float(ctrl.get("wide_line_max_shift_ratio", cfg.control.wide_line_max_shift_ratio)),
        rollout_safety_enabled=bool(ctrl.get("rollout_safety_enabled", cfg.control.rollout_safety_enabled)),
        cbf_safety_margin_m=float(ctrl.get("cbf_safety_margin_m", cfg.control.cbf_safety_margin_m)),
        cbf_horizon_s=float(ctrl.get("cbf_horizon_s", cfg.control.cbf_horizon_s)),
        rollout_num_candidates=int(ctrl.get("rollout_num_candidates", cfg.control.rollout_num_candidates)),
        apex_bias_ratio=float(ctrl.get("apex_bias_ratio", cfg.control.apex_bias_ratio)),
        apex_curvature_threshold=float(ctrl.get("apex_curvature_threshold", cfg.control.apex_curvature_threshold)),
        apex_hairpin_curvature_cutoff=float(ctrl.get("apex_hairpin_curvature_cutoff", cfg.control.apex_hairpin_curvature_cutoff)),
        hw_base_latency_s=float(ctrl.get("hw_base_latency_s", cfg.control.hw_base_latency_s)),
        live_transport_latency_s=float(ctrl.get("live_transport_latency_s", cfg.control.live_transport_latency_s)),
        lost_line_frames_threshold=int(ctrl.get("lost_line_frames_threshold", cfg.control.lost_line_frames_threshold)),
        lost_line_crawl_speed_pct=float(ctrl.get("lost_line_crawl_speed_pct", cfg.control.lost_line_crawl_speed_pct)),
        min_confidence_threshold=float(ctrl.get("min_confidence_threshold", cfg.control.min_confidence_threshold)),
        recovery_max_heading_deg=float(ctrl.get("recovery_max_heading_deg", cfg.control.recovery_max_heading_deg)),
        loop_stall_timeout_s=float(ctrl.get("loop_stall_timeout_s", cfg.control.loop_stall_timeout_s)),
    )

    # Tuner
    tun = raw_ctrl.get("online_tuner", {}) or {}
    cfg.tuner = TunerConfig(
        enabled=bool(tun.get("enabled", cfg.tuner.enabled)),
        learned_params_path=str(tun.get("learned_params_path", cfg.tuner.learned_params_path)),
        min_speed_multiplier_bound=float(tun.get("min_speed_multiplier_bound", cfg.tuner.min_speed_multiplier_bound)),
        max_speed_multiplier_bound=float(tun.get("max_speed_multiplier_bound", cfg.tuner.max_speed_multiplier_bound)),
    )
    return cfg


def save_hardware_calibration(
    cal: HardwareCalibration | dict[str, Any],
    control_path: str | Path = "config/control.yaml",
) -> None:
    """Persist only the hardware_calibration section without clobbering other fields."""
    p = Path(control_path)
    raw: dict[str, Any] = {}
    if p.exists():
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    defaults = asdict(HardwareCalibration())
    d = {**defaults, **(cal if isinstance(cal, dict) else asdict(cal))}
    raw["hardware_calibration"] = {
        "steering_trim_pct": round(float(d["steering_trim_pct"]), 2),
        "left_steer_scale": round(float(d["left_steer_scale"]), 3),
        "right_steer_scale": round(float(d["right_steer_scale"]), 3),
        "inverse_servo_deadband_pct": round(float(d["inverse_servo_deadband_pct"]), 2),
        "speed_scale": round(float(d["speed_scale"]), 3),
        "min_move_speed_pct": round(float(d["min_move_speed_pct"]), 1),
        "breakaway_kick_pct": round(float(d["breakaway_kick_pct"]), 1),
        "breakaway_kick_ms": round(float(d["breakaway_kick_ms"]), 1),
        "camera_center_offset_px": round(float(d["camera_center_offset_px"]), 1),
        "auto_trim_enabled": bool(d["auto_trim_enabled"]),
    }
    p.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
