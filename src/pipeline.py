"""End-to-end autonomous racing pipeline connecting FrameSource, Vision, Unified Control, HAL, Learner, and Logging."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import threading
import time
from typing import Any
import cv2
import numpy as np
import yaml

from src.core.config import load_system_config, save_hardware_calibration
from src.control.hybrid_ctrl import (
    ControlCommand,
    HybridController,
    apply_steering_expo,
    slew_rate_limit,
)
from src.control.online_tuner import OnlineTuner
from src.hal.car_driver import MockCarDriver, SimCarDriver, VehicleInterface
from src.hardware.tech_fpv_car import TechFPVCarDriver, is_on_ac_power
from src.logging.race_recorder import RaceRecorder
from src.sim.fpv_simulator import FPVSimulator
from src.vision.lane_tracker import LaneTracker
from src.vision.sample_generator import ensure_sample_video


class FrameSource(ABC):
    """Unified frame source interface."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal source frame rate."""

    @abstractmethod
    def read(self) -> np.ndarray:
        """Return the next BGR frame."""

    def close(self) -> None:
        """Release underlying resources."""


class FPVSimulatorSource(FrameSource):
    """FrameSource backed by the 2.5D FPVSimulator."""

    def __init__(self, simulator: FPVSimulator, fps: float = 30.0) -> None:
        self.simulator = simulator
        self._fps = fps

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> np.ndarray:
        return self.simulator.render_fpv_frame()


class VideoFileSource(FrameSource):
    """FrameSource reading and looping an MP4/AVI file."""

    def __init__(self, video_path: str | Path) -> None:
        self.video_path = Path(video_path)
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {self.video_path}")
        raw_fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self._fps = raw_fps if 5.0 <= raw_fps <= 120.0 else 30.0

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> np.ndarray:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return np.zeros((478, 848, 3), dtype=np.uint8)
        return frame

    def close(self) -> None:
        self._cap.release()


class TechFPVFrameSource(FrameSource):
    """FrameSource backed by TechFPVCarDriver's zero-queue 25 FPS RTSP stream."""

    def __init__(self, car_driver: TechFPVCarDriver, fps: float = 25.0) -> None:
        self.car_driver = car_driver
        self._fps = fps

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> np.ndarray:
        return self.car_driver.get_latest_frame()


@dataclass
class TelemetrySnapshot:
    """Thread-safe telemetry snapshot exposed to REST & WebSocket clients."""

    mode: str = "simulator"
    drive_mode: str = "autonomous"
    running: bool = False
    emergency_stopped: bool = False
    wheel_pct: float = 50.0
    speed_pct: float = 0.0
    confidence: float = 0.0
    lateral_error: float = 0.0
    curvature: float = 0.0
    recovering: bool = False
    cbf_active: bool = False
    recovery_stage: int = 0
    left_curb_clearance: float = 1.0
    right_curb_clearance: float = 1.0
    on_track_score: float = 1.0
    curb_violations: int = 0
    lap_count: int = 0
    lap_progress: float = 0.0
    race_elapsed_s: float = 0.0
    layout: str = "official_mat"
    surface_theme: str = "asphalt"
    real_car_stress: bool = False
    show_bev_pip: bool = False
    video_name: str = ""
    fps: float = 0.0
    process_time_ms: float = 0.0
    loop_to_udp_ms: float = 0.0
    est_total_latency_ms: float = 0.0
    ac_power: bool | None = None
    frame_count: int = 0
    tuner: dict[str, Any] | None = None


class RacingPipeline:
    """Thread-safe closed-loop autonomous racing pipeline (Unified Stanley + Smith Predictor + CBF)."""

    def __init__(
        self,
        sample_dir: str | Path = "data/sample_videos",
        output_dir: str | Path = "outputs/latest_run",
        control_config: str | Path = "config/control.yaml",
        hardware_config: str | Path = "config/hardware.yaml",
    ) -> None:
        self.sample_dir = Path(sample_dir)
        self.output_dir = Path(output_dir)
        self.control_config = Path(control_config)
        self.hardware_config = Path(hardware_config)

        self.simulator = FPVSimulator(layout="official_mat")
        self.tracker = LaneTracker(config_path=self.control_config)
        self.controller = HybridController(config_path=self.control_config)
        self.tuner = OnlineTuner(config_path=self.control_config, context_key="sim_official_mat")
        self.recorder = RaceRecorder(output_dir=self.output_dir, fps=30.0)

        self._stale_frame_ms: float = 150.0
        self._hw_cal: dict[str, Any] = self._load_hw_calibration()
        self.tracker.update_calibration(camera_center_offset_px=self._hw_cal["camera_center_offset_px"])
        self._straight_steer_samples: list[float] = []
        self._auto_trim_tick: int = 0

        self._lock = threading.RLock()
        self._mode: str = "simulator"
        self._drive_mode: str = "autonomous"
        self._show_bev_pip: bool = False
        self._manual_wheel_norm: float = 0.0
        self._manual_throttle_norm: float = 0.0
        self._manual_steer_smoothed: float = 0.0
        self._manual_throttle_smoothed: float = 0.0
        self._video_name: str = ensure_sample_video(self.sample_dir).name
        self._source: FrameSource = FPVSimulatorSource(self.simulator)
        self._driver: VehicleInterface = SimCarDriver(self.simulator)

        self._apply_vehicle_profile_for_mode("simulator")

        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_overlay_jpeg: bytes = b""
        self._latest_minimap_jpeg: bytes = b""
        self._jpeg_lock = threading.Lock()
        self._overlay_seq: int = 0
        self._overlay_event = threading.Event()
        self._ws_listeners: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._last_live_frame_seq: int = -1
        self._last_step_ts: float = 0.0
        self._last_steer_norm: float = 0.0
        self._last_speed_mps: float = 0.0
        self._race_start_ts: float | None = None
        self._race_elapsed_s: float = 0.0
        self._live_lap_count: int = 0
        self._last_checkered_ts: float = 0.0
        self._lap_start_ts: float = time.perf_counter()

        self._telemetry = TelemetrySnapshot(
            mode=self._mode,
            layout=self.simulator.layout,
            surface_theme=self.simulator.surface_theme,
            real_car_stress=self.simulator.real_car_stress,
            show_bev_pip=self._show_bev_pip,
            video_name=self._video_name,
            ac_power=is_on_ac_power(),
            tuner=self.tuner.get_status(),
        )

        # Online learner accumulators
        self._cur_arm_idx = self.tuner.current_arm_idx
        self._sync_controller_from_tuner()
        self._last_lap_seen = 0
        self._last_respawn_seen = 0
        self._lap_lat_errs: list[float] = []
        self._lap_speeds: list[float] = []
        self._lap_off_track = 0
        self._lap_curb_hits = 0
        self._lap_frames = 0
        self._seg_lat_errs: list[float] = []
        self._seg_steers: list[float] = []
        self._seg_speeds: list[float] = []
        self._seg_off_track = 0
        self._seg_curb_hits = 0
        self._seg_frames = 0
        self._segment_window_frames = 45
        self._run_lat_errs: list[float] = []
        self._run_steers: list[float] = []
        self._run_speeds: list[float] = []
        self._run_detected: int = 0
        self._run_recovering: int = 0
        self._run_curb_hits: int = 0
        self._run_frames: int = 0
        self._fps_ema = 30.0

        self._render_idle_preview()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _apply_vehicle_profile_for_mode(self, mode: str) -> None:
        """Align physical 1:64 bicycle model parameters across Live Car and Digital Twin Simulator."""
        if mode == "simulator":
            tw = self.simulator.track_width_m
            self.tracker.set_vehicle_profile(
                wheelbase_m=self.simulator.wheelbase_m,
                max_steer_rad=self.simulator.max_steer_rad,
                track_width_m=tw,
            )
            self.controller.set_vehicle_profile(
                wheelbase_m=self.simulator.wheelbase_m,
                max_steer_deg=math.degrees(self.simulator.max_steer_rad),
                max_speed_mps=self.simulator.max_speed_mps,
                car_width_m=self.simulator.car_width_m,
                track_width_m=tw,
            )
            self.controller.set_transport_latency(
                self.simulator.domain.latency_s if self.simulator.real_car_stress else 0.0
            )
        else:
            # Verified S13b 1:64 Tech FPV Car geometry (Single Source of Truth!)
            sys_cfg = load_system_config(control_path=self.control_config, hardware_path=self.hardware_config)
            veh = sys_cfg.vehicle
            self.tracker.set_vehicle_profile(
                wheelbase_m=veh.wheelbase_m,
                max_steer_rad=veh.max_steer_rad,
                track_width_m=veh.track_width_m,
            )
            self.controller.set_vehicle_profile(
                wheelbase_m=veh.wheelbase_m,
                max_steer_deg=veh.max_steer_deg,
                max_speed_mps=veh.max_speed_mps,
                car_width_m=veh.car_width_m,
                track_width_m=veh.track_width_m,
            )
            self.controller.set_transport_latency(self.controller.live_transport_latency_s if mode == "live" else 0.0)

    def _sync_controller_from_tuner(self) -> None:
        if self.tuner.total_pulls == 0:
            self._cur_arm_idx, cur_arm = self.tuner.select_arm()
            self.controller.update_params(
                speed_multiplier=cur_arm.speed_multiplier,
                lookahead_offset_m=cur_arm.lookahead_offset_m,
            )
        else:
            self._cur_arm_idx = self.tuner.current_arm_idx
            self.controller.update_params(
                speed_multiplier=self.tuner.live_speed_multiplier,
                lookahead_offset_m=self.tuner.live_lookahead_offset_m,
            )
        if self.tuner.best_run_params:
            self.controller.update_params(
                steering_gain=self.tuner.best_run_params.get("steering_gain"),
                max_speed_cap_pct=self.tuner.best_run_params.get("max_speed_cap_pct"),
                max_lateral_accel_mps2=self.tuner.best_run_params.get("max_lateral_accel_mps2"),
            )
            if "live_transport_latency_s" in self.tuner.best_run_params and self._mode == "live":
                self.controller.live_transport_latency_s = float(self.tuner.best_run_params["live_transport_latency_s"])

    def list_sample_videos(self) -> list[str]:
        """Return sorted list of available sample video filenames."""
        ensure_sample_video(self.sample_dir)
        files = sorted(list(self.sample_dir.glob("*.mp4")) + list(self.sample_dir.glob("*.avi")))
        return [f.name for f in files]

    @staticmethod
    def _encode_jpeg(frame: np.ndarray, quality: int = 58, max_width: int = 640) -> bytes:
        h, w = frame.shape[:2]
        if max_width > 0 and w > max_width:
            new_h = max(1, int(round(h * (max_width / float(w)))))
            frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    def add_overlay_listener(self, loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
        """Register an asyncio.Event woken immediately when a new overlay JPEG is published."""
        with self._jpeg_lock:
            self._ws_listeners.append((loop, event))

    def remove_overlay_listener(self, event: asyncio.Event) -> None:
        with self._jpeg_lock:
            self._ws_listeners = [(lp, ev) for lp, ev in self._ws_listeners if ev is not event]

    def _publish_overlay_jpeg(self, overlay: np.ndarray) -> None:
        jpg = self._encode_jpeg(overlay, quality=58, max_width=640)
        if jpg:
            with self._jpeg_lock:
                self._latest_overlay_jpeg = jpg
                self._overlay_seq += 1
                listeners = list(self._ws_listeners)
            self._overlay_event.set()
            for lp, ev in listeners:
                if not lp.is_closed():
                    try:
                        lp.call_soon_threadsafe(ev.set)
                    except RuntimeError:
                        pass

    def _render_idle_preview(self) -> None:
        frame = self._source.read()
        lane = self.tracker.process_frame(frame, render_bev_pip=self._show_bev_pip)
        overlay = self.tracker.draw_overlay(frame, lane, 50.0, 0.0, show_bev_pip=self._show_bev_pip)
        self._publish_overlay_jpeg(overlay)
        if self._mode == "simulator":
            mini = self._encode_jpeg(self.simulator.render_minimap(), quality=65, max_width=350)
        else:
            mini = self._encode_jpeg(self._make_minimap_placeholder(), quality=65, max_width=350)
        with self._jpeg_lock:
            self._latest_minimap_jpeg = mini

    def _make_minimap_placeholder(self) -> np.ndarray:
        img = np.zeros((250, 350, 3), dtype=np.uint8)
        img[:, :] = (242, 247, 250)
        cv2.putText(img, f"Mode: {self._mode.upper()}", (85, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 65, 75), 2, cv2.LINE_AA)
        cv2.putText(img, "Mini-map active in Simulator", (58, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (110, 115, 125), 1, cv2.LINE_AA)
        return img

    def set_mode(self, mode: str, video_name: str | None = None, layout: str | None = None) -> None:
        """Switch between `simulator`, `video`, and `live` modes cleanly."""
        mode = mode.lower()
        if mode not in ("simulator", "video", "live"):
            raise ValueError(f"Unsupported mode: {mode}")

        with self._lock:
            self._source.close()
            self._driver.close()
            self.recorder.stop()
            self.tracker.reset()
            self.controller.reset()

            self._mode = mode
            if layout and layout in FPVSimulator.available_layouts():
                self.simulator.set_layout(layout)

            if mode == "simulator":
                self.simulator.reset()
                self._source = FPVSimulatorSource(self.simulator)
                self._driver = SimCarDriver(self.simulator)
                self.tuner.set_context(f"sim_{self.simulator.layout}_{self.simulator.surface_theme}")
            elif mode == "video":
                self._drive_mode = "autonomous"
                self._manual_wheel_norm = 0.0
                self._manual_throttle_norm = 0.0
                self._manual_steer_smoothed = 0.0
                self._manual_throttle_smoothed = 0.0
                self._telemetry.drive_mode = "autonomous"
                if video_name:
                    candidate = self.sample_dir / video_name
                    if candidate.exists():
                        self._video_name = candidate.name
                target_video = self.sample_dir / self._video_name
                if not target_video.exists():
                    target_video = ensure_sample_video(self.sample_dir)
                    self._video_name = target_video.name
                self._source = VideoFileSource(target_video)
                self._driver = MockCarDriver()
                self.tuner.set_context("video_replay")
            else:
                car_driver = TechFPVCarDriver(config_path=self.control_config, auto_start=True)
                car_driver.update_calibration(
                    steering_trim_pct=self._hw_cal["steering_trim_pct"],
                    left_steer_scale=self._hw_cal["left_steer_scale"],
                    right_steer_scale=self._hw_cal["right_steer_scale"],
                    inverse_servo_deadband_pct=self._hw_cal["inverse_servo_deadband_pct"],
                    speed_scale=self._hw_cal["speed_scale"],
                    min_move_speed_pct=self._hw_cal["min_move_speed_pct"],
                    breakaway_kick_pct=self._hw_cal["breakaway_kick_pct"],
                    breakaway_kick_ms=self._hw_cal["breakaway_kick_ms"],
                )
                self._driver = car_driver
                self._source = TechFPVFrameSource(car_driver, fps=25.0)
                self.tuner.set_context("live_car")

            self._apply_vehicle_profile_for_mode(mode)
            self._sync_controller_from_tuner()
            self.recorder.fps = self._source.fps
            self._clear_run_accumulators()
            self._telemetry.mode = self._mode
            self._telemetry.layout = self.simulator.layout
            self._telemetry.surface_theme = self.simulator.surface_theme
            self._telemetry.real_car_stress = self.simulator.real_car_stress
            self._telemetry.video_name = self._video_name
            self._telemetry.frame_count = 0
            self._telemetry.tuner = self.tuner.get_status()
            self._render_idle_preview()

    def _clear_run_accumulators(self) -> None:
        self._last_lap_seen = 0
        self._last_respawn_seen = 0
        self._live_lap_count = 0
        self._race_start_ts = None
        self._race_elapsed_s = 0.0
        self._last_step_ts = 0.0
        self._last_steer_norm = 0.0
        self._last_speed_mps = 0.0
        self._last_live_frame_seq = -1
        self._lap_lat_errs.clear()
        self._lap_speeds.clear()
        self._lap_off_track = 0
        self._lap_curb_hits = 0
        self._lap_frames = 0
        self._seg_lat_errs.clear()
        self._seg_steers.clear()
        self._seg_speeds.clear()
        self._seg_off_track = 0
        self._seg_curb_hits = 0
        self._seg_frames = 0
        self._run_lat_errs.clear()
        self._run_steers.clear()
        self._run_speeds.clear()
        self._run_detected = 0
        self._run_recovering = 0
        self._run_curb_hits = 0
        self._run_frames = 0

    def _load_hw_calibration(self) -> dict[str, Any]:
        cal: dict[str, Any] = {
            "steering_trim_pct": -2.0,
            "left_steer_scale": 1.0,
            "right_steer_scale": 1.0,
            "inverse_servo_deadband_pct": 1.5,
            "speed_scale": 1.0,
            "min_move_speed_pct": 20.0,
            "breakaway_kick_pct": 32.0,
            "breakaway_kick_ms": 85.0,
            "camera_center_offset_px": 0.0,
            "auto_trim_enabled": True,
        }
        if self.control_config.exists():
            try:
                cfg = yaml.safe_load(self.control_config.read_text(encoding="utf-8")) or {}
                self._stale_frame_ms = float(cfg.get("stale_frame_ms", 150.0))
                hw = cfg.get("hardware_calibration", {}) or {}
                cal["steering_trim_pct"] = float(np.clip(float(hw.get("steering_trim_pct", cal["steering_trim_pct"])), -20.0, 20.0))
                cal["left_steer_scale"] = float(np.clip(float(hw.get("left_steer_scale", 1.0)), 0.5, 1.5))
                cal["right_steer_scale"] = float(np.clip(float(hw.get("right_steer_scale", 1.0)), 0.5, 1.5))
                cal["inverse_servo_deadband_pct"] = float(np.clip(float(hw.get("inverse_servo_deadband_pct", 1.5)), 0.0, 8.0))
                cal["speed_scale"] = float(np.clip(float(hw.get("speed_scale", 1.0)), 0.5, 1.5))
                cal["min_move_speed_pct"] = float(np.clip(float(hw.get("min_move_speed_pct", 20.0)), 0.0, 35.0))
                cal["breakaway_kick_pct"] = float(np.clip(float(hw.get("breakaway_kick_pct", 32.0)), 0.0, 50.0))
                cal["breakaway_kick_ms"] = float(np.clip(float(hw.get("breakaway_kick_ms", 85.0)), 0.0, 250.0))
                cal["camera_center_offset_px"] = float(np.clip(float(hw.get("camera_center_offset_px", 0.0)), -45.0, 45.0))
                cal["auto_trim_enabled"] = bool(hw.get("auto_trim_enabled", True))
            except Exception:
                pass
        return cal

    def _save_hw_calibration(self) -> None:
        try:
            save_hardware_calibration(
                {
                    "steering_trim_pct": round(float(self._hw_cal["steering_trim_pct"]), 2),
                    "left_steer_scale": round(float(self._hw_cal["left_steer_scale"]), 3),
                    "right_steer_scale": round(float(self._hw_cal["right_steer_scale"]), 3),
                    "inverse_servo_deadband_pct": round(float(self._hw_cal["inverse_servo_deadband_pct"]), 2),
                    "speed_scale": round(float(self._hw_cal["speed_scale"]), 3),
                    "min_move_speed_pct": round(float(self._hw_cal["min_move_speed_pct"]), 1),
                    "breakaway_kick_pct": round(float(self._hw_cal["breakaway_kick_pct"]), 1),
                    "breakaway_kick_ms": round(float(self._hw_cal["breakaway_kick_ms"]), 1),
                    "camera_center_offset_px": round(float(self._hw_cal["camera_center_offset_px"]), 1),
                    "auto_trim_enabled": bool(self._hw_cal["auto_trim_enabled"]),
                },
                control_path=self.control_config,
            )
        except Exception:
            pass

    def trigger_auto_trim(self) -> float:
        """Compute and apply steady-state steering trim from straightaway samples (unified ±20% range)."""
        with self._lock:
            if len(self._straight_steer_samples) >= 5:
                mean_steer_norm = float(np.mean(self._straight_steer_samples))
                delta_pct = float(np.clip(mean_steer_norm * 50.0 * 0.65, -5.0, 5.0))
                self._hw_cal["steering_trim_pct"] = float(np.clip(self._hw_cal["steering_trim_pct"] + delta_pct, -20.0, 20.0))
                self._straight_steer_samples.clear()
                if isinstance(self._driver, TechFPVCarDriver):
                    self._driver.update_calibration(steering_trim_pct=self._hw_cal["steering_trim_pct"])
                self._save_hw_calibration()
            return round(float(self._hw_cal["steering_trim_pct"]), 2)

    def mark_manual_lap(self) -> int:
        """Manually mark a completed lap in Live Car mode to trigger cross-lap learning."""
        with self._lock:
            if self._mode == "live":
                self._live_lap_count += 1
                self._finalize_run_learning(lap_time_s=time.perf_counter() - self._lap_start_ts)
                self._lap_start_ts = time.perf_counter()
                return self._live_lap_count
            return self.simulator.lap_count

    def update_params(
        self,
        max_speed_cap_pct: float | None = None,
        steering_gain: float | None = None,
        steering_expo: float | None = None,
        layout: str | None = None,
        surface_theme: str | None = None,
        real_car_stress: bool | None = None,
        show_bev_pip: bool | None = None,
        video_name: str | None = None,
        steering_trim_pct: float | None = None,
        left_steer_scale: float | None = None,
        right_steer_scale: float | None = None,
        camera_center_offset_px: float | None = None,
        speed_scale: float | None = None,
        breakaway_kick_pct: float | None = None,
        live_transport_latency_s: float | None = None,
    ) -> None:
        """Update live tuning sliders, hardware calibration, simulator stress, or track/video."""
        with self._lock:
            self.controller.update_params(
                max_speed_cap_pct=max_speed_cap_pct,
                steering_gain=steering_gain,
                steering_expo=steering_expo,
            )
            if live_transport_latency_s is not None:
                self.controller.live_transport_latency_s = float(np.clip(live_transport_latency_s, 0.0, 0.30))
                if self._mode == "live":
                    self.controller.set_transport_latency(self.controller.live_transport_latency_s)

            if show_bev_pip is not None:
                self._show_bev_pip = bool(show_bev_pip)
                self._telemetry.show_bev_pip = self._show_bev_pip

            hw_changed = False
            if steering_trim_pct is not None:
                self._hw_cal["steering_trim_pct"] = float(np.clip(float(steering_trim_pct), -20.0, 20.0))
                hw_changed = True
            if left_steer_scale is not None:
                self._hw_cal["left_steer_scale"] = float(np.clip(float(left_steer_scale), 0.5, 1.5))
                hw_changed = True
            if right_steer_scale is not None:
                self._hw_cal["right_steer_scale"] = float(np.clip(float(right_steer_scale), 0.5, 1.5))
                hw_changed = True
            if speed_scale is not None:
                self._hw_cal["speed_scale"] = float(np.clip(float(speed_scale), 0.5, 1.5))
                hw_changed = True
            if breakaway_kick_pct is not None:
                self._hw_cal["breakaway_kick_pct"] = float(np.clip(float(breakaway_kick_pct), 0.0, 50.0))
                hw_changed = True
            if camera_center_offset_px is not None:
                self._hw_cal["camera_center_offset_px"] = float(np.clip(float(camera_center_offset_px), -45.0, 45.0))
                self.tracker.update_calibration(camera_center_offset_px=self._hw_cal["camera_center_offset_px"])
                hw_changed = True

            if hw_changed:
                if isinstance(self._driver, TechFPVCarDriver):
                    self._driver.update_calibration(
                        steering_trim_pct=self._hw_cal["steering_trim_pct"],
                        left_steer_scale=self._hw_cal["left_steer_scale"],
                        right_steer_scale=self._hw_cal["right_steer_scale"],
                        speed_scale=self._hw_cal["speed_scale"],
                        breakaway_kick_pct=self._hw_cal["breakaway_kick_pct"],
                    )
                self._save_hw_calibration()

            sim_changed = False
            if layout and layout != self.simulator.layout and layout in FPVSimulator.available_layouts():
                self.simulator.set_layout(layout)
                sim_changed = True
            if surface_theme and surface_theme in ("asphalt", "poster_board") and surface_theme != self.simulator.surface_theme:
                self.simulator.set_surface_theme(surface_theme)
                sim_changed = True
            if real_car_stress is not None and bool(real_car_stress) != self.simulator.real_car_stress:
                self.simulator.set_real_car_stress(bool(real_car_stress))
                sim_changed = True

            if sim_changed:
                self.tracker.reset()
                self.controller.reset()
                if self._mode == "simulator":
                    self._apply_vehicle_profile_for_mode("simulator")
                    self.tuner.set_context(f"sim_{self.simulator.layout}_{self.simulator.surface_theme}")
                self._telemetry.layout = self.simulator.layout
                self._telemetry.surface_theme = self.simulator.surface_theme
                self._telemetry.real_car_stress = self.simulator.real_car_stress
                if not self._running:
                    self._render_idle_preview()

            if video_name and video_name != self._video_name:
                self._video_name = video_name
                if self._mode == "video":
                    self.set_mode("video", video_name=video_name)

    def set_drive_mode(self, drive_mode: str) -> None:
        dm = drive_mode.lower()
        if dm not in ("autonomous", "manual"):
            raise ValueError(f"Unsupported drive_mode: {drive_mode}")
        with self._lock:
            if self._mode == "video":
                dm = "autonomous"
            self._drive_mode = dm
            self._manual_wheel_norm = 0.0
            self._manual_throttle_norm = 0.0
            self._manual_steer_smoothed = 0.0
            self._manual_throttle_smoothed = 0.0
            self._telemetry.drive_mode = dm

    def set_manual_input(self, wheel_norm: float, throttle_norm: float) -> None:
        immediate_cmd: tuple[float, float] | None = None
        driver_ref: TechFPVCarDriver | None = None
        with self._lock:
            self._manual_wheel_norm = float(np.clip(wheel_norm, -1.0, 1.0))
            self._manual_throttle_norm = float(np.clip(throttle_norm, 0.0, 1.0))
            if (
                self._mode == "live"
                and self._drive_mode == "manual"
                and self._running
                and not self._telemetry.emergency_stopped
                and isinstance(self._driver, TechFPVCarDriver)
            ):
                expo_steer = apply_steering_expo(
                    self._manual_wheel_norm * self.controller.steering_gain,
                    expo=self.controller.steering_expo,
                    deadzone=self.controller.steering_deadzone,
                )
                self._manual_steer_smoothed = expo_steer
                self._manual_throttle_smoothed = self._manual_throttle_norm
                wheel_pct = self.controller.steer_norm_to_pct(expo_steer)
                speed_pct = float(np.clip(self._manual_throttle_norm * self.controller.max_speed_cap_pct, 0.0, 100.0))
                immediate_cmd = (wheel_pct, speed_pct)
                driver_ref = self._driver
        if immediate_cmd is not None and driver_ref is not None:
            driver_ref.send_command(immediate_cmd[0], immediate_cmd[1])

    def start(self) -> None:
        with self._lock:
            was_running = self._running
            self.controller.reset()
            self.controller.set_emergency_stop(False)
            if self._mode == "live" and not was_running:
                # Always reset vision lock & run counters when starting a Live Car run so carrying
                # the car across a floor/desk during idle preview never locks onto the wrong surface!
                self.tracker.reset()
                self._clear_run_accumulators()
            self._telemetry.emergency_stopped = False
            self._running = True
            self._telemetry.running = True
            if self._race_start_ts is None:
                self._race_start_ts = time.perf_counter()
                self._lap_start_ts = self._race_start_ts
            if isinstance(self._driver, TechFPVCarDriver):
                self._driver.set_drive_enabled(True)
            if self._thread is None or not self._thread.is_alive():
                self._stop_event.clear()
                self._thread = threading.Thread(target=self._run_loop, daemon=True)
                self._thread.start()

    def _finalize_run_learning(self, lap_time_s: float | None = None) -> None:
        if not self.tuner.enabled or self._run_frames < 45 or self._drive_mode != "autonomous":
            return
        if self._mode not in ("live", "simulator"):
            return
        mean_err = float(np.mean(self._run_lat_errs)) if self._run_lat_errs else 0.0
        osc = float(np.mean(np.abs(np.diff(self._run_steers)))) if len(self._run_steers) > 1 else 0.0
        lock_ratio = self._run_detected / float(max(1, self._run_frames))
        rec_ratio = self._run_recovering / float(max(1, self._run_frames))
        mean_spd = float(np.mean(self._run_speeds)) if self._run_speeds else 0.0

        res = self.tuner.optimize_from_run(
            mean_abs_lateral_error=mean_err,
            steering_oscillation=osc,
            lane_lock_ratio=lock_ratio,
            recovery_ratio=rec_ratio,
            mean_speed_pct=mean_spd,
            current_steering_gain=self.controller.steering_gain,
            current_max_speed_cap_pct=self.controller.max_speed_cap_pct,
            current_latency_s=self.controller.live_transport_latency_s,
            current_a_lat_mps2=self.controller.max_lateral_accel_mps2,
            curb_violations=self._run_curb_hits,
            lap_time_s=lap_time_s,
            mode=self._mode,
        )
        self.controller.update_params(
            steering_gain=res["steering_gain"],
            max_speed_cap_pct=res["max_speed_cap_pct"],
            max_lateral_accel_mps2=res["max_lateral_accel_mps2"],
        )
        self.controller.live_transport_latency_s = res["live_transport_latency_s"]
        if self._mode == "live":
            self.controller.set_transport_latency(res["live_transport_latency_s"])
        self._telemetry.tuner = self.tuner.get_status()
        self._run_lat_errs.clear()
        self._run_steers.clear()
        self._run_speeds.clear()
        self._run_detected = 0
        self._run_recovering = 0
        self._run_curb_hits = 0
        self._run_frames = 0

    def pause(self) -> None:
        with self._lock:
            self._running = False
            self._telemetry.running = False
            self._telemetry.wheel_pct = 50.0
            self._telemetry.speed_pct = 0.0
            self._driver.emergency_stop()
            self._finalize_run_learning()
            if self.recorder.is_recording:
                self.recorder.stop()
            elif self.recorder.frame_count > 0:
                self.recorder.write_demo_summary()

    def emergency_stop(self, active: bool = True) -> None:
        with self._lock:
            self.controller.set_emergency_stop(active)
            self._telemetry.emergency_stopped = active
            if active:
                self._running = False
                self._telemetry.running = False
                self._telemetry.wheel_pct = 50.0
                self._telemetry.speed_pct = 0.0
                self._manual_throttle_norm = 0.0
                self._manual_throttle_smoothed = 0.0
                self._driver.emergency_stop()

    def reset(self) -> None:
        with self._lock:
            self._running = False
            self._telemetry.running = False
            self.controller.set_emergency_stop(False)
            self.controller.reset()
            self.tracker.reset()
            self.recorder.stop()
            self.set_mode(self._mode, video_name=self._video_name, layout=self.simulator.layout)

    def shutdown(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self.recorder.stop()
            self._driver.close()
            self._source.close()

    def step_once(self, record: bool = True, dt: float | None = None) -> TelemetrySnapshot:
        """Execute one deterministic pipeline tick with UDP dispatch BEFORE overlay/JPEG."""
        t0 = time.perf_counter()
        with self._lock:
            if dt is not None:
                step_dt = float(dt)
            elif self._last_step_ts > 0.0 and self._mode == "live":
                step_dt = float(np.clip(t0 - self._last_step_ts, 0.012, 0.15))
            else:
                step_dt = 1.0 / max(1.0, self._source.fps)
            self._last_step_ts = t0

            frame_age_ms = 0.0
            if self._mode == "live" and isinstance(self._driver, TechFPVCarDriver):
                frame, frame_seq, frame_age_ms = self._driver.get_latest_frame_with_meta()
                if frame_seq > 0 and frame_seq == self._last_live_frame_seq:
                    record = False
                self._last_live_frame_seq = frame_seq
            else:
                frame = self._source.read()

            lane = self.tracker.process_frame(
                frame,
                last_steer_norm=self._last_steer_norm,
                last_speed_mps=self._last_speed_mps,
                dt=step_dt,
                render_bev_pip=self._show_bev_pip,
            )

            if self._drive_mode == "manual":
                if self._telemetry.emergency_stopped:
                    cmd = ControlCommand(50.0, 0.0, 0.0, 0.0, False, True)
                else:
                    expo_steer = apply_steering_expo(
                        self._manual_wheel_norm * self.controller.steering_gain,
                        expo=self.controller.steering_expo,
                        deadzone=self.controller.steering_deadzone,
                    )
                    self._manual_steer_smoothed = slew_rate_limit(
                        self._manual_steer_smoothed, expo_steer, self.controller.steering_slew_rate_per_sec, step_dt
                    )
                    wheel_pct = self.controller.steer_norm_to_pct(self._manual_steer_smoothed)
                    target_th = float(np.clip(self._manual_throttle_norm, 0.0, 1.0))
                    delta_th = float(np.clip(target_th - self._manual_throttle_smoothed, -0.45 * step_dt, 0.35 * step_dt))
                    self._manual_throttle_smoothed = float(np.clip(self._manual_throttle_smoothed + delta_th, 0.0, 1.0))
                    speed_pct = float(np.clip(self._manual_throttle_smoothed * self.controller.max_speed_cap_pct, 0.0, 100.0))
                    cmd = ControlCommand(wheel_pct, speed_pct, self._manual_steer_smoothed, speed_pct / 100.0)
                pilot_label = "Manual Drive"
            else:
                if (
                    self._mode == "live"
                    and isinstance(self._driver, TechFPVCarDriver)
                    and not self._driver.rtsp_connected
                ):
                    cmd = ControlCommand(50.0, 0.0, 0.0, 0.0)
                    pilot_label = "Autonomous AI (Standby)"
                elif (
                    self._mode == "live"
                    and isinstance(self._driver, TechFPVCarDriver)
                    and frame_age_ms > self._stale_frame_ms
                ):
                    # S13b verified 150ms stale-frame guard (0 false drops on 9,498 frames!)
                    cmd = ControlCommand(50.0, 0.0, 0.0, 0.0, recovering=True)
                    pilot_label = f"Stale Stop (>{self._stale_frame_ms:.0f}ms)"
                else:
                    cmd = self.controller.compute(lane, dt=step_dt, frame_age_ms=frame_age_ms)
                    pilot_label = "Pure Pursuit + Rollout Shield"

            # CRITICAL FOR <=0.20s LATENCY: Send UDP command IMMEDIATELY before overlay/JPEG!
            self._driver.send_command(cmd.wheel_pct, cmd.speed_pct)
            loop_to_udp_ms = (time.perf_counter() - t0) * 1000.0

            self._last_steer_norm = cmd.steering_norm
            self._last_speed_mps = self.controller.speed_pct_to_mps(cmd.speed_pct)

            # Auto-trim collection on clean centered straightaways only (never near curbs or in CBF)
            if (
                self._drive_mode == "autonomous"
                and lane.detected
                and lane.curbs_detected_count >= 1
                and abs(lane.curvature) < 0.08
                and abs(lane.lateral_error) < 0.20
                and not cmd.cbf_active
                and abs(cmd.steering_norm) < 0.45
                and cmd.speed_pct >= 20.0
            ):
                self._straight_steer_samples.append(cmd.steering_norm)
                if len(self._straight_steer_samples) > 120:
                    self._straight_steer_samples.pop(0)
                self._auto_trim_tick += 1
                if self._hw_cal["auto_trim_enabled"] and self._mode == "live" and self._auto_trim_tick >= 60:
                    self._auto_trim_tick = 0
                    self.trigger_auto_trim()

            curb_viol_now = False
            if isinstance(self._driver, SimCarDriver):
                self._driver.step_simulation(dt=step_dt)
                curb_viol_now = self.simulator.curb_violation
                if self.simulator.respawn_count > self._last_respawn_seen:
                    self._last_respawn_seen = self.simulator.respawn_count
                    self.controller.reset()
                    self.tracker.reset()
            else:
                curb_viol_now = (lane.left_curb_clearance < 0.08 or lane.right_curb_clearance < 0.08) and not lane.curbs_virtual
                # Optional checkered start/finish lap detection in Live Car mode (5s debounce)
                if lane.checkered_finish_detected and (t0 - self._last_checkered_ts) > 5.0 and cmd.speed_pct > 15.0:
                    self._last_checkered_ts = t0
                    self._live_lap_count += 1
                    self._finalize_run_learning(lap_time_s=t0 - self._lap_start_ts)
                    self._lap_start_ts = t0

            if self._running and self._race_start_ts is not None:
                self._race_elapsed_s = t0 - self._race_start_ts

            active_laps = self.simulator.lap_count if self._mode == "simulator" else self._live_lap_count
            sim_off_track_now = self.simulator.off_track if self._mode == "simulator" else False
            show_pip_now = self._show_bev_pip

            # Safe online learning accumulators
            if record and self._drive_mode == "autonomous" and self._mode in ("live", "simulator"):
                self._run_frames += 1
                self._run_lat_errs.append(abs(lane.lateral_error))
                self._run_steers.append(cmd.steering_norm)
                self._run_speeds.append(cmd.speed_pct)
                if lane.detected:
                    self._run_detected += 1
                if cmd.recovering:
                    self._run_recovering += 1
                if curb_viol_now:
                    self._run_curb_hits += 1

                self._seg_frames += 1
                self._seg_lat_errs.append(abs(lane.lateral_error))
                self._seg_steers.append(cmd.steering_norm)
                self._seg_speeds.append(cmd.speed_pct)
                if curb_viol_now:
                    self._seg_curb_hits += 1
                if self.simulator.off_track if self._mode == "simulator" else (not lane.detected):
                    self._seg_off_track += 1

                if self._seg_frames >= self._segment_window_frames:
                    seg_err = float(np.mean(self._seg_lat_errs))
                    seg_osc = float(np.mean(np.abs(np.diff(self._seg_steers)))) if len(self._seg_steers) > 1 else 0.0
                    seg_off = self._seg_off_track / float(max(1, self._seg_frames))
                    seg_spd = float(np.mean(self._seg_speeds))
                    live_params = self.tuner.record_segment_outcome(
                        mean_abs_lateral_error=seg_err,
                        steering_oscillation=seg_osc,
                        off_track_ratio=seg_off,
                        mean_speed_pct=seg_spd,
                        curb_violations=self._seg_curb_hits,
                    )
                    self.controller.update_params(
                        speed_multiplier=live_params["speed_multiplier"],
                        lookahead_offset_m=live_params["lookahead_offset_m"],
                    )
                    self._seg_lat_errs.clear()
                    self._seg_steers.clear()
                    self._seg_speeds.clear()
                    self._seg_off_track = 0
                    self._seg_curb_hits = 0
                    self._seg_frames = 0

            if self._mode == "simulator":
                self._lap_frames += 1
                self._lap_lat_errs.append(abs(lane.lateral_error))
                self._lap_speeds.append(cmd.speed_pct)
                if self.simulator.off_track:
                    self._lap_off_track += 1
                if curb_viol_now:
                    self._lap_curb_hits += 1

                if self.simulator.lap_count > self._last_lap_seen and self._lap_frames > 15:
                    self._last_lap_seen = self.simulator.lap_count
                    mean_err = float(np.mean(self._lap_lat_errs))
                    mean_spd = float(np.mean(self._lap_speeds))
                    off_ratio = self._lap_off_track / float(max(1, self._lap_frames))
                    self.tuner.record_lap_outcome(
                        self._cur_arm_idx, mean_err, off_ratio, mean_spd, curb_violations=self._lap_curb_hits
                    )
                    self._cur_arm_idx, next_arm = self.tuner.select_arm()
                    self.controller.update_params(
                        speed_multiplier=next_arm.speed_multiplier,
                        lookahead_offset_m=next_arm.lookahead_offset_m,
                    )
                    self._finalize_run_learning(lap_time_s=t0 - self._lap_start_ts)
                    self._lap_start_ts = t0
                    self._lap_lat_errs.clear()
                    self._lap_speeds.clear()
                    self._lap_off_track = 0
                    self._lap_curb_hits = 0
                    self._lap_frames = 0

            minimap_frame = self.simulator.render_minimap() if self._mode == "simulator" else None

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(0.5, elapsed_ms)
            self._fps_ema = 0.2 * inst_fps + 0.8 * self._fps_ema
            est_total_ms = (
                (self.controller.hw_base_latency_s * 1000.0 + min(frame_age_ms, 200.0) + loop_to_udp_ms)
                if self._mode == "live"
                else (168.0 + loop_to_udp_ms if self.simulator.real_car_stress else loop_to_udp_ms)
            )

            self._telemetry = TelemetrySnapshot(
                mode=self._mode,
                drive_mode=self._drive_mode,
                running=self._running,
                emergency_stopped=cmd.emergency_stopped,
                wheel_pct=round(cmd.wheel_pct, 1),
                speed_pct=round(cmd.speed_pct, 1),
                confidence=round(lane.confidence, 2),
                lateral_error=round(lane.lateral_error, 3),
                curvature=round(lane.curvature, 3),
                recovering=cmd.recovering,
                cbf_active=cmd.cbf_active,
                recovery_stage=cmd.recovery_stage,
                left_curb_clearance=round(lane.left_curb_clearance, 2),
                right_curb_clearance=round(lane.right_curb_clearance, 2),
                on_track_score=round(lane.on_track_score, 2),
                curb_violations=(
                    self.simulator.curb_violation_count if self._mode == "simulator" else self._run_curb_hits
                ),
                lap_count=active_laps,
                lap_progress=round(self.simulator.lap_progress, 2) if self._mode == "simulator" else 0.0,
                race_elapsed_s=round(self._race_elapsed_s, 1),
                layout=self.simulator.layout,
                surface_theme=self.simulator.surface_theme,
                real_car_stress=self.simulator.real_car_stress,
                show_bev_pip=self._show_bev_pip,
                video_name=self._video_name,
                fps=round(self._fps_ema, 1),
                process_time_ms=round(lane.process_time_ms, 2),
                loop_to_udp_ms=round(loop_to_udp_ms, 2),
                est_total_latency_ms=round(est_total_ms, 1),
                ac_power=is_on_ac_power(),
                frame_count=self.recorder.frame_count + (1 if record else 0),
                tuner=self.tuner.get_status(),
            )
            snapshot = self._telemetry

        # Render HUD overlay, record frame & encode web JPEGs OUTSIDE self._lock so API & manual control NEVER block!
        overlay = self.tracker.draw_overlay(
            frame,
            lane,
            cmd.wheel_pct,
            cmd.speed_pct,
            recovering=cmd.recovering,
            cbf_active=cmd.cbf_active,
            pilot_label=pilot_label,
            show_bev_pip=show_pip_now,
        )
        if record:
            self.recorder.record_frame(
                frame,
                overlay,
                cmd.wheel_pct,
                cmd.speed_pct,
                vision_ms=lane.process_time_ms,
                lane_detected=lane.detected,
                off_track=sim_off_track_now,
                curb_violation=curb_viol_now,
                lap_count=active_laps,
                pilot_label=pilot_label,
            )
        self._publish_overlay_jpeg(overlay)
        if minimap_frame is not None:
            mini_jpg = self._encode_jpeg(minimap_frame, quality=65, max_width=350)
            with self._jpeg_lock:
                self._latest_minimap_jpeg = mini_jpg
        return snapshot

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                is_running = self._running
                mode = self._mode
                target_dt = 1.0 / max(1.0, self._source.fps)

            if not is_running:
                if mode == "live":
                    if isinstance(self._driver, TechFPVCarDriver):
                        self._driver.wait_for_new_frame(timeout=0.04)
                    with self._lock:
                        if not self._running and self._mode == "live":
                            self._render_idle_preview()
                    if not isinstance(self._driver, TechFPVCarDriver):
                        time.sleep(0.05)
                else:
                    time.sleep(0.05)
                continue

            t_start = time.perf_counter()
            if mode == "live" and isinstance(self._driver, TechFPVCarDriver):
                got_frame = self._driver.wait_for_new_frame(timeout=0.04)
                self.step_once(record=got_frame, dt=None)
                if not got_frame:
                    time.sleep(0.02)
            else:
                self.step_once(record=True, dt=target_dt)
                elapsed = time.perf_counter() - t_start
                sleep_time = target_dt - elapsed
                if sleep_time > 0.001:
                    time.sleep(sleep_time)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            data = asdict(self._telemetry)
            data["max_speed_cap_pct"] = self.controller.max_speed_cap_pct
            data["steering_gain"] = self.controller.steering_gain
            data["steering_expo"] = self.controller.steering_expo
            data["live_transport_latency_s"] = round(self.controller.live_transport_latency_s, 3)
            data["steering_trim_pct"] = round(float(self._hw_cal["steering_trim_pct"]), 2)
            data["left_steer_scale"] = round(float(self._hw_cal["left_steer_scale"]), 3)
            data["right_steer_scale"] = round(float(self._hw_cal["right_steer_scale"]), 3)
            data["camera_center_offset_px"] = round(float(self._hw_cal["camera_center_offset_px"]), 1)
            data["speed_scale"] = round(float(self._hw_cal["speed_scale"]), 3)
            data["breakaway_kick_pct"] = round(float(self._hw_cal["breakaway_kick_pct"]), 1)
            data["pilot_label"] = "Pure Pursuit + Rollout Shield"
            data["available_videos"] = self.list_sample_videos()
            data["available_layouts"] = FPVSimulator.available_layouts()
            data["run_summary"] = self.recorder.get_summary_stats() if self.recorder.frame_count > 0 else None
            data["car_status"] = self._driver.get_status() if isinstance(self._driver, TechFPVCarDriver) else None
            return data

    def get_overlay_jpeg(self) -> bytes:
        with self._jpeg_lock:
            return self._latest_overlay_jpeg

    def get_overlay_jpeg_if_newer(self, last_seq: int) -> tuple[int, bytes | None]:
        with self._jpeg_lock:
            if self._overlay_seq != last_seq and self._latest_overlay_jpeg:
                return self._overlay_seq, self._latest_overlay_jpeg
            return self._overlay_seq, None

    def get_minimap_jpeg(self) -> bytes:
        with self._jpeg_lock:
            return self._latest_minimap_jpeg

    def reset_tuner(self) -> None:
        with self._lock:
            self.tuner.reset_learned_params()
            self._cur_arm_idx, cur_arm = self.tuner.select_arm()
            self.controller.update_params(
                speed_multiplier=cur_arm.speed_multiplier,
                lookahead_offset_m=cur_arm.lookahead_offset_m,
            )
            self._telemetry.tuner = self.tuner.get_status()

    def export_logs_zip(self) -> Path:
        with self._lock:
            return self.recorder.export_zip()
