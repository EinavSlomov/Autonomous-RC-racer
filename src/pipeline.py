"""End-to-end autonomous racing pipeline connecting FrameSource, Vision, Control, HAL, and Logging."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
import time
from typing import Any
import cv2
import numpy as np
import yaml

from src.control.hybrid_ctrl import (
    ControlCommand,
    HybridController,
    apply_steering_expo,
    slew_rate_limit,
)
from src.control.online_tuner import OnlineTuner
from src.control.rl_pilot import RLPilot
from src.hal.car_driver import MockCarDriver, SimCarDriver, VehicleInterface
from src.hardware.tech_fpv_car import TechFPVCarDriver
from src.logging.race_recorder import RaceRecorder
from src.sim.fpv_simulator import FPVSimulator
from src.vision.lane_tracker import LaneTracker
from src.vision.sample_generator import ensure_sample_video


class FrameSource(ABC):
    """Unified frame source interface (FR-SRC-01)."""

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
    """FrameSource backed by TechFPVCarDriver's low-latency RTSP stream."""

    def __init__(self, car_driver: TechFPVCarDriver, fps: float = 30.0) -> None:
        self.car_driver = car_driver
        self._fps = fps

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> np.ndarray:
        return self.car_driver.get_latest_frame()


class LiveCameraSource(FrameSource):
    """FrameSource for a live USB/IP camera with graceful placeholder fallback."""

    def __init__(self, camera_index: int = 0, fps: float = 30.0) -> None:
        self._fps = fps
        self._cap = cv2.VideoCapture(camera_index)
        self._connected = self._cap.isOpened()

    @property
    def fps(self) -> float:
        return self._fps

    def read(self) -> np.ndarray:
        if self._connected:
            ok, frame = self._cap.read()
            if ok and frame is not None:
                return frame
        # Graceful fallback frame if no physical camera is connected yet
        placeholder = np.zeros((478, 848, 3), dtype=np.uint8)
        placeholder[:, :] = (242, 247, 250)  # warm cream BGR
        cv2.putText(
            placeholder,
            "Live Camera Standby - Connect USB/FPV Receiver",
            (115, 235),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (55, 65, 81),
            2,
            cv2.LINE_AA,
        )
        return placeholder

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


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
    lap_count: int = 0
    lap_progress: float = 0.0
    layout: str = "official_mat"
    video_name: str = ""
    fps: float = 0.0
    process_time_ms: float = 0.0
    frame_count: int = 0
    tuner: dict[str, Any] | None = None


class RacingPipeline:
    """Thread-safe closed-loop autonomous racing pipeline."""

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
        self.rl_pilot = RLPilot(config_path=self.control_config)
        self.tuner = OnlineTuner(config_path=self.control_config)
        self.recorder = RaceRecorder(output_dir=self.output_dir, fps=30.0)

        self._steering_trim_pct, self._speed_scale, self._auto_trim_enabled = self._load_hw_calibration()
        self._straight_steer_samples: list[float] = []
        self._auto_trim_tick: int = 0

        self._lock = threading.RLock()
        self._mode: str = "simulator"
        self._drive_mode: str = "autonomous"
        cfg_pilot = "rl"
        if self.control_config.exists():
            try:
                _cfg = yaml.safe_load(self.control_config.read_text(encoding="utf-8")) or {}
                p = str(_cfg.get("pilot_mode", "rl")).lower()
                if p in ("rl", "classic"):
                    cfg_pilot = p
            except Exception:
                pass
        self._pilot_mode: str = cfg_pilot  # "rl" or "classic"
        self._manual_wheel_norm: float = 0.0
        self._manual_throttle_norm: float = 0.0
        self._manual_steer_smoothed: float = 0.0
        self._manual_throttle_smoothed: float = 0.0
        self._video_name: str = ensure_sample_video(self.sample_dir).name
        self._source: FrameSource = FPVSimulatorSource(self.simulator)
        self._driver: VehicleInterface = SimCarDriver(self.simulator)

        self._running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_overlay_jpeg: bytes = b""
        self._latest_minimap_jpeg: bytes = b""
        self._telemetry = TelemetrySnapshot(
            mode=self._mode,
            layout=self.simulator.layout,
            video_name=self._video_name,
            tuner=self.tuner.get_status(),
        )

        # Online tuner per-lap and intra-lap (~45-frame segment) accumulators
        if self.tuner.total_pulls == 0:
            self._cur_arm_idx, cur_arm = self.tuner.select_arm()
            self.controller.update_params(
                speed_multiplier=cur_arm.speed_multiplier,
                lookahead_offset_m=cur_arm.lookahead_offset_m,
                apex_bias_ratio=cur_arm.apex_bias_ratio,
            )
        else:
            self._cur_arm_idx = self.tuner.current_arm_idx
            self.controller.update_params(
                speed_multiplier=self.tuner.live_speed_multiplier,
                lookahead_offset_m=self.tuner.live_lookahead_offset_m,
                apex_bias_ratio=self.tuner.live_apex_bias_ratio,
            )
        self._last_lap_seen = 0
        self._last_respawn_seen = 0
        self._lap_lat_errs: list[float] = []
        self._lap_speeds: list[float] = []
        self._lap_off_track = 0
        self._lap_frames = 0
        self._seg_lat_errs: list[float] = []
        self._seg_steers: list[float] = []
        self._seg_speeds: list[float] = []
        self._seg_off_track = 0
        self._seg_frames = 0
        self._segment_window_frames = 45
        self._fps_ema = 30.0

        # Render initial preview frame and keep background preview loop alive
        self._render_idle_preview()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def list_sample_videos(self) -> list[str]:
        """Return sorted list of available sample video filenames."""
        ensure_sample_video(self.sample_dir)
        files = sorted(
            list(self.sample_dir.glob("*.mp4")) + list(self.sample_dir.glob("*.avi"))
        )
        return [f.name for f in files]

    @staticmethod
    def _encode_jpeg(frame: np.ndarray, quality: int = 68) -> bytes:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else b""

    def _render_idle_preview(self) -> None:
        frame = self._source.read()
        lane = self.tracker.process_frame(frame)
        overlay = self.tracker.draw_overlay(frame, lane, 50.0, 0.0)
        self._latest_overlay_jpeg = self._encode_jpeg(overlay)
        if self._mode == "simulator":
            self._latest_minimap_jpeg = self._encode_jpeg(self.simulator.render_minimap())
        else:
            self._latest_minimap_jpeg = self._encode_jpeg(self._make_minimap_placeholder())

    def _make_minimap_placeholder(self) -> np.ndarray:
        img = np.zeros((250, 350, 3), dtype=np.uint8)
        img[:, :] = (242, 247, 250)  # warm cream
        cv2.putText(
            img,
            f"Mode: {self._mode.upper()}",
            (85, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (60, 65, 75),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            "Mini-map active in Simulator",
            (58, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (110, 115, 125),
            1,
            cv2.LINE_AA,
        )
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
            self.rl_pilot.reset()

            self._mode = mode
            if layout and layout in FPVSimulator.available_layouts():
                self.simulator.set_layout(layout)

            if mode == "simulator":
                self.simulator.reset()
                self._source = FPVSimulatorSource(self.simulator)
                self._driver = SimCarDriver(self.simulator)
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
            else:
                # Always use deterministic Hybrid PP+PID on Live Car (RL-PPO is simulator-only)
                self._pilot_mode = "classic"
                car_driver = TechFPVCarDriver(config_path=self.control_config, auto_start=True)
                car_driver.update_calibration(
                    steering_trim_pct=self._steering_trim_pct,
                    speed_scale=self._speed_scale,
                )
                self._driver = car_driver
                self._source = TechFPVFrameSource(car_driver)

            self.recorder.fps = self._source.fps
            self._last_lap_seen = 0
            self._last_respawn_seen = 0
            self._lap_lat_errs.clear()
            self._lap_speeds.clear()
            self._lap_off_track = 0
            self._lap_frames = 0
            self._seg_lat_errs.clear()
            self._seg_steers.clear()
            self._seg_speeds.clear()
            self._seg_off_track = 0
            self._seg_frames = 0
            self._telemetry.mode = self._mode
            self._telemetry.layout = self.simulator.layout
            self._telemetry.video_name = self._video_name
            self._telemetry.frame_count = 0
            self._render_idle_preview()

    def _load_hw_calibration(self) -> tuple[float, float, bool]:
        """Load persisted hardware calibration values from control.yaml."""
        trim, scale, auto_trim = -5.0, 1.0, True
        if self.control_config.exists():
            try:
                cfg = yaml.safe_load(self.control_config.read_text(encoding="utf-8")) or {}
                hw = cfg.get("hardware_calibration", {}) or {}
                trim = float(np.clip(float(hw.get("steering_trim_pct", trim)), -20.0, 20.0))
                scale = float(np.clip(float(hw.get("speed_scale", scale)), 0.5, 1.5))
                auto_trim = bool(hw.get("auto_trim_enabled", True))
            except Exception:
                pass
        return trim, scale, auto_trim

    def _save_hw_calibration(self) -> None:
        """Persist hardware calibration values back into control.yaml."""
        try:
            cfg: dict[str, Any] = {}
            if self.control_config.exists():
                cfg = yaml.safe_load(self.control_config.read_text(encoding="utf-8")) or {}
            cfg["hardware_calibration"] = {
                "steering_trim_pct": round(float(self._steering_trim_pct), 2),
                "speed_scale": round(float(self._speed_scale), 3),
                "auto_trim_enabled": bool(self._auto_trim_enabled),
            }
            self.control_config.write_text(
                yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        except Exception:
            pass

    def trigger_auto_trim(self) -> float:
        """Compute and apply steady-state steering trim from recent straightaway steering samples."""
        with self._lock:
            if len(self._straight_steer_samples) >= 5:
                mean_steer_norm = float(np.mean(self._straight_steer_samples))
                # Compensate steady-state straightaway steering bias (clamped safely to [-15, 15]%)
                delta_pct = float(np.clip(mean_steer_norm * 50.0 * 0.65, -4.0, 4.0))
                self._steering_trim_pct = float(np.clip(self._steering_trim_pct + delta_pct, -15.0, 15.0))
                self._straight_steer_samples.clear()
                if isinstance(self._driver, TechFPVCarDriver):
                    self._driver.update_calibration(
                        steering_trim_pct=self._steering_trim_pct,
                        speed_scale=self._speed_scale,
                    )
                self._save_hw_calibration()
            return round(self._steering_trim_pct, 2)

    def update_params(
        self,
        max_speed_cap_pct: float | None = None,
        steering_gain: float | None = None,
        steering_expo: float | None = None,
        layout: str | None = None,
        video_name: str | None = None,
        pilot_mode: str | None = None,
        steering_trim_pct: float | None = None,
        speed_scale: float | None = None,
    ) -> None:
        """Update live tuning sliders, hardware calibration, pilot selection, or track/video."""
        with self._lock:
            self.controller.update_params(
                max_speed_cap_pct=max_speed_cap_pct,
                steering_gain=steering_gain,
                steering_expo=steering_expo,
            )
            if max_speed_cap_pct is not None:
                self.rl_pilot.max_speed_cap_pct = self.controller.max_speed_cap_pct
            if pilot_mode in ("rl", "classic"):
                self._pilot_mode = pilot_mode
            hw_changed = False
            if steering_trim_pct is not None:
                self._steering_trim_pct = float(np.clip(float(steering_trim_pct), -20.0, 20.0))
                hw_changed = True
            if speed_scale is not None:
                self._speed_scale = float(np.clip(float(speed_scale), 0.5, 1.5))
                hw_changed = True
            if hw_changed:
                if isinstance(self._driver, TechFPVCarDriver):
                    self._driver.update_calibration(
                        steering_trim_pct=self._steering_trim_pct,
                        speed_scale=self._speed_scale,
                    )
                self._save_hw_calibration()
            if layout and layout != self.simulator.layout:
                self.simulator.set_layout(layout)
                self.tracker.reset()
                self.controller.reset()
                self.rl_pilot.reset()
                self._telemetry.layout = self.simulator.layout
                if not self._running:
                    self._render_idle_preview()
            if video_name and video_name != self._video_name:
                self._video_name = video_name
                if self._mode == "video":
                    self.set_mode("video", video_name=video_name)

    def set_drive_mode(self, drive_mode: str) -> None:
        """Switch between `autonomous` AI and `manual` driver control."""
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
        """Update raw manual steering [-1, 1] and throttle [0, 1] from UI/keyboard/gyro."""
        with self._lock:
            self._manual_wheel_norm = float(np.clip(wheel_norm, -1.0, 1.0))
            self._manual_throttle_norm = float(np.clip(throttle_norm, 0.0, 1.0))

    def start(self) -> None:
        """Start or resume the background autonomous control loop."""
        with self._lock:
            self.controller.set_emergency_stop(False)
            self.rl_pilot.set_emergency_stop(False)
            self._telemetry.emergency_stopped = False
            self._running = True
            self._telemetry.running = True
            if self._thread is None or not self._thread.is_alive():
                self._stop_event.clear()
                self._thread = threading.Thread(target=self._run_loop, daemon=True)
                self._thread.start()

    def pause(self) -> None:
        """Pause the control loop without destroying recorded logs."""
        with self._lock:
            self._running = False
            self._telemetry.running = False
            self._driver.emergency_stop()
            if self.recorder.frame_count > 0:
                self.recorder.write_demo_summary()

    def emergency_stop(self, active: bool = True) -> None:
        """Engage or release Emergency Stop."""
        with self._lock:
            self.controller.set_emergency_stop(active)
            self.rl_pilot.set_emergency_stop(active)
            self._telemetry.emergency_stopped = active
            if active:
                self._running = False
                self._telemetry.running = False
                self._manual_throttle_norm = 0.0
                self._manual_throttle_smoothed = 0.0
                self._driver.emergency_stop()

    def reset(self) -> None:
        """Reset simulator/video, controller, and recorder."""
        with self._lock:
            self._running = False
            self._telemetry.running = False
            self.controller.set_emergency_stop(False)
            self.rl_pilot.set_emergency_stop(False)
            self.controller.reset()
            self.rl_pilot.reset()
            self.tracker.reset()
            self.recorder.stop()
            self.set_mode(self._mode, video_name=self._video_name, layout=self.simulator.layout)

    def shutdown(self) -> None:
        """Cleanly stop thread, hardware driver, frame source, and recorder."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._lock:
            self.recorder.stop()
            self._driver.close()
            self._source.close()
            self.rl_pilot.close()

    def step_once(self, record: bool = True, dt: float | None = None) -> TelemetrySnapshot:
        """Execute one deterministic pipeline tick (also used by E2E tests)."""
        t0 = time.perf_counter()
        with self._lock:
            step_dt = dt if dt is not None else (1.0 / max(1.0, self._source.fps))
            frame = self._source.read()
            lane = self.tracker.process_frame(frame)

            if self._drive_mode == "manual":
                if self._telemetry.emergency_stopped:
                    cmd = ControlCommand(
                        wheel_pct=50.0,
                        speed_pct=0.0,
                        steering_norm=0.0,
                        throttle_norm=0.0,
                        recovering=False,
                        emergency_stopped=True,
                    )
                else:
                    expo_steer = apply_steering_expo(
                        self._manual_wheel_norm * self.controller.steering_gain,
                        expo=self.controller.steering_expo,
                        deadzone=self.controller.steering_deadzone,
                    )
                    self._manual_steer_smoothed = slew_rate_limit(
                        self._manual_steer_smoothed,
                        expo_steer,
                        self.controller.steering_slew_rate_per_sec,
                        step_dt,
                    )
                    wheel_pct = self.controller.steer_norm_to_pct(self._manual_steer_smoothed)
                    # Smooth manual throttle ramping (~35%/s accel, ~45%/s decel)
                    target_th = float(np.clip(self._manual_throttle_norm, 0.0, 1.0))
                    max_up = 0.35 * step_dt
                    max_down = 0.45 * step_dt
                    delta_th = float(np.clip(target_th - self._manual_throttle_smoothed, -max_down, max_up))
                    self._manual_throttle_smoothed = float(
                        np.clip(self._manual_throttle_smoothed + delta_th, 0.0, 1.0)
                    )
                    speed_pct = float(
                        np.clip(self._manual_throttle_smoothed * self.controller.max_speed_cap_pct, 0.0, 100.0)
                    )
                    cmd = ControlCommand(
                        wheel_pct=wheel_pct,
                        speed_pct=speed_pct,
                        steering_norm=self._manual_steer_smoothed,
                        throttle_norm=speed_pct / 100.0,
                        recovering=False,
                        emergency_stopped=False,
                    )
            else:
                if (
                    self._mode == "live"
                    and isinstance(self._driver, TechFPVCarDriver)
                    and not self._driver.rtsp_connected
                ):
                    cmd = ControlCommand(
                        wheel_pct=50.0,
                        speed_pct=0.0,
                        steering_norm=0.0,
                        throttle_norm=0.0,
                        recovering=False,
                        emergency_stopped=False,
                    )
                    pilot_label = "Autonomous AI (Standby)"
                    inf_ms = 0.0
                elif (
                    self._mode == "live"
                    and isinstance(self._driver, TechFPVCarDriver)
                    and self._driver.get_latest_frame_age_ms() > 300.0
                ):
                    # Stale RTSP frame guard (>300 ms): STOP safely instead of driving blindly on a frozen frame
                    cmd = ControlCommand(
                        wheel_pct=50.0,
                        speed_pct=0.0,
                        steering_norm=0.0,
                        throttle_norm=0.0,
                        recovering=True,
                        emergency_stopped=False,
                    )
                    pilot_label = "Autonomous AI (Stale Stop)"
                    inf_ms = 0.0
                elif self._pilot_mode == "rl":
                    cmd = self.rl_pilot.predict(frame, dt=step_dt)
                    pilot_label = f"RL-PPO ({self.rl_pilot.last_stats.backend})"
                    inf_ms = self.rl_pilot.last_stats.inference_ms
                else:
                    cmd = self.controller.compute(lane, dt=step_dt)
                    pilot_label = "Autonomous AI"
                    inf_ms = 0.0

            self._driver.send_command(cmd.wheel_pct, cmd.speed_pct)

            # Automatic online trim adaptation on straightaways (live car / autonomous)
            if (
                self._drive_mode == "autonomous"
                and lane.detected
                and abs(lane.curvature) < 0.08
                and abs(cmd.steering_norm) < 0.25
                and cmd.speed_pct >= 20.0
            ):
                self._straight_steer_samples.append(cmd.steering_norm)
                if len(self._straight_steer_samples) > 120:
                    self._straight_steer_samples.pop(0)
                self._auto_trim_tick += 1
                if self._auto_trim_enabled and self._mode == "live" and self._auto_trim_tick >= 60:
                    self._auto_trim_tick = 0
                    self.trigger_auto_trim()
            if isinstance(self._driver, SimCarDriver):
                self._driver.step_simulation(dt=step_dt)
                if self.simulator.respawn_count > self._last_respawn_seen:
                    self._last_respawn_seen = self.simulator.respawn_count
                    self.controller.reset()
                    self.tracker.reset()

            if self._drive_mode == "manual":
                pilot_label = "Manual Drive"
                inf_ms = 0.0
            overlay = self.tracker.draw_overlay(
                frame,
                lane,
                cmd.wheel_pct,
                cmd.speed_pct,
                recovering=cmd.recovering,
                pilot_label=pilot_label,
                inference_ms=inf_ms if self._pilot_mode == "rl" and self._drive_mode != "manual" else None,
            )
            if record:
                self.recorder.record_frame(
                    frame,
                    overlay,
                    cmd.wheel_pct,
                    cmd.speed_pct,
                    vision_ms=lane.process_time_ms,
                    lane_detected=lane.detected,
                    off_track=(self.simulator.off_track if self._mode == "simulator" else False),
                    lap_count=(self.simulator.lap_count if self._mode == "simulator" else 0),
                    inference_ms=inf_ms,
                    pilot_label=pilot_label,
                )

            # Online tuner: intra-lap (every 45 frames) + inter-lap updates
            if self._mode == "simulator":
                self._lap_frames += 1
                self._lap_lat_errs.append(abs(lane.lateral_error))
                self._lap_speeds.append(cmd.speed_pct)
                if self.simulator.off_track:
                    self._lap_off_track += 1

                self._seg_frames += 1
                self._seg_lat_errs.append(abs(lane.lateral_error))
                self._seg_steers.append(cmd.steering_norm)
                self._seg_speeds.append(cmd.speed_pct)
                if self.simulator.off_track:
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
                    )
                    self.controller.update_params(
                        speed_multiplier=live_params["speed_multiplier"],
                        lookahead_offset_m=live_params["lookahead_offset_m"],
                        apex_bias_ratio=live_params["apex_bias_ratio"],
                    )
                    self._seg_lat_errs.clear()
                    self._seg_steers.clear()
                    self._seg_speeds.clear()
                    self._seg_off_track = 0
                    self._seg_frames = 0

                if self.simulator.lap_count > self._last_lap_seen and self._lap_frames > 15:
                    self._last_lap_seen = self.simulator.lap_count
                    mean_err = float(np.mean(self._lap_lat_errs))
                    mean_spd = float(np.mean(self._lap_speeds))
                    off_ratio = self._lap_off_track / float(max(1, self._lap_frames))
                    self.tuner.record_lap_outcome(self._cur_arm_idx, mean_err, off_ratio, mean_spd)
                    self._cur_arm_idx, next_arm = self.tuner.select_arm()
                    self.controller.update_params(
                        speed_multiplier=next_arm.speed_multiplier,
                        lookahead_offset_m=next_arm.lookahead_offset_m,
                        apex_bias_ratio=next_arm.apex_bias_ratio,
                    )
                    self._lap_lat_errs.clear()
                    self._lap_speeds.clear()
                    self._lap_off_track = 0
                    self._lap_frames = 0

                self._latest_minimap_jpeg = self._encode_jpeg(self.simulator.render_minimap())

            self._latest_overlay_jpeg = self._encode_jpeg(overlay)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(0.5, elapsed_ms)
            self._fps_ema = 0.2 * inst_fps + 0.8 * self._fps_ema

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
                lap_count=self.simulator.lap_count if self._mode == "simulator" else 0,
                lap_progress=round(self.simulator.lap_progress, 2) if self._mode == "simulator" else 0.0,
                layout=self.simulator.layout,
                video_name=self._video_name,
                fps=round(self._fps_ema, 1),
                process_time_ms=round(lane.process_time_ms, 2),
                frame_count=self.recorder.frame_count,
                tuner=self.tuner.get_status(),
            )
            return self._telemetry

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                is_running = self._running
                mode = self._mode
                target_dt = 1.0 / max(1.0, self._source.fps)

            if not is_running:
                if mode == "live":
                    with self._lock:
                        if not self._running and self._mode == "live":
                            self._render_idle_preview()
                    time.sleep(0.065)
                else:
                    time.sleep(0.05)
                continue

            t_start = time.perf_counter()
            if mode == "live" and isinstance(self._driver, TechFPVCarDriver):
                # Wake immediately when a new RTSP frame arrives (eliminates ~16-33ms poll sleep lag)
                self._driver.wait_for_new_frame(timeout=0.04)
                self.step_once(record=True, dt=target_dt)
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
            data["steering_trim_pct"] = round(self._steering_trim_pct, 2)
            data["speed_scale"] = round(self._speed_scale, 3)
            data["pilot_mode"] = self._pilot_mode
            data["pilot_label"] = (
                f"RL-PPO ({self.rl_pilot.last_stats.backend})"
                if self._pilot_mode == "rl"
                else "Autonomous AI"
            )
            data["inference_ms"] = self.rl_pilot.last_stats.inference_ms
            data["available_videos"] = self.list_sample_videos()
            data["available_layouts"] = FPVSimulator.available_layouts()
            data["run_summary"] = (
                self.recorder.get_summary_stats()
                if self.recorder.frame_count > 0
                else None
            )
            data["car_status"] = (
                self._driver.get_status()
                if isinstance(self._driver, TechFPVCarDriver)
                else None
            )
            return data

    def get_overlay_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_overlay_jpeg

    def get_minimap_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_minimap_jpeg

    def reset_tuner(self) -> None:
        """Reset OnlineTuner learned parameters (both in-memory and config/learned_params.json)."""
        with self._lock:
            self.tuner.reset_learned_params()
            self._cur_arm_idx, cur_arm = self.tuner.select_arm()
            self.controller.update_params(
                speed_multiplier=cur_arm.speed_multiplier,
                lookahead_offset_m=cur_arm.lookahead_offset_m,
                apex_bias_ratio=cur_arm.apex_bias_ratio,
            )
            self._telemetry.tuner = self.tuner.get_status()

    def export_logs_zip(self) -> Path:
        with self._lock:
            return self.recorder.export_zip()
