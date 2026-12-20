"""Hardware driver for the physical 1:64 Tech FPV Car (Zero-Queue RTSP + 16-byte UDP).

Verified against S13b lab measurements:
- Car IP: 172.16.11.1
- RTSP Video: rtsp://172.16.11.1/live/ch00_1 (H.264 Baseline, 25 FPS, GOP=25)
- Control Port: UDP 23458 (immediate dispatch + 25 Hz coordinated heartbeat)
- 16-byte packet: ca 47 d5 00 00 00 00 00 66 [steer] [throttle] 80 00 00 [xor_chk] 99
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any
import cv2
import numpy as np
import yaml

from src.hal.car_driver import VehicleInterface

BASE_PACKET = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEERING_BYTE_OFFSET = 9
THROTTLE_BYTE_OFFSET = 10
CHECKSUM_BYTE_OFFSET = 14
CHECKSUM_INPUT_OFFSETS = (9, 10, 11)

STEERING_MIN = 0x40     # 64  (full left, Wheel = 0%)
STEERING_CENTER = 0x80  # 128 (straight, Wheel = 50%)
STEERING_MAX = 0xC0     # 192 (full right, Wheel = 100%)
THROTTLE_STOP = 0x80    # 128 (motor off, Speed = 0%)
THROTTLE_MAX = 0xFF     # 255 (full forward throttle, Speed = 100%)


def is_on_ac_power() -> bool | None:
    """Return True if Windows laptop is plugged into AC power, False on battery, None if unknown."""
    if sys.platform != "win32":
        return None
    try:
        class _SystemPowerStatus(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", ctypes.c_byte),
                ("BatteryFlag", ctypes.c_byte),
                ("BatteryLifePercent", ctypes.c_byte),
                ("SystemStatusFlag", ctypes.c_byte),
                ("BatteryLifeTime", ctypes.c_ulong),
                ("BatteryFullLifeTime", ctypes.c_ulong),
            ]

        status = _SystemPowerStatus()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            if status.ACLineStatus == 1:
                return True
            if status.ACLineStatus == 0:
                return False
    except Exception:  # noqa: BLE001
        return None
    return None


def encode_drive_packet(
    wheel_pct: float,
    speed_pct: float,
    throttle_max_delta: int = 127,
) -> bytes:
    """Encode Wheel (0..100%, 50%=center) and forward Speed (0..100%) into 16-byte UDP packet."""
    w = float(np.clip(wheel_pct, 0.0, 100.0))
    s = float(np.clip(speed_pct, 0.0, 100.0))

    steer_byte = int(round(STEERING_MIN + (w / 100.0) * (STEERING_MAX - STEERING_MIN)))
    steer_byte = max(STEERING_MIN, min(STEERING_MAX, steer_byte))

    if s <= 0.5:
        throttle_byte = THROTTLE_STOP
    else:
        max_d = max(1, min(127, int(throttle_max_delta)))
        throttle_byte = int(round(THROTTLE_STOP + (s / 100.0) * max_d))
        throttle_byte = max(THROTTLE_STOP, min(THROTTLE_MAX, throttle_byte))

    pkt = BASE_PACKET[:]
    pkt[STEERING_BYTE_OFFSET] = steer_byte
    pkt[THROTTLE_BYTE_OFFSET] = throttle_byte

    chk = 0
    for off in CHECKSUM_INPUT_OFFSETS:
        chk ^= pkt[off]
    pkt[CHECKSUM_BYTE_OFFSET] = chk
    return bytes(pkt)


class TechFPVCarDriver(VehicleInterface):
    """Thread-safe Zero-Queue RTSP + coordinated 25 Hz UDP driver with full hardware calibration."""

    def __init__(
        self,
        car_ip: str = "172.16.11.1",
        control_port: int = 23458,
        rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1",
        heartbeat_hz: float = 25.0,
        throttle_max_delta: int = 127,
        steering_trim_pct: float = 0.0,
        left_steer_scale: float = 1.0,
        right_steer_scale: float = 1.0,
        inverse_servo_deadband_pct: float = 0.0,
        speed_scale: float = 1.0,
        min_move_speed_pct: float = 0.0,
        breakaway_kick_pct: float = 0.0,
        breakaway_kick_ms: float = 0.0,
        config_path: str | Path | None = None,
        auto_start: bool = True,
    ) -> None:
        if config_path is not None and Path(config_path).exists():
            with Path(config_path).open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            net = cfg.get("network", {}) or {}
            car_ip = str(net.get("car_ip", cfg.get("car_ip", car_ip)))
            control_port = int(net.get("control_port", cfg.get("control_port", control_port)))
            rtsp_url = str(net.get("rtsp_url", cfg.get("rtsp_url", rtsp_url)))
            throttle_max_delta = int(net.get("car_throttle_max_delta", cfg.get("car_throttle_max_delta", throttle_max_delta)))
            cal = cfg.get("hardware_calibration", {}) or {}
            steering_trim_pct = float(cal.get("steering_trim_pct", steering_trim_pct))
            left_steer_scale = float(cal.get("left_steer_scale", left_steer_scale))
            right_steer_scale = float(cal.get("right_steer_scale", right_steer_scale))
            inverse_servo_deadband_pct = float(cal.get("inverse_servo_deadband_pct", inverse_servo_deadband_pct))
            speed_scale = float(cal.get("speed_scale", speed_scale))
            min_move_speed_pct = float(cal.get("min_move_speed_pct", min_move_speed_pct))
            breakaway_kick_pct = float(cal.get("breakaway_kick_pct", breakaway_kick_pct))
            breakaway_kick_ms = float(cal.get("breakaway_kick_ms", breakaway_kick_ms))

        self.car_ip = car_ip
        self.control_port = int(control_port)
        self.rtsp_url = rtsp_url
        self.heartbeat_interval = 1.0 / max(1.0, float(heartbeat_hz))
        self.throttle_max_delta = int(throttle_max_delta)

        # Hardware calibration parameters
        self.steering_trim_pct: float = float(np.clip(steering_trim_pct, -20.0, 20.0))
        self.left_steer_scale: float = float(np.clip(left_steer_scale, 0.5, 1.5))
        self.right_steer_scale: float = float(np.clip(right_steer_scale, 0.5, 1.5))
        self.inverse_servo_deadband_pct: float = float(np.clip(inverse_servo_deadband_pct, 0.0, 8.0))
        self.speed_scale: float = float(np.clip(speed_scale, 0.5, 1.5))
        self.min_move_speed_pct: float = float(np.clip(min_move_speed_pct, 0.0, 35.0))
        self.breakaway_kick_pct: float = float(np.clip(breakaway_kick_pct, 0.0, 50.0))
        self.breakaway_kick_ms: float = float(np.clip(breakaway_kick_ms, 0.0, 250.0))

        self.last_wheel_pct: float = 50.0
        self.last_speed_pct: float = 0.0
        self.drive_enabled: bool = False
        self.udp_connected: bool = False
        self.rtsp_connected: bool = False
        self.last_error: str | None = None

        self._was_stopped: bool = True
        self._kick_until_ts: float = 0.0
        self._last_udp_send_ts: float = 0.0

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.1)

        # Zero-queue single-slot latest frame state
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_ts: float = 0.0
        self._rtsp_fps_ema: float = 0.0
        self._frame_seq: int = 0
        self._new_frame_event = threading.Event()
        self._rtsp_transport: str = "tcp"
        self._rtsp_backend: str = "pyav"
        self._hb_thread: threading.Thread | None = None
        self._rtsp_thread: threading.Thread | None = None

        if auto_start:
            self.start()

    def start(self) -> None:
        """Start the coordinated UDP heartbeat thread and zero-queue RTSP capture thread."""
        self._stop_event.clear()
        if self._hb_thread is None or not self._hb_thread.is_alive():
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._hb_thread.start()
        if self._rtsp_thread is None or not self._rtsp_thread.is_alive():
            self._rtsp_thread = threading.Thread(target=self._rtsp_loop, daemon=True)
            self._rtsp_thread.start()

    def _send_udp_now(self, wheel_pct: float, speed_pct: float) -> None:
        pkt = encode_drive_packet(wheel_pct, speed_pct, throttle_max_delta=self.throttle_max_delta)
        try:
            self._sock.sendto(pkt, (self.car_ip, self.control_port))
            self._last_udp_send_ts = time.perf_counter()
            self.udp_connected = True
            self.last_error = None
        except OSError as exc:
            self.udp_connected = False
            self.last_error = str(exc)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.perf_counter()
            if (now - self._last_udp_send_ts) >= self.heartbeat_interval * 0.85:
                with self._lock:
                    if self.drive_enabled:
                        w = self.last_wheel_pct
                        s = self.last_speed_pct
                    else:
                        w = 50.0
                        s = 0.0
                self._send_udp_now(w, s)
            self._stop_event.wait(self.heartbeat_interval * 0.5)

    def _publish_rtsp_frame(self, frame: np.ndarray) -> None:
        now = time.perf_counter()
        # Mark read-only so consumers can safely share without redundant full-frame copy
        frame.setflags(write=False)
        with self._lock:
            if self._latest_frame_ts > 0.0:
                dt = now - self._latest_frame_ts
                if 0.002 < dt < 2.0:
                    inst = 1.0 / dt
                    self._rtsp_fps_ema = inst if self._rtsp_fps_ema <= 0.0 else (0.25 * inst + 0.75 * self._rtsp_fps_ema)
            self._latest_frame = frame
            self._latest_frame_ts = now
            self._frame_seq += 1
        self.rtsp_connected = True
        self._new_frame_event.set()

    def _run_pyav_rtsp(self) -> int:
        """In-process ultra-low-latency RTSP decode via PyAV (S13b zero-buffer tuning)."""
        import av  # type: ignore[import-untyped]

        self._rtsp_backend = "pyav"
        self._rtsp_transport = "tcp"
        options = {
            "rtsp_transport": "tcp",
            "fflags": "nobuffer",
            "flags": "low_delay",
            "max_delay": "0",
            "buffer_size": "524288",  # 512 KB capture buffer (S13b verified)
            "probesize": "32768",
            "analyzeduration": "100000",
            "stimeout": "3000000",
        }
        frames_received = 0
        container = av.open(self.rtsp_url, options=options, timeout=3.0)
        try:
            container.flags |= av.container.Flags.NOBUFFER
            video_stream = container.streams.video[0]
            codec_ctx = video_stream.codec_context
            codec_ctx.flags |= av.codec.context.Flags.LOW_DELAY
            # Single-threaded decode eliminates 8-16 frame H.264 thread-pool delay (~350-500ms)
            codec_ctx.thread_count = 1
            for packet in container.demux(video_stream):
                if self._stop_event.is_set():
                    break
                if packet.dts is None:
                    continue
                for av_frame in packet.decode():
                    if self._stop_event.is_set():
                        break
                    # Fast native YUV420p -> OpenCV SIMD BGR conversion (avoids libswscale overhead!)
                    if av_frame.format.name in ("yuv420p", "yuvj420p"):
                        yuv = av_frame.to_ndarray(format="yuv420p")
                        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                    else:
                        bgr = av_frame.to_ndarray(format="bgr24")
                    self._publish_rtsp_frame(bgr)
                    frames_received += 1
        finally:
            self.rtsp_connected = False
            try:
                container.close()
            except Exception:
                pass
        return frames_received

    @staticmethod
    def _open_low_latency_rtsp(url: str) -> cv2.VideoCapture:
        """Fallback: Open RTSP stream via OpenCV FFmpeg backend with low-delay TCP flags."""
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|buffer_size;524288"
        )
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _rtsp_loop(self) -> None:
        use_pyav = True
        try:
            import av  # noqa: F401
        except Exception:
            use_pyav = False

        while not self._stop_event.is_set():
            # Fast 250ms TCP port-554 reachability check so offline mode switches never stall
            try:
                probe = socket.create_connection((self.car_ip, 554), timeout=0.25)
                probe.close()
            except OSError:
                self.rtsp_connected = False
                self._rtsp_fps_ema = 0.0
                self._stop_event.wait(0.6)
                continue

            if use_pyav:
                try:
                    n_frames = self._run_pyav_rtsp()
                    if n_frames == 0:
                        use_pyav = False
                        continue
                except Exception as exc:  # noqa: BLE001
                    self.last_error = f"pyav: {exc}"
                    self.rtsp_connected = False
                    use_pyav = False
                    continue
                if not self._stop_event.is_set():
                    self._stop_event.wait(0.2)
                continue

            self._rtsp_backend = "opencv-ffmpeg"
            self._rtsp_transport = "tcp"
            cap = self._open_low_latency_rtsp(self.rtsp_url)
            if not cap.isOpened():
                cap.release()
                self.rtsp_connected = False
                self._stop_event.wait(0.6)
                continue

            self.rtsp_connected = True
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.rtsp_connected = False
                    break
                self._publish_rtsp_frame(frame)
            cap.release()

            if not self._stop_event.is_set():
                self._stop_event.wait(0.25)

    def update_calibration(
        self,
        steering_trim_pct: float | None = None,
        left_steer_scale: float | None = None,
        right_steer_scale: float | None = None,
        inverse_servo_deadband_pct: float | None = None,
        speed_scale: float | None = None,
        min_move_speed_pct: float | None = None,
        breakaway_kick_pct: float | None = None,
        breakaway_kick_ms: float | None = None,
    ) -> None:
        """Update hardware calibration parameters safely at runtime."""
        with self._lock:
            if steering_trim_pct is not None:
                self.steering_trim_pct = float(np.clip(steering_trim_pct, -20.0, 20.0))
            if left_steer_scale is not None:
                self.left_steer_scale = float(np.clip(left_steer_scale, 0.5, 1.5))
            if right_steer_scale is not None:
                self.right_steer_scale = float(np.clip(right_steer_scale, 0.5, 1.5))
            if inverse_servo_deadband_pct is not None:
                self.inverse_servo_deadband_pct = float(np.clip(inverse_servo_deadband_pct, 0.0, 8.0))
            if speed_scale is not None:
                self.speed_scale = float(np.clip(speed_scale, 0.5, 1.5))
            if min_move_speed_pct is not None:
                self.min_move_speed_pct = float(np.clip(min_move_speed_pct, 0.0, 35.0))
            if breakaway_kick_pct is not None:
                self.breakaway_kick_pct = float(np.clip(breakaway_kick_pct, 0.0, 50.0))
            if breakaway_kick_ms is not None:
                self.breakaway_kick_ms = float(np.clip(breakaway_kick_ms, 0.0, 250.0))

    def set_drive_enabled(self, enabled: bool) -> None:
        """Hardware safety gate: when False, car is hard-locked to STOP (50%, 0%)."""
        with self._lock:
            self.drive_enabled = bool(enabled)
            if not self.drive_enabled:
                self.last_wheel_pct = 50.0
                self.last_speed_pct = 0.0
                self._was_stopped = True
                self._kick_until_ts = 0.0
        if not enabled:
            for _ in range(3):
                self._send_udp_now(50.0, 0.0)
                time.sleep(0.006)

    def _apply_steering_calibration(self, raw_w: float) -> float:
        """Apply asymmetric L/R gain, inverse servo deadband, and piecewise center trim."""
        delta = raw_w - 50.0
        if abs(delta) > 0.25:
            scale = self.left_steer_scale if delta < 0.0 else self.right_steer_scale
            delta *= scale
            if self.inverse_servo_deadband_pct > 0.0:
                sign = -1.0 if delta < 0.0 else 1.0
                mag = min(50.0, abs(delta) + self.inverse_servo_deadband_pct)
                delta = sign * mag
        adj_w = float(np.clip(50.0 + delta, 0.0, 100.0))

        center = float(np.clip(50.0 + self.steering_trim_pct, 25.0, 75.0))
        if adj_w <= 50.0:
            mapped_w = (adj_w / 50.0) * center
        else:
            mapped_w = center + ((adj_w - 50.0) / 50.0) * (100.0 - center)
        return float(np.clip(mapped_w, 0.0, 100.0))

    def send_command(self, wheel_pct: float, speed_pct: float) -> None:
        """Enforce drive_enabled gate, apply full calibration + stiction breakaway, and send UDP."""
        now = time.perf_counter()
        with self._lock:
            if not self.drive_enabled:
                self.last_wheel_pct = 50.0
                self.last_speed_pct = 0.0
                self._was_stopped = True
                w, s = 50.0, 0.0
            else:
                raw_w = float(np.clip(wheel_pct, 0.0, 100.0))
                raw_s = float(np.clip(speed_pct, 0.0, 100.0))
                mapped_w = self._apply_steering_calibration(raw_w)

                if raw_s <= 0.5:
                    mapped_s = 0.0
                    self._was_stopped = True
                    self._kick_until_ts = 0.0
                else:
                    mapped_s = float(np.clip(raw_s * self.speed_scale, 0.0, 100.0))
                    if self.min_move_speed_pct > 0.0:
                        mapped_s = max(mapped_s, self.min_move_speed_pct)
                    # Breakaway kickstart pulse from standstill to overcome brushed DC motor stiction
                    if self._was_stopped and self.breakaway_kick_pct > mapped_s and self.breakaway_kick_ms > 0.0:
                        self._kick_until_ts = now + (self.breakaway_kick_ms / 1000.0)
                    self._was_stopped = False
                    if now < self._kick_until_ts:
                        mapped_s = max(mapped_s, self.breakaway_kick_pct)

                self.last_wheel_pct = mapped_w
                self.last_speed_pct = float(np.clip(mapped_s, 0.0, 100.0))
                w, s = self.last_wheel_pct, self.last_speed_pct
        self._send_udp_now(w, s)

    def set_command(self, wheel_pct: float, speed_pct: float) -> None:
        """Alias for send_command()."""
        self.send_command(wheel_pct, speed_pct)

    def emergency_stop(self) -> None:
        """Immediately cut throttle to 0%, center steering to 50%, disable drive gate, and repeat UDP stop."""
        with self._lock:
            self.drive_enabled = False
            self.last_wheel_pct = 50.0
            self.last_speed_pct = 0.0
            self._was_stopped = True
            self._kick_until_ts = 0.0
        for _ in range(5):
            self._send_udp_now(50.0, 0.0)
            time.sleep(0.008)

    def wait_for_new_frame(self, timeout: float = 0.04) -> bool:
        """Block until the RTSP thread delivers a fresh frame (eliminates polling sleep lag)."""
        got = self._new_frame_event.wait(timeout=timeout)
        if got:
            self._new_frame_event.clear()
        return got

    def get_latest_frame_age_ms(self) -> float:
        """Return age in milliseconds of the most recent RTSP frame (inf if none)."""
        with self._lock:
            if not self.rtsp_connected or self._latest_frame_ts <= 0.0:
                return float("inf")
            return (time.perf_counter() - self._latest_frame_ts) * 1000.0

    def get_latest_frame_with_meta(self) -> tuple[np.ndarray, int, float]:
        """Return (frame, frame_seq, frame_age_ms) without copying read-only frame buffer."""
        with self._lock:
            if self._latest_frame is not None and self.rtsp_connected:
                age_ms = (time.perf_counter() - self._latest_frame_ts) * 1000.0
                return self._latest_frame, self._frame_seq, age_ms
        return self._make_standby_frame(), 0, float("inf")

    def _make_standby_frame(self) -> np.ndarray:
        placeholder = np.zeros((478, 848, 3), dtype=np.uint8)
        placeholder[:, :] = (242, 247, 250)  # warm cream BGR
        cv2.putText(
            placeholder,
            f"Tech FPV Car Standby - Connect to Car Wi-Fi ({self.car_ip})",
            (85, 225),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (55, 65, 81),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            placeholder,
            f"RTSP: {self.rtsp_url} | UDP: {self.control_port}",
            (165, 265),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (107, 114, 128),
            1,
            cv2.LINE_AA,
        )
        return placeholder

    def get_latest_frame(self) -> np.ndarray:
        """Return latest live RTSP frame, or a clean standby placeholder if disconnected."""
        frame, _, _ = self.get_latest_frame_with_meta()
        return frame

    def get_status(self) -> dict[str, Any]:
        return {
            "car_ip": self.car_ip,
            "control_port": self.control_port,
            "rtsp_url": self.rtsp_url,
            "rtsp_backend": self._rtsp_backend,
            "rtsp_transport": self._rtsp_transport,
            "rtsp_connected": self.rtsp_connected,
            "rtsp_fps": round(self._rtsp_fps_ema, 1) if self.rtsp_connected else 0.0,
            "udp_connected": self.udp_connected,
            "frame_age_ms": round(self.get_latest_frame_age_ms(), 1) if self.rtsp_connected else None,
            "ac_power": is_on_ac_power(),
            "steering_trim_pct": self.steering_trim_pct,
            "left_steer_scale": self.left_steer_scale,
            "right_steer_scale": self.right_steer_scale,
            "inverse_servo_deadband_pct": self.inverse_servo_deadband_pct,
            "speed_scale": self.speed_scale,
            "min_move_speed_pct": self.min_move_speed_pct,
            "breakaway_kick_pct": self.breakaway_kick_pct,
            "last_error": self.last_error,
        }

    def close(self) -> None:
        """Stop threads safely (sending stop+center first) and close UDP socket."""
        self.emergency_stop()
        self._stop_event.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=0.2)
        if self._rtsp_thread is not None and self._rtsp_thread.is_alive():
            self._rtsp_thread.join(timeout=0.05)
        try:
            self._sock.close()
        except OSError:
            pass
