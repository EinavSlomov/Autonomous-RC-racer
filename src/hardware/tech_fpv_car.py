"""Hardware driver for the physical Tech FPV Car (RTSP video + 16-byte UDP control).

Protocol reverse-engineered in naomital/my-car-control (beginner_car_control.py):
- Car IP: 172.16.11.1
- RTSP Video: rtsp://172.16.11.1/live/ch00_1
- Control Port: UDP 23458 (~20 Hz heartbeat)
- 16-byte packet: ca 47 d5 00 00 00 00 00 66 [steer] [throttle] 80 00 00 [xor_chk] 99
"""

from __future__ import annotations

from pathlib import Path
import os
import shutil
import socket
import subprocess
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

STEERING_MIN = 0x40   # 64  (full left, Wheel = 0%)
STEERING_CENTER = 0x80  # 128 (straight, Wheel = 50%)
STEERING_MAX = 0xC0   # 192 (full right, Wheel = 100%)
THROTTLE_STOP = 0x80  # 128 (motor off, Speed = 0%)
THROTTLE_MAX = 0xFF   # 255 (full forward throttle, Speed = 100%)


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
    """Thread-safe UDP (~20 Hz heartbeat) + low-latency RTSP driver for Tech FPV Car."""

    def __init__(
        self,
        car_ip: str = "172.16.11.1",
        control_port: int = 23458,
        rtsp_url: str = "rtsp://172.16.11.1/live/ch00_1",
        heartbeat_hz: float = 40.0,
        throttle_max_delta: int = 127,
        steering_trim_pct: float = 0.0,
        speed_scale: float = 1.0,
        config_path: str | Path | None = None,
        auto_start: bool = True,
    ) -> None:
        if config_path is not None and Path(config_path).exists():
            with Path(config_path).open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            car_ip = str(cfg.get("car_ip", car_ip))
            control_port = int(cfg.get("control_port", control_port))
            rtsp_url = str(cfg.get("rtsp_url", rtsp_url))
            throttle_max_delta = int(cfg.get("car_throttle_max_delta", throttle_max_delta))
            cal = cfg.get("hardware_calibration", {}) or {}
            steering_trim_pct = float(cal.get("steering_trim_pct", steering_trim_pct))
            speed_scale = float(cal.get("speed_scale", speed_scale))

        self.car_ip = car_ip
        self.control_port = int(control_port)
        self.rtsp_url = rtsp_url
        self.heartbeat_interval = 1.0 / max(1.0, float(heartbeat_hz))
        self.throttle_max_delta = int(throttle_max_delta)
        self.steering_trim_pct: float = float(np.clip(steering_trim_pct, -20.0, 20.0))
        self.speed_scale: float = float(np.clip(speed_scale, 0.5, 1.5))

        self.last_wheel_pct: float = 50.0
        self.last_speed_pct: float = 0.0
        self.udp_connected: bool = False
        self.rtsp_connected: bool = False
        self.last_error: str | None = None

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(0.1)

        self._latest_frame: np.ndarray | None = None
        self._latest_frame_ts: float = 0.0
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._hb_thread: threading.Thread | None = None
        self._rtsp_thread: threading.Thread | None = None

        if auto_start:
            self.start()

    def start(self) -> None:
        """Start the ~20 Hz UDP heartbeat thread and RTSP capture thread."""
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
            self.udp_connected = True
            self.last_error = None
        except OSError as exc:
            self.udp_connected = False
            self.last_error = str(exc)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._lock:
                w = self.last_wheel_pct
                s = self.last_speed_pct
            self._send_udp_now(w, s)
            self._stop_event.wait(self.heartbeat_interval)

    @staticmethod
    def _find_ffmpeg() -> str | None:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        try:
            import imageio_ffmpeg

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def _read_exact(self, stream: Any, buf: bytearray) -> bool:
        mv = memoryview(buf)
        offset = 0
        total = len(buf)
        while offset < total and not self._stop_event.is_set():
            n = stream.readinto(mv[offset:])
            if not n:
                return False
            offset += n
        return offset == total

    def _rtsp_loop(self) -> None:
        ffmpeg_exe = self._find_ffmpeg()
        frame_w, frame_h = 848, 478
        yuv_bytes = frame_w * frame_h * 3 // 2
        yuv_buf = bytearray(yuv_bytes)

        ffmpeg_fails = 0
        while not self._stop_event.is_set():
            # Fast 250ms TCP port-554 reachability check so offline mode switches never stall 30s on FFmpeg
            try:
                probe = socket.create_connection((self.car_ip, 554), timeout=0.25)
                probe.close()
            except OSError:
                self.rtsp_connected = False
                self._stop_event.wait(0.8)
                continue

            if ffmpeg_exe and ffmpeg_fails < 2:
                cmd = [
                    ffmpeg_exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-rtsp_transport",
                    "udp",
                    "-fflags",
                    "nobuffer",
                    "-flags",
                    "low_delay",
                    "-max_delay",
                    "0",
                    "-probesize",
                    "32768",
                    "-analyzeduration",
                    "200000",
                    "-i",
                    self.rtsp_url,
                    "-an",
                    "-sn",
                    "-vf",
                    f"scale={frame_w}:{frame_h}",
                    "-pix_fmt",
                    "yuv420p",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ]
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                    creationflags=creation_flags,
                )
                self._ffmpeg_proc = proc
                assert proc.stdout is not None
                got_any = False
                try:
                    while not self._stop_event.is_set():
                        if not self._read_exact(proc.stdout, yuv_buf):
                            self.rtsp_connected = False
                            break
                        got_any = True
                        ffmpeg_fails = 0
                        yuv = np.frombuffer(yuv_buf, dtype=np.uint8).reshape((frame_h * 3 // 2, frame_w))
                        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                        with self._lock:
                            self._latest_frame = bgr
                            self._latest_frame_ts = time.perf_counter()
                        self.rtsp_connected = True
                finally:
                    self._ffmpeg_proc = None
                    if not got_any:
                        ffmpeg_fails += 1
                    try:
                        proc.kill()
                        proc.wait(timeout=0.2)
                    except Exception:
                        pass
            else:
                os.environ.setdefault(
                    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
                    "rtsp_transport;udp|fflags;nobuffer|flags;low_delay|max_delay;0",
                )
                cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                if not cap.isOpened():
                    cap.release()
                    cap = cv2.VideoCapture(self.rtsp_url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    self.rtsp_connected = False
                    cap.release()
                    self._stop_event.wait(1.0)
                    continue
                self.rtsp_connected = True
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        self.rtsp_connected = False
                        break
                    with self._lock:
                        self._latest_frame = frame
                        self._latest_frame_ts = time.perf_counter()
                    self.rtsp_connected = True
                cap.release()

            if not self._stop_event.is_set():
                self._stop_event.wait(0.3)

    def update_calibration(
        self,
        steering_trim_pct: float | None = None,
        speed_scale: float | None = None,
    ) -> None:
        """Update hardware steering trim and speed scale safely at runtime."""
        with self._lock:
            if steering_trim_pct is not None:
                self.steering_trim_pct = float(np.clip(steering_trim_pct, -20.0, 20.0))
            if speed_scale is not None:
                self.speed_scale = float(np.clip(speed_scale, 0.5, 1.5))

    def send_command(self, wheel_pct: float, speed_pct: float) -> None:
        """Apply hardware trim/scale, update state, and immediately transmit a UDP packet."""
        with self._lock:
            raw_w = float(np.clip(wheel_pct, 0.0, 100.0))
            raw_s = float(np.clip(speed_pct, 0.0, 100.0))
            self.last_wheel_pct = float(np.clip(raw_w + self.steering_trim_pct, 0.0, 100.0))
            self.last_speed_pct = float(np.clip(raw_s * self.speed_scale, 0.0, 100.0)) if raw_s > 0.0 else 0.0
            w, s = self.last_wheel_pct, self.last_speed_pct
        self._send_udp_now(w, s)

    def set_command(self, wheel_pct: float, speed_pct: float) -> None:
        """Alias for send_command()."""
        self.send_command(wheel_pct, speed_pct)

    def emergency_stop(self) -> None:
        """Immediately cut throttle to 0%, center steering to 50%, and repeat UDP stop."""
        with self._lock:
            self.last_wheel_pct = 50.0
            self.last_speed_pct = 0.0
        for _ in range(5):
            self._send_udp_now(50.0, 0.0)
            time.sleep(0.01)

    def get_latest_frame_age_ms(self) -> float:
        """Return age in milliseconds of the most recent RTSP frame (inf if none)."""
        with self._lock:
            if not self.rtsp_connected or self._latest_frame_ts <= 0.0:
                return float("inf")
            return (time.perf_counter() - self._latest_frame_ts) * 1000.0

    def get_latest_frame(self) -> np.ndarray:
        """Return latest live RTSP frame, or a clean standby placeholder if disconnected."""
        with self._lock:
            if self._latest_frame is not None and self.rtsp_connected:
                frame = self._latest_frame
                if frame.shape[:2] != (478, 848):
                    return cv2.resize(frame, (848, 478), interpolation=cv2.INTER_LINEAR)
                return frame.copy()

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

    def get_status(self) -> dict[str, Any]:
        return {
            "car_ip": self.car_ip,
            "control_port": self.control_port,
            "rtsp_url": self.rtsp_url,
            "rtsp_connected": self.rtsp_connected,
            "udp_connected": self.udp_connected,
            "steering_trim_pct": self.steering_trim_pct,
            "speed_scale": self.speed_scale,
            "last_error": self.last_error,
        }

    def close(self) -> None:
        """Stop threads safely (sending stop+center first) and close UDP socket."""
        self.emergency_stop()
        self._stop_event.set()
        proc = self._ffmpeg_proc
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=0.2)
        if self._rtsp_thread is not None and self._rtsp_thread.is_alive():
            self._rtsp_thread.join(timeout=0.05)
        try:
            self._sock.close()
        except OSError:
            pass
