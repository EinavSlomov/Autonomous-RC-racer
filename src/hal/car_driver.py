"""Hardware Abstraction Layer (HAL) for simulation, mock testing, and physical RC car.

Routes all actuator commands (`wheel_pct` 0..100%, `speed_pct` 0..100%) through
a unified `VehicleInterface` configured via `config/hardware.yaml`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
import socket
from typing import Any
import httpx
import numpy as np
import yaml

from src.sim.fpv_simulator import FPVSimulator


class VehicleInterface(ABC):
    """Abstract actuator interface for all RC vehicle backends."""

    @abstractmethod
    def send_command(self, wheel_pct: float, speed_pct: float) -> None:
        """Send steering (0..100%, 50%=straight) and throttle (0..100%)."""

    def emergency_stop(self) -> None:
        """Immediately center steering and cut throttle to zero."""
        self.send_command(50.0, 0.0)

    def close(self) -> None:
        """Release any open sockets or client connections."""


class MockCarDriver(VehicleInterface):
    """In-memory mock driver for offline video processing and unit tests."""

    def __init__(self) -> None:
        self.last_wheel_pct: float = 50.0
        self.last_speed_pct: float = 0.0
        self.command_count: int = 0

    def send_command(self, wheel_pct: float, speed_pct: float) -> None:
        self.last_wheel_pct = float(np.clip(wheel_pct, 0.0, 100.0))
        self.last_speed_pct = float(np.clip(speed_pct, 0.0, 100.0))
        self.command_count += 1


class SimCarDriver(VehicleInterface):
    """Driver bound to the 2.5D FPVSimulator."""

    def __init__(self, simulator: FPVSimulator | None = None) -> None:
        self.simulator = simulator or FPVSimulator()
        self.last_wheel_pct: float = 50.0
        self.last_speed_pct: float = 0.0

    def send_command(self, wheel_pct: float, speed_pct: float) -> None:
        self.last_wheel_pct = float(np.clip(wheel_pct, 0.0, 100.0))
        self.last_speed_pct = float(np.clip(speed_pct, 0.0, 100.0))

    def step_simulation(self, dt: float = 1.0 / 30.0) -> None:
        """Advance simulator physics using the most recent actuator command."""
        self.simulator.step(self.last_wheel_pct, self.last_speed_pct, dt=dt)


class WiFiCarDriver(VehicleInterface):
    """UDP or HTTP JSON actuator driver for a physical Wi-Fi RC car."""

    def __init__(
        self,
        ip: str = "192.168.4.1",
        protocol: str = "udp",
        udp_port: int = 4210,
        http_port: int = 80,
        http_endpoint: str = "/api/control",
        timeout_sec: float = 0.15,
    ) -> None:
        self.ip = ip
        self.protocol = protocol.lower()
        self.udp_port = int(udp_port)
        self.http_port = int(http_port)
        self.http_endpoint = http_endpoint if http_endpoint.startswith("/") else f"/{http_endpoint}"
        self.timeout_sec = float(timeout_sec)

        self.last_wheel_pct: float = 50.0
        self.last_speed_pct: float = 0.0
        self.connected: bool = False
        self.last_error: str | None = None

        self._udp_sock: socket.socket | None = None
        self._http_client: httpx.Client | None = None

        if self.protocol == "udp":
            self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._udp_sock.settimeout(self.timeout_sec)
        elif self.protocol == "http":
            self._http_client = httpx.Client(
                base_url=f"http://{self.ip}:{self.http_port}",
                timeout=self.timeout_sec,
            )
        else:
            raise ValueError(f"Unsupported WiFiCarDriver protocol: {protocol}")

    def send_command(self, wheel_pct: float, speed_pct: float) -> None:
        self.last_wheel_pct = round(float(np.clip(wheel_pct, 0.0, 100.0)), 2)
        self.last_speed_pct = round(float(np.clip(speed_pct, 0.0, 100.0)), 2)
        payload = {"wheel": self.last_wheel_pct, "speed": self.last_speed_pct}

        try:
            if self.protocol == "udp" and self._udp_sock is not None:
                data = (json.dumps(payload) + "\n").encode("utf-8")
                self._udp_sock.sendto(data, (self.ip, self.udp_port))
            elif self.protocol == "http" and self._http_client is not None:
                resp = self._http_client.post(self.http_endpoint, json=payload)
                resp.raise_for_status()
            self.connected = True
            self.last_error = None
        except Exception as exc:  # noqa: BLE001 — keep control loop alive on transient Wi-Fi drop
            self.connected = False
            self.last_error = str(exc)

    def close(self) -> None:
        try:
            self.emergency_stop()
        except Exception:  # noqa: BLE001
            pass
        if self._udp_sock is not None:
            self._udp_sock.close()
            self._udp_sock = None
        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None


def create_driver(
    config_path: str | Path = "config/hardware.yaml",
    mode_override: str | None = None,
    simulator: FPVSimulator | None = None,
) -> VehicleInterface:
    """Instantiate the configured VehicleInterface from `config/hardware.yaml`."""
    cfg: dict[str, Any] = {}
    cfg_file = Path(config_path)
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    mode = (mode_override or str(cfg.get("mode", "sim"))).lower()
    if mode == "mock":
        return MockCarDriver()
    if mode == "sim":
        return SimCarDriver(simulator=simulator)
    if mode in ("udp", "http"):
        wifi = cfg.get("wifi_car", {})
        return WiFiCarDriver(
            ip=str(wifi.get("ip", "192.168.4.1")),
            protocol=mode,
            udp_port=int(wifi.get("udp_port", 4210)),
            http_port=int(wifi.get("http_port", 80)),
            http_endpoint=str(wifi.get("http_endpoint", "/api/control")),
            timeout_sec=float(wifi.get("timeout_sec", 0.15)),
        )
    raise ValueError(f"Unknown hardware mode in hardware.yaml: {mode}")
