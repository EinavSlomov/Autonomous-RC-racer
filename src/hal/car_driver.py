"""Hardware Abstraction Layer (HAL) for simulation, mock testing, and physical Tech FPV Car.

Routes all actuator commands (`wheel_pct` 0..100%, `speed_pct` 0..100%) through
a unified `VehicleInterface`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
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
    if mode in ("live", "udp", "tech_fpv"):
        from src.hardware.tech_fpv_car import TechFPVCarDriver

        car = cfg.get("tech_fpv_car", {}) or cfg.get("network", {}) or {}
        return TechFPVCarDriver(
            car_ip=str(car.get("ip", car.get("car_ip", "172.16.11.1"))),
            control_port=int(car.get("udp_port", car.get("control_port", 23458))),
            rtsp_url=str(car.get("rtsp_url", "rtsp://172.16.11.1/live/ch00_1")),
            heartbeat_hz=float(car.get("heartbeat_hz", 25.0)),
            auto_start=True,
        )
    raise ValueError(f"Unknown hardware mode in hardware.yaml: {mode}")
