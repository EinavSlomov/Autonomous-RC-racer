"""Full SE(2) Kinematic Delay Predictor for latency-compensated autonomous control.

Integrates exact bicycle-model motion (dx_fwd_m, dy_right_m, dyaw_right_rad)
over the buffered command history covering `tau_s`, and applies the rigid SE(2)
transformation to the entire 2D metric path so 90/180-deg corners are accurately
compensated for the S13b 150-170 ms camera/Wi-Fi transport delay.
"""

from __future__ import annotations

from collections import deque
import math
import numpy as np


class KinematicStatePredictor:
    """SE(2) kinematic bicycle predictor over buffered actuator commands."""

    def __init__(
        self,
        wheelbase_m: float = 0.044,
        max_steer_rad: float = math.radians(19.0),
        max_history: int = 32,
    ) -> None:
        self.wheelbase_m = max(0.015, float(wheelbase_m))
        self.max_steer_rad = float(max_steer_rad)
        # Entries: (dt_s, steer_norm, speed_mps)
        self._history: deque[tuple[float, float, float]] = deque(maxlen=max_history)

    def reset(self) -> None:
        self._history.clear()

    def set_vehicle_profile(self, wheelbase_m: float, max_steer_rad: float) -> None:
        self.wheelbase_m = max(0.015, float(wheelbase_m))
        self.max_steer_rad = float(max_steer_rad)

    def push_command(self, dt_s: float, steer_norm: float, speed_mps: float) -> None:
        self._history.append((max(1e-4, float(dt_s)), float(np.clip(steer_norm, -1.0, 1.0)), max(0.0, float(speed_mps))))

    def predict_displacement(self, tau_s: float) -> tuple[float, float, float]:
        """Integrate bicycle kinematics over the newest `tau_s` seconds of commands.

        Returns (dx_fwd_m, dy_right_m, dyaw_right_rad) of the car since frame capture.
        """
        if tau_s <= 1e-3 or not self._history:
            return 0.0, 0.0, 0.0

        selected: list[tuple[float, float, float]] = []
        acc = 0.0
        for dt_i, st_i, v_i in reversed(self._history):
            if acc >= tau_s:
                break
            take_dt = min(dt_i, tau_s - acc)
            selected.append((take_dt, st_i, v_i))
            acc += take_dt
        selected.reverse()

        dx_fwd = 0.0
        dy_right = 0.0
        yaw = 0.0
        inv_l = 1.0 / max(0.015, self.wheelbase_m)
        for dt_i, st_i, v_i in selected:
            delta_i = st_i * self.max_steer_rad
            # Midpoint integration (RK2) for accurate arc propagation over large turns
            dyaw = v_i * inv_l * math.tan(delta_i) * dt_i
            yaw_mid = yaw + 0.5 * dyaw
            dx_fwd += v_i * math.cos(yaw_mid) * dt_i
            dy_right += v_i * math.sin(yaw_mid) * dt_i
            yaw += dyaw
        return dx_fwd, dy_right, yaw

    @staticmethod
    def transform_path_to_current_pose(
        path_m: np.ndarray,
        dx_fwd_m: float,
        dy_right_m: float,
        dyaw_right_rad: float,
    ) -> np.ndarray:
        """Transform 2D metric path [(x_right_m, z_forward_m)] from capture pose to current pose."""
        if path_m.size == 0 or (abs(dx_fwd_m) < 1e-5 and abs(dy_right_m) < 1e-5 and abs(dyaw_right_rad) < 1e-5):
            return path_m
        x_rel = path_m[:, 0] - dy_right_m
        z_rel = path_m[:, 1] - dx_fwd_m
        cd = math.cos(dyaw_right_rad)
        sd = math.sin(dyaw_right_rad)
        # Rotate frame by +dyaw_right (world points rotate by -dyaw_right in car frame)
        x_now = cd * x_rel - sd * z_rel
        z_now = sd * x_rel + cd * z_rel
        return np.stack([x_now, z_now], axis=1).astype(np.float32)
