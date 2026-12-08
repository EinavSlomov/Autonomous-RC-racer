"""Lightweight UCB Contextual Bandit online parameter tuner.

Safely adapts cornering speed multiplier and Pure Pursuit lookahead offset
across completed laps based on lateral tracking error and off-track ratio,
strictly bounded by safety limits from config/control.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import yaml


@dataclass(frozen=True)
class TunerArm:
    """A single bounded parameter configuration arm."""

    speed_multiplier: float
    lookahead_offset_m: float
    apex_bias_ratio: float = 0.14


class OnlineTuner:
    """Safe UCB1 + intra-lap adaptive optimizer for speed, lookahead, and apex bias."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config/control.yaml",
        learned_params_path: str | Path | None = None,
    ) -> None:
        default_persist_path: str | Path | None = None
        if config is None:
            cfg_file = Path(config_path)
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as f:
                    full_cfg = yaml.safe_load(f) or {}
                config = full_cfg.get("online_tuner", {})
            else:
                config = {}
            default_persist_path = config.get("learned_params_path", "config/learned_params.json")
        else:
            default_persist_path = config.get("learned_params_path", None)

        persist_target = learned_params_path if learned_params_path is not None else default_persist_path
        self.learned_params_path: Path | None = Path(persist_target) if persist_target else None

        self.enabled: bool = bool(config.get("enabled", True))
        self.ucb_exploration: float = float(config.get("ucb_exploration", 0.45))
        self.min_speed_bound: float = float(config.get("min_speed_multiplier_bound", 0.75))
        self.max_speed_bound: float = float(config.get("max_speed_multiplier_bound", 1.15))
        self.min_apex_bound: float = 0.0
        self.max_apex_bound: float = 0.20

        raw_speeds = config.get("speed_multipliers", [0.85, 0.95, 1.0, 1.08, 1.15])
        raw_lookaheads = config.get("lookahead_offsets_m", [-0.05, 0.0, 0.05, 0.10])

        # Build strictly bounded candidate arms
        arms: list[TunerArm] = []
        for sp in raw_speeds:
            sp_clamped = float(np.clip(float(sp), self.min_speed_bound, self.max_speed_bound))
            for la in raw_lookaheads:
                la_clamped = float(np.clip(float(la), -0.10, 0.15))
                arm = TunerArm(speed_multiplier=round(sp_clamped, 4), lookahead_offset_m=round(la_clamped, 4))
                if arm not in arms:
                    arms.append(arm)

        self.arms: list[TunerArm] = arms or [TunerArm(1.0, 0.0)]
        self.counts: list[int] = [0] * len(self.arms)
        self.values: list[float] = [0.0] * len(self.arms)
        self.total_pulls: int = 0
        self.intra_lap_updates: int = 0

        # Start on safe neutral baseline arm if available
        neutral_idx = 0
        for idx, arm in enumerate(self.arms):
            if abs(arm.speed_multiplier - 1.0) < 1e-3 and abs(arm.lookahead_offset_m) < 1e-3:
                neutral_idx = idx
                break
        self._neutral_idx: int = neutral_idx
        self.current_arm_idx: int = neutral_idx

        # Live intra-lap adaptive parameters (strictly bounded)
        self.live_speed_multiplier: float = self.arms[self.current_arm_idx].speed_multiplier
        self.live_lookahead_offset_m: float = self.arms[self.current_arm_idx].lookahead_offset_m
        self.live_apex_bias_ratio: float = self.arms[self.current_arm_idx].apex_bias_ratio

        if self.enabled and self.learned_params_path is not None:
            self.load_learned_params()

    def reset(self) -> None:
        """Reset bandit statistics while preserving arm definitions."""
        self.counts = [0] * len(self.arms)
        self.values = [0.0] * len(self.arms)
        self.total_pulls = 0
        self.intra_lap_updates = 0
        self.current_arm_idx = self._neutral_idx
        self.live_speed_multiplier = self.arms[self._neutral_idx].speed_multiplier
        self.live_lookahead_offset_m = self.arms[self._neutral_idx].lookahead_offset_m
        self.live_apex_bias_ratio = self.arms[self._neutral_idx].apex_bias_ratio

    def select_arm(self) -> tuple[int, TunerArm]:
        """Select the next parameter arm using UCB1 (or neutral if disabled)."""
        if not self.enabled:
            return self.current_arm_idx, self.arms[self.current_arm_idx]

        # Explore any untried arm first (starting from current neutral arm)
        if self.counts[self.current_arm_idx] == 0:
            arm = self.arms[self.current_arm_idx]
            self.live_speed_multiplier = arm.speed_multiplier
            self.live_lookahead_offset_m = arm.lookahead_offset_m
            self.live_apex_bias_ratio = arm.apex_bias_ratio
            return self.current_arm_idx, arm

        for idx, cnt in enumerate(self.counts):
            if cnt == 0:
                self.current_arm_idx = idx
                arm = self.arms[idx]
                self.live_speed_multiplier = arm.speed_multiplier
                self.live_lookahead_offset_m = arm.lookahead_offset_m
                self.live_apex_bias_ratio = arm.apex_bias_ratio
                return idx, arm

        # UCB1 selection
        best_idx = 0
        best_score = -1e9
        log_total = math.log(max(1, self.total_pulls))
        for idx in range(len(self.arms)):
            bonus = self.ucb_exploration * math.sqrt(log_total / self.counts[idx])
            score = self.values[idx] + bonus
            if score > best_score:
                best_score = score
                best_idx = idx

        self.current_arm_idx = best_idx
        arm = self.arms[best_idx]
        self.live_speed_multiplier = arm.speed_multiplier
        self.live_lookahead_offset_m = arm.lookahead_offset_m
        self.live_apex_bias_ratio = arm.apex_bias_ratio
        return best_idx, arm

    def record_segment_outcome(
        self,
        mean_abs_lateral_error: float,
        steering_oscillation: float = 0.0,
        off_track_ratio: float = 0.0,
        mean_speed_pct: float = 50.0,
    ) -> dict[str, float]:
        """Evaluate a ~45-frame micro-segment and adapt speed, lookahead, and apex bias live."""
        err_penalty = min(1.0, abs(float(mean_abs_lateral_error)) * 1.4)
        osc_penalty = min(1.0, max(0.0, float(steering_oscillation)) * 2.5)
        off_penalty = min(1.0, max(0.0, float(off_track_ratio)) * 3.0)
        speed_bonus = float(np.clip(mean_speed_pct / 100.0, 0.0, 1.0))

        reward = float(
            np.clip(
                0.45 * (1.0 - err_penalty)
                + 0.25 * speed_bonus
                + 0.15 * (1.0 - osc_penalty)
                + 0.15 * (1.0 - off_penalty)
                - 0.45 * off_penalty,
                0.0,
                1.0,
            )
        )

        if not self.enabled:
            return {
                "speed_multiplier": self.live_speed_multiplier,
                "lookahead_offset_m": self.live_lookahead_offset_m,
                "apex_bias_ratio": self.live_apex_bias_ratio,
                "reward": reward,
            }

        # Gently update current arm estimate with segment feedback
        idx = self.current_arm_idx
        if self.counts[idx] == 0:
            self.values[idx] = reward
        else:
            self.values[idx] += 0.25 * (reward - self.values[idx])

        # Live bounded adaptation during the lap (including Lap 0)
        if off_track_ratio > 0.05 or mean_abs_lateral_error > 0.45 or steering_oscillation > 0.22:
            self.live_speed_multiplier -= 0.04
            self.live_lookahead_offset_m += 0.02
            self.live_apex_bias_ratio -= 0.02
        elif off_track_ratio == 0.0 and mean_abs_lateral_error < 0.24 and steering_oscillation < 0.12:
            self.live_speed_multiplier += 0.03
            self.live_apex_bias_ratio += 0.015

        self.live_speed_multiplier = round(
            float(np.clip(self.live_speed_multiplier, self.min_speed_bound, self.max_speed_bound)), 4
        )
        self.live_lookahead_offset_m = round(
            float(np.clip(self.live_lookahead_offset_m, -0.10, 0.15)), 4
        )
        self.live_apex_bias_ratio = round(
            float(np.clip(self.live_apex_bias_ratio, self.min_apex_bound, self.max_apex_bound)), 4
        )
        self.intra_lap_updates += 1

        return {
            "speed_multiplier": self.live_speed_multiplier,
            "lookahead_offset_m": self.live_lookahead_offset_m,
            "apex_bias_ratio": self.live_apex_bias_ratio,
            "reward": reward,
        }

    def record_lap_outcome(
        self,
        arm_idx: int,
        mean_abs_lateral_error: float,
        off_track_ratio: float = 0.0,
        mean_speed_pct: float = 50.0,
    ) -> float:
        """Record lap telemetry, update UCB reward estimate in [0.0, 1.0], and persist."""
        if arm_idx < 0 or arm_idx >= len(self.arms):
            raise IndexError(f"Invalid arm_idx {arm_idx}")

        err_penalty = min(1.0, abs(float(mean_abs_lateral_error)) * 1.4)
        off_penalty = min(1.0, max(0.0, float(off_track_ratio)) * 3.0)
        speed_bonus = float(np.clip(mean_speed_pct / 100.0, 0.0, 1.0))

        # Reward favors clean tracking and higher safe speed
        reward = float(np.clip(0.55 * (1.0 - err_penalty) + 0.30 * speed_bonus + 0.15 * (1.0 - off_penalty) - 0.5 * off_penalty, 0.0, 1.0))

        self.total_pulls += 1
        self.counts[arm_idx] += 1
        n = self.counts[arm_idx]
        self.values[arm_idx] += (reward - self.values[arm_idx]) / n
        if self.enabled and self.learned_params_path is not None:
            self.save_learned_params()
        return reward

    def best_arm(self) -> TunerArm:
        """Return the arm with the highest empirical mean reward."""
        if self.total_pulls == 0:
            return self.arms[self.current_arm_idx]
        best_idx = max(range(len(self.arms)), key=lambda i: self.values[i] if self.counts[i] > 0 else -1.0)
        return self.arms[best_idx]

    def save_learned_params(self) -> None:
        """Persist best-performing tuned parameters and UCB state to JSON."""
        if self.learned_params_path is None:
            return
        best = self.best_arm()
        payload = {
            "total_pulls": self.total_pulls,
            "intra_lap_updates": self.intra_lap_updates,
            "current_arm_idx": self.current_arm_idx,
            "best_speed_multiplier": best.speed_multiplier,
            "best_lookahead_offset_m": best.lookahead_offset_m,
            "best_apex_bias_ratio": self.live_apex_bias_ratio,
            "live_speed_multiplier": self.live_speed_multiplier,
            "live_lookahead_offset_m": self.live_lookahead_offset_m,
            "counts": self.counts,
            "values": [round(float(v), 6) for v in self.values],
        }
        self.learned_params_path.parent.mkdir(parents=True, exist_ok=True)
        self.learned_params_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_learned_params(self) -> bool:
        """Load persisted tuned parameters on startup if available."""
        if self.learned_params_path is None or not self.learned_params_path.exists():
            return False
        try:
            data = json.loads(self.learned_params_path.read_text(encoding="utf-8"))
            counts = data.get("counts")
            values = data.get("values")
            if isinstance(counts, list) and len(counts) == len(self.arms):
                self.counts = [int(c) for c in counts]
            if isinstance(values, list) and len(values) == len(self.arms):
                self.values = [float(v) for v in values]
            self.total_pulls = int(data.get("total_pulls", sum(self.counts)))
            self.intra_lap_updates = int(data.get("intra_lap_updates", 0))
            if self.total_pulls > 0:
                best_idx = max(range(len(self.arms)), key=lambda i: self.values[i] if self.counts[i] > 0 else -1.0)
                self.current_arm_idx = best_idx
            self.live_speed_multiplier = float(
                np.clip(
                    data.get("live_speed_multiplier", self.arms[self.current_arm_idx].speed_multiplier),
                    self.min_speed_bound,
                    self.max_speed_bound,
                )
            )
            self.live_lookahead_offset_m = float(
                np.clip(
                    data.get("live_lookahead_offset_m", self.arms[self.current_arm_idx].lookahead_offset_m),
                    -0.10,
                    0.15,
                )
            )
            self.live_apex_bias_ratio = float(
                np.clip(
                    data.get("best_apex_bias_ratio", self.arms[self.current_arm_idx].apex_bias_ratio),
                    self.min_apex_bound,
                    self.max_apex_bound,
                )
            )
            return True
        except Exception:  # noqa: BLE001
            return False

    def reset_learned_params(self) -> None:
        """Clear bandit history and delete persisted learned_params.json."""
        self.reset()
        if self.learned_params_path is not None and self.learned_params_path.exists():
            self.learned_params_path.unlink()

    def get_status(self) -> dict[str, Any]:
        """Return JSON-serializable summary of current tuner state."""
        best = self.best_arm()
        return {
            "enabled": self.enabled,
            "total_laps_tuned": self.total_pulls,
            "intra_lap_updates": self.intra_lap_updates,
            "current_speed_multiplier": self.live_speed_multiplier,
            "current_lookahead_offset_m": self.live_lookahead_offset_m,
            "current_apex_bias_ratio": self.live_apex_bias_ratio,
            "best_speed_multiplier": best.speed_multiplier,
            "best_lookahead_offset_m": best.lookahead_offset_m,
            "has_learned_params": bool(self.learned_params_path and self.learned_params_path.exists()),
        }
