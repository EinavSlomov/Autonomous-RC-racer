"""Lightweight UCB Contextual Bandit online parameter tuner.

Safely adapts cornering speed multiplier and Pure Pursuit lookahead offset
across completed laps based on lateral tracking error and off-track ratio,
strictly bounded by safety limits from config/control.yaml.
"""

from __future__ import annotations

from dataclasses import dataclass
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


class OnlineTuner:
    """Safe UCB1 optimizer for across-lap speed & lookahead adaptation."""

    def __init__(self, config: dict[str, Any] | None = None, config_path: str | Path = "config/control.yaml") -> None:
        if config is None:
            cfg_file = Path(config_path)
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as f:
                    full_cfg = yaml.safe_load(f) or {}
                config = full_cfg.get("online_tuner", {})
            else:
                config = {}

        self.enabled: bool = bool(config.get("enabled", True))
        self.ucb_exploration: float = float(config.get("ucb_exploration", 0.45))
        self.min_speed_bound: float = float(config.get("min_speed_multiplier_bound", 0.75))
        self.max_speed_bound: float = float(config.get("max_speed_multiplier_bound", 1.15))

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

        # Start on safe neutral baseline arm if available
        neutral_idx = 0
        for idx, arm in enumerate(self.arms):
            if abs(arm.speed_multiplier - 1.0) < 1e-3 and abs(arm.lookahead_offset_m) < 1e-3:
                neutral_idx = idx
                break
        self.current_arm_idx: int = neutral_idx

    def reset(self) -> None:
        """Reset bandit statistics while preserving arm definitions."""
        self.counts = [0] * len(self.arms)
        self.values = [0.0] * len(self.arms)
        self.total_pulls = 0

    def select_arm(self) -> tuple[int, TunerArm]:
        """Select the next parameter arm using UCB1 (or neutral if disabled)."""
        if not self.enabled:
            return self.current_arm_idx, self.arms[self.current_arm_idx]

        # Explore any untried arm first (starting from current neutral arm)
        if self.counts[self.current_arm_idx] == 0:
            return self.current_arm_idx, self.arms[self.current_arm_idx]

        for idx, cnt in enumerate(self.counts):
            if cnt == 0:
                self.current_arm_idx = idx
                return idx, self.arms[idx]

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
        return best_idx, self.arms[best_idx]

    def record_lap_outcome(
        self,
        arm_idx: int,
        mean_abs_lateral_error: float,
        off_track_ratio: float = 0.0,
        mean_speed_pct: float = 50.0,
    ) -> float:
        """Record lap telemetry and update UCB reward estimate in [0.0, 1.0]."""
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
        return reward

    def best_arm(self) -> TunerArm:
        """Return the arm with the highest empirical mean reward."""
        if self.total_pulls == 0:
            return self.arms[self.current_arm_idx]
        best_idx = max(range(len(self.arms)), key=lambda i: self.values[i] if self.counts[i] > 0 else -1.0)
        return self.arms[best_idx]

    def get_status(self) -> dict[str, Any]:
        """Return JSON-serializable summary of current tuner state."""
        cur = self.arms[self.current_arm_idx]
        best = self.best_arm()
        return {
            "enabled": self.enabled,
            "total_laps_tuned": self.total_pulls,
            "current_speed_multiplier": cur.speed_multiplier,
            "current_lookahead_offset_m": cur.lookahead_offset_m,
            "best_speed_multiplier": best.speed_multiplier,
            "best_lookahead_offset_m": best.lookahead_offset_m,
        }
