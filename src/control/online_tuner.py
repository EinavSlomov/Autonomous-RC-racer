"""Safe Constrained Online Parameter Learner (UCB1 + Cross-Lap / Cross-Run SafeOpt-Style Optimizer).

Key guarantees:
- Strict context isolation per (mode + surface/layout) so simulator speeds NEVER leak to Live Car.
- Monotonic safety barrier: any curb violation or off-track event blocks speed increases and
  triggers safe backoff toward the best known-safe configuration.
- Tunes ONLY actively wired controller parameters (speed_multiplier, lookahead_offset_m,
  steering_gain, max_speed_cap_pct, max_lateral_accel_mps2, live_transport_latency_s).
- Respects control.yaml defaults (never overrides apex_bias_ratio=0.0).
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
    apex_bias_ratio: float = 0.0


class OnlineTuner:
    """Context-isolated safe UCB1 + cross-run autonomous learner."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path = "config/control.yaml",
        learned_params_path: str | Path | None = None,
        context_key: str = "default",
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
        self.context_key: str = str(context_key)

        self.enabled: bool = bool(config.get("enabled", True))
        self.ucb_exploration: float = float(config.get("ucb_exploration", 0.40))
        self.min_speed_bound: float = float(config.get("min_speed_multiplier_bound", 0.82))
        self.max_speed_bound: float = float(config.get("max_speed_multiplier_bound", 1.18))
        self.min_apex_bound: float = 0.0
        self.max_apex_bound: float = 0.06

        raw_speeds = config.get("speed_multipliers", [0.85, 0.95, 1.0, 1.08, 1.15])
        raw_lookaheads = config.get("lookahead_offsets_m", [-0.03, 0.0, 0.03, 0.06])

        arms: list[TunerArm] = []
        for sp in raw_speeds:
            sp_clamped = float(np.clip(float(sp), self.min_speed_bound, self.max_speed_bound))
            for la in raw_lookaheads:
                la_clamped = float(np.clip(float(la), -0.10, 0.15))
                arm = TunerArm(speed_multiplier=round(sp_clamped, 4), lookahead_offset_m=round(la_clamped, 4), apex_bias_ratio=0.0)
                if arm not in arms:
                    arms.append(arm)

        self.arms: list[TunerArm] = arms or [TunerArm(1.0, 0.0, 0.0)]
        neutral_idx = 0
        for idx, arm in enumerate(self.arms):
            if abs(arm.speed_multiplier - 1.0) < 1e-3 and abs(arm.lookahead_offset_m) < 1e-3:
                neutral_idx = idx
                break
        self._neutral_idx: int = neutral_idx

        self._profiles: dict[str, dict[str, Any]] = {}
        self._init_blank_state()

        if self.enabled and self.learned_params_path is not None:
            self.load_learned_params()

    def _init_blank_state(self) -> None:
        self.counts: list[int] = [0] * len(self.arms)
        self.values: list[float] = [0.0] * len(self.arms)
        self.total_pulls: int = 0
        self.intra_lap_updates: int = 0
        self.current_arm_idx: int = self._neutral_idx
        self.live_speed_multiplier: float = self.arms[self._neutral_idx].speed_multiplier
        self.live_lookahead_offset_m: float = self.arms[self._neutral_idx].lookahead_offset_m
        self.live_apex_bias_ratio: float = self.arms[self._neutral_idx].apex_bias_ratio
        self.runs_optimized: int = 0
        self.best_run_score: float = -1.0
        self.best_run_params: dict[str, float] = {}
        self.last_run_score: float = 0.0
        self.last_optimization_note: str = "Ready"
        self.run_history: list[dict[str, Any]] = []

    def _export_active_profile(self) -> dict[str, Any]:
        best = self.best_arm()
        return {
            "total_pulls": self.total_pulls,
            "intra_lap_updates": self.intra_lap_updates,
            "current_arm_idx": self.current_arm_idx,
            "best_speed_multiplier": best.speed_multiplier,
            "best_lookahead_offset_m": best.lookahead_offset_m,
            "best_apex_bias_ratio": self.live_apex_bias_ratio,
            "live_speed_multiplier": self.live_speed_multiplier,
            "live_lookahead_offset_m": self.live_lookahead_offset_m,
            "counts": list(self.counts),
            "values": [round(float(v), 6) for v in self.values],
            "runs_optimized": self.runs_optimized,
            "best_run_score": self.best_run_score,
            "best_run_params": dict(self.best_run_params),
            "last_run_score": self.last_run_score,
            "last_optimization_note": self.last_optimization_note,
            "run_history": list(self.run_history[-30:]),
        }

    def _apply_profile_dict(self, data: dict[str, Any]) -> None:
        self._init_blank_state()
        counts = data.get("counts")
        values = data.get("values")
        if isinstance(counts, list) and len(counts) == len(self.arms):
            self.counts = [int(c) for c in counts]
        if isinstance(values, list) and len(values) == len(self.arms):
            self.values = [float(v) for v in values]
        self.total_pulls = int(data.get("total_pulls", sum(self.counts)))
        self.intra_lap_updates = int(data.get("intra_lap_updates", 0))
        if self.total_pulls > 0:
            self.current_arm_idx = max(range(len(self.arms)), key=lambda i: self.values[i] if self.counts[i] > 0 else -1.0)
        self.live_speed_multiplier = float(
            np.clip(data.get("live_speed_multiplier", self.arms[self.current_arm_idx].speed_multiplier), self.min_speed_bound, self.max_speed_bound)
        )
        self.live_lookahead_offset_m = float(
            np.clip(data.get("live_lookahead_offset_m", self.arms[self.current_arm_idx].lookahead_offset_m), -0.10, 0.15)
        )
        self.live_apex_bias_ratio = float(
            np.clip(data.get("best_apex_bias_ratio", 0.0), self.min_apex_bound, self.max_apex_bound)
        )
        self.runs_optimized = int(data.get("runs_optimized", 0))
        self.best_run_score = float(data.get("best_run_score", -1.0))
        if isinstance(data.get("best_run_params"), dict):
            self.best_run_params = {k: float(v) for k, v in data["best_run_params"].items()}
        self.last_run_score = float(data.get("last_run_score", 0.0))
        self.last_optimization_note = str(data.get("last_optimization_note", "Loaded"))
        if isinstance(data.get("run_history"), list):
            self.run_history = data["run_history"][-30:]

    def set_context(self, context_key: str) -> None:
        """Switch active learning profile (isolates Live Car vs Simulator & track surfaces)."""
        key = str(context_key)
        if key == self.context_key:
            return
        self._profiles[self.context_key] = self._export_active_profile()
        self.context_key = key
        if key in self._profiles:
            self._apply_profile_dict(self._profiles[key])
        else:
            self._init_blank_state()

    def reset(self) -> None:
        """Reset bandit & run history for active context while preserving arm definitions."""
        self._init_blank_state()
        self.last_optimization_note = "Reset"
        self._profiles[self.context_key] = self._export_active_profile()

    def select_arm(self) -> tuple[int, TunerArm]:
        """Select the next parameter arm using UCB1 (or neutral if disabled)."""
        if not self.enabled:
            return self.current_arm_idx, self.arms[self.current_arm_idx]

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
        curb_violations: int = 0,
    ) -> dict[str, float]:
        """Evaluate a micro-segment and adapt speed/lookahead with strict curb-safety guard."""
        err_penalty = min(1.0, abs(float(mean_abs_lateral_error)) * 1.4)
        osc_penalty = min(1.0, max(0.0, float(steering_oscillation)) * 2.5)
        off_penalty = min(1.0, max(0.0, float(off_track_ratio)) * 3.0)
        curb_penalty = min(1.0, max(0, int(curb_violations)) * 0.25)
        speed_bonus = float(np.clip(mean_speed_pct / 100.0, 0.0, 1.0))

        reward = float(
            np.clip(
                0.42 * (1.0 - err_penalty)
                + 0.25 * speed_bonus
                + 0.18 * (1.0 - osc_penalty)
                + 0.15 * (1.0 - off_penalty)
                - 0.45 * off_penalty
                - 0.40 * curb_penalty,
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

        idx = self.current_arm_idx
        if self.counts[idx] == 0:
            self.values[idx] = reward
        else:
            self.values[idx] += 0.25 * (reward - self.values[idx])

        # Monotonic safety: curb hits / off-track reduce speed ONLY (longer lookahead causes more corner-cutting!)
        if curb_violations > 0 or off_track_ratio > 0.02 or mean_abs_lateral_error > 0.42:
            self.live_speed_multiplier -= 0.04
        elif steering_oscillation > 0.20:
            self.live_speed_multiplier -= 0.03
            self.live_lookahead_offset_m += 0.006
        elif curb_violations == 0 and off_track_ratio == 0.0 and mean_abs_lateral_error < 0.22 and steering_oscillation < 0.12:
            self.live_speed_multiplier += 0.025
            self.live_lookahead_offset_m *= 0.82

        self.live_speed_multiplier = round(
            float(np.clip(self.live_speed_multiplier, self.min_speed_bound, self.max_speed_bound)), 4
        )
        self.live_lookahead_offset_m = round(
            float(np.clip(self.live_lookahead_offset_m, -0.03, 0.04)), 4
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
        curb_violations: int = 0,
    ) -> float:
        """Record lap telemetry, update UCB reward estimate in [0.0, 1.0], and persist."""
        if arm_idx < 0 or arm_idx >= len(self.arms):
            raise IndexError(f"Invalid arm_idx {arm_idx}")

        err_penalty = min(1.0, abs(float(mean_abs_lateral_error)) * 1.4)
        off_penalty = min(1.0, max(0.0, float(off_track_ratio)) * 3.0)
        curb_penalty = min(1.0, max(0, int(curb_violations)) * 0.20)
        speed_bonus = float(np.clip(mean_speed_pct / 100.0, 0.0, 1.0))

        reward = float(
            np.clip(
                0.50 * (1.0 - err_penalty)
                + 0.30 * speed_bonus
                + 0.20 * (1.0 - off_penalty)
                - 0.50 * off_penalty
                - 0.35 * curb_penalty,
                0.0,
                1.0,
            )
        )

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

    def optimize_from_run(
        self,
        *,
        mean_abs_lateral_error: float,
        steering_oscillation: float,
        lane_lock_ratio: float,
        recovery_ratio: float,
        mean_speed_pct: float,
        current_steering_gain: float,
        current_max_speed_cap_pct: float,
        current_latency_s: float,
        current_a_lat_mps2: float = 0.95,
        curb_violations: int = 0,
        lap_time_s: float | None = None,
        mode: str = "live",
    ) -> dict[str, Any]:
        """SafeOpt-style cross-run / cross-lap optimizer with hard curb-safety constraint."""
        err_pen = min(1.0, abs(float(mean_abs_lateral_error)) * 1.6)
        osc_pen = min(1.0, max(0.0, float(steering_oscillation)) * 3.0)
        lock_ok = float(np.clip(lane_lock_ratio, 0.0, 1.0))
        rec_pen = min(1.0, max(0.0, float(recovery_ratio)) * 3.0)
        curb_pen = min(1.0, max(0, int(curb_violations)) * 0.15)
        spd_norm = float(np.clip(mean_speed_pct / (42.0 if mode == "live" else 65.0), 0.0, 1.0))

        score = round(
            float(
                np.clip(
                    100.0
                    * (
                        0.34 * (1.0 - err_pen)
                        + 0.22 * (1.0 - osc_pen)
                        + 0.20 * lock_ok
                        + 0.24 * spd_norm
                        - 0.30 * rec_pen
                        - 0.35 * curb_pen
                    ),
                    0.0,
                    100.0,
                )
            ),
            2,
        )

        new_gain = float(current_steering_gain)
        new_cap = float(current_max_speed_cap_pct)
        new_lat = float(current_latency_s)
        new_alat = float(current_a_lat_mps2)
        max_cap_ceiling = 50.0 if mode == "live" else 65.0
        note = "Steady"

        if curb_violations > 0 or recovery_ratio > 0.05:
            # Hard safety constraint: NEVER increase speed after curb hit / off-track!
            new_cap -= 1.5
            new_alat *= 0.92
            if self.best_run_params:
                new_gain = 0.5 * new_gain + 0.5 * float(self.best_run_params.get("steering_gain", new_gain))
            note = f"Safe backoff ({curb_violations} curb hits -> speed-, grip-)"
        elif self.best_run_score > 0.0 and score < (self.best_run_score - 8.0) and self.best_run_params:
            new_gain = 0.5 * new_gain + 0.5 * float(self.best_run_params.get("steering_gain", new_gain))
            new_cap = 0.5 * new_cap + 0.5 * float(self.best_run_params.get("max_speed_cap_pct", new_cap))
            new_lat = 0.5 * new_lat + 0.5 * float(self.best_run_params.get("live_transport_latency_s", new_lat))
            new_alat = 0.5 * new_alat + 0.5 * float(self.best_run_params.get("max_lateral_accel_mps2", new_alat))
            note = f"Rollback toward best ({self.best_run_score:.1f})"
        elif steering_oscillation > 0.12:
            new_gain -= 0.06
            if mode == "live":
                new_lat += 0.010
            note = "Damped oscillation (gain-, Smith τ+)"
        elif mean_abs_lateral_error > 0.25:
            new_gain += 0.05
            new_cap -= 1.0
            note = "Tightened tracking (gain+, speed-)"
        elif curb_violations == 0 and mean_abs_lateral_error < 0.18 and steering_oscillation < 0.09 and lock_ok >= 0.90:
            new_cap += 1.5
            new_alat *= 1.04
            note = "Clean zero-curb run -> speed +1.5%"
        else:
            note = "Fine-tuned stability"

        new_gain = round(float(np.clip(new_gain, 0.70, 1.85)), 3)
        new_cap = round(float(np.clip(new_cap, 20.0, max_cap_ceiling)), 1)
        new_lat = round(float(np.clip(new_lat, 0.08, 0.24)), 3)
        new_alat = round(float(np.clip(new_alat, 0.50, 1.80)), 3)

        # Only record as best-ever if zero curb violations (or no safe best exists yet)
        if score >= self.best_run_score and (curb_violations == 0 or self.best_run_score < 0):
            self.best_run_score = score
            self.best_run_params = {
                "steering_gain": round(float(current_steering_gain), 3),
                "max_speed_cap_pct": round(float(current_max_speed_cap_pct), 1),
                "live_transport_latency_s": round(float(current_latency_s), 3),
                "max_lateral_accel_mps2": round(float(current_a_lat_mps2), 3),
            }

        self.runs_optimized += 1
        self.last_run_score = score
        self.last_optimization_note = note
        self.run_history.append(
            {
                "run": self.runs_optimized,
                "mode": mode,
                "context": self.context_key,
                "score": score,
                "mean_speed_pct": round(float(mean_speed_pct), 1),
                "mean_lat_err": round(float(mean_abs_lateral_error), 3),
                "osc": round(float(steering_oscillation), 3),
                "lock_pct": round(lock_ok * 100.0, 1),
                "curb_violations": int(curb_violations),
                "lap_time_s": round(float(lap_time_s), 2) if lap_time_s is not None else None,
                "next_steering_gain": new_gain,
                "next_max_speed_cap_pct": new_cap,
                "next_latency_s": new_lat,
                "note": note,
            }
        )
        if len(self.run_history) > 30:
            self.run_history = self.run_history[-30:]

        if self.enabled and self.learned_params_path is not None:
            self.save_learned_params()

        return {
            "score": score,
            "steering_gain": new_gain,
            "max_speed_cap_pct": new_cap,
            "live_transport_latency_s": new_lat,
            "max_lateral_accel_mps2": new_alat,
            "note": note,
        }

    def save_learned_params(self) -> None:
        """Persist context-isolated profiles to JSON."""
        if self.learned_params_path is None:
            return
        self._profiles[self.context_key] = self._export_active_profile()
        payload = {
            "active_context": self.context_key,
            "profiles": self._profiles,
        }
        self.learned_params_path.parent.mkdir(parents=True, exist_ok=True)
        self.learned_params_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_learned_params(self) -> bool:
        """Load persisted context-isolated profiles on startup if available."""
        if self.learned_params_path is None or not self.learned_params_path.exists():
            return False
        try:
            raw = json.loads(self.learned_params_path.read_text(encoding="utf-8"))
            if isinstance(raw.get("profiles"), dict):
                self._profiles = raw["profiles"]
                if self.context_key in self._profiles:
                    self._apply_profile_dict(self._profiles[self.context_key])
            else:
                # Legacy flat JSON compatibility
                self._apply_profile_dict(raw)
                self._profiles[self.context_key] = self._export_active_profile()
            return True
        except Exception:  # noqa: BLE001
            return False

    def reset_learned_params(self) -> None:
        """Clear all learned history and delete persisted learned_params.json."""
        self._profiles.clear()
        self.reset()
        if self.learned_params_path is not None and self.learned_params_path.exists():
            self.learned_params_path.unlink()

    def get_status(self) -> dict[str, Any]:
        """Return JSON-serializable summary of current learner state & learning curve."""
        best = self.best_arm()
        return {
            "enabled": self.enabled,
            "context": self.context_key,
            "total_laps_tuned": self.total_pulls,
            "intra_lap_updates": self.intra_lap_updates,
            "current_speed_multiplier": self.live_speed_multiplier,
            "current_lookahead_offset_m": self.live_lookahead_offset_m,
            "current_apex_bias_ratio": self.live_apex_bias_ratio,
            "best_speed_multiplier": best.speed_multiplier,
            "best_lookahead_offset_m": best.lookahead_offset_m,
            "has_learned_params": bool(self.learned_params_path and self.learned_params_path.exists()),
            "runs_optimized": self.runs_optimized,
            "best_run_score": round(self.best_run_score, 1) if self.best_run_score >= 0 else None,
            "last_run_score": round(self.last_run_score, 1) if self.runs_optimized > 0 else None,
            "last_optimization_note": self.last_optimization_note,
            "recent_runs": self.run_history[-10:],
        }
