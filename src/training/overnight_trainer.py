"""Automated Overnight Domain-Randomized CMA-ES Trainer for the 1:64 Autonomous RC Racer.

Three-stage reproducible pipeline (100% pure NumPy + OpenCV — zero PyTorch bloat):
  Stage A: Offline real-video perception audit (`data/sample_videos/*.mp4` + `outputs/latest_run/original.mp4`).
  Stage B: Multi-core Domain-Randomized CMA-ES optimization over bounded `ControlConfig` parameters
           across all 4 real-world layouts (`pink_poster_real`, `white_poster_real`, `official_mat`,
           `parallel_lanes`) with randomized S13b latency/trim/battery/glare/shadow/LED stress.
  Stage C: Unseen 12-scenario hold-out validation across all 6 layouts, safe export to
           `config/optimized_params.yaml` (only if strictly better & zero regressions), and
           self-contained `outputs/training/TRAINING_REPORT.html` with SVG convergence plot.

Usage:
  python -m src.training.overnight_trainer --smoke-test
  python -m src.training.overnight_trainer --hours 8 --workers 6
  python -m src.training.overnight_trainer --generations 60 --workers 6 --resume
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from typing import Any
import cv2
import numpy as np
import yaml

from src.control.hybrid_ctrl import HybridController
from src.core.config import load_system_config
from src.sim.fpv_simulator import FPVSimulator, SimDomainParams
from src.vision.lane_tracker import LaneTracker


@dataclass(frozen=True)
class ParamSpec:
    """Bounded continuous control parameter tuned by CMA-ES."""

    name: str
    low: float
    high: float
    default: float


# 12 physical, interpretable ControlConfig parameters (normalized to [0, 1] inside CMA-ES)
PARAM_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("steering_gain", 0.65, 1.55, 1.05),
    ParamSpec("kp", 0.30, 1.25, 0.72),
    ParamSpec("kd", 0.02, 0.25, 0.09),
    ParamSpec("ki", 0.01, 0.20, 0.06),
    ParamSpec("lookahead_min_m", 0.075, 0.145, 0.105),
    ParamSpec("lookahead_max_m", 0.165, 0.300, 0.220),
    ParamSpec("stanley_heading_gain", 0.50, 1.50, 0.95),
    ParamSpec("max_speed_cap_pct", 30.0, 68.0, 46.0),
    ParamSpec("min_corner_speed_pct", 18.0, 32.0, 21.0),
    ParamSpec("max_lateral_accel_mps2", 0.55, 1.85, 0.95),
    ParamSpec("wide_line_max_shift_ratio", 0.05, 0.45, 0.30),
    ParamSpec("rollout_safety_margin_m", 0.004, 0.016, 0.008),
)


def params_dict_to_unit(params: dict[str, float]) -> np.ndarray:
    """Map physical parameter dictionary into unit hypercube [0, 1]^D."""
    vec = np.zeros(len(PARAM_SPECS), dtype=np.float64)
    for i, sp in enumerate(PARAM_SPECS):
        val = float(params.get(sp.name, sp.default))
        vec[i] = np.clip((val - sp.low) / max(1e-9, sp.high - sp.low), 0.0, 1.0)
    return vec


def unit_to_params_dict(unit_vec: np.ndarray) -> dict[str, float]:
    """Map unit hypercube vector [0, 1]^D back to bounded physical ControlConfig dict."""
    out: dict[str, float] = {}
    for i, sp in enumerate(PARAM_SPECS):
        u = float(np.clip(unit_vec[i], 0.0, 1.0))
        out[sp.name] = round(sp.low + u * (sp.high - sp.low), 5)
    # Enforce physical ordering invariant: lookahead_max_m >= lookahead_min_m + 0.04
    if out["lookahead_max_m"] < out["lookahead_min_m"] + 0.04:
        out["lookahead_max_m"] = round(min(0.30, out["lookahead_min_m"] + 0.04), 5)
    if out["max_speed_cap_pct"] < out["min_corner_speed_pct"] + 8.0:
        out["max_speed_cap_pct"] = round(min(68.0, out["min_corner_speed_pct"] + 8.0), 3)
    return out


def extract_baseline_params(control_path: str | Path = "config/control.yaml") -> dict[str, float]:
    """Read current baseline values for all PARAM_SPECS from config/control.yaml."""
    sys_cfg = load_system_config(control_path=control_path)
    ctrl_dict = asdict(sys_cfg.control)
    out: dict[str, float] = {}
    for sp in PARAM_SPECS:
        out[sp.name] = float(ctrl_dict.get(sp.name, sp.default))
    return out


def apply_params_to_controller(ctrl: HybridController, params: dict[str, float]) -> None:
    """Apply a candidate parameter dict cleanly onto a HybridController instance."""
    ctrl.steering_gain = float(params["steering_gain"])
    ctrl.kp = float(params["kp"])
    ctrl.kd = float(params["kd"])
    ctrl.ki = float(params["ki"])
    ctrl.lookahead_min_m = float(params["lookahead_min_m"])
    ctrl.lookahead_max_m = max(ctrl.lookahead_min_m + 0.04, float(params["lookahead_max_m"]))
    ctrl.stanley_heading_gain = float(params["stanley_heading_gain"])
    ctrl.max_speed_cap_pct = float(params["max_speed_cap_pct"])
    ctrl.min_corner_speed_pct = float(params["min_corner_speed_pct"])
    ctrl.max_lateral_accel_mps2 = float(params["max_lateral_accel_mps2"])
    ctrl.wide_line_max_shift_ratio = float(params["wide_line_max_shift_ratio"])
    ctrl.rollout_safety_margin_m = float(params["rollout_safety_margin_m"])


def sample_domain_params(rng: np.random.Generator, stress: bool) -> SimDomainParams:
    """Sample realistic S13b domain-randomized physics & lighting parameters."""
    if not stress:
        return SimDomainParams()
    return SimDomainParams(
        latency_s=float(rng.uniform(0.145, 0.195)),
        latency_jitter_s=float(rng.uniform(0.005, 0.018)),
        trim_bias_pct=float(rng.uniform(-9.0, 9.0)),
        steer_asym_scale=float(rng.uniform(0.92, 1.08)),
        stiction_min_pct=float(rng.uniform(16.0, 21.0)),
        battery_speed_scale=float(rng.uniform(0.84, 1.12)),
        accel_mps2=float(rng.uniform(1.65, 2.35)),
        coast_decel_mps2=float(rng.uniform(0.70, 1.10)),
        understeer_factor=float(rng.uniform(0.05, 0.14)),
        purple_led_strength=float(rng.uniform(0.65, 1.05)),
        glare_strength=float(rng.uniform(0.20, 0.60)),
        shadow_strength=float(rng.uniform(0.15, 0.58)),
        brightness_scale=float(rng.uniform(0.68, 1.12)),
        color_temp_shift=float(rng.uniform(-12.0, 12.0)),
        clutter_enabled=True,
        noise_sigma=float(rng.uniform(1.5, 3.8)),
    )


def compute_lexicographic_fitness(metrics: dict[str, Any]) -> float:
    """Safety-first lexicographic fitness: ZERO respawns/WW/off-track/curb hits strictly dominate speed!"""
    respawns = int(metrics["respawns"])
    wrong_way = int(metrics["wrong_way"])
    off_frames = int(metrics["off_track_frames"])
    curb_frames = int(metrics["curb_violation_frames"])
    progress = float(metrics["total_progress"])
    avg_spd = float(metrics["avg_speed_mps"])
    mean_err = float(metrics["mean_abs_lat_err"])
    steer_osc = float(metrics["steer_oscillation"])

    penalty = (
        12000.0 * respawns
        + 15000.0 * wrong_way
        + 60.0 * off_frames
        + 14.0 * curb_frames
    )
    reward = (
        240.0 * progress
        + 90.0 * avg_spd
        - 45.0 * mean_err
        - 28.0 * steer_osc
    )
    return float(reward - penalty)


def _eval_single_scenario(
    params: dict[str, float],
    layout: str,
    domain: SimDomainParams,
    steps: int,
    seed: int,
) -> dict[str, Any]:
    """Run one headless closed-loop 1:64 Digital Twin episode."""
    sim = FPVSimulator(layout=layout, domain=domain, seed=seed)
    tracker = LaneTracker()
    tracker.set_vehicle_profile(sim.wheelbase_m, sim.max_steer_rad, sim.track_width_m)

    ctrl = HybridController()
    ctrl.set_vehicle_profile(
        wheelbase_m=sim.wheelbase_m,
        max_steer_deg=math.degrees(sim.max_steer_rad),
        max_speed_mps=sim.max_speed_mps,
        car_width_m=sim.car_width_m,
        track_width_m=sim.track_width_m,
    )
    apply_params_to_controller(ctrl, params)
    # Match real car: controller knows nominal 168ms transport latency (not exact random jitter!)
    ctrl.set_transport_latency(0.168 if domain.latency_s > 0.01 else 0.0)

    dt = 1.0 / 25.0
    last_steer_norm = 0.0
    last_speed_mps = 0.0
    curb_hits = 0
    off_frames = 0
    lock_frames = 0
    lat_err_sum = 0.0
    speed_sum = 0.0
    osc_sum = 0.0
    prev_steer = 0.0
    vis_ms_sum = 0.0
    last_respawns = 0

    for i in range(steps):
        frame = sim.render_fpv_frame()
        res = tracker.process_frame(
            frame,
            last_steer_norm=last_steer_norm,
            last_speed_mps=last_speed_mps,
            dt=dt,
            render_bev_pip=False,
        )
        vis_ms_sum += res.process_time_ms
        if res.detected:
            lock_frames += 1
        cmd = ctrl.compute(res, dt=dt)
        steer_n = cmd.steering_norm
        if i > 0:
            osc_sum += abs(steer_n - prev_steer)
        prev_steer = steer_n
        last_steer_norm = steer_n
        last_speed_mps = ctrl.speed_pct_to_mps(cmd.speed_pct)

        st = sim.step(cmd.wheel_pct, cmd.speed_pct, dt=dt)
        lat_err_sum += abs(st.lateral_distance_m) / max(0.03, 0.5 * sim.track_width_m)
        speed_sum += abs(st.speed_mps)
        if st.curb_violation:
            curb_hits += 1
        if st.off_track:
            off_frames += 1
        if sim.respawn_count > last_respawns:
            last_respawns = sim.respawn_count
            ctrl.reset()
            tracker.reset()

    total_progress = float(sim.lap_count) + float(sim.lap_progress)
    return {
        "layout": layout,
        "stress": domain.latency_s > 0.01,
        "laps": sim.lap_count,
        "total_progress": round(total_progress, 4),
        "respawns": sim.respawn_count,
        "wrong_way": sim.wrong_way_count,
        "curb_violation_frames": curb_hits,
        "off_track_frames": off_frames,
        "lock_pct": round(100.0 * lock_frames / max(1, steps), 2),
        "mean_abs_lat_err": round(lat_err_sum / max(1, steps), 4),
        "avg_speed_mps": round(speed_sum / max(1, steps), 4),
        "steer_oscillation": round(osc_sum / max(1, steps - 1), 4),
        "mean_vision_ms": round(vis_ms_sum / max(1, steps), 2),
    }


def evaluate_candidate_suite(args: tuple[dict[str, float], list[tuple[str, dict[str, float], int, int]]]) -> dict[str, Any]:
    """Worker entrypoint: evaluate one candidate across a list of (layout, domain_dict, steps, seed)."""
    params, scenarios = args
    per_scenario: list[dict[str, Any]] = []
    for layout, dom_dict, steps, seed in scenarios:
        dom = SimDomainParams(**dom_dict)
        per_scenario.append(_eval_single_scenario(params, layout, dom, steps, seed))

    agg = {
        "laps": sum(r["laps"] for r in per_scenario),
        "total_progress": round(sum(r["total_progress"] for r in per_scenario), 4),
        "respawns": sum(r["respawns"] for r in per_scenario),
        "wrong_way": sum(r["wrong_way"] for r in per_scenario),
        "curb_violation_frames": sum(r["curb_violation_frames"] for r in per_scenario),
        "off_track_frames": sum(r["off_track_frames"] for r in per_scenario),
        "lock_pct": round(float(np.mean([r["lock_pct"] for r in per_scenario])), 2),
        "mean_abs_lat_err": round(float(np.mean([r["mean_abs_lat_err"] for r in per_scenario])), 4),
        "avg_speed_mps": round(float(np.mean([r["avg_speed_mps"] for r in per_scenario])), 4),
        "steer_oscillation": round(float(np.mean([r["steer_oscillation"] for r in per_scenario])), 4),
        "mean_vision_ms": round(float(np.mean([r["mean_vision_ms"] for r in per_scenario])), 2),
    }
    fitness = compute_lexicographic_fitness(agg)
    return {
        "params": params,
        "fitness": round(fitness, 3),
        "aggregate": agg,
        "scenarios": per_scenario,
    }


def _audit_single_video(video_path_str: str) -> dict[str, Any]:
    """Replay one real FPV video through LaneTracker to log perception lock & latency."""
    p = Path(video_path_str)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {"video": p.name, "frames": 0, "error": "cannot_open"}

    tracker = LaneTracker()
    times_ms: list[float] = []
    on_scores: list[float] = []
    detected = 0
    total = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        res = tracker.process_frame(frame, render_bev_pip=False)
        times_ms.append(res.process_time_ms)
        on_scores.append(res.on_track_score)
        if res.detected:
            detected += 1
        total += 1
    cap.release()
    return {
        "video": p.name,
        "frames": total,
        "lock_pct": round(100.0 * detected / max(1, total), 1),
        "mean_ms": round(float(np.mean(times_ms)) if times_ms else 0.0, 2),
        "p95_ms": round(float(np.percentile(times_ms, 95)) if times_ms else 0.0, 2),
        "mean_on_track": round(float(np.mean(on_scores)) if on_scores else 0.0, 2),
    }


def run_video_perception_audit(
    sample_dir: str | Path = "data/sample_videos",
    extra_videos: list[str | Path] | None = None,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Stage A: Parallel offline perception audit across all real FPV recordings."""
    vids: list[str] = []
    sdir = Path(sample_dir)
    if sdir.exists():
        for vp in sorted(sdir.glob("*.mp4")):
            vids.append(str(vp))
    for ev in extra_videos or []:
        ep = Path(ev)
        if ep.exists():
            vids.append(str(ep))
    if not vids:
        return []
    workers = max(1, min(max_workers, len(vids)))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_audit_single_video, vids))


class CMAESOptimizer:
    """Clean, textbook Pure-NumPy CMA-ES (Hansen) over unit hypercube [0, 1]^D."""

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float = 0.16,
        popsize: int | None = None,
        seed: int = 42,
    ) -> None:
        self.dim = int(len(mean))
        self.mean = np.clip(np.asarray(mean, dtype=np.float64), 0.0, 1.0)
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)

        self.lam = int(popsize) if popsize is not None else max(8, 4 + int(3 * math.log(self.dim)))
        self.mu = max(2, self.lam // 2)
        raw_w = np.array([math.log(self.mu + 0.5) - math.log(i + 1) for i in range(self.mu)], dtype=np.float64)
        self.weights = raw_w / np.sum(raw_w)
        self.mueff = float(1.0 / np.sum(self.weights ** 2))

        n = float(self.dim)
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff))
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.pc = np.zeros(self.dim, dtype=np.float64)
        self.ps = np.zeros(self.dim, dtype=np.float64)
        self.B = np.eye(self.dim, dtype=np.float64)
        self.D = np.ones(self.dim, dtype=np.float64)
        self.C = np.eye(self.dim, dtype=np.float64)
        self.invsqrtC = np.eye(self.dim, dtype=np.float64)
        self.generation = 0

    def ask(self) -> list[np.ndarray]:
        """Sample `lam` candidate vectors in [0, 1]^D (always includes current mean as candidate 0)."""
        cands: list[np.ndarray] = [self.mean.copy()]
        for _ in range(self.lam - 1):
            z = self.rng.standard_normal(self.dim)
            y = self.B @ (self.D * z)
            x = np.clip(self.mean + self.sigma * y, 0.0, 1.0)
            cands.append(x)
        return cands

    def tell(self, candidates: list[np.ndarray], fitnesses: list[float]) -> None:
        """Update mean, step-size sigma, and covariance C (maximizing fitness)."""
        order = np.argsort(np.asarray(fitnesses, dtype=np.float64))[::-1]
        sel = np.array([candidates[i] for i in order[: self.mu]], dtype=np.float64)

        old_mean = self.mean.copy()
        self.mean = np.clip(self.weights @ sel, 0.0, 1.0)
        step = (self.mean - old_mean) / max(1e-9, self.sigma)

        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (self.invsqrtC @ step)
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = 1.0 if ps_norm / math.sqrt(max(1e-9, 1.0 - (1.0 - self.cs) ** (2 * (self.generation + 1)))) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * step

        artmp = (sel - old_mean) / max(1e-9, self.sigma)
        c_mu_mat = (artmp.T * self.weights) @ artmp
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * c_mu_mat
        )
        self.C = 0.5 * (self.C + self.C.T)

        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0))
        self.sigma = float(np.clip(self.sigma, 0.015, 0.35))

        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-10)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.invsqrtC = self.B @ np.diag(1.0 / self.D) @ self.B.T
        self.generation += 1

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "sigma": self.sigma,
            "pc": self.pc.tolist(),
            "ps": self.ps.tolist(),
            "C": self.C.tolist(),
            "generation": self.generation,
            "lam": self.lam,
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.mean = np.asarray(st["mean"], dtype=np.float64)
        self.sigma = float(st["sigma"])
        self.pc = np.asarray(st["pc"], dtype=np.float64)
        self.ps = np.asarray(st["ps"], dtype=np.float64)
        self.C = np.asarray(st["C"], dtype=np.float64)
        self.generation = int(st["generation"])
        eigvals, eigvecs = np.linalg.eigh(0.5 * (self.C + self.C.T))
        eigvals = np.maximum(eigvals, 1e-10)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.invsqrtC = self.B @ np.diag(1.0 / self.D) @ self.B.T


class OvernightTrainer:
    """Orchestrates Stage A (video audit), Stage B (DR CMA-ES), and Stage C (hold-out + HTML report)."""

    TRAIN_LAYOUTS: tuple[str, ...] = (
        "pink_poster_real",
        "white_poster_real",
        "official_mat",
        "parallel_lanes",
    )
    HOLDOUT_LAYOUTS: tuple[str, ...] = (
        "official_mat",
        "pink_poster_real",
        "white_poster_real",
        "parallel_lanes",
        "hairpins",
        "chicane",
    )

    def __init__(
        self,
        control_path: str | Path = "config/control.yaml",
        output_dir: str | Path = "outputs/training",
        optimized_out_path: str | Path = "config/optimized_params.yaml",
        workers: int | None = None,
        popsize: int = 10,
        steps_per_scenario: int = 750,
        holdout_steps: int = 1250,
        seed: int = 42,
    ) -> None:
        self.control_path = Path(control_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.optimized_out_path = Path(optimized_out_path)
        self.checkpoint_path = self.output_dir / "checkpoint.json"
        self.report_path = self.output_dir / "TRAINING_REPORT.html"

        cpu_n = os.cpu_count() or 4
        self.workers = int(workers) if workers is not None else max(1, min(cpu_n - 1, 8))
        self.popsize = int(max(6, popsize))
        self.steps_per_scenario = int(max(120, steps_per_scenario))
        self.holdout_steps = int(max(200, holdout_steps))
        self.seed = int(seed)

        self.baseline_params = extract_baseline_params(self.control_path)
        self.opt = CMAESOptimizer(
            mean=params_dict_to_unit(self.baseline_params),
            sigma=0.14,
            popsize=self.popsize,
            seed=self.seed,
        )
        self.history: list[dict[str, Any]] = []
        self.best_ever_params: dict[str, float] = dict(self.baseline_params)
        self.best_ever_fitness: float = -1e18
        self.video_audit: list[dict[str, Any]] = []

    def _build_train_scenarios(self, gen: int) -> list[tuple[str, dict[str, float], int, int]]:
        """Common-Random-Numbers DR scenarios for generation `gen` (fair comparison across population!)."""
        rng = np.random.default_rng(self.seed * 1000 + gen * 31 + 7)
        scenarios: list[tuple[str, dict[str, float], int, int]] = []
        for idx, layout in enumerate(self.TRAIN_LAYOUTS):
            # Alternate clean + randomized real-car stress across all 4 layouts each generation
            stress = ((gen + idx) % 2 == 0) or (layout in ("pink_poster_real", "white_poster_real"))
            dom = sample_domain_params(rng, stress=stress)
            scenarios.append((layout, asdict(dom), self.steps_per_scenario, int(rng.integers(1, 100000))))
        return scenarios

    def _build_holdout_scenarios(self, smoke: bool = False) -> list[tuple[str, dict[str, float], int, int]]:
        """Unseen deterministic hold-out benchmark (all 6 layouts x [ideal, real_car_stress])."""
        layouts = self.TRAIN_LAYOUTS[:2] if smoke else self.HOLDOUT_LAYOUTS
        scenarios: list[tuple[str, dict[str, float], int, int]] = []
        for i, layout in enumerate(layouts):
            scenarios.append((layout, asdict(SimDomainParams()), self.holdout_steps, 9001 + i))
            scenarios.append((layout, asdict(SimDomainParams.real_car_stress()), self.holdout_steps, 9501 + i))
        return scenarios

    def save_checkpoint(self) -> None:
        payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "baseline_params": self.baseline_params,
            "best_ever_params": self.best_ever_params,
            "best_ever_fitness": self.best_ever_fitness,
            "cmaes": self.opt.to_state_dict(),
            "history": self.history,
            "video_audit": self.video_audit,
        }
        self.checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_checkpoint(self) -> bool:
        if not self.checkpoint_path.exists():
            return False
        data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        self.best_ever_params = data.get("best_ever_params", dict(self.baseline_params))
        self.best_ever_fitness = float(data.get("best_ever_fitness", -1e18))
        self.history = list(data.get("history", []))
        self.video_audit = list(data.get("video_audit", []))
        if "cmaes" in data:
            self.opt.load_state_dict(data["cmaes"])
        return True

    def write_html_report(
        self,
        holdout_base: dict[str, Any],
        holdout_best: dict[str, Any],
        exported: bool,
        elapsed_s: float,
    ) -> Path:
        """Write self-contained TRAINING_REPORT.html with SVG convergence curve & full comparison table."""
        # Build SVG convergence polyline
        w, h, pad = 640, 150, 24
        if self.history:
            best_vals = [float(r["best_fitness"]) for r in self.history]
            mean_vals = [float(r["mean_fitness"]) for r in self.history]
            lo = min(min(best_vals), min(mean_vals))
            hi = max(max(best_vals), max(mean_vals))
            span = max(1.0, hi - lo)
            n = len(self.history)

            def _pts(vals: list[float]) -> str:
                out = []
                for idx, v in enumerate(vals):
                    x = w * 0.5 if n == 1 else pad + (idx / (n - 1)) * (w - 2 * pad)
                    y = h - pad - ((v - lo) / span) * (h - 2 * pad)
                    out.append(f"{x:.1f},{y:.1f}")
                return " ".join(out)

            svg_content = (
                f'<line x1="{pad}" y1="{h-pad}" x2="{w-pad}" y2="{h-pad}" stroke="#E5DFD3" stroke-width="1"/>'
                f'<polyline fill="none" stroke="#94A3B8" stroke-width="1.8" stroke-dasharray="4 3" points="{_pts(mean_vals)}"/>'
                f'<polyline fill="none" stroke="#1D4ED8" stroke-width="2.6" points="{_pts(best_vals)}"/>'
                f'<text x="{pad}" y="15" font-size="11" fill="#475569">Max fitness: {hi:.1f} | Min: {lo:.1f} ({n} gens)</text>'
            )
        else:
            svg_content = '<text x="320" y="80" text-anchor="middle" fill="#64748B">No generations recorded</text>'

        # Per-scenario holdout comparison rows
        scen_rows = []
        for sb, so in zip(holdout_base["scenarios"], holdout_best["scenarios"]):
            st_lbl = "168ms Stress" if sb["stress"] else "Ideal"
            scen_rows.append(
                f"<tr><td>{sb['layout']}</td><td>{st_lbl}</td>"
                f"<td>{sb['laps']} ({sb['total_progress']:.2f}) / {sb['curb_violation_frames']}c / {sb['respawns']}r</td>"
                f"<td><strong>{so['laps']} ({so['total_progress']:.2f}) / {so['curb_violation_frames']}c / {so['respawns']}r</strong></td>"
                f"<td>{sb['avg_speed_mps']:.3f} &rarr; <strong>{so['avg_speed_mps']:.3f}</strong> m/s</td></tr>"
            )

        # Stage A real-video perception rows
        vid_rows = []
        for vr in self.video_audit:
            if vr.get("frames", 0) > 0:
                vid_rows.append(
                    f"<tr><td>{vr['video']}</td><td>{vr['frames']}</td>"
                    f"<td>{vr['lock_pct']:.1f}%</td><td>{vr['mean_ms']:.2f} / {vr['p95_ms']:.2f} ms</td>"
                    f"<td>{vr['mean_on_track']:.2f}</td></tr>"
                )

        # Parameter diff table
        param_rows = []
        for sp in PARAM_SPECS:
            b_val = self.baseline_params[sp.name]
            o_val = self.best_ever_params[sp.name]
            param_rows.append(
                f"<tr><td><code>{sp.name}</code></td><td>{b_val:.4f}</td>"
                f"<td><strong>{o_val:.4f}</strong></td><td>[{sp.low}, {sp.high}]</td></tr>"
            )

        verdict_bg = "#DCFCE7" if exported else "#FEF3C7"
        verdict_fg = "#15803D" if exported else "#92400E"
        verdict_txt = (
            f"EXPORTED -> {self.optimized_out_path.as_posix()} (Strictly Better & Zero Regressions)"
            if exported
            else "KEPT BASELINE (Optimized candidate did not strictly beat baseline with zero regressions)"
        )

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Autonomous RC Racer — Overnight CMA-ES Training Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background:#FAF7F2; color:#1E293B; margin:0; padding:28px; }}
  .wrap {{ max-width:980px; margin:0 auto; background:#FFFDF9; border:1.5px solid #E6DEC8; border-radius:16px; padding:28px 32px; box-shadow:0 6px 24px rgba(0,0,0,0.06); }}
  h1 {{ margin:0 0 6px; font-size:1.5rem; }}
  h2 {{ margin:24px 0 10px; font-size:1.1rem; color:#0F172A; }}
  .sub {{ color:#64748B; font-size:0.9rem; margin-bottom:16px; }}
  .verdict {{ display:inline-block; padding:8px 16px; border-radius:999px; font-weight:700; background:{verdict_bg}; color:{verdict_fg}; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:#FAF7F2; border:1px solid #E6DEC8; border-radius:10px; padding:12px 14px; }}
  .kpi-l {{ font-size:0.75rem; color:#64748B; text-transform:uppercase; font-weight:700; }}
  .kpi-v {{ font-size:1.25rem; font-weight:800; color:#1D4ED8; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:0.88rem; margin-bottom:16px; }}
  th, td {{ border-bottom:1px solid #E6DEC8; padding:8px 10px; text-align:left; }}
  th {{ background:#FAF7F2; color:#475569; font-weight:700; }}
  svg {{ width:100%; height:150px; background:#FAF7F2; border:1px solid #E6DEC8; border-radius:10px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Autonomous 1:64 RC Racer — Overnight Domain-Randomized CMA-ES Report</h1>
  <div class="sub">Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &middot; Wall time: {elapsed_s:.1f}s &middot; Generations: {len(self.history)} &middot; Workers: {self.workers}</div>
  <div class="verdict">{verdict_txt}</div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-l">Baseline Hold-Out Fitness</div><div class="kpi-v">{holdout_base['fitness']:.1f}</div></div>
    <div class="kpi"><div class="kpi-l">Optimized Hold-Out Fitness</div><div class="kpi-v">{holdout_best['fitness']:.1f}</div></div>
    <div class="kpi"><div class="kpi-l">Hold-Out Respawns / Curb Hits</div><div class="kpi-v">{holdout_best['aggregate']['respawns']} / {holdout_best['aggregate']['curb_violation_frames']}</div></div>
    <div class="kpi"><div class="kpi-l">Hold-Out Progress / Avg Speed</div><div class="kpi-v">{holdout_best['aggregate']['total_progress']:.2f} laps &middot; {holdout_best['aggregate']['avg_speed_mps']:.3f} m/s</div></div>
  </div>
  <h2>Stage B: CMA-ES Fitness Convergence (Blue = Best, Dashed = Pop Mean)</h2>
  <svg viewBox="0 0 {w} {h}">{svg_content}</svg>
  <h2>Stage C: Hold-Out Validation (Baseline vs Optimized)</h2>
  <table>
    <thead><tr><th>Layout</th><th>Mode</th><th>Baseline (Laps / Curbs / Resp)</th><th>Optimized (Laps / Curbs / Resp)</th><th>Avg Speed</th></tr></thead>
    <tbody>{''.join(scen_rows)}</tbody>
  </table>
  <h2>Stage A: Real FPV Video Perception Audit</h2>
  <table>
    <thead><tr><th>Video</th><th>Frames</th><th>Lane Lock</th><th>Vision (Mean / p95)</th><th>On-Track Score</th></tr></thead>
    <tbody>{''.join(vid_rows) or '<tr><td colspan="5">Skipped or no videos found</td></tr>'}</tbody>
  </table>
  <h2>Optimized ControlConfig Parameters</h2>
  <table>
    <thead><tr><th>Parameter</th><th>Baseline</th><th>Optimized</th><th>Safe Bounds</th></tr></thead>
    <tbody>{''.join(param_rows)}</tbody>
  </table>
</div>
</body>
</html>"""
        self.report_path.write_text(html, encoding="utf-8")
        return self.report_path

    def run(
        self,
        max_generations: int = 40,
        max_hours: float | None = None,
        resume: bool = False,
        skip_video_audit: bool = False,
        smoke: bool = False,
    ) -> dict[str, Any]:
        """Run Stages A, B, and C end-to-end with periodic checkpointing & graceful Ctrl+C."""
        t_start = time.perf_counter()
        if resume and self.load_checkpoint():
            print(
                f"[Trainer] Resumed checkpoint at generation {self.opt.generation} "
                f"(best_fitness={self.best_ever_fitness:.1f})",
                flush=True,
            )

        # Stage A: Offline real-video perception audit
        if not skip_video_audit and not self.video_audit:
            print("[Stage A] Running offline perception audit on real FPV videos...", flush=True)
            extra = ["outputs/latest_run/original.mp4"] if not smoke else []
            self.video_audit = run_video_perception_audit(
                sample_dir="data/sample_videos",
                extra_videos=extra,
                max_workers=self.workers,
            )
            for vr in self.video_audit:
                print(
                    f"  {vr['video']:20s}: {vr.get('frames',0):4d}f | lock={vr.get('lock_pct',0):5.1f}% | "
                    f"mean={vr.get('mean_ms',0):4.2f}ms p95={vr.get('p95_ms',0):4.2f}ms",
                    flush=True,
                )

        # Stage B: Multi-core Domain-Randomized CMA-ES
        print(
            f"[Stage B] Starting Domain-Randomized CMA-ES (workers={self.workers}, "
            f"pop={self.popsize}, steps={self.steps_per_scenario}, max_gens={max_generations})",
            flush=True,
        )
        deadline_s = (t_start + max_hours * 3600.0) if max_hours is not None else None
        try:
            with ProcessPoolExecutor(max_workers=self.workers) as pool:
                for _ in range(max_generations):
                    if deadline_s is not None and time.perf_counter() >= deadline_s:
                        print("[Stage B] Time budget reached — stopping cleanly.", flush=True)
                        break

                    gen = self.opt.generation
                    gen_t0 = time.perf_counter()
                    scenarios = self._build_train_scenarios(gen)
                    unit_cands = self.opt.ask()
                    param_cands = [unit_to_params_dict(u) for u in unit_cands]

                    evals = list(pool.map(evaluate_candidate_suite, [(p, scenarios) for p in param_cands]))
                    fitnesses = [float(ev["fitness"]) for ev in evals]
                    best_idx = int(np.argmax(fitnesses))
                    best_ev = evals[best_idx]

                    self.opt.tell(unit_cands, fitnesses)

                    # Track best safe candidate ever seen
                    is_safe = best_ev["aggregate"]["respawns"] == 0 and best_ev["aggregate"]["wrong_way"] == 0
                    if is_safe and (
                        best_ev["fitness"] > self.best_ever_fitness or self.best_ever_fitness < -1e17
                    ):
                        self.best_ever_fitness = float(best_ev["fitness"])
                        self.best_ever_params = dict(best_ev["params"])

                    row = {
                        "gen": gen,
                        "best_fitness": round(float(best_ev["fitness"]), 2),
                        "mean_fitness": round(float(np.mean(fitnesses)), 2),
                        "sigma": round(self.opt.sigma, 4),
                        "respawns": best_ev["aggregate"]["respawns"],
                        "curbs": best_ev["aggregate"]["curb_violation_frames"],
                        "off_track": best_ev["aggregate"]["off_track_frames"],
                        "progress": best_ev["aggregate"]["total_progress"],
                        "avg_speed_mps": best_ev["aggregate"]["avg_speed_mps"],
                        "wall_s": round(time.perf_counter() - gen_t0, 1),
                    }
                    self.history.append(row)
                    self.save_checkpoint()
                    print(
                        f"  Gen {gen:3d} | best={row['best_fitness']:7.1f} mean={row['mean_fitness']:7.1f} | "
                        f"prog={row['progress']:4.2f} spd={row['avg_speed_mps']:.3f}m/s | "
                        f"resp={row['respawns']} curb={row['curbs']:3d} off={row['off_track']:3d} | "
                        f"sigma={row['sigma']:.3f} ({row['wall_s']:.1f}s)",
                        flush=True,
                    )
        except KeyboardInterrupt:
            print("\n[Stage B] Interrupted by user — proceeding to Stage C validation & report...", flush=True)

        # Stage C: Unseen Hold-Out Validation & Safe Export
        print("[Stage C] Validating Baseline vs Optimized on unseen hold-out suite...", flush=True)
        holdout_scens = self._build_holdout_scenarios(smoke=smoke)
        with ProcessPoolExecutor(max_workers=min(2, self.workers)) as pool:
            holdout_base, holdout_best = list(
                pool.map(
                    evaluate_candidate_suite,
                    [(self.baseline_params, holdout_scens), (self.best_ever_params, holdout_scens)],
                )
            )

        print(
            f"  Baseline  hold-out: fitness={holdout_base['fitness']:7.1f} | "
            f"resp={holdout_base['aggregate']['respawns']} curb={holdout_base['aggregate']['curb_violation_frames']} "
            f"off={holdout_base['aggregate']['off_track_frames']} prog={holdout_base['aggregate']['total_progress']:.2f} "
            f"spd={holdout_base['aggregate']['avg_speed_mps']:.3f}m/s",
            flush=True,
        )
        print(
            f"  Optimized hold-out: fitness={holdout_best['fitness']:7.1f} | "
            f"resp={holdout_best['aggregate']['respawns']} curb={holdout_best['aggregate']['curb_violation_frames']} "
            f"off={holdout_best['aggregate']['off_track_frames']} prog={holdout_best['aggregate']['total_progress']:.2f} "
            f"spd={holdout_best['aggregate']['avg_speed_mps']:.3f}m/s",
            flush=True,
        )

        exported = (
            holdout_best["aggregate"]["respawns"] == 0
            and holdout_best["aggregate"]["wrong_way"] == 0
            and holdout_best["aggregate"]["off_track_frames"] == 0
            and holdout_best["aggregate"]["curb_violation_frames"] <= holdout_base["aggregate"]["curb_violation_frames"]
            and holdout_best["fitness"] > holdout_base["fitness"]
        )
        if exported:
            out_payload = {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "holdout_fitness_baseline": holdout_base["fitness"],
                "holdout_fitness_optimized": holdout_best["fitness"],
                "holdout_aggregate": holdout_best["aggregate"],
                "control_overrides": self.best_ever_params,
            }
            self.optimized_out_path.write_text(
                yaml.safe_dump(out_payload, sort_keys=False),
                encoding="utf-8",
            )
            print(f"[Stage C] Exported strictly better parameters -> {self.optimized_out_path}", flush=True)
        else:
            print("[Stage C] Kept baseline (optimized did not strictly beat baseline with zero regressions).", flush=True)

        elapsed_s = time.perf_counter() - t_start
        report = self.write_html_report(holdout_base, holdout_best, exported, elapsed_s)
        print(f"[Done] Report written -> {report} (total wall={elapsed_s:.1f}s)", flush=True)
        return {
            "exported": exported,
            "report_path": str(report),
            "checkpoint_path": str(self.checkpoint_path),
            "holdout_baseline": holdout_base,
            "holdout_optimized": holdout_best,
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Overnight Domain-Randomized CMA-ES Trainer for 1:64 RC Racer")
    p.add_argument("--hours", type=float, default=None, help="Wall-clock time budget in hours (e.g. 8.0 for overnight)")
    p.add_argument("--generations", type=int, default=40, help="Maximum CMA-ES generations (default 40; set 500 with --hours)")
    p.add_argument("--popsize", type=int, default=10, help="Population size per generation (default 10)")
    p.add_argument("--steps", type=int, default=750, help="Sim steps per training scenario @ 25fps (750 = 30s)")
    p.add_argument("--holdout-steps", type=int, default=1250, help="Sim steps per hold-out scenario @ 25fps (1250 = 50s)")
    p.add_argument("--workers", type=int, default=None, help="Parallel CPU worker processes")
    p.add_argument("--resume", action="store_true", help="Resume from outputs/training/checkpoint.json")
    p.add_argument("--skip-video-audit", action="store_true", help="Skip Stage A real-video perception audit")
    p.add_argument("--smoke-test", action="store_true", help="Fast 2-generation end-to-end smoke test (~45s)")
    p.add_argument("--apply-optimized", action="store_true", help="Merge config/optimized_params.yaml into config/control.yaml and exit")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def apply_optimized_to_control(
    optimized_path: str | Path = "config/optimized_params.yaml",
    control_path: str | Path = "config/control.yaml",
) -> bool:
    """Safely merge exported `config/optimized_params.yaml` overrides into `config/control.yaml`."""
    opt_p = Path(optimized_path)
    ctrl_p = Path(control_path)
    if not opt_p.exists() or not ctrl_p.exists():
        print(f"[Apply] Missing file: {opt_p} or {ctrl_p}")
        return False
    opt_data = yaml.safe_load(opt_p.read_text(encoding="utf-8")) or {}
    overrides = opt_data.get("control_overrides", {}) or {}
    if not overrides:
        print("[Apply] No control_overrides found in optimized_params.yaml.")
        return False
    cfg = yaml.safe_load(ctrl_p.read_text(encoding="utf-8")) or {}
    ctrl_sec = cfg.get("control", {}) or {}
    for k, v in overrides.items():
        ctrl_sec[k] = v
    cfg["control"] = ctrl_sec
    ctrl_p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[Apply] Merged {len(overrides)} optimized parameters into {ctrl_p}")
    return True


def main() -> None:
    args = parse_args()
    if args.apply_optimized:
        apply_optimized_to_control()
        return
    if args.smoke_test:
        trainer = OvernightTrainer(
            workers=args.workers or min(6, max(1, (os.cpu_count() or 4) - 1)),
            popsize=6,
            steps_per_scenario=160,
            holdout_steps=220,
            seed=args.seed,
        )
        trainer.run(max_generations=2, resume=False, skip_video_audit=True, smoke=True)
        return

    max_gens = args.generations
    if args.hours is not None and args.generations == 40:
        max_gens = 1000  # Let --hours govern overnight stopping cleanly
    trainer = OvernightTrainer(
        workers=args.workers,
        popsize=args.popsize,
        steps_per_scenario=args.steps,
        holdout_steps=args.holdout_steps,
        seed=args.seed,
    )
    trainer.run(
        max_generations=max_gens,
        max_hours=args.hours,
        resume=args.resume,
        skip_video_audit=args.skip_video_audit,
        smoke=False,
    )


if __name__ == "__main__":
    main()
