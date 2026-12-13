"""Headless PPO training & evaluation pipeline for FPVRacerEnv."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.rl.racer_env import FPVRacerEnv


class _ChannelsFirstWrapper(gym.ObservationWrapper):
    """Transpose (H, W, C) float32 [0..1] observations to (C, H, W) for SB3 CnnPolicy."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        h, w, c = env.observation_space.shape  # type: ignore[misc]
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(c, h, w), dtype=np.float32
        )

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return np.transpose(obs, (2, 0, 1))


def evaluate_policy(
    model: PPO,
    layouts: tuple[str, ...] = ("official_mat", "hairpins", "chicane"),
    steps_per_layout: int = 900,
) -> dict[str, Any]:
    """Evaluate a PPO policy deterministically across simulator layouts."""
    per_layout: dict[str, dict[str, Any]] = {}
    all_rewards: list[float] = []
    all_speeds: list[float] = []
    total_laps = 0
    clean_completions = 0

    for layout in layouts:
        env = FPVRacerEnv(layout=layout, max_steps=steps_per_layout, domain_randomization=False)
        obs, _ = env.reset(seed=42, options={"layout": layout, "random_start": False, "clean_obs": True})
        ep_reward = 0.0
        speeds: list[float] = []
        laps = 0
        off_tracks = 0

        for _ in range(steps_per_layout):
            obs_chw = np.transpose(obs, (2, 0, 1))
            action, _ = model.predict(obs_chw, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += float(reward)
            speeds.append(float(info.get("speed_pct", 0.0)))
            laps = max(laps, int(info.get("lap_count", 0)))
            if terminated:
                off_tracks += 1
                break
            if truncated:
                break

        mean_spd = float(np.mean(speeds)) if speeds else 0.0
        all_rewards.append(ep_reward)
        all_speeds.append(mean_spd)
        total_laps += laps
        if off_tracks == 0:
            clean_completions += 1

        per_layout[layout] = {
            "episode_reward": round(ep_reward, 2),
            "laps_completed": laps,
            "mean_speed_pct": round(mean_spd, 1),
            "off_track_terminated": off_tracks > 0,
            "steps_survived": len(speeds),
        }

    return {
        "mean_episode_reward": round(float(np.mean(all_rewards)), 2),
        "mean_speed_pct": round(float(np.mean(all_speeds)), 1),
        "total_laps_completed": total_laps,
        "lap_completion_rate": round(clean_completions / max(1, len(layouts)), 2),
        "per_layout": per_layout,
    }


def train(
    timesteps: int = 60000,
    output_model: str | Path = "models/rl_racer_ppo.zip",
    report_path: str | Path = "models/rl_training_report.json",
    smoke_test: bool = False,
    resume_path: str | Path | None = None,
    fixed_layout: str | None = None,
) -> dict[str, Any]:
    """Train PPO(CnnPolicy) on FPVRacerEnv and save model + benchmark report."""
    total_steps = 512 if smoke_test else int(timesteps)
    n_envs = 2 if smoke_test else 4

    def _make_env(seed_offset: int):
        def _init():
            env = _ChannelsFirstWrapper(
                FPVRacerEnv(layout=fixed_layout, max_steps=900, domain_randomization=True)
            )
            env.reset(seed=100 + seed_offset)
            return Monitor(env)
        return _init

    vec_env = DummyVecEnv([_make_env(i) for i in range(n_envs)])

    if resume_path and Path(resume_path).exists():
        model = PPO.load(str(resume_path), env=vec_env, device="cpu")
        model.learning_rate = 1.5e-4
    else:
        model = PPO(
            "CnnPolicy",
            vec_env,
            learning_rate=3e-4,
            n_steps=256 if smoke_test else 512,
            batch_size=64 if smoke_test else 128,
            n_epochs=2 if smoke_test else 6,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            policy_kwargs={"normalize_images": False},
            verbose=1,
            device="cpu",
        )

    eval_steps = 120 if smoke_test else 1800
    untrained_eval = evaluate_policy(model, steps_per_layout=eval_steps)

    t0 = time.perf_counter()
    model.learn(total_timesteps=total_steps)
    train_sec = time.perf_counter() - t0

    model_file = Path(output_model)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_file))

    trained_eval = evaluate_policy(model, steps_per_layout=eval_steps)

    report = {
        "algorithm": "PPO (CnnPolicy)",
        "observation_space": "84x84x1 grayscale CLAHE ROI [0..1]",
        "action_space": "Continuous [steer_norm (-1..1), speed_norm (0..1)]",
        "total_timesteps": total_steps,
        "n_envs": n_envs,
        "training_time_sec": round(train_sec, 2),
        "model_path": str(model_file),
        "untrained_baseline": untrained_eval,
        "trained_policy": trained_eval,
    }

    rep_file = Path(report_path)
    rep_file.parent.mkdir(parents=True, exist_ok=True)
    rep_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    vec_env.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO RL driver for Autonomous FPV RC Racer")
    parser.add_argument("--timesteps", type=int, default=60000, help="Total PPO training timesteps")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick 512-step CI smoke test")
    parser.add_argument("--output-model", type=str, default="models/rl_racer_ppo.zip")
    parser.add_argument("--report-path", type=str, default="models/rl_training_report.json")
    parser.add_argument("--resume", type=str, default=None, help="Optional existing model path to fine-tune")
    parser.add_argument("--layout", type=str, default=None, help="Optional fixed layout for focused training")
    args = parser.parse_args()

    report = train(
        timesteps=args.timesteps,
        output_model=args.output_model,
        report_path=args.report_path,
        smoke_test=args.smoke_test,
        resume_path=args.resume,
        fixed_layout=args.layout,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
