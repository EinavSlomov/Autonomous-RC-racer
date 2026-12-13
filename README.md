# Autonomous FPV RC Racer (`autonomous-rc-racer`)

**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

An end-to-end, real-time autonomous driving, **Reinforcement Learning (`PPO CnnPolicy`)**, simulation, and telemetry framework for a 1:20–1:28 scale FPV RC car. Designed around the **KISS (Keep It Simple, Stupid)** principle so any student or evaluator can launch, train, calibrate, and test the system with a single click.

## Quick Start (One-Click Launch)

### Windows
Double-click **`START.bat`** in the project root.  
It automatically creates a local Python virtual environment (`venv`), installs dependencies, starts the **External AI Inference Server** on port `8001`, starts the **Warm Daylight Racing Studio** on `http://localhost:8000`, and opens your browser.

### macOS / Linux / WSL
```bash
chmod +x start.sh
./start.sh
```

## Core Capabilities
1. **Vision-Only RL Autonomous Driver (`RLPilot` + `PPO CnnPolicy`):** Trained across `85,000` timesteps in `FPVRacerEnv` (`src/rl/racer_env.py`) using `84x84x1` grayscale CLAHE ROI observations (no privileged simulator coordinates) and continuous `[Wheel, Speed]` actions.
2. **Decoupled External AI Inference Server (`src/ai_server/server.py`):** Standalone FastAPI microservice on port `8001` (`/predict`, `/health`) configured via `AI_SERVER_URL` (or `config/control.yaml`), with automatic in-process local fallback if unreachable.
3. **Real-Time Computer Vision & HUD Overlay (`src/vision/lane_tracker.py`):** Extracts the dashed white centerline via Grayscale + CLAHE, Trapezoidal ROI masking (`0.68` top / `0.92` bottom), BEV vertical dash bridging, and contour continuity filtering, rendering the yellow centerline, Trapezoid ROI polygon, `Wheel`, `Speed`, `STATUS`, `Lane Lock %`, and `PILOT: RL-PPO` + `Inference ms`.
4. **Custom 2.5D Kinematic FPV Simulator (`src/sim/fpv_simulator.py`):** 3 selectable layouts (`official_mat`, `hairpins`, `chicane`) with wrong-way guard and forward-aligned safe respawn.
5. **Zero-Scroll Desktop & Dual-Thumb Mobile Studio:** Responsive `100vh`/`100dvh` Warm Daylight UI with 1-scan smartphone QR pairing, `Manual Drive` (portrait & landscape gamepad modes with `22%` cruise idle), and lock-step `original.mp4` / `overlay.mp4` / `commands.csv` / `DEMO_SUMMARY.html` export.

## Technical Review of Related Simulators
| Simulator | Strengths | Limitations for This Challenge | Verdict |
| :--- | :--- | :--- | :--- |
| **CARLA** | Photorealistic urban environments, full sensor suite. | Heavy GPU/VRAM requirements; designed for full-scale highway vehicles rather than indoor mini RC mats. | Rejected (Overkill & heavy) |
| **DonkeyCar Sim (Unity)** | Built specifically for scale RC lane-following; supports WebSocket control. | Fixed Unity track assets do not match our mat's sharp hairpins and dashed-line geometry; requires external binary downloads. | Partially suitable (Reference architecture) |
| **Gym-Duckietown** | Lightweight Python/OpenGL, good lane-following benchmark. | Rigid tile-based grid geometry and yellow-center/white-edge road rules opposite to our mat's white-center/red-white-curb layout. | Rejected (Visual & rule mismatch) |
| **Custom `FPVSimulator`** | Zero-dependency Python/OpenCV 2.5D perspective renderer + Bicycle Model calibrated to the 1:24 lab mat (`official_mat`, `hairpins`, `chicane`) at >150 FPS on CPU. | Simplified 2D planar kinematics (no suspension roll). | **Selected** |

## RL Training Mechanism, Reward Design & External Inference
- **Environment (`src/rl/racer_env.py`):** `FPVRacerEnv(gymnasium.Env)` outputs `(84, 84, 1)` normalized `[0..1]` grayscale CLAHE ROI frames and accepts continuous actions `[-1, 1] x [0, 1]` mapped to `Wheel (0%..100%)` and `Speed (25%..85%)`.
- **Shaped Reward Function:**
  - Forward track progress: `+1.5 * (delta_progress * 100.0)`
  - Centerline alignment: `+0.5 * (1.0 - normalized_center_offset)`
  - Speed bonus: `+0.3 * speed_norm`
  - Off-track / wrong-way termination penalty: `-10.0` (`terminated=True`)
- **Domain Randomization:** Randomizes starting waypoint, track layout, brightness/contrast jitter, and Gaussian sensor noise on every `reset()`.
- **Training Command:**
  ```bash
  python -m src.rl.train_rl --timesteps 60000
  ```
- **External Inference Architecture:** `RLPilot` (`src/control/rl_pilot.py`) sends base64 observations to `AI_SERVER_URL` (`http://127.0.0.1:8001/predict`) and falls back seamlessly to local `PPO.load("models/rl_racer_ppo.zip")` if the remote server is offline. `Classic Baseline` (Pure Pursuit + PID) remains selectable in the Tuning drawer for comparison.

## Benchmark Results (Untrained vs. Trained RL-PPO, 60s / 1800 Frames)
| Layout | Untrained Baseline (Steps / Laps) | Trained RL-PPO (Steps / Laps) | Off-Track Terminations (Trained) |
| :--- | :--- | :--- | :--- |
| **`official_mat`** | `150 / 1800` (`0` laps, off-track) | **`1800 / 1800` (`2` laps)** | **`0`** |
| **`hairpins`** | `37 / 1800` (`0` laps, off-track) | **`1800 / 1800` (`3` laps)** | **`0`** |
| **`chicane`** | `72 / 1800` (`0` laps, off-track) | **`1800 / 1800` (`3` laps)** | **`0`** |
| **Overall** | `33.99` mean reward, `0%` completion | **`1130.29` mean reward, `100%` completion (`8` laps)** | **`0`** |

## Testing Strategy
Run the full automated `pytest` suite covering `FPVRacerEnv`, `RLPilot`, external `/predict` inference, vision ROI/perception, control bounds, and lock-step E2E recording:
```bash
pytest -v
```

## Connecting the Physical RC Car (`config/hardware.yaml`)
Open `config/hardware.yaml` and set `mode: "udp"` (or `"http"`) with your car's IP and port, then switch the UI source mode to **Car** (`live`).
