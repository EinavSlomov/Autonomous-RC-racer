# Autonomous FPV RC Racer (`autonomous-rc-racer`)

**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

An end-to-end, real-time autonomous driving, **Reinforcement Learning (`PPO CnnPolicy`)**, simulation, and hardware-control framework for the **Tech FPV Car** (1:20–1:28 scale Wi-Fi FPV RC car). Designed around the **KISS (Keep It Simple, Stupid)** principle so any student or evaluator can launch, train, drive, and export race logs with a single click.

## Quick Start (One-Click Launch)

### Windows
Double-click **`START.bat`** in the project root.  
It automatically creates a local Python virtual environment (`venv`), installs dependencies, starts the **Warm Daylight Racing Studio** on `http://localhost:8000`, and opens your browser. *(If `AI_SERVER_URL` is set, it also launches the external AI inference server on port `8001`.)*

### macOS / Linux / WSL
```bash
chmod +x start.sh
./start.sh
```

## Connecting the Physical "Tech FPV Car" (Live Car Mode)
1. Power on the **Tech FPV Car** and wait ~5 seconds for its Wi-Fi Access Point to appear.
2. On your laptop, connect to the car's Wi-Fi network:
   - **SSID:** `WIFI_...` (printed on the car / manual)
   - **Password:** the **last 8 digits** of the SSID (if prompted)
3. Verify connectivity in the Studio UI by switching the top-bar source mode to **`Car`** (`live`).
4. `TechFPVCarDriver` (`src/hardware/tech_fpv_car.py`) automatically connects to:
   - **Car IP:** `172.16.11.1`
   - **RTSP Live Video:** `rtsp://172.16.11.1/live/ch00_1` (`CAP_PROP_BUFFERSIZE = 1` low-latency reader thread with auto-reconnect)
   - **UDP Control Port:** `23458` (~20 Hz heartbeat sending the 16-byte protocol packet with XOR checksum at byte 14; `Wheel` `0%..100%` mapped to `0x40..0xC0` with `0x80` = straight, forward `Speed` `0%..100%` mapped above `0x80` with `0x80` = stopped).
5. **Safety:** Pausing, switching modes, pressing **`🛑 STOP`** (`Space`), or shutting down immediately transmits repeated `(Wheel=50%, Speed=0%)` stop packets.

## Core Architecture
1. **Vision-Only RL Driver (`RLPilot` + `PPO CnnPolicy`):** Primary autonomous driver (`src/control/rl_pilot.py`) trained across `85,000` timesteps in `FPVRacerEnv` (`src/rl/racer_env.py`) using `84x84x1` grayscale CLAHE ROI observations and continuous `[Wheel, Speed]` actions, smoothed by an EMA + slew-rate output filter. Runs in-process by default (`< 3 ms` latency) or via external `AI_SERVER_URL` microservice (`src/ai_server/server.py`, port `8001`).
2. **Classic Geometric Baseline (`HybridController`):** Pure Pursuit + PID controller with dynamic apex racing-line, asymmetric corner speed scheduling, anti-loop recovery, and intra-lap/inter-lap `OnlineTuner` — selectable via the top-bar **`🧠 RL Model | 📐 Classic`** toggle.
3. **Real-Time Computer Vision & HUD (`src/vision/lane_tracker.py`):** Grayscale + CLAHE, Trapezoidal ROI (`0.68` top / `0.92` bottom), BEV vertical dash bridging, and contour continuity filtering, rendering the yellow centerline, Trapezoid ROI polygon, `Wheel`, `Speed`, `STATUS`, `Lane Lock %`, and `PILOT` + `Inference ms`.
4. **Custom 2.5D Kinematic FPV Simulator (`src/sim/fpv_simulator.py`):** 3 layouts (`official_mat`, `hairpins`, `chicane`) with wrong-way guard and forward-aligned safe respawn.
5. **Zero-Scroll Desktop Cockpit (`web/`):** `100vh` Warm Daylight Studio with 3-zone topbar, `Manual Drive` (latching 3-gear selector `1 · SLOW 25%`, `2 · MED 45%`, `3 · FAST 70%`, `🛑 STOP 0%` + spring-back steering wheel), and lock-step `original.mp4` / `overlay.mp4` / `commands.csv` / `DEMO_SUMMARY.html` export.

## Technical Review of Related Simulators
| Simulator | Strengths | Limitations for This Challenge | Verdict |
| :--- | :--- | :--- | :--- |
| **CARLA** | Photorealistic urban environments, full sensor suite. | Heavy GPU/VRAM requirements; designed for full-scale highway vehicles rather than indoor mini RC mats. | Rejected (Overkill & heavy) |
| **DonkeyCar Sim (Unity)** | Built specifically for scale RC lane-following; supports WebSocket control. | Fixed Unity track assets do not match our mat's sharp hairpins and dashed-line geometry; requires external binary downloads. | Partially suitable (Reference architecture) |
| **Gym-Duckietown** | Lightweight Python/OpenGL, good lane-following benchmark. | Rigid tile-based grid geometry and yellow-center/white-edge road rules opposite to our mat's white-center/red-white-curb layout. | Rejected (Visual & rule mismatch) |
| **Custom `FPVSimulator`** | Zero-dependency Python/OpenCV 2.5D perspective renderer + Bicycle Model calibrated to the 1:24 lab mat (`official_mat`, `hairpins`, `chicane`) at >150 FPS on CPU. | Simplified 2D planar kinematics (no suspension roll). | **Selected** |

## RL Training & Benchmark Results (60s / 1800 Frames)
- **Train Command:** `python -m src.rl.train_rl --timesteps 60000`
- **Training Evaluation (`models/rl_training_report.json`):**

| Layout | Untrained Baseline (Steps / Laps) | Trained RL-PPO (Steps / Laps) | Off-Track Terminations (Trained) |
| :--- | :--- | :--- | :--- |
| **`official_mat`** | `150 / 1800` (`0` laps, off-track) | **`1800 / 1800` (`2` laps)** | **`0`** |
| **`hairpins`** | `37 / 1800` (`0` laps, off-track) | **`1800 / 1800` (`3` laps)** | **`0`** |
| **`chicane`** | `72 / 1800` (`0` laps, off-track) | **`1800 / 1800` (`3` laps)** | **`0`** |
| **Overall** | `33.99` mean reward, `0%` completion | **`1130.29` mean reward, `100%` completion (`8` laps)** | **`0`** |

- **Closed-Loop Pipeline Benchmark (`official_mat`, `RLPilot` with EMA/slew):** `2.99` laps in 60s, **`0 / 1800` off-track**, **`0` respawns**, `97.6 FPS`, `2.87 ms` mean inference.

## Ex4 Deliverables Checklist & Testing Strategy
- [x] Vision-only `PPO("CnnPolicy")` RL driver trained in `FPVRacerEnv` (`models/rl_racer_ppo.zip`)
- [x] Optional external AI inference microservice (`src/ai_server/server.py`) with `< 3 ms` in-process fallback
- [x] Real-time yellow centerline overlay + Trapezoid ROI + `Wheel` & `Speed` HUD (`src/vision/lane_tracker.py`)
- [x] Frame-exact `original.mp4`, `overlay.mp4`, `commands.csv`, and `DEMO_SUMMARY.html` (`src/logging/race_recorder.py`)
- [x] Physical **Tech FPV Car** RTSP + UDP `23458` driver (`src/hardware/tech_fpv_car.py`)
- [x] Automated unit & integration tests (`tests/`):
  ```bash
  pytest -v
  ```
