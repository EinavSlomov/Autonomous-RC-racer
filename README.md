# Autonomous FPV RC Racer (`autonomous-rc-racer`)

**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

A clean, modular, low-latency autonomous driving, metric BEV perception, calibration, 1:64 Digital Twin simulation, and overnight CMA-ES optimization framework for the **1:64 Tech FPV Car** (`wheelbase = 4.4 cm`, `width = 3.0 cm`, `max_steer = 19.0°`, `R_min = 12.8 cm`, `25 FPS H.264 RTSP`, `UDP 23458`). Built around the **KISS (Keep It Simple, Stupid)** principle with pure-NumPy/OpenCV dependencies (~15s install, offline-safe launchers, responsive desktop + smartphone web cockpit).

---

## Quick Start (One-Click Launch)

### Windows
Double-click **`START.bat`** in the project root.  
It automatically creates a local virtual environment (`venv`), verifies dependencies **offline-safely** (never blocks when connected to the car's Wi-Fi `172.16.11.1`), starts the **Warm Daylight Racing Studio** on `http://localhost:8000`, and opens your browser.

### macOS / Linux / WSL
```bash
chmod +x start.sh
./start.sh
```

> **Operational Rule (`S13b`):** Always run the laptop plugged into **AC Power** during live autonomous runs — battery power doubles laptop processing latency compared to AC power (`5–7 ms` vision, `0%` drops). The topbar displays a live `AC OK / BATTERY` health pill.

---

## Connecting the Physical "Tech FPV Car" (Live Car Mode)
1. Power on the **Tech FPV Car** and connect your laptop to its Wi-Fi Access Point (`WIFI_...`, password = last 8 digits of SSID).
2. Open `http://localhost:8000` (desktop or smartphone) and switch the topbar to **`🚗 Live Car`**.
3. `TechFPVCarDriver` (`src/hardware/tech_fpv_car.py`) automatically connects to:
   - **Car IP:** `172.16.11.1`
   - **RTSP Live Video:** `rtsp://172.16.11.1/live/ch00_1` (Zero-queue PyAV decoder with native `YUV420p` → OpenCV SIMD `BGR` conversion: `buffer_size=512KB`, `max_delay=0`, `NOBUFFER`, `LOW_DELAY`, `thread_count=1`, `150 ms` stale-frame guard).
   - **UDP Control Port:** `23458` (immediate `<1 ms` dispatch + coordinated `25 Hz` heartbeat, 16-byte XOR-checksum packet, `drive_enabled` hardware safety gate, zero reverse).
4. **End-to-End Latency Budget:** `140–160 ms` (car hardware + Wi-Fi) + `5–7 ms` (laptop capture → metric BEV vision → SE(2) control → UDP) = **`~150–170 ms` (`≤ 0.17 s < 0.20 s`)**, dynamically compensated per frame by the SE(2) `KinematicStatePredictor`.
5. **Safety:** Pausing, pressing **`🛑 STOP`** (`Space`), losing browser focus in Manual mode (`window.blur`), stale frames `> 150 ms`, or shutting down immediately transmits repeated `(Wheel=50%, Speed=0%)` stop packets.

---

## Clean Modular Architecture (`src/`)

- **`src/core/config.py`**: Single Source of Truth typed dataclasses for `config/control.yaml` & `config/hardware.yaml` (zero silent hardcoded overrides).
- **Metric BEV Vision Engine (`src/vision/`):**
  - `calibration_bev.py`: Cached `CV_16SC2` single-pass barrel undistortion + calibrated `S13b` pinhole IPM LUT (`220×180`, isotropic `500 px/m` = `2 mm/px`).
  - `corridor_extractor.py`: O(N) `cv2.calcHist` polarity (`0.17 ms`), CIELAB hole-filled roadbed segmentation, half-res background-close + geodesic glare healing, geometric curb-vs-dash classifier, C++ `cv2.floodFill` ego-corridor, C++ `cv2.distanceTransform` metric clearance map `dist_map_m`, and honest `on_track_score`.
  - `path_extractor.py`: 2D arc-length ridge walker (`path_metric_m`, true 2D Menger curvature `1/m`, handles 90°/180° bends cleanly).
  - `overlay.py` & `lane_tracker.py`: Decoupled HUD/BEV PiP renderer and clean Facade (`5.3–6.9 ms` mean on real 720p/478p FPV footage).
- **Predictive Control & Safety (`src/control/`):**
  - `state_predictor.py`: RK2 bicycle integration (`dx_fwd_m, dy_right_m, dyaw_right_rad`) with full SE(2) rigid path transformation.
  - `hybrid_ctrl.py`: Regulated Pure Pursuit + Front-Axle Stanley blend on `path_metric_m`, far-curvature Wide-Line entry planner, **2D Sampling-MPC Rollout Safety Filter** over `dist_map_m` (`< 0.15 ms`), and Braking-Distance Friction-Circle speed planner.
  - `recovery.py`: True 4-stage (`0/1/2/3`) closed-loop recovery with roadbed-centroid homing, `|yaw_rel| <= 85°` anti-U-turn guard, and `0.35 s` Stage-2 ramp.
  - `online_tuner.py`: Context-isolated safe online learner (no compounding double-backoff).
- **True 1:64 Digital Twin Simulator (`src/sim/fpv_simulator.py`):**
  - Exact 1:64 metric scale (`wheelbase=4.4 cm`, `width=3.0 cm`, `max_steer=19°`, `track_width=12.0 cm`, `S13b` pinhole+barrel camera).
  - 6 physically verified layouts (`official_mat`, `pink_poster_real`, `white_poster_real`, `parallel_lanes`, `hairpins`, `chicane`) with `R_min >= 11.7 cm` and `min_lane_sep >= 19.8 cm` + `SimDomainParams` domain randomization (`168 ms` latency + jitter, `-8%` trim, stiction, asymmetric coasting, understeer, radial glare, penumbra shadows, purple LED).
- **Overnight Domain-Randomized CMA-ES Trainer (`src/training/overnight_trainer.py`):**
  - Pure-NumPy multi-core `ProcessPoolExecutor` optimizer with Stage A real-video audit, Stage B lexicographic safety-first CMA-ES across randomized physics/lighting, and Stage C unseen 12-scenario hold-out validation + `TRAINING_REPORT.html`.

---

## Verified Benchmark Results (Full Honest Matrix — Zero Omissions)

### 1. True 1:64 Digital Twin Simulator (60 s = 1,500 frames @ 25 FPS, ALL 12 Scenarios with Classroom Clutter, Diagonal Shadows & Dim Exposure)

| Track Layout | Classroom Stress (`168ms` + `-8%` trim + clutter + shadow + dim + glare + LED) | Laps (60s) | Respawns | Wrong-Way | Curb Hits | Off-Track | Lane Lock | Mean Vision | Avg Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`official_mat`** | Off | **3** | **0** | **0** | **0** | **0** | `100.0%` | `6.73 ms` | `0.217 m/s` |
| **`official_mat`** | **ON** | **1** | **0** | **0** | **0** | **0** | `99.6%` | `6.89 ms` | `0.116 m/s` |
| **`pink_poster_real`** | Off | **3** | **0** | **0** | **0** | **0** | `100.0%` | `7.11 ms` | `0.218 m/s` |
| **`pink_poster_real`** | **ON** | **1** | **0** | **0** | `19` | **0** | `97.9%` | `6.73 ms` | `0.117 m/s` |
| **`white_poster_real`** | Off | **3** | **0** | **0** | **0** | **0** | `100.0%` | `7.23 ms` | `0.214 m/s` |
| **`white_poster_real`** | **ON** | **1** | **0** | **0** | `32` | **0** | `98.3%` | `6.92 ms` | `0.112 m/s` |
| **`parallel_lanes`** | Off | **2** | **0** | **0** | **0** | **0** | `100.0%` | `6.43 ms` | `0.244 m/s` |
| **`parallel_lanes`** | **ON** | **1** | **0** | **0** | **0** | **0** | `99.6%` | `6.32 ms` | `0.140 m/s` |
| **`hairpins`** | Off | **4** | **0** | **0** | **0** | **0** | `100.0%` | `6.60 ms` | `0.255 m/s` |
| **`hairpins`** | **ON** | **2** | **0** | **0** | **0** | **0** | `100.0%` | `5.87 ms` | `0.153 m/s` |
| **`chicane`** | Off | **4** | **0** | **0** | **0** | **0** | `100.0%` | `7.11 ms` | `0.255 m/s` |
| **`chicane`** | **ON** | **2** | **0** | **0** | **0** | **0** | `100.0%` | `5.49 ms` | `0.154 m/s` |

### 2. Real Recorded Classroom FPV Videos (`data/sample_videos/`, 5,268 frames)

| Video | Frames | Resolution | Lane Lock | Mean `|Δlat|` | Mean Vision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4.mp4`** | `818` | `848×478` | `95.1%` | `0.032` | **`4.83 ms`** |
| **`5.mp4`** | `1,501` | `848×478` | `92.4%` | `0.060` | **`4.64 ms`** |
| **`6.mp4`** | `595` | `848×478` | `97.0%` | `0.069` | **`4.91 ms`** |
| **`7.mp4`** | `899` | `848×478` | `99.7%` | `0.028` | **`4.90 ms`** |
| **`8.mp4`** | `1,455` | `848×478` | `99.4%` | `0.036` | **`4.97 ms`** |

---

## Overnight Simulator Optimization (CMA-ES)
To optimize `ControlConfig` parameters overnight across randomized 1:64 physics, latency, trim, glare, and all real-world track layouts:
```bash
# Quick 2-generation smoke test (~45s)
.\venv\Scripts\python.exe -m src.training.overnight_trainer --smoke-test

# Full overnight run (e.g., 6-8 hours across 6 CPU cores, resumable via --resume)
.\venv\Scripts\python.exe -m src.training.overnight_trainer --hours 8 --workers 6

# Review outputs/training/TRAINING_REPORT.html, then optionally merge exported overrides:
.\venv\Scripts\python.exe -m src.training.overnight_trainer --apply-optimized
```

---

## Testing & Verification
Run the full automated unit & end-to-end integration test suite (45 tests):
```bash
.\venv\Scripts\python.exe -m pytest -v
```
