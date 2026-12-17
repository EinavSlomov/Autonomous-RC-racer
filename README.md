# Autonomous FPV RC Racer (`autonomous-rc-racer`)

**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

A single, unified, real-time autonomous driving, perception, calibration, and Digital Twin simulation framework for the **1:64 Tech FPV Car** (`wheelbase = 4.4 cm`, `width = 3.0 cm`, `max_steer = 19.0°`, `R_min = 13.0 cm`, `25 FPS H.264 RTSP`, `UDP 23458`). Built around the **KISS (Keep It Simple, Stupid)** principle with lightweight dependencies (~15s install, offline-safe launchers, responsive desktop + smartphone web cockpit).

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

> **Operational Rule (`S13b`):** Always run the laptop plugged into **AC Power** during live autonomous runs — battery power doubles laptop processing latency (`~20 ms` + `2.5%` dropped frames) compared to AC power (`6–11 ms`, `0%` drops). The topbar displays a live `AC OK / BATTERY` health pill.

---

## Connecting the Physical "Tech FPV Car" (Live Car Mode)
1. Power on the **Tech FPV Car** and connect your laptop to its Wi-Fi Access Point (`WIFI_...`, password = last 8 digits of SSID).
2. Open `http://localhost:8000` (desktop or smartphone) and switch the topbar to **`🚗 Live Car`**.
3. `TechFPVCarDriver` (`src/hardware/tech_fpv_car.py`) automatically connects to:
   - **Car IP:** `172.16.11.1`
   - **RTSP Live Video:** `rtsp://172.16.11.1/live/ch00_1` (Zero-queue PyAV decoder: `buffer_size=512KB`, `max_delay=0`, `NOBUFFER`, `LOW_DELAY`, `thread_count=1`, `150 ms` stale-frame guard).
   - **UDP Control Port:** `23458` (immediate `<1 ms` dispatch + coordinated `25 Hz` heartbeat, 16-byte XOR-checksum packet, `drive_enabled` hardware safety gate, zero reverse).
4. **End-to-End Latency Budget:** `140–160 ms` (car hardware + Wi-Fi) + `≤ 10 ms` (laptop capture → vision → control → UDP) = **`~150–170 ms` (`≤ 0.17 s < 0.20 s`)**, dynamically compensated per frame by the Kinematic Smith Predictor.
5. **Safety:** Pausing, pressing **`🛑 STOP`** (`Space`), losing browser focus in Manual mode (`window.blur`), stale frames `> 150 ms`, or shutting down immediately transmits repeated `(Wheel=50%, Speed=0%)` stop packets.

---

## Unified Core Architecture (One Perfected Algorithm)
1. **Surface-Agnostic Topological Ego-Corridor Vision (`src/vision/lane_tracker.py`):**
   - S13b-calibrated bottom-50% ROI (`roi_top = 0.50`) with **purple-LED bottom-10% immunity** and raw-gray polarity canonicalization with hysteresis (works identically on **dark-on-light poster boards** and **light-on-dark asphalt mats**).
   - **Bumper-Anchored Topological Ego-Corridor Propagation:** treats detected curbs (connected-component red/white curb absorption or solid black borders) as impassable walls so adjacent/future track segments in the same frame are topologically unreachable.
   - **Ego-Motion EKF + 3-Height Innovation Gate + Row-Binned Ridge Polynomial Fit** + **Symmetric Curb-to-Centerline Fallback** (works when dashes disappear on *both* poster board and asphalt).
2. **Unified Predictive Controller (`src/control/hybrid_ctrl.py`):**
   - **Kinematic Smith Predictor:** integrates buffered commands over $\tau_{\text{tick}} = \tau_{\text{hw}} + (\text{frame\_age} + \text{vision\_ms})/1000$.
   - **Curvature-Feasible Wide-Line Planner:** safely uses outer lane margin on entry to negotiate tight `11.5 cm` curves with the car's physical `13.0 cm` minimum turning radius (`19.0°` max steer).
   - **Front-Axle Stanley + Speed-Adaptive Pure Pursuit Feedforward + Braking-Distance Friction-Circle Speed Planner.**
   - **Closed-Form Discrete Control Barrier Function (CBF) Curb Shield:** active on *both* outside drift and inside apexes, coordinating steering clamps and speed reduction for **zero curb violations**.
   - **4-Stage Exit-Anchor Closed-Loop Recovery:** dead-reckoning odometry, curb/roadbed-guided re-entry, `|yaw_rel| ≤ 90°` anti-U-turn guard, and post-reentry heading verification.
3. **Safe Context-Isolated Multi-Lap Learner (`src/control/online_tuner.py`):**
   - Separate profiles per `(mode, layout/surface)` so simulator speeds never contaminate Live Car calibration.
   - Monotonic safety barrier: curb violations block speed increases and trigger safe backoff.
4. **Digital Twin 2.5D FPV Simulator (`src/sim/fpv_simulator.py`):**
   - 4 track layouts (`official_mat`, `hairpins`, `chicane`, `parallel_lanes`) × 2 themes (`asphalt`, `poster_board`) + toggleable **Real-Car Stress Twin** (`168 ms` latency, `-8%` trim bias, motor stiction, bottom-10% purple LED glow).
5. **Zero-Scroll Warm Daylight Cockpit (`web/`):**
   - Zero-buffer binary `/ws/video` canvas + optional **BEV Corridor PiP**, Left/Right Curb Clearance bars, 60-second Ex4 race timer, 3-tab sidebar (`Race & Sim`, `Calibrate`, `Replay & Logs`), responsive smartphone support, and lock-step `original.mp4` / `overlay.mp4` / `commands.csv` / `DEMO_SUMMARY.html` export.

---

## Verified Benchmark Results (60s / 1800 Frames)

### 1. Digital Twin Simulator (`0` Respawns, `0` Off-Track, `0` Curb Violations!)

| Track Layout | Surface Theme | Real-Car Stress (`168ms`) | Laps (60s) | Respawns | Curb Violations | Mean / Max Lat Err | Mean Vision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`official_mat`** | Asphalt | Off | **1** | **0** | **0** | **1.7 cm / 5.1 cm** | `6.94 ms` |
| **`chicane`** | Asphalt | Off | **2** | **0** | **0** | **1.4 cm / 6.3 cm** | `6.87 ms` |
| **`parallel_lanes`** | Asphalt | Off | **1** | **0** | **0** | **2.2 cm / 8.7 cm** | `6.66 ms` |
| **`official_mat`** | Poster Board | Off | **1** | **0** | **0** | **1.8 cm / 8.0 cm** | `8.54 ms` |
| **`official_mat`** | Asphalt | **ON (`168ms` + `-8%` trim + LED)** | **1** | **0** | **0** | **5.1 cm / 17.6 cm** | `6.53 ms` |

### 2. Real Recorded FPV Videos (`data/sample_videos/`)
- `4.mp4`, `5.mp4`, `6.mp4`: **`100.0%` lane detection**, **`6.6–7.0 ms` mean vision latency** (`p95 < 9.4 ms`), lateral jump rate reduced by **~65%** vs baseline.

---

## Testing & Verification Strategy
Run the full automated unit & end-to-end integration test suite (verifying zero respawns, zero curb violations, lock-step `original.mp4 == overlay.mp4 == commands.csv`, hardware safety gate, CBF curb shield, purple LED immunity, and dark-on-light curb fallback):
```bash
pytest -v
```
