# Software Requirements Specification (SRS)
**Project:** Autonomous FPV RC Racer — Unified Real-Time Perception, Control & Digital Twin Framework  
**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

## 1. System Overview & Scope
The system provides a single, unified, real-time closed-loop autonomous driving framework for the **1:64 Tech FPV Car** (`wheelbase = 4.4 cm`, `width = 3.0 cm`, `max_steer = 19.0°`, `R_min = 13.0 cm`, `25 FPS H.264 RTSP`, `UDP 23458`). It combines a surface-agnostic topological BEV ego-corridor perception engine, a latency-compensated **Smith Predictor + Front-Axle Stanley + Pure Pursuit Feedforward + Closed-Form CBF Curb Safety Filter + 4-Stage Exit-Anchor Recovery** controller, a context-isolated Safe Online Learner, a Digital Twin 2.5D FPV simulator, and lock-step telemetry logging (`original.mp4`, `overlay.mp4`, `commands.csv`, `DEMO_SUMMARY.html`).

## 2. Functional Requirements

### 2.1 Video & Simulation Sources (`FR-SRC`)
- **FR-SRC-01:** Support three interchangeable input modes via a unified `FrameSource` interface: `TechFPVFrameSource` (`25 FPS` zero-queue RTSP), `FPVSimulatorSource` (`30 FPS` Digital Twin), and `VideoFileSource` (recorded `.mp4`/`.avi` replay).
- **FR-SRC-02:** Automatically scan `data/sample_videos/` and include a built-in synthetic video generator (`src/vision/sample_generator.py`) for zero-setup evaluation.

### 2.2 Perception & Visual Overlay (`FR-VIS`)
- **FR-VIS-01:** Apply S13b-calibrated bottom-50% ROI (`roi_top = 0.50`, matching measured `0.534*H` horizon) with purple-LED bottom-10% immunity and raw-gray polarity canonicalization with hysteresis (supporting both `dark_on_light` poster boards and `light_on_dark` asphalt mats).
- **FR-VIS-02:** Extract full-width curb barriers (connected-component red/white curb absorption on asphalt; solid-border classification on poster board) and perform **Bumper-Anchored Topological Ego-Corridor Propagation** so parallel/future track segments beyond a curb are topologically unreachable.
- **FR-VIS-03:** Maintain an Ego-Motion Kalman-predicted centerline with 3-height innovation gating, row-binned ridge-regularized polynomial fitting, auto-scaled `px_per_m`, and symmetric curb-to-centerline fallback (for both asphalt and poster board).
- **FR-VIS-04:** Render the Trapezoid ROI polygon, detected left/right curbs, smooth yellow centerline (`BGR: (0, 230, 255)`), `Wheel` (`0%–100%`) & `Speed` (`0%–100%`), `STATUS: TRACKING OK / CBF CURB SHIELD / RECOVERY`, `Lane Lock %`, `Vision ms`, and optional **BEV Corridor PiP**.

### 2.3 Unified Control, Curb Safety & Online Learning (`FR-CTRL`)
- **FR-CTRL-01 (Latency Compensation):** Compensate the verified `S13b` `155–170 ms` hardware/Wi-Fi delay via a **Kinematic Smith Predictor** integrating buffered commands over $\tau_{\text{tick}} = \tau_{\text{hw}} + (\text{frame\_age} + \text{vision\_ms})/1000$.
- **FR-CTRL-02 (Wide-Line & Stanley/PP):** Combine Front-Axle Stanley (scaled by physical velocity $v_{\text{est}}$), Speed-Adaptive Pure Pursuit Curvature Feedforward, and a **Curvature-Feasible Wide-Line Planner** (allowing safe outer-margin entry for `11.5 cm` turns with `R_min = 13.0 cm`).
- **FR-CTRL-03 (Closed-Form CBF Curb Shield):** Enforce a smooth discrete-time Control Barrier Function on both left and right curb distances (active on BOTH outside drift and inside apexes) with coordinated speed reduction.
- **FR-CTRL-04 (4-Stage Exit-Anchor Recovery):** Detect off-track exits early, track relative dead-reckoning pose `(x_rel, y_rel, yaw_rel)`, steer back via curb/roadbed centroid, enforce `|yaw_rel| <= 90°` anti-U-turn and post-reentry heading verification, and apply a `0.35 s` re-entry speed ramp.
- **FR-CTRL-05 (Safe Multi-Lap Learning):** Run a context-isolated (`mode + layout/surface`) SafeOpt-style online learner (`src/control/online_tuner.py`) with monotonic safety (curb violations block speed increases and trigger safe backoff).

### 2.4 Telemetry & Frame-Exact Logging (`FR-LOG`)
- **FR-LOG-01:** Record `original.mp4`, `overlay.mp4`, `commands.csv` (`time,frame,wheel,speed`), and `DEMO_SUMMARY.html` in strict 1:1 lock-step synchronization at the exact source frame rate (`25 FPS` Live Car, exact video FPS, `30 FPS` Simulator).

### 2.5 Web & Smartphone User Interface (`FR-UI`)
- **FR-UI-01:** Provide a responsive, zero-scroll `100vh` Warm Daylight Studio cockpit (`http://localhost:8000`) with zero-buffer binary `/ws/video` canvas, BEV PiP toggle, Left/Right Curb Clearance bars, 60-second Ex4 race timer, AC Power health pill, and a 3-tab sidebar (`Race & Sim`, `Calibrate`, `Replay & Logs`).
- **FR-UI-02:** Support `Autonomous AI` and `Manual Drive` (touch steering + 3-gear selector + automatic stop on window blur/focus loss).

### 2.6 Hardware Abstraction & Calibration (`FR-HAL`)
- **FR-HAL-01:** Drive the physical **Tech FPV Car** via `TechFPVCarDriver` (`src/hardware/tech_fpv_car.py`: zero-queue PyAV RTSP with `512 KB` buffer / `NOBUFFER` / `LOW_DELAY` / `thread_count=1`, `150 ms` stale-frame guard, coordinated `25 Hz` UDP `23458` 16-byte XOR packets, `drive_enabled` hardware safety gate, 6-layer calibration including breakaway kickstart and asymmetric L/R steering scale).

## 3. Non-Functional Requirements
- **NFR-01 (Total End-to-End Latency):** Laptop capture-to-UDP processing $\le 12\text{ ms}$ (vision $< 10\text{ ms}$), keeping total system latency $\le 0.20\text{ s}$ (`~165–175 ms` typical on AC power).
- **NFR-02 (KISS Portability):** Lightweight dependencies (zero PyTorch/Docker bloat), offline-safe `START.bat` and `start.sh` launchers.
- **NFR-03 (Reliability):** All vision, control, CBF, hardware safety gate, and zero-respawn/zero-curb-violation E2E tests must pass via `pytest`.
