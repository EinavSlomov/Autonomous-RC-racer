# Software Requirements Specification (SRS)
**Project:** Autonomous FPV RC Racer — Metric BEV Perception, Predictive Control, 1:64 Digital Twin & CMA-ES Optimization  
**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

## 1. System Overview & Scope
The system provides a clean, unified, real-time closed-loop autonomous driving framework for the **1:64 Tech FPV Car** (`wheelbase = 4.4 cm`, `width = 3.0 cm`, `max_steer = 19.0°`, `R_min = 12.8 cm`, `25 FPS H.264 RTSP`, `UDP 23458`). It combines a Single-Source-of-Truth configuration layer (`src/core/config.py`), a calibrated Metric BEV Corridor perception engine (`src/vision/`), an SE(2) latency-compensated **Regulated Pure Pursuit + Front-Axle Stanley + 2D Sampling-MPC Rollout Safety Filter + 4-Stage Closed-Loop Recovery** controller (`src/control/`), a context-isolated Safe Online Learner, a true `1:64` Digital Twin simulator (`src/sim/`), an overnight Domain-Randomized CMA-ES training engine (`src/training/`), and non-blocking lock-step telemetry logging (`original.mp4`, `overlay.mp4`, `commands.csv`, `DEMO_SUMMARY.html`).

## 2. Functional Requirements

### 2.1 Video & Simulation Sources (`FR-SRC`)
- **FR-SRC-01:** Support three interchangeable input modes via a unified `FrameSource` interface: `TechFPVFrameSource` (`25 FPS` zero-queue RTSP), `FPVSimulatorSource` (`1:64` Digital Twin), and `VideoFileSource` (recorded `.mp4`/`.avi` replay).
- **FR-SRC-02:** Automatically scan `data/sample_videos/` (strictly FPV footage; external phone videos isolated in `data/reference_external/`) and include a built-in synthetic video generator (`src/vision/sample_generator.py`).

### 2.2 Metric BEV Perception & Visual Overlay (`FR-VIS`)
- **FR-VIS-01:** Perform single-pass cached `CV_16SC2` barrel undistortion + calibrated `S13b` pinhole IPM warp (`220×180`, `500 px/m` = `2 mm/px`) with O(N) `cv2.calcHist` polarity detection and bottom-10% purple-LED immunity.
- **FR-VIS-02:** Segment poster-board/mat roadbeds in CIELAB with `RETR_EXTERNAL` interior hole-filling, heal glare-faded markings via geodesic dilation, classify curb barriers geometrically (never discarding wide hairpin outer walls), and run C++ `cv2.floodFill` + `cv2.distanceTransform` for an exact 2D metric clearance field `dist_map_m` and honest `on_track_score`.
- **FR-VIS-03:** Trace a 2D arc-length polyline `path_metric_m` (immune to 90°/180° multi-valued `x(y)` breakdown) with true 2D Menger curvature (`1/m`) and minimum arc-length floor-rejection gate.
- **FR-VIS-04:** Render detected curbs, smooth yellow 2D centerline (`BGR: (0, 230, 255)`), `Wheel` (`0%–100%`) & `Speed` (`0%–100%`), `STATUS: TRACKING OK / ROLLOUT SHIELD / RECOVERY`, `Lane Lock %`, `Vision ms`, `Track Score`, and optional **BEV Distance-Corridor PiP**.

### 2.3 Predictive Control, 2D Rollout Safety & Online Learning (`FR-CTRL`)
- **FR-CTRL-01 (SE(2) Latency Compensation):** Compensate the verified `S13b` `155–170 ms` hardware/Wi-Fi delay via `KinematicStatePredictor` RK2 integration `(dx_fwd_m, dy_right_m, dyaw_right_rad)` applied directly to `path_metric_m`.
- **FR-CTRL-02 (Pure Pursuit + Stanley + Wide-Line):** Combine Regulated Pure Pursuit and Front-Axle Stanley on `path_metric_m`, far-curvature Wide-Line entry planning (enabling `11.5 cm` hairpins with `R_min = 12.8 cm`), and Braking-Distance Friction-Circle speed scheduling.
- **FR-CTRL-03 (2D Sampling-MPC Rollout Safety Filter):** Evaluate candidate bicycle arcs directly on `dist_map_m` (`< 0.15 ms`) to guarantee body-edge clearance against both side curbs and 90°/180° corner walls, with an analytic 1D CBF fallback when `dist_map_m` is absent.
- **FR-CTRL-04 (4-Stage Closed-Loop Recovery):** Implement Stages `0/1/2/3` with roadbed-centroid homing, `|yaw_rel| <= 85°` anti-U-turn guard, post-reentry heading verification, and `0.35 s` Stage-2 speed ramp.
- **FR-CTRL-05 (Safe Multi-Lap Learning & Overnight CMA-ES):** Provide a context-isolated Safe Online Learner (`src/control/online_tuner.py`) plus a multi-core Domain-Randomized CMA-ES overnight trainer (`src/training/overnight_trainer.py`) with lexicographic safety-first fitness and hold-out validation.

### 2.4 Telemetry & Frame-Exact Logging (`FR-LOG`)
- **FR-LOG-01:** Record `original.mp4`, `overlay.mp4`, `commands.csv` (`time,frame,wheel,speed`), and `DEMO_SUMMARY.html` using a non-blocking writer queue (`put_nowait` with drop counter so disk I/O never stalls UDP) and strict `PASS` criteria requiring zero off-track AND zero curb-violation frames.

### 2.5 Web & Smartphone User Interface (`FR-UI`)
- **FR-UI-01:** Provide a responsive, zero-scroll `100vh` Warm Daylight Studio cockpit (`http://localhost:8000`) with event-driven zero-polling binary `/ws/video`, BEV PiP toggle, Left/Right Curb Clearance bars, 60-second race timer, AC Power health pill, and per-field debounced parameter updates (never clobbering unrelated calibration settings).
- **FR-UI-02:** Support `Autonomous AI` and `Manual Drive` (touch steering + 3-gear selector + automatic stop on window blur/focus loss).

### 2.6 Hardware Abstraction & Calibration (`FR-HAL`)
- **FR-HAL-01:** Drive the physical **Tech FPV Car** via `TechFPVCarDriver` (`src/hardware/tech_fpv_car.py`: zero-queue PyAV native `YUV420p` → OpenCV SIMD `BGR` decode, `512 KB` buffer / `NOBUFFER` / `LOW_DELAY` / `thread_count=1`, `150 ms` stale-frame guard, coordinated `25 Hz` UDP `23458` 16-byte XOR packets, `drive_enabled` hardware safety gate, full 6-layer calibration persisted via `src/core/config.py`).

## 3. Non-Functional Requirements
- **NFR-01 (Total End-to-End Latency):** Laptop capture-to-UDP processing $\le 10\text{ ms}$ (verified `5.3–7.5 ms` mean vision on real FPV video), keeping total system latency $\le 0.20\text{ s}$ (`~155–170 ms` typical on AC power).
- **NFR-02 (KISS Portability):** Lightweight pure-NumPy/OpenCV/FastAPI dependencies (zero PyTorch/Docker bloat), offline-safe `START.bat` and `start.sh` launchers.
- **NFR-03 (Reliability):** All 45 unit, vision, control, rollout safety, CMA-ES, hardware safety gate, track geometry invariant, and zero-respawn/zero-curb-violation E2E tests must pass via `pytest -v`.
