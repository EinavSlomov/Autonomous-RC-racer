# Step-by-Step Execution Plan (Atomized Commits)

> **Instructions for AI Coding Agent (Antigravity):**
> Execute this plan sequentially, **one Milestone / Commit at a time**. After completing each step, verify that the code runs cleanly without errors and create a descriptive Git commit before moving to the next step. Do not skip tests or UI design requirements.

---

## Milestone 1: Project Scaffolding & One-Click Launchers
- **Commit 1 (`chore: initialize directory structure, configs, and dependencies`):**
  - Create `src/`, `web/`, `config/`, `tests/`, `data/sample_videos/`, and `outputs/`.
  - Create `requirements.txt` with `opencv-python`, `numpy`, `fastapi`, `uvicorn[standard]`, `pyyaml`, `python-multipart`, `pytest`, `httpx`.
  - Create `config/control.yaml` (ROI ratio, HSV/adaptive thresholds, Pure Pursuit lookahead bounds, PID gains, EMA smoothing alpha, max speed cap) and `config/hardware.yaml` (mode: `sim`/`mock`/`udp`/`http`, target IP, port, command endpoints).
- **Commit 2 (`feat: add cross-platform one-click START launchers`):**
  - Create `START.bat` (Windows) and `start.sh` (macOS/Linux) that automatically create/activate `venv`, install `requirements.txt` if missing, launch the FastAPI server on `http://localhost:8000`, and open the default browser automatically.

## Milestone 2: Core Vision Pipeline & Overlay Renderer
- **Commit 3 (`feat: implement synthetic FPV sample video generator for zero-setup testing`):**
  - Create `src/vision/sample_generator.py` to generate a realistic 15-second `data/sample_videos/synthetic_demo.mp4` featuring a perspective-projected racing mat (dark asphalt, dashed white centerline, red/white curbs, and noisy upper background) if no user video is present.
- **Commit 4 (`feat: implement lane perception, BEV tracking, and yellow centerline overlay`):**
  - Create `src/vision/lane_tracker.py` implementing:
    - Bottom-52% ROI cropping to ignore background desks/chairs.
    - Dual-feature lane extraction (white dashed centerline + red/white curb boundary fallback).
    - Polynomial / spline centerline fitting with EMA temporal smoothing.
    - Overlay renderer drawing a smooth yellow path (`(0, 230, 255)`) and crisp green telemetry (`Wheel: XX%`, `Speed: YY%`).
- **Commit 5 (`test: add unit tests for lane perception and overlay rendering`):**
  - Create `tests/test_vision.py` verifying ROI isolation, centerline accuracy on straight/curved synthetic frames, and output frame dimensions.

## Milestone 3: Hybrid Control, Recovery & Online Adaptive Tuner
- **Commit 6 (`feat: implement Pure Pursuit + PID controller with lost-line recovery`):**
  - Create `src/control/hybrid_ctrl.py` computing steering `[-1, 1]` $\rightarrow$ `[0%, 100%]` (`50%` center) and curvature-scheduled speed `[0%, 100%]`.
  - Include state-memory Lost-Line Recovery when lane confidence drops.
- **Commit 7 (`feat: add lightweight contextual-bandit online parameter tuner`):**
  - Create `src/control/online_tuner.py` implementing a safe UCB/Contextual Bandit optimizer that adjusts cornering speed multiplier and lookahead distance across laps based on lateral tracking error, strictly bounded by safety limits.
- **Commit 8 (`test: add unit tests for control bounds, recovery state, and online tuner`):**
  - Create `tests/test_control.py` validating `0%–100%` clamping, `50%` neutral steering, and safe fallback behavior.

## Milestone 4: Custom 2.5D FPV Simulator & Frame-Exact Race Logger
- **Commit 9 (`feat: build 2.5D FPV track simulator with 3 selectable layouts`):**
  - Create `src/sim/fpv_simulator.py` with a Kinematic Bicycle Model, perspective FPV camera projection (rendering dashed white centerlines, red/white curbs, and simulated glare), a top-down mini-map renderer, and 3 track layouts (`standard`, `hairpins`, `chicane`).
- **Commit 10 (`feat: implement lock-step RaceRecorder for video and CSV logging`):**
  - Create `src/logging/race_recorder.py` saving `original.mp4`, `overlay.mp4`, and `commands.csv` (`time,frame,wheel,speed`) synchronized at the exact video frame rate, plus a ZIP bundler for easy download.
- **Commit 11 (`feat: implement Hardware Abstraction Layer (HAL) for future RC car`):**
  - Create `src/hal/car_driver.py` with `VehicleInterface`, `SimCarDriver`, `MockCarDriver`, and a ready-to-configure `WiFiCarDriver` (UDP/HTTP JSON sender driven by `config/hardware.yaml`).

## Milestone 5: Warm Daylight Web & Mobile UI + End-to-End Integration
- **Commit 12 (`feat: build FastAPI backend with MJPEG video stream and WebSocket telemetry`):**
  - Create `src/pipeline.py` and `src/main.py` connecting `FrameSource` $\rightarrow$ `LaneTracker` $\rightarrow$ `HybridController` $\rightarrow$ `VehicleInterface` $\rightarrow$ `RaceRecorder`, exposing REST endpoints for mode switching, live slider tuning, track selection, and ZIP log download.
- **Commit 13 (`feat: build Warm Daylight Racing Studio frontend (Desktop + Mobile)`):**
  - Create `web/index.html`, `web/styles.css`, and `web/app.js` adhering strictly to the spacious, bright editorial aesthetic:
    - Warm cream background (`#FAF7F2`), ivory cards (`#FFFDF9`), sand borders (`#E6DEC8`), cobalt primary buttons (`#1D4ED8`), sage lap status (`#15803D`), coral emergency stop (`#DC2626`).
    - Uncluttered 3-zone layout: Top bar (Mode switcher: Video / Simulator / Live Car + Emergency Stop), Large Center Stage (FPV Overlay stream + Simulator Mini-Map), and Spacious Control Panel (Start/Pause, Max Speed slider, Steering Gain slider, Download Race Logs button).
- **Commit 14 (`test: add end-to-end integration and CSV synchronization tests`):**
  - Create `tests/test_e2e.py` running a full simulated lap and verifying that `original.mp4`, `overlay.mp4`, and `commands.csv` have identical frame counts and valid telemetry ranges.
- **Commit 15 (`docs: finalize README with benchmark metrics and demo instructions`):**
  - Run a 60-second benchmark in the simulator, record lap count and FPS metrics, and update `README.md` with clear instructions for adding real RC car IP/protocol details later.