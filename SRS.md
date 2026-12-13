# Software Requirements Specification (SRS)
**Project:** Autonomous FPV RC Car Control, RL Training & Simulation Framework  
**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

## 1. System Overview & Scope
The system provides a closed-loop autonomous driving pipeline capable of processing low-mounted FPV camera streams, training and running a **Reinforcement Learning (`PPO CnnPolicy`)** vision-only driver on an external inference microservice (`AI_SERVER_URL`) with seamless local fallback, simulating vehicle dynamics on multi-layout racing mats, and logging frame-synchronized telemetry (`original.mp4`, `overlay.mp4`, `commands.csv`, `DEMO_SUMMARY.html`).

## 2. Functional Requirements

### 2.1 Video & Simulation Sources (`FR-SRC`)
- **FR-SRC-01:** Support three interchangeable input modes via a unified `FrameSource` interface: `VideoFileSource`, `FPVSimulatorSource`, and `LiveCameraSource`.
- **FR-SRC-02:** Automatically scan `data/sample_videos/` for `.mp4`/`.avi` files and include a built-in synthetic video generator so evaluators can test immediately without external files.

### 2.2 Perception & Visual Overlay (`FR-VIS`)
- **FR-VIS-01:** Apply perspective-matched Trapezoidal ROI cropping (bottom 52% of frame, `0.68` top width, `0.92` bottom width) to eliminate background clutter and side scenery.
- **FR-VIS-02:** Extract track centerlines using high-contrast Grayscale + CLAHE (`clipLimit=2.5`), Otsu/percentile thresholding, BEV vertical dash bridging, and contour continuity filtering, with red/white curb fallback.
- **FR-VIS-03:** Render the 4-point Trapezoid ROI polygon, smooth yellow centerline trajectory (`BGR: (0, 230, 255)`), `Wheel` (`0%–100%`) & `Speed` (`0%–100%`) telemetry, `STATUS: TRACKING OK / RECOVERY`, `Lane Lock %`, and `PILOT: RL-PPO (External Server / Local Fallback)` + `Inference: X.X ms` onto the output frame.

### 2.3 Reinforcement Learning & External Inference (`FR-RL`)
- **FR-RL-01 (`FPVRacerEnv`):** Wrap `FPVSimulator` in a standard `gymnasium.Env` using vision-only `84x84x1` normalized `[0..1]` grayscale CLAHE ROI observations (no privileged simulator coordinates) and continuous actions `[-1, 1] x [0, 1]` mapped to `Wheel (0%..100%)` and `Speed (25%..85%)`.
- **FR-RL-02 (Reward & Generalization):** Shape rewards with forward track progress (`+1.5 * delta_progress`), centerline alignment (`+0.5 * (1 - offset)`), speed bonus (`+0.3 * speed_norm`), and off-track/wrong-way termination penalty (`-10.0`), with domain randomization (layout, start pose, brightness/contrast jitter, sensor noise) on every `reset()`.
- **FR-RL-03 (External Inference Microservice):** Run `PPO("CnnPolicy")` on a decoupled FastAPI inference server (`src/ai_server/server.py`, port `8001`, `/predict` & `/health`) configured via `AI_SERVER_URL`, with `RLPilot` (`src/control/rl_pilot.py`) automatically falling back to local in-process inference if the remote server is unreachable.
- **FR-RL-04 (Classic Baseline):** Retain the deterministic `HybridController` (Pure Pursuit + PID + Online UCB Tuner) as a selectable `Classic Baseline` comparison option in the Tuning drawer.

### 2.4 Telemetry & Frame-Exact Logging (`FR-LOG`)
- **FR-LOG-01:** Record `original.mp4`, `overlay.mp4`, `commands.csv` (`time,frame,wheel,speed`), and a self-contained `DEMO_SUMMARY.html` scorecard in strict lock-step synchronization matching the exact source video frame rate.

### 2.5 Web User Interface (`FR-UI`)
- **FR-UI-01:** Provide a responsive, zero-scroll `100vh` Warm Daylight Studio cockpit (`http://localhost:8000`) with a 3-zone header (`Source Mode`, `AI / Manual`, `RL Model / Classic`, `Start / Pause`, `Reset`, `STOP`).
- **FR-UI-02:** Support `Autonomous AI` (`RL-PPO` primary) and `Manual Drive` (in `Simulator` and `Live Car` modes, locked to AI in `Video` mode) with a latching 3-gear speed selector (`1 · SLOW 25%`, `2 · MED 45%`, `3 · FAST 70%`, `STOP 0%`) and proportional spring-back steering wheel.

### 2.6 Hardware Abstraction (`FR-HAL`)
- **FR-HAL-01:** Route simulator/mock commands through `VehicleInterface` (`src/hal/car_driver.py`) and physical **Tech FPV Car** control through `TechFPVCarDriver` (`src/hardware/tech_fpv_car.py`: RTSP `rtsp://172.16.11.1/live/ch00_1` + 20 Hz UDP `23458` 16-byte XOR-checksum packets, zero reverse, immediate stop+center on pause/E-stop/shutdown).

## 3. Non-Functional Requirements
- **NFR-01 (Latency):** End-to-end vision + RL inference latency $\le 20\text{ ms}$ ($\ge 50\text{ FPS}$) on standard laptop CPUs.
- **NFR-02 (Portability):** Zero Docker dependency; self-bootstrapping via `START.bat` and `start.sh`.
- **NFR-03 (Reliability):** All RL environment, inference server, vision, control, simulation, and CSV logging modules must pass automated `pytest` unit and integration tests.
