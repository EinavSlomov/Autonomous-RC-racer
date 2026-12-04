# Software Requirements Specification (SRS)
**Project:** Autonomous FPV RC Car Control & Simulation Framework

## 1. System Overview & Scope
The system provides a closed-loop autonomous driving pipeline capable of processing low-mounted FPV camera streams, computing steering (`Wheel`) and throttle (`Speed`) commands in real time, simulating vehicle dynamics on multi-layout racing mats, and logging synchronized telemetry.

## 2. Functional Requirements

### 2.1 Video & Simulation Sources (`FR-SRC`)
- **FR-SRC-01:** Support three interchangeable input modes via a unified `FrameSource` interface: `VideoFileSource`, `FPVSimulatorSource`, and `LiveCameraSource`.
- **FR-SRC-02:** Automatically scan `data/sample_videos/` for `.mp4`/`.avi` files and include a built-in synthetic video generator so evaluators can test immediately without external files.

### 2.2 Perception & Visual Overlay (`FR-VIS`)
- **FR-VIS-01:** Apply dynamic Region-of-Interest (ROI) cropping (bottom 52% of frame) to eliminate background clutter (chairs, desks, feet).
- **FR-VIS-02:** Detect track boundaries (red/white curbing) and dashed white centerlines under varying indoor lighting using adaptive color/gradient filtering and Bird's-Eye View (BEV) homography.
- **FR-VIS-03:** Render a smooth yellow centerline trajectory (`BGR: (0, 230, 255)`) and legible green telemetry text (`Wheel: XX%`, `Speed: YY%`) onto the output frame.

### 2.3 Control & Online Adaptation (`FR-CTL`)
- **FR-CTL-01:** Map internal steering `[-1.0, 1.0]` to `[0%, 100%]` (`50%` = dead center, `>50%` = right, `<50%` = left) and throttle `[0.0, 1.0]` to `[0%, 100%]` (no reverse required).
- **FR-CTL-02:** Implement a **Pure Pursuit + PID** baseline controller with curvature-based speed scheduling (decelerating before sharp turns, accelerating on straights) and Exponential Moving Average (EMA) smoothing to prevent steering oscillation.
- **FR-CTL-03:** Implement **Lost-Line Recovery**: if lane confidence drops below threshold for $N$ consecutive frames, hold the last known turn direction at crawl speed until the lane re-enters the FOV.
- **FR-CTL-04:** Integrate a lightweight **Online Adaptive Tuner** (Contextual Bandit / UCB) that adjusts lookahead distance and cornering speed cap across completed laps while enforcing strict mathematical safety bounds.

### 2.4 Telemetry & Frame-Exact Logging (`FR-LOG`)
- **FR-LOG-01:** Record `original.mp4`, `overlay.mp4`, and `commands.csv` (`time,frame,wheel,speed`) in strict lock-step synchronization matching the exact source video frame rate.

### 2.5 Web & Mobile User Interface (`FR-UI`)
- **FR-UI-01:** Provide a responsive web dashboard accessible on desktop and smartphone browsers (`http://<host-ip>:8000`).
- **FR-UI-02:** **Visual Design ("Warm Daylight Studio"):** Use a warm, glare-free light palette (`#FAF7F2` cream background, `#FFFDF9` ivory cards, `#E6DEC8` sand borders, `#1D4ED8` cobalt primary actions, `#15803D` sage status, `#D97706` amber steering accents, `#DC2626` emergency stop). Avoid dark neon themes or cluttered multi-panel layouts.
- **FR-UI-03:** Include large, ergonomic controls: Mode Switcher, Start/Pause, prominent Emergency Stop, two wide calibration sliders (`Max Speed Cap`, `Steering Gain`), and a one-click ZIP/file download button for race logs.

### 2.6 Hardware Abstraction (`FR-HAL`)
- **FR-HAL-01:** Route all actuator commands through `VehicleInterface` configured via `config/hardware.yaml` (supporting `mock`, `sim`, `udp`, and `http` backends) so physical RC car integration requires zero algorithmic changes.

## 3. Non-Functional Requirements
- **NFR-01 (Latency):** End-to-end frame processing time $\le 20\text{ ms}$ ($\ge 50\text{ FPS}$) on standard laptop CPUs.
- **NFR-02 (Portability):** Zero Docker dependency; self-bootstrapping via `START.bat` and `start.sh`.
- **NFR-03 (Reliability):** All core vision, control, simulation, and CSV logging modules must pass automated `pytest` unit and integration tests.