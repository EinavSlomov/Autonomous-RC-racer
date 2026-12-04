# Autonomous FPV RC Racer (`autonomous-rc-racer`)

**Course:** Introduction to Software Engineering (I2SE) — Exercise 4: The Amazing Race  
**Authors:** Einav Slomov and Ohad Ben Nun

An end-to-end, real-time autonomous driving, simulation, and telemetry framework for a 1:20–1:28 scale FPV RC car. Designed around the **KISS (Keep It Simple, Stupid)** principle so any student or evaluator can launch, calibrate, and test the system with a single click.

## Core Capabilities
1. **Real-Time Computer Vision & Overlay:** Extracts the track centerline from low-angle FPV video feeds (filtering out background clutter), renders a smooth yellow trajectory overlay, and displays real-time `Wheel` (`0%–100%`, `50%` = straight) and `Speed` (`0%–100%`) commands.
2. **Hybrid Control + Online Adaptation:** Combines a deterministic **Pure Pursuit + PID** geometric controller (guaranteed safe baseline) with a lightweight **Contextual Bandit / Online Tuner** that adapts cornering speed and lookahead distance across laps without risking off-track excursions.
3. **Custom FPV Track Simulator:** Lightweight 2.5D top-down + ground-level FPV perspective simulator featuring a multi-layout track generator to validate generalization before physical hardware deployment.
4. **Daylight Web & Mobile Studio:** Clean, high-contrast, touch-friendly web interface (`FastAPI` + vanilla JS/CSS) for live monitoring, real-time parameter tuning (`Max Speed`, `Steering Gain`), emergency stop, and one-click race log export.
5. **Hardware Abstraction Layer (HAL):** Decoupled driver interface (`SimDriver`, `MockDriver`, and ready-to-bind `WiFiCarDriver`) allowing instant transition to the physical RC car once received.

## Quick Start (One-Click Launch)

### Windows
Double-click **`START.bat`** in the project root.  
It automatically creates a local Python virtual environment (`venv`), installs dependencies on first run, starts the server on `http://localhost:8000`, and opens your browser.

### macOS / Linux / WSL
```bash
chmod +x start.sh
./start.sh