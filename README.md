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
```

## Demo Walkthrough
1. Open `http://localhost:8000` (or `http://<your-laptop-ip>:8000` from a smartphone on the same Wi-Fi).
2. In **Simulator** mode, select a track layout (`Standard Mat`, `Tight Hairpin Circuit`, or `High-Speed Chicane`) and click **Start Autonomous**.
3. Switch to **Video** mode to run the vision + control pipeline on any `.mp4`/`.avi` file in `data/sample_videos/` (or the auto-generated `synthetic_demo.mp4`).
4. Tune **Max Speed Cap** and **Steering Gain** live, test **EMERGENCY STOP**, and click **Download Race Logs (ZIP)** to export synchronized `original.mp4`, `overlay.mp4`, and `commands.csv`.

## Connecting the Physical RC Car (`config/hardware.yaml`)
When your physical Wi-Fi RC car arrives, no algorithmic code changes are needed. Open `config/hardware.yaml` and update:
```yaml
mode: "udp" # or "http" depending on your car's firmware

wifi_car:
  ip: "192.168.4.1"       # Set to the RC car's IP address
  udp_port: 4210          # UDP port if mode: "udp"
  http_port: 80           # HTTP port if mode: "http"
  http_endpoint: "/api/control"
  timeout_sec: 0.15
  failsafe_stop_on_disconnect: true
```
`WiFiCarDriver` sends JSON payloads `{"wheel": <0..100>, "speed": <0..100>}` (where `wheel: 50.0` is straight) over UDP or HTTP POST. Switch the UI mode to **Live Car** to drive with the live camera stream.

## 60-Second Simulator Benchmark
Measured across all 3 simulator layouts (`1800` frames at `30 Hz` simulated time, `848x478` FPV resolution):
- **`official_mat`:** `2.89` laps (`0` respawns, `25 / 1800` off-track = `1.39%`, `179.4 FPS`, `2.29 ms` mean vision latency)
- **`hairpins`:** `3.86` laps (`5` respawns, `85 / 1800` off-track = `4.72%`, `190.8 FPS`, `2.17 ms` mean vision latency)
- **`chicane`:** `5.79` laps (`0` respawns, `0 / 1800` off-track = `0.00%`, `195.4 FPS`, `2.11 ms` mean vision latency)

## Running Tests
```bash
pytest -v
```
