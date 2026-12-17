# Technical Review: FPV RC Car Simulation Environments

## 1. Objective
To validate our autonomous control loop prior to physical track testing (and achieve reliable Sim-to-Real transfer), we require a simulation environment that closely mirrors our verified `S13b` **1:64 Tech FPV Car** measurements:
1. Low-mounted wide-angle FPV camera (`3.2 cm` height, `3.6 cm` forward of rear axle, `~95°` pinhole / `113°` barrel FOV, `0.534*H` horizon, bottom-10% purple LED glow in dim rooms).
2. Both dark-asphalt racing mats (dashed white centerline, alternating red/white curbs, checkered Start/Finish) and light hand-drawn poster boards (black borders, black dashed centerline).
3. Realistic `1:64` kinematic bicycle dynamics with toggleable **Real-Car Stress Profile** (`168 ms` latency injection, `-8%` mechanical trim bias, motor stiction, purple LED glow) and a **Parallel Lanes** multi-track stress layout, running at $\ge 60\text{ FPS}$ on standard student laptops without GPUs.

## 2. Evaluation of Existing Simulators

| Simulator | Strengths | Limitations for This Challenge | Verdict |
| :--- | :--- | :--- | :--- |
| **CARLA** | Photorealistic urban environments, full sensor suite. | Heavy GPU/VRAM requirements; built for full-scale highways rather than indoor mini RC mats. | Rejected (Overkill & heavy) |
| **DonkeyCar Sim (Unity)** | Built for scale RC lane-following; supports WebSocket control. | Fixed Unity track assets do not match our mat's sharp hairpins, hand-drawn poster boards, or parallel-lane stress cases; requires external binaries. | Partially suitable (Reference architecture) |
| **Gym-Duckietown** | Lightweight Python/OpenGL, good lane-following benchmark. | Rigid tile-based grid geometry and yellow-center/white-edge road rules opposite to our mat's white-center/red-white-curb and poster-board layouts. | Rejected (Rule & visual mismatch) |
| **Webots** | Accurate rigid-body physics and camera sensors. | Steep setup overhead for non-CS users (violates KISS requirement) and slower iteration speed. | Rejected (Setup friction) |

## 3. Selected Solution: Custom 2.5D Kinematic FPV Digital Twin (`src/sim/fpv_simulator.py`)
We built a dedicated, zero-dependency Python/OpenCV Digital Twin tailored directly to our hardware and Ex4 requirements:
- **Physics & Stress Twin:** Kinematic Bicycle Model with optional `real_car_stress` mode injecting the exact `S13b` measured `168 ms` latency, `-8%` trim bias, motor stiction, and bottom-10% purple LED glow.
- **4 Track Layouts & 2 Surface Themes:** `official_mat`, `hairpins`, `chicane`, and `parallel_lanes` (tight adjacent-lane disambiguation stress test) in both `asphalt` (red/white curbs) and `poster_board` (black-on-light) themes.
- **Strict Quantitative Metrics:** Tracks `curb_violation_count` (body edge touching inner curb), `off_track`, `respawn_count`, `wrong_way_count`, `lateral_distance_m`, and `lap_count` for automated Pass/Fail regression testing.
