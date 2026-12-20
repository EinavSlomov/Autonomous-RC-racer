# Technical Review: FPV RC Car Simulation Environments

## 1. Objective
To validate our autonomous control loop prior to physical track testing (and achieve reliable Sim-to-Real transfer + automated overnight optimization), we require a simulation environment that faithfully matches our verified `S13b` **1:64 Tech FPV Car** measurements:
1. True `1:64` physical dimensions: `wheelbase = 4.4 cm`, `car_width = 3.0 cm`, `max_steer = 19.0°` (`R_min = 12.8 cm`), `track_width = 12.0 cm`, `max_speed = 0.85 m/s`.
2. Calibrated low-mounted wide-angle FPV camera (`h = 3.2 cm`, `x = 3.6 cm` forward of rear axle, `pitch = +2.4°`, `horizon = 0.534*H`, `f = 581 px @ 1280w`, radial barrel distortion `k1 = -0.18`, bottom-10% purple LED glow, overhead specular glare, and penumbra shadows).
3. Both dark-asphalt racing mats (dashed white centerline, alternating red/white curbs, checkered Start/Finish, infield details) and light hand-drawn poster boards (`pink_poster_real` with blue arrow sign & tiled gray room floor, `white_poster_real` matching the Dec 17 board).
4. Realistic `SimDomainParams` domain randomization: continuous variable latency (`145–195 ms` + jitter), mechanical trim bias (`±9%`), asymmetric steering gain, motor stiction deadband, battery speed scaling, asymmetric acceleration vs coasting deceleration, high-speed understeer, and sensor noise — running headless across multi-core CPU workers without GPUs.

## 2. Evaluation of Existing Simulators

| Simulator | Strengths | Limitations for This Challenge | Verdict |
| :--- | :--- | :--- | :--- |
| **CARLA** | Photorealistic urban environments, full sensor suite. | Heavy GPU/VRAM requirements; built for full-scale highways rather than indoor mini RC mats. | Rejected (Overkill & heavy) |
| **DonkeyCar Sim (Unity)** | Built for scale RC lane-following; supports WebSocket control. | Fixed Unity track assets do not match our 1:64 mat's `12 cm` hairpins, pink/white hand-drawn poster boards, or S13b camera geometry; requires external binaries. | Partially suitable (Reference architecture) |
| **Gym-Duckietown** | Lightweight Python/OpenGL, good lane-following benchmark. | Rigid tile-based grid geometry and yellow-center/white-edge road rules opposite to our mat's white-center/red-white-curb and poster-board layouts. | Rejected (Rule & visual mismatch) |
| **Webots** | Accurate rigid-body physics and camera sensors. | Steep setup overhead for non-CS users (violates KISS requirement) and slower multi-core headless optimization throughput. | Rejected (Setup friction) |

## 3. Selected Solution: True 1:64 Metric Digital Twin (`src/sim/fpv_simulator.py`)
We built a dedicated, pure Python/OpenCV Digital Twin calibrated 1:1 to `S13b` hardware measurements:
- **Exact 1:64 Scale & Physics:** `MAT_W=1280 mm × MAT_H=1640 mm` (`1 px = 1 mm`), RK2 bicycle kinematics with servo rate-limiting, stiction, asymmetric coasting, understeer, and `SimDomainParams` domain randomization.
- **6 Physically Verified Layouts:** `official_mat`, `pink_poster_real`, `white_poster_real`, `parallel_lanes`, `hairpins`, and `chicane` — every layout automatically verified via unit tests to satisfy `R_min >= 11.0 cm` and `min_lane_sep >= 15.0 cm`.
- **Strict Quantitative Metrics:** Tracks exact body-edge `curb_violation_count`, `off_track`, `respawn_count`, `wrong_way_count`, `lateral_distance_m`, and `lap_count`, powering both CI regression tests (`tests/test_e2e.py`) and multi-core overnight CMA-ES optimization (`src/training/overnight_trainer.py`).
