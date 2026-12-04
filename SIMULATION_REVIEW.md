# Technical Review: FPV RC Car Simulation Environments

## 1. Objective
To validate our autonomous control loop prior to physical hardware testing, we require a simulation environment that closely mirrors:
1. A low-mounted FPV camera (approx. 3–5 cm above ground level) with wide-angle perspective distortion.
2. High-contrast indoor racing mats featuring dashed white centerlines and red-white alternating curbs.
3. Lightweight 1:20–1:28 scale kinematic steering dynamics (`Wheel` and `Speed` percentage inputs) running at $\ge 50\text{ FPS}$ on standard student laptops without dedicated GPUs.

## 2. Evaluation of Existing Simulators

| Simulator | Strengths | Limitations for This Challenge | Verdict |
| :--- | :--- | :--- | :--- |
| **CARLA** | Photorealistic urban environments, full sensor suite. | Heavy GPU/VRAM requirements; designed for full-scale highway vehicles rather than indoor mini RC mats. | Rejected (Overkill & heavy) |
| **DonkeyCar Sim (Unity)** | Built specifically for scale RC lane-following; supports WebSocket control. | Fixed Unity track assets do not match our mat's sharp hairpins and dashed-line geometry; requires external binary downloads. | Partially suitable (Reference architecture) |
| **Gym-Duckietown** | Lightweight Python/OpenGL, good lane-following benchmark. | Rigid tile-based grid geometry and specific yellow-center/white-edge road rules opposite to our mat's white-center/red-white-curb layout. | Rejected (Rule & visual mismatch) |
| **Webots** | Accurate rigid-body physics and camera sensors. | Steep setup overhead for non-CS users (violates KISS requirement) and slower iteration speed for track layout randomization. | Rejected (Setup friction) |

## 3. Selected Solution: Custom 2.5D Kinematic FPV Simulator
We construct a dedicated, zero-dependency Python simulator (`src/sim/fpv_simulator.py`) tailored directly to the physical track geometry:
- **Physics Model:** Kinematic Bicycle Model parameterized for a 1:24 RC wheelbase, realistic steering rate limits, and speed-dependent lateral grip.
- **FPV Camera Renderer:** Real-time inverse-homography perspective projection that renders the 2D racing mat from a 4 cm camera height with configurable pitch, FOV, simulated indoor lighting glare, and dashed centerlines + red/white curbs.
- **Track Generalization Generator:** Includes 3 selectable track layouts (Standard Mat, Tight Hairpin Circuit, High-Speed Oval/Chicane) to ensure the control algorithm generalizes when the physical track changes on race day.
- **Dual-View Telemetry:** Displays both the top-down mini-map (vehicle pose & lookahead target) and the exact FPV camera view fed into the vision pipeline.