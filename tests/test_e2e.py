"""End-to-end integration and lock-step CSV/video synchronization tests."""

from __future__ import annotations

import csv
from pathlib import Path
import zipfile
import cv2
from fastapi.testclient import TestClient

from src.main import app
from src.pipeline import RacingPipeline


def _count_video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"Failed to open {path}"
    cnt = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        cnt += 1
    cap.release()
    return cnt


def test_e2e_simulated_lap_and_lockstep_logging(tmp_path: Path) -> None:
    """Run a full simulated lap and verify frame-exact original.mp4, overlay.mp4, and commands.csv."""
    out_dir = tmp_path / "e2e_run"
    pipe = RacingPipeline(output_dir=out_dir)
    pipe.update_params(max_speed_cap_pct=48.0)

    try:
        completed_lap = False
        for _ in range(1800):  # up to 60 simulated seconds @ 30 FPS for official_mat at roll-proof speed
            snap = pipe.step_once(record=True, dt=1.0 / 30.0)
            assert 0.0 <= snap.wheel_pct <= 100.0
            assert 0.0 <= snap.speed_pct <= 100.0
            if snap.lap_count >= 1:
                completed_lap = True
                break

        assert completed_lap, "Vehicle did not complete a full simulated lap within 1800 frames"
        assert pipe.simulator.respawn_count == 0, f"Unexpected respawns: {pipe.simulator.respawn_count}"
        assert pipe.simulator.curb_violation_count == 0, f"Unexpected curb hits: {pipe.simulator.curb_violation_count}"

        expected_frames = pipe.recorder.frame_count
        assert expected_frames > 100

        zip_path = pipe.export_logs_zip()
        assert zip_path.exists()

        orig_frames = _count_video_frames(out_dir / "original.mp4")
        over_frames = _count_video_frames(out_dir / "overlay.mp4")
        assert orig_frames == expected_frames
        assert over_frames == expected_frames

        with (out_dir / "commands.csv").open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))

        assert rows[0] == ["time", "frame", "wheel", "speed"]
        data_rows = rows[1:]
        assert len(data_rows) == expected_frames

        prev_t = -1.0
        for idx, row in enumerate(data_rows):
            t = float(row[0])
            frame_idx = int(row[1])
            wheel = float(row[2])
            speed = float(row[3])
            assert frame_idx == idx
            assert t > prev_t
            prev_t = t
            assert 0.0 <= wheel <= 100.0
            assert 0.0 <= speed <= 100.0

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            assert {"original.mp4", "overlay.mp4", "commands.csv", "DEMO_SUMMARY.html"}.issubset(names)
            summary_html = zf.read("DEMO_SUMMARY.html").decode("utf-8")
            assert "Demo Readiness Scorecard" in summary_html
    finally:
        pipe.shutdown()


def test_fastapi_endpoints_and_ui_serving() -> None:
    """Verify Telemetry Cockpit UI and core REST endpoints respond cleanly."""
    with TestClient(app) as client:
        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "Autonomous RC Racer" in r_home.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        data = r_status.json()
        assert data["mode"] in ("simulator", "video", "live")
        assert "available_layouts" in data

        r_mode = client.post("/api/mode", json={"mode": "video"})
        assert r_mode.status_code == 200
        assert r_mode.json()["mode"] == "video"

        r_sim = client.post("/api/mode", json={"mode": "simulator", "layout": "hairpins"})
        assert r_sim.status_code == 200
        assert r_sim.json()["layout"] == "hairpins"

        r_params = client.post("/api/params", json={"max_speed_cap_pct": 80.0, "steering_gain": 1.1})
        assert r_params.status_code == 200
        assert r_params.json()["max_speed_cap_pct"] == 80.0

        r_estop = client.post("/api/estop", json={"active": True})
        assert r_estop.status_code == 200
        assert r_estop.json()["emergency_stopped"] is True

        r_rel = client.post("/api/estop", json={"active": False})
        assert r_rel.status_code == 200
        assert r_rel.json()["emergency_stopped"] is False

        r_dm = client.post("/api/drive-mode", json={"drive_mode": "manual"})
        assert r_dm.status_code == 200
        assert r_dm.json()["drive_mode"] == "manual"

        r_man = client.post("/api/manual", json={"wheel_norm": 0.4, "throttle_norm": 0.5})
        assert r_man.status_code == 200
        assert r_man.json()["ok"] is True

        r_ai = client.post("/api/drive-mode", json={"drive_mode": "autonomous"})
        assert r_ai.status_code == 200
        assert r_ai.json()["drive_mode"] == "autonomous"

        # Verify source switching across all 3 modes (video, live, simulator)
        for mode_name in ("video", "live", "simulator"):
            r_m = client.post("/api/mode", json={"mode": mode_name})
            assert r_m.status_code == 200
            assert r_m.json()["mode"] == mode_name

        # Verify tuner reset endpoint
        r_tuner_reset = client.post("/api/tuner/reset")
        assert r_tuner_reset.status_code == 200
        assert r_tuner_reset.json()["tuner"]["total_laps_tuned"] == 0

        # Switching to Video mode forces drive_mode back to autonomous
        client.post("/api/mode", json={"mode": "simulator"})
        client.post("/api/drive-mode", json={"drive_mode": "manual"})
        r_vid_auto = client.post("/api/mode", json={"mode": "video"})
        assert r_vid_auto.status_code == 200
        assert r_vid_auto.json()["drive_mode"] == "autonomous"

        # Summary report & auto-trim endpoints respond cleanly
        r_trim = client.post("/api/auto_trim")
        assert r_trim.status_code == 200
        assert "auto_trim_applied" in r_trim.json()

        r_rep = client.get("/api/summary/report")
        assert r_rep.status_code == 200


def test_simulator_safe_respawn_on_off_track_stall() -> None:
    """FPVSimulator must respawn onto nearest forward waypoint with penalty if stuck off-track > 2.5s."""
    from src.sim.fpv_simulator import FPVSimulator

    sim = FPVSimulator(layout="official_mat")
    # Force car off-track in a corner
    sim.x_m = 0.02
    sim.y_m = 0.02
    sim.step(wheel_pct=100.0, speed_pct=50.0, dt=1.0 / 30.0)
    assert sim.respawn_count >= 1
    assert sim.penalty_time_s >= 2.0
    assert sim.off_track is False


def test_simulator_wrong_way_guard_respawns_forward() -> None:
    """FPVSimulator must detect >15 frames of backward travel and respawn facing forward."""
    import math
    from src.sim.fpv_simulator import FPVSimulator

    sim = FPVSimulator(layout="official_mat")
    # Flip car 180 degrees to face backward along track
    sim.yaw_rad = (sim.yaw_rad + math.pi) % (2.0 * math.pi)
    for _ in range(18):
        sim.step(wheel_pct=50.0, speed_pct=40.0, dt=1.0 / 30.0)
    assert sim.wrong_way_count >= 1
    assert sim.respawn_count >= 1


def test_all_six_1_64_simulator_tracks_physical_invariants() -> None:
    """Every 1:64 Digital Twin track must match S13b scale and satisfy R_min >= 11.0cm & sep >= 15.0cm."""
    import math
    import numpy as np
    from src.sim.fpv_simulator import FPVSimulator

    layouts = FPVSimulator.available_layouts()
    assert set(layouts) == {
        "official_mat",
        "pink_poster_real",
        "white_poster_real",
        "parallel_lanes",
        "hairpins",
        "chicane",
    }
    for layout in layouts:
        sim = FPVSimulator(layout=layout, real_car_stress=False, seed=42)
        assert sim.wheelbase_m == 0.044
        assert sim.car_width_m == 0.030
        assert abs(math.degrees(sim.max_steer_rad) - 19.0) < 0.2
        assert abs(sim.track_width_m - 0.120) < 0.002

        pts = sim._centerline_px.astype(np.float64) / sim.PX_PER_M
        n = len(pts)
        radii = []
        min_sep = 999.0
        for i in range(n):
            p0, p1, p2 = pts[(i - 5) % n], pts[i], pts[(i + 5) % n]
            a, b, c = np.linalg.norm(p1 - p0), np.linalg.norm(p2 - p1), np.linalg.norm(p2 - p0)
            area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
            k = (2.0 * area2) / max(a * b * c, 1e-9)
            if k > 1e-4:
                radii.append(1.0 / k)
            idx_diff = np.minimum(np.abs(np.arange(n) - i), n - np.abs(np.arange(n) - i))
            far_mask = idx_diff > 75
            if np.any(far_mask):
                min_sep = min(min_sep, float(np.min(np.linalg.norm(pts[far_mask] - p1, axis=1))))
        assert min(radii) >= 0.110, f"{layout} has physically impossible bend R={min(radii)*100:.1f}cm"
        assert min_sep >= 0.150, f"{layout} has overlapping adjacent lanes sep={min_sep*100:.1f}cm"


def test_1_64_pink_poster_stress_zero_respawn_zero_off_track() -> None:
    """1:64 pink_poster_real under full classroom stress (clutter+shadow+dim+glare+LED+168ms+-8% trim) stays on track."""
    import math
    from src.control.hybrid_ctrl import HybridController
    from src.sim.fpv_simulator import FPVSimulator
    from src.vision.lane_tracker import LaneTracker

    sim = FPVSimulator(layout="pink_poster_real", real_car_stress=True, seed=42)
    tracker = LaneTracker()
    tracker.set_vehicle_profile(sim.wheelbase_m, sim.max_steer_rad, sim.track_width_m)
    ctrl = HybridController()
    ctrl.set_vehicle_profile(
        wheelbase_m=sim.wheelbase_m,
        max_steer_deg=math.degrees(sim.max_steer_rad),
        max_speed_mps=sim.max_speed_mps,
        car_width_m=sim.car_width_m,
        track_width_m=sim.track_width_m,
    )
    ctrl.set_transport_latency(sim.domain.latency_s)
    dt = 1.0 / 25.0
    ls, lv = 0.0, 0.0
    off_frames = 0
    for _ in range(1500):
        frame = sim.render_fpv_frame()
        res = tracker.process_frame(frame, last_steer_norm=ls, last_speed_mps=lv, dt=dt)
        cmd = ctrl.compute(res, dt=dt)
        ls = cmd.steering_norm
        lv = ctrl.speed_pct_to_mps(cmd.speed_pct)
        st = sim.step(cmd.wheel_pct, cmd.speed_pct, dt=dt)
        if st.off_track:
            off_frames += 1
    assert sim.lap_count >= 1
    assert sim.respawn_count == 0
    assert sim.wrong_way_count == 0
    assert off_frames == 0
    assert sim.curb_violation_count <= 30

