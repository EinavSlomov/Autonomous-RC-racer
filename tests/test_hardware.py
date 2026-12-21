"""Unit tests for TechFPVCarDriver UDP packet encoding, checksums, bounds, and E-stop."""

from __future__ import annotations

from unittest.mock import MagicMock

from src.hardware.tech_fpv_car import (
    CHECKSUM_BYTE_OFFSET,
    STEERING_BYTE_OFFSET,
    STEERING_CENTER,
    STEERING_MAX,
    STEERING_MIN,
    THROTTLE_BYTE_OFFSET,
    THROTTLE_STOP,
    TechFPVCarDriver,
    encode_drive_packet,
)


def test_encode_drive_packet_center_and_stop() -> None:
    """Neutral Wheel=50% and Speed=0% must encode exact center/stop bytes and valid XOR checksum."""
    pkt = encode_drive_packet(50.0, 0.0)
    assert len(pkt) == 16
    assert pkt[0:3] == bytes.fromhex("ca 47 d5")
    assert pkt[15] == 0x99
    assert pkt[STEERING_BYTE_OFFSET] == STEERING_CENTER
    assert pkt[THROTTLE_BYTE_OFFSET] == THROTTLE_STOP
    assert pkt[CHECKSUM_BYTE_OFFSET] == (pkt[9] ^ pkt[10] ^ pkt[11])


def test_encode_drive_packet_bounds_and_no_reverse() -> None:
    """Out-of-range steering/speed must clamp strictly and never produce reverse (< 0x80)."""
    pkt_left = encode_drive_packet(-25.0, -50.0)
    assert pkt_left[STEERING_BYTE_OFFSET] == STEERING_MIN
    assert pkt_left[THROTTLE_BYTE_OFFSET] == THROTTLE_STOP
    assert pkt_left[CHECKSUM_BYTE_OFFSET] == (pkt_left[9] ^ pkt_left[10] ^ pkt_left[11])

    pkt_right_fast = encode_drive_packet(150.0, 150.0, throttle_max_delta=32)
    assert pkt_right_fast[STEERING_BYTE_OFFSET] == STEERING_MAX
    assert pkt_right_fast[THROTTLE_BYTE_OFFSET] == THROTTLE_STOP + 32
    assert pkt_right_fast[CHECKSUM_BYTE_OFFSET] == (pkt_right_fast[9] ^ pkt_right_fast[10] ^ pkt_right_fast[11])

    pkt_full_throttle = encode_drive_packet(50.0, 100.0)
    assert pkt_full_throttle[THROTTLE_BYTE_OFFSET] == 0xFF
    assert pkt_full_throttle[CHECKSUM_BYTE_OFFSET] == (
        pkt_full_throttle[9] ^ pkt_full_throttle[10] ^ pkt_full_throttle[11]
    )


def test_tech_fpv_driver_send_and_emergency_stop() -> None:
    """TechFPVCarDriver must block motion when drive_enabled=False, send valid UDP when enabled, and stop on E-stop."""
    driver = TechFPVCarDriver(car_ip="127.0.0.1", control_port=23458, auto_start=False)
    mock_sock = MagicMock()
    driver._sock = mock_sock  # noqa: SLF001

    # Safety gate: drive_enabled=False must force STOP (50%, 0%)
    driver.send_command(75.0, 50.0)
    gated_pkt, _ = mock_sock.sendto.call_args[0]
    assert gated_pkt[STEERING_BYTE_OFFSET] == STEERING_CENTER
    assert gated_pkt[THROTTLE_BYTE_OFFSET] == THROTTLE_STOP

    # Enable drive gate -> sends live command
    driver.set_drive_enabled(True)
    mock_sock.reset_mock()
    driver.send_command(75.0, 50.0)
    assert mock_sock.sendto.called
    sent_pkt, addr = mock_sock.sendto.call_args[0]
    assert addr == ("127.0.0.1", 23458)
    assert len(sent_pkt) == 16
    assert sent_pkt[STEERING_BYTE_OFFSET] > STEERING_CENTER
    assert sent_pkt[THROTTLE_BYTE_OFFSET] > THROTTLE_STOP

    mock_sock.reset_mock()
    driver.emergency_stop()
    assert driver.drive_enabled is False
    assert driver.last_wheel_pct == 50.0
    assert driver.last_speed_pct == 0.0
    assert mock_sock.sendto.call_count == 5
    stop_pkt, _ = mock_sock.sendto.call_args[0]
    assert stop_pkt[STEERING_BYTE_OFFSET] == STEERING_CENTER
    assert stop_pkt[THROTTLE_BYTE_OFFSET] == THROTTLE_STOP


def test_tech_fpv_driver_calibration_trim_and_scale() -> None:
    """steering_trim_pct and speed_scale must adjust UDP drive packets and update live."""
    driver = TechFPVCarDriver(
        car_ip="127.0.0.1",
        control_port=23458,
        auto_start=False,
        steering_trim_pct=-4.0,
        speed_scale=1.25,
    )
    mock_sock = MagicMock()
    driver._sock = mock_sock  # noqa: SLF001
    driver.set_drive_enabled(True)
    mock_sock.reset_mock()

    driver.send_command(50.0, 40.0)
    sent_pkt, _ = mock_sock.sendto.call_args[0]
    expected_pkt = encode_drive_packet(46.0, 50.0)
    assert sent_pkt[STEERING_BYTE_OFFSET] == expected_pkt[STEERING_BYTE_OFFSET]
    assert sent_pkt[THROTTLE_BYTE_OFFSET] == expected_pkt[THROTTLE_BYTE_OFFSET]

    driver.update_calibration(steering_trim_pct=6.0, speed_scale=0.5)
    assert driver.steering_trim_pct == 6.0
    assert driver.speed_scale == 0.5

    driver.set_command(50.0, 80.0)
    sent_pkt2, _ = mock_sock.sendto.call_args[0]
    expected_pkt2 = encode_drive_packet(56.0, 40.0)
    assert sent_pkt2[STEERING_BYTE_OFFSET] == expected_pkt2[STEERING_BYTE_OFFSET]
    assert sent_pkt2[THROTTLE_BYTE_OFFSET] == expected_pkt2[THROTTLE_BYTE_OFFSET]


def test_save_hardware_calibration_accepts_dict_and_dataclass(tmp_path) -> None:
    """save_hardware_calibration must persist both dict (pipeline auto-trim) and dataclass forms cleanly."""
    from src.core.config import HardwareCalibration, load_system_config, save_hardware_calibration

    cfg_path = tmp_path / "control.yaml"
    cfg_path.write_text("control:\n  max_speed_cap_pct: 46.0\n", encoding="utf-8")

    save_hardware_calibration({"steering_trim_pct": -1.75, "camera_center_offset_px": 3.5}, control_path=cfg_path)
    loaded = load_system_config(control_path=cfg_path)
    assert loaded.calibration.steering_trim_pct == -1.75
    assert loaded.calibration.camera_center_offset_px == 3.5
    assert loaded.control.max_speed_cap_pct == 46.0

    save_hardware_calibration(HardwareCalibration(steering_trim_pct=2.25), control_path=cfg_path)
    loaded2 = load_system_config(control_path=cfg_path)
    assert loaded2.calibration.steering_trim_pct == 2.25
    assert loaded2.control.max_speed_cap_pct == 46.0
