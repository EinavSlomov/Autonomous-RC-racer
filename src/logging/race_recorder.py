"""Lock-step RaceRecorder for frame-exact video and CSV telemetry logging.

Saves `original.mp4`, `overlay.mp4`, and `commands.csv` (`time,frame,wheel,speed`)
synchronized at the exact source frame rate, plus a one-click ZIP bundler.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TextIO
import zipfile
import cv2
import numpy as np


class RaceRecorder:
    """Synchronized recorder for original video, overlay video, and CSV commands."""

    def __init__(self, output_dir: str | Path = "outputs/latest_run", fps: float = 30.0) -> None:
        self.output_dir = Path(output_dir)
        self.fps = float(fps) if fps > 0 else 30.0

        self.original_path = self.output_dir / "original.mp4"
        self.overlay_path = self.output_dir / "overlay.mp4"
        self.csv_path = self.output_dir / "commands.csv"

        self._orig_writer: cv2.VideoWriter | None = None
        self._over_writer: cv2.VideoWriter | None = None
        self._csv_file: TextIO | None = None
        self._csv_writer: csv.writer | None = None  # type: ignore[type-arg]

        self.frame_count: int = 0
        self.is_recording: bool = False
        self._frame_size: tuple[int, int] | None = None

    def start(self, width: int, height: int, fps: float | None = None) -> None:
        """Open video writers and CSV file for a new synchronized recording session."""
        self.stop()
        if fps is not None and fps > 0:
            self.fps = float(fps)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._frame_size = (int(width), int(height))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._orig_writer = cv2.VideoWriter(str(self.original_path), fourcc, self.fps, self._frame_size)
        self._over_writer = cv2.VideoWriter(str(self.overlay_path), fourcc, self.fps, self._frame_size)
        if not self._orig_writer.isOpened() or not self._over_writer.isOpened():
            self.stop()
            raise RuntimeError(f"Failed to open VideoWriter in {self.output_dir}")

        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(["time", "frame", "wheel", "speed"])

        self.frame_count = 0
        self.is_recording = True

    def record_frame(
        self,
        original_frame: np.ndarray,
        overlay_frame: np.ndarray,
        wheel_pct: float,
        speed_pct: float,
        timestamp_sec: float | None = None,
    ) -> None:
        """Write one synchronized frame + telemetry row."""
        h, w = original_frame.shape[:2]
        if not self.is_recording:
            self.start(w, h, self.fps)

        assert self._orig_writer is not None
        assert self._over_writer is not None
        assert self._csv_writer is not None

        if overlay_frame.shape[:2] != (h, w):
            overlay_frame = cv2.resize(overlay_frame, (w, h))

        t = float(timestamp_sec) if timestamp_sec is not None else (self.frame_count / self.fps)
        wheel_clamped = float(np.clip(wheel_pct, 0.0, 100.0))
        speed_clamped = float(np.clip(speed_pct, 0.0, 100.0))

        self._orig_writer.write(original_frame)
        self._over_writer.write(overlay_frame)
        self._csv_writer.writerow([f"{t:.4f}", self.frame_count, f"{wheel_clamped:.2f}", f"{speed_clamped:.2f}"])
        self.frame_count += 1

    def stop(self) -> None:
        """Flush and close all open writers."""
        if self._orig_writer is not None:
            self._orig_writer.release()
            self._orig_writer = None
        if self._over_writer is not None:
            self._over_writer.release()
            self._over_writer = None
        if self._csv_file is not None:
            self._csv_file.flush()
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        self.is_recording = False

    def export_zip(self, zip_path: str | Path | None = None) -> Path:
        """Finalize recording if active and bundle artifacts into a ZIP archive."""
        if self.is_recording:
            self.stop()

        target_zip = Path(zip_path) if zip_path is not None else (self.output_dir / "race_logs.zip")
        target_zip.parent.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for artifact in (self.original_path, self.overlay_path, self.csv_path):
                if artifact.exists():
                    zf.write(artifact, arcname=artifact.name)

        return target_zip
