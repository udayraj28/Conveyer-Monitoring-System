"""Background processing thread for the dashboard.

Streamlit re-runs the script on every interaction, so the frame loop must not live in
the script. ``PipelineWorker`` runs :class:`MonitoringPipeline` in its own thread,
processing each frame exactly once, and publishes thread-safe snapshots that the UI
polls. The UI never touches the pipeline directly; it sends commands.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.config_loader import AppConfig
from src.detection.detector import Detector
from src.pipeline import FrameResult, MonitoringPipeline
from src.video.video_reader import PlaybackState

logger = logging.getLogger(__name__)

_HISTORY_LIMIT = 20000
_IDLE_EXIT_SECONDS = 900.0


@dataclass
class Snapshot:
    """Immutable-by-convention view of the latest worker state for rendering."""
    status: str = "idle"                      # idle | loading | running | paused | finished | error
    error: str | None = None
    frame_rgb: np.ndarray | None = None
    frame_index: int = 0
    total_frames: int = -1
    timestamp: float = 0.0
    total_count: int = 0
    tracked_now: int = 0
    belt_value: float | None = None
    belt_status: str = "INSUFFICIENT DATA"
    belt_reason: str = ""
    fps: float = 0.0
    unit: str = "px/s"
    object_rows: list[dict[str, Any]] = field(default_factory=list)
    belt_history: list[tuple[float, float | None]] = field(default_factory=list)
    count_history: list[tuple[float, int]] = field(default_factory=list)
    object_history: list[tuple[float, int, float]] = field(default_factory=list)
    recent_events: list[str] = field(default_factory=list)
    csv_path: str | None = None
    video_path: str | None = None


class PipelineWorker:
    """Owns a pipeline and a thread; accepts start/pause/resume/restart/stop commands."""

    def __init__(self, config: AppConfig, detector: Detector | None = None,
                 realtime: bool = False) -> None:
        self.config = config
        self._detector = detector
        self._realtime = realtime
        self._commands: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._snapshot = Snapshot(unit=config.speed_unit)
        self._belt_hist: deque = deque(maxlen=_HISTORY_LIMIT)
        self._count_hist: deque = deque(maxlen=_HISTORY_LIMIT)
        self._obj_hist: deque = deque(maxlen=_HISTORY_LIMIT)
        self._pipeline: MonitoringPipeline | None = None

    # -- control (called from the UI thread) --------------------------------
    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.alive:
            return
        self._thread = threading.Thread(target=self._run, name="pipeline-worker", daemon=True)
        self._set(status="loading", error=None)
        self._thread.start()

    def send(self, command: str) -> None:
        """Commands: pause, resume, restart, flush, stop."""
        self._commands.put(command)

    def stop(self, timeout: float = 5.0) -> None:
        self._commands.put("stop")
        if self._thread is not None:
            self._thread.join(timeout)

    def snapshot(self) -> Snapshot:
        with self._lock:
            snap = self._snapshot
            snap.belt_history = list(self._belt_hist)
            snap.count_history = list(self._count_hist)
            snap.object_history = list(self._obj_hist)
            return Snapshot(**snap.__dict__)

    # -- worker thread ------------------------------------------------------
    def _set(self, **fields: Any) -> None:
        with self._lock:
            for key, value in fields.items():
                setattr(self._snapshot, key, value)

    def _run(self) -> None:
        pipeline = MonitoringPipeline(self.config, self._detector, render=True)
        self._pipeline = pipeline
        try:
            info = pipeline.open()
            self._set(status="running", total_frames=info.frame_count, unit=self.config.speed_unit,
                      csv_path=str(pipeline.csv_path) if pipeline.csv_path else None,
                      video_path=str(pipeline.video_path) if pipeline.video_path else None)
            next_due = idle_since = time.perf_counter()
            while True:
                if self._handle_commands(pipeline):
                    break
                if pipeline.state is PlaybackState.PLAYING:
                    idle_since = time.perf_counter()
                    result = pipeline.step()
                    if result is not None:
                        self._publish(result)
                        if self._realtime and pipeline.info and pipeline.info.fps > 0:
                            next_due += 1.0 / pipeline.info.fps
                            time.sleep(max(0.0, next_due - time.perf_counter()))
                        continue
                    if pipeline.state is PlaybackState.ENDED:
                        self._set(status="finished")
                else:
                    time.sleep(0.05)
                    next_due = time.perf_counter()
                    if next_due - idle_since > _IDLE_EXIT_SECONDS:   # finished/paused and abandoned
                        logger.info("Worker exiting after %.0f s idle", _IDLE_EXIT_SECONDS)
                        break
                    continue
                idle_since = time.perf_counter()
        except Exception as exc:  # surfaced in the UI; the thread must not die silently
            logger.exception("Pipeline worker failed")
            self._set(status="error", error=f"{type(exc).__name__}: {exc}")
        finally:
            pipeline.close()

    def _handle_commands(self, pipeline: MonitoringPipeline) -> bool:
        """Apply queued commands; return True when the worker must exit."""
        while True:
            try:
                cmd = self._commands.get_nowait()
            except queue.Empty:
                return False
            if cmd == "stop":
                return True
            if cmd == "pause" and pipeline.state is PlaybackState.PLAYING:
                pipeline.pause()
                self._set(status="paused")
            elif cmd == "resume" and pipeline.state is PlaybackState.PAUSED:
                pipeline.resume()
                self._set(status="running")
            elif cmd == "restart":
                pipeline.restart()
                self._belt_hist.clear(), self._count_hist.clear(), self._obj_hist.clear()
                self._set(status="running", total_count=0, object_rows=[], recent_events=[],
                          csv_path=str(pipeline.csv_path) if pipeline.csv_path else None,
                          video_path=str(pipeline.video_path) if pipeline.video_path else None)
            elif cmd == "flush":
                pipeline.flush_csv()

    def _publish(self, result: FrameResult) -> None:
        unit = self.config.speed_unit
        rows = []
        for t in result.tracks:
            s = result.speeds.get(t.track_id)
            valid = bool(s and s.valid)
            rows.append({
                "Track ID": t.track_id, "Class": t.class_name, "Confidence": round(t.confidence, 2),
                f"Speed ({unit})": (round(s.value(unit), 2) if valid and s.value(unit) is not None else None),
                "Direction": s.direction if valid else "-",
                "Track validity": ("confirmed, speed valid" if valid else
                                   (f"{'confirmed' if t.confirmed else 'tentative'}: {s.reason}" if s else "-")),
            })
            if valid and s.value(unit) is not None:
                self._obj_hist.append((result.timestamp, t.track_id, float(s.value(unit))))
        belt_value = result.belt.value(unit)
        self._belt_hist.append((result.timestamp, belt_value))
        self._count_hist.append((result.timestamp, result.total_count))
        rgb = result.annotated[:, :, ::-1].copy() if result.annotated is not None else None
        events = [f"t={e.timestamp:.2f}s id={e.track_id} {e.direction} -> {e.reason}" for e in result.events]
        with self._lock:
            snap = self._snapshot
            snap.frame_rgb, snap.frame_index, snap.timestamp = rgb, result.frame_index, result.timestamp
            snap.total_count, snap.tracked_now = result.total_count, len(result.tracks)
            snap.belt_value, snap.belt_status = belt_value, result.belt.status.value
            snap.belt_reason, snap.fps, snap.object_rows = result.belt.reason, result.processing_fps, rows
            if events:
                snap.recent_events = (events + snap.recent_events)[:10]

    # -- misc ---------------------------------------------------------------
    @property
    def csv_path(self) -> Path | None:
        return self._pipeline.csv_path if self._pipeline else None
