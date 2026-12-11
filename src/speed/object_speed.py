"""Per-object speed from a rolling window of timestamped track positions."""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from src.calibration.homography import Homography
from src.detection.tracker import TrackedObject, TrackState
from src.speed.velocity_estimator import direction_label, fit_velocity

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ObjectSpeed:
    """Speed measurement for one track at one instant. ``valid=False`` means *no measurement*."""
    track_id: int
    valid: bool
    reason: str                       # "ok" or why the measurement is unavailable
    speed_px_s: float | None
    speed_m_s: float | None           # only when a valid calibration is configured
    vx_px_s: float | None
    vy_px_s: float | None
    direction: str
    n_samples: int
    fit_rmse_px: float | None

    def value(self, unit: str) -> float | None:
        """Speed in ``"px/s"`` or ``"m/s"`` (``None`` if unavailable in that unit)."""
        return self.speed_m_s if unit == "m/s" else self.speed_px_s


class ObjectSpeedEstimator:
    """Maintains one timestamped position window per track ID.

    Positions are appended only for ACTIVE tracks (real detections, never predictions).
    If a track reappears after a gap longer than ``stale_seconds`` its old window is
    discarded so a stale position cannot create a bogus velocity.
    """

    def __init__(self, window_seconds: float = 1.0, min_samples: int = 5, method: str = "theil_sen",
                 smoothing_alpha: float = 0.5, stale_seconds: float = 0.5,
                 stationary_px_s: float = 5.0, homography: Homography | None = None,
                 min_span_fraction: float = 0.5) -> None:
        self.window_seconds = window_seconds
        self.min_samples = min_samples
        self.method = method
        self.alpha = smoothing_alpha
        self.stale_seconds = stale_seconds
        self.stationary_px_s = stationary_px_s
        self.homography = homography
        self.min_span_seconds = window_seconds * min_span_fraction
        self._windows: dict[int, deque[tuple[float, float, float]]] = {}
        self._smoothed: dict[int, np.ndarray] = {}   # [vx_px, vy_px, speed_m]

    def reset(self) -> None:
        self._windows.clear()
        self._smoothed.clear()

    def update(self, tracks: Iterable[TrackedObject], timestamp: float) -> dict[int, ObjectSpeed]:
        """Append this frame's positions and return a measurement for every supplied track."""
        out: dict[int, ObjectSpeed] = {}
        for track in tracks:
            tid = track.track_id
            if track.state is not TrackState.ACTIVE:
                out[tid] = self._invalid(tid, "track_lost")   # never extrapolate a lost track
                continue
            window = self._windows.setdefault(tid, deque())
            if window and timestamp - window[-1][0] > self.stale_seconds:
                window.clear()
                self._smoothed.pop(tid, None)
            if window and timestamp <= window[-1][0]:
                out[tid] = self._invalid(tid, "non_increasing_timestamp")
                continue
            cx, cy = track.center
            window.append((timestamp, cx, cy))
            while window and timestamp - window[0][0] > self.window_seconds:
                window.popleft()
            out[tid] = self._measure(track, window)

        # forget windows of tracks that have not been updated for a long time
        for tid in [t for t, w in self._windows.items() if not w or timestamp - w[-1][0] > 10 * self.window_seconds]:
            self._windows.pop(tid, None)
            self._smoothed.pop(tid, None)
        return out

    # -- internals ----------------------------------------------------------
    def _measure(self, track: TrackedObject, window: deque) -> ObjectSpeed:
        tid = track.track_id
        n = len(window)
        if not track.confirmed:
            return self._invalid(tid, "unconfirmed_track", n)
        if n < self.min_samples:
            return self._invalid(tid, "too_few_samples", n)
        data = np.asarray(window, dtype=float)
        if np.ptp(data[:, 0]) < self.min_span_seconds:
            return self._invalid(tid, "window_too_short", n)

        fit = fit_velocity(data[:, 0], data[:, 1], data[:, 2], self.method)
        if fit is None:
            return self._invalid(tid, "degenerate_timestamps", n)
        speed_m: float | None = None
        if self.homography is not None:
            wfit = self.homography.physical_velocity(data[:, 0], data[:, 1:3], self.method)
            speed_m = wfit.speed if wfit is not None else None

        # Exponential smoothing on the velocity components damps frame-to-frame jitter.
        new = np.array([fit.vx, fit.vy, speed_m if speed_m is not None else np.nan])
        old = self._smoothed.get(tid)
        smoothed = new if old is None else self.alpha * new + (1.0 - self.alpha) * old
        self._smoothed[tid] = smoothed
        vx, vy = float(smoothed[0]), float(smoothed[1])
        speed = float(np.hypot(vx, vy))
        return ObjectSpeed(tid, True, "ok", speed,
                           None if np.isnan(smoothed[2]) else float(smoothed[2]), vx, vy,
                           direction_label(vx, vy, speed, self.stationary_px_s), n, fit.rmse)

    @staticmethod
    def _invalid(tid: int, reason: str, n: int = 0) -> ObjectSpeed:
        return ObjectSpeed(tid, False, reason, None, None, None, None, "unknown", n, None)
