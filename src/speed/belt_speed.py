"""Independent belt speed and STOPPED / MOVING / INSUFFICIENT DATA classification.

The optical-flow module reports a displacement per frame pair; this module divides it
by the source-time difference of the two frames, smooths it, and classifies the belt.

Key rule: *no valid optical-flow measurement never means zero speed.* A belt is
reported STOPPED only when valid observations show |speed| below the threshold for the
configured persistence time. When observations are missing the status is
INSUFFICIENT DATA and no speed value is reported.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from src.belt.optical_flow import FlowResult

logger = logging.getLogger(__name__)


class BeltStatus(str, Enum):
    MOVING = "MOVING"
    STOPPED = "STOPPED"
    INSUFFICIENT_DATA = "INSUFFICIENT DATA"


@dataclass(frozen=True)
class BeltMeasurement:
    """Belt state for one frame. Speeds are signed along the configured belt direction."""
    timestamp: float
    status: BeltStatus
    speed_px_s: float | None          # smoothed; None if there is no recent valid data
    speed_m_s: float | None           # smoothed; None unless calibrated
    raw_speed_px_s: float | None      # this frame pair only, unsmoothed
    confidence: float
    n_features: int
    reason: str

    def value(self, unit: str) -> float | None:
        return self.speed_m_s if unit == "m/s" else self.speed_px_s


class BeltSpeedEstimator:
    """Turns per-frame-pair flow displacements into smoothed speed and a belt status."""

    def __init__(self, smoothing_window_seconds: float = 1.0, stopped_threshold_px_s: float = 5.0,
                 stopped_persistence_seconds: float = 1.0, max_pair_gap_seconds: float = 1.0) -> None:
        self.window = smoothing_window_seconds
        self.threshold = stopped_threshold_px_s
        self.persistence = stopped_persistence_seconds
        self.max_gap = max_pair_gap_seconds
        self.reset()

    def reset(self) -> None:
        self._samples: deque[tuple[float, float, float | None, float]] = deque()  # t, px/s, m/s, conf
        self._prev_t: float | None = None
        self._below_since: float | None = None
        self._status = BeltStatus.INSUFFICIENT_DATA

    def update(self, flow: FlowResult, timestamp: float) -> BeltMeasurement:
        """Consume this frame's flow result (call exactly once per frame, in time order)."""
        prev_t, self._prev_t = self._prev_t, timestamp
        raw_px: float | None = None
        reason = flow.reason

        if flow.valid and flow.displacement_px is not None:
            dt = None if prev_t is None else timestamp - prev_t
            if dt is None or dt <= 0:
                reason = "invalid_timestamp_step"
            elif dt > self.max_gap:
                reason = "frame_gap_too_large"
            else:
                raw_px = flow.displacement_px / dt
                raw_m = flow.displacement_world / dt if flow.displacement_world is not None else None
                self._samples.append((timestamp, raw_px, raw_m, flow.confidence))

        while self._samples and timestamp - self._samples[0][0] > self.window:
            self._samples.popleft()

        if not self._samples:                      # nothing recent and valid: unknown, not zero
            self._below_since = None
            self._status = BeltStatus.INSUFFICIENT_DATA
            return BeltMeasurement(timestamp, self._status, None, None, None, 0.0, flow.n_inliers,
                                   reason if reason != "ok" else "no_recent_valid_samples")

        px = float(np.median([s[1] for s in self._samples]))
        m_vals = [s[2] for s in self._samples if s[2] is not None]
        speed_m = float(np.median(m_vals)) if m_vals else None
        confidence = float(np.mean([s[3] for s in self._samples]))

        if abs(px) >= self.threshold:
            self._status = BeltStatus.MOVING
            self._below_since = None
        else:
            if self._below_since is None:
                self._below_since = timestamp
            if timestamp - self._below_since >= self.persistence:
                self._status = BeltStatus.STOPPED
            # else: keep the previous status until the stop has persisted; before any
            # classification exists this remains INSUFFICIENT_DATA rather than guessing.
        return BeltMeasurement(timestamp, self._status, px, speed_m, raw_px, confidence,
                               flow.n_inliers, "ok" if raw_px is not None else reason)
