"""ByteTrack multi-object tracking via the Ultralytics tracking API.

``model.track(..., persist=True)`` runs detection and ByteTrack association and keeps
the tracker state between calls, so an object keeps the same ID from frame to frame.
Ultralytics only returns tracks that were matched in the current frame, so this module
adds bookkeeping on top: how many times a track was seen (``confirmed``), whether it is
currently ``ACTIVE`` or ``LOST``, and a short position history.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

import numpy as np

from src.detection.detector import Detection, Detector

logger = logging.getLogger(__name__)


class TrackState(str, Enum):
    ACTIVE = "active"   # matched to a detection in the current frame
    LOST = "lost"       # not seen currently, still remembered (may be re-associated)


@dataclass
class TrackedObject:
    """Everything other modules need to know about one track."""
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    state: TrackState
    hits: int                       # number of frames in which the track was matched
    confirmed: bool                 # hits >= min_track_hits (stays True once reached)
    first_seen_t: float
    last_seen_t: float
    last_seen_frame: int
    history: deque = field(default_factory=lambda: deque(maxlen=40))  # (t, cx, cy) of matched frames

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)


@dataclass
class TrackingResult:
    """Tracks after processing one frame."""
    active: list[TrackedObject]
    lost: list[TrackedObject]
    removed_ids: list[int]
    other_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    """Boxes of detections whose class is NOT in ``allowed_class_ids``. They are not counted or
    speed-measured, but they are still physical objects and must be masked out of the belt ROI."""

    @property
    def confirmed_active(self) -> list[TrackedObject]:
        return [t for t in self.active if t.confirmed]


class ByteTrackTracker:
    """Stateful tracker. Call :meth:`update` once per frame, in order."""

    def __init__(self, detector: Detector | None, tracker_config: str = "bytetrack.yaml",
                 min_hits: int = 3, max_lost_seconds: float = 1.5, history_length: int = 40) -> None:
        self._detector = detector
        self._tracker_config = tracker_config
        self.min_hits = min_hits
        self.max_lost_seconds = max_lost_seconds
        self.history_length = history_length
        self._tracks: dict[int, TrackedObject] = {}
        self.reset()

    def reset(self) -> None:
        """Forget all tracks and reset the ByteTrack state held by Ultralytics."""
        self._tracks.clear()
        predictor = getattr(self._detector.model, "predictor", None) if self._detector else None
        # Reset the ByteTrack instances in place (clears tracks, Kalman state and the global ID counter).
        # Do NOT drop ``model.predictor``: Ultralytics would then register its tracking callbacks a
        # second time and run the tracker twice per frame, fragmenting every track.
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()

    def update(self, frame: np.ndarray, timestamp: float, frame_index: int) -> TrackingResult:
        """Detect + associate on ``frame`` and update track bookkeeping.

        ByteTrack runs on *all* classes; ``detector.allowed_class_ids`` is applied afterwards, so a
        parcel the model labels with a non-allowed class is not counted but still masks the belt.
        """
        if self._detector is None:
            raise RuntimeError("ByteTrackTracker was created without a detector; use ingest().")
        results = self._detector.model.track(
            frame, persist=True, tracker=self._tracker_config,
            **self._detector.inference_kwargs(apply_class_filter=False))
        detections = self._detector.parse_results(results[0]) if results else []
        allowed = self._detector.allowed_class_ids
        if allowed is None:
            return self.ingest(detections, timestamp, frame_index)
        keep = [d for d in detections if d.class_id in allowed]
        other = [d.bbox for d in detections if d.class_id not in allowed]
        return self.ingest(keep, timestamp, frame_index, other)

    def ingest(self, detections: Iterable[Detection], timestamp: float, frame_index: int,
               other_boxes: Iterable[tuple[float, float, float, float]] = ()) -> TrackingResult:
        """Update bookkeeping from already-tracked detections (also used by unit tests)."""
        seen: set[int] = set()
        for det in detections:
            if det.track_id is None:   # ByteTrack has not (yet) assigned an ID: do not guess one
                continue
            seen.add(det.track_id)
            track = self._tracks.get(det.track_id)
            if track is None:
                track = TrackedObject(
                    det.track_id, det.bbox, det.confidence, det.class_id, det.class_name,
                    TrackState.ACTIVE, 0, False, timestamp, timestamp, frame_index,
                    deque(maxlen=self.history_length))
                self._tracks[det.track_id] = track
            track.bbox, track.confidence = det.bbox, det.confidence
            track.class_id, track.class_name = det.class_id, det.class_name
            track.state = TrackState.ACTIVE
            track.hits += 1
            track.confirmed = track.confirmed or track.hits >= self.min_hits
            track.last_seen_t, track.last_seen_frame = timestamp, frame_index
            cx, cy = track.center
            track.history.append((timestamp, cx, cy))

        removed: list[int] = []
        for track_id, track in list(self._tracks.items()):
            if track_id in seen:
                continue
            if timestamp - track.last_seen_t > self.max_lost_seconds:
                del self._tracks[track_id]
                removed.append(track_id)
            else:
                track.state = TrackState.LOST

        active = [t for t in self._tracks.values() if t.state is TrackState.ACTIVE]
        lost = [t for t in self._tracks.values() if t.state is TrackState.LOST]
        return TrackingResult(active, lost, removed, list(other_boxes))
