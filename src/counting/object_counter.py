"""Virtual-line object counting.

Each track's centre is classified by its signed distance to the counting line. A
crossing is registered only when the centre moves from clearly one side
(``< -hysteresis``) to clearly the other (``> +hysteresis``); wobble inside the
dead-band is ignored. A track ID is counted at most once, and only if it is
*confirmed* and its first crossing is in the allowed direction.

Side convention: for a line from ``p1`` to ``p2`` with direction ``d = (dx, dy)``, the
normal is ``n = (dy, -dx)`` (image coordinates, y down). The signed distance of a
point is ``(p - p1) . n / |d|``. "positive" crossings go from the negative to the
positive side. For a vertical line drawn top -> bottom, positive = left -> right.
"""
from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass
from typing import Iterable

from src.detection.tracker import TrackedObject, TrackState

logger = logging.getLogger(__name__)

DIRECTIONS = ("any", "positive", "negative")
_SEGMENT_TOLERANCE = 0.02   # allow crossings this fraction beyond the segment ends


@dataclass(frozen=True)
class CrossingEvent:
    """A committed line crossing by one track."""
    timestamp: float
    frame_index: int
    track_id: int
    direction: str          # "positive" | "negative"
    counted: bool
    reason: str             # counted | wrong_direction | already_counted | rejected_track


class ObjectCounter:
    """Counts unique tracks crossing a finite line segment."""

    def __init__(self, p1: tuple[float, float], p2: tuple[float, float], direction: str = "any",
                 hysteresis_px: float = 6.0, state_ttl_seconds: float = 60.0,
                 max_recent_events: int = 50) -> None:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        self._length = math.hypot(dx, dy)
        if self._length < 1e-9:
            raise ValueError("counting line end points must differ")
        self.p1, self.p2 = p1, p2
        self._dir = (dx / self._length, dy / self._length)
        self._normal = (self._dir[1], -self._dir[0])
        self.direction = direction
        self.hysteresis_px = hysteresis_px
        self._ttl = state_ttl_seconds
        self.recent_events: deque[CrossingEvent] = deque(maxlen=max_recent_events)
        self.reset()

    def reset(self) -> None:
        self.counted_ids: set[int] = set()
        self.total_count = 0
        self.count_by_direction = {"positive": 0, "negative": 0}
        self.recent_events.clear()
        self._side: dict[int, int] = {}
        self._last_seen: dict[int, float] = {}
        self._pending: dict[int, CrossingEvent] = {}   # crossed before confirmation
        self._rejected: set[int] = set()               # first crossing was in a disallowed direction

    # -- geometry -----------------------------------------------------------
    @property
    def normal(self) -> tuple[float, float]:
        """Unit normal pointing to the *positive* side of the line."""
        return self._normal

    def signed_distance(self, point: tuple[float, float]) -> float:
        """Signed perpendicular distance (px) from the infinite line through p1, p2."""
        return ((point[0] - self.p1[0]) * self._normal[0] + (point[1] - self.p1[1]) * self._normal[1])

    def _along(self, point: tuple[float, float]) -> float:
        """Position along the segment: 0 at p1, 1 at p2."""
        return ((point[0] - self.p1[0]) * self._dir[0] + (point[1] - self.p1[1]) * self._dir[1]) / self._length

    # -- main update --------------------------------------------------------
    def update(self, tracks: Iterable[TrackedObject], timestamp: float, frame_index: int
               ) -> list[CrossingEvent]:
        """Process one frame of tracks; return crossing events committed in this frame."""
        events: list[CrossingEvent] = []
        for track in tracks:
            if track.state is not TrackState.ACTIVE:
                continue                       # only matched detections give real positions
            tid = track.track_id
            self._last_seen[tid] = timestamp

            if tid in self._pending and track.confirmed:  # crossed earlier, now confirmed
                pending = self._pending.pop(tid)
                events.append(self._register(pending.timestamp, pending.frame_index, tid,
                                             pending.direction, True, timestamp, frame_index))

            centre = track.center
            sd = self.signed_distance(centre)
            if abs(sd) <= self.hysteresis_px:
                continue                       # inside the dead-band: no decision
            side = 1 if sd > 0 else -1
            previous = self._side.get(tid)
            self._side[tid] = side
            if previous is None or previous == side:
                continue

            along = self._along(centre)
            if not (-_SEGMENT_TOLERANCE <= along <= 1 + _SEGMENT_TOLERANCE):
                continue                       # crossed the infinite line outside the drawn segment
            direction = "positive" if side > 0 else "negative"
            events.append(self._register(timestamp, frame_index, tid, direction, track.confirmed,
                                         timestamp, frame_index))

        self.recent_events.extend(events)
        self._prune(timestamp)
        return events

    def _register(self, cross_t: float, cross_frame: int, tid: int, direction: str,
                  confirmed: bool, now_t: float, now_frame: int) -> CrossingEvent:
        """Decide whether a committed crossing counts. Mutates counters if it does."""
        if tid in self.counted_ids:
            return CrossingEvent(cross_t, cross_frame, tid, direction, False, "already_counted")
        if tid in self._rejected:
            return CrossingEvent(cross_t, cross_frame, tid, direction, False, "rejected_track")
        if self.direction != "any" and direction != self.direction:
            # First decisive crossing was the wrong way: never count this ID, even if it
            # later jitters back across the line.
            self._rejected.add(tid)
            return CrossingEvent(cross_t, cross_frame, tid, direction, False, "wrong_direction")
        if not confirmed:
            event = CrossingEvent(cross_t, cross_frame, tid, direction, False, "awaiting_confirmation")
            self._pending[tid] = event
            return event
        self.counted_ids.add(tid)
        self.total_count += 1
        self.count_by_direction[direction] += 1
        logger.info("Counted track %d (%s) at t=%.3fs, total=%d", tid, direction, cross_t, self.total_count)
        return CrossingEvent(cross_t, cross_frame, tid, direction, True, "counted")

    def _prune(self, now: float) -> None:
        """Drop per-track state for tracks unseen for a long time (counted_ids is kept)."""
        stale = [t for t, seen in self._last_seen.items() if now - seen > self._ttl]
        for tid in stale:
            for store in (self._side, self._last_seen, self._pending):
                store.pop(tid, None)
