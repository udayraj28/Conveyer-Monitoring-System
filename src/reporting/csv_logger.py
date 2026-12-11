"""Streaming CSV measurement log (one row per tracked object per frame)."""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import IO, Mapping, Sequence

from src.counting.object_counter import CrossingEvent
from src.detection.tracker import TrackedObject
from src.speed.belt_speed import BeltMeasurement
from src.speed.object_speed import ObjectSpeed

logger = logging.getLogger(__name__)

COLUMNS = [
    "video_timestamp_s", "frame_index", "track_id", "object_class", "object_confidence",
    "object_speed_px_s", "object_speed_m_s", "object_direction", "object_speed_valid",
    "belt_speed_px_s", "belt_speed_m_s", "belt_status", "belt_confidence",
    "object_count", "counting_events",
]


def _fmt(value: float | None, digits: int = 4) -> str:
    """Blank for missing values - a missing measurement is never written as 0."""
    return "" if value is None else f"{value:.{digits}f}"


class CsvReportLogger:
    """Writes measurements incrementally so a crash loses at most one flush interval.

    A frame with no tracked objects still produces one row (object columns blank) so the
    belt measurements and count are logged for every frame.
    """

    def __init__(self, path: Path, flush_every: int = 30) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._flush_every = flush_every
        self._file: IO[str] | None = open(path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(COLUMNS)
        self._frames = 0
        self.rows_written = 0

    def log_frame(self, timestamp: float, frame_index: int, tracks: Sequence[TrackedObject],
                  speeds: Mapping[int, ObjectSpeed], belt: BeltMeasurement, total_count: int,
                  events: Sequence[CrossingEvent]) -> None:
        if self._file is None:
            raise ValueError("CSV logger is closed")
        counted = [f"counted id={e.track_id} {e.direction}" for e in events if e.counted]
        events_txt = "; ".join(counted)
        belt_cols = [_fmt(belt.speed_px_s, 2), _fmt(belt.speed_m_s, 4), belt.status.value,
                     _fmt(belt.confidence, 2)]
        if not tracks:
            self._writer.writerow([_fmt(timestamp, 4), frame_index, "", "", "", "", "", "", "",
                                   *belt_cols, total_count, events_txt])
            self.rows_written += 1
        for track in tracks:
            s = speeds.get(track.track_id)
            valid = bool(s and s.valid)
            self._writer.writerow([
                _fmt(timestamp, 4), frame_index, track.track_id, track.class_name,
                _fmt(track.confidence, 3), _fmt(s.speed_px_s if valid else None, 2),
                _fmt(s.speed_m_s if valid else None, 4), s.direction if valid else "",
                int(valid), *belt_cols, total_count, events_txt])
            self.rows_written += 1
        self._frames += 1
        if self._frames % self._flush_every == 0:
            self._file.flush()

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            logger.info("CSV report saved: %s (%d rows)", self.path, self.rows_written)
