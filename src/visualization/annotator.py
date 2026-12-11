"""Frame overlays and annotated-video writing (OpenCV drawing only; no measurements here)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np

from src.belt.optical_flow import FlowResult
from src.belt.roi_manager import BeltROI
from src.counting.object_counter import ObjectCounter
from src.detection.tracker import TrackedObject
from src.speed.belt_speed import BeltMeasurement, BeltStatus
from src.speed.object_speed import ObjectSpeed

logger = logging.getLogger(__name__)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_STATUS_COLOURS = {  # BGR
    BeltStatus.MOVING: (80, 200, 80),
    BeltStatus.STOPPED: (60, 60, 230),
    BeltStatus.INSUFFICIENT_DATA: (0, 190, 255),
}
_ARROWS = {"right": "->", "left": "<-", "down": "v", "up": "^", "stationary": "-", "unknown": "?"}


def format_speed(value: float | None, unit: str) -> str:
    """Human-readable speed; ``--`` when no valid measurement exists."""
    if value is None:
        return "--"
    return f"{value:.2f} m/s" if unit == "m/s" else f"{value:.0f} px/s"


def _track_colour(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919 + 13)
    return tuple(int(c) for c in rng.integers(70, 255, 3))  # type: ignore[return-value]


class Annotator:
    """Draws the monitoring overlay for one frame."""

    def __init__(self, unit: str = "px/s", draw_flow: bool = True, flow_vector_scale: float = 10.0
                 ) -> None:
        self.unit = unit
        self.draw_flow = draw_flow
        self.flow_vector_scale = flow_vector_scale

    def draw(self, frame: np.ndarray, tracks: Sequence[TrackedObject],
             speeds: Mapping[int, ObjectSpeed], counter: ObjectCounter, roi: BeltROI,
             belt: BeltMeasurement, flow: FlowResult) -> np.ndarray:
        """Return an annotated copy of ``frame``."""
        out = frame.copy()
        scale = max(out.shape[0] / 720.0, 0.5)
        self._draw_roi(out, roi, belt)
        if self.draw_flow:
            self._draw_flow(out, flow, scale)
        self._draw_line(out, counter, scale)
        for track in tracks:
            self._draw_track(out, track, speeds.get(track.track_id), scale)
        self._draw_panel(out, counter, belt, scale)
        return out

    # -- elements -----------------------------------------------------------
    def _draw_roi(self, img: np.ndarray, roi: BeltROI, belt: BeltMeasurement) -> None:
        pts = np.round(roi.polygon).astype(np.int32)
        colour = _STATUS_COLOURS[belt.status]
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], colour)
        cv2.addWeighted(overlay, 0.12, img, 0.88, 0, img)
        cv2.polylines(img, [pts], True, colour, 2, cv2.LINE_AA)

    def _draw_flow(self, img: np.ndarray, flow: FlowResult, scale: float) -> None:
        for pt in flow.rejected_curr:
            cv2.circle(img, (int(pt[0]), int(pt[1])), max(int(2 * scale), 1), (60, 60, 200), -1)
        for a, b in zip(flow.points_prev, flow.points_curr):
            tip = a + (b - a) * self.flow_vector_scale
            cv2.line(img, (int(a[0]), int(a[1])), (int(tip[0]), int(tip[1])), (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(img, (int(b[0]), int(b[1])), max(int(2 * scale), 1), (0, 220, 0), -1)

    def _draw_line(self, img: np.ndarray, counter: ObjectCounter, scale: float) -> None:
        p1 = (int(counter.p1[0]), int(counter.p1[1]))
        p2 = (int(counter.p2[0]), int(counter.p2[1]))
        cv2.line(img, p1, p2, (255, 160, 0), max(int(3 * scale), 2), cv2.LINE_AA)
        if counter.direction != "any":          # arrow shows which way counts
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            sign = 1 if counter.direction == "positive" else -1
            nx, ny = counter.normal
            tip = (int(mid[0] + sign * nx * 40 * scale), int(mid[1] + sign * ny * 40 * scale))
            cv2.arrowedLine(img, mid, tip, (255, 160, 0), max(int(3 * scale), 2), tipLength=0.4)

    def _draw_track(self, img: np.ndarray, track: TrackedObject, speed: ObjectSpeed | None,
                    scale: float) -> None:
        colour = _track_colour(track.track_id)
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        thickness = max(int(2 * scale), 1) if track.confirmed else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)
        pts = [(int(x), int(y)) for _, x, y in track.history]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, colour, 1, cv2.LINE_AA)
        cx, cy = (int(c) for c in track.center)
        cv2.circle(img, (cx, cy), max(int(3 * scale), 2), colour, -1)

        speed_txt = format_speed(speed.value(self.unit) if speed and speed.valid else None, self.unit)
        arrow = _ARROWS.get(speed.direction, "?") if speed and speed.valid else ""
        lines = [f"ID {track.track_id} {track.class_name} {track.confidence:.2f}",
                 f"{speed_txt} {arrow}".strip()]
        font_scale = 0.5 * scale
        y_text = y1 - 6
        for text in reversed(lines):
            (tw, th), base = cv2.getTextSize(text, _FONT, font_scale, 1)
            top = max(y_text - th - base, 0)
            cv2.rectangle(img, (x1, top), (x1 + tw + 4, top + th + base + 2), (20, 20, 20), -1)
            cv2.putText(img, text, (x1 + 2, top + th + 1), _FONT, font_scale, colour, 1, cv2.LINE_AA)
            y_text = top - 2

    def _draw_panel(self, img: np.ndarray, counter: ObjectCounter, belt: BeltMeasurement,
                    scale: float) -> None:
        colour = _STATUS_COLOURS[belt.status]
        rows = [(f"COUNT: {counter.total_count}", (255, 255, 255)),
                (f"BELT: {belt.status.value}", colour),
                (f"BELT SPEED: {format_speed(belt.value(self.unit), self.unit)}", colour)]
        font_scale = 0.8 * scale
        pad = int(8 * scale)
        row_h = int(30 * scale)
        width = int(max(cv2.getTextSize(t, _FONT, font_scale, 2)[0][0] for t, _ in rows) + 2 * pad)
        overlay = img.copy()
        cv2.rectangle(overlay, (0, 0), (width, row_h * len(rows) + pad), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
        for i, (text, c) in enumerate(rows):
            cv2.putText(img, text, (pad, row_h * (i + 1) - int(4 * scale)), _FONT, font_scale, c, 2,
                        cv2.LINE_AA)


class AnnotatedVideoWriter:
    """Thin wrapper around ``cv2.VideoWriter`` with explicit failure reporting."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            self._writer.release()
            raise OSError(f"Could not open video writer for {path} (mp4v codec unavailable?)")
        self.frames_written = 0

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)
        self.frames_written += 1

    def release(self) -> None:
        self._writer.release()
