"""Sequential video input with source-based timestamps.

For files the timestamp of a frame is ``frame_index / source_fps`` - never the
wall-clock time of processing - so measured speeds do not depend on how fast the
machine runs. For live sources (webcam/RTSP) there is no reliable source clock in
OpenCV, so a monotonic wall clock started at ``open()`` is used instead.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoError(RuntimeError):
    """Raised for missing, unreadable or corrupted video sources."""


class PlaybackState(str, Enum):
    """Application-level playback state of a reader."""
    CLOSED = "closed"
    PLAYING = "playing"
    PAUSED = "paused"
    ENDED = "ended"


@dataclass(frozen=True)
class VideoInfo:
    """Static properties of the opened source."""
    source: str
    width: int
    height: int
    fps: float            # 0.0 when unknown (live sources)
    frame_count: int      # -1 when unknown (live sources)
    is_live: bool


@dataclass(frozen=True)
class Frame:
    """One decoded frame with its source timestamp (seconds)."""
    index: int
    timestamp: float
    image: np.ndarray


class VideoReader:
    """Reads frames sequentially from a file, webcam index or stream URL.

    ``read()`` returns ``None`` when no frame is available; check :attr:`state` to
    tell ``PAUSED`` from ``ENDED``.
    """

    def __init__(self, source: str | Path | int, live: bool | None = None,
                 fallback_fps: float | None = None) -> None:
        self._source = source
        self._live = isinstance(source, int) or (
            live if live is not None else str(source).lower().startswith(("rtsp://", "http://", "https://")))
        self._fallback_fps = fallback_fps
        self._cap: cv2.VideoCapture | None = None
        self._info: VideoInfo | None = None
        self._buffered: np.ndarray | None = None
        self._next_index = 0
        self._t0 = 0.0
        self.state = PlaybackState.CLOSED
        self.ended_prematurely = False

    # -- lifecycle ----------------------------------------------------------
    def open(self) -> VideoInfo:
        """Open the source and verify that the first frame can be decoded."""
        self.release()
        if not self._live:
            path = Path(self._source)  # type: ignore[arg-type]
            if not path.exists():
                raise VideoError(f"Video file not found: {path}")
            if not path.is_file():
                raise VideoError(f"Video path is not a file: {path}")
            target: str | int = str(path)
        else:
            target = self._source if isinstance(self._source, int) else str(self._source)

        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            cap.release()
            raise VideoError(f"OpenCV could not open video source: {_mask_url(self._source)}")
        ok, first = cap.read()
        if not ok or first is None:
            cap.release()
            raise VideoError(f"Video opened but the first frame could not be decoded "
                             f"(corrupted or unsupported codec?): {_mask_url(self._source)}")

        height, width = first.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not self._live:
            if not math.isfinite(fps) or fps <= 0:
                if self._fallback_fps and self._fallback_fps > 0:
                    logger.warning("Source reports no valid FPS; using fallback %.2f", self._fallback_fps)
                    fps = self._fallback_fps
                else:
                    cap.release()
                    raise VideoError("Video reports an invalid FPS, so source timestamps cannot be "
                                     "computed. Re-encode the file or supply a fallback FPS.")
            frame_count = frames if frames > 0 else -1
        else:
            fps = fps if math.isfinite(fps) and fps > 0 else 0.0
            frame_count = -1

        self._cap, self._buffered = cap, first
        self._info = VideoInfo(_mask_url(self._source), width, height, fps, frame_count, self._live)
        self._next_index = 0
        self._t0 = time.monotonic()
        self.ended_prematurely = False
        self.state = PlaybackState.PLAYING
        logger.info("Opened %s: %dx%d @ %.2f FPS, %s frames", self._info.source, width, height, fps,
                    frame_count if frame_count > 0 else "unknown")
        return self._info

    def release(self) -> None:
        """Release the capture handle. Safe to call repeatedly."""
        if self._cap is not None:
            self._cap.release()
        self._cap = None
        self._buffered = None
        self.state = PlaybackState.CLOSED

    def __enter__(self) -> "VideoReader":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    # -- properties ---------------------------------------------------------
    @property
    def info(self) -> VideoInfo:
        if self._info is None:
            raise VideoError("Video reader is not open.")
        return self._info

    # -- playback control ---------------------------------------------------
    def pause(self) -> None:
        if self.state is PlaybackState.PLAYING:
            self.state = PlaybackState.PAUSED

    def resume(self) -> None:
        if self.state is PlaybackState.PAUSED:
            self.state = PlaybackState.PLAYING

    def restart(self) -> VideoInfo:
        """Rewind to frame 0 (files only; a live stream cannot be rewound)."""
        if self._live:
            raise VideoError("A live source cannot be restarted.")
        return self.open()

    # -- reading ------------------------------------------------------------
    def read(self) -> Frame | None:
        """Return the next frame, or ``None`` if paused, ended or closed."""
        if self.state is not PlaybackState.PLAYING or self._cap is None:
            return None
        if self._buffered is not None:  # first frame was decoded by open()
            image, self._buffered = self._buffered, None
        else:
            ok, image = self._cap.read()
            if not ok or image is None:
                self._handle_end()
                return None
        index = self._next_index
        self._next_index += 1
        timestamp = (time.monotonic() - self._t0) if self._live else index / self.info.fps
        return Frame(index, timestamp, image)

    def __iter__(self) -> Iterator[Frame]:
        while True:
            frame = self.read()
            if frame is None:
                return
            yield frame

    def _handle_end(self) -> None:
        self.state = PlaybackState.ENDED
        expected = self.info.frame_count
        if not self._live and expected > 0 and self._next_index < expected * 0.98:
            self.ended_prematurely = True
            logger.warning("Video ended after %d of %d expected frames (possible corruption).",
                           self._next_index, expected)
        else:
            logger.info("End of video after %d frames.", self._next_index)


def _mask_url(source: str | Path | int) -> str:
    """Hide ``user:password@`` in stream URLs before logging."""
    text = str(source)
    if "://" in text and "@" in text:
        scheme, rest = text.split("://", 1)
        return f"{scheme}://***@{rest.split('@', 1)[1]}"
    return text
