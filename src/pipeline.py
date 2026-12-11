"""Frame-by-frame processing core shared by the CLI (``main.py``) and the dashboard.

Per frame, exactly once:

    VideoReader -> ByteTrackTracker (YOLO + ByteTrack) -> ObjectCounter, ObjectSpeedEstimator
                \\-> BeltOpticalFlow (ROI minus object boxes) -> BeltSpeedEstimator
    -> Annotator / CsvReportLogger / AnnotatedVideoWriter

The object pipeline and the belt pipeline share only the frame and the object boxes
(used to *exclude* objects from belt features); neither uses the other's measurements.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from src.belt.optical_flow import BeltOpticalFlow, FlowResult
from src.belt.roi_manager import BeltROI
from src.calibration.homography import Homography
from src.config_loader import AppConfig, to_pixels
from src.counting.object_counter import CrossingEvent, ObjectCounter
from src.detection.detector import Detector
from src.detection.tracker import ByteTrackTracker, TrackedObject, TrackingResult
from src.reporting.csv_logger import CsvReportLogger
from src.speed.belt_speed import BeltMeasurement, BeltSpeedEstimator
from src.speed.object_speed import ObjectSpeed, ObjectSpeedEstimator
from src.video.video_reader import PlaybackState, VideoInfo, VideoReader
from src.visualization.annotator import AnnotatedVideoWriter, Annotator
from utils.metrics import FpsMeter

logger = logging.getLogger(__name__)


@dataclass
class FrameResult:
    """Everything measured for one frame."""
    frame_index: int
    timestamp: float
    tracks: list[TrackedObject]             # active tracks only
    speeds: dict[int, ObjectSpeed]
    events: list[CrossingEvent]
    total_count: int
    belt: BeltMeasurement
    flow: FlowResult
    processing_fps: float
    annotated: np.ndarray | None = None     # BGR; None when rendering is disabled
    tracking: TrackingResult | None = None


@dataclass
class RunSummary:
    """Totals reported when a run finishes."""
    frames_processed: int = 0
    total_count: int = 0
    wall_seconds: float = 0.0
    mean_fps: float = 0.0
    csv_path: Path | None = None
    video_path: Path | None = None
    ended_prematurely: bool = False


class MonitoringPipeline:
    """Owns all processing components for one video source."""

    def __init__(self, config: AppConfig, detector: Detector | None = None, render: bool = True,
                 save_video: bool | None = None, save_csv: bool | None = None) -> None:
        self.config = config
        self.render = render or bool(config.annotated_video_enabled if save_video is None else save_video)
        self.save_video = config.annotated_video_enabled if save_video is None else save_video
        self.save_csv = config.csv_logging_enabled if save_csv is None else save_csv
        self.detector = detector
        self.reader: VideoReader | None = None
        self.info: VideoInfo | None = None
        self.csv_path: Path | None = None
        self.video_path: Path | None = None
        self._csv: CsvReportLogger | None = None
        self._writer: AnnotatedVideoWriter | None = None
        self._fps = FpsMeter()
        self._frames = 0
        self._started = 0.0

    # -- lifecycle ----------------------------------------------------------
    def open(self) -> VideoInfo:
        """Load model, open the video and build every component that needs the frame size."""
        cfg = self.config
        if cfg.video_source == "file":
            source: str | Path | int = cfg.video_path
        elif cfg.video_source == "webcam":
            source = cfg.camera_index
        else:
            source = cfg.stream_url
        self.reader = VideoReader(source, live=cfg.video_source != "file")
        self.info = self.reader.open()
        w, h = self.info.width, self.info.height

        if self.detector is None:
            self.detector = Detector(cfg.model_path, cfg.device, cfg.confidence_threshold,
                                     cfg.iou_threshold, cfg.imgsz, cfg.allowed_class_ids)
        self.tracker = ByteTrackTracker(self.detector, cfg.tracker_config, cfg.min_track_hits,
                                        cfg.max_lost_seconds, cfg.track_history_length)

        line = to_pixels((cfg.counting_line.p1, cfg.counting_line.p2), cfg.counting_line.normalized, w, h)
        self.counter = ObjectCounter(line[0], line[1], cfg.counting_direction, cfg.counting_hysteresis_px)
        self.homography: Homography | None = cfg.build_homography()
        self.object_speed = ObjectSpeedEstimator(
            cfg.speed_window_seconds, cfg.speed_min_samples, cfg.speed_method,
            cfg.speed_smoothing_alpha, cfg.speed_stale_seconds, cfg.stopped_threshold, self.homography)

        self.roi = BeltROI(to_pixels(cfg.belt_roi.polygon, cfg.belt_roi.normalized, w, h), w, h)
        self.flow = BeltOpticalFlow(self.roi, cfg.belt_motion_direction, cfg.optical_flow, self.homography)
        self.belt_speed = BeltSpeedEstimator(cfg.belt_smoothing_window_seconds, cfg.stopped_threshold,
                                             cfg.stopped_persistence_seconds)
        self.annotator = Annotator(cfg.speed_unit, cfg.draw_optical_flow, cfg.flow_vector_scale)
        self._open_outputs()
        self._frames = 0
        self._started = time.perf_counter()
        self._fps.reset()
        return self.info

    def _open_outputs(self) -> None:
        assert self.info is not None
        stem = Path(str(self.info.source)).stem if self.info.source else "stream"
        if self.config.video_source != "file":
            stem = self.config.video_source
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if self.save_csv:
            self.csv_path = self.config.reports_dir / f"{stem}_{stamp}_measurements.csv"
            self._csv = CsvReportLogger(self.csv_path)
        if self.save_video:
            self.video_path = self.config.annotated_dir / f"{stem}_{stamp}_annotated.mp4"
            fps = self.info.fps if self.info.fps > 0 else 25.0
            self._writer = AnnotatedVideoWriter(self.video_path, fps, (self.info.width, self.info.height))

    def finish_outputs(self) -> None:
        """Flush and close CSV/video files (idempotent)."""
        if self._csv is not None:
            self._csv.close()
            self._csv = None
        if self._writer is not None:
            self._writer.release()
            logger.info("Annotated video saved: %s (%d frames)", self._writer.path,
                        self._writer.frames_written)
            self._writer = None

    def flush_csv(self) -> Path | None:
        """Flush the CSV to disk without closing it; returns its path."""
        if self._csv is not None:
            self._csv.flush()
        return self.csv_path

    def close(self) -> None:
        """Release the video, the CSV and the writer."""
        self.finish_outputs()
        if self.reader is not None:
            self.reader.release()

    # -- playback control ---------------------------------------------------
    @property
    def state(self) -> PlaybackState:
        return self.reader.state if self.reader else PlaybackState.CLOSED

    def pause(self) -> None:
        if self.reader:
            self.reader.pause()

    def resume(self) -> None:
        if self.reader:
            self.reader.resume()

    def restart(self) -> None:
        """Rewind to frame 0, reset all measurement state and start new output files."""
        assert self.reader is not None and self.info is not None
        self.finish_outputs()
        self.reader.restart()
        for comp in (self.tracker, self.counter, self.object_speed, self.flow, self.belt_speed):
            comp.reset()
        self._open_outputs()
        self._frames = 0
        self._started = time.perf_counter()
        self._fps.reset()

    # -- processing ---------------------------------------------------------
    def step(self) -> FrameResult | None:
        """Process the next frame. ``None`` when paused or at end of video (see :attr:`state`)."""
        assert self.reader is not None
        frame = self.reader.read()
        if frame is None:
            if self.state is PlaybackState.ENDED:
                self.finish_outputs()
            return None

        tracking = self.tracker.update(frame.image, frame.timestamp, frame.index)
        events = self.counter.update(tracking.active, frame.timestamp, frame.index)
        speeds = self.object_speed.update(tracking.active, frame.timestamp)

        # Belt pipeline: every known object box is excluded - measured tracks (active and recently
        # lost) AND detections of classes that are not counted.
        boxes = [t.bbox for t in (*tracking.active, *tracking.lost)] + tracking.other_boxes
        flow = self.flow.update(frame.image, boxes)
        belt = self.belt_speed.update(flow, frame.timestamp)

        fps = self._fps.tick()
        self._frames += 1
        annotated = None
        if self.render:
            annotated = self.annotator.draw(frame.image, tracking.active, speeds, self.counter,
                                            self.roi, belt, flow)
            if self._writer is not None:
                self._writer.write(annotated)
        if self._csv is not None:
            self._csv.log_frame(frame.timestamp, frame.index, tracking.active, speeds, belt,
                                self.counter.total_count, events)
        return FrameResult(frame.index, frame.timestamp, tracking.active, speeds, events,
                           self.counter.total_count, belt, flow, fps, annotated, tracking)

    def run(self, max_frames: int | None = None,
            on_frame: Callable[[FrameResult], bool | None] | None = None) -> RunSummary:
        """Process until the video ends (CLI use). ``on_frame`` returning ``False`` stops early."""
        try:
            while max_frames is None or self._frames < max_frames:
                result = self.step()
                if result is None:
                    if self.state is PlaybackState.PAUSED:
                        time.sleep(0.05)
                        continue
                    break
                if on_frame is not None and on_frame(result) is False:
                    break
        finally:
            self.finish_outputs()
        return self.summary()

    def summary(self) -> RunSummary:
        wall = time.perf_counter() - self._started if self._started else 0.0
        return RunSummary(self._frames, self.counter.total_count, wall,
                          self._frames / wall if wall > 0 else 0.0, self.csv_path, self.video_path,
                          bool(self.reader and self.reader.ended_prematurely))
