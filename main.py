"""Command-line entry point: process one video and write CSV / annotated video.

Examples:
    python main.py --video videos/conveyor.mp4
    python main.py --video videos/conveyor.mp4 --save-video --max-frames 300
    python main.py --video videos/conveyor.mp4 --show
"""
from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

import cv2

from src.calibration.homography import CalibrationError
from src.config_loader import DEFAULT_CONFIG_PATH, ConfigError, build_config, load_raw_config
from src.detection.detector import DetectorError
from src.belt.roi_manager import ROIError
from src.pipeline import FrameResult, MonitoringPipeline
from src.video.video_reader import VideoError
from utils.logger import setup_logging

logger = logging.getLogger("main")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Conveyor belt monitoring: count, object speed, belt speed.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="path to config.yaml")
    p.add_argument("--video", type=Path, help="input video (overrides video_path; implies video_source=file)")
    p.add_argument("--source", choices=("file", "webcam", "rtsp"), help="override video_source")
    p.add_argument("--model", type=Path, help="YOLO weights (overrides model_path)")
    p.add_argument("--device", help="auto | cpu | cuda | cuda:0 (overrides device)")
    p.add_argument("--conf", type=float, help="detection confidence threshold (overrides config)")
    p.add_argument("--max-frames", type=int, help="stop after N frames")
    p.add_argument("--save-video", action="store_true", help="write an annotated MP4 to outputs/annotated/")
    p.add_argument("--no-csv", action="store_true", help="do not write a CSV report")
    p.add_argument("--show", action="store_true", help="show a live preview window (press q to quit)")
    p.add_argument("--verbose", action="store_true", help="debug logging")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)
    try:
        raw = copy.deepcopy(load_raw_config(args.config))
        if args.video:
            raw["video_path"], raw["video_source"] = str(args.video.resolve()), "file"
        if args.source:
            raw["video_source"] = args.source
        if args.model:
            raw["model_path"] = str(args.model.resolve())
        if args.device:
            raw["device"] = args.device
        if args.conf is not None:
            raw["confidence_threshold"] = args.conf
        config = build_config(raw, Path(args.config).resolve().parent)
        setup_logging(config.logs_dir, logging.DEBUG if args.verbose else logging.INFO)

        pipeline = MonitoringPipeline(
            config, render=args.show or args.save_video or config.annotated_video_enabled,
            save_video=True if args.save_video else None, save_csv=False if args.no_csv else None)
        info = pipeline.open()
    except (ConfigError, VideoError, DetectorError, ROIError, CalibrationError) as exc:
        logger.error("%s", exc)
        return 2

    logger.info("Processing %s (%dx%d, %.2f FPS)", info.source, info.width, info.height, info.fps)

    def on_frame(result: FrameResult) -> bool | None:
        if result.frame_index % 30 == 0:
            speed = result.belt.value(config.speed_unit)
            logger.info("frame %d t=%.2fs count=%d tracked=%d belt=%s %s %.1f FPS",
                        result.frame_index, result.timestamp, result.total_count, len(result.tracks),
                        result.belt.status.value, "--" if speed is None else f"{speed:.2f} {config.speed_unit}",
                        result.processing_fps)
        if args.show and result.annotated is not None:
            cv2.imshow("Conveyor monitor (q to quit)", result.annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return False
        return None

    try:
        summary = pipeline.run(args.max_frames, on_frame)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        summary = pipeline.summary()
    finally:
        pipeline.close()
        if args.show:
            cv2.destroyAllWindows()

    logger.info("Done: %d frames in %.1fs (%.1f FPS), total count = %d%s", summary.frames_processed,
                summary.wall_seconds, summary.mean_fps, summary.total_count,
                " [video ended earlier than expected]" if summary.ended_prematurely else "")
    if summary.csv_path:
        logger.info("CSV report: %s", summary.csv_path)
    if summary.video_path:
        logger.info("Annotated video: %s", summary.video_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
