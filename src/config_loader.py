"""Load and validate ``config.yaml``.

Every tunable parameter of the system is read through this module. Validation
collects *all* problems and reports them together, each naming the offending key.
"""
from __future__ import annotations

import copy
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.calibration.homography import CalibrationError, Homography

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"

Point = tuple[float, float]


class ConfigError(ValueError):
    """Raised when the configuration is missing, malformed or inconsistent."""


# Defaults make a partial config.yaml valid; config.yaml in the repo restates them all.
DEFAULTS: dict[str, Any] = {
    "model_path": "models/yolo11n.pt",
    "device": "auto",
    "imgsz": 640,
    "confidence_threshold": 0.35,
    "iou_threshold": 0.5,
    "allowed_class_ids": None,
    "tracker_config": "bytetrack.yaml",
    "video_source": "file",
    "video_path": "videos/conveyor.mp4",
    "camera_index": 0,
    "stream_url": "",
    "counting_line": {"p1": [0.5, 0.0], "p2": [0.5, 1.0], "normalized": True},
    "counting_direction": "any",
    "counting_hysteresis_px": 6.0,
    "min_track_hits": 3,
    "max_lost_seconds": 1.5,
    "track_history_length": 40,
    "belt_roi": {"polygon": [[0.05, 0.55], [0.95, 0.55], [0.95, 0.95], [0.05, 0.95]],
                 "normalized": True},
    "belt_motion_direction": [1.0, 0.0],
    "optical_flow_parameters": {
        "max_corners": 200, "quality_level": 0.01, "min_distance": 7, "block_size": 7,
        "win_size": 21, "max_level": 3, "max_lk_error": 25.0, "fb_max_error_px": 1.0,
        "max_displacement_px": 60.0, "outlier_mad_k": 3.0, "outlier_min_tolerance_px": 0.5,
        "min_valid_features": 12, "min_inlier_ratio": 0.5, "reinit_min_points": 40,
        "reinit_interval_frames": 30, "object_mask_margin_px": 12,
    },
    "belt_smoothing_window_seconds": 1.0,
    "stopped_threshold": 5.0,
    "stopped_persistence_seconds": 1.0,
    "speed_window_seconds": 1.0,
    "speed_min_samples": 5,
    "speed_method": "theil_sen",
    "speed_smoothing_alpha": 0.5,
    "speed_stale_seconds": 0.5,
    "calibration_image_points": None,
    "calibration_world_points": None,
    "speed_unit": "px/s",
    "output_directory": "outputs",
    "annotated_video_enabled": False,
    "csv_logging_enabled": True,
    "draw_optical_flow": True,
    "flow_vector_scale": 10.0,
}


@dataclass(frozen=True)
class LineConfig:
    """Counting line end points (``normalized`` => fractions of frame size)."""
    p1: Point
    p2: Point
    normalized: bool


@dataclass(frozen=True)
class RoiConfig:
    """Belt ROI polygon (rectangles are converted to 4-point polygons)."""
    polygon: tuple[Point, ...]
    normalized: bool


@dataclass(frozen=True)
class OpticalFlowConfig:
    """Parameters of the Lucas-Kanade belt tracker (see config.yaml for meanings)."""
    max_corners: int
    quality_level: float
    min_distance: float
    block_size: int
    win_size: int
    max_level: int
    max_lk_error: float
    fb_max_error_px: float
    max_displacement_px: float
    outlier_mad_k: float
    outlier_min_tolerance_px: float
    min_valid_features: int
    min_inlier_ratio: float
    reinit_min_points: int
    reinit_interval_frames: int
    object_mask_margin_px: int


@dataclass(frozen=True)
class AppConfig:
    """Validated, typed application configuration."""
    project_root: Path
    model_path: Path
    device: str
    imgsz: int
    confidence_threshold: float
    iou_threshold: float
    allowed_class_ids: tuple[int, ...] | None
    tracker_config: str
    video_source: str
    video_path: Path
    camera_index: int
    stream_url: str
    counting_line: LineConfig
    counting_direction: str
    counting_hysteresis_px: float
    min_track_hits: int
    max_lost_seconds: float
    track_history_length: int
    belt_roi: RoiConfig
    belt_motion_direction: Point
    optical_flow: OpticalFlowConfig
    belt_smoothing_window_seconds: float
    stopped_threshold: float
    stopped_persistence_seconds: float
    speed_window_seconds: float
    speed_min_samples: int
    speed_method: str
    speed_smoothing_alpha: float
    speed_stale_seconds: float
    calibration_image_points: tuple[Point, ...] | None
    calibration_world_points: tuple[Point, ...] | None
    speed_unit: str
    output_directory: Path
    annotated_video_enabled: bool
    csv_logging_enabled: bool
    draw_optical_flow: bool
    flow_vector_scale: float
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def calibrated(self) -> bool:
        """True when both calibration point sets are configured."""
        return self.calibration_image_points is not None

    def build_homography(self) -> Homography | None:
        """Return the validated homography, or ``None`` when uncalibrated."""
        if not self.calibrated:
            return None
        return Homography(self.calibration_image_points, self.calibration_world_points)  # type: ignore[arg-type]

    @property
    def reports_dir(self) -> Path:
        return self.output_directory / "reports"

    @property
    def annotated_dir(self) -> Path:
        return self.output_directory / "annotated"

    @property
    def logs_dir(self) -> Path:
        return self.output_directory / "logs"


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def load_dotenv(path: Path | None = None) -> None:
    """Minimal ``.env`` reader (KEY=VALUE lines). Existing environment variables win."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_raw_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Read the YAML file and merge it over :data:`DEFAULTS` (nested dicts are merged)."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file {path} is not valid YAML: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ConfigError(f"Config file {path} must contain a mapping at top level.")
    merged = copy.deepcopy(DEFAULTS)
    for key, value in loaded.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load, merge with defaults and validate a config file."""
    path = Path(path).resolve()
    return build_config(load_raw_config(path), path.parent)


def build_config(raw: Mapping[str, Any], project_root: Path = PROJECT_ROOT) -> AppConfig:
    """Validate a raw mapping and return an :class:`AppConfig`.

    Raises:
        ConfigError: listing every problem found, one per line.
    """
    load_dotenv(project_root / ".env")
    v = _Validator(raw, project_root)
    v.check_unknown_keys(DEFAULTS.keys())

    flow_raw = raw.get("optical_flow_parameters")
    if not isinstance(flow_raw, Mapping):
        v.error("optical_flow_parameters", "must be a mapping")
        flow_raw = {}
    fv = _Validator(flow_raw, project_root, prefix="optical_flow_parameters.", errors=v.errors)
    fv.check_unknown_keys(DEFAULTS["optical_flow_parameters"].keys())
    d = DEFAULTS["optical_flow_parameters"]
    win = fv.integer("win_size", d["win_size"], lo=3)
    if win is not None and win % 2 == 0:
        v.error("optical_flow_parameters.win_size", f"must be odd (got {win})")
    flow = OpticalFlowConfig(
        max_corners=fv.integer("max_corners", d["max_corners"], lo=1) or 0,
        quality_level=fv.number("quality_level", d["quality_level"], lo=0, hi=1, lo_open=True) or 0.0,
        min_distance=fv.number("min_distance", d["min_distance"], lo=0) or 0.0,
        block_size=fv.integer("block_size", d["block_size"], lo=3) or 0,
        win_size=win or 0,
        max_level=fv.integer("max_level", d["max_level"], lo=0, hi=8) or 0,
        max_lk_error=fv.number("max_lk_error", d["max_lk_error"], lo=0, lo_open=True) or 0.0,
        fb_max_error_px=fv.number("fb_max_error_px", d["fb_max_error_px"], lo=0) or 0.0,
        max_displacement_px=fv.number("max_displacement_px", d["max_displacement_px"], lo=0,
                                      lo_open=True) or 0.0,
        outlier_mad_k=fv.number("outlier_mad_k", d["outlier_mad_k"], lo=0, lo_open=True) or 0.0,
        outlier_min_tolerance_px=fv.number("outlier_min_tolerance_px",
                                           d["outlier_min_tolerance_px"], lo=0) or 0.0,
        min_valid_features=fv.integer("min_valid_features", d["min_valid_features"], lo=3) or 0,
        min_inlier_ratio=fv.number("min_inlier_ratio", d["min_inlier_ratio"], lo=0, hi=1) or 0.0,
        reinit_min_points=fv.integer("reinit_min_points", d["reinit_min_points"], lo=1) or 0,
        reinit_interval_frames=fv.integer("reinit_interval_frames", d["reinit_interval_frames"],
                                          lo=1) or 0,
        object_mask_margin_px=fv.integer("object_mask_margin_px", d["object_mask_margin_px"],
                                         lo=0) or 0,
    )

    video_source = v.choice("video_source", ("file", "webcam", "rtsp"))
    stream_url = v.string("stream_url", allow_empty=True)
    if video_source == "rtsp" and not stream_url:
        stream_url = os.environ.get("RTSP_URL", "")
        if not stream_url:
            v.error("stream_url", "video_source is 'rtsp' but neither stream_url nor the RTSP_URL "
                                  "environment variable (see .env) is set")

    line = _parse_line(v, raw.get("counting_line"))
    roi = _parse_roi(v, raw.get("belt_roi"))
    direction = _parse_vector(v, "belt_motion_direction", raw.get("belt_motion_direction"))

    image_pts = _parse_points(v, "calibration_image_points", raw.get("calibration_image_points"),
                              allow_none=True)
    world_pts = _parse_points(v, "calibration_world_points", raw.get("calibration_world_points"),
                              allow_none=True)
    if (image_pts is None) != (world_pts is None):
        v.error("calibration_image_points",
                "calibration_image_points and calibration_world_points must be set together")
        image_pts = world_pts = None
    elif image_pts is not None and world_pts is not None:
        try:
            Homography(image_pts, world_pts)  # full validation incl. degeneracy checks
        except CalibrationError as exc:
            v.error("calibration_*_points", f"invalid calibration: {exc}")

    speed_unit = v.choice("speed_unit", ("px/s", "m/s"))
    if speed_unit == "m/s" and image_pts is None:
        v.error("speed_unit", "'m/s' requires calibration_image_points and calibration_world_points; "
                              "there is no default pixel-to-metre ratio")

    allowed = raw.get("allowed_class_ids")
    allowed_ids: tuple[int, ...] | None = None
    if allowed is not None:
        if (isinstance(allowed, (list, tuple)) and
                all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in allowed)):
            allowed_ids = tuple(allowed)
        else:
            v.error("allowed_class_ids", "must be null or a list of non-negative integers")

    device = v.string("device")
    if device and device.lower() != "auto" and not _valid_device(device):
        v.error("device", f"'{device}' is not auto, cpu, mps, cuda or cuda:<index>")

    config_kwargs = dict(
        project_root=project_root,
        model_path=v.path("model_path"),
        device=device.lower() if device else "auto",
        imgsz=v.integer("imgsz", lo=32) or 640,
        confidence_threshold=v.number("confidence_threshold", lo=0, hi=1) or 0.0,
        iou_threshold=v.number("iou_threshold", lo=0, hi=1) or 0.0,
        allowed_class_ids=allowed_ids,
        tracker_config=v.string("tracker_config"),
        video_source=video_source,
        video_path=v.path("video_path"),
        camera_index=v.integer("camera_index", lo=0) or 0,
        stream_url=stream_url,
        counting_line=line,
        counting_direction=v.choice("counting_direction", ("any", "positive", "negative")),
        counting_hysteresis_px=v.number("counting_hysteresis_px", lo=0) or 0.0,
        min_track_hits=v.integer("min_track_hits", lo=1) or 1,
        max_lost_seconds=v.number("max_lost_seconds", lo=0, lo_open=True) or 1.0,
        track_history_length=v.integer("track_history_length", lo=2) or 2,
        belt_roi=roi,
        belt_motion_direction=direction,
        optical_flow=flow,
        belt_smoothing_window_seconds=v.number("belt_smoothing_window_seconds", lo=0,
                                               lo_open=True) or 1.0,
        stopped_threshold=v.number("stopped_threshold", lo=0) or 0.0,
        stopped_persistence_seconds=v.number("stopped_persistence_seconds", lo=0) or 0.0,
        speed_window_seconds=v.number("speed_window_seconds", lo=0, lo_open=True) or 1.0,
        speed_min_samples=v.integer("speed_min_samples", lo=2) or 2,
        speed_method=v.choice("speed_method", ("theil_sen", "ols")),
        speed_smoothing_alpha=v.number("speed_smoothing_alpha", lo=0, hi=1, lo_open=True) or 1.0,
        speed_stale_seconds=v.number("speed_stale_seconds", lo=0, lo_open=True) or 0.5,
        calibration_image_points=image_pts,
        calibration_world_points=world_pts,
        speed_unit=speed_unit,
        output_directory=v.path("output_directory"),
        annotated_video_enabled=v.boolean("annotated_video_enabled"),
        csv_logging_enabled=v.boolean("csv_logging_enabled"),
        draw_optical_flow=v.boolean("draw_optical_flow"),
        flow_vector_scale=v.number("flow_vector_scale", lo=0, lo_open=True) or 1.0,
        raw=dict(raw),
    )
    if v.errors:
        bullet_list = "\n".join(f"  - {e}" for e in v.errors)
        raise ConfigError(f"Invalid configuration ({len(v.errors)} problem(s)):\n{bullet_list}")
    return AppConfig(**config_kwargs)  # type: ignore[arg-type]


def to_pixels(points: tuple[Point, ...], normalized: bool, width: int, height: int
              ) -> list[tuple[float, float]]:
    """Convert configured coordinates to pixel coordinates for a frame size."""
    if not normalized:
        return [(float(x), float(y)) for x, y in points]
    return [(x * width, y * height) for x, y in points]


# ----------------------------------------------------------------------------
# Internals
# ----------------------------------------------------------------------------
def _valid_device(device: str) -> bool:
    d = device.lower()
    if d in {"cpu", "mps", "cuda"}:
        return True
    return d.startswith("cuda:") and d[5:].isdigit()


class _Validator:
    """Typed accessors over a raw mapping that accumulate error messages."""

    def __init__(self, raw: Mapping[str, Any], root: Path, prefix: str = "",
                 errors: list[str] | None = None) -> None:
        self.raw, self.root, self.prefix = raw, root, prefix
        self.errors: list[str] = errors if errors is not None else []

    def error(self, key: str, msg: str) -> None:
        name = key if key.startswith(self.prefix) else f"{self.prefix}{key}"
        self.errors.append(f"'{name}' {msg}")

    def check_unknown_keys(self, known: Any) -> None:
        for key in self.raw:
            if key not in known:
                self.error(str(key), f"is not a recognised option (known: {', '.join(sorted(known))})")

    def _get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def number(self, key: str, default: Any = None, lo: float | None = None,
               hi: float | None = None, lo_open: bool = False) -> float | None:
        value = self._get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            self.error(key, f"must be a finite number (got {value!r})")
            return None
        if lo is not None and (value <= lo if lo_open else value < lo):
            self.error(key, f"must be {'>' if lo_open else '>='} {lo} (got {value})")
            return None
        if hi is not None and value > hi:
            self.error(key, f"must be <= {hi} (got {value})")
            return None
        return float(value)

    def integer(self, key: str, default: Any = None, lo: int | None = None,
                hi: int | None = None) -> int | None:
        value = self._get(key, default)
        if isinstance(value, bool) or not isinstance(value, int):
            self.error(key, f"must be an integer (got {value!r})")
            return None
        if lo is not None and value < lo:
            self.error(key, f"must be >= {lo} (got {value})")
            return None
        if hi is not None and value > hi:
            self.error(key, f"must be <= {hi} (got {value})")
            return None
        return value

    def boolean(self, key: str) -> bool:
        value = self._get(key)
        if not isinstance(value, bool):
            self.error(key, f"must be true or false (got {value!r})")
            return False
        return value

    def string(self, key: str, allow_empty: bool = False) -> str:
        value = self._get(key)
        if not isinstance(value, str) or (not value.strip() and not allow_empty):
            self.error(key, f"must be a non-empty string (got {value!r})")
            return ""
        return value.strip()

    def choice(self, key: str, options: tuple[str, ...]) -> str:
        value = self._get(key)
        if value not in options:
            self.error(key, f"must be one of {', '.join(options)} (got {value!r})")
            return options[0]
        return value

    def path(self, key: str) -> Path:
        value = self._get(key)
        if not isinstance(value, (str, Path)) or not str(value).strip():
            self.error(key, f"must be a path string (got {value!r})")
            return self.root
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.root / p)


def _parse_points(v: _Validator, key: str, value: Any, allow_none: bool = False,
                  min_count: int = 1) -> tuple[Point, ...] | None:
    if value is None:
        if not allow_none:
            v.error(key, "is required")
        return None
    ok = (isinstance(value, (list, tuple)) and len(value) >= min_count and all(
        isinstance(p, (list, tuple)) and len(p) == 2 and all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for c in p)
        for p in value))
    if not ok:
        v.error(key, f"must be a list of at least {min_count} [x, y] number pairs (got {value!r})")
        return None
    return tuple((float(p[0]), float(p[1])) for p in value)


def _parse_vector(v: _Validator, key: str, value: Any) -> Point:
    pts = _parse_points(v, key, [value] if value is not None else None)
    if not pts:
        return (1.0, 0.0)
    if math.hypot(*pts[0]) < 1e-9:
        v.error(key, "must not be the zero vector")
    return pts[0]


def _parse_line(v: _Validator, value: Any) -> LineConfig:
    fallback = LineConfig((0.5, 0.0), (0.5, 1.0), True)
    if not isinstance(value, Mapping):
        v.error("counting_line", "must be a mapping with p1, p2, normalized")
        return fallback
    normalized = value.get("normalized", True)
    if not isinstance(normalized, bool):
        v.error("counting_line.normalized", "must be true or false")
        normalized = True
    p1 = _parse_points(v, "counting_line.p1", [value.get("p1")] if value.get("p1") is not None else None)
    p2 = _parse_points(v, "counting_line.p2", [value.get("p2")] if value.get("p2") is not None else None)
    if not p1 or not p2:
        return fallback
    if math.dist(p1[0], p2[0]) < 1e-9:
        v.error("counting_line", "p1 and p2 must differ")
    if normalized and any(not 0.0 <= c <= 1.0 for c in (*p1[0], *p2[0])):
        v.error("counting_line", "normalized coordinates must lie in [0, 1]")
    return LineConfig(p1[0], p2[0], normalized)


def _parse_roi(v: _Validator, value: Any) -> RoiConfig:
    fallback = RoiConfig(tuple(map(tuple, DEFAULTS["belt_roi"]["polygon"])), True)  # type: ignore[arg-type]
    if not isinstance(value, Mapping):
        v.error("belt_roi", "must be a mapping with polygon (or rect) and normalized")
        return fallback
    normalized = value.get("normalized", True)
    if not isinstance(normalized, bool):
        v.error("belt_roi.normalized", "must be true or false")
        normalized = True
    polygon: tuple[Point, ...] | None
    if value.get("polygon") is not None:
        polygon = _parse_points(v, "belt_roi.polygon", value["polygon"], min_count=3)
    elif value.get("rect") is not None:
        rect = value["rect"]
        if (isinstance(rect, (list, tuple)) and len(rect) == 4 and
                all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in rect)
                and rect[2] > rect[0] and rect[3] > rect[1]):
            x1, y1, x2, y2 = map(float, rect)
            polygon = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        else:
            v.error("belt_roi.rect", f"must be [x1, y1, x2, y2] with x2>x1 and y2>y1 (got {rect!r})")
            polygon = None
    else:
        v.error("belt_roi", "needs either 'polygon' or 'rect'")
        polygon = None
    if polygon is None:
        return fallback
    if _polygon_area(polygon) <= 1e-9:
        v.error("belt_roi", "polygon has zero area")
    if normalized and any(not 0.0 <= c <= 1.0 for p in polygon for c in p):
        v.error("belt_roi", "normalized coordinates must lie in [0, 1]")
    return RoiConfig(polygon, normalized)


def _polygon_area(points: tuple[Point, ...]) -> float:
    total = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0
