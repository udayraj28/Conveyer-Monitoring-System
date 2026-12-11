"""Configuration validation: every failure names the offending key."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from src.config_loader import DEFAULTS, ConfigError, build_config, load_config, to_pixels

ROOT = Path(__file__).resolve().parents[1]


def raw(**over):
    d = copy.deepcopy(DEFAULTS)
    d.update(over)
    return d


def test_repository_config_is_valid():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.speed_unit == "px/s" and not cfg.calibrated
    assert cfg.model_path.suffix == ".pt" and cfg.model_path.is_absolute()


def test_pixel_conversion():
    assert to_pixels(((0.5, 0.25),), True, 200, 100) == [(100.0, 25.0)]
    assert to_pixels(((5, 6),), False, 200, 100) == [(5.0, 6.0)]


@pytest.mark.parametrize("override, key", [
    ({"confidence_threshold": 1.5}, "confidence_threshold"),
    ({"confidence_threshold": "high"}, "confidence_threshold"),
    ({"video_source": "usb"}, "video_source"),
    ({"counting_direction": "up"}, "counting_direction"),
    ({"allowed_class_ids": ["person"]}, "allowed_class_ids"),
    ({"device": "gpu"}, "device"),
    ({"speed_method": "magic"}, "speed_method"),
    ({"stopped_threshold": -1}, "stopped_threshold"),
    ({"belt_motion_direction": [0, 0]}, "belt_motion_direction"),
    ({"counting_line": {"p1": [0.5, 0.5], "p2": [0.5, 0.5], "normalized": True}}, "counting_line"),
    ({"counting_line": {"p1": [1.5, 0], "p2": [0.5, 1], "normalized": True}}, "counting_line"),
    ({"belt_roi": {"polygon": [[0, 0], [1, 1]], "normalized": True}}, "belt_roi.polygon"),
    ({"belt_roi": {"normalized": True}}, "belt_roi"),
    ({"annotated_video_enabled": "yes"}, "annotated_video_enabled"),
    ({"not_a_real_option": 1}, "not_a_real_option"),
])
def test_invalid_values_name_the_key(override, key):
    with pytest.raises(ConfigError) as exc:
        build_config(raw(**override), ROOT)
    assert key in str(exc.value)


def test_even_lk_window_rejected():
    r = raw()
    r["optical_flow_parameters"]["win_size"] = 20
    with pytest.raises(ConfigError, match="win_size"):
        build_config(r, ROOT)


def test_metres_per_second_requires_calibration():
    with pytest.raises(ConfigError, match="no default pixel-to-metre ratio"):
        build_config(raw(speed_unit="m/s"), ROOT)


def test_calibration_must_be_complete_and_valid():
    img = [[0, 0], [100, 0], [100, 50], [0, 50]]
    with pytest.raises(ConfigError, match="set together"):
        build_config(raw(calibration_image_points=img), ROOT)
    with pytest.raises(ConfigError, match="invalid calibration"):
        build_config(raw(calibration_image_points=img, calibration_world_points=[[0, 0]] * 4), ROOT)
    cfg = build_config(raw(calibration_image_points=img, speed_unit="m/s",
                           calibration_world_points=[[0, 0], [1, 0], [1, 0.5], [0, 0.5]]), ROOT)
    assert cfg.calibrated and cfg.build_homography() is not None


def test_all_problems_reported_together():
    with pytest.raises(ConfigError) as exc:
        build_config(raw(confidence_threshold=2, iou_threshold=-1), ROOT)
    assert "2 problem" in str(exc.value)


def test_rect_roi_is_converted_to_polygon():
    cfg = build_config(raw(belt_roi={"rect": [0.1, 0.5, 0.9, 0.9], "normalized": True}), ROOT)
    assert len(cfg.belt_roi.polygon) == 4


def test_rtsp_requires_url(monkeypatch):
    monkeypatch.delenv("RTSP_URL", raising=False)
    with pytest.raises(ConfigError, match="RTSP_URL"):
        build_config(raw(video_source="rtsp"), ROOT / "tests")      # no .env in tests/
    monkeypatch.setenv("RTSP_URL", "rtsp://cam/stream")
    assert build_config(raw(video_source="rtsp"), ROOT / "tests").stream_url == "rtsp://cam/stream"


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(bad)
    (tmp_path / "list.yaml").write_text(yaml.safe_dump([1, 2]), encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(tmp_path / "list.yaml")
