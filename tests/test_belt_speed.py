"""Belt speed logic (synthetic flow results) and optical flow on synthetic textured images."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.belt.optical_flow import BeltOpticalFlow, FlowResult
from src.belt.roi_manager import BeltROI, ROIError
from src.config_loader import build_config
from src.speed.belt_speed import BeltSpeedEstimator, BeltStatus

DT = 1 / 30


def ok_flow(disp: float, n: int = 50, world: float | None = None) -> FlowResult:
    return FlowResult(True, "ok", disp, world, 0.0, n, n, 1.0)


def bad_flow(reason: str = "too_few_features") -> FlowResult:
    return FlowResult(False, reason, n_tracked=2)


def drive(est: BeltSpeedEstimator, flows, t0: float = 0.0):
    out = None
    for i, f in enumerate(flows):
        out = est.update(f, t0 + i * DT)
    return out


# ---- belt speed from known displacement --------------------------------
def test_speed_from_known_displacement():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    m = drive(est, [bad_flow("first_frame")] + [ok_flow(3.0)] * 40)   # 3 px per 1/30 s = 90 px/s
    assert m.status is BeltStatus.MOVING
    assert m.speed_px_s == pytest.approx(90.0)
    assert m.speed_m_s is None                                          # uncalibrated


def test_metric_speed_uses_world_displacement():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    m = drive(est, [bad_flow()] + [ok_flow(3.0, world=0.03)] * 40)       # 0.03 m / (1/30 s) = 0.9 m/s
    assert m.speed_m_s == pytest.approx(0.9)


def test_speed_uses_source_timestamps_not_frame_count():
    est = BeltSpeedEstimator(2.0, 5.0, 1.0)
    for i in range(20):                                                  # frames 0.1 s apart
        m = est.update(ok_flow(3.0), i * 0.1)
    assert m.speed_px_s == pytest.approx(30.0)


# ---- stopped / insufficient --------------------------------------------
def test_zero_movement_with_valid_observations_is_stopped():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    m = drive(est, [bad_flow()] + [ok_flow(0.0)] * 60)
    assert m.status is BeltStatus.STOPPED and m.speed_px_s == pytest.approx(0.0)


def test_stop_needs_persistence_before_being_reported():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    drive(est, [bad_flow()] + [ok_flow(3.0)] * 40)                       # moving
    early = drive(est, [ok_flow(0.0)] * 10, t0=41 * DT)                  # ~0.33 s of zero motion
    assert early.status is BeltStatus.MOVING                             # not yet declared stopped
    late = drive(est, [ok_flow(0.0)] * 60, t0=51 * DT)
    assert late.status is BeltStatus.STOPPED


def test_missing_optical_flow_is_insufficient_data_never_zero():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    m = drive(est, [bad_flow()] * 90)
    assert m.status is BeltStatus.INSUFFICIENT_DATA
    assert m.speed_px_s is None and m.speed_m_s is None


def test_moving_belt_then_flow_lost_becomes_insufficient_not_stopped():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    drive(est, [bad_flow()] + [ok_flow(3.0)] * 40)
    m = drive(est, [bad_flow("low_texture_no_features")] * 60, t0=41 * DT)
    assert m.status is BeltStatus.INSUFFICIENT_DATA and m.speed_px_s is None


def test_stopped_belt_before_persistence_is_not_guessed_as_moving():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    m = drive(est, [bad_flow()] + [ok_flow(0.0)] * 10)
    assert m.status is BeltStatus.INSUFFICIENT_DATA


def test_bad_timestamp_step_rejected():
    est = BeltSpeedEstimator(1.0, 5.0, 1.0)
    est.update(ok_flow(3.0), 1.0)
    m = est.update(ok_flow(3.0), 1.0)                                    # zero time step
    assert m.raw_speed_px_s is None and m.reason == "invalid_timestamp_step"


# ---- optical flow on synthetic texture ---------------------------------
W, H = 320, 240


def textured(shift: float) -> np.ndarray:
    """Random-texture 'belt' translated right by `shift` px (sub-pixel via warpAffine)."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (H, W + 40), dtype=np.uint8), (5, 5), 0)
    M = np.float32([[1, 0, shift], [0, 1, 0]])
    img = cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def make_flow(**overrides) -> BeltOpticalFlow:
    cfg = build_config({"optical_flow_parameters": overrides, **_base()}).optical_flow \
        if overrides else build_config(_base()).optical_flow
    roi = BeltROI([(20, 40), (300, 40), (300, 220), (20, 220)], W, H)
    return BeltOpticalFlow(roi, (1.0, 0.0), cfg)


def _base() -> dict:
    from src.config_loader import DEFAULTS
    import copy
    return {k: copy.deepcopy(v) for k, v in DEFAULTS.items()}


def test_optical_flow_recovers_known_shift():
    flow = make_flow()
    results = [flow.update(textured(2.0 * i)) for i in range(6)]
    assert not results[0].valid                                          # first frame: nothing to compare
    for r in results[1:]:
        assert r.valid, r.reason
        assert r.displacement_px == pytest.approx(2.0, abs=0.15)
        assert abs(r.lateral_px) < 0.15 and r.confidence > 0.5


def test_optical_flow_blank_belt_is_invalid():
    flow = make_flow()
    blank = np.full((H, W, 3), 128, np.uint8)
    results = [flow.update(blank) for _ in range(4)]
    assert all(not r.valid for r in results)
    assert results[-1].reason in {"low_texture_no_features", "no_features_to_track", "too_few_features"}


def test_optical_flow_ignores_moving_object_inside_roi():
    """A fast box that is excluded must not drag the median away from the belt motion."""
    flow = make_flow()
    last = None
    for i in range(6):
        img = textured(1.0 * i)
        x = 60 + 25 * i                                                  # object moving 25 px/frame
        cv2.rectangle(img, (x, 100), (x + 40, 140), (255, 255, 255), -1)
        cv2.rectangle(img, (x + 8, 108), (x + 32, 132), (0, 0, 0), 2)
        last = flow.update(img, [(x, 100, x + 40, 140)])
    assert last.valid and last.displacement_px == pytest.approx(1.0, abs=0.2)


def test_roi_validation_and_exclusion():
    with pytest.raises(ROIError):
        BeltROI([(0, 0), (10, 10)], W, H)
    with pytest.raises(ROIError):
        BeltROI([(0, 0), (1, 0), (2, 0)], W, H)                          # zero area
    roi = BeltROI([(0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1)], W, H)
    m = roi.mask([(10, 10, 50, 50)], margin_px=5)
    assert m[30, 30] == 0 and m[100, 100] == 255 and roi.usable_fraction(m) < 1.0
